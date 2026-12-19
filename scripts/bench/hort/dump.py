"""Run HORT (zerchen/hort, hort_final.pth.tar) with its WiLoR hand on the DexYCB common split; one npz per frame for
scripts/bench/score.py. Run from a HORT checkout with pretrained_models/ and mano_data/ in place
(scripts/bench/jobs/hort.sh).

Boxes are the GT 2D boxes (projected GT hand vertices / GT object mesh, clipped to the image), as HOISDF and gSDF get
GT crops; the demo's YOLO hand detector and Lang-SAM object box are skipped. Everything else follows demo.py: WiLoR on
the hand box (rescale 2.0), HORT on the 224 crop around the union box, hand and object in the crop's virtual camera
(focal 5000/256*224). The scorer aligns the wrist, so that camera's placement does not enter the scores.
Per frame (metres): hand_v (778) = WiLoR vertices + cam_t, obj_pts = 0.3 * pointclouds_up + palm + objtrans (crop
camera); hand_v_cam: the WiLoR hand in the image's true camera (MCC-HO's input).
"""
import argparse
import io
import json
import os
import sys
import tarfile
import time
import types
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch


def boxes_from_gt(z, i):
    K = z["K"][i]
    lim = [int(z["W"][i]) - 1, int(z["H"][i]) - 1] if "W" in z else [639, 479]

    def box(V):
        uv = (V @ K.T)[:, :2] / V[:, 2:3]
        x0, y0 = np.clip(uv.min(0), 0, lim)
        x1, y1 = np.clip(uv.max(0), 0, lim)
        return np.array([x0, y0, x1, y1], np.float32)

    P = z["obj_pose"][i]
    ov = z[f"ycb_{z['ycb'][i]}_v"] @ P[:, :3].T + P[:, 3]
    return box(z["hand_v"][i]), box(ov)


def images(keys, z=None, bucket="xray-hands", prefix="train/b0_dexycb_s0_v1"):
    """Frames by key from the sample shards. With a gt file that has them (the M3 held-out sets, sight-of-hand
    scripts/bench/export_gt_m3.py): its sample prefix, and frames with mirror = 1 flipped left-right (left hands
    mirrored into right hands; that file's K and GT are already mirrored)."""
    import boto3
    if z is not None and "prefix" in z:
        prefix = str(z["prefix"])
    s3 = boto3.client("s3")
    idx = pd.read_parquet(io.BytesIO(s3.get_object(Bucket=bucket, Key=f"{prefix}/index.parquet")["Body"].read()))
    idx = idx.drop_duplicates("key").set_index("key").loc[keys]
    out = {}
    for sh, ks in idx.reset_index().groupby("shard")["key"].apply(set).items():
        body = io.BytesIO(s3.get_object(Bucket=bucket, Key=f"{prefix}/shards/{sh}")["Body"].read())
        with tarfile.open(fileobj=body) as tf:
            for m in tf:
                k, ext = m.name.rsplit(".", 1)
                if k in ks and ext == "jpg":
                    out[k] = cv2.imdecode(np.frombuffer(tf.extractfile(m).read(), np.uint8), cv2.IMREAD_COLOR)
    if z is not None and "mirror" in z:
        allk = list(z["keys"])
        for k in out:
            if z["mirror"][allk.index(k)]:
                out[k] = np.ascontiguousarray(out[k][:, ::-1])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    # WiLoR's renderer imports pyrender, whose viewer opens a pyglet window at import (no display, no GLU on the pod);
    # nothing here renders, so pyrender is replaced by an empty module (its names are only used inside methods)
    pr = types.ModuleType("pyrender")
    def _attr(name):  # annotations like List[pyrender.Node] evaluate at import; dunders stay missing (inspect)
        if name.startswith("__"):
            raise AttributeError(name)
        # inert class: any constructor arguments, any method call (WiLoR builds an OffscreenRenderer in __init__)
        return type(name, (), {"__init__": lambda self, *a, **k: None,
                               "__getattr__": lambda self, n: (lambda *a, **k: None)})
    pr.__getattr__ = _attr
    pr.__file__ = "pyrender_stub.py"
    sys.modules["pyrender"] = pr
    sys.path.insert(0, os.getcwd())
    from torchvision import transforms
    from wilor.models import load_wilor
    from wilor.utils import recursive_to
    from wilor.datasets.vitdet_dataset import ViTDetDataset
    from hort.models import load_hort
    from hort.utils.renderer import cam_crop_to_new
    from hort.utils.img_utils import process_bbox, generate_patch_image, PerspectiveCamera

    z = np.load(a.gt)
    keys = list(z["keys"])[: a.limit or None]
    imgs = images(keys, z)
    dev = torch.device("cuda")
    wilor, wcfg = load_wilor(checkpoint_path="./pretrained_models/wilor_final.ckpt",
                             cfg_path="./pretrained_models/model_config.yaml")
    hort = load_hort("./pretrained_models/hort_final.pth.tar")
    wilor, hort = wilor.to(dev).eval(), hort.to(dev).eval()
    tf = transforms.Compose([transforms.ToPILImage(), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0, fails = time.time(), []
    for i, k in enumerate(keys):
        try:
            img = imgs[k]
            bh, bo = boxes_from_gt(z, i)
            tl, br = np.minimum(bh[:2], bo[:2]), np.maximum(bh[2:], bo[2:])
            ho_bbox = process_bbox(np.concatenate([tl - 10, br - tl + 20]))
            crop, _ = generate_patch_image(img, ho_bbox, (224, 224), 0, 1.0, 0)
            ds = ViTDetDataset(wcfg, img, bh[None], np.array([1.0]), rescale_factor=2.0)
            batch = recursive_to(torch.utils.data.default_collate([ds[0]]), dev)
            with torch.no_grad():
                o = wilor(batch)
            focal = wcfg.EXTRA.FOCAL_LENGTH / wcfg.MODEL.IMAGE_SIZE * 224
            cam_t = cam_crop_to_new(o["pred_cam"], batch["box_center"].float(), batch["box_size"].float(),
                                    batch["img_size"].float(),
                                    torch.from_numpy(np.array(ho_bbox, np.float32))[None].to(dev), focal)
            cam_t = cam_t.detach().cpu().numpy()[0]
            verts = o["pred_vertices"][0].detach().cpu().numpy()
            joints = o["pred_keypoints_3d"][0].detach().cpu().numpy()
            palm = (verts[95] + verts[22]) / 2
            cam = PerspectiveCamera(5000 / 256 * 224, 5000 / 256 * 224, 112, 112)
            metas = {"right_hand_verts_3d": torch.from_numpy((verts + cam_t)[None]).to(dev),
                     "right_hand_joints_3d": torch.from_numpy((joints + cam_t)[None]).to(dev),
                     "right_hand_palm": torch.from_numpy((palm + cam_t)[None]).to(dev),
                     "cam_intr": torch.from_numpy(cam.intrinsics[None]).to(dev)}
            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                pc = hort(tf(crop[:, :, ::-1]).unsqueeze(0).to(dev), metas)
            objtrans = pc["objtrans"][0].float().cpu().numpy()
            pts = pc["pointclouds_up"][0].float().cpu().numpy() * 0.3
            # the same WiLoR hand in the image's true camera (HaMeR-style cam_crop_to_full with the DexYCB K): MCC-HO's
            # input hand, so both object-only methods reconstruct around one predicted hand
            K = z["K"][i]
            sc, tx, ty = o["pred_cam"][0].detach().cpu().numpy()
            bc, bs = batch["box_center"][0].float().cpu().numpy(), float(batch["box_size"][0])
            bsc = bs * sc + 1e-9
            t_full = np.array([tx + 2 * (bc[0] - K[0, 2]) / bsc, ty + 2 * (bc[1] - K[1, 2]) / bsc, 2 * K[0, 0] / bsc])
            np.savez(out / f"{k}.npz", hand_v=(verts + cam_t).astype(np.float32),
                     hand_v_cam=(verts + t_full).astype(np.float32),
                     hand_j_openpose=(joints + cam_t).astype(np.float32),
                     obj_pts=(pts + palm + cam_t + objtrans).astype(np.float32))
        except Exception as e:  # noqa: BLE001
            fails.append(k)
            print(f"[fail] {k}: {e!r}", flush=True)
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(keys)} {time.time() - t0:.0f}s", flush=True)
    json.dump({"n": len(keys), "failed": fails, "seconds": time.time() - t0}, open(out / "_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
