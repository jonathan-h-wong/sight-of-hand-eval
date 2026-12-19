"""Run MCC-HO (janehwu/mcc-ho, released checkpoint trained on DexYCB, MOW, HOI4D) on the DexYCB common split; one npz
per frame for scripts/bench/score.py. Run from an MCC-HO checkout (scripts/bench/jobs/hort.sh runs it after HORT).

Input hand: the WiLoR hand of the HORT run, placed in the image's true camera (hort/dump.py hand_v_cam: WiLoR's weak
perspective camera converted with the DexYCB intrinsics), so HORT and MCC-HO reconstruct the object around the same
predicted hand. The paper's own DexYCB numbers use GT hands; --gt-hand runs that upper bound instead.
The hand-object crop comes from the union of the GT 2D boxes (demo.py takes only a bounding box from its mask).
Following demo.py: rasterize the hand into the full image (PyTorch3D NDC camera from K), normalize, crop, run, keep the
points the segmentation head labels object at score 0.1, unnormalize, back to OpenCV axes.
Per frame (metres, OpenCV camera): hand_v (778), obj_pts.
"""
import argparse
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--hands", help="HORT dump dir (hand_v_cam per key)")
    ap.add_argument("--gt-hand", action="store_true")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a, rest = ap.parse_known_args()
    sys.path.insert(0, os.getcwd())
    sys.argv = [sys.argv[0]] + rest
    import main_mccho
    import mccho_model
    import util.misc as misc
    from engine_mccho import prepare_data
    from pytorch3d.renderer import MeshRasterizer, PerspectiveCameras, RasterizationSettings
    from pytorch3d.structures import Meshes
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from hort.dump import boxes_from_gt, images

    p = main_mccho.get_args_parser()
    args = p.parse_args([])
    args.resume = a.checkpoint
    args.viz_granularity = 0.1
    args.eval = True
    args.temperature = 0.1
    model = mccho_model.get_mccho_model(occupancy_weight=1.0, rgb_weight=0.01, args=args).cuda()
    misc.load_model(args=args, model_without_ddp=model, optimizer=None, loss_scaler=None)
    model.eval()

    z = np.load(a.gt)
    keys = list(z["keys"])[: a.limit or None]
    imgs = images(keys, z)
    mf = torch.from_numpy(z["mano_f"].astype(np.int64))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    flip = np.array([-1.0, -1.0, 1.0])  # OpenCV <-> PyTorch3D camera axes
    t0, fails = time.time(), []
    for i, k in enumerate(keys):
        try:
            if a.gt_hand:
                hv = z["hand_v"][i]
            else:
                hv = np.load(Path(a.hands) / f"{k}.npz")["hand_v_cam"].astype(np.float64)
            rgb = imgs[k]
            H, W = rgb.shape[:2]
            K = z["K"][i]
            s = min(H, W)
            cams = PerspectiveCameras(focal_length=((K[0, 0] * 2 / s, K[1, 1] * 2 / s),),
                                      principal_point=((-(K[0, 2] - W / 2) * 2 / s, -(K[1, 2] - H / 2) * 2 / s),),
                                      image_size=((H, W),), device="cpu")
            hverts = torch.from_numpy((hv * flip).astype(np.float32))
            rast = MeshRasterizer(cameras=cams, raster_settings=RasterizationSettings(image_size=(H, W), blur_radius=0.0,
                                                                                     faces_per_pixel=1, bin_size=0))
            fr = rast(Meshes(verts=[hverts], faces=[mf]))
            tri = hverts[mf[fr.pix_to_face][..., 0, :][0].long()]
            pts = torch.matmul(fr.bary_coords[0], tri)[..., 0, :]
            depth = pts[..., 2]
            depth[(depth < 0) | (fr.pix_to_face[0, ..., 0] < 0)] = float("inf")
            seen = pts.clone()
            seen[..., 2] = depth
            fin = torch.isfinite(seen.sum(-1))
            mean = seen[fin].mean(0)
            sd = seen[fin].std(0).mean() * 3
            seen = (seen - mean) / sd
            seen_rgb = (torch.tensor(rgb).float() / 255)[..., [2, 1, 0]]
            bh, bo = boxes_from_gt(z, i)
            l, t = int(max(min(bh[0], bo[0]) - 50, 0)), int(max(min(bh[1], bo[1]) - 50, 0))
            r, b = int(max(bh[2], bo[2]) + 50), int(max(bh[3], bo[3]) + 50)
            seen, seen_rgb = seen[t:b + 1, l:r + 1], seen_rgb[t:b + 1, l:r + 1]

            def pad(im, v):
                d = im.shape[0] - im.shape[1]
                if d > 0:
                    return torch.cat([im, torch.zeros((im.shape[0], d, im.shape[2])) + v], 1)
                return torch.cat([im, torch.zeros((-d, im.shape[1], im.shape[2])) + v], 0)

            seen, seen_rgb = pad(seen, float("inf")), pad(seen_rgb, 0)
            seen_rgb = torch.nn.functional.interpolate(seen_rgb.permute(2, 0, 1)[None], size=[800, 800], mode="bilinear",
                                                       align_corners=False)
            seen = torch.nn.functional.interpolate(seen.permute(2, 0, 1)[None], size=[112, 112], mode="bilinear",
                                                   align_corners=False).permute(0, 2, 3, 1)
            samples = [[seen, seen_rgb], [torch.zeros((20000, 3)), torch.zeros((20000, 3))], 0, [[], [], []],
                       [torch.zeros((20000, 3)), torch.zeros((20000, 3))]]
            seen_xyz, valid_seen_xyz, unseen_xyz, unseen_rgb, labels, seen_images, unseen_seg = prepare_data(
                samples, "cuda", is_train=False, args=args, is_viz=True)
            occ, segs = [], []
            model.cached_enc_feat = None
            for p0 in range(0, unseen_xyz.shape[1], 2000):
                with torch.no_grad():
                    _, pred = model(seen_images=seen_images, seen_xyz=seen_xyz, unseen_xyz=unseen_xyz[:, p0:p0 + 2000],
                                    unseen_rgb=unseen_rgb[:, p0:p0 + 2000].zero_(),
                                    unseen_occupy=labels[:, p0:p0 + 2000].zero_(), cache_enc=True,
                                    valid_seen_xyz=valid_seen_xyz, unseen_seg=unseen_seg[:, p0:p0 + 2000].zero_())
                occ.append(pred[..., 0].cpu())
                segs.append(pred[..., -3:].reshape((-1, 3)).max(dim=1)[1].cpu())
            occ = torch.sigmoid(torch.cat(occ, 1))[0]
            seg = torch.cat(segs)
            xyz = unseen_xyz[0].cpu()
            keep = (occ > 0.1) & (seg != 1) & (xyz[:, 0] != -100)
            obj = (xyz[keep] * sd + mean).numpy() * flip
            if len(obj) == 0:
                raise RuntimeError("no object points")
            np.savez(out / f"{k}.npz", hand_v=hv.astype(np.float32), obj_pts=obj.astype(np.float32))
        except Exception as e:  # noqa: BLE001
            fails.append(k)
            print(f"[fail] {k}: {e!r}", flush=True)
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(keys)} {time.time() - t0:.0f}s", flush=True)
    json.dump({"n": len(keys), "failed": fails, "seconds": time.time() - t0}, open(out / "_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
