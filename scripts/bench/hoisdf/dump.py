"""Run HOISDF's released DexYCB model (setting 'dexycb', right hands) and dump its per-frame predictions.

Run from a HOISDF checkout (amathislab/HOISDF) whose main/config.py has the paths set (scripts/bench/jobs/hoisdf.sh).
The annotation file is the released dex_ycb_s0_test_data_cut.json restricted to --ids, so the dataset, SDF index and
order are HOISDF's own. pytorch3d and libyana are only used to read the simplified YCB templates: shimmed with trimesh.

HOISDF is root-relative: the network sees a crop from the GT hand and object 2D boxes, and the hand root (GT wrist,
camera frame) is an input. Outputs (--out/preds.npz, metres, camera frame of the image):
  ids            HOISDF sample ids (id_<n>)
  mano_joints    (N,21,3) predicted MANO joints, root-relative (MANO joint order)
  mano_verts     (N,778,3) predicted MANO vertices, same frame as mano_joints
  gt_joints_rr   (N,21,3) their GT MANO joints in the same frame (sanity: our GT minus wrist must match)
  hand_root      (N,3) GT wrist the model was given
  obj_rot        (N,3) axis-angle; obj_t (N,3) camera-frame translation (their rel_obj_trans + obj_center_cam)
  obj_cls        (N,) YCB id
and summary.json with HOISDF's own metrics on these frames (mano_mje cm, as their test.py) for a reproduction check.
"""
import argparse
import json
import os
import sys
import types

import numpy as np


def shim():
    import torch
    import trimesh

    def load_obj(path, **kw):
        m = trimesh.load(path, process=False, force="mesh")
        faces = types.SimpleNamespace(verts_idx=torch.from_numpy(np.asarray(m.faces, np.int64)))
        return torch.from_numpy(np.asarray(m.vertices, np.float32)), faces, None

    def fast_load_obj(f, **kw):
        m = trimesh.load(f, file_type="obj", process=False, force="mesh")
        return [{"vertices": np.asarray(m.vertices, np.float32), "faces": np.asarray(m.faces, np.int64)}]

    p3d = types.ModuleType("pytorch3d"); p3d_io = types.ModuleType("pytorch3d.io"); p3d_io.load_obj = load_obj
    p3d.io = p3d_io
    ly = types.ModuleType("libyana"); lym = types.ModuleType("libyana.meshutils"); lyio = types.ModuleType("libyana.meshutils.meshio")
    lyio.fast_load_obj = fast_load_obj; lym.meshio = lyio; ly.meshutils = lym
    sys.modules.update({"pytorch3d": p3d, "pytorch3d.io": p3d_io, "libyana": ly, "libyana.meshutils": lym,
                        "libyana.meshutils.meshio": lyio})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    shim()
    sys.path.insert(0, os.path.join(os.getcwd(), "main"))
    sys.path.insert(0, os.getcwd())
    import torch
    import tqdm
    from main.config import cfg
    from common.base import Tester
    from common.metrics import eval_hand_joint

    cfg.calc_mutliscale_dim(cfg.use_big_decoder, cfg.resnet_type)  # as their main/test.py parse_args
    cfg.set_args("0", "bench")  # a run name: their output dirs join it under output_dir (an absolute path would replace them)
    cfg.create_log_dir()
    t = Tester(None)
    t._make_batch_generator()
    t.ckpt_path = a.ckpt
    t._make_model()
    ds = t.testset
    ids = list(ds.sample_list_processed)
    keep = {k: [] for k in ("mano_joints", "mano_verts", "gt_joints_rr", "hand_root", "obj_rot", "obj_t", "obj_cls")}
    mje = 0.0
    n = 0
    with torch.no_grad():
        for inputs, targets, meta in tqdm.tqdm(t.batch_generator):
            o = t.model(inputs, targets, meta, "eval")
            b = meta["mano_root"].shape[0]
            mje += float(eval_hand_joint(o["mano_joints_out"], o["mano_joints_gt_out"])[0]) * b * 100
            n += b
            keep["mano_joints"].append(o["mano_joints_out"].cpu().numpy())
            keep["mano_verts"].append(o["mano_mesh_out"].cpu().numpy())
            keep["gt_joints_rr"].append(o["mano_joints_gt_out"].cpu().numpy())
            keep["hand_root"].append(meta["mano_root"].cpu().numpy())
            keep["obj_rot"].append(o["obj_rot_out"].mean(1).cpu().numpy())
            keep["obj_t"].append((o["obj_trans_out"].mean(1).cpu() + meta["obj_center_cam"].float()).numpy())
            keep["obj_cls"].append(np.asarray(meta["obj_cls"]))
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "preds.npz"), ids=np.array(ids),
                        **{k: np.concatenate(v) for k, v in keep.items()})
    json.dump({"n": n, "mano_mje_cm": mje / n}, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print("n", n, "mano_mje_cm", mje / n, flush=True)


if __name__ == "__main__":
    main()
