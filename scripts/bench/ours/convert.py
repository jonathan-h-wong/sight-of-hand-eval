"""sight-of-hand paired-model outputs -> scorer npz (one per frame).

Inputs: eval_pair.py --save-every 1 meshes (<key>__hand__<row>.ply, <key>__obj__<row>.ply; metres, camera frame) and
fit_mano_pair.py --save-dir fits (<key>__hand__<row>_mano.ply, the MANO hand fitted to the predicted hand surface).
Rows written:
  --out/<row>       hand_v = fitted MANO hand (joints from it, as every MANO method), object mesh
  With a gt file that has `mirror` (M3 held-out sets), those frames' meshes are mirrored (x -> -x, faces reversed)
  into the gt file's mirrored frame; the fitted left MANO hand then has right-hand vertex order.
  --out/<row>_raw   hand_pts = the predicted hand surface itself (hand chamfer / contact without the MANO projection),
                    hand_j = the fitted MANO joints (for the wrist alignment and MPJPE), object mesh
"""
import argparse
from pathlib import Path

import numpy as np
import trimesh


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--meshes", required=True)
    ap.add_argument("--fits", required=True)
    ap.add_argument("--row", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    z = np.load(a.gt)
    R, tips, perm = z["J_regressor"], z["tips"], z["perm"]
    o1, o2 = Path(a.out) / a.row, Path(a.out) / f"{a.row}_raw"
    o1.mkdir(parents=True, exist_ok=True)
    o2.mkdir(parents=True, exist_ok=True)
    n = miss = 0
    mir = z["mirror"] if "mirror" in z else np.zeros(len(z["keys"]), int)
    for k, mk in zip(z["keys"], mir):
        fh, fo = Path(a.meshes) / f"{k}__hand__{a.row}.ply", Path(a.meshes) / f"{k}__obj__{a.row}.ply"
        fm = Path(a.fits) / f"{k}__hand__{a.row}_mano.ply"
        if not (fh.exists() and fo.exists() and fm.exists()):
            miss += 1
            continue
        h, o, m = (trimesh.load(f, process=False, force="mesh") for f in (fh, fo, fm))
        if mk:
            for t in (h, o, m):
                t.vertices = np.asarray(t.vertices) * [-1.0, 1.0, 1.0]
                t.faces = np.asarray(t.faces)[:, ::-1]
        hv = np.asarray(m.vertices, np.float64)
        hj = np.r_[R @ hv, hv[tips]][perm]
        obj = {"obj_v": np.asarray(o.vertices, np.float32), "obj_f": np.asarray(o.faces, np.int64)}
        np.savez(o1 / f"{k}.npz", hand_v=hv.astype(np.float32), **obj)
        hp = np.asarray(h.sample(20000, seed=0) if hasattr(h, "sample") else h.vertices, np.float32)
        np.savez(o2 / f"{k}.npz", hand_pts=hp, hand_j=hj.astype(np.float32), **obj)
        n += 1
    print(f"{a.row}: {n} frames, {miss} missing")


if __name__ == "__main__":
    main()
