"""HOISDF preds.npz (scripts/bench/hoisdf/dump.py) -> scorer npz, one per frame of the common split.

Hand: HOISDF's MANO vertices are root-relative; placed at the GT wrist it was given (pred - pred wrist + GT wrist), so
its translation is the GT one (the scorer's wrist alignment makes this moot for the hand metrics, not for contact).
Object: HOISDF regresses a 6-DoF pose of the known YCB template (rotation axis-angle, camera translation); the full
DexYCB model of that class (gt.npz ycb_<cls>_v/f, the mesh the GT is scored on) posed with it, as their own metric
does with the simplified template (template @ R^T + t).
Order check: their GT joints (gt_joints_rr + hand_root) must sit on our GT label joints; frames over 20 mm are dropped
and reported (would mean a sample-order mismatch).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--frames", required=True, help="split frames.parquet (key <-> hoisdf_id)")
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    z, p = np.load(a.gt), np.load(a.preds)
    fr = pd.read_parquet(a.frames).set_index("key")
    row = {str(s): i for i, s in enumerate(p["ids"])}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {"n": 0, "missing": [], "order_fail": [], "gt_dev_mm": []}
    for gi, k in enumerate(z["keys"]):
        i = row.get(fr.loc[k, "hoisdf_id"])
        if i is None:
            stats["missing"].append(str(k))
            continue
        root = p["hand_root"][i]
        dev = np.linalg.norm(p["gt_joints_rr"][i] + root - z["joints"][gi], axis=-1).mean() * 1000
        stats["gt_dev_mm"].append(float(dev))
        if dev > 20:
            stats["order_fail"].append(str(k))
            continue
        hv = p["mano_verts"][i] - p["mano_joints"][i, 0] + root
        hj = p["mano_joints"][i] - p["mano_joints"][i, 0] + root
        c = int(p["obj_cls"][i])
        assert c == int(z["ycb"][gi]), (k, c, z["ycb"][gi])
        R = cv2.Rodrigues(p["obj_rot"][i].astype(np.float64))[0]
        ov = z[f"ycb_{c}_v"] @ R.T + p["obj_t"][i]
        np.savez(out / f"{k}.npz", hand_v=hv.astype(np.float32), hand_j_mano=hj.astype(np.float32),
                 obj_v=ov.astype(np.float32), obj_f=z[f"ycb_{c}_f"])
        stats["n"] += 1
    d = np.array(stats.pop("gt_dev_mm"))
    stats["gt_dev_mm_median"] = float(np.median(d)) if len(d) else None
    stats["gt_dev_mm_max"] = float(d.max()) if len(d) else None
    print(json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in stats.items()}))
    json.dump(stats, open(out / "_convert.json", "w"), indent=1)


if __name__ == "__main__":
    main()
