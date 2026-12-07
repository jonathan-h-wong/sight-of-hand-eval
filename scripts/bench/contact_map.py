"""Predicted contact map vs the GT contact map, per MANO vertex: the relational contact test.

score.py's contact metrics score each part's surface inside the GT contact region, one part at a time. They do not
check that the predicted hand touches the predicted object where the GT hand touches the GT object. This does.

Per frame, on the 778 MANO hand vertices (every method's hand is a MANO mesh, so vertex v is the same anatomical
point in the GT and in each prediction; no alignment is involved, and a shared translation error cannot change it):
  GT contact      vertex within tau of the GT object surface (50K samples of the posed YCB mesh)
  pred contact    predicted vertex within tau of the PREDICTED object surface (50K samples of a mesh, or the
                  method's point cloud as given)
  scores          precision, recall, F1, IoU of the predicted contact vertex set vs the GT set; gap = median distance
                  of the predicted hand to the predicted object over the GT contact vertices (0 = touching where it
                  should); region scores: each of thumb, index, middle, ring, little and palm is "in contact" when
                  >= 5 of its vertices are, then precision / recall / F1 / accuracy over the 6 regions
  frames without a GT contact vertex at tau get NaN (recall undefined) and are left out of the means.
Unsigned distances throughout (point-cloud objects have no inside): a hand vertex deeper than tau inside the object
counts as not in contact, for the GT and every prediction alike.
A hand given as raw surface samples (hand_pts, e.g. pair_v1_raw) is labelled at a MANO mesh of the same method
(--vertex-of ROW): each vertex takes the label of its nearest raw sample.

    python scripts/bench/contact_map.py --gt gt.npz --pred pair_v1=preds/pair_v1 --pred hort=preds/hort \\
        --pred pair_v1_raw=preds/pair_v1_raw --vertex-of pair_v1_raw=pair_v1 --out contact/
Writes rows.parquet (key, row, obj, cmap/... per tau) and means.csv; scripts/bench/report.py reads the rows.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from score import sample_mesh

TAUS = (2.0, 3.0, 5.0)
N_OBJ = 50000
MIN_REGION = 5
REGIONS = ("thumb", "index", "middle", "ring", "little", "palm")


def regions_of(V, J):
    """MANO vertex -> region index (REGIONS), from one hand pose: nearest bone segment. J: 21 joints, DexYCB order
    (0 wrist; thumb 1-4, index 5-8, middle 9-12, ring 13-16, little 17-20). Finger bones from the MCP (thumb: from
    the wrist) out; palm bones wrist -> MCP of index..little."""
    segs, lab = [], []
    for f in range(5):
        a = 1 + 4 * f
        chain = ([0] if f == 0 else []) + [a, a + 1, a + 2, a + 3]
        for u, w in zip(chain[:-1], chain[1:]):
            segs.append((u, w)); lab.append(f)
        if f > 0:
            segs.append((0, a)); lab.append(5)
    A, B = J[[s[0] for s in segs]], J[[s[1] for s in segs]]
    d = B - A
    t = np.clip(((V[:, None] - A[None]) * d[None]).sum(-1) / (d ** 2).sum(-1)[None], 0, 1)
    dist = np.linalg.norm(V[:, None] - (A[None] + t[..., None] * d[None]), axis=-1)
    return np.asarray(lab)[dist.argmin(1)]


def map_scores(pred_d, gt_d, reg, tau):
    g, p = gt_d <= tau, pred_d <= tau
    if not g.any():
        return {}
    tp = (g & p).sum()
    prec = tp / p.sum() if p.any() else 0.0
    rec = tp / g.sum()
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    gr = np.array([(g & (reg == r)).sum() >= MIN_REGION for r in range(6)])
    pr = np.array([(p & (reg == r)).sum() >= MIN_REGION for r in range(6)])
    rtp = (gr & pr).sum()
    rp = rtp / pr.sum() if pr.any() else 0.0
    rr = rtp / gr.sum() if gr.any() else np.nan
    t = f"cmap@{tau:g}/"
    return {t + "precision": prec, t + "recall": rec, t + "f1": f1, t + "iou": tp / (g | p).sum(),
            t + "n_gt": int(g.sum()), t + "n_pred": int(p.sum()),
            t + "region_precision": rp, t + "region_recall": rr,
            t + "region_f1": (2 * rp * rr / (rp + rr) if (rp + rr) else 0.0) if gr.any() else np.nan,
            t + "region_acc": float((gr == pr).mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", action="append", required=True, help="ROW=DIR (one npz per key, metres)")
    ap.add_argument("--vertex-of", action="append", default=[], help="RAWROW=MANOROW: label RAWROW's samples at "
                    "MANOROW's MANO vertices")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    z = np.load(a.gt)
    keys = list(z["keys"])
    reg = regions_of(z["hand_v"][0], z["joints_reg"][0])
    vof = dict(s.split("=", 1) for s in a.vertex_of)
    dirs = dict(s.split("=", 1) for s in a.pred)
    rows = []
    for i, k in enumerate(keys):
        P = z["obj_pose"][i]
        c = z["ycb"][i]
        ov = (z[f"ycb_{c}_v"] @ P[:, :3].T + P[:, 3]) * 1000
        gt_d = cKDTree(sample_mesh(ov, z[f"ycb_{c}_f"], N_OBJ, 1)).query(z["hand_v"][i] * 1000)[0]
        base = {"key": k, "obj": int(c), "gt_min_mm": float(gt_d.min())}
        for row, d in dirs.items():
            f = Path(d) / f"{k}.npz"
            if not f.exists():
                continue
            p = np.load(f)
            obj = (sample_mesh(p["obj_v"] * 1000, p["obj_f"], N_OBJ, 1) if "obj_v" in p else p["obj_pts"] * 1000)
            tree = cKDTree(obj)
            if "hand_v" in p:
                pred_d = tree.query(p["hand_v"] * 1000)[0]
            else:  # raw samples: label at the MANO vertices of vof[row]
                hp = p["hand_pts"] * 1000
                hv = np.load(Path(dirs[vof[row]]) / f"{k}.npz")["hand_v"] * 1000
                pred_d = tree.query(hp)[0][cKDTree(hp).query(hv)[1]]
            r = {**base, "row": row}
            g = gt_d[gt_d <= 3.0]
            r["cmap/gap_mm"] = float(np.median(pred_d[gt_d <= 3.0])) if len(g) else np.nan
            for tau in TAUS:
                r.update(map_scores(pred_d, gt_d, reg, tau))
            rows.append(r)
        if i % 50 == 0:
            print(i, k, flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out / "rows.parquet")
    m = df.groupby("row")[[c for c in df.columns if c.startswith("cmap")]].mean().loc[list(dirs)]
    m.T.to_csv(out / "means.csv")
    print(m.T.round(3).to_string())


if __name__ == "__main__":
    main()
