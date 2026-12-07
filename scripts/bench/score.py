"""Score hand-object predictions on the DexYCB common benchmark split, one protocol for every method.

Inputs
  --gt     gt.npz of the split (sight-of-hand scripts/bench/export_gt.py; s3://xray-hands/eval/dexycb/benchmarks/lcd_v1/)
  --pred   ROW=DIR (repeatable). DIR/<key>.npz per frame, metres, the method's own camera frame:
             hand_v (778,3) MANO-topology hand vertices      or  hand_pts (M,3) hand surface points
             hand_j (21,3) joints in DexYCB order (optional; else regressor joints of hand_v, as the GT)
             obj_v (V,3) + obj_f (F,3) object mesh           or  obj_pts (M,3) object surface points
           A frame with no file counts as a failure (listed in the summary, excluded from means, not imputed).

Protocol (all mm). Wrist alignment: the prediction is translated so its wrist lands on the GT wrist (MANO joint 0),
the same shift for hand and object. This removes each method's absolute placement (HOISDF and gSDF are given the GT
root; HORT and MCC-HO place via a hand estimator's weak camera), and keeps the hand-object relation each predicted.
  hand    mpjpe (wrist-aligned, 21 joints), pa_mpjpe (similarity Procrustes), cd (symmetric chamfer, mean of both
          directions, 10K samples each), f@5, f@10
  obj     cd, f@5, f@10 (10K samples each)
  contact the GT contact region (GT samples of a part within 5 mm of the other part's GT surface):
          err (mean distance from the contact region to the predicted part), f@2, f@5 (sight-of-hand
          sight_of_hand/pair/contact.py, copied here); for hand and object
  pen     penetration of the predicted hand into the predicted object (mesh objects only), hoiaudit's metric (the
          clean-subset criterion): max depth and volume, subdivided MANO surface, fast winding number
GT joints: MANO joint regressor on the GT vertices + tips (gt.npz joints_reg), so the joint definition is the same for
every method with a MANO hand; methods that output joints directly are also scored against DexYCB's label joints
(hand/mpjpe_label).

    python scripts/bench/score.py --gt gt.npz --pred ours=preds/ours --pred hoisdf=preds/hoisdf --out scores/
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

N_SAMP = 10000
TAUS = (5.0, 10.0)


def sample_mesh(V, F, n, seed):
    rng = np.random.default_rng(seed)
    a = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    f = rng.choice(len(F), n, p=a / a.sum())
    u, v = rng.random(n), rng.random(n)
    s = u + v > 1
    u[s], v[s] = 1 - u[s], 1 - v[s]
    T = V[F[f]]
    return T[:, 0] + u[:, None] * (T[:, 1] - T[:, 0]) + v[:, None] * (T[:, 2] - T[:, 0])


def sample_pts(P, n, seed):
    if len(P) <= n:
        return P
    return P[np.random.default_rng(seed).choice(len(P), n, replace=False)]


def surf_scores(P, G, prefix):
    d_pg, d_gp = cKDTree(G).query(P)[0], cKDTree(P).query(G)[0]
    out = {f"{prefix}cd": float((d_pg.mean() + d_gp.mean()) / 2)}
    for t in TAUS:
        p, r = (d_pg <= t).mean(), (d_gp <= t).mean()
        out[f"{prefix}f@{t:g}"] = float(2 * p * r / (p + r)) if p + r else 0.0
    return out


def contact_scores(P, G, in_contact, taus=(2.0, 5.0), prefix="contact/"):
    """sight-of-hand sight_of_hand/pair/contact.py: recall over the GT contact region, precision over predicted samples
    whose nearest GT sample is in it."""
    out = {}
    if not in_contact.any() or len(P) == 0:
        return {**{f"{prefix}f@{t:g}": np.nan for t in taus}, f"{prefix}err": np.nan}
    d_c = cKDTree(P).query(G[in_contact])[0]
    d_p, j = cKDTree(G).query(P)
    near = in_contact[j]
    out[f"{prefix}err"] = float(d_c.mean())
    for t in taus:
        r = float((d_c <= t).mean())
        p = float((d_p[near] <= t).mean()) if near.any() else 0.0
        out[f"{prefix}f@{t:g}"] = 2 * p * r / (p + r) if p + r else 0.0
    return out


def pa_mpjpe(P, G):
    mp, mg = P.mean(0), G.mean(0)
    p, g = P - mp, G - mg
    U, S, Vt = np.linalg.svd(p.T @ g)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (p ** 2).sum()
    return float(np.linalg.norm(s * p @ R - g, axis=1).mean())


def pen_depth(hv, V, F, hs):
    """hoiaudit's penetration (the clean-subset criterion): max depth (mm) of the 1x-subdivided hand surface inside
    the object, fast winding number sign. hv, V in mm, same frame."""
    from hoiaudit import metrics
    r = metrics.penetration_metrics(hs, hv[None], [metrics.Part(V, F)], None)
    return float(r["pen_max_mm"][0]), float(r["pen_vol_mm3"][0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-pen", action="store_true")
    a = ap.parse_args()
    z = np.load(a.gt)
    keys = list(z["keys"])
    R, tips, perm, mf = z["J_regressor"], z["tips"], z["perm"], z["mano_f"]

    def joints_of(V):
        return np.r_[R @ V, V[tips]][perm]

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from hoiaudit import metrics
    hsurf = metrics.HandSurface(mf)
    gt = {}
    for i, k in enumerate(keys):
        P = z["obj_pose"][i]
        ov, of_ = z[f"ycb_{z['ycb'][i]}_v"] @ P[:, :3].T + P[:, 3], z[f"ycb_{z['ycb'][i]}_f"]
        hs = sample_mesh(z["hand_v"][i] * 1000, mf, N_SAMP, 0)
        os_ = sample_mesh(ov * 1000, of_, N_SAMP, 1)
        gt[k] = {"hand_s": hs, "obj_s": os_, "jr": z["joints_reg"][i] * 1000, "jl": z["joints"][i] * 1000,
                 "ch": cKDTree(os_).query(hs)[0] < 5.0, "co": cKDTree(hs).query(os_)[0] < 5.0}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, summ = [], {}
    for spec in a.pred:
        row, d = spec.split("=", 1)
        miss = []
        for i, k in enumerate(keys):
            f = Path(d) / f"{k}.npz"
            if not f.exists():
                miss.append(k)
                continue
            p = np.load(f)
            g = gt[k]
            hv = p["hand_v"] * 1000 if "hand_v" in p else None
            hj = p["hand_j"] * 1000 if "hand_j" in p else (joints_of(hv) if hv is not None else None)
            r = {"key": k, "row": row, "obj": int(z["ycb"][i])}
            if hj is None:
                miss.append(k)
                continue
            t = g["jr"][0] - hj[0]
            hj = hj + t
            r["hand/mpjpe"] = float(np.linalg.norm(hj - g["jr"], axis=1).mean())
            r["hand/pa_mpjpe"] = pa_mpjpe(hj, g["jr"])
            if "hand_j" in p:
                tl = g["jl"][0] - (p["hand_j"][0] * 1000)
                r["hand/mpjpe_label"] = float(np.linalg.norm(p["hand_j"] * 1000 + tl - g["jl"], axis=1).mean())
            hs = (sample_mesh(hv, mf, N_SAMP, 2) if hv is not None else sample_pts(p["hand_pts"] * 1000, N_SAMP, 2)) + t
            r.update(surf_scores(hs, g["hand_s"], "hand/"))
            r.update(contact_scores(hs, g["hand_s"], g["ch"], prefix="contact_hand/"))
            if "obj_v" in p:
                ov = p["obj_v"] * 1000 + t
                os_ = sample_mesh(ov, p["obj_f"], N_SAMP, 3)
            else:
                ov = None
                os_ = sample_pts(p["obj_pts"] * 1000, N_SAMP, 3) + t
            r.update(surf_scores(os_, g["obj_s"], "obj/"))
            r.update(contact_scores(os_, g["obj_s"], g["co"], prefix="contact_obj/"))
            if not a.no_pen and ov is not None and hv is not None:
                r["pen/max_mm"], r["pen/vol_mm3"] = pen_depth(hv + t, ov, p["obj_f"], hsurf)
            rows.append(r)
        summ[row] = {"scored": len(keys) - len(miss), "missing": miss[:50], "n_missing": len(miss)}
        print(row, summ[row]["scored"], "scored,", len(miss), "missing", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out / "rows.parquet")
    m = df.groupby("row").mean(numeric_only=True).drop(columns="obj")
    mo = df.groupby(["row", "obj"]).mean(numeric_only=True).groupby("row").mean()  # each object weighted equally
    m.round(3).to_csv(out / "means.csv")
    mo.round(3).to_csv(out / "means_per_object.csv")
    json.dump(summ, open(out / "summary.json", "w"), indent=1)
    print(m.T.round(2).to_string())


if __name__ == "__main__":
    main()
