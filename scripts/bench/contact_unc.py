"""Contact-map uncertainty from K noise samples of the paired model (pair_v1), and whether it is calibrated.

Samples: seed 42 = the benchmark run (raw meshes, sampled here: 20K hand, 60K object points); other seeds from
eval_pair.py --seeds ... --save-pts 20000 (out/pts/<key>__<row>_s<seed>.npz, metres). Every sample is labelled at
the MANO vertices of the seed-42 fit (contact_map.py's raw labelling: each vertex takes the label of the nearest raw
hand sample), so a vertex is a fixed place on the hand across samples, and the GT map is contact_map.py's.

Per frame (tau = 3 mm unless --tau):
  single    F1 of each sample's map vs GT; mean over samples, and seed 42 alone (the benchmark row)
  ensemble  p(v) = share of samples with vertex v in contact; map p >= 0.5 vs GT
  spread    disagreement = 1 - |vertices all samples call contact| / |vertices any sample calls contact|
Pooled over frames and vertices: GT contact rate per p level (calibration), Brier score, AUROC of p.
Frame level: Spearman of disagreement vs ensemble F1; mean F1 of the most-agreed 25/50/75/100% of frames.

    python scripts/bench/contact_unc.py --gt gt.npz --fit preds/pair_v1 --seed42 raw/pair_v1/meshes --pts pts/ \\
        --row pair_v1 --seeds 43,44,45 --out unc/
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from contact_map import N_OBJ, sample_mesh


def f1(p, g):
    tp = (p & g).sum()
    if not g.any():
        return np.nan
    pr = tp / p.sum() if p.any() else 0.0
    rc = tp / g.sum()
    return 2 * pr * rc / (pr + rc) if pr + rc else 0.0


def auroc(score, y):
    from scipy.stats import rankdata
    r = rankdata(score)
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot_mean(x, groups, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    g = pd.Series(x).groupby(np.asarray(groups))
    s, c = g.sum().values, g.count().values
    idx = rng.integers(0, len(s), (n, len(s)))
    return np.percentile(s[idx].sum(1) / c[idx].sum(1), [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--fit", required=True, help="dir of <key>.npz with hand_v (the seed-42 MANO fit, metres)")
    ap.add_argument("--seed42", required=True, help="dir of <key>__{hand,obj}__<row>.ply (seed 42 raw meshes)")
    ap.add_argument("--pts", required=True, help="dir of <key>__<row>_s<seed>.npz (hand, obj points, metres)")
    ap.add_argument("--row", default="pair_v1")
    ap.add_argument("--seeds", default="43,44,45")
    ap.add_argument("--tau", type=float, default=3.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import trimesh
    z = np.load(a.gt)
    seeds = [int(s) for s in a.seeds.split(",")]
    tau = a.tau
    rows, pooled_p, pooled_g, pooled_d, pooled_s = [], [], [], [], []
    for i, k in enumerate(z["keys"]):
        fs = [Path(a.pts) / f"{k}__{a.row}_s{s}.npz" for s in seeds]
        if not all(f.exists() for f in fs):
            continue
        P = z["obj_pose"][i]
        c = z["ycb"][i]
        ov = (z[f"ycb_{c}_v"] @ P[:, :3].T + P[:, 3]) * 1000
        g = cKDTree(sample_mesh(ov, z[f"ycb_{c}_f"], N_OBJ, 1)).query(z["hand_v"][i] * 1000)[0] <= tau
        if not g.any():
            continue
        hv = np.load(Path(a.fit) / f"{k}.npz")["hand_v"] * 1000
        samples = []
        mh = trimesh.load(Path(a.seed42) / f"{k}__hand__{a.row}.ply", process=False)
        mo = trimesh.load(Path(a.seed42) / f"{k}__obj__{a.row}.ply", process=False)
        samples.append((sample_mesh(np.asarray(mh.vertices) * 1000, np.asarray(mh.faces), 20000, 5),
                        sample_mesh(np.asarray(mo.vertices) * 1000, np.asarray(mo.faces), 60000, 6)))
        for f in fs:
            q = np.load(f)
            samples.append((q["hand"].astype(np.float64) * 1000, q["obj"].astype(np.float64) * 1000))
        D = []
        for hp, op in samples:
            D.append(cKDTree(op).query(hp)[0][cKDTree(hp).query(hv)[1]])
        D = np.stack(D)  # (K, 778)
        C = D <= tau
        p = C.mean(0)
        anyc, allc = C.any(0), C.all(0)
        single = [f1(c_, g) for c_ in C]
        rows.append({"key": k, "obj": int(c), "f1_seed42": single[0], "f1_single_mean": float(np.mean(single)),
                     "f1_ens": f1(p >= 0.5, g), "f1_median_d": f1(np.median(D, 0) <= tau, g),
                     "disagree": 1 - allc.sum() / anyc.sum() if anyc.any() else np.nan,
                     "fit_to_raw_mm": float(cKDTree(samples[0][0]).query(hv)[0].mean()),
                     "n_gt": int(g.sum()), "n_pred_any": int(anyc.sum())})
        pooled_p.append(p); pooled_g.append(g); pooled_d.append(np.median(D, 0)); pooled_s.append(C[0])
        if len(rows) % 25 == 0:
            print(len(rows), k, flush=True)
    df = pd.DataFrame(rows)
    df["seq"] = df.key.str.split("__").str[:2].str.join("__")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "rows.parquet")
    P_, G_, Dm, S_ = (np.concatenate(v) for v in (pooled_p, pooled_g, pooled_d, pooled_s))
    K = len(seeds) + 1
    L = [f"# contact-map uncertainty: {len(df)} frames, {df.seq.nunique()} sequences, K = {K} samples, tau = {tau:g} mm",
         "", "## frame-level contact-map F1 (mean over frames)", ""]
    for c_ in ("f1_seed42", "f1_single_mean", "f1_ens", "f1_median_d"):
        lo, hi = boot_mean(df[c_].values, df.seq)
        L.append(f"- {c_}: {df[c_].mean():.3f} [{lo:.3f}, {hi:.3f}]")
    d = (df.f1_ens - df.f1_seed42).values
    lo, hi = boot_mean(d, df.seq)
    L += [f"- ensemble minus seed 42: {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]",
          f"- fit-to-raw distance (mean over vertices, the labelling's transfer error): median {df.fit_to_raw_mm.median():.2f} mm",
          "", "## calibration (all vertices pooled)", "", "| p (share of samples in contact) | vertices | GT contact rate |",
          "|---|---|---|"]
    for lv in np.round(np.arange(K + 1) / K, 3):
        m = np.isclose(P_, lv)
        L.append(f"| {lv:.2f} | {m.sum()} | {G_[m].mean():.3f} |" if m.any() else f"| {lv:.2f} | 0 | - |")
    L += ["", f"- Brier (p): {np.mean((P_ - G_) ** 2):.4f}; Brier of seed 42's 0/1 map: {np.mean(S_ != G_):.4f}",
          f"- AUROC of p for GT contact: {auroc(P_, G_):.3f}; of -median distance: {auroc(-Dm, G_):.3f}", "",
          "| median predicted hand-object distance over samples (mm) | vertices | GT contact rate |", "|---|---|---|"]
    for lo_, hi_ in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, np.inf)):
        m = (Dm >= lo_) & (Dm < hi_)
        L.append(f"| {lo_:g}-{hi_:g} | {m.sum()} | {G_[m].mean():.3f} |" if m.any() else f"| {lo_:g}-{hi_:g} | 0 | - |")
    L.append("")
    ok = df.dropna(subset=["disagree", "f1_ens"])
    rho, pv = spearmanr(ok.disagree, ok.f1_ens)
    L += ["## does disagreement flag bad frames?", "", f"- Spearman(disagreement, ensemble F1) = {rho:.3f} (p = {pv:.1e})",
          "", "| frames kept (most agreed first) | mean ensemble F1 | mean seed-42 F1 |", "|---|---|---|"]
    o = ok.sort_values("disagree")
    for q in (0.25, 0.5, 0.75, 1.0):
        s = o.iloc[:max(1, int(round(q * len(o))))]
        L.append(f"| {int(q * 100)}% ({len(s)}) | {s.f1_ens.mean():.3f} | {s.f1_seed42.mean():.3f} |")
    txt = "\n".join(L)
    (out / "report.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
