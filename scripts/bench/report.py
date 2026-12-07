"""Benchmark table from score.py rows: frame mean, per-object mean, and each row minus a reference row on the frames
both scored, with 95% bootstrap CIs resampled by sequence (a sequence's 8 views and nearby frames are not independent).

    python scripts/bench/report.py --scores scores/ --ref pair_v1 --out scores/report.md
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LOWER = ("mpjpe", "cd", "err", "max_mm", "vol_mm3", "gap")  # lower is better


def boot(diff, groups, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    g = pd.Series(diff).groupby(np.asarray(groups))
    s, c = g.sum().values, g.count().values
    idx = rng.integers(0, len(s), (n, len(s)))
    return np.percentile(s[idx].sum(1) / c[idx].sum(1), [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = pd.read_parquet(Path(a.scores) / "rows.parquet")
    d["seq"] = d.key.str.split("__").str[:2].str.join("__")
    mets = [c for c in d.columns if "/" in c]
    rows = list(dict.fromkeys(d.row))
    mean = d.groupby("row")[mets].mean().loc[rows]
    pobj = d.groupby(["row", "obj"])[mets].mean().groupby("row").mean().loc[rows]
    lines = [f"# lcd_v1: {d.key.nunique()} frames, {d.seq.nunique()} sequences, {d.obj.nunique()} objects", ""]
    for name, t in (("frame mean", mean), ("per-object mean", pobj)):
        lines += [f"## {name}", "", t.T.round(3).to_markdown(), ""]
    if a.ref in rows:
        x = d.pivot_table(index=["key", "seq"], columns="row", values=mets)
        out = []
        for r in rows:
            if r == a.ref:
                continue
            for m in mets:
                if (m, r) not in x or (m, a.ref) not in x:
                    continue
                v = x[[(m, r), (m, a.ref)]].dropna()
                if not len(v):
                    continue
                diff = (v[(m, r)] - v[(m, a.ref)]).values
                lo, hi = boot(diff, v.index.get_level_values("seq"))
                low = any(k in m.split("/")[1] for k in LOWER)
                lo, hi = (0.0, 0.0) if max(abs(lo), abs(hi)) < 1e-6 else (lo, hi)
                better = (hi < 0) if low else (lo > 0)
                worse = (lo > 0) if low else (hi < 0)
                out.append({"row": r, "metric": m, "n": len(v), "diff": diff.mean(), "ci": f"[{lo:+.3f}, {hi:+.3f}]",
                            "better": r if better else (a.ref if worse else "n.s.")})
        lines += [f"## each row minus {a.ref} (paired, sequence bootstrap)", "",
                  pd.DataFrame(out).round(3).to_markdown(index=False), ""]
    Path(a.out).write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
