"""DexYCB common evaluation split ("lcd"): the frames every compared method is scored on.

A frame (sequence, frame, camera) is in the split when it is in all of:
  gSDF      dexycb_test_s0.json (raw/baselines/gsdf_data), the s0 test list gSDF, HORT and MCC-HO report on
  HOISDF    dex_ycb_s0_test_data_cut.json (raw/hoisdf/annotations.zip), HOISDF's s0 test list
  clean     right-hand grounded contact frames of eval/dexycb/grounded_v1/<--tag> (penetration <= 1 mm, gap <= 2 mm)
All three are s0 test, right hand. The list is frozen before any method runs.

Output (--out, published with --publish to s3://xray-hands/eval/dexycb/benchmarks/lcd_v1/):
  frames.parquet   seq (date-subject/seq), serial, frame, key (sight-of-hand B0 key), gsdf_id, hoisdf_id, audit columns
  keys.txt         B0 keys (subject__seq__serial__frame06)
  summary.json

    python scripts/bench/lcd_split.py --out out/lcd_v1 --publish
"""
import argparse
import io
import json
import subprocess
import zipfile
from pathlib import Path

import pandas as pd

B = "s3://xray-hands"


def s3_bytes(uri):
    return subprocess.run(["aws", "s3", "cp", "--quiet", uri, "-"], check=True, capture_output=True).stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="original_pen1_gap2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/tmp/lcd_work", help="cache for the 1.2 GB HOISDF annotation zip")
    ap.add_argument("--publish", action="store_true")
    a = ap.parse_args()
    out, work = Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    g = json.loads(s3_bytes(f"{B}/raw/baselines/gsdf_data/dexycb_json/dexycb/dexycb_test_s0.json"))
    gs = {}
    for im in g["images"]:  # "<subject idx>_<date>_<time>_<serial>_<frame>"
        seq, serial, fr = im["file_name"].split("_", 1)[1].rsplit("_", 2)
        gs[(seq, serial, int(fr))] = im["id"]

    z = work / "annotations.zip"
    if not z.exists():
        subprocess.run(["aws", "s3", "cp", "--quiet", f"{B}/raw/hoisdf/annotations.zip", str(z)], check=True)
    with zipfile.ZipFile(z) as zf:
        h = json.loads(zf.read("annotation_folder/dex_ycb_s0_test_data_cut.json"))
    hs = {}
    for hid, v in h.items():
        subj_seq, serial, fn = v["color_file"].rsplit("/", 2)
        seq = subj_seq.split("/")[1]
        hs[(seq, serial, int(fn[6:12]))] = (hid, subj_seq, v["mano_side"])

    c = pd.read_parquet(io.BytesIO(s3_bytes(f"{B}/eval/dexycb/grounded_v1/{a.tag}/index.parquet")))
    c = c[(c.hand == "right") & c.grounded & c.contact]
    clean = {(s.split("/")[1], int(f)): i for i, (s, f) in enumerate(zip(c.seq, c.frame))}

    rows = []
    for k in sorted(set(gs) & set(hs)):
        seq, serial, fr = k
        if (seq, fr) not in clean or hs[k][2] != "right":
            continue
        r = c.iloc[clean[(seq, fr)]]
        subj_seq = hs[k][1]
        rows.append({"seq": subj_seq, "serial": serial, "frame": fr,
                     "key": f"{subj_seq.replace('/', '__')}__{serial}__{fr:06d}",
                     "gsdf_id": gs[k], "hoisdf_id": hs[k][0], "grasp_obj": r.grasp_obj,
                     "pen_max_mm": r.pen_max_mm, "min_sd_mm": r.min_sd_mm})
    df = pd.DataFrame(rows)
    df.to_parquet(out / "frames.parquet")
    (out / "keys.txt").write_text("\n".join(df.key) + "\n")
    summ = {"tag": a.tag, "gsdf": len(gs), "hoisdf": len(hs), "gsdf_and_hoisdf": len(set(gs) & set(hs)),
            "clean_right_poses": len(clean), "views": len(df), "poses": int(df[["seq", "frame"]].drop_duplicates().shape[0]),
            "sequences": int(df.seq.nunique()), "objects": df.grasp_obj.value_counts().to_dict()}
    json.dump(summ, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))
    if a.publish:
        subprocess.run(["aws", "s3", "sync", "--quiet", str(out), f"{B}/eval/dexycb/benchmarks/lcd_v1/"], check=True)


if __name__ == "__main__":
    main()
