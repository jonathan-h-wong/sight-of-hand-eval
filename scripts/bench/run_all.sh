#!/bin/bash
# Score every method on the DexYCB common split (lcd_v1) from the job outputs in S3. Runs locally (CPU, libigl).
# Usage: scripts/bench/run_all.sh WORKDIR   (rows whose outputs are not there yet are skipped)
set -e
D=${1:?workdir}; mkdir -p $D/preds
cd "$(dirname "$0")/../.."
J=s3://xray-hands/work/b0/jobs; SPLIT=s3://xray-hands/eval/dexycb/benchmarks/lcd_v1; RUN=${RUN:-pair_v1}
[ -f $D/gt.npz ] || aws s3 cp --quiet $SPLIT/gt.npz $D/gt.npz
[ -f $D/frames.parquet ] || aws s3 cp --quiet $SPLIT/frames.parquet $D/frames.parquet
P=()
# ours: eval meshes (4 shards) + MANO fits
if aws s3 ls $J/bench_${RUN}_mano/out/fits/ > /dev/null 2>&1; then
  for i in ${SHARDS:-0a 0b 1 2 3}; do aws s3 sync --quiet $J/bench_${RUN}_$i/out/eval_$RUN/meshes $D/raw/$RUN/meshes; done
  aws s3 sync --quiet $J/bench_${RUN}_mano/out/fits $D/raw/$RUN/fits
  python3 scripts/bench/ours/convert.py --gt $D/gt.npz --meshes $D/raw/$RUN/meshes --fits $D/raw/$RUN/fits --row $RUN \
    --out $D/preds
  P+=(--pred "$RUN=$D/preds/$RUN" --pred "${RUN}_raw=$D/preds/${RUN}_raw")
fi
# HOISDF
if aws s3 ls $J/bench_hoisdf/out/hoisdf/preds.npz > /dev/null 2>&1; then
  aws s3 cp --quiet $J/bench_hoisdf/out/hoisdf/preds.npz $D/raw/hoisdf/preds.npz
  aws s3 cp --quiet $J/bench_hoisdf/out/hoisdf/summary.json $D/raw/hoisdf/summary.json || true
  python3 scripts/bench/hoisdf/convert.py --gt $D/gt.npz --frames $D/frames.parquet --preds $D/raw/hoisdf/preds.npz \
    --out $D/preds/hoisdf
  P+=(--pred "hoisdf=$D/preds/hoisdf")
fi
# HORT, MCC-HO (WiLoR hand), MCC-HO (GT hand): already one scorer npz per frame
for jr in bench_hort:hort bench_mccho:mccho bench_mccho_gt:mccho_gthand; do j=${jr%%:*}; r=${jr#*:}
  if aws s3 ls $J/$j/out/$r/_summary.json > /dev/null 2>&1; then
    aws s3 sync --quiet $J/$j/out/$r $D/preds/$r
    P+=(--pred "$r=$D/preds/$r")
  fi
done
echo "scoring: ${P[*]}"
python3 scripts/bench/score.py --gt $D/gt.npz "${P[@]}" --out $D/scores
