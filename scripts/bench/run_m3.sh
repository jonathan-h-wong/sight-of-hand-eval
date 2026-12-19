#!/bin/bash
# Score every method on the M3 held-out sets (40 contact frames each of HO3D, HOI4D, ARCTIC val; gt files from
# sight-of-hand scripts/bench/export_gt_m3.py) from the job outputs in S3, with the DexYCB scorer unchanged.
# Runs locally (CPU, libigl). Rows whose outputs are not there yet are skipped.
#   competitors  m3hb_comp_<ds>: HORT (WiLoR hand), MCC-HO (WiLoR hand), MCC-HO (GT hand) (scripts/bench/jobs/hort.sh)
#   ours         m3hb_<RUN>: eval_pair.py meshes (sight-of-hand eval_m3val.sh --save-every 1), m3hb_<RUN>_mano_<ds>: fits
# Usage: scripts/bench/run_m3.sh WORKDIR   (RUN: m3final; SETS: "ho3d hoi4d arctic")
set -e
D0=${1:?workdir}
cd "$(dirname "$0")/../.."
J=s3://xray-hands/work/b0/jobs; G=s3://xray-hands/eval/m3_heldout_v1; RUN=${RUN:-m3final}
for ds in ${SETS:-ho3d hoi4d arctic}; do
  D=$D0/$ds; mkdir -p $D/preds
  [ -f $D/gt.npz ] || aws s3 cp --quiet $G/$ds/gt.npz $D/gt.npz
  P=()
  if aws s3 ls $J/m3hb_${RUN}_mano_$ds/out/fits/ > /dev/null 2>&1; then
    aws s3 sync --quiet $J/m3hb_$RUN/out/eval_$ds/meshes $D/raw/$RUN/meshes
    aws s3 sync --quiet $J/m3hb_${RUN}_mano_$ds/out/fits $D/raw/$RUN/fits
    python3 scripts/bench/ours/convert.py --gt $D/gt.npz --meshes $D/raw/$RUN/meshes --fits $D/raw/$RUN/fits --row $RUN \
      --out $D/preds
    P+=(--pred "$RUN=$D/preds/$RUN" --pred "${RUN}_raw=$D/preds/${RUN}_raw")
  fi
  for r in hort mccho mccho_gthand; do
    if aws s3 ls $J/m3hb_comp_$ds/out/$r/_summary.json > /dev/null 2>&1; then
      aws s3 sync --quiet $J/m3hb_comp_$ds/out/$r $D/preds/$r
      P+=(--pred "$r=$D/preds/$r")
    fi
  done
  echo "$ds scoring: ${P[*]}"
  python3 scripts/bench/score.py --gt $D/gt.npz "${P[@]}" --out $D/scores
done
