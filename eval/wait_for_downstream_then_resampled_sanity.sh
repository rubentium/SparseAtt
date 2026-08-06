#!/bin/bash
set -u

BASE=/mloscratch/homes/navasard/sparse
REPO="$BASE/SparseAtt"
DOWNSTREAM_LOG="$REPO/eval/results/L1_2B_DOWNSTREAM/dispatcher.log"
SANITY_LOG="$REPO/eval/results/RESAMPLED_30K_SANITY_20260722/dispatcher.log"

mkdir -p "$(dirname "$SANITY_LOG")"

while true; do
  if grep -Fq "COMPLETE downstream_jobs=42 failed=[]" "$DOWNSTREAM_LOG" 2>/dev/null; then
    break
  fi
  if grep -Fq "COMPLETE downstream_jobs=42 failed=[" "$DOWNSTREAM_LOG" 2>/dev/null &&
     ! grep -Fq "COMPLETE downstream_jobs=42 failed=[]" "$DOWNSTREAM_LOG" 2>/dev/null; then
    echo "Downstream queue completed with failures; sanity rerun not launched." >> "$SANITY_LOG"
    exit 1
  fi
  sleep 30
done

cd "$REPO" || exit 1
exec /mloscratch/homes/navasard/conda/bin/python3.13 \
  eval/run_resampled_30k_sanity.py --gpus 0,1,2,3 >> "$SANITY_LOG" 2>&1
