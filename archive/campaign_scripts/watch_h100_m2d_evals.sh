#!/usr/bin/env bash
set -u

BASE=/mloscratch/homes/navasard/sparse
REPO="$BASE/SparseAtt"
CHECKPOINT="$BASE/checkpoints/l8k1_2b_mixed_to_dense_10pct/run_20260730_130654/checkpoint-50462"
TRAIN_PATTERN='train_dense_to_mixed_exact.py.*mixed_to_dense_10pct_6gpu_h100_20260730.json'
JOBFILE="$REPO/eval/results/MIXED_TO_DENSE_SPLIT_20260730/h100_priority.json"
LOG="$BASE/checkpoints/mixed_to_dense_h100_priority_eval_20260730.log"

echo "$(date -Is) waiting for Mixed-to-Dense 10% completion" >> "$LOG"
while pgrep -f "$TRAIN_PATTERN" >/dev/null; do
  sleep 30
done

if [[ ! -s "$CHECKPOINT/model.pt" ||
      ! -s "$CHECKPOINT/training_state.pt" ]]; then
  echo "$(date -Is) missing complete 10% checkpoint; not launching" >> "$LOG"
  exit 1
fi

echo "$(date -Is) launching H100 priority shard" >> "$LOG"
exec /mloscratch/homes/navasard/conda/bin/python3.13 \
  "$REPO/run_eval_jobfile.py" "$JOBFILE" \
  --gpus 0,1,2,3,4,5 --max-attempts 1 >> "$LOG" 2>&1
