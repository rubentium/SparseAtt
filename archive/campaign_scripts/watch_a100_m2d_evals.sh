#!/usr/bin/env bash
set -u

BASE=/mloscratch/homes/navasard/sparse
REPO="$BASE/SparseAtt"
CHECKPOINT="$BASE/checkpoints/l8k1_2b_mixed_to_dense_10pct/run_20260730_130654/checkpoint-50462"
PRIMARY="$REPO/eval/results/MIXED_TO_DENSE_SPLIT_20260730/a100_primary.json"
RECOVERY="$REPO/eval/results/MIXED_TO_DENSE_SPLIT_20260730/h100_priority.json"
LOG="$BASE/checkpoints/mixed_to_dense_a100_eval_20260730.log"

echo "$(date -Is) waiting for Mixed-to-Dense 10% checkpoint" >> "$LOG"
while [[ ! -s "$CHECKPOINT/model.pt" ||
         ! -s "$CHECKPOINT/training_state.pt" ]]; do
  sleep 30
done

echo "$(date -Is) launching A100 primary shard" >> "$LOG"
/mloscratch/homes/navasard/conda/bin/python3.13 \
  "$REPO/run_eval_jobfile.py" "$PRIMARY" \
  --gpus 0,1,2,3 --max-attempts 2 >> "$LOG" 2>&1
primary_status=$?
echo "$(date -Is) primary shard exited $primary_status; recovering H100 shard" \
  >> "$LOG"

/mloscratch/homes/navasard/conda/bin/python3.13 \
  "$REPO/run_eval_jobfile.py" "$RECOVERY" \
  --gpus 0,1,2,3 --max-attempts 2 >> "$LOG" 2>&1
recovery_status=$?
echo "$(date -Is) recovery shard exited $recovery_status" >> "$LOG"

if [[ "$primary_status" -ne 0 || "$recovery_status" -ne 0 ]]; then
  exit 1
fi
