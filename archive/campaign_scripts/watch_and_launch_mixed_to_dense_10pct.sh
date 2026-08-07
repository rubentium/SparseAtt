#!/usr/bin/env bash
set -u

BASE=/mloscratch/homes/navasard/sparse
CURRENT_ROOT="$BASE/checkpoints/l8k1_2b_mixed_to_dense_20pct"
CURRENT_PATTERN='train_dense_to_mixed_exact.py.*mixed_to_dense_20pct_6gpu_h100_20260730.json'
LAUNCHER="$BASE/checkpoints/launch_mixed_to_dense_10pct_6gpu_h100.sh"
WATCH_LOG="$BASE/checkpoints/mixed_to_dense_10pct_autolauncher_20260730.log"
TRAIN_LOG="$BASE/checkpoints/mixed_to_dense_10pct_6gpu_h100_20260730.log"

echo "$(date -Is) waiting for Mixed-to-Dense 20% completion" >> "$WATCH_LOG"
while pgrep -f "$CURRENT_PATTERN" >/dev/null; do
  sleep 60
done

final_checkpoint=$(
  find "$CURRENT_ROOT" -mindepth 2 -maxdepth 2 \
    -type d -name checkpoint-50462 -print 2>/dev/null |
    sort | tail -1
)
if [[ -z "$final_checkpoint" ||
      ! -s "$final_checkpoint/model.pt" ||
      ! -s "$final_checkpoint/training_state.pt" ]]; then
  echo "$(date -Is) 20% run exited without a complete checkpoint-50462" \
    >> "$WATCH_LOG"
  exit 1
fi

echo "$(date -Is) launching Mixed-to-Dense 10% after $final_checkpoint" \
  >> "$WATCH_LOG"
exec "$LAUNCHER" >> "$TRAIN_LOG" 2>&1
