#!/usr/bin/env bash
set -euo pipefail

BASE=/mloscratch/homes/navasard/sparse
REPO="$BASE/SparseAtt"
FINAL_CHECKPOINT="$BASE/checkpoints/l8k1_2b_mixed_to_dense_20pct_seed43/run_20260731_073150/checkpoint-50462/model.pt"
CONFIG="$REPO/configs/mixed_to_dense_10pct_seed43_4gpu_h100_20260731.json"
LOG="$BASE/checkpoints/mixed_to_dense_10pct_seed43_4gpu_h100_20260731.log"
WATCH_LOG="$BASE/checkpoints/watch_m2d20_then_launch_m2d10_seed43_20260731.log"
PID_FILE="$BASE/checkpoints/mixed_to_dense_10pct_seed43_4gpu_h100_20260731.pid"

echo "$$" > "$PID_FILE"
printf '%s waiting for %s\n' "$(date -u +%FT%TZ)" "$FINAL_CHECKPOINT" >> "$WATCH_LOG"
while [[ ! -s "$FINAL_CHECKPOINT" ]]; do
  sleep 30
done

printf '%s M2D20 complete; launching M2D10 seed43\n' \
  "$(date -u +%FT%TZ)" >> "$WATCH_LOG"
cd "$REPO"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONUSERBASE=/mloscratch/homes/navasard/pylibs
export HF_HOME=/mloscratch/homes/navasard/hf_cache
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

exec /mloscratch/homes/navasard/conda/bin/torchrun \
  --standalone \
  --nproc_per_node=4 \
  train_dense_to_mixed_exact.py \
  --config "$CONFIG" >> "$LOG" 2>&1
