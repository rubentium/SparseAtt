#!/usr/bin/env bash
set -euo pipefail

BASE=/mloscratch/homes/navasard/sparse
REPO="$BASE/SparseAtt"
CONFIG="$REPO/configs/ladder8k/365m_mixed_to_dense_20pct_seed46_resume39250_20260731.json"
LOG="$BASE/checkpoints/365m_m2d_annealing_20260730/20pct_seed46_resume39250.log"
PID_FILE="$BASE/checkpoints/365m_m2d20_seed46_resume39250.pid"

echo "$$" > "$PID_FILE"
cd "$REPO"
export CUDA_VISIBLE_DEVICES=0
export PYTHONUSERBASE=/mloscratch/homes/navasard/pylibs
export HF_HOME=/mloscratch/homes/navasard/hf_cache
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

exec /mloscratch/homes/navasard/conda/bin/python3.13 \
  train_dense_to_mixed_exact.py \
  --config "$CONFIG" >> "$LOG" 2>&1
