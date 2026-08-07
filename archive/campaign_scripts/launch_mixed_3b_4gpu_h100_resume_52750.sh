#!/usr/bin/env bash
set -euo pipefail

BASE=/mloscratch/homes/navasard/sparse
REPO="$BASE/SparseAtt-baselines"
CONFIG="$REPO/configs/ladder8k/mixed_3b_100k_4gpu_resume_52750_20260731.json"
LOG="$BASE/checkpoints/mixed_3b_100k_4gpu_resume_52750_20260731.log"
PID_FILE="$BASE/checkpoints/mixed_3b_100k_4gpu_resume_52750_20260731.pid"

echo "$$" > "$PID_FILE"
cd "$REPO"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONUSERBASE=/mloscratch/homes/navasard/pylibs
export HF_HOME=/mloscratch/homes/navasard/hf_cache
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

exec /mloscratch/homes/navasard/conda/bin/torchrun \
  --standalone \
  --nproc_per_node=4 \
  train_resume_exact.py \
  --config "$CONFIG" >> "$LOG" 2>&1
