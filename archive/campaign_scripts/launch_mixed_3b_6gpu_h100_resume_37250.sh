#!/usr/bin/env bash
set -euo pipefail

BASE=/mloscratch/homes/navasard/sparse
REPO="$BASE/SparseAtt-baselines"
CONFIG="$REPO/configs/ladder8k/mixed_3b_100k_6gpu_resume_37250_20260730.json"
LOG="$BASE/checkpoints/mixed_3b_100k_6gpu_resume_37250_20260730.log"

cd "$REPO"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5
export PYTHONUSERBASE=/mloscratch/homes/navasard/pylibs
export HF_HOME=/mloscratch/homes/navasard/hf_cache
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$BASE/.torchinductor_3b_mixed_6gpu"

exec /mloscratch/homes/navasard/conda/bin/torchrun \
  --standalone \
  --nproc_per_node=6 \
  train_resume_exact.py \
  --config "$CONFIG" >> "$LOG" 2>&1
