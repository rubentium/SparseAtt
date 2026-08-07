#!/usr/bin/env bash
set -euo pipefail

BASE=/mloscratch/homes/navasard/sparse
REPO="$BASE/SparseAtt"
CONFIG="$REPO/configs/native30k_1p2b_mixed_to_dense_20pct_4gpu_h100_20260730.json"
LOG="$BASE/checkpoints/native30k_1p2b_mixed_to_dense_20pct_4gpu_h100_20260730.log"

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
