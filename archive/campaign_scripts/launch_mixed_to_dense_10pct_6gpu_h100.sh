#!/usr/bin/env bash
set -euo pipefail

cd /mloscratch/homes/navasard/sparse/SparseAtt-baselines
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

exec /mloscratch/homes/navasard/conda/bin/torchrun \
  --standalone \
  --nproc_per_node=6 \
  train_dense_to_mixed_exact.py \
  --config configs/ladder8k/mixed_to_dense_10pct_6gpu_h100_20260730.json
