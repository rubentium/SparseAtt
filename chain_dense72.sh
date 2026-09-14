#!/bin/sh
set -u
ROOT=/mloscratch/homes/navasard/sparse
LOG=$ROOT/train_logs/p2_1p2b_dense_seed72_4gpu_chained.log
MIX=$ROOT/checkpoints/l8k1p2b_mixed_seed72/run_20260827_071551/checkpoint-50462
while [ ! -d "$MIX" ]; do
  echo "$(date) waiting for mixed seed72 endpoint" >> "$LOG"
  sleep 30
done
echo "$(date) mixed endpoint found; launching dense seed72" >> "$LOG"
cd "$ROOT/SparseAtt"
exec /mloscratch/homes/navasard/conda/bin/torchrun --standalone --nproc_per_node=4 train.py --config configs/p2_1p2b_dense_seed72_4gpu_chained.json >> "$LOG" 2>&1
