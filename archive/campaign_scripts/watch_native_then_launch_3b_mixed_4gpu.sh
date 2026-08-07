#!/usr/bin/env bash
set -u

BASE=/mloscratch/homes/navasard/sparse
REPO="$BASE/SparseAtt-baselines"
NATIVE_PATTERN='train_dense_to_mixed_exact.py.*native30k_1p2b_mixed_to_dense_20pct'
NATIVE_FINAL="$BASE/checkpoints/l30k1_2b_mixed_to_dense_20pct/run_20260730_180750/checkpoint-37465"
CONFIG="$REPO/configs/ladder8k/mixed_3b_100k_4gpu_resume_46250_20260731.json"
LOG="$BASE/checkpoints/mixed_3b_100k_4gpu_resume_46250_20260731.log"
WATCH_LOG="$BASE/checkpoints/watch_native_then_3b_mixed_20260731.log"

echo "$(date -Is) waiting for native-30k annealing" >> "$WATCH_LOG"
while pgrep -f "$NATIVE_PATTERN" >/dev/null; do
  sleep 60
done

if [[ ! -s "$NATIVE_FINAL/model.pt" ||
      ! -s "$NATIVE_FINAL/training_state.pt" ]]; then
  echo "$(date -Is) native anneal exited without final checkpoint" >> "$WATCH_LOG"
  exit 1
fi

echo "$(date -Is) launching 3B Mixed from checkpoint 46250" >> "$WATCH_LOG"
cd "$REPO" || exit 1
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONUSERBASE=/mloscratch/homes/navasard/pylibs
export HF_HOME=/mloscratch/homes/navasard/hf_cache
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="$BASE/.torchinductor_3b_mixed_4gpu"

exec /mloscratch/homes/navasard/conda/bin/torchrun \
  --standalone \
  --nproc_per_node=4 \
  train_resume_exact.py \
  --config "$CONFIG" >> "$LOG" 2>&1
