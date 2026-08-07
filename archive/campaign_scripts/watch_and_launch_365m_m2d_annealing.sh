#!/usr/bin/env bash
set -u

BASE=/mloscratch/homes/navasard/sparse
REPO="$BASE/SparseAtt"
PYTHON=/mloscratch/homes/navasard/conda/bin/python3.13
EVAL_PATTERN='run_adapt_full_eval.py.*DENSE_TO_MIXED_20PCT_FULL_20260730'
LOG_ROOT="$BASE/checkpoints/365m_m2d_annealing_20260730"
LAUNCH_LOG="$BASE/checkpoints/365m_m2d_annealing_autolauncher_20260730.log"

mkdir -p "$LOG_ROOT"
echo "$(date -Is) waiting for Dense-to-Mixed 20% evaluations" >> "$LAUNCH_LOG"
while pgrep -f "$EVAL_PATTERN" >/dev/null; do
  sleep 60
done

echo "$(date -Is) evaluations exited; launching 365M annealing queue" \
  >> "$LAUNCH_LOG"

run_job() {
  local gpu=$1
  local percent=$2
  local seed=$3
  local config="$REPO/configs/ladder8k/365m_mixed_to_dense_${percent}pct_seed${seed}_20260730.json"
  local log="$LOG_ROOT/${percent}pct_seed${seed}.log"

  echo "$(date -Is) gpu${gpu} start ${percent}% seed${seed}" >> "$LAUNCH_LOG"
  (
    cd "$REPO" || exit 1
    CUDA_VISIBLE_DEVICES="$gpu" \
      PYTHONUSERBASE=/mloscratch/homes/navasard/pylibs \
      HF_HOME=/mloscratch/homes/navasard/hf_cache \
      TOKENIZERS_PARALLELISM=false \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PYTHON" train_dense_to_mixed_exact.py --config "$config"
  ) >> "$log" 2>&1
  local status=$?
  echo "$(date -Is) gpu${gpu} end ${percent}% seed${seed} status=${status}" \
    >> "$LAUNCH_LOG"
  return "$status"
}

worker() {
  local gpu=$1
  shift
  while [[ "$#" -gt 0 ]]; do
    local percent=$1
    local seed=$2
    shift 2
    run_job "$gpu" "$percent" "$seed" || true
  done
}

worker 0 20 42 20 46 &
worker 1 20 43 10 42 &
worker 2 20 44 10 43 &
worker 3 20 45 10 44 &
wait

echo "$(date -Is) all scheduled 365M annealing jobs exited" >> "$LAUNCH_LOG"
