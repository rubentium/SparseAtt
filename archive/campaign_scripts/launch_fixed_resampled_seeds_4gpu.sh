#!/usr/bin/env bash
# Launch 4 concurrent single-GPU 365M runs (Fixed + Resampled, training seeds 43/44).
#
# These arms were previously n=1. Geometry matches the original seed-42 runs
# exactly: world_size=1 (train.py returns rank 0 / world 1 when RANK is unset,
# so NO torchrun -- which also avoids rendezvous-port collisions between the
# four concurrent processes), per_device_batch 2, accum 10, 44,000 steps.
set -uo pipefail

BASE=/mloscratch/homes/navasard/sparse
REPO="$BASE/SparseAtt"
PY=/mloscratch/homes/navasard/conda/bin/python3.13
mkdir -p "$BASE/logs" "$BASE/pids"

export PYTHONUSERBASE=/mloscratch/homes/navasard/pylibs
export HF_HOME=/mloscratch/homes/navasard/hf_cache
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Ensure single-process mode; a stray RANK would silently change geometry.
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT

RUNS=(l8k365m_resampled_seed43 l8k365m_resampled_seed44 l8k365m_fixed_s1_seed43 l8k365m_fixed_s1_seed44)

cd "$REPO" || exit 1
gpu=0
for name in "${RUNS[@]}"; do
  cfg="$REPO/configs/ladder8k/${name}.json"
  log="$BASE/logs/${name}.log"
  if [ ! -f "$cfg" ]; then echo "MISSING CONFIG $cfg"; exit 1; fi
  CUDA_VISIBLE_DEVICES=$gpu nohup "$PY" train.py --config "$cfg" >> "$log" 2>&1 &
  echo $! > "$BASE/pids/${name}.pid"
  echo "launched $name on gpu$gpu pid=$! log=$log"
  gpu=$((gpu + 1))
  sleep 8
done

echo "all launched"
