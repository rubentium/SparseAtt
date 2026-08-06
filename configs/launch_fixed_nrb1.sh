#!/usr/bin/env bash
# Fixed nrb=1 (single frozen mask, diagonal + 1). From scratch (random init) -> step 50462.
# Effective batch 60 = 2 x 10 x 3 GPUs. No mask cache (in-model build, pool=1).
set -u
export PYTHONUSERBASE=/mloscratch/homes/navasard/pylibs
export HF_HOME=/mloscratch/homes/navasard/hf_cache
export HF_DATASETS_CACHE=/mloscratch/homes/navasard/hf_cache/datasets
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=8 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2}
cd /mloscratch/homes/navasard/sparse/SparseAtt
exec python3 -m torch.distributed.run --nproc_per_node=3 --master_port=${MASTER_PORT:-29501} \
  train.py --config configs/train_config_fixed_nrb1.json
