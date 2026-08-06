#!/usr/bin/env bash
# Resampled nrb=1 (diagonal + 1 random block; ~4.6% density / 95% sparse).
# From scratch (random init) -> end of epoch (step 50462). Effective batch 60 = 2 x 10 x 3 GPUs.
# Needs pregenerated mask cache mask_cache_nrb1 (pool=1000). Run on a 3-GPU node.
#   scripts/build_masks.py --cache-dir /mloscratch/homes/navasard/sparse/mask_cache_nrb1 \
#     --num-layers 28 --block-size 128 --seq-len 8192 --mask-pool-size 1000 --num-random-blocks 1 --verify
set -u
export PYTHONUSERBASE=/mloscratch/homes/navasard/pylibs
export HF_HOME=/mloscratch/homes/navasard/hf_cache
export HF_DATASETS_CACHE=/mloscratch/homes/navasard/hf_cache/datasets
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=8 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2}
cd /mloscratch/homes/navasard/sparse/SparseAtt
exec python3 -m torch.distributed.run --nproc_per_node=3 --master_port=${MASTER_PORT:-29500} \
  train.py --config configs/train_config_resampled_nrb1.json
