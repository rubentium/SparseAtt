#!/usr/bin/env bash
GPU=$1; JOBFILE=$2
cd /mloscratch/homes/navasard/sparse/SparseAtt
export CUDA_VISIBLE_DEVICES=$GPU HF_HOME=/mloscratch/homes/navasard/hf_cache
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=8 PYTHONUNBUFFERED=1
echo "WORKER GPU$GPU START $(date)"
while IFS= read -r line; do
  [ -z "$line" ] && continue
  echo ">>> [$(date)] $line"
  bash -c "$line"; echo "<<< [$(date)] rc=$?"
done < "$JOBFILE"
echo "WORKER GPU$GPU ALL DONE $(date)"
