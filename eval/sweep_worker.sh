#!/usr/bin/env bash
set -u
GPU=$1; JOBFILE=$2
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONUSERBASE=/mloscratch/homes/navasard/pylibs
export HF_HOME=/mloscratch/homes/navasard/hf_cache
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /mloscratch/homes/navasard/sparse/SparseAtt
CACHE=eval/results/SWEEP/cache_$(basename "$JOBFILE" .txt)
echo "WORKER GPU$GPU START $(date) jobs=$(wc -l < "$JOBFILE")"
n=0
while IFS= read -r line; do
  [ -z "$line" ] && continue
  n=$((n+1))
  echo ">>> [g$GPU job$n $(date +%H:%M:%S)] $line"
  bash -c "$line --cache-dir $CACHE"
  echo "<<< [g$GPU job$n rc=$?] $(date +%H:%M:%S)"
done < "$JOBFILE"
echo "WORKER GPU$GPU ALL DONE $(date)"
