#!/usr/bin/env bash
cd /mloscratch/homes/navasard/sparse/SparseAtt
SCH=/mloscratch/homes/navasard/sparse/SparseAtt/eval/results/SCHEDULE
# wait until the main slot workers on this pod finish
while pgrep -f "jobs_slot" >/dev/null; do sleep 30; done
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/mloscratch/homes/navasard/hf_cache
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=8 PYTHONUNBUFFERED=1
echo "PHASE2 START $(date)"
while IFS= read -r line; do
  [ -z "$line" ] && continue
  echo ">>> [$(date)] $line"; bash -c "$line"; echo "<<< rc=$?"
done < $SCH/jobs_match4096.txt
echo "PHASE2 ALL DONE $(date)"
