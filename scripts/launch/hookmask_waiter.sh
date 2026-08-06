#!/usr/bin/env bash
cd /mloscratch/homes/navasard/sparse/SparseAtt
SCH=/mloscratch/homes/navasard/sparse/SparseAtt/eval/results/SCHEDULE
while pgrep -f run_e1fix >/dev/null; do sleep 30; done
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/mloscratch/homes/navasard/hf_cache OMP_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=8 PYTHONUNBUFFERED=1
echo "HOOKMASK START $(date)"
/mloscratch/homes/navasard/conda/bin/python eval_hookmasks.py
echo "HOOKMASK WAITER DONE $(date)"
