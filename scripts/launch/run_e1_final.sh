#!/usr/bin/env bash
set -u
TAG="$1"; CKPT="$2"; GPU="$3"; MASKFLAGS="$4"
cd /mloscratch/homes/navasard/sparse/SparseAtt
export CUDA_VISIBLE_DEVICES="$GPU" HF_HOME=/mloscratch/homes/navasard/hf_cache
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=8 PYTHONUNBUFFERED=1
PY=/mloscratch/homes/navasard/conda/bin/python
TOK=/mloscratch/homes/navasard/qwen3_06b_base
CKROOT=/mloscratch/homes/navasard/sparse/checkpoints
mkdir -p eval/results
run_one(){ local DS="$1"; local DIR="$2"
  echo "[$TAG/$DS] $(date)"
  $PY -m eval.sparse_eval --checkpoints $CKROOT/$CKPT --tokenizer-path $TOK \
    --deploy-sparsity dense 48 31 16 8 4 --eval-len 8192 --block-size 128 --max-windows 64 \
    --force-sparse-layers all $MASKFLAGS --pretokenized-dir $DIR \
    --tsv-output eval/results/E1_${TAG}_${DS}.tsv --output eval/results/E1_${TAG}_${DS}.json; }
run_one finewebval /mloscratch/homes/navasard/data/fineweb_val_seed42
run_one pg19ood    /mloscratch/homes/navasard/data/pg19_ood_windows
echo "[$TAG] ALL DONE $(date)"
