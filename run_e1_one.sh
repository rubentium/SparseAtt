#!/usr/bin/env bash
set -u
TAG="$1"; CKPT="$2"; GPU="$3"
cd /mloscratch/homes/navasard/sparse/SparseAtt
export CUDA_VISIBLE_DEVICES="$GPU"
export HF_HOME=/mloscratch/homes/navasard/hf_cache
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=8 PYTHONUNBUFFERED=1
PY=/mloscratch/homes/navasard/conda/bin/python
TOK=/mloscratch/homes/navasard/qwen3_06b_base
CKROOT=/mloscratch/homes/navasard/sparse/checkpoints
VAL=/mloscratch/homes/navasard/data/fineweb_val_seed42
mkdir -p eval/results
echo "[$TAG] start $(date) gpu=$GPU ckpt=$CKPT"
$PY -m eval.sparse_eval \
  --checkpoints $CKROOT/$CKPT \
  --tokenizer-path $TOK \
  --deploy-sparsity dense 48 31 16 8 4 \
  --eval-len 8192 --block-size 128 --max-windows 64 \
  --mask-mode resampled --force-sparse-layers all --mask-pool-size 8 \
  --pretokenized-dir $VAL \
  --tsv-output eval/results/e1_${TAG}.tsv \
  --output eval/results/e1_${TAG}.json
echo "[$TAG] done $(date)"
