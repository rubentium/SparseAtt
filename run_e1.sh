#!/usr/bin/env bash
set -u
cd /mloscratch/homes/navasard/sparse/SparseAtt
export HF_HOME=/mloscratch/homes/navasard/hf_cache
export HF_DATASETS_CACHE=/mloscratch/homes/navasard/hf_cache/datasets
PY=/mloscratch/homes/navasard/conda/bin/python
TOK=/mloscratch/homes/navasard/qwen3_06b_base
CKROOT=/mloscratch/homes/navasard/sparse/checkpoints
mkdir -p eval/results
declare -A M=(
  [dense_baseline]=run_20260523_215035/checkpoint-50462
  [resampled50]=run_20260527_053212/checkpoint-50462
  [fixed50]=run_20260616_011729/checkpoint-50462
  [resampled65]=run_20260609_063834/checkpoint-50462
  [anneal_cont10k]=run_20260605_220251/checkpoint-50462
)
for tag in dense_baseline resampled50 fixed50 resampled65 anneal_cont10k; do
  echo "=================== E1 model=$tag ($(date)) ==================="
  $PY -m eval.sparse_eval \
    --checkpoints $CKROOT/${M[$tag]} \
    --tokenizer-path $TOK \
    --deploy-sparsity dense 48 31 16 8 4 \
    --eval-len 8192 --block-size 128 --max-windows 32 \
    --mask-mode resampled --force-sparse-layers all \
    --dataset wikitext --dataset-config wikitext-103-raw-v1 --split test \
    --tsv-output eval/results/e1_${tag}.tsv \
    --output eval/results/e1_${tag}.json
done
echo "=================== E1 ALL DONE ($(date)) ==================="
