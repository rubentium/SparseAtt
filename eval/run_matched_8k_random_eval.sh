#!/usr/bin/env bash
set -euo pipefail

arm="$1"
dataset="$2"
gpu="$3"

base=/mloscratch/homes/navasard/sparse
repo="$base/SparseAtt"
out="$repo/eval/results/MATCHED_8K_RANDOM_1P2B_20260726"
python=/mloscratch/homes/navasard/conda/bin/python3.13
tokenizer=/mloscratch/homes/navasard/qwen3_06b_base

case "$arm" in
  dense)
    checkpoint="$base/checkpoints/run_20260523_215035/checkpoint-50462"
    extra=(--force-sparse-layers all)
    ;;
  mixed)
    checkpoint="$base/checkpoints/l8k1_2b_mixed/run_20260715_234103/checkpoint-50462"
    extra=()
    ;;
  *)
    echo "Unknown arm: $arm" >&2
    exit 2
    ;;
esac

case "$dataset" in
  fineweb) data=/mloscratch/homes/navasard/data/fineweb_val_seed42 ;;
  pg19) data=/mloscratch/homes/navasard/data/pg19_ood_windows ;;
  arxiv) data=/mloscratch/homes/navasard/data/arxiv_ood_windows ;;
  *)
    echo "Unknown dataset: $dataset" >&2
    exit 2
    ;;
esac

mkdir -p "$out/logs"
output="$out/ppl_8k_random_${arm}_${dataset}.tsv"
if [[ -s "$output" ]]; then
  echo "Output already complete: $output"
  exit 0
fi

cd "$repo"
CUDA_VISIBLE_DEVICES="$gpu" "$python" -m eval.sparse_eval \
  --checkpoints "$checkpoint" \
  --tokenizer-path "$tokenizer" \
  --deploy-pattern random \
  --deploy-sparsity dense 31 16 8 4 \
  --eval-len 8192 \
  --batch-size 2 \
  --pretokenized-dir "$data" \
  --max-windows 64 \
  --mask-mode resampled \
  --mask-pool-size 128 \
  --tsv-output "$output" \
  "${extra[@]}"
