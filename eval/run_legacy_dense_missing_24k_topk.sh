#!/usr/bin/env bash
set -u

repo=/mloscratch/homes/navasard/sparse/SparseAtt
python=/mloscratch/homes/navasard/conda/bin/python3.13
checkpoint=/mloscratch/homes/navasard/sparse/checkpoints/run_20260523_215035/checkpoint-50462
out="$repo/eval/results/LEGACY_DENSE_24K_TOPK_REPAIRED_20260911"
mkdir -p "$out/logs"

run_one() {
  local gpu=$1
  local corpus=$2
  local data=$3
  CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$repo" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$python" -m eval.moba_eval --mode ppl --checkpoint "$checkpoint" \
    --tokenizer-path /mloscratch/homes/navasard/qwen3_06b_base \
    --label 1p2b_legacy_dense_s42 --top-k 192 96 48 24 12 --eval-len 24576 \
    --block-size 128 --batch-size 1 --pretokenized-dir "$data" --max-windows 16 \
    --tsv-output "$out/ppl_24576_topk_1p2b_legacy_dense_${corpus}.tsv" \
    > "$out/logs/${corpus}.log" 2>&1
}

run_one 0 fineweb /mloscratch/homes/navasard/data/fineweb_val_seed42 & p1=$!
run_one 1 pg19 /mloscratch/homes/navasard/data/pg19_ood_windows & p2=$!
run_one 2 arxiv /mloscratch/homes/navasard/data/arxiv_ood_windows & p3=$!
wait "$p1"; r1=$?
wait "$p2"; r2=$?
wait "$p3"; r3=$?
exit $(( r1 != 0 || r2 != 0 || r3 != 0 ))
