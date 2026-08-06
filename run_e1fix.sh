#!/usr/bin/env bash
set -u
cd /mloscratch/homes/navasard/sparse/SparseAtt
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/mloscratch/homes/navasard/hf_cache
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=8 PYTHONUNBUFFERED=1
PY=/mloscratch/homes/navasard/conda/bin/python; TOK=/mloscratch/homes/navasard/qwen3_06b_base
CKR=/mloscratch/homes/navasard/sparse/checkpoints; SCH=eval/results/SCHEDULE
declare -A CK=( [dense_baseline]=run_20260523_215035/checkpoint-44000 [resampled50]=run_20260527_053212/checkpoint-44000 [resampled65]=run_20260609_063834/checkpoint-44000 )
declare -A DS=( [finewebval]=/mloscratch/homes/navasard/data/fineweb_val_seed42 [pg19ood]=/mloscratch/homes/navasard/data/pg19_ood_windows [arxivood]=/mloscratch/homes/navasard/data/arxiv_ood_windows )
echo "E1FIX START $(date)"
for m in dense_baseline resampled50 resampled65; do for d in finewebval pg19ood arxivood; do
  echo ">>> $m / $d $(date)"
  $PY -m eval.sparse_eval --checkpoints $CKR/${CK[$m]} --tokenizer-path $TOK \
    --deploy-sparsity dense 48 31 16 8 4 --eval-len 8192 --block-size 128 --max-windows 64 \
    --force-sparse-layers all --mask-mode resampled --mask-pool-size 8 --mask-seed 1234 \
    --pretokenized-dir ${DS[$d]} \
    --tsv-output $SCH/E1fix_${m}_${d}.tsv --output $SCH/E1fix_${m}_${d}.json
done; done
echo "E1FIX ALL DONE $(date)"
