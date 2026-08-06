#!/usr/bin/env bash
set -u
RD=/mloscratch/homes/navasard/sparse/SparseAtt
SCH=$RD/eval/results/SCHEDULE
mkdir -p $SCH
PY=/mloscratch/homes/navasard/conda/bin/python
TOK=/mloscratch/homes/navasard/qwen3_06b_base
CKROOT=/mloscratch/homes/navasard/sparse/checkpoints
declare -A CK=( [dense_baseline]=run_20260523_215035/checkpoint-44000 [resampled50]=run_20260527_053212/checkpoint-44000 [fixed50]=run_20260614_032718/checkpoint-44000 [resampled65]=run_20260609_063834/checkpoint-44000 )
declare -A MF=( [dense_baseline]="--mask-mode resampled --mask-pool-size 8" [resampled50]="--mask-mode resampled --mask-pool-size 8" [fixed50]="--mask-mode fixed --mask-pool-size 1 --share-masks" [resampled65]="--mask-mode resampled --mask-pool-size 8" )
declare -A DS=( [finewebval]=/mloscratch/homes/navasard/data/fineweb_val_seed42 [pg19ood]=/mloscratch/homes/navasard/data/pg19_ood_windows [arxivood]=/mloscratch/homes/navasard/data/arxiv_ood_windows )
JOBS=()
for m in dense_baseline resampled50 fixed50 resampled65; do for d in finewebval pg19ood arxivood; do
  JOBS+=("$PY -m eval.sparse_eval --checkpoints $CKROOT/${CK[$m]} --tokenizer-path $TOK --deploy-sparsity dense 48 31 16 8 4 --eval-len 8192 --block-size 128 --max-windows 64 --force-sparse-layers all ${MF[$m]} --pretokenized-dir ${DS[$d]} --tsv-output $SCH/E12_${m}_${d}.tsv --output $SCH/E12_${m}_${d}.json")
done; done
for m in dense_baseline resampled50; do for d in finewebval pg19ood; do
  JOBS+=("$PY -m eval.sparse_eval --checkpoints $CKROOT/${CK[$m]} --tokenizer-path $TOK --deploy-pattern h2o --deploy-sparsity dense 64 128 256 512 --h2o-recent 32 --eval-len 4096 --block-size 128 --max-windows 8 --batch-size 1 --pretokenized-dir ${DS[$d]} --tsv-output $SCH/E4h2o_${m}_${d}.tsv --output $SCH/E4h2o_${m}_${d}.json")
done; done
for m in dense_baseline resampled50 fixed50 resampled65; do d=finewebval
  JOBS+=("$PY -m eval.sparse_eval --checkpoints $CKROOT/${CK[$m]} --tokenizer-path $TOK --deploy-pattern streaming --deploy-sparsity 1 2 4 8 --eval-len 8192 --block-size 128 --max-windows 64 --force-sparse-layers all --mask-mode fixed --pretokenized-dir ${DS[$d]} --tsv-output $SCH/E4stream_${m}_${d}.tsv --output $SCH/E4stream_${m}_${d}.json")
done
for i in 0 1 2 3 4; do : > $SCH/jobs_slot$i.txt; done
n=0; for j in "${JOBS[@]}"; do echo "$j" >> $SCH/jobs_slot$((n % 5)).txt; n=$((n+1)); done
echo "total jobs: $n"; for i in 0 1 2 3 4; do echo "slot $i: $(wc -l < $SCH/jobs_slot$i.txt)"; done
