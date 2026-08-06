#!/usr/bin/env bash
# Generate + 4-way shard the matched-protocol deploy sweep. Decisive (fineweb seed1234) first.
set -u
BASE=/mloscratch/homes/navasard/sparse
CKROOT=$BASE/checkpoints
TOK=/mloscratch/homes/navasard/qwen3_06b_base
DATA=/mloscratch/homes/navasard/data
OUT=$BASE/SparseAtt/eval/results/SWEEP
mkdir -p "$OUT"
STEP=${STEP:-46000}
GRID="dense 48 31 16 8 4"
MAXW=${MAXW:-32}
declare -A M=( [dense]=run_20260523_215035 [fixed50]=run_20260618_175928 [resampled50]=run_20260527_053212 [resampled65]=run_20260609_063834 )
MODES="fixed resampled"; SEEDS="1234 2345 3456"; DATASETS="fineweb_val_seed42 pg19_ood_windows arxiv_ood_windows"
JOBS=$OUT/jobs_all.txt; : > "$JOBS"
emit(){ local data=$1 seed=$2 tag mode; for tag in dense fixed50 resampled50 resampled65; do for mode in $MODES; do
  echo "python3 -m eval.sparse_eval --checkpoints $CKROOT/${M[$tag]}/checkpoint-$STEP --tokenizer-path $TOK --deploy-sparsity $GRID --eval-len 8192 --block-size 128 --max-windows $MAXW --mask-mode $mode --mask-seed $seed --force-sparse-layers all --pretokenized-dir $DATA/$data --tsv-output $OUT/${tag}_${data}_${mode}_s${seed}.tsv --output $OUT/${tag}_${data}_${mode}_s${seed}.json" >> "$JOBS"
done; done; }
emit fineweb_val_seed42 1234
for data in $DATASETS; do for seed in $SEEDS; do [ "$data" = fineweb_val_seed42 ] && [ "$seed" = 1234 ] && continue; emit "$data" "$seed"; done; done
for g in 0 1 2 3; do awk -v g=$g "NR%4==g" "$JOBS" > "$OUT/jobs_g$g.txt"; done
echo "total jobs: $(wc -l < "$JOBS")  | per-GPU: $(for g in 0 1 2 3; do printf "g%s=%s " $g $(wc -l < "$OUT/jobs_g$g.txt"); done)"
echo "first 8 (decisive):"; head -8 "$JOBS" | sed -E "s#.*--checkpoints [^ ]*/(run_[0-9_]+)/.* --mask-mode ([a-z]+) --mask-seed ([0-9]+).*--pretokenized-dir [^ ]*/([a-z0-9_]+) .*#  \1 mode=\2 seed=\3 data=\4#"
