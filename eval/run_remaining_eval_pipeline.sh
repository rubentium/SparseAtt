#!/usr/bin/env bash
set -euo pipefail

REPO=/mloscratch/homes/navasard/sparse/SparseAtt
RESULTS="$REPO/eval/results"
PYTHON=/mloscratch/homes/navasard/conda/bin/python3.13
HELDOUT="$RESULTS/HELDOUT_SELECTORS_1P2B_20260725"
DOWNSTREAM="$RESULTS/MULTISEED_365M_DOWNSTREAM_20260725"
NATIVE_MIXED=/mloscratch/homes/navasard/sparse/checkpoints/l30k1_2b_mixed

count_files() {
    find "$1" -type f -name "$2" 2>/dev/null | wc -l
}

run_analysis() {
    "$PYTHON" eval/analyze_selector_tradeoffs.py --bootstrap-samples 10000
}

while [[ $(count_files "$HELDOUT" "*.tsv") -lt 54 ]]; do
    sleep 120
done

while [[ $(count_files "$DOWNSTREAM/raw_json" "*.json") -lt 70 ]]; do
    sleep 120
done

cd "$REPO"
"$PYTHON" eval/run_remaining_selector_evals.py \
    --suite five-seed --gpus 0,1,2,3
run_analysis

"$PYTHON" eval/run_remaining_selector_evals.py \
    --suite 1p2b-controls --gpus 0,1,2,3
run_analysis

"$PYTHON" eval/run_remaining_selector_evals.py \
    --suite position --gpus 0,1,2,3
run_analysis

while ! find "$NATIVE_MIXED" -mindepth 2 -maxdepth 2 \
    -type d -name checkpoint-37465 -print -quit | grep -q .; do
    sleep 120
done

"$PYTHON" eval/run_remaining_selector_evals.py \
    --suite native30 --gpus 0,1,2,3
run_analysis
