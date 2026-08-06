#!/usr/bin/env bash
set -euo pipefail

REPO=/mloscratch/homes/navasard/sparse/SparseAtt
RESULTS="$REPO/eval/results"
PYTHON=/mloscratch/homes/navasard/conda/bin/python3.13
NATIVE="$RESULTS/NATIVE30K_CORE_SELECTORS_20260725"

while [[ $(find "$NATIVE" -type f -name "*.tsv" 2>/dev/null | wc -l) -lt 120 ]]; do
    sleep 120
done

cd "$REPO"
"$PYTHON" eval/run_remaining_selector_evals.py \
    --suite moba-controls --gpus 0,1,2,3
"$PYTHON" eval/analyze_selector_tradeoffs.py --bootstrap-samples 10000
