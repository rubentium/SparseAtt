#!/usr/bin/env bash
set -u

BASE=/mloscratch/homes/navasard/sparse
REPO="$BASE/SparseAtt"
CHECKPOINT="$BASE/checkpoints/l8k1_2b_dense_to_mixed_20pct/run_20260727_214510/checkpoint-50462"
RUNNER="$REPO/scripts/experiments/run_adapt_full_eval.py"
OUTPUT="$REPO/eval/results/DENSE_TO_MIXED_20PCT_FULL_20260730"
WATCH_LOG="$BASE/checkpoints/dense_to_mixed_20pct_eval_watcher_20260729.log"
EVAL_LOG="$BASE/checkpoints/dense_to_mixed_20pct_full_eval_20260730.log"

echo "$(date -Is) waiting for completed checkpoint $CHECKPOINT" >> "$WATCH_LOG"
while true; do
  training_active=false
  if pgrep -f 'train_dense_to_mixed_exact.py.*dense_to_mixed_20pct' >/dev/null; then
    training_active=true
  fi

  checkpoint_complete=false
  if [[ -s "$CHECKPOINT/model.pt" && -s "$CHECKPOINT/training_state.pt" ]]; then
    checkpoint_complete=true
  fi

  if [[ "$training_active" == false && "$checkpoint_complete" == true ]]; then
    break
  fi
  sleep 60
done

echo "$(date -Is) checkpoint complete; launching full 20% evaluation" >> "$WATCH_LOG"
cd "$REPO"
PYTHONUSERBASE=/mloscratch/homes/navasard/pylibs \
HF_HOME=/mloscratch/homes/navasard/hf_cache \
TOKENIZERS_PARALLELISM=false \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/mloscratch/homes/navasard/conda/bin/python3.13 "$RUNNER" \
  --checkpoint "$CHECKPOINT" \
  --output "$OUTPUT" \
  --model-label 1p2b_adapt20 \
  --model-token adapt20 \
  --include-80gb-jobs \
  --redirect-all-outputs \
  --gpus 0,1,2,3 \
  --max-attempts 2 >> "$EVAL_LOG" 2>&1
status=$?
echo "$(date -Is) evaluation exited with status $status" >> "$WATCH_LOG"
exit "$status"
