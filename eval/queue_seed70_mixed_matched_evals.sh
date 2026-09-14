#!/usr/bin/env bash
set -u

repo=/mloscratch/homes/navasard/sparse/SparseAtt
checkpoint=/mloscratch/homes/navasard/sparse/checkpoints/l8k1p2b_mixed_seed70_repaired/run_20260909_054557/checkpoint-50462
root="$repo/eval/results/MIXED70_REPAIRED_MATCHED_20260911"

mkdir -p "$root"
while [[ ! -f "$checkpoint/model.pt" || ! -f "$checkpoint/training_state.pt" ]]; do
  sleep 60
done

export USER=navasard
export LOGNAME=navasard
export WANDB_MODE=disabled
export PYTHONPATH="$repo"
export EVAL_CHECKPOINT="$checkpoint"
export EVAL_LABEL=1p2b_mixed_s70_repaired
export EVAL_GPU_COUNT=6

export EVAL_OUTPUT_DIR="$root/sparse_deployments"
/mloscratch/homes/navasard/conda/bin/python3.13 "$repo/eval/dense72_sparse_deployment_queue_20260909.py" > "$root/sparse_queue.log" 2>&1
sparse_rc=$?

"$repo/eval/run_legacy_dense_missing_24k_topk.sh" > "$root/legacy_dense_24k_queue.log" 2>&1
legacy_rc=$?

optional_root="$repo/eval/results/OPTIONAL_FINAL_CURRENT_20260911"
mkdir -p "$optional_root"
export OPTIONAL_EVAL_OUTPUT_DIR="$optional_root"
/mloscratch/homes/navasard/conda/bin/python3.13 "$repo/eval/optional_eval_dispatcher_20260903.py" --suite final-longbench --gpus 0,1,2,3,4,5 > "$root/optional_longbench.log" 2>&1
longbench_rc=$?
/mloscratch/homes/navasard/conda/bin/python3.13 "$repo/eval/optional_eval_dispatcher_20260903.py" --suite final-downstream --gpus 0,1,2,3,4,5 > "$root/optional_downstream.log" 2>&1
downstream_rc=$?
/mloscratch/homes/navasard/conda/bin/python3.13 "$repo/eval/optional_control_dispatcher_20260903.py" --suite ppl30 --gpus 0,1,2,3,4,5 > "$root/optional_controls_ppl.log" 2>&1
controls_ppl_rc=$?
/mloscratch/homes/navasard/conda/bin/python3.13 "$repo/eval/optional_control_dispatcher_20260903.py" --suite retrieval24 --gpus 0,1,2,3,4,5 > "$root/optional_controls_retrieval.log" 2>&1
controls_retrieval_rc=$?

printf 'sparse_rc=%s legacy_rc=%s longbench_rc=%s downstream_rc=%s controls_ppl_rc=%s controls_retrieval_rc=%s\n' "$sparse_rc" "$legacy_rc" "$longbench_rc" "$downstream_rc" "$controls_ppl_rc" "$controls_retrieval_rc" > "$root/queue_complete.txt"
exit $(( sparse_rc != 0 || legacy_rc != 0 || longbench_rc != 0 || downstream_rc != 0 || controls_ppl_rc != 0 || controls_retrieval_rc != 0 ))
