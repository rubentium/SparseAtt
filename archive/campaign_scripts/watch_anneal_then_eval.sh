#!/usr/bin/env bash
# Wait for the 3B M->D20 anneal to reach checkpoint-100000, repair the
# split-run-dir rank state, stage the full eval suite for the annealed model,
# and run it on all 6 GPUs.
set -uo pipefail

BASE=/mloscratch/homes/navasard/sparse
ANNEAL_ROOT=$BASE/checkpoints/l8k3b_mixed_to_dense_20pct
PY=/mloscratch/homes/navasard/conda/bin/python3.13
LOG=$BASE/train_logs/m2d20_eval_watcher.log
NEED_RANKS=6

mkdir -p "$BASE/train_logs"
exec >>"$LOG" 2>&1
echo "=== watcher start $(date -u) ==="

# ---- 1. wait for checkpoint-100000 (model + training_state written) ----
CKPT=""
while :; do
  for d in "$ANNEAL_ROOT"/run_*/checkpoint-100000; do
    [ -f "$d/model.pt" ] && [ -f "$d/training_state.pt" ] && CKPT="$d" && break
  done
  [ -n "$CKPT" ] && break
  sleep 120
done
echo "$(date -u) found $CKPT"

# ---- 2. let the trainer exit so the final write is flushed ----
for _ in $(seq 1 60); do
  pgrep -f train_resume_exact.py >/dev/null 2>&1 || break
  sleep 60
done
sleep 60
echo "$(date -u) trainer exited"

# ---- 3. merge rank state orphaned in a twin run dir (known race) ----
for d in "$ANNEAL_ROOT"/run_*/checkpoint-100000; do
  [ "$d" = "$CKPT" ] && continue
  [ -d "$d" ] || continue
  cp -n "$d"/*.pt "$CKPT"/ 2>/dev/null && echo "merged rank state from $d"
done
RANKS=$(ls "$CKPT"/rng_state_rank*.pt 2>/dev/null | wc -l)
LOADERS=$(ls "$CKPT"/loader_gen_state_rank*.pt 2>/dev/null | wc -l)
echo "$(date -u) rank files: rng=$RANKS loader=$LOADERS (need $NEED_RANKS each)"
if [ "$RANKS" -lt "$NEED_RANKS" ] || [ "$LOADERS" -lt "$NEED_RANKS" ]; then
  echo "WARNING: incomplete rank state. Weights are fine for eval; a future"
  echo "resume from this checkpoint would need the missing rank files."
fi

# ---- 4. stage the annealed model's eval suite ----
cd "$BASE" || exit 1
INCLUDE_M2D20="$CKPT" TIER=all JOBFILE=jobs_m2d20_all.json \
  "$PY" stage_3b_evals_all.py || { echo "stage FAILED"; exit 1; }

# keep only the annealed model, cheapest context first
RES=$BASE/SparseAtt/eval/results/SCALE3B_20260802
"$PY" - <<EOF
import json
p = "$RES/jobs_m2d20_all.json"
j = json.load(open(p))["jobs"]
m = [x for x in j if x["name"].startswith("3b_m2d20")]
def ln(x):
    c = " ".join(x["command"])
    return 30720 if "30720" in c else (16384 if "16384" in c else 8192)
m.sort(key=lambda x: (ln(x), x["name"]))
json.dump({"campaign": "SCALE3B_20260802", "jobs": m},
          open("$RES/jobs_m2d20.json", "w"), indent=2)
print("staged m2d20 jobs:", len(m))
EOF

# ---- 5. run on all 6 GPUs ----
echo "$(date -u) launching eval runner"
exec "$PY" run_eval_jobfile.py \
  SparseAtt/eval/results/SCALE3B_20260802/jobs_m2d20.json --gpus 0,1,2,3,4,5
