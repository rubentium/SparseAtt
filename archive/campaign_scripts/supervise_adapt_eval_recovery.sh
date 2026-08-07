#!/usr/bin/env bash
set -u

BASE=/mloscratch/homes/navasard/sparse
JOBFILE="$BASE/SparseAtt/eval/results/ALL_ADAPT_EVAL_RECOVERY_20260731/jobs.remaining.json"
RUNNER="$BASE/run_eval_jobfile.py"
LOG="$BASE/checkpoints/all_adapt_eval_recovery_remaining_20260731.log"
SUPERVISOR_PID="$BASE/checkpoints/all_adapt_eval_recovery_remaining_20260731.supervisor.pid"
RUNNER_PID="$BASE/checkpoints/all_adapt_eval_recovery_remaining_20260731.runner.pid"

mkdir -p "$BASE/checkpoints"
echo "$$" > "$SUPERVISOR_PID"

remaining_jobs() {
  /usr/bin/python3 - "$JOBFILE" <<'PY'
import json
import os
import sys

jobs = json.load(open(sys.argv[1]))["jobs"]
print(
    sum(
        not (os.path.isfile(job["output"]) and os.path.getsize(job["output"]) > 20)
        for job in jobs
    )
)
PY
}

while true; do
  remaining=$(remaining_jobs)
  printf '%s supervisor remaining=%s\n' "$(date -u +%FT%TZ)" "$remaining" >> "$LOG"
  if [ "$remaining" -eq 0 ]; then
    rm -f "$RUNNER_PID"
    exit 0
  fi

  /usr/bin/python3 "$RUNNER" "$JOBFILE" --gpus 0,1,2,3 --max-attempts 2 >> "$LOG" 2>&1 &
  runner_pid=$!
  echo "$runner_pid" > "$RUNNER_PID"
  wait "$runner_pid"
  rc=$?
  remaining=$(remaining_jobs)
  printf '%s runner_exit=%s remaining=%s\n' "$(date -u +%FT%TZ)" "$rc" "$remaining" >> "$LOG"

  if [ "$remaining" -eq 0 ]; then
    rm -f "$RUNNER_PID"
    exit 0
  fi
  sleep 30
done
