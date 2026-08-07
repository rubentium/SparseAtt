#!/usr/bin/env bash
set -u

BASE=/mloscratch/homes/navasard/sparse
CURRENT="$BASE/SparseAtt/eval/results/SEED43_NATIVE30K_RECOVERY_20260731/jobs.json"
JOBFILE="$BASE/SparseAtt/eval/results/SEED43_BASELINE_NATIVE_FOLLOWUP_20260731/jobs.json"
RUNNER="$BASE/run_eval_jobfile.py"
LOG="$BASE/checkpoints/seed43_baseline_native_followup_20260731.log"
SUPERVISOR_PID="$BASE/checkpoints/seed43_baseline_native_followup_20260731.supervisor.pid"
RUNNER_PID="$BASE/checkpoints/seed43_baseline_native_followup_20260731.runner.pid"

echo "$$" > "$SUPERVISOR_PID"

remaining_jobs() {
  /usr/bin/python3 - "$1" <<'PY'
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

while [[ "$(remaining_jobs "$CURRENT")" -gt 0 ]]; do
  printf '%s waiting for current queue\n' "$(date -u +%FT%TZ)" >> "$LOG"
  sleep 60
done

while true; do
  remaining=$(remaining_jobs "$JOBFILE")
  printf '%s supervisor remaining=%s\n' "$(date -u +%FT%TZ)" "$remaining" >> "$LOG"
  if [[ "$remaining" -eq 0 ]]; then
    rm -f "$RUNNER_PID"
    exit 0
  fi

  /usr/bin/python3 "$RUNNER" "$JOBFILE" --gpus 0,1,2,3 --max-attempts 2 >> "$LOG" 2>&1 &
  runner_pid=$!
  echo "$runner_pid" > "$RUNNER_PID"
  wait "$runner_pid"

  if [[ "$(remaining_jobs "$JOBFILE")" -eq 0 ]]; then
    rm -f "$RUNNER_PID"
    exit 0
  fi
  sleep 30
done
