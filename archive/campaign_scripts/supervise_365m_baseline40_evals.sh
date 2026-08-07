#!/usr/bin/env bash
set -u

BASE=/mloscratch/homes/navasard/sparse
PARTITION=${1:?partition must be a or b}
if [[ "$PARTITION" != "a" && "$PARTITION" != "b" ]]; then
  echo "partition must be a or b" >&2
  exit 2
fi

JOBFILE="$BASE/SparseAtt/eval/results/M2D_365M_MULTISEED_20260731/jobs.baseline40${PARTITION}.json"
RUNNER="$BASE/run_eval_jobfile.py"
LOG="$BASE/checkpoints/m2d_365m_baseline40${PARTITION}_evals_20260801.log"
SUPERVISOR_PID="$BASE/checkpoints/m2d_365m_baseline40${PARTITION}_evals_20260801.supervisor.pid"
RUNNER_PID="$BASE/checkpoints/m2d_365m_baseline40${PARTITION}_evals_20260801.runner.pid"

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
  if [[ "$remaining" -eq 0 ]]; then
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

  if [[ "$remaining" -eq 0 ]]; then
    rm -f "$RUNNER_PID"
    exit 0
  fi
  sleep 30
done
