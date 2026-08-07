#!/usr/bin/env bash
# Supervisor for the 92-job corrupt-evaluation re-run.
# Unlike the earlier supervisors, completion is validated on CONTENT (no inf /
# nan perplexity), not on file size -- size-only checking is what let the
# original 92 failures pass as complete.
set -u

BASE=/mloscratch/homes/navasard/sparse
JOBFILE="$BASE/SparseAtt/eval/results/M2D_365M_MULTISEED_20260731/jobs.rerun_corrupt.json"
RUNNER="$BASE/run_eval_jobfile.py"
LOG="$BASE/checkpoints/m2d_365m_rerun_corrupt_20260801.log"
SUPERVISOR_PID="$BASE/checkpoints/m2d_365m_rerun_corrupt_20260801.supervisor.pid"
RUNNER_PID="$BASE/checkpoints/m2d_365m_rerun_corrupt_20260801.runner.pid"

echo "$$" > "$SUPERVISOR_PID"

remaining_jobs() {
  /usr/bin/python3 - "$JOBFILE" <<'PY'
import csv
import json
import os
import sys


def ok(path):
    if not (os.path.isfile(path) and os.path.getsize(path) > 20):
        return False
    try:
        rows = list(csv.DictReader(open(path), delimiter="\t"))
    except Exception:
        return False
    if not rows:
        return False
    if "perplexity" not in rows[0]:
        return True
    for r in rows:
        v = (r.get("perplexity") or "").strip().lower()
        if v in ("inf", "-inf", "nan", "", "0.0"):
            return False
        try:
            if float(v) <= 0.0:
                return False
        except ValueError:
            return False
    return True


jobs = json.load(open(sys.argv[1]))["jobs"]
print(sum(not ok(j["output"]) for j in jobs))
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
