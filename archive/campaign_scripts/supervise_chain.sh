#!/usr/bin/env bash
# Chained supervisor: runs each jobfile in order until every job passes a
# CONTENT check (no inf/nan perplexity), then moves to the next jobfile.
#
# Usage: ./supervise_chain.sh <tag> <gpus> <jobfile> [jobfile...]
#
# Content validation matters here: the original 92 failures were recorded as
# `inf` and passed a size-only completion check, so they looked complete.
set -u

TAG="$1"; shift
GPUS="$1"; shift

BASE=/mloscratch/homes/navasard/sparse
RUNNER="$BASE/run_eval_jobfile.py"
LOG="$BASE/checkpoints/${TAG}.log"
echo "$$" > "$BASE/checkpoints/${TAG}.supervisor.pid"

remaining_jobs() {
  /usr/bin/python3 - "$1" <<'PY'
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

for JOBFILE in "$@"; do
  printf '%s ===== jobfile %s =====\n' "$(date -u +%FT%TZ)" "$JOBFILE" >> "$LOG"
  stall=0
  while true; do
    remaining=$(remaining_jobs "$JOBFILE")
    printf '%s remaining=%s\n' "$(date -u +%FT%TZ)" "$remaining" >> "$LOG"
    [[ "$remaining" -eq 0 ]] && break

    /usr/bin/python3 "$RUNNER" "$JOBFILE" --gpus "$GPUS" --max-attempts 2 >> "$LOG" 2>&1
    after=$(remaining_jobs "$JOBFILE")

    # Give up on a jobfile that stops making progress so the chain advances.
    if [[ "$after" -ge "$remaining" ]]; then
      stall=$((stall + 1))
      printf '%s no-progress pass %s (remaining=%s)\n' \
        "$(date -u +%FT%TZ)" "$stall" "$after" >> "$LOG"
      [[ "$stall" -ge 3 ]] && break
    else
      stall=0
    fi
    sleep 20
  done
  printf '%s ===== done %s =====\n' "$(date -u +%FT%TZ)" "$JOBFILE" >> "$LOG"
done

printf '%s CHAIN COMPLETE\n' "$(date -u +%FT%TZ)" >> "$LOG"
