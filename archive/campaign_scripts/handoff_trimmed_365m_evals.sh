#!/usr/bin/env bash
set -u

BASE=/mloscratch/homes/navasard/sparse
RESULTS="$BASE/SparseAtt/eval/results/M2D_365M_MULTISEED_20260731"
LOG="$BASE/checkpoints/m2d_365m_multiseed_trim_handoff_20260731.log"
SUPERVISOR=148
RUNNER=153
ACTIVE_PIDS=(33323 33763 33822 50376)

printf '%s waiting for active jobs\n' "$(date -u +%FT%TZ)" >> "$LOG"
while true; do
  active=0
  for pid in "${ACTIVE_PIDS[@]}"; do
    state=$(ps -o stat= -p "$pid" 2>/dev/null || true)
    if [[ -n "$state" && "$state" != Z* ]]; then
      active=$((active + 1))
    fi
  done
  if [[ "$active" -eq 0 ]]; then
    break
  fi
  printf '%s active=%s\n' "$(date -u +%FT%TZ)" "$active" >> "$LOG"
  sleep 30
done

kill "$RUNNER" 2>/dev/null || true
kill "$SUPERVISOR" 2>/dev/null || true
sleep 2

cp "$RESULTS/jobs.json" "$RESULTS/jobs.full.json"
if [[ -f "$RESULTS/jobs.status.json" ]]; then
  cp "$RESULTS/jobs.status.json" "$RESULTS/jobs.full.status.json"
fi
cp "$RESULTS/jobs.trimmed.json" "$RESULTS/jobs.json"
rm -f "$BASE/checkpoints/m2d_365m_multiseed_evals_20260731.runner.pid"

nohup setsid -f "$BASE/supervise_365m_anneal_evals.sh" \
  </dev/null \
  >"$BASE/checkpoints/m2d_365m_multiseed_evals_20260731.trimmed.bootstrap.log" \
  2>&1 &
printf '%s launched trimmed queue\n' "$(date -u +%FT%TZ)" >> "$LOG"
