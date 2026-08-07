#!/usr/bin/env bash
# Waits for a predecessor supervisor to finish, then starts a follow-on chain.
# Used to queue work behind an in-flight supervisor without killing it --
# killing mid-job can leave partially written TSVs that pass validation.
#
# Waits on the predecessor's "CHAIN COMPLETE" log marker, NOT on PID liveness:
# a pid file outlives its process, and a recycled PID reads as alive forever.
# That exact failure stalled the seed-42 chain for ~5h on 2026-08-02.
#
# Usage: ./chain_after.sh <predecessor-log> <tag> <gpus> <jobfile> [jobfile...]
set -u

WAIT_LOG="$1"; shift
TAG="$1"; shift
GPUS="$1"; shift

BASE=/mloscratch/homes/navasard/sparse
LOG="$BASE/checkpoints/${TAG}.log"

printf '%s waiting for CHAIN COMPLETE in %s\n' "$(date -u +%FT%TZ)" "$WAIT_LOG" >> "$LOG"
while ! grep -q 'CHAIN COMPLETE' "$WAIT_LOG" 2>/dev/null; do
  sleep 60
done
printf '%s predecessor finished, starting chain\n' "$(date -u +%FT%TZ)" >> "$LOG"

exec "$BASE/supervise_chain.sh" "$TAG" "$GPUS" "$@"
