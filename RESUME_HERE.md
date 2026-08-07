# Pickup note — 365M seeded 16k ladder (written 2026-08-06 ~17:40 local / 00:40 UTC)

## What is running
Detached dispatcher (survives disconnect: PPID 1, own session, no TTY):
    eval/run_seed365m_ladder.py     log: /tmp/seed365m.log
45 jobs = 3 arms (dense/mixed/m2d20) x 5 training seeds (42-46) x 3 corpora,
16k moba top-k ladder k=128/64/32/16/8. ~4 min/job, 4 GPUs => ~45 min total.
Hard deadline built in: DEADLINE_TS=1786080600 (22:30 local).

Results land in: eval/results/SEED365M_16K_20260806/<arm>/ppl/*.tsv
NOTE eval/results/ is gitignored - these TSVs are NOT captured by git.

## Check status
    grep -c "\[ok\]" /tmp/seed365m.log      # want 45
    grep FAIL /tmp/seed365m.log             # want empty
    ps -eo pid,ppid,args | grep [r]un_seed365m_ladder

## When all 45 are done
    python3 analysis/analyze_seed365m_ladder.py

The dispatcher is RESUMABLE and idempotent: re-running skips any TSV that
already has the full 5-row ladder. Safe to just re-launch if it died:
    cd /mloscratch/homes/navasard/sparse/SparseAtt && \
      setsid env DEADLINE_TS=1786080600 NGPU=4 nohup \
      /mloscratch/homes/navasard/conda/bin/python3.13 \
      eval/run_seed365m_ladder.py > /tmp/seed365m.log 2>&1 < /dev/null &

## Why this run exists
The densified 3B 16k ladder (eval/results/SCALE3B_20260802, analysis/
analyze_densified_frontier.py) showed a bracketed INTERIOR optimum in every
arm x corpus - a real U-curve, invisible on the old 3-point grid. It also
overturned the "16k is the weak stratum" claim: that rested on FineWeb-ONLY
coverage. With arxiv+pg19 added, Mixed beats Dense 14/15 at 16k (median
-3.93%), vs the previously reported 3/10.

365M is the ONLY tier with real training seeds, so this run puts error bars
on the U-curve. Analyzer answers two SEPARATE questions:
  Q1 is argmin-k stable across seeds (is the U-curve real?)
  Q2 does Mixed beat Dense at matched budget (exact permutation test,
     252 relabellings, min p=0.0079 - unlike the n=2 paired case this
     CAN reach significance)

## Validation already banked (2 independent checks, both passed)
  - 3B 16k fineweb new-vs-published: matches to 4 dp
  - 365M seed42 pg19 new-vs-published: matches to ~0.004%
So the new harness is measuring the same thing as the original.

## Still open / next
  - 30k minima are all EDGE (k=15), pathological-baseline regime. Do NOT
    sell as an efficiency win.
  - M2D20 beats Dense only 3/15 at 30k - real negative result (anneal
    degrades at long ctx).
  - COST_QUALITY_FRONTIER.md 16k row + make_paper_figures.py FRONTIER_*
    constants still carry the OLD 16k numbers. Update after this run.
  - HANDOFF.md "16k is weakest stratum" claim needs revising.
  - Repo is 3 commits ahead of origin, tree clean. Pod has NO github creds -
    push from a machine that does: git push origin main
  - Figures need PYTHONPATH=/mloscratch/homes/navasard/pylibs/lib/python3.10/site-packages
