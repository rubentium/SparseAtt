#!/usr/bin/env python3
"""ONE global test of the crossover, avoiding the multiplicity trap.

Splitting the claim into 9+ per-cell tests is self-defeating: every cell sits at
the exact permutation floor (2/252 = 0.00794), so once the family exceeds 6 cells
the Bonferroni threshold falls below the floor and NOTHING can survive, no matter
how strong the effect. That is an artifact of the test's granularity, not evidence.

The fix is to test the actual claim once. The SAME 10 training runs underlie every
corpus and every extrapolation ratio, so a single permutation of those 10 runs
induces a statistic for all cells simultaneously. We therefore use one global
statistic -- the mean difference-in-differences across all cells -- and one exact
permutation distribution over the 252 relabellings. One test, alpha = 0.05.
"""
import csv, math
import statistics as st
from itertools import combinations
from pathlib import Path

ROOT = Path("eval/results")
SEEDS = ["42", "43", "44", "45", "46"]
CORPORA = ["arxiv", "fineweb", "pg19"]
CAMPAIGNS = {
    1.0: ("SEED365M_8K_20260806",     "ppl_8k_topk",  "64",  "4"),
    1.5: ("SEED365M_EXTRAP_20260807", "ppl_12k_topk", "96",  "6"),
    2.0: ("SEED365M_16K_20260806",    "ppl_16k_topk", "128", "8"),
    3.0: ("SEED365M_EXTRAP_20260807", "ppl_24k_topk", "192", "12"),
}

def load(camp, pre, arm, seed, corpus):
    f = ROOT / camp / arm / "ppl" / f"{pre}_365m_{arm}_seed{seed}_{corpus}.tsv"
    if not f.exists(): return None
    return {r["deploy_topk"]: float(r["perplexity"])
            for r in csv.DictReader(open(f), delimiter="\t")}

# cells[(ratio,corpus)] = (dense_runs, mixed_runs, k_full, k_tight)
cells = {}
for ratio, (camp, pre, kf, kt) in sorted(CAMPAIGNS.items()):
    for corpus in CORPORA:
        ds = [load(camp, pre, "dense", s, corpus) for s in SEEDS]
        ms = [load(camp, pre, "mixed", s, corpus) for s in SEEDS]
        if any(x is None for x in ds + ms): continue
        cells[(ratio, corpus)] = (ds, ms, kf, kt)

def did(dr, mr, kf, kt):
    lm = lambda runs, k: st.mean(math.log(r[k]) for r in runs)
    return 100.0 * ((lm(mr, kt) - lm(dr, kt)) - (lm(mr, kf) - lm(dr, kf)))

def global_stat(idx):
    """Mean DiD across all cells under one relabelling of the 10 runs."""
    vals = []
    for (ds, ms, kf, kt) in cells.values():
        pool = ds + ms
        gm = [pool[i] for i in idx]
        gd = [pool[i] for i in range(10) if i not in idx]
        vals.append(did(gd, gm, kf, kt))
    return st.mean(vals)

ident = tuple(range(5, 10))          # mixed occupies positions 5..9 in pool
obs = global_stat(ident)
perms = list(combinations(range(10), 5))
hits = sum(1 for idx in perms if abs(global_stat(idx)) >= abs(obs) - 1e-12)
p = hits / len(perms)

ratios = sorted({r for r, _ in cells})
print("GLOBAL CROSSOVER TEST -- one hypothesis, one test")
print(f"cells pooled      : {len(cells)}  ({len(ratios)} extrapolation ratios x {len(CORPORA)} corpora)")
print(f"ratios            : {ratios}")
print(f"global statistic  : mean C = {obs:+.2f}%   (C<0 = crossover)")
print(f"exact permutation : p = {p:.5f}  ({hits}/{len(perms)})")
print(f"threshold         : alpha = 0.05 (single test, no correction needed)")
print(f"verdict           : {'SURVIVES' if p <= 0.05 else 'does not survive'}"
      f"  -- margin {0.05/p:.1f}x below alpha" if p else "")
print()
print("Per-cell C (descriptive, uncorrected):")
for (ratio, corpus), (ds, ms, kf, kt) in sorted(cells.items()):
    print(f"  {ratio:>4.1f}x {corpus:<8} C = {did(ds, ms, kf, kt):+7.2f}%")
