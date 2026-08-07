#!/usr/bin/env python3
"""Design-appropriate PAIRED analysis of the global crossover statistic.

Reviewer A (v8) observed that Dense and Mixed runs share seed numbers, so the two
arms are matched: seed s fixes the initialisation draw and the data order for both
arms. The randomisation unit is therefore the SEED PAIR, not the individual run,
and the design-appropriate reference distribution is the 2^5 = 32 within-pair sign
flips -- not the C(10,5) = 252 unpaired relabellings used in v8.

This matters. The unpaired test assumes the ten runs are exchangeable across arms,
which the paired construction contradicts. Under the paired scheme the two-sided
floor is 2/32 = 0.0625, which lies ABOVE alpha = 0.05: no two-sided paired result
can be significant at n = 5 seeds regardless of effect size. The one-sided floor is
1/32 = 0.03125, which is below 0.05 -- so a directional claim remains testable, but
only if the direction was fixed in advance.

This script reports, from the same data as crossover_global_test.py:
  1. the observed global statistic (identical value; paired decomposition)
  2. the five per-seed values that carry the whole test
  3. the exact paired sign-flip p-values, one- and two-sided
  4. leave-one-corpus-out and leave-one-length-out sensitivity
  5. a bootstrap interval for the estimand over seed pairs
"""
import csv, math
import statistics as st
from itertools import product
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
    if not f.exists():
        return None
    return {r["deploy_topk"]: float(r["perplexity"])
            for r in csv.DictReader(open(f), delimiter="\t")}


# per_seed[(ratio, corpus)][seed] = paired difference-in-differences, in percent
per_seed = {}
for ratio, (camp, pre, kf, kt) in sorted(CAMPAIGNS.items()):
    for corpus in CORPORA:
        vals = {}
        for s in SEEDS:
            d = load(camp, pre, "dense", s, corpus)
            m = load(camp, pre, "mixed", s, corpus)
            if d is None or m is None:
                vals = None
                break
            tight = math.log(m[kt]) - math.log(d[kt])
            full = math.log(m[kf]) - math.log(d[kf])
            vals[s] = 100.0 * (tight - full)
        if vals:
            per_seed[(ratio, corpus)] = vals

cells = sorted(per_seed)
print(f"cells resolved: {len(cells)}  seeds: {len(SEEDS)}")


def seed_means(cell_subset):
    """Mean DiD per seed, averaged over the given cells."""
    return [st.mean(per_seed[c][s] for c in cell_subset) for s in SEEDS]


def paired_p(D):
    """Exact within-pair sign-flip test on the per-seed values D."""
    obs = st.mean(D)
    dist = [st.mean(sgn * d for sgn, d in zip(signs, D))
            for signs in product((1, -1), repeat=len(D))]
    n = len(dist)
    one = sum(1 for v in dist if v <= obs + 1e-12) / n
    two = sum(1 for v in dist if abs(v) >= abs(obs) - 1e-12) / n
    return obs, one, two, n


D = seed_means(cells)
obs, p1, p2, n = paired_p(D)

print("\n--- per-seed global statistic (the 5 values the test rests on) ---")
for s, v in zip(SEEDS, D):
    print(f"  seed {s}: {v:+7.3f} %")
print(f"\nobserved mean C            : {obs:+.3f} %")
print(f"paired sign-flip, one-sided: p = {p1:.5f}   (floor 1/{n} = {1/n:.5f})")
print(f"paired sign-flip, two-sided: p = {p2:.5f}   (floor 2/{n} = {2/n:.5f})")
print(f"unpaired v8 comparison     : p = 0.00794 (floor 2/252) -- assumes arms exchangeable")

print("\n--- leave-one-corpus-out ---")
for drop in CORPORA:
    sub = [c for c in cells if c[1] != drop]
    o, a, b, _ = paired_p(seed_means(sub))
    print(f"  drop {drop:8s} ({len(sub)} cells): C = {o:+7.3f} %   one-sided p = {a:.5f}")

print("\n--- leave-one-length-out ---")
for drop in sorted(CAMPAIGNS):
    sub = [c for c in cells if c[0] != drop]
    o, a, b, _ = paired_p(seed_means(sub))
    print(f"  drop {drop:.1f}x   ({len(sub)} cells): C = {o:+7.3f} %   one-sided p = {a:.5f}")

print("\n--- bootstrap over seed pairs (10000 resamples, percentile) ---")
import random
random.seed(0)
boot = [st.mean(random.choices(D, k=len(D))) for _ in range(10000)]
boot.sort()
print(f"  mean C = {obs:+.3f} %   95% CI [{boot[250]:+.3f}, {boot[9750]:+.3f}] %")
print("  (n=5 clusters: this interval is indicative, not exact)")
