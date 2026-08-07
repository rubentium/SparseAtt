#!/usr/bin/env python3
"""Crossover interaction as a DOSE-RESPONSE in extrapolation ratio.

Same difference-in-differences statistic and same exact permutation test as
crossover_interaction_test.py, evaluated at every extrapolation ratio for which
the seeded 365M ladder has data. Family is now all corpus x span cells.
"""
import csv, math, sys
import statistics as st
from itertools import combinations
from pathlib import Path

ROOT = Path("eval/results")
SEEDS = ["42", "43", "44", "45", "46"]
CORPORA = ["arxiv", "fineweb", "pg19"]

# ratio -> (campaign, prefix, k_full, k_tight)
CAMPAIGNS = {
    1.0: ("SEED365M_8K_20260806",     "ppl_8k_topk",  "64",  "4"),
    1.5: ("SEED365M_EXTRAP_20260807", "ppl_12k_topk", "96",  "6"),
    2.0: ("SEED365M_16K_20260806",    "ppl_16k_topk", "128", "8"),
    3.0: ("SEED365M_EXTRAP_20260807", "ppl_24k_topk", "192", "12"),
}


def load(campaign, prefix, arm, seed, corpus):
    f = ROOT / campaign / arm / "ppl" / f"{prefix}_365m_{arm}_seed{seed}_{corpus}.tsv"
    if not f.exists():
        return None
    out = {}
    for r in csv.DictReader(open(f), delimiter="\t"):
        out[r["deploy_topk"]] = float(r["perplexity"])
    return out


def did(dense_runs, mixed_runs, k_full, k_tight):
    def lm(runs, k):
        return st.mean(math.log(r[k]) for r in runs)
    return 100.0 * ((lm(mixed_runs, k_tight) - lm(dense_runs, k_tight))
                    - (lm(mixed_runs, k_full) - lm(dense_runs, k_full)))


rows, avail = [], []
for ratio, (camp, pre, kf, kt) in sorted(CAMPAIGNS.items()):
    d = [load(camp, pre, "dense", s, c) for s in SEEDS for c in [None]] if False else None
    cells = {}
    complete = True
    for corpus in CORPORA:
        ds = [load(camp, pre, "dense", s, corpus) for s in SEEDS]
        ms = [load(camp, pre, "mixed", s, corpus) for s in SEEDS]
        if any(x is None for x in ds + ms):
            complete = False; break
        obs = did(ds, ms, kf, kt)
        pool = ds + ms
        hits = tot = 0
        for idx in combinations(range(10), 5):
            gm = [pool[i] for i in idx]
            gd = [pool[i] for i in range(10) if i not in idx]
            tot += 1
            if abs(did(gd, gm, kf, kt)) >= abs(obs) - 1e-12:
                hits += 1
        cells[corpus] = (obs, hits / tot)
    if complete:
        avail.append(ratio); rows.append((ratio, kf, kt, cells))

nfam = len(rows) * len(CORPORA)
alpha = 0.05 / nfam if nfam else float("nan")
print("CROSSOVER AS A DOSE-RESPONSE IN EXTRAPOLATION RATIO")
print("C = [log(mix_tight)-log(dense_tight)] - [log(mix_full)-log(dense_full)], C<0 = crossover")
print(f"ratios with complete data: {avail}")
print(f"unified family = {nfam} cells -> Bonferroni alpha = {alpha:.5f}; exact floor = 2/252 = 0.00794")
print()
hdr = f"{'ratio':>6} {'evallen':>8} {'k_full':>7} {'k_tight':>8} | " + " ".join(f"{c:>18}" for c in CORPORA)
print(hdr); print("-" * len(hdr))
for ratio, kf, kt, cells in rows:
    cs = " ".join(f"{cells[c][0]:+8.2f}% p={cells[c][1]:.4f}" for c in CORPORA)
    print(f"{ratio:>6.1f} {int(8192*ratio):>8} {kf:>7} {kt:>8} | {cs}")
print()
surv = sum(1 for _, _, _, cl in rows for c in CORPORA if cl[c][1] <= alpha)
print(f"cells surviving unified Bonferroni: {surv}/{nfam}")
print()
print("Monotonicity in extrapolation ratio (mean C across corpora):")
for ratio, _, _, cells in rows:
    m = st.mean(cells[c][0] for c in CORPORA)
    print(f"  {ratio:.1f}x  mean C = {m:+7.2f}%   {'#' * max(0, int(-m))}")
