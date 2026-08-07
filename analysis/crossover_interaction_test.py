"""Curve-level crossover test.

Reviewers independently made the same point: testing 15 marginal cells is the
wrong family. The hypothesis is a single interaction -- "the Mixed-minus-Dense
gap changes sign with budget" -- which is one statistic per corpus, not five.

Statistic (difference-in-differences, on the log scale so it is a clean ratio):
    C = [log(mixed_tight) - log(dense_tight)] - [log(mixed_full) - log(dense_full)]
C < 0 means Mixed gains relative to Dense as the budget tightens: the crossover.

Test: exact unpaired permutation of the 10 training runs into two arms of 5.
Each run contributes BOTH its full-budget and tight-budget perplexity, so
permuting whole runs preserves the within-run correlation between budgets.

With 3 corpora the family is 3 tests, so Bonferroni alpha = 0.05/3 = 0.0167,
which is ABOVE the exact two-sided floor of 2/C(10,5) = 0.0079. Unlike the
15-cell framing, familywise significance is therefore reachable.
"""
import csv
import math
import statistics as st
from itertools import combinations
from pathlib import Path

ROOT = Path("eval/results")
SEEDS = ["42", "43", "44", "45", "46"]
CORPORA = ["arxiv", "fineweb", "pg19"]

CAMPAIGNS = {
    "8k  (in span)":      ("SEED365M_8K_20260806", "ppl_8k_topk", "64", "4"),
    "16k (out of span)":  ("SEED365M_16K_20260806", "ppl_16k_topk", "128", "8"),
}


def load(campaign, prefix, arm, seed, corpus):
    f = ROOT / campaign / arm / "ppl" / f"{prefix}_365m_{arm}_seed{seed}_{corpus}.tsv"
    out = {}
    for r in csv.DictReader(open(f), delimiter="\t"):
        out[r["deploy_topk"]] = float(r["perplexity"])
    return out


def did(dense_runs, mixed_runs, k_full, k_tight):
    """Difference-in-differences on log perplexity, in percent."""
    def lm(runs, k):
        return st.mean(math.log(r[k]) for r in runs)
    gap_tight = lm(mixed_runs, k_tight) - lm(dense_runs, k_tight)
    gap_full = lm(mixed_runs, k_full) - lm(dense_runs, k_full)
    return 100.0 * (gap_tight - gap_full)


print("CURVE-LEVEL CROSSOVER TEST (arm x budget interaction)")
print("H0: the Mixed-minus-Dense gap is the same at full and tight budget")
print("C < 0  =>  Mixed improves relative to Dense as budget tightens")
print("family = 3 corpora per span; Bonferroni alpha = 0.0167; exact floor = 0.0079")
print()

for span, (campaign, prefix, k_full, k_tight) in CAMPAIGNS.items():
    print(f"--- {span}   full k={k_full}, tight k={k_tight} ---")
    for corpus in CORPORA:
        d = [load(campaign, prefix, "dense", s, corpus) for s in SEEDS]
        m = [load(campaign, prefix, "mixed", s, corpus) for s in SEEDS]
        obs = did(d, m, k_full, k_tight)

        pool = d + m
        hits = tot = 0
        for idx in combinations(range(10), 5):
            g_m = [pool[i] for i in idx]
            g_d = [pool[i] for i in range(10) if i not in idx]
            stat = did(g_d, g_m, k_full, k_tight)
            tot += 1
            if abs(stat) >= abs(obs) - 1e-12:
                hits += 1
        p = hits / tot
        verdict = "SURVIVES Bonferroni" if p <= 0.0167 else "not familywise sig."
        print(f"  {corpus:8} C = {obs:+7.2f}%   p = {p:.4f}  ({hits}/{tot})   {verdict}")
    print()
