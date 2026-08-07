"""In-span (8k) seeded ladder analysis for the 365M tier.

Closes the cross-tier confound in INSPAN_CONTROL.md: the in-span arm is now the
same tier, same 5 seeds, same checkpoints and the same evaluated-token count
(48 x 8192 = 24 x 16384 = 393,168) as the out-of-span 16k arm.
"""
import csv
import statistics as st
from itertools import combinations
from pathlib import Path

ROOT = Path("eval/results/SEED365M_8K_20260806")
SEEDS = ["42", "43", "44", "45", "46"]
ARMS = ["dense", "mixed", "m2d20"]
DS = ["arxiv", "fineweb", "pg19"]
LAD = ["64", "31", "16", "8", "4"]
SLASH = "/"


def load(arm, seed, ds):
    f = ROOT / arm / "ppl" / f"ppl_8k_topk_365m_{arm}_seed{seed}_{ds}.tsv"
    out = {}
    for r in csv.DictReader(open(f), delimiter="\t"):
        out[r["deploy_topk"]] = float(r["perplexity"])
    return out


def perm_p(a, b):
    obs = st.mean(a) - st.mean(b)
    pool = a + b
    n = len(a)
    hits = tot = 0
    for idx in combinations(range(len(pool)), n):
        g1 = [pool[i] for i in idx]
        g2 = [pool[i] for i in range(len(pool)) if i not in idx]
        tot += 1
        if abs(st.mean(g1) - st.mean(g2)) >= abs(obs) - 1e-12:
            hits += 1
    return hits / tot


hdr = " ".join(f"k={k:<5}" for k in LAD)
print(f"{'corpus':8} {'arm':7} {hdr}  {'argmin/seed':<17} best-vs-full%")
print("-" * 108)

gains, curves = {}, {}
for ds in DS:
    for arm in ARMS:
        per = [load(arm, s, ds) for s in SEEDS]
        means = [st.mean(p[k] for p in per) for k in LAD]
        argmins = [LAD[min(range(5), key=lambda i: p[LAD[i]])] for p in per]
        full, best = means[0], min(means)
        gains[(ds, arm)] = (best - full) / full * 100
        curves[(ds, arm)] = per
        cells = " ".join(f"{m:7.3f}" for m in means)
        print(f"{ds:8} {arm:7} {cells}  {SLASH.join(argmins):<17} {gains[(ds, arm)]:+7.3f}%")

print()
print("IN-SPAN (8k, 365M, n=5), matched evaluated tokens = 393,168")
print("best budget vs that arm's own full attention; negative = sparsity helps")
for ds in DS:
    row = "  ".join(f"{a}={gains[(ds, a)]:+.2f}%" for a in ARMS)
    print(f"  {ds:8} {row}")

print()
print("Mixed vs Dense at each budget (in-span), exact unpaired permutation:")
for ds in DS:
    for k in LAD:
        d = [curves[(ds, "dense")][i][k] for i in range(5)]
        m = [curves[(ds, "mixed")][i][k] for i in range(5)]
        delta = (st.mean(m) - st.mean(d)) / st.mean(d) * 100
        print(f"  {ds:8} k={k:<4} mixed-vs-dense {delta:+7.2f}%  p={perm_p(m, d):.4f}")
