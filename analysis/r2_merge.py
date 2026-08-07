#!/usr/bin/env python3
"""Merge the two R2 temperature grids and compute the oracle bound over their union.

The narrow sweep covered tau in {0.9, 0.95, 1.0, 1.05, 1.1} and the wide sweep
{1.0, 1.1, 1.2, 1.3, 1.45}. Neither alone gives the true oracle: the narrow grid
could not rule out an optimum above 1.1, and the wide grid denied the arms any
tau below 1.0. Taking the best over the union is the correct upper bound.
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path("analysis")
FILES = [ROOT / "R2_CALIBRATION_PROBE.tsv", ROOT / "R2_CALIBRATION_PROBE_WIDE.tsv"]
K_FULL, K_TIGHT = 64, 4

# ppl[(arm, seed, budget, corpus)][tau] = perplexity
ppl = defaultdict(dict)
for f in FILES:
    if not f.exists():
        print(f"[warn] missing {f}")
        continue
    for r in csv.DictReader(open(f), delimiter="\t"):
        key = (r["arm"], int(r["seed"]), int(r["budget"]), r["corpus"])
        ppl[key][float(r["tau"])] = float(r["ppl"])

taus = sorted({t for d in ppl.values() for t in d})
print(f"union grid: {taus}")

seeds = sorted({k[1] for k in ppl})
corpora = sorted({k[3] for k in ppl})

base_vals, orac_vals = [], []
best_tau = defaultdict(list)
per_seed_base, per_seed_orac = defaultdict(list), defaultdict(list)

for seed in seeds:
    for c in corpora:
        cell = {}
        ok = True
        for arm in ("dense", "mixed"):
            for bud in (K_FULL, K_TIGHT):
                d = ppl.get((arm, seed, bud, c))
                if not d or 1.0 not in d:
                    ok = False
                    break
                t_star = min(d, key=lambda t: d[t])
                cell[(arm, bud)] = (d[1.0], d[t_star])
                best_tau[(arm, bud)].append(t_star)
        if not ok:
            continue
        lg = math.log
        dt, mt = cell[("dense", K_TIGHT)], cell[("mixed", K_TIGHT)]
        df, mf = cell[("dense", K_FULL)], cell[("mixed", K_FULL)]
        b = 100.0 * ((lg(mt[0]) - lg(dt[0])) - (lg(mf[0]) - lg(df[0])))
        o = 100.0 * ((lg(mt[1]) - lg(dt[1])) - (lg(mf[1]) - lg(df[1])))
        base_vals.append(b)
        orac_vals.append(o)
        per_seed_base[seed].append(b)
        per_seed_orac[seed].append(o)

base = sum(base_vals) / len(base_vals)
orac = sum(orac_vals) / len(orac_vals)

print(f"\ncells: {len(base_vals)}  ({len(seeds)} seeds x {len(corpora)} corpora)")
print(f"mean C, published path (tau = 1)      : {base:+7.3f} %")
print(f"mean C, oracle-recalibrated both arms : {orac:+7.3f} %")
print(f"fraction of crossover explained       : {100.0*(1-orac/base):+6.1f} %")

print("\nchosen temperature (oracle) by arm and budget:")
for arm in ("dense", "mixed"):
    for bud in (K_FULL, K_TIGHT):
        ts = best_tau[(arm, bud)]
        if ts:
            uniq = sorted(set(ts))
            print(f"  {arm:<6} k={bud:>3}: mean {sum(ts)/len(ts):.4f}  values {uniq}")

print("\nper-seed C (published -> oracle):")
for s in seeds:
    b = sum(per_seed_base[s]) / len(per_seed_base[s])
    o = sum(per_seed_orac[s]) / len(per_seed_orac[s])
    print(f"  seed {s}: {b:+7.3f} -> {o:+7.3f}")

# Sign test over seeds on the oracle-recalibrated statistic.
neg = sum(1 for s in seeds
          if sum(per_seed_orac[s]) / len(per_seed_orac[s]) < 0)
print(f"\nseeds with C < 0 after recalibration: {neg}/{len(seeds)}")
print(f"paired one-sided sign-flip floor      : {1/2**len(seeds):.5f}")
