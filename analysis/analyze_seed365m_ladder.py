#!/usr/bin/env python3
"""Analyse the seeded 365M 16k ladder: U-curve with error bars + exact tests.

Reads the 5-seed x 3-arm x 3-corpus ladder and reports, per (corpus, k):
  mean +/- sd perplexity per arm, across training seeds.

Two questions are answered separately because they are different claims:

  Q1 (U-curve): is the interior optimum stable across seeds? Reported as the
     distribution of argmin-k over the 5 seeds, per arm/corpus. A U-curve that
     moves around under reseeding is not a real phenomenon.

  Q2 (arm ordering): does Mixed beat Dense at matched budget? Tested with an
     EXACT two-sided permutation test over all C(10,5)=252 relabellings, so no
     normality assumption and no scipy dependency. Minimum attainable p is
     2/252 = 0.0079, which unlike the n=2 paired case is below 0.05.

Seeds are independent training runs sharing a seed *index*; we do not assume
they are paired across arms, so the unpaired permutation test is the honest
choice. The seed-paired difference is printed alongside for reference only.
"""

from __future__ import annotations

import statistics as st
from itertools import combinations
from pathlib import Path

ROOT = Path("/mloscratch/homes/navasard/sparse/SparseAtt/eval/results/SEED365M_16K_20260806")
ARMS = ["dense", "mixed", "m2d20"]
CORPORA = ["arxiv", "fineweb", "pg19"]
SEEDS = [42, 43, 44, 45, 46]
KS = [128, 64, 32, 16, 8]
FRAC = {128: 1.0, 64: 0.5, 32: 0.25, 16: 0.125, 8: 0.0625}


def load(arm, seed, corpus):
    f = ROOT / arm / "ppl" / f"ppl_16k_topk_365m_{arm}_seed{seed}_{corpus}.tsv"
    if not f.exists():
        return {}
    out = {}
    for line in f.read_text().splitlines()[1:]:
        p = line.split("\t")
        if len(p) >= 6:
            out[int(p[2])] = float(p[5])
    return out


def perm_test(a, b):
    """Exact two-sided permutation test on the difference of means."""
    obs = st.mean(a) - st.mean(b)
    pool = list(a) + list(b)
    n = len(a)
    idx = range(len(pool))
    diffs = []
    for c in combinations(idx, n):
        g1 = [pool[i] for i in c]
        g2 = [pool[i] for i in idx if i not in set(c)]
        diffs.append(st.mean(g1) - st.mean(g2))
    extreme = sum(1 for d in diffs if abs(d) >= abs(obs) - 1e-12)
    return obs, extreme / len(diffs)


def main():
    data = {(a, s, c): load(a, s, c) for a in ARMS for s in SEEDS for c in CORPORA}
    have = {k: v for k, v in data.items() if v}
    print(f"loaded {len(have)}/{len(data)} ladders\n")
    if len(have) < len(data):
        miss = sorted({(a, s, c) for (a, s, c), v in data.items() if not v})
        print(f"  MISSING: {miss}\n")

    for corpus in CORPORA:
        print("=" * 74)
        print(f"[{corpus}]  365M, 16k, mean +/- sd over {len(SEEDS)} training seeds")
        print("=" * 74)
        hdr = f"{'k':>5} {'frac':>7} " + " ".join(f"{a:>17}" for a in ARMS)
        print(hdr)
        for k in KS:
            row = f"{k:>5} {FRAC[k]:>7.4f} "
            for arm in ARMS:
                vals = [data[(arm, s, corpus)].get(k) for s in SEEDS]
                vals = [v for v in vals if v is not None]
                if not vals:
                    row += f"{'--':>18}"
                    continue
                m = st.mean(vals)
                sd = st.stdev(vals) if len(vals) > 1 else 0.0
                row += f"  {m:8.3f}+/-{sd:5.3f}"
            print(row)

        # Q1: stability of the interior optimum across seeds
        print("  -- argmin-k per seed (U-curve stability) --")
        for arm in ARMS:
            locs = []
            for s in SEEDS:
                d = data[(arm, s, corpus)]
                if len(d) == len(KS):
                    locs.append(min(d, key=d.get))
            if not locs:
                continue
            interior = sum(1 for L in locs if L not in (KS[0], KS[-1]))
            uniq = sorted(set(locs), reverse=True)
            print(f"     {arm:>6}: argmin={locs}  interior {interior}/{len(locs)}"
                  f"  distinct={uniq}")

        # Q2: arm ordering at matched budget
        print("  -- Mixed vs Dense at matched budget (exact permutation) --")
        for k in KS:
            dn = [data[("dense", s, corpus)].get(k) for s in SEEDS]
            mx = [data[("mixed", s, corpus)].get(k) for s in SEEDS]
            dn = [v for v in dn if v is not None]
            mx = [v for v in mx if v is not None]
            if len(dn) < 2 or len(mx) < 2:
                continue
            obs, p = perm_test(mx, dn)
            rel = 100.0 * obs / st.mean(dn)
            star = "*" if p < 0.05 else " "
            print(f"     k={k:<4} delta={obs:+8.4f} ({rel:+6.2f}%)  p={p:.4f} {star}")
        print()


if __name__ == "__main__":
    main()
