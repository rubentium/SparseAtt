#!/usr/bin/env python3
"""Recompute matched-budget win counts at 16k and 30k on the densified ladder.

The published frontier used a 3-point grid (full / 0.25 / 0.125) at 16k and
30k, which is why 16k read as the weakest stratum. This recomputes on the
full 5-point ladder now that it exists.
"""

from pathlib import Path

BASE = Path("/mloscratch/homes/navasard/sparse/SparseAtt/eval/results/SCALE3B_20260802")
ARMS = ["3b_dense", "3b_mixed", "3b_m2d20"]
CORPORA = ["arxiv", "fineweb", "pg19"]


def load(arm, tag, corpus):
    f = BASE / arm / "ppl" / f"ppl_{tag}_topk_{arm}_{corpus}.tsv"
    if not f.exists():
        return {}
    out = {}
    for line in f.read_text().splitlines()[1:]:
        p = line.split("\t")
        if len(p) < 6:
            continue
        out[int(p[2])] = float(p[5])
    return out


def main():
    for tag in ("16k", "30k"):
        print(f"\n{'='*74}\n{tag}  --  densified 5-point ladder\n{'='*74}")
        wins = ties = losses = 0
        deltas = []
        m2d_wins = 0
        m2d_total = 0
        for corpus in CORPORA:
            d = load("3b_dense", tag, corpus)
            m = load("3b_mixed", tag, corpus)
            a = load("3b_m2d20", tag, corpus)
            if not (d and m):
                print(f"\n[{corpus}] MISSING")
                continue
            print(f"\n[{corpus}]")
            print(f"  {'k':>5} {'frac':>8} {'Dense':>9} {'Mixed':>9} "
                  f"{'M2D20':>9} {'M vs D':>9}")
            for k in sorted(d, reverse=True):
                if k not in m:
                    continue
                rel = (m[k] - d[k]) / d[k] * 100
                deltas.append(rel)
                if rel < -0.05:
                    wins += 1
                elif rel > 0.05:
                    losses += 1
                else:
                    ties += 1
                av = a.get(k)
                if av is not None:
                    m2d_total += 1
                    if av < d[k]:
                        m2d_wins += 1
                print(f"  {k:>5} {k/max(d):>8.4f} {d[k]:>9.4f} {m[k]:>9.4f} "
                      f"{(f'{av:.4f}' if av else '--'):>9} {rel:>8.2f}%")

            # interior optimum check
            for name, series in (("Dense", d), ("Mixed", m), ("M2D20", a)):
                if len(series) >= 3:
                    ks = sorted(series, reverse=True)
                    best = min(ks, key=lambda x: series[x])
                    interior = best != ks[0] and best != ks[-1]
                    full = series[ks[0]]
                    gain = (series[best] - full) / full * 100
                    print(f"    {name:>6}: min at k={best:<4} "
                          f"({'interior' if interior else 'EDGE'}), "
                          f"{gain:+.2f}% vs full attention")

        n = wins + ties + losses
        med = sorted(deltas)[len(deltas)//2] if deltas else 0
        print(f"\n  --> Mixed beats Dense in {wins} of {n} cells "
              f"(ties {ties}, losses {losses}), median {med:+.2f}%")
        if m2d_total:
            print(f"  --> M2D20 beats Dense in {m2d_wins} of {m2d_total} cells")


if __name__ == "__main__":
    main()
