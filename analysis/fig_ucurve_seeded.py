#!/usr/bin/env python3
"""Headline figure: the seeded 365M 16k U-curve (n=5) + the 8k in-span null.

Replaces the old fig10, which plotted 365M at 30,720 from a SINGLE seed (43).
That was the wrong regime on two counts:
  - 30k minima are EDGE minima in a pathological-baseline regime, so a figure
    captioned "the U-curve" at 30k overstates what the data shows;
  - it was n=1, while the seeded campaign gives n=5 at 16k with ZERO variance
    in argmin location.

Panel layout (3 wide, one per corpus) + a 4th in-span control panel:
  (a-c) 16k out-of-span ladder, mean +/- sd ribbon over 5 training seeds,
        interior minimum marked per arm.
  (d)   the control: best-budget gain over full attention, 8k in-span vs 16k
        out-of-span. This is the panel that shows the effect is extrapolation
        repair rather than a general sparsity benefit.

Colours are Okabe-Ito, assigned to ARMS ONLY (never to corpora), so the mapping
is consistent with every other arm-coloured figure in the paper.
"""

from __future__ import annotations

import csv
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path("/mloscratch/homes/navasard/sparse/SparseAtt/eval/results/SEED365M_16K_20260806")
ARMS = ["dense", "mixed", "m2d20"]
LABEL = {"dense": "Dense", "mixed": "Mixed", "m2d20": "M\u2192D20"}
# Okabe-Ito, colourblind-safe; redundant marker + linestyle for greyscale.
STYLE = {
    "dense": ("#0072B2", "o", "-"),
    "mixed": ("#D55E00", "s", "--"),
    "m2d20": ("#009E73", "^", "-."),
}
CORPORA = ["arxiv", "fineweb", "pg19"]
NICE = {"arxiv": "arXiv", "fineweb": "FineWeb", "pg19": "PG19"}
SEEDS = [42, 43, 44, 45, 46]
KS = [128, 64, 32, 16, 8]

# 8k in-span control: 365M, n=5, campaign SEED365M_8K_20260806.
# WITHIN-TIER. Same tier, seeds, checkpoints, block size and evaluated-token
# count (48*8192 == 24*16384 == 393,168) as the 16k out-of-span ladder above;
# only the span differs. Supersedes the earlier 3B/n=1 numbers, which were
# cross-tier and therefore confounded scale with span.
INSPAN_ROOT = ROOT.parent / "SEED365M_8K_20260806"
INSPAN_KS = ["64", "31", "16", "8", "4"]  # 64 = full attention at 8k


def load_inspan():
    out = {}
    for corpus in CORPORA:
        out[corpus] = {}
        for arm in ARMS:
            per_seed = []
            for seed in SEEDS:
                f = (INSPAN_ROOT / arm / "ppl" /
                     f"ppl_8k_topk_365m_{arm}_seed{seed}_{corpus}.tsv")
                d = {}
                for r in csv.DictReader(open(f), delimiter="\t"):
                    d[r["deploy_topk"]] = float(r["perplexity"])
                per_seed.append(d)
            out[corpus][arm] = [st.mean(d[k] for d in per_seed)
                                for k in INSPAN_KS]
    return out



def load(arm, seed, corpus):
    f = ROOT / arm / "ppl" / f"ppl_16k_topk_365m_{arm}_seed{seed}_{corpus}.tsv"
    out = {}
    for line in f.read_text().splitlines()[1:]:
        p = line.split("\t")
        if len(p) >= 6:
            out[int(p[2])] = float(p[5])
    return out


def main(outpath):
    data = {(a, s, c): load(a, s, c) for a in ARMS for s in SEEDS for c in CORPORA}

    fig, axes = plt.subplots(1, 4, figsize=(13.6, 3.5))
    x = list(range(len(KS)))

    for ax, corpus in zip(axes[:3], CORPORA):
        for arm in ARMS:
            color, marker, ls = STYLE[arm]
            mean, sd = [], []
            for k in KS:
                v = [data[(arm, s, corpus)][k] for s in SEEDS]
                mean.append(st.mean(v))
                sd.append(st.stdev(v))
            lo = [m - s for m, s in zip(mean, sd)]
            hi = [m + s for m, s in zip(mean, sd)]
            ax.fill_between(x, lo, hi, color=color, alpha=0.18, linewidth=0)
            ax.plot(x, mean, marker=marker, linestyle=ls, color=color,
                    label=LABEL[arm], markersize=5, linewidth=1.6)
            j = min(range(len(mean)), key=lambda i: mean[i])
            ax.plot([x[j]], [mean[j]], marker="*", color=color,
                    markersize=15, markeredgecolor="white",
                    markeredgewidth=0.8, zorder=6, linestyle="none")
        ax.set_xticks(x)
        ax.set_xticklabels([str(k) for k in KS], fontsize=9)
        ax.set_xlabel("deployed top-k blocks\n(128 = full attention)", fontsize=9)
        ax.set_title(NICE[corpus], fontsize=11)
        ax.grid(alpha=0.25, linewidth=0.5)
        ax.tick_params(labelsize=9)
    axes[0].set_ylabel("perplexity  (mean $\\pm$ sd, n=5)", fontsize=9.5)

    # Panel (d): the in-span control.
    inspan = load_inspan()
    ax = axes[3]
    width = 0.26
    for i, arm in enumerate(ARMS):
        color, _, _ = STYLE[arm]
        gains_in, gains_out = [], []
        for corpus in CORPORA:
            v8 = inspan[corpus][arm]
            gains_in.append(100.0 * (min(v8) - v8[0]) / v8[0])
            mean = [st.mean([data[(arm, s, corpus)][k] for s in SEEDS]) for k in KS]
            gains_out.append(100.0 * (min(mean) - mean[0]) / mean[0])
        pos_in = [j - width + i * width for j in (0,)]
        # grouped: left cluster = in-span, right cluster = out-of-span
        ax.bar([0 + (i - 1) * width], [st.mean(gains_in)], width * 0.92,
               color=color, alpha=0.55, edgecolor="black", linewidth=0.5)
        ax.bar([1 + (i - 1) * width], [st.mean(gains_out)], width * 0.92,
               color=color, edgecolor="black", linewidth=0.5,
               label=LABEL[arm])
        for xx, gg in ((0, gains_in), (1, gains_out)):
            ax.plot([xx + (i - 1) * width] * len(gg), gg, ".",
                    color="black", markersize=3, zorder=5)
        # The in-span bars are ~0 by construction; label them so the panel does
        # not read as missing data.
        ax.annotate(f"{LABEL[arm]} {st.mean(gains_in):+.2f}%",
                    xy=(0.03, 0.95 - i * 0.065), xycoords="axes fraction",
                    ha="left", va="top", fontsize=7.0, color=color,
                    fontweight="bold")
    ax.axhline(0, color="black", linewidth=0.9)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["8k\n(in span)", "16k\n(out of span)"], fontsize=9)
    ax.set_ylabel("best-budget gain over\nfull attention (%)", fontsize=9.5)
    ax.set_title("The control: the gain\nnear-vanishes in span", fontsize=11)
    ax.grid(alpha=0.25, axis="y", linewidth=0.5)
    ax.tick_params(labelsize=9)
    # headroom above y=0 so the in-span labels do not collide with the title
    _lo, _hi = ax.get_ylim()
    ax.set_ylim(_lo, max(_hi, 0) + 0.42 * (max(_hi, 0) - _lo))
    ax.annotate("same absolute budget\n(~4k attended tokens)",
                xy=(0.5, 0.02), xycoords="axes fraction", ha="center",
                fontsize=7.5, style="italic", color="#444444")

    handles = [Line2D([], [], color=STYLE[a][0], marker=STYLE[a][1],
                      linestyle=STYLE[a][2], label=LABEL[a]) for a in ARMS]
    handles.append(Line2D([], [], color="black", marker="*", linestyle="none",
                          markersize=11, label="interior optimum"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=9.5, bbox_to_anchor=(0.5, -0.06))

    fig.suptitle("365M, trained at 8k, evaluated at 16k: a seed-invariant interior optimum "
                 "(5 training seeds; argmin identical in 45/45 runs)", fontsize=11, y=1.03)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200, bbox_inches="tight")
    print(f"wrote {outpath}")


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "fig10_ucurve_seeded.png")
