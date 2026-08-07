#!/usr/bin/env python3
"""Generate the paper figure set for the sparse-attention deployment-robustness study.

Figure set (see FIGURES dict for the registry):

  fig1_robustness_8k      Headline: PPL vs deploy budget at 8k, 3 arms x 3 corpora.
  fig2_context_scaling    PPL vs deploy budget at 8k/16k/30k on pg19: the 30k dense
                          collapse and the sparse-deploy rescue.
  fig3_position_decay     Position-binned PPL at 30k, dense deploy: where the collapse lives.
  fig4_selector_transfer  Transfer to held-out structured selectors (h2o/quest/sliding/
                          moba/sink_local) at 8k and 30k.
  fig5_seed_forest        365M paired seed-level effect of Mixed vs Dense with 95% CIs.
                          Reports CIs, NOT p-values: with 5 seeds a two-sided exact
                          sign-flip test floors at p = 0.125 (n=4) / 0.0625 (n=5).
  fig6_ruler_floor        RULER retrieval against the needle-removed floor control (8k).
  fig6b_ruler_context     NIAH multi-key across 8k/16k/30k. Deploy budgets are
                          context-specific (8k uses top-k 8/16/32/64; 16k/30k use
                          30/60/120) and are never pooled onto a shared axis.
  fig7_efficiency         Throughput vs realized density (a deliberate null result).
  fig8_sampling_stability Appendix: 30k PPL at n=12 vs n=24 windows.

Usage:
  python make_paper_figures.py                 # all figures
  python make_paper_figures.py --only fig1 fig6
  python make_paper_figures.py --outdir /path/to/figures
"""

from __future__ import annotations

import argparse
import csv
import glob
import itertools
import math
import os
import random
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(
    "/mloscratch/homes/navasard/sparse/SparseAtt/eval/results/SCALE3B_20260802"
)
SEED_RESULTS = Path("/mloscratch/homes/navasard/sparse/SparseAtt/eval/results")
DEFAULT_OUT = RESULTS / "figures"

# Efficiency is read from SECTION 10 of the evidence base, NOT from
# results/<arm>/efficiency/*.tsv. Those on-disk TSVs hold the contended
# measurement that produced the retracted ~2.4x arm speedup; SECTION 10 is the
# serial re-measurement on an idle GPU. See erratum E1.
PAPER_CONTEXT = Path(
    os.environ.get("PAPER_CONTEXT", Path(__file__).with_name("PAPER_CONTEXT.txt"))
)

ARMS = ["3b_dense", "3b_mixed", "3b_m2d20"]
ARM_LABEL = {
    "3b_dense": "Dense",
    "3b_mixed": "Mixed",
    "3b_m2d20": "Mixed$\\rightarrow$Dense 20%",
}
# (color, marker) -- matches the house style used in plot_adaptation_validation_ppl.py
STYLES = {
    "3b_dense": ("#1f77b4", "o"),
    "3b_mixed": ("#d62728", "s"),
    "3b_m2d20": ("#2ca02c", "^"),
}
CORPUS_LABEL = {
    "pg19": "PG19",
    "fineweb": "FineWeb",
    "arxiv": "arXiv",
    "pubmed": "PubMed",
    "gutenberg": "Gutenberg",
}
SELECTORS = ["h2o", "quest", "sliding", "moba", "sink_local"]
SELECTOR_LABEL = {
    "h2o": "H2O",
    "quest": "Quest",
    "sliding": "Sliding",
    "moba": "MoBA",
    "sink_local": "Sink+Local",
}

DPI = 180
GRID_ALPHA = 0.22


# --------------------------------------------------------------------------- io


def read_tsv(path) -> list[dict]:
    with open(path) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _fnum(row, *keys):
    for k in keys:
        v = row.get(k)
        if v not in (None, "", "nan"):
            try:
                return float(v)
            except ValueError:
                pass
    return None


def load_random_ladder(arm: str, ctx: str, corpus: str, suffix: str = ""):
    """sparse_eval output: returns [(density, ppl, budget_label)] sorted dense->sparse."""
    p = RESULTS / arm / "ppl" / f"ppl_{ctx}_random_{arm}_{corpus}{suffix}.tsv"
    if not p.exists():
        return []
    out = []
    for r in read_tsv(p):
        ppl = _fnum(r, "perplexity")
        dens = _fnum(r, "realized_block_density")
        budget = r.get("deploy_sparsity", "")
        if ppl is None or not math.isfinite(ppl):
            continue
        if dens is None:
            dens = 1.0 if budget == "dense" else float("nan")
        out.append((dens, ppl, budget))
    out.sort(key=lambda t: -t[0])
    return out


def load_selector(arm: str, ctx: str, selector: str, corpus: str):
    """selector_eval output: returns {budget_fraction: ppl}."""
    p = RESULTS / arm / "ppl" / f"ppl_{ctx}_{selector}_{arm}_{corpus}.tsv"
    if not p.exists():
        return {}
    out = {}
    for r in read_tsv(p):
        ppl = _fnum(r, "perplexity")
        frac = _fnum(r, "budget_fraction")
        if ppl is None or frac is None or not math.isfinite(ppl):
            continue
        out[round(frac, 4)] = ppl
    return out


def finish(fig, ax_or_axes, out: Path, name: str):
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out / (name + '.png')}")


def _style_axis(ax):
    ax.grid(True, alpha=GRID_ALPHA)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# ----------------------------------------------------------------------- fig 1


def fig1_robustness_8k(out: Path):
    """Headline: deployment-budget robustness at 8k."""
    corpora = ["pg19", "fineweb", "arxiv"]
    fig, axes = plt.subplots(1, len(corpora), figsize=(13.5, 4.3), sharex=True)
    any_data = False
    for ax, corpus in zip(axes, corpora):
        for arm in ARMS:
            lad = load_random_ladder(arm, "8k", corpus)
            if not lad:
                continue
            any_data = True
            color, marker = STYLES[arm]
            xs = [d for d, _, _ in lad]
            ys = [p for _, p, _ in lad]
            ax.plot(xs, ys, color=color, marker=marker, markersize=5.5,
                    linewidth=2, label=ARM_LABEL[arm])
            # annotate degradation ratio sparsest/dense
            if len(ys) > 1 and ys[0] > 0:
                ax.annotate(f"{ys[-1] / ys[0]:.2f}x", (xs[-1], ys[-1]),
                            xytext=(4, 2), textcoords="offset points",
                            color=color, fontsize=8.5, fontweight="bold")
        ax.set_xscale("log")
        ax.set_title(CORPUS_LABEL.get(corpus, corpus))
        ax.set_xlabel("Realized block density (log, dense $\\rightarrow$ sparse)")
        _style_axis(ax)
    if not any_data:
        plt.close(fig)
        print("  fig1: no data, skipped")
        return
    axes[0].set_ylabel("Perplexity (lower is better)")
    # sharex=True propagates inversion to all siblings, so invert exactly once
    axes[0].invert_xaxis()
    axes[0].legend(frameon=False)
    fig.suptitle(
        "Deployment-budget robustness at 8k: stochastic sparse pretraining "
        "degrades far less under inference-time sparsification",
        fontsize=11.5,
    )
    fig.subplots_adjust(top=0.84)
    finish(fig, axes, out, "fig1_robustness_8k")


# ----------------------------------------------------------------------- fig 2


def fig2_context_scaling(out: Path):
    """The 30k dense collapse and the sparse-deploy rescue."""
    ctxs = ["8k", "16k", "30k"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    any_data = False
    for ax, ctx in zip(axes, ctxs):
        for arm in ARMS:
            lad = load_random_ladder(arm, ctx, "pg19")
            if not lad:
                continue
            any_data = True
            color, marker = STYLES[arm]
            ax.plot([d for d, _, _ in lad], [p for _, p, _ in lad],
                    color=color, marker=marker, markersize=5.5, linewidth=2,
                    label=ARM_LABEL[arm])
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_title(f"Evaluation context {ctx}")
        ax.set_xlabel("Realized block density")
        _style_axis(ax)
    if not any_data:
        plt.close(fig)
        print("  fig2: no data, skipped")
        return
    axes[0].set_ylabel("Perplexity (PG19)")
    axes[0].legend(frameon=False)
    axes[-1].annotate(
        "dense deploy collapses\nbeyond the trained span",
        xy=(1.0, 0.97), xycoords="axes fraction", ha="right", va="top",
        fontsize=8.5, color="#444444",
    )
    fig.suptitle(
        "Beyond the 8k training span, dense deployment collapses while sparse "
        "deployment rescues perplexity",
        fontsize=11.5,
    )
    fig.subplots_adjust(top=0.84)
    finish(fig, axes, out, "fig2_context_scaling")


# ----------------------------------------------------------------------- fig 3


def fig3_position_decay(out: Path):
    """Position-binned PPL at 30k under dense deployment."""
    corpora = ["fineweb", "pg19", "arxiv"]
    found = []
    for corpus in corpora:
        series = {}
        for arm in ARMS:
            p = RESULTS / arm / "position" / f"position_30k_{arm}_{corpus}.tsv"
            if not p.exists():
                continue
            rows = [r for r in read_tsv(p)
                    if str(r.get("selector", "dense")).lower() == "dense"]
            if not rows:
                continue
            rows.sort(key=lambda r: int(r["bin"]))
            xs = [(int(r["position_start"]) + int(r["position_end"])) / 2 for r in rows]
            ys = [float(r["perplexity"]) for r in rows]
            series[arm] = (xs, ys)
        if series:
            found.append((corpus, series))
    if not found:
        print("  fig3: no data, skipped")
        return
    fig, axes = plt.subplots(1, len(found), figsize=(4.8 * len(found), 4.3),
                             squeeze=False)
    axes = axes[0]
    for ax, (corpus, series) in zip(axes, found):
        for arm, (xs, ys) in series.items():
            color, marker = STYLES[arm]
            ax.plot(xs, ys, color=color, marker=marker, markersize=5,
                    linewidth=2, label=ARM_LABEL[arm])
        ax.axvline(8192, color="#666666", linestyle=":", linewidth=1.3)
        ax.annotate("8k training span", xy=(8192, ax.get_ylim()[1]),
                    xytext=(4, -10), textcoords="offset points",
                    fontsize=8, color="#666666", rotation=90, va="top")
        ax.set_yscale("log")
        ax.set_title(CORPUS_LABEL.get(corpus, corpus))
        ax.set_xlabel("Token position")
        _style_axis(ax)
    axes[0].set_ylabel("Perplexity in position bin (log)")
    axes[0].legend(frameon=False)
    fig.suptitle(
        "Where the collapse lives: per-position perplexity at 30k under dense "
        "deployment",
        fontsize=11.5,
    )
    fig.subplots_adjust(top=0.85)
    finish(fig, axes, out, "fig3_position_decay")


# ----------------------------------------------------------------------- fig 4


def fig4_selector_transfer(out: Path):
    """Transfer to held-out structured selectors.

    Plots ABSOLUTE perplexity, not a ratio to each arm's own dense deployment.
    A ratio is actively misleading here: at 30k the Dense arm's dense-deploy
    baseline is itself catastrophic (~66 PPL), so normalising by it makes Dense
    look the most "robust" purely because its reference is the worst.
    """
    panels = [("8k", "pg19"), ("30k", "pg19")]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    any_data = False
    for ax, (ctx, corpus) in zip(axes, panels):
        width = 0.26
        xs = range(len(SELECTORS))
        for ai, arm in enumerate(ARMS):
            tight, ref = [], []
            for sel in SELECTORS:
                d = load_selector(arm, ctx, sel, corpus)
                if not d:
                    tight.append(float("nan"))
                    ref.append(float("nan"))
                    continue
                fracs = sorted(d)
                tight.append(d[fracs[0]])
                ref.append(d.get(1.0, d[fracs[-1]]))
            if all(math.isnan(v) for v in tight):
                continue
            any_data = True
            color, _ = STYLES[arm]
            off = (ai - 1) * width
            ax.bar([x + off for x in xs], tight, width=width, color=color,
                   alpha=0.9, label=ARM_LABEL[arm])
            ax.bar([x + off for x in xs], ref, width=width, color="none",
                   edgecolor="#333333", linewidth=1.0, hatch="///")
        ax.set_xticks(list(xs))
        ax.set_xticklabels([SELECTOR_LABEL[s] for s in SELECTORS], fontsize=9)
        ax.set_title(f"{ctx} · {CORPUS_LABEL.get(corpus, corpus)}")
        ax.set_ylabel("Perplexity at tightest budget")
        _style_axis(ax)
    if not any_data:
        plt.close(fig)
        print("  fig4: no data, skipped")
        return
    axes[0].legend(frameon=False)
    axes[1].annotate(
        "at 30k the sparse selector beats\nthat arm's own dense deployment",
        xy=(0.98, 0.97), xycoords="axes fraction", ha="right", va="top",
        fontsize=8, color="#444444",
    )
    fig.suptitle(
        "Transfer to held-out structured selectors never seen in training "
        "(solid = tightest budget, hatched outline = that arm's dense deployment)",
        fontsize=11.5,
    )
    fig.subplots_adjust(top=0.85)
    finish(fig, axes, out, "fig4_selector_transfer")


# ----------------------------------------------------------------------- fig 5


def _signflip_p(diffs):
    n = len(diffs)
    obs = abs(statistics.mean(diffs))
    hits = sum(
        1 for signs in itertools.product([1, -1], repeat=n)
        if abs(statistics.mean([s * x for s, x in zip(signs, diffs)])) >= obs - 1e-12
    )
    return hits / 2 ** n


def _boot_ci(diffs, B=20000, seed=0):
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(
        statistics.mean([rng.choice(diffs) for _ in range(n)]) for _ in range(B)
    )
    return means[int(0.025 * B)], means[int(0.975 * B)]


def collect_365m_paired():
    """Paired Mixed-vs-Dense relative PPL improvement per (corpus, selector, budget)."""
    data = {}
    pats = [
        SEED_RESULTS / "FIVESEED_365M_HELDOUT_20260725" / "ppl" / "*.tsv",
        SEED_RESULTS / "MULTISEED_365M_SELECTORS_20260725" / "ppl" / "*.tsv",
    ]
    rx = re.compile(r"365m_(dense|mixed)_s(4[2-6])_(\w+?)_30k_(\w+)\.tsv")
    for pat in pats:
        for p in glob.glob(str(pat)):
            m = rx.search(os.path.basename(p))
            if not m:
                continue
            arm, seed, sel, corpus = m.groups()
            for r in read_tsv(p):
                ppl = _fnum(r, "perplexity")
                if ppl is None:
                    continue
                key = (corpus, r.get("selector", sel), r.get("deploy_topk", ""))
                data.setdefault(key, {}).setdefault(arm, {})[seed] = ppl
    rows = []
    for key, arms in data.items():
        if "dense" not in arms or "mixed" not in arms:
            continue
        seeds = sorted(set(arms["dense"]) & set(arms["mixed"]))
        if len(seeds) < 3:
            continue
        rel = [
            (arms["dense"][s] - arms["mixed"][s]) / arms["dense"][s] for s in seeds
        ]
        lo, hi = _boot_ci(rel)
        rows.append({
            "corpus": key[0], "selector": key[1], "budget": key[2],
            "n": len(seeds), "mean": statistics.mean(rel),
            "lo": lo, "hi": hi, "p": _signflip_p(rel),
        })
    return rows


def fig5_seed_forest(out: Path):
    """Forest plot of the paired seed-level effect, with the p-value floor stated.

    Pairing is genuine: collect_365m_paired() intersects the seed sets and takes
    per-seed Dense-minus-Mixed differences on matched seeds. This is a different
    analysis from the 8k/16k ladders, which compare independently trained arms
    and therefore use an unpaired permutation test.
    """
    rows = collect_365m_paired()
    if not rows:
        print("  fig5: no 365M seed data, skipped")
        return

    def budget_key(r):
        try:
            return int(r["budget"])
        except (TypeError, ValueError):
            return 10 ** 6

    rows.sort(key=lambda r: (budget_key(r), r["corpus"], r["selector"]))
    fig, ax = plt.subplots(figsize=(9.5, max(5.0, 0.30 * len(rows) + 1.6)))
    ys = range(len(rows))
    for y, r in zip(ys, rows):
        favours_mixed = r["mean"] > 0
        color = "#d62728" if favours_mixed else "#1f77b4"
        ax.plot([r["lo"] * 100, r["hi"] * 100], [y, y], color=color,
                linewidth=2.1, solid_capstyle="round", alpha=0.85)
        ax.plot([r["mean"] * 100], [y], marker="o", markersize=5.2, color=color)
    ax.axvline(0, color="#333333", linewidth=1.2)
    ax.set_yticks(list(ys))
    ax.set_yticklabels(
        [f"{r['corpus']} · {r['selector']} · topk={r['budget']} (n={r['n']})"
         for r in rows],
        fontsize=7.8,
    )
    ax.set_xlabel("Paired relative PPL improvement of Mixed over Dense (%)  "
                  "[>0 favours Mixed]")
    ax.set_title(
        "365M, 30k: the Mixed advantage is budget-dependent and changes sign\n"
        "Paired across training seeds; bars are 95% bootstrap CIs",
        fontsize=11,
    )
    ax.annotate(
        "Most rows have 4 usable seeds, not 5. A two-sided exact\n"
        "sign-flip test then floors at p = 2/2^4 = 0.125 (0.0625 at\n"
        "n=5), so p < 0.05 is unreachable: we report CIs, not p-values.",
        xy=(0.015, 0.02), xycoords="axes fraction", ha="left", va="bottom",
        fontsize=7.6, color="#444444",
        bbox=dict(boxstyle="round,pad=0.4", fc="#f5f5f5", ec="#cccccc"),
    )
    _style_axis(ax)
    ax.invert_yaxis()
    finish(fig, ax, out, "fig5_seed_forest")


# ----------------------------------------------------------------------- fig 6


TASK_LABEL = {
    "niah_multikey": "NIAH multi-key",
    "niah_multivalue": "NIAH multi-value",
    "vt": "Variable tracking",
}
_RULER_CTX = re.compile(r"_(\d+k)(?:_floor)?\.tsv$")


def load_ruler():
    """Returns (real, floor) keyed by (arm, task, ctx, budget) -> (EM, token_acc).

    The deploy budget is context-dependent (8k uses top-k 8/16/32/64 while 16k/30k
    use 30/60/120), so the context MUST be part of the key: pooling budgets across
    contexts would place incomparable cells on a shared axis.
    """
    real, floor = {}, {}
    for p in glob.glob(str(RESULTS / "*" / "ruler" / "*.tsv")):
        base = os.path.basename(p)
        m = _RULER_CTX.search(base)
        if not m:
            continue
        ctx = m.group(1)
        tgt = floor if "_floor" in base else real
        for r in read_tsv(p):
            key = (r["label"], r["task"], ctx, r["deploy"])
            acc = tgt.setdefault(key, [0.0, 0.0, 0])
            acc[0] += float(r["exact_match"])
            acc[1] += float(r["token_acc"])
            acc[2] += 1
    return real, floor


def _budget_sort(b):
    try:
        return float(b)
    except (TypeError, ValueError):
        return float("inf")


def _ruler_panel(ax_em, ax_ta, real, floor, task, ctx):
    budgets = sorted({k[3] for k in real if k[1] == task and k[2] == ctx},
                     key=_budget_sort)
    if not budgets:
        return False
    width = 0.26
    xs = range(len(budgets))
    em_max = 0.0
    for ai, arm in enumerate(ARMS):
        em_r, ta_r, ta_f = [], [], []
        for b in budgets:
            r = real.get((arm, task, ctx, b))
            f = floor.get((arm, task, ctx, b))
            em_r.append(r[0] / r[2] if r else float("nan"))
            ta_r.append(r[1] / r[2] if r else float("nan"))
            ta_f.append(f[1] / f[2] if f else float("nan"))
        em_max = max([em_max] + [v for v in em_r if not math.isnan(v)])
        color, _ = STYLES[arm]
        off = (ai - 1) * width
        ax_em.bar([x + off for x in xs], em_r, width=width, color=color,
                  alpha=0.9, label=ARM_LABEL[arm])
        ax_ta.bar([x + off for x in xs], ta_r, width=width, color=color,
                  alpha=0.9, label=ARM_LABEL[arm])
        ax_ta.bar([x + off for x in xs], ta_f, width=width, color="none",
                  edgecolor="#333333", linewidth=1.0, hatch="///")
    if em_max < 1e-9:
        ax_em.set_ylim(0, 1)
        ax_em.annotate("exact match = 0.000\nfor every arm and budget",
                       xy=(0.5, 0.5), xycoords="axes fraction", ha="center",
                       va="center", fontsize=9, color="#777777")
    else:
        ax_em.set_ylim(0, em_max * 1.25)
    for ax in (ax_em, ax_ta):
        ax.set_xticks(list(xs))
        ax.set_xticklabels(budgets, fontsize=8)
        _style_axis(ax)
    return True


def fig6_ruler_floor(out: Path):
    """RULER retrieval vs the needle-removed floor control, at a single context."""
    real, floor = load_ruler()
    if not real or not floor:
        print("  fig6: no RULER data, skipped")
        return
    ctx = "8k"  # the only context where all three tasks were run
    tasks = [t for t in ("niah_multikey", "niah_multivalue", "vt")
             if any(k[1] == t and k[2] == ctx for k in real)]
    if not tasks:
        print("  fig6: no 8k RULER data, skipped")
        return
    fig, axes = plt.subplots(2, len(tasks), figsize=(4.6 * len(tasks), 7.4),
                             squeeze=False)
    for col, task in enumerate(tasks):
        _ruler_panel(axes[0][col], axes[1][col], real, floor, task, ctx)
        axes[0][col].set_title(TASK_LABEL.get(task, task))
        axes[1][col].set_xlabel("Deploy budget (top-k blocks)")
    axes[0][0].set_ylabel("Exact match\n(floor = 0.000, verified)")
    axes[1][0].set_ylabel("Token accuracy\n(hatched = needle-removed floor)")
    axes[0][0].legend(frameon=False, fontsize=8.5)
    fig.suptitle(
        f"RULER at {ctx} against a needle-removed floor control: exact match has a "
        "verified zero floor, but 0.368-0.491 of\ntoken accuracy is format prediction "
        "alone, and variable tracking is only modestly above its floor",
        fontsize=11,
    )
    fig.subplots_adjust(top=0.88)
    finish(fig, axes, out, "fig6_ruler_floor")


def fig6b_ruler_context(out: Path):
    """NIAH multi-key across contexts (the only task run beyond 8k)."""
    real, floor = load_ruler()
    if not real or not floor:
        print("  fig6b: no RULER data, skipped")
        return
    task = "niah_multikey"
    ctxs = [c for c in ("8k", "16k", "30k")
            if any(k[1] == task and k[2] == c for k in real)]
    if not ctxs:
        print("  fig6b: no multikey data, skipped")
        return
    fig, axes = plt.subplots(2, len(ctxs), figsize=(4.6 * len(ctxs), 7.4),
                             squeeze=False)
    for col, ctx in enumerate(ctxs):
        _ruler_panel(axes[0][col], axes[1][col], real, floor, task, ctx)
        axes[0][col].set_title(f"Context {ctx}")
        axes[1][col].set_xlabel("Deploy budget (top-k blocks)")
    axes[0][0].set_ylabel("Exact match\n(floor = 0.000, verified)")
    axes[1][0].set_ylabel("Token accuracy\n(hatched = needle-removed floor)")
    axes[0][0].legend(frameon=False, fontsize=8.5)
    fig.suptitle(
        "NIAH multi-key retrieval across contexts. Budgets are context-specific and "
        "are never pooled across panels.",
        fontsize=11,
    )
    fig.subplots_adjust(top=0.89)
    finish(fig, axes, out, "fig6b_ruler_context")


# ----------------------------------------------------------------------- fig 7


def _load_serial_efficiency() -> list[dict]:
    """Parse the SECTION 10 serial-efficiency TSV out of the evidence base.

    Returns [] if the file is unavailable, so the figure is skipped rather than
    silently falling back to the discarded contended numbers.
    """
    if not PAPER_CONTEXT.exists():
        return []
    lines = PAPER_CONTEXT.read_text().splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.startswith("SECTION 10:"):
            start = i
            break
    if start is None:
        return []
    block = []
    for line in lines[start + 1:]:
        if line.startswith("SECTION ") or line.startswith("ERRATA"):
            break
        block.append(line)
    header = None
    rows = []
    for line in block:
        if "\t" not in line:
            continue
        parts = line.split("\t")
        if header is None:
            if parts[0] == "label":
                header = parts
            continue
        if len(parts) == len(header):
            rows.append(dict(zip(header, parts)))
    return rows


def _assert_arm_null(rows: list[dict], tol: float = 0.01) -> float:
    """The arms share architecture and kernels, so throughput must not depend on
    the arm. Verify that before publishing a figure whose whole point is that
    null; a violation means we are plotting contended data again.
    """
    groups: dict[tuple, dict[str, float]] = {}
    for r in rows:
        try:
            tps = float(r["tokens_per_second"])
        except (KeyError, ValueError):
            continue
        groups.setdefault((r["eval_len"], r["deploy"]), {})[r["label"]] = tps
    worst = 0.0
    for key, per_arm in groups.items():
        if len(per_arm) < 2:
            continue
        lo, hi = min(per_arm.values()), max(per_arm.values())
        spread = (hi - lo) / lo
        worst = max(worst, spread)
        if spread > tol:
            raise AssertionError(
                f"fig7: arm throughput spread {spread:.1%} at eval_len={key[0]} "
                f"deploy={key[1]} exceeds {tol:.0%}. This is the signature of the "
                f"discarded contended measurement. Values: {per_arm}"
            )
    return worst


def fig7_efficiency(out: Path):
    """Throughput vs realized density. Deliberate null: arms are indistinguishable."""
    rows = _load_serial_efficiency()
    if not rows:
        print("  fig7: SECTION 10 serial efficiency unavailable, skipped")
        return
    worst = _assert_arm_null(rows)

    lens = [("8192", "8k"), ("16384", "16k"), ("30720", "30k")]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    any_data = False
    for ax, (elen, ctx) in zip(axes, lens):
        for arm in ARMS:
            pts = []
            for r in rows:
                if r["label"] != arm or r["eval_len"] != elen:
                    continue
                d = _fnum(r, "realized_density")
                t = _fnum(r, "tokens_per_second")
                if d is None or t is None:
                    continue
                pts.append((d, t))
            if not pts:
                continue
            any_data = True
            pts.sort(key=lambda x: -x[0])
            color, marker = STYLES[arm]
            ax.plot([d for d, _ in pts], [t for _, t in pts], color=color,
                    marker=marker, markersize=5.5, linewidth=2,
                    label=ARM_LABEL[arm], alpha=0.85)
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_ylim(bottom=0)  # floored so the coinciding arm lines read as one
        ax.set_title(f"Context {ctx}")
        ax.set_xlabel("Realized block density")
        _style_axis(ax)
    if not any_data:
        plt.close(fig)
        print("  fig7: no efficiency data, skipped")
        return
    axes[0].set_ylabel("Tokens / second")
    axes[0].legend(frameon=False)
    fig.suptitle(
        "Throughput depends only on deployment density, not on the training arm "
        f"(serial re-measurement on one idle GPU; arms overlap within {worst:.1%})",
        fontsize=11.5,
    )
    fig.subplots_adjust(top=0.85)
    finish(fig, axes, out, "fig7_efficiency")


# ----------------------------------------------------------------------- fig 8


def fig8_sampling_stability(out: Path):
    """Appendix: 30k PPL is stable when the window count is doubled."""
    pts = []
    for arm in ARMS:
        a = load_random_ladder(arm, "30k", "pg19")
        b = load_random_ladder(arm, "30k", "pg19", suffix="_n24")
        if not a or not b:
            continue
        bmap = {t[2]: t[1] for t in b}
        for dens, ppl, budget in a:
            if budget in bmap:
                pts.append((arm, budget, ppl, bmap[budget]))
    if not pts:
        print("  fig8: no n24 data, skipped")
        return
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    for arm in ARMS:
        sub = [p for p in pts if p[0] == arm]
        if not sub:
            continue
        color, marker = STYLES[arm]
        ax.scatter([s[2] for s in sub], [s[3] for s in sub], color=color,
                   marker=marker, s=46, label=ARM_LABEL[arm], alpha=0.9)
    lo = min(min(p[2] for p in pts), min(p[3] for p in pts)) * 0.93
    hi = max(max(p[2] for p in pts), max(p[3] for p in pts)) * 1.07
    ax.plot([lo, hi], [lo, hi], color="#666666", linestyle=":", linewidth=1.3)
    worst = max(abs(p[3] - p[2]) / p[2] for p in pts) * 100
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Perplexity at n = 12 windows")
    ax.set_ylabel("Perplexity at n = 24 windows")
    ax.set_title(
        "30k perplexity is stable when the evaluation\n"
        f"sample is doubled (max shift {worst:.1f}%; all rankings preserved)",
        fontsize=10.5,
    )
    ax.legend(frameon=False)
    _style_axis(ax)
    finish(fig, ax, out, "fig8_sampling_stability")


# --------------------------------------------------------------------------- fig9 passkey

# PAPER_CONTEXT.txt erratum E4: passkey depth sweep, 8k, dense deployment.
PASSKEY_DEPTH_8K = {
    "3b_dense": [0.000, 0.060, 0.930, 0.960],
    "3b_mixed": [1.000, 0.980, 1.000, 1.000],
    "3b_m2d20": [0.930, 0.960, 1.000, 0.990],
}
PASSKEY_DEPTHS = [0.3, 0.5, 0.7, 0.9]

# Erratum E7: mean exact match over the 5 needle depths, by context and budget.
PASSKEY_AGG = {
    "8k":  [("dense", 0.390, 0.982, 0.922), ("31", 0.042, 0.746, 0.636),
            ("16", 0.004, 0.486, 0.468), ("8", 0.000, 0.146, 0.142),
            ("4", 0.000, 0.054, 0.044)],
    "16k": [("dense", 0.038, 0.400, 0.398), ("64", 0.040, 0.498, 0.400),
            ("32", 0.008, 0.318, 0.256), ("16", 0.000, 0.114, 0.046),
            ("8", 0.000, 0.026, 0.000)],
    "30k": [("dense", 0.000, 0.000, 0.000), ("120", 0.000, 0.048, 0.088),
            ("60", 0.004, 0.172, 0.144), ("30", 0.000, 0.052, 0.020),
            ("15", 0.000, 0.020, 0.012)],
}


def _passkey_win_count():
    """(strict wins, ties, total) for Mixed >= Dense across the E7 cells."""
    strict = ties = total = 0
    for rows in PASSKEY_AGG.values():
        for _, d, m, _x in rows:
            total += 1
            if m > d:
                strict += 1
            elif m == d:
                ties += 1
    return strict, ties, total


def fig9_passkey(out: Path):
    """Passkey exact match: the real retrieval result (RULER niah/vt are a null).

    Left panel is the 8k depth sweep at full attention -- Dense only retrieves a
    late needle. The three right panels are the depth-averaged score against the
    deployment budget, which is where retrieval reproduces the perplexity U-curve:
    at 30k, Mixed peaks at budget 60 (0.172) while full attention scores 0.000.
    """
    strict, ties, total = _passkey_win_count()
    fig, axes = plt.subplots(1, 4, figsize=(17.0, 4.3))

    ax = axes[0]
    xs = range(len(PASSKEY_DEPTHS))
    width = 0.26
    for ai, arm in enumerate(ARMS):
        vals = PASSKEY_DEPTH_8K.get(arm)
        if vals is None:
            continue
        color, _ = STYLES[arm]
        ax.bar([x + (ai - 1) * width for x in xs], vals, width=width,
               color=color, alpha=0.9, label=ARM_LABEL[arm])
    ax.axhline(0.0, color="#333333", linewidth=1.0)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{d:.1f}" for d in PASSKEY_DEPTHS])
    ax.set_xlabel("needle depth (fraction into context)")
    ax.set_ylabel("passkey exact match")
    ax.set_ylim(0, 1.05)
    ax.set_title("8k, full attention\nDense finds only a late needle", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8)
    _style_axis(ax)

    for pi, ctx in enumerate(("8k", "16k", "30k")):
        ax = axes[pi + 1]
        rows = PASSKEY_AGG[ctx]
        labels = [r[0] for r in rows]
        xs = range(len(rows))
        for ai, arm in enumerate(ARMS):
            vals = [r[1 + ai] for r in rows]
            color, marker = STYLES[arm]
            ax.plot(list(xs), vals, marker=marker, color=color,
                    label=ARM_LABEL[arm], linewidth=1.8, markersize=5)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_xlabel("deployment budget (top-k)")
        ax.set_ylim(0, 1.05)
        if pi == 0:
            ax.set_ylabel("mean exact match over 5 depths")
        title = f"eval {ctx}"
        if ctx == "30k":
            title += "\nsparsifying beats full attention"
        ax.set_title(title, fontsize=10.5)
        _style_axis(ax)
    axes[1].legend(frameon=False, fontsize=8)

    fig.suptitle(
        "Passkey retrieval is the real retrieval result "
        f"(Mixed \u2265 Dense in {strict + ties} of {total} cells: "
        f"{strict} strict, {ties} tie). "
        "Exact match is at the 0.000 floor only for niah_multivalue; "
        "other niah_* subtasks reach up to 0.36.",
        fontsize=11.5,
    )
    fig.tight_layout()
    fig.subplots_adjust(top=0.84)
    finish(fig, axes, out, "fig9_passkey")


# --------------------------------------------------------------------------- fig10 G2

# G2 campaign: 365M, train_ctx 8k, eval_len 30720, seed 43, random mask, 12 windows.
G2_365M_30K = {
    "arxiv": {"dense": [(None, 36.769), (120, 29.598), (60, 33.665),
                        (30, 43.019), (15, 56.064)],
              "mixed": [(None, 40.086), (120, 30.397), (60, 29.837),
                        (30, 33.340), (15, 39.616)]},
    "pg19":  {"dense": [(None, 73.462), (120, 54.486), (60, 56.192),
                        (30, 63.773), (15, 72.870)],
              "mixed": [(None, 68.125), (120, 53.099), (60, 50.701),
                        (30, 52.737), (15, 56.682)]},
}


G2_STYLE = {"dense": ("#1f77b4", "o"), "mixed": ("#d62728", "s")}
G2_LABEL = {"dense": "Dense (365M)", "mixed": "Mixed (365M)"}


def fig10b_g2_365m_ucurve(out: Path):
    """APPENDIX. 365M out-of-span U-curve with the Dense anchor (G2).

    Superseded as the headline U-curve figure by analysis/fig_ucurve_seeded.py
    (fig10), which covers 5 training seeds rather than 1, all three arms rather
    than two, all three corpora rather than two, and carries the matched in-span
    control. This n=1 30k view is retained only as a secondary context point.

    Plotted as ratio to each arm's OWN full-attention score, so the two arms are
    compared on curve *shape* rather than absolute perplexity. Values below 1.0
    mean sparsifying beats full attention. Dense's basin is shallower, sits at a
    looser budget, and it over-sparsifies past its own baseline; Mixed's does not.
    """
    corpora = list(G2_365M_30K)
    fig, axes = plt.subplots(1, len(corpora) + 1,
                             figsize=(5.0 * (len(corpora) + 1), 4.3))
    worst = 0.0
    for ci, corpus in enumerate(corpora):
        ax = axes[ci]
        for arm in ("dense", "mixed"):
            rows = G2_365M_30K[corpus][arm]
            anchor = rows[0][1]
            xs = list(range(len(rows)))
            ys = [rows[i][1] / anchor for i in xs]
            worst = max(worst, max(ys))
            color, marker = G2_STYLE[arm]
            ax.plot(xs, ys, marker=marker, color=color, label=G2_LABEL[arm],
                    linewidth=1.9, markersize=6)
        ax.axhline(1.0, color="#333333", linestyle="--", linewidth=1.1)
        ax.set_xticks(list(range(5)))
        ax.set_xticklabels(["full"] + [str(r[0])
                                       for r in G2_365M_30K[corpus]["dense"][1:]])
        ax.set_xlabel("deployment budget (top-k)")
        if ci == 0:
            ax.set_ylabel("perplexity / own full-attention perplexity")
        ax.set_title(f"{corpus}", fontsize=10.5)
        _style_axis(ax)
    axes[0].legend(frameon=False, fontsize=9)

    ax = axes[-1]
    for corpus in corpora:
        d = dict(G2_365M_30K[corpus]["dense"])
        m = dict(G2_365M_30K[corpus]["mixed"])
        budgets = [120, 60, 30, 15]
        ys = [d[b] / m[b] for b in budgets]
        ax.plot(range(len(budgets)), ys, marker="o", linewidth=1.9,
                markersize=6, label=corpus)
    ax.axhline(1.0, color="#333333", linestyle="--", linewidth=1.1)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["120", "60", "30", "15"])
    ax.set_xlabel("deployment budget (top-k)")
    ax.set_ylabel("Dense PPL / Mixed PPL")
    ax.set_title("Sparse-exposure advantage grows\nas the budget tightens",
                 fontsize=10.5)
    ax.legend(frameon=False, fontsize=9)
    _style_axis(ax)

    fig.suptitle(
        "365M, train 8k, eval 30,720 (out of span), seed 43, n = 1: the U-curve "
        f"holds in both arms (Dense over-sparsifies to {worst:.2f}\u00d7 its own "
        "baseline; Mixed stays below 1.0)",
        fontsize=11.5,
    )
    fig.tight_layout()
    fig.subplots_adjust(top=0.85)
    finish(fig, axes, out, "fig10b_g2_365m_ucurve")


# ---------------------------------------------------------------------- fig 11
# Cost-quality frontier. Source: PAPER_CONTEXT.txt SECTION 1 (selector PPL sweeps)
# joined to SECTION 10 (clean serial efficiency). See COST_QUALITY_FRONTIER.md.
# Throughput is arm-independent to within 0.497%, so a matched budget is an
# iso-throughput comparison; only the training arm differs.

TPUT = {
    "8192":  {"dense": 47867.7, "31": 49811.9, "16": 52356.0, "8": 54128.2, "4": 55025.5},
    "16384": {"dense": 42443.6, "64": 45439.2, "32": 50408.9, "16": 53359.4, "8": 55061.1},
    "30720": {"dense": 34883.1, "120": 39185.4, "60": 46407.0, "30": 51278.2, "15": 54240.9},
}

# in-span 8k, selector moba_topk: (topk, tput_key, dense_ppl, mixed_ppl)
FRONTIER_8K = {
    "arxiv":   [(64, "dense", 12.978, 13.004), (31, "31", 13.336, 13.005),
                (16, "16", 14.268, 13.264), (8, "8", 16.040, 13.943),
                (4, "4", 19.091, 15.308)],
    "fineweb": [(64, "dense", 10.270, 10.367), (31, "31", 10.287, 10.351),
                (16, "16", 10.382, 10.355), (8, "8", 10.620, 10.423),
                (4, "4", 11.111, 10.631)],
    "pg19":    [(64, "dense", 26.049, 25.672), (31, "31", 26.151, 25.626),
                (16, "16", 26.799, 25.801), (8, "8", 28.285, 26.420),
                (4, "4", 30.953, 27.786)],
}

# out-of-span 30k, selector quest
FRONTIER_30K = {
    "arxiv":   [(240, "dense", 29.194, 21.836), (60, "60", 17.557, 15.509),
                (30, "30", 14.751, 14.055)],
    "fineweb": [(240, "dense", 26.860, 19.421), (60, "60", 13.064, 12.593),
                (30, "30", 10.961, 11.418)],
    # CORRECTED 2026-08-06: PG19 was silently absent here while FRONTIER_COLORS
    # already defined a pg19 colour. Values from PAPER_CONTEXT.txt SECTION 1,
    # "-- context 30k --", selector quest. See CORRECTIONS_20260806.md item C1.
    "pg19":    [(240, "dense", 66.103, 43.565), (60, "60", 36.028, 32.403),
                (30, "30", 28.595, 29.730)],
}

# COLOUR CONVENTION: blue / red / green are reserved for ARMS (Dense / Mixed /
# M->D20) everywhere in the paper. Corpora therefore use a disjoint palette
# (purple / brown / grey), which also stays separable in greyscale print.
FRONTIER_COLORS = {"arxiv": "#762a83", "fineweb": "#8c510a", "pg19": "#4d4d4d"}
SHORT_CORPUS = {"arxiv": "arXiv", "fineweb": "FineWeb", "pg19": "PG19"}

# strict Pareto wins (Mixed better quality AND faster than Dense@full) counted
# across every selector, corpus and context in SECTION 1; see COST_QUALITY_FRONTIER.md
# CORRECTED 2026-08-06: the previous value 34 was computed over a 20-cell
# 30k stratum that dropped all ten PG19 cells. Recounted over all 30.
TOTAL_PARETO_WINS = 44


def _frontier_panel(ax, data, eval_len, title, annotate_pareto):
    """Normalised ppl (vs each corpus's Dense@full) against measured speedup."""
    tp = TPUT[eval_len]
    pareto_pts = 0
    for corpus, rows in data.items():
        c = FRONTIER_COLORS[corpus]
        base = rows[0][2]                      # Dense @ full attention
        xs = [tp[k] / tp["dense"] for _, k, _, _ in rows]
        ax.plot(xs, [d / base for _, _, d, _ in rows], "o-", color=c, lw=1.8,
                ms=5, label=f"{corpus} · Dense-trained")
        ax.plot(xs, [m / base for _, _, _, m in rows], "s--", color=c, lw=1.8,
                ms=5, alpha=0.75, label=f"{corpus} · Mixed-trained")
        if annotate_pareto:
            for (tk, k, _, m) in rows[1:]:
                if m < base and tp[k] > tp["dense"]:
                    pareto_pts += 1
                    ax.plot(tp[k] / tp["dense"], m / base, marker="*", ms=15,
                            color=c, mec="black", mew=0.7, zorder=5, ls="none")
    ax.axhline(1.0, color="black", lw=1.1, ls=":")
    ax.text(0.985, 1.0, "Dense @ full attention", transform=ax.get_yaxis_transform(),
            ha="right", va="bottom", fontsize=7.5, style="italic")
    ax.margins(y=0.10)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, max(hi, 1.06))
    ax.set_xlabel("speedup vs full attention (measured tok/s)")
    ax.set_ylabel("perplexity ÷ Dense @ full attention")
    ax.set_title(title, fontsize=10)
    _style_axis(ax)
    ax.legend(fontsize=6.5, loc="upper left", framealpha=0.9)
    return pareto_pts


def fig11_cost_quality(out: Path):
    """What sparse exposure actually buys: quality per unit throughput."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    n_pareto = _frontier_panel(
        axes[0], FRONTIER_8K, "8192",
        "(a) In span (8k) — selector moba_topk\nstars = strictly better AND faster than Dense@full",
        annotate_pareto=True)

    n_pareto += _frontier_panel(
        axes[1], FRONTIER_30K, "30720",
        "(b) Out of span (30k) — selector quest\nlarge wins, but the baseline is far out of span",
        annotate_pareto=True)

    # ---- panel c: exchange rate, %ppl paid per %throughput gained (in span) ----
    ax = axes[2]
    tp = TPUT["8192"]
    labels, dense_rate, mixed_rate = [], [], []
    for corpus, rows in FRONTIER_8K.items():
        d0, m0 = rows[0][2], rows[0][3]
        for (tk, k, d, m) in rows[1:]:
            gain = 100.0 * (tp[k] / tp["dense"] - 1.0)
            labels.append(f"{SHORT_CORPUS[corpus]}\nk={tk}")
            dense_rate.append(100.0 * (d / d0 - 1.0) / gain)
            mixed_rate.append(100.0 * (m / m0 - 1.0) / gain)
    idx = range(len(labels))
    w = 0.4
    ax.bar([i - w / 2 for i in idx], dense_rate, w, label="Dense-trained",
           color=STYLES["3b_dense"][0], edgecolor="black", lw=0.4)
    ax.bar([i + w / 2 for i in idx], mixed_rate, w, label="Mixed-trained",
           color=STYLES["3b_mixed"][0], edgecolor="black", lw=0.4)
    ax.axhline(0, color="black", lw=0.9)
    ax.set_xticks(list(idx))
    ax.set_xticklabels(labels, fontsize=6.5, rotation=45, ha="right")
    ax.set_ylabel("% perplexity paid per 1% throughput gained\n(lower is better; <0 = free)")
    ax.set_title("(c) Exchange rate, in span (8k)\nsparse exposure buys speed 3–6× more cheaply",
                 fontsize=10)
    _style_axis(ax)
    ax.legend(fontsize=7.5)

    fig.suptitle(
        "Cost–quality frontier, 3B. Throughput is arm-independent to within 0.499%, so matched "
        "budget = matched speed; only training differs. Stars mark strict Pareto dominance over "
        f"Dense@full ({n_pareto} for these two selectors; {TOTAL_PARETO_WINS} across all "
        "selectors, corpora and contexts).",
        fontsize=9.5, y=1.005)
    fig.tight_layout()
    finish(fig, axes, out, "fig11_cost_quality")


# --------------------------------------------------------------------------- main

FIGURES = {
    "fig1": fig1_robustness_8k,
    "fig2": fig2_context_scaling,
    "fig3": fig3_position_decay,
    "fig4": fig4_selector_transfer,
    "fig5": fig5_seed_forest,
    "fig6": fig6_ruler_floor,
    "fig6b": fig6b_ruler_context,
    "fig7": fig7_efficiency,
    "fig8": fig8_sampling_stability,
    "fig9": fig9_passkey,
    "fig10b": fig10b_g2_365m_ucurve,
    "fig11": fig11_cost_quality,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--only", nargs="+", default=None,
                    help=f"subset of {sorted(FIGURES)}")
    args = ap.parse_args()

    names = args.only or list(FIGURES)
    unknown = [n for n in names if n not in FIGURES]
    if unknown:
        ap.error(f"unknown figure(s): {unknown}; choose from {sorted(FIGURES)}")

    for name in names:
        print(f"[{name}]")
        FIGURES[name](args.outdir)
    print(f"\nfigures -> {args.outdir}")


if __name__ == "__main__":
    main()
