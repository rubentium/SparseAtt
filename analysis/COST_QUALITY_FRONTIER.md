# COST-QUALITY FRONTIER — the missing "what does this buy you" analysis

Built 2026-08-06 from data already in hand: `PAPER_CONTEXT.txt` SECTION 1 (selector PPL
sweeps, 3B) joined to SECTION 10 (clean serial efficiency, uncontended, 1 job/GPU).
No new runs. Both final-round reviewers independently named this the single highest-value
missing analysis.

## The enabling fact: throughput is arm-independent

Across all 45 SECTION 10 rows, the maximum across-arm spread in tokens/sec at a matched
(eval_len, budget) is **0.497%**. Dense, Mixed and M2D20 are the same model shape and the
same kernel; only the *weights* differ. Therefore:

> **Budget determines speed; training arm determines quality.**

This makes the frontier trivially well-posed: comparing arms at a matched budget IS an
iso-throughput, iso-memory comparison. No compute normalisation is required or assumed.

Measured throughput (mean over arms), tokens/sec:

| eval_len | full | ---- sparsified budgets ---- |
|---|---:|---|
| 8,192  | 47,868 | 31: 49,812 (1.04x) · 16: 52,356 (1.09x) · 8: 54,128 (1.13x) · 4: 55,026 (1.15x) |
| 16,384 | 42,444 | 64: 45,439 (1.07x) · 32: 50,409 (1.19x) · 16: 53,359 (1.26x) · 8: 55,061 (1.30x) |
| 30,720 | 34,883 | 120: 39,185 (1.12x) · 60: 46,407 (1.33x) · 30: 51,278 (1.47x) · 15: 54,241 (1.55x) |

Note the speedup ceiling grows with context (1.15x at 8k, 1.55x at 30k): at 3B/8k attention
is simply not the dominant cost, so sparsifying it cannot buy much. **The frontier is
uninteresting in span and compelling at long context** — which is the deployment regime the
paper is actually about.

## Result 1 — At matched throughput, sparse exposure wins (the robust claim)

Every sparsified operating point, all selectors, Mixed vs Dense at the same budget:

| context | Mixed beats Dense | median delta | best cell |
|---|---|---:|---:|
| **8k (in span)** | **38 of 42 cells** | **-3.3%** | -19.8% |
| 16k | 3 of 10 cells | +0.4% | -1.1% |
| 30k | 10 of 20 cells | +0.8% | -15.1% |

The in-span result is strong and the 16k result is the weakest cell in the whole analysis
and must be reported as such. **Do not aggregate these three rows into one number.**

## Result 2 — The exchange rate (the cleanest headline)

How much perplexity does each arm pay per point of throughput gained? In span (8k),
`moba_topk`, each arm measured against **its own** full-attention baseline:

| corpus | budget | speed gain | Dense %ppl/%speed | Mixed %ppl/%speed | Mixed advantage |
|---|---:|---:|---:|---:|---:|
| arXiv | 16 | +9.4% | 1.06 | **0.21** | **5.0x cheaper** |
| arXiv | 8  | +13.1% | 1.80 | **0.55** | 3.3x cheaper |
| arXiv | 4  | +15.0% | 3.15 | **1.18** | 2.7x cheaper |
| FineWeb | 16 | +9.4% | 0.12 | **-0.01** | Mixed *improves* |
| FineWeb | 4 | +15.0% | 0.55 | **0.17** | 3.2x cheaper |
| PG19 | 16 | +9.4% | 0.31 | **0.05** | 6.2x cheaper |
| PG19 | 4 | +15.0% | 1.26 | **0.55** | 2.3x cheaper |

**This is the number a practitioner wants.** Sparse exposure does not make the model
faster; it makes throughput *cheaper to buy*, by roughly 3-6x in span.

## Result 3 — Strict Pareto dominance over the dense baseline

The strongest possible claim: a Mixed operating point that is **both** better quality
**and** faster than Dense at full attention. There are **34** such configurations.

**In span (8k) — modest and only on PG19 (4 cells):**

| selector | budget | Dense@full | Mixed | delta | speed |
|---|---:|---:|---:|---:|---:|
| moba_topk | 31 | 26.049 | 25.626 | -1.6% | 1.04x |
| quest | 16 | 26.050 | 25.744 | -1.2% | 1.09x |
| moba | 16 | 26.052 | 25.799 | -1.0% | 1.09x |
| moba_topk | 16 | 26.049 | 25.801 | -1.0% | 1.09x |

On arXiv and FineWeb there is **no** in-span strict Pareto win, because Mixed@full is
slightly worse than Dense@full there (+0.2% and +0.9%). Report this plainly.

**Out of span — large (30 cells).** At 16k/FineWeb, -5.6% to -6.9% ppl at 1.19-1.26x.
At 30k, -44% to -61% ppl at 1.33-1.47x across every selector on arXiv and FineWeb.

**Honesty requirement on the 30k cells.** These are enormous because the *baseline* is
pathological: a train-8k Dense model at full attention on 30k context is far out of span
(arXiv 29.194, FineWeb 26.848). This is the U-curve rescue already reported in the paper,
re-expressed in throughput terms. It is a legitimate deployment claim — running full
attention out of span is what a naive practitioner would actually do — but it must be
labelled as "sparsification rescues out-of-span extrapolation," **not** as a general
efficiency win. Anyone framing -61% as a headline efficiency result is overselling.

## Recommended framing for the paper

1. Lead with **Result 2 (exchange rate)**: it is in-span, iso-throughput, robust across all
   three corpora, and directly actionable.
2. Support with **Result 1**: 38 of 42 in-span cells at matched throughput.
3. Report **Result 3** with the in-span/out-of-span split kept visible, and the 16k
   weakness (3 of 10) stated rather than buried.
4. State the ceiling honestly: the speedup available at 3B/8k is at most 1.15x, so the
   in-span cash value is small no matter how good the exchange rate. The case strengthens
   with context length (1.55x at 30k).
5. This does **not** rescue the n=1 problem. All 3B numbers are one training seed. The
   frontier is descriptive.

## What this changes about the paper's outlook

The reviewers' central objection was "the paper never demonstrates that any of this buys
anything." That objection is now answerable: it buys throughput at a 3-6x better exchange
rate in span, and strict Pareto dominance out of span. It does **not** buy a large absolute
speedup at 8k, and the paper should not pretend otherwise.
