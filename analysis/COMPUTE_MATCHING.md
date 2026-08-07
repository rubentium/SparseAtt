# Compute matching (errata O2) — RESOLVED

Two blind reviewers objected that the paper never states whether arms are step-, token- or
FLOP-matched, and never reports training cost: "for a paper whose thesis is that robustness
is *bought*, the price is never measured." The measurement existed in the training logs.

## The arms are matched on every axis, and the residual favours our claim

All values from `checkpoints/*_3b_*.log` headers and step lines, 6-GPU runs, 3B tier.

| arm | ms/step | wall-clock (h) | GPU-hours | vs Dense |
|---|---|---|---|---|
| Dense | 4432.4 | 123.1 | 738.7 | — |
| Mixed | 4334.5 | 120.4 | 722.4 | **−2.21%** |
| M→D20 | 4355.2 | 121.0 | 725.9 | **−1.74%** |

- **Step-matched:** exactly 100,000 optimizer steps for every arm.
- **Token-matched:** exactly 491,520 tokens/step for every arm (verified identical in all 18
  3B log headers), so 49.15B tokens each.
- **Batch-matched:** effective batch is pinned at 60 sequences for every arm and every GPU
  count, with gradient accumulation compensating world size (15 at 4 GPUs, 10 at 6 GPUs).
  GPU count therefore does not confound any arm comparison.
- **Wall-clock matched to within 2.2%**, measured, not assumed.

## Why the direction matters

The reviewer's concern is that sparse attention is cheaper per step, so a sparse arm might
be winning robustness by effectively buying more compute at fixed nominal budget. The
measurement rules this out in the strongest possible way: **Mixed consumed 2.21% *less*
wall-clock than Dense while training on identical tokens and steps.**

So the robustness gain is not purchased with extra compute. If anything the accounting runs
the other way — Mixed obtains its tight-budget robustness at a marginally *lower* training
cost, while paying its price in a different currency: 0.023 nats of in-distribution
validation loss (Mixed 2.3086 vs Dense 2.2856, see `DENSE_BASELINE_HEALTH.md`).

That is the precise, and now measured, form of the paper's "robustness is bought, not free"
thesis: the price is paid in in-distribution quality, not in compute.

## Why the speedup is small

Sparse attention is asymptotically cheaper, but at 8k context with block size 128 there are
only 64 blocks, and the arms differ only in the attention pattern within an otherwise
identical 3B forward/backward pass. Attention is a modest share of total FLOPs at this
scale and sequence length, so a 2% end-to-end difference is the expected magnitude. This is
consistent with the separately measured **eval-time** throughput null (max across-arm spread
0.499% at matched budget).

## Limitation

These are wall-clock measurements on shared H100 nodes, not analytic FLOP counts. Wall-clock
is the decision-relevant quantity for the cost argument, but it carries scheduling noise; the
2.21% figure should be read as "the arms cost the same to train, with Mixed marginally
cheaper", not as a precise speedup claim. Per-arm analytic FLOP counts are not instrumented.
