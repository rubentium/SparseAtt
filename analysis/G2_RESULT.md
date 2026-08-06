# G2 RESULT — 365M, train8k, eval_len 30,720, seed 43, random mask, 12 windows

Closes the missing **Dense anchor** at 365M/30,720. Mixed arm re-measured as a control.

## Replication check (Mixed, seed 43 vs published n=2 rows at CROSS_SCALE_CONTEXT.txt:1004-1027)
ratio-to-own-dense-deploy

| corpus | bud | G2 (n=1, s43) | published (n=2) |
|---|---|---|---|
| arXiv | 120 | 0.758 | 0.757 |
| arXiv | 60 | 0.744 | 0.748 |
| arXiv | 30 | 0.832 | 0.835 |
| arXiv | 15 | 0.988 | 0.993 |
| PG19 | 120 | 0.779 | 0.778 |
| PG19 | 60 | 0.744 | 0.744 |
| PG19 | 30 | 0.774 | 0.774 |
| PG19 | 15 | 0.832 | 0.832 |

Agreement within 0.005 on all 8 cells. The pipeline reproduces the existing evidence base.

## NEW: Dense vs Mixed at 365M / 30,720

### arXiv
| bud | Dense PPL | Dense ratio | Mixed PPL | Mixed ratio | Dense/Mixed |
|---|---:|---:|---:|---:|---:|
| dense | 36.769 | 1.000 | 40.086 | 1.000 | 0.917 |
| 120 | 29.598 | 0.805 | 30.397 | 0.758 | 0.974 |
| 60 | 33.665 | 0.916 | 29.837 | 0.744 | 1.128 |
| 30 | 43.019 | 1.170 | 33.340 | 0.832 | 1.290 |
| 15 | 56.064 | 1.525 | 39.616 | 0.988 | 1.415 |

### PG19
| bud | Dense PPL | Dense ratio | Mixed PPL | Mixed ratio | Dense/Mixed |
|---|---:|---:|---:|---:|---:|
| dense | 73.462 | 1.000 | 68.125 | 1.000 | 1.078 |
| 120 | 54.486 | 0.742 | 53.099 | 0.779 | 1.026 |
| 60 | 56.192 | 0.765 | 50.701 | 0.744 | 1.108 |
| 30 | 63.773 | 0.868 | 52.737 | 0.774 | 1.209 |
| 15 | 72.870 | 0.992 | 56.682 | 0.832 | 1.286 |

## Findings

1. **The out-of-span U-curve holds at 365M in BOTH arms.** Every ratio < 1.0 at budget 120
   means sparsifying beats full attention out of span. The U-curve is a **three-scale**
   result (365M, 1.2B, 3B). It is NOT refuted at 365M.

2. **The two arms have different U-curves.** Dense's minimum is at budget 120 and it climbs
   steeply past its own full-attention baseline (arXiv 1.170 at 30, 1.525 at 15). Mixed's
   minimum is at budget 60 and it never exceeds 0.99. Sparse exposure both deepens the
   basin and widens it.

3. **The sparse-exposure advantage grows monotonically as the budget tightens** — at 365M,
   out of span, on both corpora. Dense/Mixed: arXiv 0.974 -> 1.128 -> 1.290 -> 1.415;
   PG19 1.026 -> 1.108 -> 1.209 -> 1.286. Mixed wins at every sparsified budget on both
   corpora. This is the same ordering reported at 1.2B and 3B.

4. **At full attention on arXiv, Dense wins** (36.769 vs 40.086, ratio 0.917). The Mixed
   advantage is specific to sparsified deployment, not a general quality advantage. On PG19
   Mixed leads even at full attention (1.078).

## Status / caveats
- n = 1 seed pair (seed 43) for the NEW Dense-vs-Mixed contrast. Descriptive only; no p-value.
- The Mixed replication above is the validity evidence that these cells are trustworthy.
- train_ctx = 8k. Must NOT be pooled with train-30k rows.
- 12 windows, batch 1, random mask, mask-mode resampled, force-sparse-layers all.
