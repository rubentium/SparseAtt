# In-span control, WITHIN-TIER (supersedes the cross-tier version in INSPAN_CONTROL.md)

Campaign `SEED365M_8K_20260806`. 45/45 jobs, 0 failures, ~1.7 min/job.

## What this fixes

The first in-span control compared **3B / n=1 / 8k** against **365M / n=5 / 16k**. Tier,
seed count and span all moved together, so a scale effect could have produced the contrast.
This run puts the in-span arm on the **same tier, same 5 seeds, same checkpoints
(`checkpoint-44000`), same block size (128), and the same evaluated-token count**
(48x8192 = 24x16384 = 393,168). Only the span changes.

## Result 1 — the deflation holds, and is now within-tier

Best budget vs that arm's own full attention (negative = sparsity helps):

| corpus | arm | 8k IN-SPAN (n=5) | 16k OUT-OF-SPAN (n=5) |
|---|---|---:|---:|
| arXiv | Dense | +0.00% | −5.50% |
| arXiv | Mixed | **−0.55%** | −8.76% |
| arXiv | M2D20 | −0.23% | −6.51% |
| FineWeb | Dense | +0.00% | −7.12% |
| FineWeb | Mixed | **−0.27%** | −7.14% |
| FineWeb | M2D20 | −0.01% | −3.93% |
| PG19 | Dense | +0.00% | −5.70% |
| PG19 | Mixed | **−0.18%** | −7.17% |
| PG19 | M2D20 | +0.00% | −4.27% |

In-span effect is 0.0–0.55%; out-of-span is 3.9–8.8%. **Roughly an order of magnitude.**
The interior optimum is overwhelmingly a length-extrapolation effect. Confirmed within-tier.

## CORRECTION to my own earlier claim

I previously wrote that the in-span result is "a null, ~0% for all arms". At n=5 within-tier
that is **too strong**. Precisely:

- **Dense has no in-span interior optimum.** argmin = k=64 (full) in 5/5 seeds for FineWeb
  and PG19, and 4/5 for arXiv. Out of span, Dense's argmin was k=32 in 5/5. Clean flip.
- **Mixed does have a small but perfectly reliable in-span interior optimum.** argmin = k=31
  in 5/5 seeds (arXiv, PG19) and k=16/31 (FineWeb). Magnitude −0.18 to −0.55%: ~10x smaller
  than out of span, but the argmin has **zero seed variance**.

So the correct statement is: *the magnitude of the interior optimum is an extrapolation
effect; its existence for the mixed-trained arms is not.*

## Result 2 — the crossover is NOT an extrapolation artifact (new, important)

Mixed vs Dense at each budget, in span, exact unpaired permutation (C(10,5)=252, p-floor
0.0079):

| corpus | k=64 (full) | k=31 | k=16 | k=8 | k=4 |
|---|---|---|---|---|---|
| arXiv | +3.49% p=.040 | +2.60% p=.095 | +0.10% ns | −3.00% p=.040 | −7.04% p=.008 |
| FineWeb | +1.72% p=.040 | +1.38% p=.048 | +0.59% ns | −0.63% ns | −2.39% p=.008 |
| PG19 | +1.80% p=.008 | +1.27% p=.040 | −0.08% ns | −2.05% p=.008 | −4.41% p=.008 |

**The crossover replicates in span, in 3/3 corpora, with the sign flip at k=16 every time.**
Mixed is worse at full attention and better at tight budget, in span and out of span alike.

This is the cleanest separation we have:

- the **U-curve magnitude** (the eye-catching part) is an extrapolation artifact — it
  collapses ~10x in span;
- the **budget-robustness crossover** (the arm-dependent part) is real and present in span,
  so it is a property of the training scheme, not of evaluating outside the training length.

The paper's contribution should be stated as the second, not the first.

## Honesty constraints

1. Bonferroni is unreachable here. 15 tests gives alpha=0.0033, but the n=5 vs n=5
   permutation p-floor is 0.0079. **No cell can survive Bonferroni at this n.** Do not claim
   any does. The evidence for the crossover is *consistency* (sign flip in 3/3 corpora,
   argmin identical in 5/5 seeds), not per-cell significance.
2. Do not call the in-span result a null. Dense is a null; Mixed is small-but-reliable.
3. The 8k ladder is k=64/31/16/8/4 and the 16k ladder is k=128/64/32/16/8. Both span the
   same budget *fractions*, and k=31 (8k) vs k=32 (16k) are the matched ~4k-token points.
4. Everything here is 365M. The 3B tier remains n=1 and must not be given error bars.
