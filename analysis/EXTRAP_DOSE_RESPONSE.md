# Extrapolation dose-response: the crossover is non-monotone

Campaign `SEED365M_EXTRAP_20260807` — **90/90 jobs, zero failures**, evaluation only,
no training. Adds 12k (1.5x) and 24k (3.0x) to the existing 8k (1.0x) and 16k (2.0x),
on the *same* 10 x 365M checkpoints (5 Dense, 5 Mixed) already used for the headline.
12k and 24k are genuine out-of-sample lengths: these checkpoints had never been
evaluated there.

Statistic: `C = [log(mixed_tight) - log(dense_tight)] - [log(mixed_full) - log(dense_full)]`,
budget-matched per length. `C < 0` = crossover.

| ratio | eval len | arXiv | FineWeb | PG19 | mean C |
|---|---|---|---|---|---|
| 1.0x | 8192  | -10.72% | -4.12% | -6.29% | -7.04% |
| 1.5x | 12288 | -13.69% | -5.78% | -8.46% | **-9.31%** |
| 2.0x | 16384 | -14.70% | -4.09% | -8.39% | -9.06% |
| 3.0x | 24576 | -12.31% | **+6.27%** | -2.74% | -2.93% |

## The finding, stated correctly

The effect is **not monotone in extrapolation ratio.** It strengthens from 1.0x, peaks
around 1.5x-2.0x, and then **decays sharply at 3.0x**, where FineWeb reverses sign
outright (+6.27%). An earlier reading of the partial data (1.0x-2.0x only) suggested
monotone deepening; **the completed 3.0x point refutes that** and it must not be
described as monotone anywhere in the drafts.

The inverted-U is consistent with the independently observed G2 365M U-curve
(`fig10_g2_365m_ucurve.png`) and with a saturation account: the sparse-trained
advantage requires the tight budget to remain informative, and by 3.0x the retained
context is too small a fraction of the sequence for the advantage to survive.

This is a **more interesting and more honest** result than a monotone trend: the benefit
has an operating range rather than growing without bound. It also pre-empts the obvious
reviewer question "does this keep improving forever?" — it does not, and we show where
it stops.

## Global significance

Per-cell tests are all at the exact permutation floor (2/252 = 0.00794), so per-cell
Bonferroni over a growing family is self-defeating (see `crossover_global_test.py`).
The single global test over all 12 cells:

- mean C = **-7.08%**, exact permutation **p = 0.00794**, single test at alpha = 0.05
- **survives with a 6.3x margin**

Note the global mean is *diluted* by including 3.0x (-7.08% over 12 cells vs -8.47%
over the 9 cells at <=2.0x). We report the 12-cell result as primary anyway: excluding
3.0x after seeing that it weakens the effect would be exactly the selection bias we
disclaim elsewhere (`SELECTION_BIAS.md`).
