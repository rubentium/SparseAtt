# Paired vs unpaired inference: the v8 reviewers were right

**Status: this supersedes the v8 headline p-value. Read before editing any draft.**

Both v8 blind reviewers scored the paper **4/10**, down from 4.5 and 5.0 on v7.
Neither drop was caused by worse writing. Both were caused by objections to the
inferential framing that v8 introduced, and one of them is correct on a point of
experimental design that had gone unexamined since the campaign was launched.

## The objection

Reviewer A: the Dense and Mixed arms **share seed numbers**. Verified directly in
the training logs -- `dense8k365m_s43.run.log` and `mixed8k365m_s43.run.log` both
carry `"seed": 43`. The seed fixes the initialisation draw and the data order for
both arms, so run *i* of Dense and run *i* of Mixed are matched.

That makes the randomisation unit the **seed pair**, not the individual run. The
v8 test permuted all ten runs freely over C(10,5) = 252 relabellings, which is only
valid if the ten runs are exchangeable across arms. The paired construction
contradicts that. The design-appropriate reference distribution is the 2^5 = 32
within-pair sign flips.

The consequence is not cosmetic:

| scheme | floor (two-sided) | reported p | valid under this design? |
|---|---|---|---|
| unpaired, C(10,5) = 252 | 0.00794 | **0.00794** | no -- assumes arms exchangeable |
| paired, 2^5 = 32, two-sided | 0.0625 | **0.0625** | yes -- but floor is above alpha = 0.05 |
| paired, 2^5 = 32, one-sided | 0.03125 | **0.03125** | yes, if the direction was fixed in advance |

**Under the design-appropriate two-sided test, no result at n = 5 seeds can reach
alpha = 0.05 at any effect size.** The one-sided floor does clear 0.05, so a
directional claim remains testable -- but it sits exactly on the floor, with a
margin of 1.6x rather than the 6.3x v8 claimed.

## What the data actually say

The observed statistic is unchanged (the paired decomposition is algebraically the
same estimand): **mean C = -7.085 %**.

Per-seed values -- the five numbers the entire test rests on:

| seed | mean C |
|---|---|
| 42 | -7.019 % |
| 43 | -7.098 % |
| 44 | -6.380 % |
| 45 | -6.362 % |
| 46 | -8.565 % |

All five are negative, spanning a 2.2-point range. Bootstrap over seed pairs
(10,000 resamples): **95 % CI [-7.83 %, -6.50 %]**, excluding zero. With five
clusters this interval is indicative rather than exact.

## Robustness (answers reviewer B's leave-one-out question)

| dropped | cells | mean C |
|---|---|---|
| arXiv | 8 | -4.199 % |
| FineWeb | 8 | -9.662 % |
| PG19 | 8 | -7.392 % |
| 1.0x | 9 | -7.098 % |
| 1.5x | 9 | -6.343 % |
| 2.0x | 9 | -6.426 % |
| 3.0x | 9 | -8.471 % |

The sign never flips and the one-sided paired p stays at the floor in every case.
The weakest configuration drops arXiv (-4.2 %); the effect is not carried by any
single corpus or any single extrapolation ratio.

## Recommended framing

Do not defend p = 0.00794. It rests on an exchangeability assumption the design
contradicts, and the manuscript itself already prints the 0.0625 paired floor --
so the contradiction is visible to any careful reader, which is how reviewer A
found it.

Report instead, in this order:

1. The paired two-sided test **cannot** reach alpha = 0.05 at n = 5. State this as
   a property of the design, before reporting any p-value.
2. The paired one-sided test gives p = 0.03125, at the floor. Flag explicitly that
   the direction must be treated as prespecified for this to be admissible, and
   that reasonable readers may decline to grant that.
3. Lean the claim on the **consistency and robustness** rather than the p-value:
   five of five seeds negative, a CI excluding zero, and stability under
   leave-one-corpus-out and leave-one-length-out. This is the honest strength of
   the evidence and it does not depend on which permutation scheme is granted.

Reviewer A's second objection is separate and still open: **C < 0 measures
differential degradation, not a sign flip.** The 3B tier is the proof -- C is
strongly negative there with no crossover at all. The title, abstract and
contributions currently claim a located crossover, which is supported only by the
per-cell marginals that section 3.4 designates descriptive and disclaims inference
from. That is a framing defect, not a statistical one, and it cannot be fixed by
any recomputation.

Reproduce with `analysis/crossover_paired_test.py`.
