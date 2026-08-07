# Selection bias (errata O4) — split verdict

Reviewers objected that reporting "best of 5 budgets vs full attention" is a
garden-of-forking-paths procedure that inflates effects, and that it bites hardest on the
smallest claims. The objection is **valid for one family of claims and inapplicable to the
headline result**. Both must be stated plainly.

## The headline crossover is NOT exposed to this objection

`crossover_interaction_test.py` uses **hardcoded, pre-specified endpoints** — the extremes of
the ladder, never a selected optimum:

```python
"8k  (in span)":     (..., k_full="64",  k_tight="4")
"16k (out of span)": (..., k_full="128", k_tight="8")
```

There is no `argmin`, no `min()`, and no "best" anywhere in the test. The statistic contrasts
the two ends of the budget ladder, fixed in advance by the design of the ladder itself. The
6/6 Bonferroni-surviving interaction result therefore carries **no selection component**.

This is worth stating explicitly in the paper, because a reviewer who has seen the "best of
5" procedure elsewhere in the manuscript will reasonably assume it contaminates everything.

## The in-span control claims ARE exposed, and we concede it

The within-tier in-span control reports each arm's **best budget against its own full
attention**, which is a genuine argmin over 5 budgets:

| corpus | Dense | Mixed | M2D20 |
|---|---|---|---|
| arXiv | +0.00% | −0.55% | −0.23% |
| FineWeb | +0.00% | −0.27% | −0.01% |
| PG19 | +0.00% | −0.18% | +0.00% |

These effects are **0.18–0.55%**, and the separately measured sensitivity of the perplexity
deltas to evaluation-window resampling is **−1.6% to +2.4%** (fig8). The effects are
therefore **smaller than the measurement noise of the procedure that produced them**, and
they are selected as minima over 5 correlated budgets. We should not defend them as effects.

**What survives.** Two things that selection does not manufacture:
1. The **argmin structure itself** is seed-stable, with zero seed variance on arXiv and PG19
   for Mixed (and the Dense argmin is at full attention in 5/5 seeds on FineWeb and PG19,
   4/5 on arXiv). Selection bias inflates *magnitudes*; it does not make an argmin land on
   the same budget across independent training seeds.
2. The **order-of-magnitude gap** between in-span (0.18–0.55%) and out-of-span (3.9–8.8%)
   effects. Both were computed by the identical selection procedure, so the contrast between
   them is selection-invariant even though each level is not.

## Recommended wording

State that the in-span control is a **null for Dense** and a **small, selection-inflated,
noise-dominated optimum for the sparse arms**, and that the substantive claim rests on the
extrapolation regime and on the argmin's seed stability — not on the 0.18–0.55% magnitudes.
Do not quote those magnitudes as effect sizes.
