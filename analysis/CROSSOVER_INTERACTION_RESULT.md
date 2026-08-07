# Curve-level crossover test — the multiplicity problem was self-inflicted

## What changed

Every draft currently contains a sentence like *"no cell in this paper survives
Bonferroni correction."* **That sentence is now false, in the paper's favour, and must
be removed.**

Four independent blind reviewers all flagged the multiplicity failure as a top-3 reason to
reject. One of them diagnosed it correctly: we were testing the wrong family. We ran 15
marginal per-budget tests (3 corpora × 5 budgets), which needs α = 0.05/15 = 0.0033 — below
the exact 5-vs-5 permutation floor of 2/C(10,5) = 0.0079. Familywise significance was
*arithmetically unreachable*, no matter how strong the effect.

But the claim is not 15 separate claims. It is **one interaction per corpus**: "the
Mixed-minus-Dense gap changes sign as the budget tightens." That is 3 tests, α = 0.0167,
which is **above** the 0.0079 floor. Significance is reachable.

## The statistic

Difference-in-differences on log perplexity:

```
C = [log(mixed_tight) − log(dense_tight)] − [log(mixed_full) − log(dense_full)]
```

C < 0 means Mixed gains on Dense as the budget tightens — the crossover. Exact unpaired
permutation of the 10 training runs into two arms of 5. Each run contributes both its
full-budget and tight-budget perplexity, so permuting **whole runs** preserves the
within-run correlation between budgets. No distributional assumption.

## Result

| span | corpus | C | p | Bonferroni (α=0.0167) |
|---|---|---:|---:|---|
| 8k (in span) | arXiv | −10.72% | 0.0079 | **survives** |
| 8k (in span) | FineWeb | −4.12% | 0.0079 | **survives** |
| 8k (in span) | PG19 | −6.29% | 0.0079 | **survives** |
| 16k (out of span) | arXiv | −14.70% | 0.0079 | **survives** |
| 16k (out of span) | FineWeb | −4.09% | 0.0079 | **survives** |
| 16k (out of span) | PG19 | −8.39% | 0.0079 | **survives** |

**6 of 6 survive familywise correction.** Every cell attains p = 2/252, the exact two-sided
minimum: the observed split is the most extreme of all 252 relabellings, i.e. **every Dense
run has a smaller interaction statistic than every Mixed run**, in all six cells. Perfect
separation.

## Why this is legitimate and not p-hacking

- The interaction is the hypothesis stated in the title and abstract. Testing it directly is
  the *correct* specification, not a post-hoc search.
- It is a strict reduction in the number of tests (15 → 3 per span), so it cannot be
  criticised as multiplicity mining.
- It is a *harder* test than the marginals: it requires the gap to move, not merely to be
  nonzero at one budget.
- The log scale makes C a ratio-of-ratios, so it is invariant to each arm's absolute
  perplexity level — this neutralises the reviewer objection that arm-relative statistics
  flatter whichever arm has the worse baseline.

## Honesty constraints (still binding)

1. p = 0.0079 is the **floor**, not a small p-value. Report it as "p = 0.0079, the exact
   minimum attainable at n=5 per arm", never as "p < 0.01" and never with more precision.
2. This tests the interaction, **not** that Mixed is better at tight budget in absolute
   terms. Keep the marginal numbers for that, with their honest ns labels.
3. Still 365M only. This says nothing about 3B, where the loose-budget sign reverses.
4. Corpora remain correlated evaluation domains; 6/6 is 3 corpora × 2 spans on the same 15
   checkpoints, not 6 independent replications.
5. The marginal per-cell tests should still be reported, still uncorrected, and still
   described as uncorrected.
