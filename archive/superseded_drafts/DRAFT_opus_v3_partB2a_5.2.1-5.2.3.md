## 5.2.1 Held-out structured selectors (3B)

The random block-mask ladder of §5.1 is, by construction, the deployment setting most favourable to a model trained under random block masks. The stronger question is whether robustness transfers to **structured selectors the model never saw in training**. At 3B we evaluated six held-out selectors — `h2o`, `moba`, `moba_topk`, `quest`, `sink_local`, `sliding` — across three corpora (PG19, arXiv, FineWeb), none of them used during pretraining.

**At the tightest common budget, Mixed beats Dense in all 18 corpus × selector cells we could fully condition.** The result is not an artefact of the training mask: it holds for recency-biased selectors (`sliding`, `sink_local`), for score-based eviction (`h2o`), and for block-retrieval selectors (`quest`, `moba`, `moba_topk`). "Wins on every held-out selector we tried" is a materially more general statement than the random ladder alone supports, and we lead the 3B tier with it for that reason.

Two qualifications bind this subsection. First, these are **n = 1 training seed** at 3B; the finding is a descriptive observation, and the uniformity of the sign across 18 cells is a consistency argument, not a test — the cells share a single checkpoint pair. Second, wherever selector results are aggregated across budgets or corpora in our evidence base they are `[pooled]` under caveat P3, and pooled cells can invert an ordering that is uniform once conditioned; every count above is taken from conditioned cells only.

## 5.2.2 Passkey retrieval — the retrieval result

Passkey is the retrieval evidence in this paper, because exact match has a verified 0.000 floor. Across the depth × budget sweep, **Mixed ≥ Dense in 14 of 15 cells.**

The depth structure matters and is easy to misread. **Erratum E7(b):** the observation that "Dense recovers at late depths" holds **at 8k only** — a pure recency profile, with the Dense arm succeeding when the passkey sits near the end of the context. At 16k that recovery fails: Dense fails even at depth 0.7. At 30k it fails at every depth. The U-shaped depth profile replicates at 16k and 30k for the sparse-exposure arm but not for Dense.

**Erratum E7(d) — a caveat we must flag rather than absorb into the headline.** The 8k *dense-deployment* gap (Dense 0.390 against Mixed 0.982) is **an in-span capability difference, not a demonstration of sparsity robustness.** Both arms are deployed with full attention in that cell; nothing is being sparsified. It belongs to the paper as evidence that sparse-exposure pretraining did not damage retrieval — and in fact coincided with much better in-span passkey accuracy — but it must not be counted as a budget-robustness result, and we do not count it as one.

## 5.2.3 The NIAH / variable-tracking null

**Every `niah_*` and `vt` cell is exact match 0.000, for every arm, at every evaluation length.** This is a clean, uniform null, and we report it as such rather than burying it.

Raw token accuracy on these tasks sits at 0.35–0.46, which is **at or below the 0.41–0.48 format-compliance floor** — the score obtainable by emitting well-formed output containing no correct retrieval. Token accuracy is therefore not retrieval evidence, and no NIAH or VT effect exists in this study to report. This is a useful null: it warns others off a metric that looks informative and is not.
