## 5.1 Cross-scale headline: in-span deployment robustness

The first result survives every scale, corpus and arm we have: **within the training span, sparse-exposure pretraining buys deployment-budget robustness, and the effect size is essentially unchanged from 365M to 3B.**

The comparison is fully conditioned — one training context (8k), one evaluation length (8192, in span), one deployment protocol (the random block-mask ladder of §3.5), one corpus per row. Nothing here is pooled. Train-30k models are excluded entirely and appear separately in §5.2.8 and §5.3.4.

**The statistic.** For each arm we report the *degradation ratio*: perplexity at a given deployment budget divided by that same arm's dense-deployment perplexity. It is self-referenced by design — it asks what a practitioner loses by sparsifying a model they already have, and it removes the confound that arms differ slightly in dense-deployment quality.

**Table 5.1 — Degradation ratio to each arm's own dense deployment. `train_ctx` = 8k, eval 8192 (in span), random block-mask ladder, budget = 4 blocks (tightest common setting). Lower is more robust. n counts TRAINING SEEDS.**

| Corpus | 365M Dense (n=5) | 365M Mixed (n=5) | 1.2B Dense (n=1) | 1.2B Mixed (n=2) | 3B Dense (n=1) | 3B Mixed (n=1) |
|---|---|---|---|---|---|---|
| FineWeb | 1.732 | **1.318** | 1.743 | **1.275** | 1.743 | **1.317** |
| PG19 | 1.829 | **1.307** | 1.949 | **1.320** | 1.882 | **1.330** |
| arXiv | 3.051 | **1.821** | 3.157 | **1.798** | not measured | not measured |

**The agreement is quantitatively tight, and that tightness is the point.** On FineWeb the Dense arm degrades by 1.732×, 1.743× and 1.743× across a nearly nine-fold parameter range — a spread of 0.6% — against Mixed at 1.318 / 1.275 / 1.317. On PG19, Dense gives 1.829 / 1.949 / 1.882 against Mixed 1.307 / 1.320 / 1.330. On arXiv, measured only at the two smaller tiers, Dense exceeds 3× at both (3.051, 3.157) against Mixed at 1.821 and 1.798.

**The Dense-to-Mixed gap does not shrink with scale.** The common failure mode for a small-scale robustness result is that it evaporates once the model is large enough to learn the behaviour unaided. It does not here: the FineWeb gap at 3B (1.743 vs 1.317) matches that at 365M (1.732 vs 1.318).

**The terminal-anneal arms sit just behind Mixed at every tier** — 365M M→D20 at 1.373 (FineWeb) and 1.374 (PG19); 1.2B M→D20 at 1.372 and 1.373; 3B M2D20 at 1.377 and 1.390. In span, a terminal dense anneal costs almost nothing.
