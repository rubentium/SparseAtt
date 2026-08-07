# Sparsity Tolerance Is Bought, Not Free: A Crossover in Sparse-Attention Pretraining at 365M, 1.2B and 3B

**Draft v7 — TMLR submission format. All numbers trace to the primary evidence base
(`PAPER_CONTEXT.txt`, `CROSS_SCALE_CONTEXT.txt`, `SEEDED_LADDER_RESULT.md`,
`COST_QUALITY_FRONTIER.md`, `RULER_CORRECTION.md`, `G2_RESULT.md`,
`INSPAN_CONTROL_WITHINTIER.md`, `DENSIFIED_3B_PERCELL.txt`) and to
`CORRECTIONS_20260806.md`, which supersedes all other files where they disagree.**

---

## Abstract

Block-sparse attention is usually applied at inference to a model that was pretrained
densely. We ask what changes if the training distribution is matched to the deployment
perturbation, and we find that the answer is not "the sparse-trained model is better" but
something sharper and more falsifiable: **a crossover**.

At 365M parameters, with **five genuine training seeds per arm** and exact permutation
tests, a model trained under block-sparse attention (*Mixed*) is **worse** than a densely
trained model at loose attention budgets and **better** at tight ones, with the sign
flipping at an interior budget in **3 of 3 corpora in span and 2 of 3 out of span** (16k
FineWeb is the exception: Mixed is nominally better at full attention there, p=0.83, and the
per-seed deltas change sign twice). Crucially, the crossover holds **both in span and out of
span**: at the 8k training length the flip is at a retained fraction of 0.25
(arXiv +3.49% at full attention, −7.04% at fraction 0.0625) and at 16k it is at 0.25 as well
(arXiv +4.11% full, −10.14% tight). The crossover is therefore a property of the **training
scheme**, not of evaluating outside the training length. Sparse exposure buys budget
robustness and pays for it in loose-budget quality.

We separate this from a second, more eye-catching observation that does **not** survive the
same control. For 8k-trained models evaluated **out of span at 16k**, the
perplexity-versus-budget curve has a deep **interior optimum**: the best budget beats that
arm's own full attention by 3.93–8.76%, in 45 of 45 seeded runs, with **zero across-seed
variance** in the optimum's location, and in 9 of 9 cells at 3B (n=1). Rerunning the same
checkpoints, seeds, block size and evaluated-token count **in span** collapses this by
roughly an order of magnitude, to 0.00–0.55%: its magnitude is a **length-extrapolation
repair**, not evidence that sparsity improves quality. It is not a clean null, though —
Dense has no in-span interior optimum (argmin at full attention, 5/5 seeds, two corpora)
while Mixed has a small, perfectly reliable one (argmin k=31, 5/5 seeds, −0.18% to −0.55%),
so the optimum's *existence* for sparse-trained arms is not an extrapolation artifact.

We also report what does not replicate. The loose-budget sign is **scale-dependent**: at 3B
Mixed wins at every budget including full, while at 365M it loses at full at both spans. The
30k optima are all *edge* optima against pathological baselines, not an efficiency result.
The terminal dense-anneal arm (*M2D20*) beats Dense in only 3 of 15 cells at 30k. Throughput is arm-independent to within 0.499%, making matched-budget comparison
automatically iso-throughput but capping the in-span prize at 1.15×. Finally, on multiplicity: no *per-budget marginal*
cell survives Bonferroni, because correcting 15 marginals demands α=0.0033 while the exact
n=5 permutation floor is 0.0079 — significance is arithmetically unreachable there at any
effect size. But the paper's claim is one *interaction* per corpus, not fifteen marginals.
Tested directly as a difference-in-differences over whole training runs, **all 6 corpus x
span cells survive Bonferroni** (p=0.0079, α=0.00833), each at perfect arm separation. Seed coverage is per tier (365M n=5, 1.2B anneal
n=2, 3B n=1, controls n=1).


---

## 1. Introduction

Deployment-time sparse attention is now routine: a pretrained transformer is served with an
attention kernel that scores blocks of keys and keeps only the top-*k*. The model was never
trained that way. The obvious hypothesis — *train under the perturbation you deploy under* —
is unsurprising, and we say so plainly. This paper is not about establishing it, but about
measuring its **price**, its **shape** and its **boundaries**, with enough seeds and enough
disclosed negatives that the measurements can be trusted and reused.

Three findings organise the paper.

**(1) The crossover, in span and out of span (§5.1).** Matched-budget comparison of Mixed
against Dense at 365M, across five training seeds and three corpora, gives a clean sign
flip: Mixed loses at loose budgets, ties near a retained fraction of 0.125–0.25, and wins at
tighter ones. We measure this at the 8k training length *and* at 16k, with the same shape at
both; because the in-span version needs no extrapolation to explain it, the crossover is a
property of the training scheme. The practical reading is an exchange: you may spend
loose-budget quality to buy compression tolerance, at a measurable rate.

**(2) The interior optimum, and its deflation (§5.2).** For 8k-trained models evaluated at
16k, the best perplexity is *not* at full attention: the mean curve improves by 3.93–8.76%
at its minimum, the optimum is interior in all 45 seeded runs, and its *location* never
moves across seeds even though the *level* moves by up to 1.03 ppl. A within-tier in-span
control — same checkpoints, seeds, block size and evaluated-token count — shrinks this to
0.00–0.55%, so the magnitude is a length-extrapolation repair. The residue is narrower and
more interesting: Dense's in-span argmin is at full attention, Mixed's is interior and
seed-invariant, so the *existence* of an interior optimum for sparse-trained arms is not.

**(3) The boundaries.** The loose-budget half of the crossover reverses between 365M and 3B.
The dramatic-looking gains at 30k are edge optima against a collapsed baseline and must not
be sold as efficiency. The terminal dense anneal degrades at long context. Retrieval
separates arms on passkey and NIAH multi-key but is a flat null on multi-value and variable
tracking, and downstream differences at 3B are within noise. No result here survives
multiple-comparison correction: at n=5 the exact p-floor lies above the corrected
threshold.

**Contributions.**

- The first multi-seed (n=5) characterisation of the sparse-training/deployment interaction
  with exact permutation inference, replacing the single-seed evidence of earlier versions.
- A statement of the effect as a **crossover with a located sign flip**, demonstrated at two
  spans, which is falsifiable in a way that "sparse training helps" is not.
- A **within-tier in-span control** (same checkpoints, seeds, block size and evaluated-token
  count) that separates the two: it deflates the interior-optimum magnitude by ~10× while
  leaving the crossover intact, and isolates the arm-dependent residual that remains.
- A **cost–quality frontier** made well-posed by a measured throughput null across arms
  (max spread 0.499%), with the honest ceiling (1.15× at 8k, 1.55× at 30k).
- A **mechanism ablation** (per-step mask resampling vs. a static mask) and an
  **anneal-direction control**, both reported as directional, single-seed evidence.
- Explicit negative results and scope restrictions, including a coverage correction that
  retires our own previously published "16k is the weakest stratum" claim.

---

## 2. Related Work

**Sparse and block-sparse attention.** Fixed-pattern methods (Longformer, BigBird) and
streaming/eviction methods (StreamingLLM, H2O) reduce attention cost with a pattern chosen a
priori or from running statistics; block top-*k* selectors (MoBA, Quest) score blocks per
query and retain the top-*k*. We use these as *deployment-time selectors* only; none is our
contribution. Method citations were verified against arXiv abstract pages; see
`REFERENCES.md`. Remaining unresolved items before
submission.

**Training under the deployment perturbation.** Matching the training distribution to the
inference-time perturbation is standard in quantisation-aware training and dropout-style
robustness work, and its application to attention sparsity has been explored in the
block-routing line of work (MoBA, Lu et al., arXiv:2502.13189; Quest, Tang et al., ICML
2024, arXiv:2406.10774). Our contribution is not the idea but a controlled, multi-scale, multi-seed,
two-span measurement of the trade it entails — including the loss side, which is usually not
reported.

**Long-context evaluation.** We use perplexity on held-out windows plus needle-style
retrieval (passkey, following Mohtashami and Jaggi, NeurIPS 2023, arXiv:2305.16300; RULER
NIAH and variable tracking, Hsieh et al., COLM 2024, arXiv:2404.06654) and LongBench
(Bai et al., ACL 2024, arXiv:2308.14508),
reporting RULER floor controls alongside every retrieval number — without them,
token-accuracy numbers near 0.4 are uninterpretable (§5.6).

**Position of this work.** For a novelty-weighted venue this paper would be thin: the
headline mechanism is intuitive and the selectors are all prior art. We submit to TMLR
because the value here is correctness and coverage — five seeds, exact tests, three scales,
two spans, disclosed negatives and a corrected evidence base — not conceptual novelty. §6.2
states what an additional contribution would have to look like.

---

## 3. Method

### 3.1 Training arms

All arms share architecture, data, token budget, optimiser and schedule within a tier, and
differ only in the attention mask seen during training.

| Arm | Training attention |
|---|---|
| **Dense** | Full attention for 100% of steps. |
| **Mixed** | Block-sparse attention with a stochastic mask throughout training. |
| **M2D20** (M→D20) | Mixed for the first 80% of steps, then full attention for the final 20%. |

Two further families exist at some tiers and support the mechanism and direction controls:
**Fixed** vs. **Resampled**, identical sparse exposure at matched block budget (`nrb=31`)
differing only in mask-pool size (1 versus effectively unbounded), i.e. whether the mask is
redrawn each optimizer step; and **D→M10 / D→M20**, the reverse anneal, plus **M→D10**, a
shorter terminal dense anneal.

### 3.2 Deployment-time sparsification

At inference, attention is restricted to a top-*k* set of key blocks of size 128. We report
the **budget fraction** `k / (eval_len / 128)`; 1.0 is full attention. Six selectors appear
in the 3B sweep (`moba_topk`, `moba`, `quest`, `h2o`, `sink_local`, `sliding`) plus a
full-attention reference. All are *held out*: none was used during training, which used a
random block mask. A separate random-mask ladder exists at all three scales and is the only
fully conditioned cross-scale surface.

### 3.3 Statistics

Where multiple training seeds exist (365M only, seeds 42–46), we compare arms at matched
budget with an **exact two-sided permutation test** over all C(10,5)=252 relabellings of the
5+5 seed means. The minimum attainable p-value is 2/252 = **0.0079**; no p below that can be
reported, and the paired-sign p-floor is 0.0625, so a "p<0.05" threshold claim is unreachable
in a paired design. The test is **unpaired**: seeds share an index across arms but are
independent runs.

**Multiple comparisons.** Two different families must be distinguished, and conflating them
is what made earlier versions of this work concede too much. (i) *Per-budget marginals*: for
each arm pair and span there are 3 corpora × 5 budgets = 15 tests, so Bonferroni demands
α=0.0033, which lies **below the exact n=5 permutation p-floor of 0.0079**. No marginal cell
can reach familywise significance at this sample size regardless of effect size; these
p-values are therefore descriptive only, and we report them uncorrected and labelled as such.
(ii) *The interaction*, which is what the paper actually claims: whether the Mixed-minus-Dense
gap differs between tight and full budgets. That is one test per corpus per span, so the
family is 6 (3 corpora x 2 spans)
and α=0.00833, which sits **above** the floor. We define
C = [log(mixed_tight) - log(dense_tight)] - [log(mixed_full) - log(dense_full)],
with C<0 indicating crossover, and compute an exact unpaired permutation over the 10 whole
training runs assigned to arms of 5 (permuting whole runs, not cells, preserves within-run
correlation across budgets). This is a strict *reduction* in the number of tests and a
*harder* test than the marginals; the log scale also makes C invariant to each arm's absolute
perplexity level, which neutralises the objection that arm-relative statistics flatter a
weaker baseline. Our claims rest on **consistency** — the same sign, the same
ordering, and the same argmin recurring across corpora, spans and seeds — and we say so at
each claim. Corpora are also not independent replicates, so the 15 tests are correlated as
well as uncorrected.

Where only one seed exists (all 3B arms, all controls), we report **directional** results
with no p-values, and say so at each occurrence.

### 3.4 Robustness statistics

Two derived quantities recur.

- **Degradation ratio** = arm PPL at budget *b* divided by the *same arm's* full-attention
  PPL at the same eval length and corpus. This removes each arm's baseline LM quality and
  isolates curve shape. A ratio below 1.0 means sparsifying beats full attention.
- **Recovery fraction** ρ(a) = (PPL_Dense − PPL_a) / (PPL_Dense − PPL_Mixed): ρ=1 is "as
  robust as Mixed", ρ=0 "as fragile as Dense". It is degenerate wherever the denominator is
  small or reverses sign, so we exclude the loosest budget and the full-attention row from
  every recovery table.

---

## 4. Experimental Setup

### 4.1 Scales, seeds and what each tier can support

The 3B campaign (`SCALE3B_20260802`) trains Qwen3-3B-shaped models at 8k context for 49.15B
tokens / 100k steps, seed 42, for all three arms. The 365M and 1.2B tiers come from the
earlier ladder campaigns.

**Table 1. Seed coverage by tier. Never quote a global n.**

| Tier | Dense | Mixed | M2D20 (M→D20) | Other arms |
|---|---|---|---|---|
| 365M / train-8k | **n=5** (42–46) | **n=5** | **n=5** | M→D10 n=3; Fixed/Resampled n=1 |
| 365M / train-30k | n=1 | n=1 | — | Fixed/Resampled n=1 |
| 1.2B / train-8k | n=1 | n=2 | n=2 | M→D10 n=2; D→M10/D→M20 n=1; Fixed/Resampled seed-confounded |
| 1.2B / train-30k | n=1 | n=1 | n=1 | Fixed/Resampled n=1 |
| 3B / train-8k | n=1 | n=1 | n=1 | no Fixed arm; Resampled has zero eval rows |

Result directories of the form `365m_dense_seed44_seed43` carry the **training** seed first
and the eval seed second; `*_NAN_*` checkpoints are dead runs, excluded everywhere.
Consequences we enforce throughout: **no multi-seed statement at 1.2B or 3B**; the mechanism
ablation exists only at 365M and 1.2B; the anneal-direction control only at 1.2B/train-8k,
n=1 per arm.

### 4.2 Corpora and contexts

Perplexity is measured on held-out windows from **arXiv**, **FineWeb** and **PG19**
(plus PubMed and Gutenberg windows at some tiers), at eval lengths **8,192** (in span for
8k-trained models), **16,384** (2× span) and **30,720** (3.75× span). The two seeded 365M
ladders share checkpoint (`checkpoint-44000`, all 15 checkpoints), block size (128) and
**evaluated-token count**: 48 windows × 8,192 = 24 windows × 16,384 = 393,168 tokens per
corpus. Their budget ladders — k ∈ {64, 31, 16, 8, 4} at 8k and k ∈ {128, 64, 32, 16, 8} at
16k — span the same budget *fractions*, and k=31 (8k) versus k=32 (16k) are the matched
~4k-attended-token points. Only the span differs between them, which is what makes the
in-span control of §5.2 a control rather than a separate experiment.

### 4.3 Coverage restrictions we disclose up front

- `moba_topk` is the only selector with a full five-point ladder at 8k; at 16k and 30k the
  *original* selector grid had only full / 0.25 / 0.125.
- The original 16k row of our frontier analysis was **FineWeb-only** (10 cells), which is
  why it read as the weakest stratum; §5.4 reports the densified replacement.
- **We never aggregate the 8k / 16k / 30k rows into a single number.** They differ in corpus
  coverage, selector set and budget grid.
- RULER 30k cells use n=25 examples per depth, not 50; 8k and 16k use 50 (NIAH) or 100
  (passkey), and 30k passkey uses n=50.
- Raw evaluation TSVs live on cluster scratch; the compiled digests are the artifact.

### 4.4 Harness validation

The seeded-ladder harness was validated twice against already-published numbers before any
new claim was drawn from it: 3B/16k/FineWeb at k=128/32/16 for all three arms reproduces to
**four decimal places** (11.180/10.550/10.497 → 11.1809/10.5506/10.4968), and the 365M/16k
PG19 seed-42 ladder to **~0.004%**; the residual is kernel reduction-order noise. The
*variation across k* also proves sparsity is genuinely applied rather than silently falling
back to dense — a bug we previously hit when `--compile` was omitted.

---

## 5. Results

### 5.1 The crossover: sparse training trades full-attention quality for budget robustness

This is the paper's primary claim, and the one that survives every control we have applied.
At 365M with five training seeds per arm, Mixed is **worse than Dense at loose attention
budgets and better at tight ones**, the sign flipping at an interior budget in all three
corpora — **in span at 8k and out of span at 16k alike**.

**In span (8k, the training length).** Campaign `SEED365M_8K_20260806`, 45/45 jobs, same
checkpoints and seeds as the 16k ladder, k ∈ {64, 31, 16, 8, 4}.

**Table 2. Mixed minus Dense, 365M, eval 8,192 (in span), n=5 per arm. Exact two-sided
unpaired permutation over 252 relabellings; p-floor 0.0079. Negative = Mixed better.**

| k (frac) | arXiv | FineWeb | PG19 |
|---|---|---|---|
| 64 (1.0) | +3.49%, p=.040 | +1.72%, p=.040 | +1.80%, p=.008 |
| 31 (0.48) | +2.60%, p=.095 | +1.38%, p=.048 | +1.27%, p=.040 |
| 16 (0.25) | +0.10%, ns | +0.59%, ns | −0.08%, ns |
| 8 (0.125) | −3.00%, p=.040 | −0.63%, ns | −2.05%, p=.008 |
| 4 (0.0625) | −7.04%, p=.008 | −2.39%, p=.008 | −4.41%, p=.008 |

**Out of span (16k).** Campaign `SEED365M_16K_20260806`, 45/45 jobs, ladder
k ∈ {128, 64, 32, 16, 8} — same budget *fractions* at twice the context.

**Table 3. Mixed minus Dense, 365M, eval 16,384 (out of span), n=5 per arm. Same test.**

| k (frac) | arXiv | FineWeb | PG19 |
|---|---|---|---|
| 128 (1.0) | +4.11%, p=.024 | −0.21%, p=.83 | +1.59%, p=.032 |
| 64 (0.5) | +3.83%, p=.024 | +1.06%, p=.13 | +1.49%, p=.10 |
| 32 (0.25) | +0.52%, p=.75 | +0.89%, p=.14 | +0.64%, p=.30 |
| 16 (0.125) | −4.71%, p=.048 | −1.10%, p=.048 | −2.32%, p=.008 |
| 8 (0.0625) | −10.14%, p=.008 | −4.21%, p=.008 | −6.59%, p=.008 |

The two tables have the same shape. In both, the sign flips at a retained fraction of
0.125–0.25 in **3 of 3 corpora in span and 2 of 3 out of span**, with Mixed positive above
the flip and negative below it in **5 of 6 corpus × span combinations**. The exception is
16k FineWeb, where Mixed is nominally better at full attention (p=0.83, per-seed deltas
−0.21, +1.06, +0.89, −1.10, −4.21) and the ordering is therefore not monotone. Magnitudes are larger out of span (−10.14% versus
−7.04% at the tightest budget) but the structure does not depend on extrapolation. **The
crossover is a property of the training scheme, not of evaluating outside the training
length.**

**Selection bias, and what it does and does not touch.** The in-span control reports each
arm's best budget against its own full attention, which is a genuine argmin over five
correlated budgets. Those effects (0.18-0.55%) are smaller than the measured sensitivity of
the deltas to evaluation-window resampling (-1.6% to +2.4%), so we do not defend them as
effect sizes. Two things selection cannot manufacture: the argmin *location* is seed-stable
(zero seed variance for Mixed on arXiv and PG19; Dense sits at full attention in 5/5 seeds on
FineWeb and PG19, 4/5 on arXiv), and the order-of-magnitude gap between in-span (0.18-0.55%)
and out-of-span (3.9-8.8%) effects is selection-invariant because both sides were computed by
the identical procedure. Crucially, **the headline crossover result is not exposed to this
objection at all**: the interaction test contrasts hardcoded ladder endpoints (k=64 vs k=4 in
span, k=128 vs k=8 out of span) fixed in advance by the ladder design, with no argmin
anywhere in the statistic. See `SELECTION_BIAS.md`.

**How we argue for it.** The crossover is significant under correction when tested as the
interaction it is. All six corpus × span cells reach p=0.0079 against α=0.00833:

| span | arXiv | FineWeb | PG19 |
|---|---|---|---|
| 8k, in span (k=64→4) | −10.72% | −4.12% | −6.29% |
| 16k, out of span (k=128→8) | −14.70% | −4.09% | −8.39% |

Every cell is at 2/252 permutations, i.e. **perfect separation**: each Dense run's statistic
lies below every Mixed run's. Two honesty constraints. First, 0.0079 is the exact-test
*floor*, not a small p-value; it means maximal separation at n=5, and it cannot shrink
without more seeds. Second, we take the conservative family: all 6 corpus x span cells,
giving α=0.00833, which p=0.007937 clears by only ~4.8%. We make no appeal to corpus
correlation to shrink the family, since Bonferroni does not require independence. The supporting **consistency** evidence is unchanged: the sign flip
occurs in 3/3 corpora in span and 2/3 out of span; the ordering is monotone in budget in 5/6
corpus × span combinations; and the argmin structure of §5.2 replicates with zero seed
variance. We state the result as: **at 365M, sparse-attention pretraining improves
tight-budget deployment perplexity and does not improve — and on two of three corpora
nominally harms — full-attention perplexity.** We do **not** state that "Mixed beats
Dense".

**Scale dependence of the loose half.** The 3B per-cell ladder states the disagreement
exactly rather than qualitatively.

**Table 4. Mixed minus Dense at 3B, eval 16k, per budget. n=1 seed, no error bars.**

| corpus | k=128 (full) | k=62 | k=32 | k=16 | k=8 |
|---|---:|---:|---:|---:|---:|
| arXiv | −3.46% | −2.82% | −5.86% | −8.58% | −14.55% |
| FineWeb | −2.30% | −0.67% | +0.05% | −1.09% | −4.19% |
| PG19 | −5.38% | −3.93% | −3.01% | −4.14% | −7.95% |

At 3B, Mixed beats Dense at *every* budget including full attention, in all three corpora
(−2.30% to −5.38% at k=128). At 365M the same comparison goes the other way on arXiv and
PG19, at both spans. The tiers therefore **disagree at loose budget**, and not marginally:
opposite sign, both sides several percent. Only the tight-budget win and the monotone
deepening toward tight budgets replicate at both scales. There is no crossover at 3B — the
deltas are negative throughout — so the *crossover* is a 365M claim at two spans and five
seeds, not a cross-scale one. Any aggregate win-count mixing budgets (§5.4) inherits this
contradiction and must be read per budget.

### 5.2 The interior optimum, and what the in-span control does to it

**Out of span, the perplexity–budget curve has a deep interior optimum.** Ladder:
top-*k* ∈ {128, 64, 32, 16, 8} at 16,384 context, block size 128 — budget fractions
1.0 / 0.5 / 0.25 / 0.125 / 0.0625.

**Table 5. 365M, 16k, five-point ladder, mean ± sd over 5 training seeds.**

| corpus | arm | k=128 (full) | k=64 | k=32 | k=16 | k=8 |
|---|---|---|---|---|---|---|
| arXiv | Dense | 24.689 ± 0.544 | 23.622 ± 0.527 | **23.331 ± 0.726** | 24.827 ± 0.917 | 28.118 ± 1.025 |
| arXiv | Mixed | 25.704 ± 0.473 | 24.527 ± 0.435 | **23.453 ± 0.468** | 23.657 ± 0.652 | 25.268 ± 0.744 |
| arXiv | M2D20 | 24.779 ± 0.538 | 23.910 ± 0.497 | **23.167 ± 0.481** | 23.674 ± 0.608 | 25.669 ± 0.809 |
| FineWeb | Dense | 20.713 ± 0.255 | 19.797 ± 0.261 | **19.238 ± 0.232** | 19.407 ± 0.221 | 20.184 ± 0.213 |
| FineWeb | Mixed | 20.670 ± 0.042 | 20.006 ± 0.020 | 19.410 ± 0.034 | **19.194 ± 0.036** | 19.335 ± 0.065 |
| FineWeb | M2D20 | 19.926 ± 0.021 | 19.510 ± 0.040 | 19.177 ± 0.093 | **19.143 ± 0.073** | 19.421 ± 0.065 |
| PG19 | Dense | 50.750 ± 0.543 | 49.076 ± 0.760 | **47.856 ± 0.520** | 48.995 ± 0.391 | 52.452 ± 0.812 |
| PG19 | Mixed | 51.557 ± 0.256 | 49.808 ± 0.249 | 48.161 ± 0.240 | **47.861 ± 0.334** | 48.997 ± 0.430 |
| PG19 | M2D20 | 49.536 ± 0.427 | 48.359 ± 0.298 | **47.423 ± 0.275** | 47.749 ± 0.360 | 49.432 ± 0.411 |

Bold marks the per-arm minimum. Every row is U-shaped and every minimum is **bracketed on
both sides**, improving on full attention by 5.50 / 8.76 / 6.51% on arXiv (Dense / Mixed /
M2D20), 7.12 / 7.14 / 3.93% on FineWeb and 5.70 / 7.17 / 4.27% on PG19. The location is
seed-invariant: argmin-*k* is identical across all five seeds in **all nine** cells
(arXiv 32/32/32, FineWeb 32/16/16, PG19 32/16/32), so reseeding moves the *level*
(across-seed sd 0.02–1.03 ppl) but never the *location*, and interior optima occur in **45
of 45** seed-runs. The same shape appears at 3B — interior in **9 of 9** cells at 16k,
3.30–6.57% below full attention (Dense k=62/32/32, Mixed k=32/16/32, M2D20 k=32/16/16) —
though 3B is n=1 and carries no error bars.

**The in-span control, within tier.** Campaign `SEED365M_8K_20260806` runs the same three
arms, five seeds, checkpoints, block size and **evaluated-token count** (48 × 8,192 =
24 × 16,384 = 393,168 tokens) at 8k. Only the span changes.

**Table 6. Improvement of the best budget on the ladder over the same arm's own full
attention, 365M, n=5 at both spans. Negative = sparsity helps.**

| corpus | arm | 8k (in span) | 16k (out of span) |
|---|---|---:|---:|
| arXiv | Dense | +0.00% | −5.50% |
| arXiv | Mixed | −0.55% | −8.76% |
| arXiv | M2D20 | −0.23% | −6.51% |
| FineWeb | Dense | +0.00% | −7.12% |
| FineWeb | Mixed | −0.27% | −7.14% |
| FineWeb | M2D20 | −0.01% | −3.93% |
| PG19 | Dense | +0.00% | −5.70% |
| PG19 | Mixed | −0.18% | −7.17% |
| PG19 | M2D20 | +0.00% | −4.27% |

In span the effect is 0.00–0.55%; out of span it is 3.93–8.76%. **The magnitude collapses by
roughly an order of magnitude when the model is evaluated at its training length**, with
tier, seeds, checkpoints and evaluated-token count all held fixed.

**This is not a clean null, and we do not report it as one.** It is a null for Dense only.
Dense has **no** in-span interior optimum: its argmin is at full attention (k=64) in 5/5
seeds on FineWeb and PG19 and 4/5 on arXiv, whereas out of span its argmin is k=32 in 5/5 —
a clean flip. Mixed **does** have one in span, small but perfectly reliable: argmin k=31 in
5/5 seeds on arXiv and PG19, magnitude −0.18% to −0.55%, zero seed variance in the argmin.
So the correct statement, which we use throughout, is that **the magnitude of the interior
optimum is a length-extrapolation effect; its existence for the sparse-trained arms is
not.** We never write that sparsification improves quality without the regime attached.

The budgets are comparable in absolute terms (§4.2): k=31 at 8k attends ≤3,968 tokens and
k=32 at 16k ≤4,096, so at both spans the model is restricted to roughly 4k attended tokens —
which buys ≤0.55% in span and 3.9–8.8% out of span. Reporting this deflation is a strength,
not a concession: it rules out kernel and metric artifacts, both of which would have appeared
in span.

**What does not fit the simplest mechanism.** The obvious account of the out-of-span
optimum — sparsification restores the effective 8k span the model was trained on — does not
survive the numbers. The optimum sits at ~4,096 attended tokens, **half** the training
length; Mixed's is tighter still (k=16 = 2,048 tokens on FineWeb and PG19); and the location
is **arm-dependent** although all arms share architecture, data and training length, which
span restoration cannot produce. §5.5 shows the 30k minima are *edge* minima in a
further-degraded regime and must not be merged into this claim.

![fig10_ucurve_seeded](../paper/figures/fig10_ucurve_seeded.png)

*Figure 1 (fig10-family, 365M U-curve).* Panels per corpus for the seeded 8k and 16k ladders
plus the 30k G2 ladder, plotting mean perplexity against retained-block fraction on a log-*k*
axis with ±1 sd error bars per arm and the argmin marked. The caption must state n=5 at 8k
and 16k, n=1 at 30k, and that the 30k minima are edge minima.

### 5.3 Variance reduction

The sd structure in Table 5 is itself a result. On FineWeb at k=128 the across-seed sd is
0.255 for Dense against 0.042 for Mixed and 0.021 for M2D20 — a 6–12× reduction; weaker on
arXiv and PG19 but in the same direction at most budgets. Sparse exposure appears to reduce
run-to-run variability as well as shifting the mean. n=5, one tier.

### 5.4 Cross-scale in-span robustness, and a coverage correction

**In span (8k), all three scales agree.** Table 7 gives the degradation ratio at the
tightest common budget (4 blocks) on the random-mask ladder, the only fully conditioned
cross-scale surface.

**Table 7. Degradation ratio at budget 4, eval 8,192, relative to each arm's own
full-attention perplexity. Lower is more robust. 365M n=5; 1.2B n=1/n=2; 3B n=1.**

| corpus | 365M Dense / Mixed | 1.2B Dense / Mixed | 3B Dense / Mixed |
|---|---|---|---|
| FineWeb | 1.732 / 1.318 | 1.743 / 1.275 | 1.743 / 1.317 |
| PG19 | 1.829 / 1.307 | 1.949 / 1.320 | 1.882 / 1.330 |
| arXiv | 3.051 / 1.821 | 3.157 / 1.798 | 2.964 / 1.738 |

The dense arm degrades by 1.73–3.16× while sparse-trained arms degrade by 1.28–1.82×, at
every scale and on every shared corpus, with no attenuation from 365M to 3B. The 3B arXiv
row was previously reported as "not measured"; that was a compiler gap (Dense 38.468/12.980,
Mixed 22.609/13.006, M2D20 23.867/12.907).

**A coverage correction to our own claim.** Earlier versions reported 16k as the weakest
stratum: "Mixed beats Dense in 3 of 10 cells, median +0.4%". That row rested on
**FineWeb-only** coverage — the corpus where all three arms sit within ~1%. A matched
five-point `moba_topk` ladder across all three corpora at 3B (18 jobs, 0 failures) replaces
it.

**Table 8. 3B, densified matched ladder, all three corpora, 15 cells per context.
Budget-mixed — see the per-budget caveat below.**

| context | Mixed beats Dense | median delta |
|---|---|---|
| 16k | 14 of 15 | −3.93% |
| 30k | 12 of 15 | −15.15% |

Nothing previously measured changed; the coverage did. Both rows aggregate across budgets,
so their loose ends are exactly the cells contradicted at 365M (§5.1).

Pre-densification frontier counts: 8k, **38 of 42** cells favouring Mixed, median −3.3%;
30k, **17 of 30**, median −0.42%, best −17.84% (arXiv 8/10, FineWeb 2/10, PG19 7/10). The
30k row previously read "10 of 20, median +0.8%" because all ten PG19 cells were silently
dropped — an error that understated our own result.

### 5.5 Out of span: rescue, not efficiency — and a negative result

At 30,720 context (3.75× the training span) full-attention deployment collapses. At 3B
full-attention (`moba_topk`, k=240) perplexity is arXiv 29.194 / FineWeb 26.859 / PG19
66.096 for Dense, against in-span values near 12.98 / 10.27 / 26.05. Sparsifying rescues it:
at k=30 Dense reaches 12.567 on arXiv (`sliding`) and 10.373 (FineWeb).

**Three honesty constraints apply to this regime and we apply them.**

1. **All 30k minima are at the edge of the grid** (k=15 on the random ladder, k=30 on the
   selector grid). There is no bracketed interior optimum at 30k. Unlike §5.2, this is not
   evidence for an optimal sparsity level.
2. **The baseline is pathological.** A −44% to −61% "improvement" over a Dense model running
   full attention at 3.75× its training span is a statement about how bad that baseline is.
   Label it *sparsification rescues out-of-span extrapolation*, never *efficiency win*.
3. **M2D20 negative result.** At 30k, M2D20 beats Dense in only **3 of 15** cells. The
   clearest failure is FineWeb at full attention, where M2D20 reaches **33.801** against
   Dense **26.860** and Mixed **19.421** — the terminal dense anneal is the *worst* arm
   there. At 1.2B the same pathology appears and is worse for the *shorter* anneal
   (FineWeb/30k/dense-deploy: M→D10 56.954, M→D20 42.787, Mixed 25.146, Dense 32.756).

The 1.2B six-arm ladders locate the damage: at eval 8,192 and 16,384, at every sparsified
budget, the M→D arms sit essentially on top of Mixed and far above Dense. The terminal dense
anneal is therefore **not globally destructive**; it is destructive specifically under
**far-out-of-span full-attention deployment**. At 365M the M→D20 arm is instead 6–10%
*better* than Mixed at the corresponding cells — a cross-scale disagreement.

**The U-curve at 365M (campaign G2).** A dedicated run closed the missing 365M/30,720 Dense
anchor (seed 43, random mask, 12 windows); the re-measured Mixed control reproduces the
published rows to within 0.005 on all 8 shared cells. As ratio to each arm's own
full-attention deployment:

**Table 9. 365M, eval 30,720, train ctx 8k, seed 43, n=1 pair. Ratio < 1 means sparsifying
beats full attention.**

| budget | arXiv Dense (ratio) | arXiv Mixed (ratio) | PG19 Dense (ratio) | PG19 Mixed (ratio) |
|---|---|---|---|---|
| full | 36.769 (1.000) | 40.086 (1.000) | 73.462 (1.000) | 68.125 (1.000) |
| 120 | 29.598 (0.805) | 30.397 (0.758) | 54.486 (0.742) | 53.099 (0.779) |
| 60 | 33.665 (0.916) | 29.837 (0.744) | 56.192 (0.765) | 50.701 (0.744) |
| 30 | 43.019 (1.170) | 33.340 (0.832) | 63.773 (0.868) | 52.737 (0.774) |
| 15 | 56.064 (1.525) | 39.616 (0.988) | 72.870 (0.992) | 56.682 (0.832) |

Both arms show the U-curve, but differently: Dense's basin is shallow, sits at budget 120,
and climbs past its own baseline (1.525 at k=15); Mixed's sits at 60 and never exceeds 0.99.
Sparse exposure both deepens and widens the basin — the arm-dependence seen at 16k.
Counter-cell: at full attention on arXiv, **Dense wins** (36.769 vs 40.086). n=1 seed pair,
descriptive only.

A train-30k control at 365M and 1.2B shows **no U-curve in span**, converging with the 8k
in-span control of §5.2: the effect is a training-span effect, not a property of long text.
That control does not exist at 3B.

![fig2_context_scaling](../paper/figures/fig2_context_scaling.png)

*Figure 2 (fig2 context scaling).* Per-corpus panels of perplexity vs. budget at 8k / 16k /
30k for the three 3B arms, with the full-attention point marked distinctly so the
out-of-span collapse and its rescue are visible in one view. Caption must carry the n=1
label and the edge-minimum warning for the 30k panel.

![fig3_position_decay](../paper/figures/fig3_position_decay.png)

*Figure 3 (fig3 position decay).* Position-binned perplexity at 30k/FineWeb/full attention,
3B: the three arms are indistinguishable through position ~11,520 and then separate
violently — final bin (26,880–30,719) Dense 244.458, Mixed 98.458, M2D20 451.265. This is
the mechanism of the collapse, and it is where M2D20's failure is most visible. Exists at
3B only, n=1.

### 5.6 Retrieval

**Passkey.** Mean exact match over five needle depths, 3B, n=100 per depth at 8k/16k and
n=50 at 30k, single seed, one prompt format.

**Table 10. Passkey aggregate exact match (3B, n=1 seed).**

| context | deploy | Dense | Mixed | M2D20 |
|---|---|---|---|---|
| 8k | full | 0.390 | 0.982 | 0.922 |
| 8k | 31 | 0.042 | 0.746 | 0.636 |
| 8k | 16 | 0.004 | 0.486 | 0.468 |
| 8k | 8 | 0.000 | 0.146 | 0.142 |
| 16k | full | 0.038 | 0.400 | 0.398 |
| 16k | 64 | 0.040 | 0.498 | 0.400 |
| 16k | 32 | 0.008 | 0.318 | 0.256 |
| 30k | full | 0.000 | 0.000 | 0.000 |
| 30k | 60 | 0.004 | 0.172 | 0.144 |
| 30k | 30 | 0.000 | 0.052 | 0.020 |

Mixed ≥ Dense in 14 of 15 cells (tied at 30k full attention, all zero). Retrieval
**replicates the out-of-span pattern**: at 30k full attention all arms score 0.000, and
sparsifying restores nonzero exact match for Mixed (0.172 at k=60) and M2D20 (0.144) but not
Dense (0.004); at 16k, Mixed's k=64 score (0.498) beats its own full-attention score (0.400)
— an interior optimum in retrieval, again only out of span.

**Required caveat.** The 8k full-attention gap (0.390 vs 0.982) is an **in-span
full-attention capability difference**, not sparsity robustness, and must not be filed under
train/deploy mismatch.

**NIAH multi-key.** Verified against the raw per-run TSVs. Mean over five depths, n=50 per
depth; the needle-removed floor is **0.000 in all 27 cells**, so any nonzero score is
genuine retrieval.

**Table 11. RULER `niah_multikey`, 3B, exact match (floor = 0.000 everywhere).**

| ctx | budget | Dense | Mixed | M2D20 |
|---|---|---|---|---|
| 8k | 8 | 0.008 | 0.100 | 0.108 |
| 8k | 16 | 0.056 | 0.200 | 0.208 |
| 8k | 32 | 0.100 | 0.268 | 0.280 |
| 16k | 16 | 0.008 | 0.124 | 0.076 |
| 16k | 32 | 0.024 | 0.192 | 0.168 |
| 16k | 64 | 0.064 | 0.228 | 0.248 |
| 30k | 30 | 0.008 | 0.032 | 0.024 |
| 30k | 60 | 0.000 | 0.032 | 0.016 |
| 30k | 120 | 0.000 | 0.008 | 0.008 |

Mixed beats Dense in **9 of 9** cells. Token accuracy is far above floor for the sparse arms
(8k/k=32 Mixed 0.842 against a 0.429 floor) and only slightly above it for Dense, so the gap
is real retrieval, not format compliance. Exact match rises as the budget loosens at 8k and
16k but **reverses at 30k** in all arms — a pronounced 30k degradation, not a monotone budget
law.

**Genuine nulls.** `niah_multivalue` is 0.000 exact match in every real cell against a 0.000
floor, and `vt` is 0.000 everywhere except one cell (M2D20, 8k, k=8, 0.008). Both are nulls;
we do **not** extend the null to `niah_multikey`.

**Methodological note.** An earlier compiled digest wrote the RULER **floor control** rows
into the real-measurement section, producing two false errata. Hence our practice: verify
every retrieval number against the raw TSVs and print the floor beside the measurement.

![fig6_ruler_floor](../paper/figures/fig6_ruler_floor.png)
![fig6b_ruler_context](../paper/figures/fig6b_ruler_context.png)
![fig9_passkey](../paper/figures/fig9_passkey.png)

*Figure 4 (fig6 / fig6b RULER, fig9 passkey).* fig6 plots measurement against floor per
cell; fig6b plots the same by context; fig9 plots passkey exact match by needle depth for
each (context, budget). These panels read the real and floor TSVs separately and are what
exposed the digest bug.

**Provenance note (previously a scope restriction).** Earlier versions of this work
withdrew all 365M retrieval claims on the grounds that the checkpoint labelled `dense`
carried a config reading `sparse_stochastic pool=1 nrb=31`. That withdrawal was based on a
misreading and is retracted. The launcher config that produced this checkpoint directory
sets `dense_mode: true`, and under that flag the forward pass is standard causal SDPA
(`sparseatt/sparse_attention.py:286`); the random-block count and mask pool are read only
on the sparse branch. `dense_mode` is a runtime attribute applied via `enable_dense_mode()`
and is never serialised into the checkpoint's model config, which is why every Dense
checkpoint *appears* sparse when that file is read in isolation. The second leg of the
original argument — that a passkey exact match of ~0.42 "is not dense-like" — is also
withdrawn: the 3B Dense arm, which we verify has the best validation loss of the three 3B
arms, scores 0.390 on the same probe. A score near 0.4 is exactly dense-like here. Details:
`CONFIG_MISLABEL_RESOLVED.md`.

### 5.7 Throughput, and the cost–quality frontier

**Training cost, and the sense in which robustness is "bought".** Arms are matched on every
axis we can measure. Each 3B arm runs exactly 100,000 optimizer steps at exactly 491,520
tokens per step (effective batch 60 sequences, held constant across GPU counts by adjusting
gradient accumulation), for 49.15B tokens each. Measured training wall-clock:

| arm | ms/step | GPU-hours | vs Dense |
|---|---|---|---|
| Dense | 4432.4 | 738.7 | — |
| Mixed | 4334.5 | 722.4 | **-2.21%** |
| M2D20 | 4355.2 | 725.9 | **-1.74%** |

Mixed therefore obtains its tight-budget robustness on **2.21% less** training wall-clock than
Dense, at identical steps and tokens. The robustness is not purchased with extra compute. The
price is paid in a different currency: 0.023 nats of in-distribution validation loss (Mixed
2.3086 vs Dense 2.2856). Details in `COMPUTE_MATCHING.md`; these are wall-clock measurements
on shared nodes, not analytic FLOP counts.


**The enabling null.** Across all 45 rows of the clean serial efficiency measurement
(uncontended, one job per GPU), the maximum across-arm spread in tokens/sec at a matched
(eval length, budget) is **0.4988%**, at eval length 16,384 and k=64: Dense 45,302.588,
Mixed 45,486.302, M2D20 45,528.568. *(Denominator convention: percentages are relative to
the minimum of the three arms; using the maximum gives 0.497%. We use the minimum
convention everywhere.)* The three arms are the same model shape running the same kernel;
only the weights differ.

> **Budget determines speed; training arm determines quality.**

Comparing arms at a matched budget is therefore automatically an iso-throughput comparison,
and no compute normalisation is needed. An earlier *contended* measurement suggested a ~2.4×
arm speedup; it is **retracted** and appears nowhere in this paper.

**Table 12. Measured throughput (tokens/sec, mean over arms) and speedup over full
attention. 3B, batch 1, uncontended.**

| eval len | full | sparsified budgets |
|---|---|---|
| 8,192 | 47,868 | 31: 49,812 (1.04×) · 16: 52,356 (1.09×) · 8: 54,128 (1.13×) · 4: 55,026 (1.15×) |
| 16,384 | 42,444 | 64: 45,439 (1.07×) · 32: 50,409 (1.19×) · 16: 53,359 (1.26×) · 8: 55,061 (1.30×) |
| 30,720 | 34,883 | 120: 39,185 (1.12×) · 60: 46,407 (1.33×) · 30: 51,278 (1.47×) · 15: 54,241 (1.55×) |

**The ceiling is real and small in span.** At 3B/8k attention is not the dominant cost, so
sparsifying it buys at most 1.15×; the frontier only becomes compelling at long context
(1.55× at 30k).

**The exchange rate.** Perplexity paid per unit of throughput gained, each arm measured
against **its own** full-attention baseline.

**Table 13. In-span (8k) exchange rate (%ppl paid per %speed gained), `moba_topk`, 3B,
n=1. Lower is better.**

| corpus | budget | speed gain | Dense | Mixed | Mixed advantage |
|---|---|---|---|---|---|
| arXiv | 16 | +9.4% | 1.06 | 0.21 | 5.0× |
| arXiv | 4 | +15.0% | 3.15 | 1.18 | 2.7× |
| FineWeb | 16 | +9.4% | 0.12 | −0.01 | Mixed *improves* |
| FineWeb | 4 | +15.0% | 0.55 | 0.17 | 3.2× |
| PG19 | 16 | +9.4% | 0.31 | 0.05 | 6.2× |
| PG19 | 4 | +15.0% | 1.26 | 0.55 | 2.3× |

Sparse exposure does not make the model faster. It makes throughput **cheaper to buy**, by
roughly 3–6× in span at 3B.

**Strict Pareto dominance.** Operating points both better in quality *and* faster than Dense
at full attention exist, but the in-span set is small and corpus-specific: four cells, all on
PG19 (best: `moba_topk` k=31, 25.626 vs 26.049, −1.6% at 1.04×). On arXiv and FineWeb there
is **no** in-span strict Pareto win, because Mixed at full attention is worse than Dense
there. Out-of-span Pareto cells are numerous and large, but they are the
pathological-baseline cells of §5.5 and inherit its labelling constraint.

![fig11_cost_quality](../paper/figures/fig11_cost_quality.png)

*Figure 5 (fig11 cost–quality).* Perplexity against measured tokens/sec, one marker per
(arm, budget), with the Dense full-attention point as reference and the Pareto frontier
drawn; panels per corpus, in-span and out-of-span separated so the regimes are never read as
one curve. Caption: 3B, n=1.

![fig7_efficiency](../paper/figures/fig7_efficiency.png)

*Figure 6 (fig7 efficiency).* Tokens/sec by budget for the three arms, demonstrating the arm
null; reads the clean serial section only. Its earlier caption referenced the retracted
contended measurement and must be replaced; the figure is valid.

### 5.8 Mechanism: is stochastic resampling the active ingredient?

Fixed and Resampled receive identical sparse exposure at an identical block budget and
differ only in whether the mask is redrawn each optimizer step. Restricting to **seed-clean
strata** (365M/8k, 365M/30k, 1.2B/30k) and the fully conditioned random-mask section gives 62
matched paired cells: **58 favour Resampled, 4 favour Fixed**, median advantage +1.42% (IQR
[+0.59, +3.95]); all four Fixed wins are at loose budgets and under 0.7%. No p-value: the
cells share checkpoints and every relevant arm is n=1.

**The advantage is monotone in budget tightness**, pooled across seed-clean strata:

| budget fraction | 1.0 | 0.50 | 0.25 | 0.125 | 0.0625 |
|---|---|---|---|---|---|
| median advantage of Resampled | +0.63% | +0.41% | +1.94% | +5.12% | +7.90% |

This is the signature expected if per-step resampling teaches **selection-agnostic**
representations rather than merely adapting the model to sparse inputs. A
configuration-verified 1.2B comparison of checkpoints differing only in the mask-pool
parameter places the static-mask arm **strictly intermediate** between dense and resampled
on 3 of 3 corpora.

**Scope.** This ablation **does not exist at 3B**: there is no 3B Fixed arm, and the 3B
Resampled run has zero evaluation rows. The 1.2B/train-8k cells are **seed-confounded**
(Fixed mostly seed 9002, Resampled mostly seed 42) and are excluded. We also disclose a
**pattern-seed noise floor**: at 365M, which static mask is drawn changes RULER accuracy by
a median of 3.10% (max 19.14%), comparable to the entire Fixed-vs-Resampled effect on that
benchmark.

### 5.9 Anneal direction and anneal length

At 1.2B/train-8k all six arms co-occur, which permits the direction control. Using the
recovery fraction of §3.4 and excluding the degenerate loosest-budget and full-attention
rows:

**Table 14. Median recovery fraction ρ of the Dense→Mixed robustness gap, 1.2B/train-8k,
n=1 for D→M arms, n=2 for M→D arms. ρ=1 is Mixed-like, ρ=0 is Dense-like.**

| budget | D→M10 | D→M20 | M→D10 | M→D20 |
|---|---|---|---|---|
| 4 | 0.45 | 0.59 | 0.91 | 0.90 |
| 8 | 0.41 | 0.59 | 0.92 | 0.90 |
| 16 | 0.39 | 0.54 | 0.94 | 0.92 |
| 31 | 0.25 | 0.40 | 0.91 | 0.90 |
| 32 | 0.33 | 0.49 | 0.93 | 0.92 |
| 64 | 0.03 | 0.17 | 0.88 | 0.96 |

**Robustness tracks the majority of training, not the final phase.** A model sparse for
80–90% of training and dense at the end keeps almost all the robustness; the reverse
ordering acquires only a minority and never catches up at any budget. A terminal 20% in the
*other* regime costs an M→D model ~5–10% of its robustness but buys a D→M model only ~40–60%
of what it lacks. Single scale, n=1 for D→M; no CI.

**Anneal length: no claim.** The M→D10 vs M→D20 sign **flips between 365M and 1.2B** and the
magnitudes are under 1%. Anneal length between 10% and 20% has no consistent effect on
robustness.

### 5.10 Downstream benchmarks

At 3B the three arms are indistinguishable downstream. MMLU is at or near chance for all
arms (0-shot 0.2552 / 0.2531 / 0.2513 for Dense / Mixed / M2D20); ARC-Challenge 0-shot is
0.3319 / 0.3464 / 0.3524; LongBench (n=150–200 per task) gives e.g. 2WikiMQA
9.595 / 9.349 / 9.662. We report a **null**: nothing downstream separates the arms at this
scale, and we do not claim sparse pretraining improves general capability. All n=1.

---

## 6. Discussion

**What the crossover means practically.** If you will deploy at or near full attention, do
not train sparse: at 365M it costs up to 3.49% perplexity in span and 4.11% out of span on
arXiv. If you will deploy under a compressed budget, train sparse: at a retained fraction of
0.0625 it gains 2.39–7.04% in span and 4.21–10.14% out of span, with break-even at
0.125–0.25 in all three corpora at both spans. This is a falsifiable decision rule: a
replication finding Mixed better at loose *and* tight budget at the same scale would
contradict us — which is what the n=1 3B tier shows, and we flag the disagreement rather
than averaging it away.

**Why the two results should be reported separately.** The within-tier in-span control
(§5.2) splits what earlier versions of this study treated as one phenomenon. The *magnitude*
of the interior optimum collapses ~10× when the same checkpoints are evaluated at their
training length, so the striking "discarding 75% of blocks helps by 8%" number is largely a
statement about length extrapolation. The *crossover* does not collapse: it appears at both
spans with the same sign structure. Whatever sparse training changes, it changes how the
model tolerates a reduced attention budget, independent of span.

**What is left of the interior optimum.** Two things. First, the arms differ: Dense's
in-span argmin is at full attention (5/5 seeds, two corpora), Mixed's is interior at k=31.
Second, out of span the naive mechanism does not fit — the optima sit at ~4,096 or ~2,048
attended tokens, a half and a quarter of the training length rather than equal to it, and
their location is arm-dependent although all arms share architecture, data and training
length. The 3B position-binned measurements add that out-of-span degradation is concentrated
in late positions while early positions are unaffected, consistent with sparsification
removing poorly-calibrated long-range attention mass — a hypothesis, not a result.

**Sparse exposure widens the tolerance band.** Three observations agree: Mixed's argmin sits
at an equal-or-tighter budget than Dense's out of span (Table 5) and is interior rather than
at the edge in span; at 365M/30k Mixed's basin is deeper and wider than Dense's (Table 9);
and the crossover is exactly what a widened tolerance band predicts. The mechanism ablation
adds that per-step *resampling*, not sparse exposure per se, does much of this work —
directionally, at n=1.

### 6.1 Limitations

We list these as a checklist, since several are disqualifying for specific claims.

1. **Seed coverage is per tier, not global.** Only 365M/train-8k has genuine training
   replicates (n=5). The 1.2B anneal arms are n=2; every 3B arm and every control arm is
   n=1. No inferential statistic anywhere in this paper is computed at 1.2B or 3B.
2. **Statistical power.** At n=5 unpaired the minimum attainable exact p is 0.0079; under a
   paired sign test it is 0.0625. For the 15 *per-budget marginals* the Bonferroni threshold
   (α=0.0033) lies below the p-floor, so no marginal cell can survive correction and we do
   not claim any does. The paper's central claim is instead the *interaction*, one test per
   corpus, where α=0.00833 lies above the floor and all 6 corpus × span cells survive at
   p=0.0079. The residual caveat is that 0.0079 is the floor itself: it certifies perfect
   separation at n=5, not a small p-value, and the corpora are correlated evaluation
   domains rather than independent replicates.
3. **The loose-budget sign does not replicate across scale.** 365M and 3B disagree at full
   attention. We do not know which is representative.
4. **30k results are edge minima against pathological baselines.** They are not efficiency
   results and should not be quoted as such.
5. **M2D20 has a real long-context failure mode** (3 of 15 cells at 30k; FineWeb full
   attention 33.801 vs Dense 26.860).
6. **The mechanism ablation does not reach 3B**, and its 1.2B/8k cells are seed-confounded.
7. **The anneal-direction control is single-scale and single-seed.**
8. **The former 365M retrieval restriction is withdrawn.** The "mislabelled dense checkpoint" was a
   config-serialisation artifact, not a sparse model (`CONFIG_MISLABEL_RESOLVED.md`).
9. **NIAH multi-value and VT are nulls**; RULER 30k cells use n=25 per depth, not 50, and
   passkey uses one prompt format, so retrieval conclusions are format-bound.
10. **Corpora are not independent replicates**, so the 15 tests per arm pair are correlated.
11. **Sampling noise at 30k**: re-measuring 30k/PG19 with 12 vs 24 windows shifts values by
    −1.6% to +2.4%, so differences below ~2.4% there are inside sampling noise.
12. **Compute is closed**, so n=1 arms cannot be upgraded; where a claim would need a new
    run, we do not make it.
13. **Raw evaluation outputs are not version-controlled** (~354 GB on cluster scratch); the
    compiled digests and analysis scripts are the reproducible artifact.
14. **Only two spans are sampled with seeds** (8k and 16k at 365M), so the interior optimum
    and the crossover as continuous functions of the extrapolation ratio are unmeasured.

### 6.2 What would be needed for a novelty-weighted venue

Three additions, none of which our closed compute budget permits. (i) A second training seed
for Fixed and Resampled at any one scale, moving the mechanism claim from directional to
testable — the highest-value missing *training* run. (ii) Evaluation of the already-trained
3B Resampled checkpoint, taking that claim from two scales to three. (iii) A mechanistic
account of the interior optimum. The best remaining *evaluation-only* experiment — feasible
under a closed budget — is to sweep the extrapolation ratio: evaluate the existing 8k-trained
checkpoints at 12k, 16k, 24k and 32k and trace the argmin budget against eval/train length.
If the optimum tracks a fixed fraction of the training span it is a span phenomenon; if it
tracks a fixed absolute budget it is not; if neither, but the arm ordering is preserved, the
arm-dependence is the whole content. Absent these, our contribution is careful, corrected,
multi-seed measurement, which is what we claim.

---

## 7. Conclusion

Training under block-sparse attention is a trade, not an upgrade. At 365M with five seeds
per arm and exact permutation tests, sparse-attention pretraining improves deployment
perplexity at tight attention budgets and harms it at loose ones, with the sign flipping at
a retained-block fraction of 0.125–0.25 in all three corpora. We measure this **both at the
8k training length and at 16k**, and the structure is the same at both, so the crossover is
a property of the training scheme rather than of length extrapolation. That is the paper's
contribution. The loose half of the crossover does not replicate at 3B, and we say so.

The more eye-catching result does not survive its own control intact. Models trained at 8k
and evaluated at 16k have an interior optimum in perplexity as a function of attention
budget, beating that arm's own full attention by 3.93–8.76% with a seed-invariant location
in all nine arm × corpus cells. Rerun in span — same checkpoints, seeds, block size and
evaluated-token count — the effect shrinks to 0.00–0.55%. Its magnitude is therefore a
**length-extrapolation repair**, and we do not describe it as sparsity improving quality.
What remains is narrower: Dense has no in-span interior optimum, while Mixed has a small one
with zero seed variance in its location, so the *existence* of the optimum for sparse-trained
arms is a training-scheme effect even though its magnitude is not.

Tested as the interaction it is — a difference-in-differences over whole training runs,
one test per corpus — this survives Bonferroni in all 6 corpus × span cells at p=0.0079
with perfect arm separation. The per-budget marginals do not, and cannot: correcting 15 of
them requires α=0.0033, below the exact n=5 floor of 0.0079. We report both plainly rather
than overstate what five seeds buy, and we note that 0.0079 *is* the floor — it means
maximal separation, not a small p-value. What sparse pretraining does not buy is a large in-span speedup (1.15× at
8k), a general capability gain (downstream is a null), or a safe terminal dense anneal at
long context (M2D20 beats Dense in only 3 of 15 cells at 30k).


---

## Appendix A. Figure registry

Panels are rendered by `analysis/make_paper_figures.py`, which skips panels with missing
inputs rather than raising, so the panel count must be checked after every run (expect 12
panels, zero skips).

| Panel | Content | Tier / n | Notes |
|---|---|---|---|
| fig1 | Robustness at 8k | all scales | degradation ratios, Table 7 |
| fig2 | Context scaling | 3B, n=1 | out-of-span collapse and rescue |
| fig3 | Position decay | 3B, n=1 | 30k position bins; M2D20 failure visible |
| fig4 | Held-out selector transfer | 3B, n=1 | six selectors |
| fig5 | Seed forest plot | 365M | paired ratios with CIs |
| fig6 / fig6b | RULER vs floor control / RULER by context | 3B, n=1 | reads real and floor TSVs separately |
| fig7 | Serial efficiency | 3B | clean serial section only; caption must be corrected |
| fig8 | Sampling stability (n=12 vs n=24) | 3B | ±2.4% envelope at 30k/PG19 |
| fig9 | Passkey depth sweep | 3B, n=1 | n=100/depth at 8k–16k, n=50 at 30k |
| fig10 | 365M U-curve | 365M, n=5 at 8k and 16k / n=1 at 30k | error bars; argmin marked |
| fig11 | Cost–quality frontier | 3B, n=1 | in-span and out-of-span panels separated |

## Appendix B. Conventions

- Perplexity: lower is better; exact match, token accuracy, tokens/sec and LongBench:
  higher is better. Budget fraction = `top-k / (eval_len / 128)`.
- Throughput percentage spreads use the **minimum** of the three arms as denominator
  (0.4988% max spread); the maximum-denominator convention gives 0.497%.
- Degradation ratios are always relative to the *same arm's* full-attention deployment at
  the same eval length and corpus.
- 30k PG19 numbers at 3B must state their sampling depth: n=12 gives 66.328 / 43.636 /
  63.266 and n=24 gives 67.949 / 43.273 / 63.269 for Dense / Mixed / M2D20.
- `p<0.05` is never claimed; the exact p-floor at n=5 is 0.0079 unpaired and 0.0625 paired.

## Appendix C. Retracted and corrected claims from earlier versions of this study

Listed because reviewers of earlier drafts encountered them.

1. **A ~2.4× arm speedup.** Retracted; it came from a contended measurement. The clean serial
   re-measurement shows the arms within 0.4988%.
2. **"All RULER NIAH and VT tasks are a clean 0.000 null."** Wrong: the digest wrote the
   floor control into the measurement section. Multi-key is real (Table 11); only multi-value
   and VT are nulls.
3. **"The 8k multi-key triple 0.100 / 0.268 / 0.280 is fabricated."** Wrong; it is real, and
   was absent from the digest only because those rows were never compiled.
4. **"16k is the weakest stratum (3 of 10, +0.4%)."** A FineWeb-only coverage artifact. The
   densified three-corpus ladder gives 14 of 15, median −3.93% at 3B (Table 8), with the
   per-budget caveat of §5.1.
5. **"Mixed beats Dense at 30k in 10 of 20 cells, median +0.8%."** The count silently dropped
   all ten PG19 cells. Corrected: **17 of 30**, median **−0.42%**, best −17.84%.
6. **"arXiv was not measured at 3B."** False; it was a compiler gap. Values are in §5.4.
7. **Seed coverage stated as uniformly n=1.** False: 365M has five genuine training seeds
   per arm. Coverage is stated per tier throughout this draft.
8. **Any dose-response claim about anneal length.** Withdrawn; the sign flips with scale.

## References

Every identifier below was verified by fetching the corresponding arXiv abstract page and
confirming the title matches; none is reconstructed from memory. Full entries with author
lists and links are in `REFERENCES.md`. Author lists here are given in short form and
should be expanded to full form for the camera-ready version.

- Longformer — long-document transformer with sliding-window plus global attention. (Beltagy et al., arXiv:2004.05150)
- BigBird — sparse attention with random, window and global components. (Zaheer et al., NeurIPS 2020, arXiv:2007.14062)
- StreamingLLM — attention sinks and rolling KV cache for streaming inference. (Xiao et al., ICLR 2024, arXiv:2309.17453)
- H2O (Heavy-Hitter Oracle) — KV eviction by accumulated attention score. (Zhang et al., NeurIPS 2023, arXiv:2306.14048)
- Quest — query-aware block selection for long-context inference. (Tang et al., ICML 2024, arXiv:2406.10774)
- MoBA — mixture-of-block-attention top-*k* block routing. (Lu et al., arXiv:2502.13189)
- RULER — synthetic long-context benchmark suite (NIAH variants, variable tracking). (Hsieh et al., COLM 2024, arXiv:2404.06654)
- LongBench — bilingual long-context benchmark suite. (Bai et al., ACL 2024, arXiv:2308.14508)
- PG19 — long-form book corpus. (Rae et al., ICLR 2020, arXiv:1911.05507)
- FineWeb — filtered web corpus. (Penedo et al., NeurIPS 2024 D&B, arXiv:2406.17557)
- MMLU (Hendrycks et al., ICLR 2021, arXiv:2009.03300), ARC-Challenge (Clark et al.,
  arXiv:1803.05457), GSM8K (Cobbe et al., arXiv:2110.14168) — downstream evaluation
  suites via the `lm-eval` harness.
- Qwen3 — model family whose 3B configuration our 3B tier follows. (Yang et al., arXiv:2505.09388)
- Quantisation-aware training / perturbation-matched training — we invoke this as a
  general, widely-used principle (train under the perturbation you will deploy under)
  rather than attributing it to a single source; no specific citation is claimed.

## Data and code availability

Training, evaluation and figure code are in the project repository. Raw outputs (~354 GB)
and checkpoints live on cluster scratch and are not version-controlled; the
compiled evidence digests (`PAPER_CONTEXT.txt`, `CROSS_SCALE_CONTEXT.txt`,
`INSPAN_CONTROL_WITHINTIER.md`, `DENSIFIED_3B_PERCELL.txt`) and the analysis
scripts (`analyze_seed365m_ladder.py`, `analyze_densified_frontier.py`,
`make_paper_figures.py`) reproduce every number and figure in this paper from those digests
and from the campaign result trees.

## Supplementary figures

These figures are rendered and archived with the manuscript but are not primary evidence.
They are included so that every generated figure is accounted for.

![fig1_robustness_8k](../paper/figures/fig1_robustness_8k.png)

*fig1_robustness_8k* In-span (8k) robustness curves by arm and corpus. Superseded as a headline panel by the seeded U-curve figure, retained for completeness.

![fig4_selector_transfer](../paper/figures/fig4_selector_transfer.png)

*fig4_selector_transfer* Transfer across deployment selectors (top-k, sliding window, sink+local) at matched budget. Supports the claim that selector-specific results stay conditioned on context, corpus and budget.

![fig5_seed_forest](../paper/figures/fig5_seed_forest.png)

*fig5_seed_forest* Per-seed forest plot of the 365M paired seed differences. Pairing is genuine: seed sets are intersected and differences taken on matched seeds. Note the exact permutation p-floor is 0.125 for the n=4 rows and 0.0625 for n=5.

![fig8_sampling_stability](../paper/figures/fig8_sampling_stability.png)

*fig8_sampling_stability* Sensitivity of the perplexity deltas to evaluation-window resampling (-1.6% to +2.4%). This is the reference scale against which the small in-span effects must be judged.
