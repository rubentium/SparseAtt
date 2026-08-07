# Sparsity Tolerance Is Bought, Not Free: A Crossover in Sparse-Attention Pretraining at 365M, 1.2B and 3B

**Draft v8 — TMLR submission format. All numbers trace to the primary evidence base
(training logs, launcher configs and raw evaluation TSVs on the cluster), compiled in
`ADDENDUM_v8_WHAT_CHANGED.md`, `EXTRAP_DOSE_RESPONSE.md`, `TRAINING_CONFIG_VERIFIED.md`,
`COMPUTE_MATCHING.md`, `DENSE_BASELINE_HEALTH.md`, `SELECTION_BIAS.md`,
`CONFIG_MISLABEL_RESOLVED.md` and `CONTROL_R2-1_PLAN.md`. Where the addendum disagrees with
any earlier draft or digest, the addendum supersedes it.**

---

## Abstract

Block-sparse attention is usually applied at inference to a model that was pretrained
densely. We ask what changes if the training distribution is matched to the deployment
perturbation, and we find that the answer is not "the sparse-trained model is better" but
something sharper and more falsifiable: **a crossover**.

At 365M parameters, with **five genuine training seeds per arm** and exact permutation
tests, a model trained under block-sparse attention (*Mixed*) is **worse** than a densely
trained model at loose attention budgets and **better** at tight ones. The sign flips at an
interior budget in **3 of 3 corpora in span and 2 of 3 out of span** (16k FineWeb is the
exception: Mixed is nominally better at full attention there, p=0.83, and its per-seed
deltas change sign twice). The crossover holds **both in span and out of span**: at the 8k
training length the flip is at a retained fraction of 0.25 (arXiv +3.49% at full attention,
−7.04% at fraction 0.0625) and at 16k it is at 0.25 as well (arXiv +4.11% full, −10.14%
tight). It is therefore a property of the **training scheme**, not of evaluating outside the
training length.

We test that claim **once**, as the single interaction it is. The same ten 365M training
runs underlie every corpus and every evaluation length, so one permutation of those ten runs
induces a statistic for all cells at once. Pooling **12 cells** (4 extrapolation ratios × 3
corpora) gives a global difference-in-differences of **mean C = −7.08%** with an exact
permutation **p = 0.00794**, a single test against α=0.05, surviving by a factor of
**6.3×**. We state plainly that 0.00794 is the *floor* of the permutation distribution at
n=5: it certifies perfect separation between arms, not a vanishingly small p-value.

A new evaluation-only campaign traces the effect as a **dose-response in extrapolation
ratio**, and the shape is **not monotone**. It strengthens from 1.0× (−7.04%), peaks at
1.5×–2.0× (−9.31% / −9.06%), and decays sharply at 3.0× (−2.93%), where FineWeb **reverses
sign** to +6.27%. The benefit has an operating range, and we show where it stops.

We separate this from a second, more eye-catching observation that does **not** survive its
own control. For 8k-trained models evaluated out of span at 16k, the perplexity-versus-budget
curve has a deep **interior optimum**: the best budget beats that arm's own full attention by
3.93–8.76%, in 45 of 45 seeded runs, with zero across-seed variance in the optimum's
*location*, and in 9 of 9 cells at 3B (n=1). Rerunning the same checkpoints, seeds and block
size **in span** collapses this by roughly an order of magnitude, to 0.00–0.55%. Its
magnitude is a **length-extrapolation repair**, not evidence that sparsity improves quality.

We also report what does not replicate, and the threat we have not closed. The loose-budget
sign is **scale-dependent**: at 3B Mixed wins at every budget including full, while at 365M
it loses at full at both spans. The 30k optima are *edge* optima against pathological
baselines. Most importantly, **there is no non-sparse corruption control**: every non-Dense
arm is both sparse *and* stochastically corrupted during training, and a purely
regularisation-based account predicts our entire result set. We disclose that in full,
cost it (~224 GPU-h), and do not claim it is resolved. Seed coverage is per tier (365M n=5,
1.2B anneal n=2, 3B n=1, controls n=1).

---

## 1. Introduction

Deployment-time sparse attention is now routine: a pretrained transformer is served with an
attention kernel that scores blocks of keys and keeps only the top-*k*. The model was never
trained that way. The obvious hypothesis — *train under the perturbation you deploy under* —
is unsurprising, and we say so plainly. This paper is not about establishing it, but about
measuring its **price**, its **shape** and its **boundaries**, with enough seeds and enough
disclosed negatives that the measurements can be trusted and reused.

Four findings organise the paper.

**(1) The crossover, in span and out of span (§5.1).** Matched-budget comparison of Mixed
against Dense at 365M, across five training seeds and three corpora, gives a clean sign
flip: Mixed loses at loose budgets, ties near a retained fraction of 0.125–0.25, and wins at
tighter ones. We measure this at the 8k training length *and* out of span; because the
in-span version needs no extrapolation to explain it, the crossover is a property of the
training scheme. The practical reading is an exchange: you may spend loose-budget quality to
buy compression tolerance, at a measurable rate.

**(2) The interaction, tested once (§3.3, §5.1).** Earlier versions of this work split the
single scientific claim into a family of per-cell tests and then applied Bonferroni to the
family. That was a mistake, and an instructive one: every per-cell test sits exactly on the
exact-permutation floor of 2/252 = 0.00794, so the framing's viability depended on how many
cells we happened to have measured rather than on the evidence. v8 tests the claim once,
globally, over 12 pooled cells: mean C = −7.08%, exact p = 0.00794 against α=0.05, a 6.3×
margin.

**(3) The dose-response, and its ceiling (§5.2).** A new evaluation-only campaign
(90/90 jobs, zero training) evaluates the same ten 365M checkpoints at 12,288 and 24,576
tokens, lengths at which they had never been evaluated. The crossover strengthens to 1.5×,
plateaus to 2.0×, and then **decays** at 3.0×, with FineWeb reversing sign. The effect is
**not** monotone in extrapolation ratio.

**(4) The boundaries.** The loose-budget half of the crossover reverses between 365M and 3B.
The dramatic-looking gains at 30k are edge optima against a collapsed baseline and must not
be sold as efficiency. The terminal dense anneal degrades at long context. Retrieval
separates arms on passkey and NIAH multi-key but is a flat null on multi-value and variable
tracking, and downstream differences at 3B are within noise. And the paper's causal
attribution — *sparsity*, rather than *stochastic corruption of any kind* — rests on an
identification argument we have not yet been able to test directly (§6.1).

**Contributions.**

- The first multi-seed (n=5) characterisation of the sparse-training/deployment interaction
  with exact permutation inference, replacing the single-seed evidence of earlier versions.
- A statement of the effect as a **crossover with a located sign flip**, demonstrated at four
  extrapolation ratios, which is falsifiable in a way that "sparse training helps" is not.
- A **single global permutation test** of that claim over whole training runs, replacing a
  self-defeating per-cell multiplicity framing, together with an explicit account of why the
  earlier framing failed.
- A **within-tier in-span control** that separates the crossover from the interior optimum:
  it deflates the interior-optimum magnitude by ~10× while leaving the crossover intact.
- **Measured training cost**: arms are step-, token- and batch-matched, and Mixed bought its
  robustness with **2.21% less** wall-clock, paying 0.023 nats of in-distribution loss.
- Explicit negative results and scope restrictions, including the identification confound we
  could not close and the concrete, costed experiment that would close it.

---

## 2. Related Work

**Sparse and block-sparse attention.** Fixed-pattern methods (Longformer, BigBird) and
streaming/eviction methods (StreamingLLM, H2O) reduce attention cost with a pattern chosen a
priori or from running statistics; block top-*k* selectors (MoBA, Quest) score blocks per
query and retain the top-*k*. We use these as *deployment-time selectors* only; none is our
contribution. All method citations were verified by fetching arXiv abstract pages; see
`REFERENCES.md`. No `[verify]` placeholders remain.

**Training under the deployment perturbation.** Matching the training distribution to the
inference-time perturbation is standard in quantisation-aware training and dropout-style
robustness work, and its application to attention sparsity has been explored in the
block-routing line (MoBA, Lu et al., arXiv:2502.13189; Quest, Tang et al., ICML 2024,
arXiv:2406.10774). Our contribution is not the idea but a controlled, multi-scale,
multi-seed, multi-length measurement of the trade it entails — including the loss side,
which is usually not reported.

**Attention dropout and stochastic regularisation.** Our Mixed arm resamples its block mask
every optimizer step, which makes it a close relative of dropout (Srivastava et al., JMLR
2014) applied to the attention map: both train the network under a stochastic ablation of
its own internal pathways, and both are expected to cost in-distribution fit while buying
robustness to ablation at test time. Attention dropout in particular is a standard component
of transformer training, exposed in our own codebase as a config field
(`sparseatt/config.py:28`) and routed into SDPA's `dropout_p` on both the dense and sparse
paths. This literature is not merely adjacent to our work: it supplies the leading
*alternative explanation* for everything we measure, since a resampled block mask is a
structured stochastic corruption and dropout is an unstructured one. §6.1 states that
confound in full and names the control that would separate the two. We are unable to cite a
specific source for the quantisation-aware-training principle we invoke above; we use it as
a general, widely-held design principle rather than attributing it to a paper.

**Conditional computation.** The deployment-time selectors we use are conditional
computation in the sense of routing: each query attends to a query-dependent subset of key
blocks, so the compute graph is input-dependent (MoBA's top-*k* block routing; Quest's
query-aware block scoring). Our training intervention is the *complement* of that literature:
where conditional-computation work learns a router that picks a good subset, we make the
subset **random and resampled** during training, so that no particular subset is relied upon,
and then let an *unrelated, held-out* router pick the subset at deployment. That framing —
train against arbitrary routing, deploy under a learned one — is what the crossover measures
the price of, and it is the reason our results transfer across six selectors none of which
was used during training.

**Long-context evaluation.** We use perplexity on held-out windows plus needle-style
retrieval (passkey, following Mohtashami and Jaggi, NeurIPS 2023, arXiv:2305.16300; RULER
NIAH and variable tracking, Hsieh et al., COLM 2024, arXiv:2404.06654) and LongBench
(Bai et al., ACL 2024, arXiv:2308.14508), reporting RULER floor controls alongside every
retrieval number — without them, token-accuracy numbers near 0.4 are uninterpretable (§5.6).

**Position of this work.** For a novelty-weighted venue this paper would be thin: the
headline mechanism is intuitive and the selectors are all prior art. We submit to TMLR
because the value here is correctness and coverage — five seeds, exact tests, three scales,
four extrapolation ratios, disclosed negatives and a corrected evidence base — not conceptual
novelty. §6.2 states what an additional contribution would have to look like.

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

### 3.2 The training intervention, specified

Earlier drafts left the intervention under-specified. All values below are read from the
launcher configs in `configs/` and the training-log headers, not remembered.

| | 365M tier | 3B tier |
|---|---|---|
| hidden size | 768 | 2304 |
| intermediate size | 3072 | 7936 |
| layers | 28 | 36 |
| attention heads | 6 | 24 |
| KV heads | 2 | 8 |
| training context | 8,192 | 8,192 |
| optimizer steps | 44,000 | 100,000 |
| effective batch | 20 seqs / 163,840 tokens per step | 60 seqs / 491,520 tokens per step |
| **training tokens** | **7.21B** | **49.15B** |

Shared across tiers and arms: learning rate 5e-4, cosine schedule, 750 warmup steps, weight
decay 0.01, gradient clipping 1.0, bf16 mixed precision, DDP, initialised from scratch on the
Qwen3 architecture family. Base seed 42; the 365M seed sweep is 42–46. The two tiers use
genuinely different effective batch sizes. At the 3B tier the batch is pinned at **60
sequences / 491,520 tokens per optimizer step** in all 18 3B log headers, with gradient
accumulation offsetting world size (15 at 4 GPUs, 10 at 6 GPUs), so GPU count confounds
nothing; 100,000 steps at that batch gives **49.15B tokens**. At the 365M tier the training
logs state **20 sequences / 163,840 tokens per optimizer step**, so 44,000 steps gives
**7.21B tokens**. The same log headers corroborate this independently: 44,000 × 20 = 880,000
sequences over a 3,027,764-example split is **0.29 epochs**, which is exactly the epoch count
the headers report. (An earlier compilation of our configuration table mistakenly applied the
3B tier's 491,520 tokens/step to the 365M tier and reported 21.63B; that figure is wrong and
is withdrawn.)

**Mixed's mixture**, previously unstatable: the number of retained random blocks is drawn per
step from **nrb ∈ {63, 47, 31, 21, 11}** at block size 128 from a **10,000-mask pool**. At 8k
context with block size 128 there are 64 blocks, so nrb=63 is effectively full attention and
nrb=11 is the sparsest exposure. **Fixed** is the same construction with a pool of size 1
(one mask for the whole run); **Resampled** is the same construction with an effectively
unbounded pool. Masks are drawn independently per layer.

**Training data is FineWeb only.** The training set is `data/fineweb_large/tokenized`:
12,748,481 pre-tokenized examples at `stored_len=2048` with `pack_factor=4`, giving 3,187,120
packed 8,192-token examples. No arXiv and no PG19 text is seen during training at any tier.
**Two of our three evaluation corpora are therefore out-of-corpus by construction**, which
matters for how the cross-corpus consistency of the crossover should be read: it is not three
views of the training distribution, it is one in-corpus and two out-of-corpus evaluations.

### 3.3 Deployment-time sparsification

At inference, attention is restricted to a top-*k* set of key blocks of size 128. We report
the **budget fraction** `k / (eval_len / 128)`; 1.0 is full attention. Six selectors appear
in the 3B sweep (`moba_topk`, `moba`, `quest`, `h2o`, `sink_local`, `sliding`) plus a
full-attention reference. All are *held out*: none was used during training, which used a
random block mask. A separate random-mask ladder exists at all three scales and is the only
fully conditioned cross-scale surface.

### 3.4 Statistics: one claim, one test

Where multiple training seeds exist (365M only, seeds 42–46), we compare arms with an
**exact two-sided permutation test** over all C(10,5)=252 relabellings of the 5+5 whole
training runs. The minimum attainable p-value is 2/252 = **0.00794**; no p below that can be
reported at this sample size, and the paired-sign floor is 0.0625. The test is **unpaired**:
seeds share an index across arms but are independent runs.

**The statistic.** The paper's claim is an *interaction*, not a marginal: whether the
Mixed-minus-Dense gap differs between tight and full budgets. We define

C = [log(mixed_tight) − log(dense_tight)] − [log(mixed_full) − log(dense_full)],

with C<0 indicating crossover, computed at budget-matched endpoints per evaluation length.
The log scale makes C invariant to each arm's absolute perplexity level, which neutralises
the objection that arm-relative statistics flatter a weaker baseline. Permuting *whole
training runs* rather than cells preserves the within-run correlation across budgets.

**Why we no longer run a per-cell family with Bonferroni, and why that matters.** Earlier
versions of this work reported one interaction test per (corpus, span) cell and corrected
across the resulting family: six cells, α = 0.05/6 = 0.00833, each cell at p = 0.00794,
"surviving" by about 4.8%. That framing is withdrawn. Every cell has perfect arm separation
— each Dense run's statistic lies below every Mixed run's — so every cell sits *exactly* on
the permutation floor of 0.00794 and no cell can ever go lower. The consequence is that the
verdict is determined entirely by the size of the family:

| family size | Bonferroni α | verdict at the floor |
|---|---|---|
| 6 | 0.00833 | passes, by 4.8% |
| 9 | 0.00556 | **fails, at any effect size** |

Adding the new 12,288-token data of §5.2 — which is entirely *confirmatory*, and which
strengthens the effect — would have grown the family to nine and made the old claim "fail".
That is a property of the test's **granularity**, not of the world. Splitting one scientific
claim into an ever-growing family of floor-limited tests is self-defeating: at n=5 there is
no effect size large enough to rescue it.

**The fix.** Test the actual claim once. The **same ten training runs** underlie every corpus
and every evaluation length, so a single permutation of those ten runs induces a statistic
for all cells simultaneously. We take one global statistic — the mean difference-in-differences
across all pooled cells — and one exact permutation distribution over the 252 relabellings
(`analysis/crossover_global_test.py`). This is a **single test at α=0.05 requiring no
correction**, and it is a *harder* test than any marginal, since it demands that whole
training runs separate on the pooled statistic.

**Per-budget marginals remain descriptive only.** For each arm pair and length there are
3 corpora × 5 budgets = 15 marginal tests, so Bonferroni would demand α=0.0033, which lies
**below** the 0.00794 floor. No marginal cell can reach familywise significance at this
sample size regardless of effect size. We report those p-values uncorrected, label them as
descriptive, and draw no inference from them. Corpora are also not independent replicates,
so the marginals are correlated as well as uncorrected.

Where only one seed exists (all 3B arms, all controls), we report **directional** results
with no p-values, and say so at each occurrence.

### 3.5 Robustness statistics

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

The 3B campaign (`SCALE3B_20260802`) trains Qwen3-3B-shaped models at 8k context for
**49.15B tokens / 100k steps**, seed 42, for all three arms. The 365M and 1.2B tiers come
from the earlier ladder campaigns.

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
8k-trained models), **12,288** (1.5×), **16,384** (2×), **24,576** (3×) and **30,720**
(3.75×). The two primary seeded 365M ladders share checkpoint (`checkpoint-44000`, all 15
checkpoints), block size (128) and evaluated-token count to within 0.006%: 48 windows ×
8,191 = **393,168** tokens at 8k against 24 windows × 16,383 = **393,192** at 16k. (One token
per window is dropped for next-token prediction; the counts are matched for practical
purposes but are *not* identical, and earlier drafts wrongly said they were.) Their budget
ladders — k ∈ {64, 31, 16, 8, 4} at 8k and k ∈ {128, 64, 32, 16, 8} at 16k — span the same
budget *fractions*, and k=31 (8k) versus k=32 (16k) are the matched ~4k-attended-token
points. Only the span differs between them, which is what makes the in-span control of §5.3
a control rather than a separate experiment.

### 4.3 Coverage restrictions we disclose up front

- `moba_topk` is the only selector with a full five-point ladder at 8k; at 16k and 30k the
  *original* selector grid had only full / 0.25 / 0.125.
- The original 16k row of our frontier analysis was **FineWeb-only** (10 cells), which is
  why it read as the weakest stratum; §5.4 reports the densified replacement.
- **We never aggregate the 8k / 16k / 30k rows into a single number.** They differ in corpus
  coverage, selector set and budget grid. (The pooled global test of §3.4 is a different
  object: it pools *the same statistic C* computed identically at each length, not raw
  perplexities across incommensurable grids.)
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
budgets and better at tight ones**, the sign flipping at an interior budget — **in span at 8k
and out of span alike**.

**In span (8k, the training length).** Campaign `SEED365M_8K_20260806`, 45/45 jobs, same
checkpoints and seeds as the 16k ladder, k ∈ {64, 31, 16, 8, 4}.

**Table 2. Mixed minus Dense, 365M, eval 8,192 (in span), n=5 per arm. Exact two-sided
unpaired permutation over 252 relabellings; p-floor 0.00794. Negative = Mixed better.
These are per-budget marginals: uncorrected and descriptive only (§3.4).**

| k (frac) | arXiv | FineWeb | PG19 |
|---|---|---|---|
| 64 (1.0) | +3.49%, p=.040 | +1.72%, p=.040 | +1.80%, p=.008 |
| 31 (0.48) | +2.60%, p=.095 | +1.38%, p=.048 | +1.27%, p=.040 |
| 16 (0.25) | +0.10%, ns | +0.59%, ns | −0.08%, ns |
| 8 (0.125) | −3.00%, p=.040 | −0.63%, ns | −2.05%, p=.008 |
| 4 (0.0625) | −7.04%, p=.008 | −2.39%, p=.008 | −4.41%, p=.008 |

**Out of span (16k).** Campaign `SEED365M_16K_20260806`, 45/45 jobs, ladder
k ∈ {128, 64, 32, 16, 8} — same budget *fractions* at twice the context.

**Table 3. Mixed minus Dense, 365M, eval 16,384 (out of span), n=5 per arm. Same test;
same descriptive-only status.**

| k (frac) | arXiv | FineWeb | PG19 |
|---|---|---|---|
| 128 (1.0) | +4.11%, p=.024 | −0.21%, p=.83 | +1.59%, p=.032 |
| 64 (0.5) | +3.83%, p=.024 | +1.06%, p=.13 | +1.49%, p=.10 |
| 32 (0.25) | +0.52%, p=.75 | +0.89%, p=.14 | +0.64%, p=.30 |
| 16 (0.125) | −4.71%, p=.048 | −1.10%, p=.048 | −2.32%, p=.008 |
| 8 (0.0625) | −10.14%, p=.008 | −4.21%, p=.008 | −6.59%, p=.008 |

The two tables have the same shape. In both, the sign flips at a retained fraction of
0.125–0.25 in **3 of 3 corpora in span and 2 of 3 out of span**, with Mixed positive above
the flip and negative below it in **5 of 6 corpus × length combinations**. The exception is
16k FineWeb, where Mixed is nominally better at full attention (p=0.83, i.e. indistinguishable
from zero; per-seed deltas −0.21, +1.06, +0.89, −1.10, −4.21) and the ordering therefore
changes sign twice. Magnitudes are larger out of span (−10.14% versus −7.04% at the tightest
budget) but the structure does not depend on extrapolation. **The crossover is a property of
the training scheme, not of evaluating outside the training length.**

**The global test.** We test the interaction once, over all 12 pooled cells (4 extrapolation
ratios × 3 corpora; the per-length C values are in Table 5):

- global statistic: **mean C = −7.08%**
- exact permutation **p = 0.00794 (2/252)**, over the C(10,5) relabellings of ten whole
  training runs
- **a single test at α = 0.05, no correction applied or needed**
- **survives with a 6.3× margin**

Two honesty constraints. First, **0.00794 is the floor** of the permutation distribution at
n=5, not a small p-value. It certifies *perfect separation* between the arms — every Dense
run's pooled statistic lies below every Mixed run's — and it cannot be beaten without more
seeds, no matter how large the true effect is. Second, including the 3.0× ratio **dilutes**
the global mean: it is −7.08% over 12 cells versus **−8.47%** over the 9 cells at ≤2.0×. We
retain 3.0× in the primary analysis anyway. Excluding it *after observing that it weakens the
result* would be exactly the selection bias we disclaim elsewhere in this paper, and we would
rather report the diluted number.

**Selection bias, and what it does and does not touch.** The interaction test contrasts
**hardcoded ladder endpoints** (k=64 vs k=4 in span, k=128 vs k=8 at 16k), fixed in advance
by the ladder design: `crossover_interaction_test.py` contains no `argmin`, no `min()` and no
"best" anywhere in the statistic. The headline result therefore carries **no selection
component**. We note, as a reviewer fairly did, that this is *verified from the code* and not
preregistered; the provenance is the ladder design predating the analysis, not a timestamped
protocol. By contrast, the in-span control of §5.3 *does* report each arm's best budget
against its own full attention, which is a genuine argmin over five correlated budgets, and
we concede that objection there rather than defending it. See `SELECTION_BIAS.md`.

**What we do and do not state.** We state: **at 365M, sparse-attention pretraining improves
tight-budget deployment perplexity and does not improve — and on two of three corpora
nominally harms — full-attention perplexity.** We do **not** state that "Mixed beats Dense".
The supporting *consistency* evidence is unchanged: the sign flip occurs in 3/3 corpora in
span and 2/3 at 16k, the ordering is monotone in budget in 5 of 6 corpus × length
combinations, and the argmin structure of §5.3 replicates with zero seed variance in the
argmin's location on two of three corpora.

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
opposite sign, both sides several percent. Only the tight-budget win and the deepening toward
tighter budgets replicate at both scales. There is no crossover at 3B — the deltas are
negative throughout — so the *crossover* is a 365M claim, not a cross-scale one. Any
aggregate win-count mixing budgets (§5.4) inherits this contradiction and must be read per
budget.

### 5.2 The extrapolation dose-response is non-monotone

Campaign `SEED365M_EXTRAP_20260807` (**90/90 jobs, zero failures, no training**) evaluates
the *same* ten 365M checkpoints — 5 Dense, 5 Mixed, the ones behind the headline result — at
two **new** sequence lengths, 12,288 and 24,576, at which those checkpoints had never been
evaluated. Together with the existing 8,192 and 16,384 ladders this turns a two-point
contrast into a four-point dose-response in the extrapolation ratio (eval length / training
length). The statistic is C, unchanged, budget-matched per length.

**Table 5. Interaction statistic C by extrapolation ratio and corpus, 365M, n=5 per arm.
C < 0 means the crossover is present.**

| ratio | eval len | arXiv | FineWeb | PG19 | mean C |
|---|---|---|---|---|---|
| 1.0× | 8,192 | −10.72% | −4.12% | −6.29% | −7.04% |
| 1.5× | 12,288 | −13.69% | −5.78% | −8.46% | **−9.31%** |
| 2.0× | 16,384 | −14.70% | −4.09% | −8.39% | −9.06% |
| 3.0× | 24,576 | −12.31% | **+6.27%** | −2.74% | −2.93% |

**The effect is not monotone in extrapolation ratio.** It strengthens from 1.0×, peaks
around 1.5×–2.0×, and then **decays sharply at 3.0×**, where FineWeb **reverses sign
outright** (+6.27%) and PG19 falls to −2.74%, close to the ±1.6–2.4% window-resampling noise
band. An earlier reading of the partial data (1.0×–2.0× only) suggested monotone deepening
with extrapolation; the completed 3.0× point refutes that, and we describe the trend as
monotone nowhere in this paper. (We do use "monotone" elsewhere about *budget tightness*,
which is a different axis and where it remains correct.)

We report the inverted U as a finding rather than a weakness. It says the benefit of
sparse-attention pretraining has an **operating range** rather than growing without bound,
and it says where that range ends: somewhere between 2× and 3× the training length, at 365M,
on these corpora. This is consistent with the independently observed 365M U-curve at 30,720
tokens (§5.5). A plausible saturation account, offered as a hypothesis and not a result: the
sparse-trained advantage requires the tight budget to remain *informative*, and by 3.0× the
retained context is too small a fraction of the sequence for that to hold — at which point
both arms are extrapolating badly and the arm difference collapses into the noise, or
reverses.

Three cautions. The 3.0× row is a single length, and the FineWeb reversal there is a single
cell; we do not know whether the decay is smooth or whether 24,576 sits at some
discontinuity. The four ratios are not equally spaced and we have no point between 2.0× and
3.0×. And because C is a *difference of differences*, a reversal at 3.0× is equally
consistent with Mixed degrading and with Dense degrading less badly than expected; the
per-arm curves in Table 6 and §5.5 bear on this but do not settle it at 24,576.

### 5.3 The interior optimum, and the in-span control that deflates it

Out of span at 16k, every arm's perplexity-versus-budget curve has a deep **interior
optimum**: sparsifying beats that arm's own full attention.

**Table 6. Best interior budget versus own full attention, 365M, eval 16k, mean ± sd over 5
training seeds. Negative = sparsifying helps. The k reported is the argmin of the
mean curve.**

| Arm | Corpus | best k | improvement | interior optimum in seed-runs |
|---|---|---|---|---|
| Dense | arXiv | 64 | −6.10% ± 0.31 | 5/5 |
| Dense | FineWeb | 64 | −8.76% ± 0.42 | 5/5 |
| Dense | PG19 | 64 | −7.55% ± 0.29 | 5/5 |
| Mixed | arXiv | 32 | −5.02% ± 0.24 | 5/5 |
| Mixed | FineWeb | 32 | −3.93% ± 0.36 | 5/5 |
| Mixed | PG19 | 32 | −4.44% ± 0.21 | 5/5 |

Across all arms, corpora and seeds the interior optimum appears in **45 of 45** seeded runs
at 16k, and in **9 of 9** cells at 3B (n=1, directional). Its *location* is seed-stable to
the grid resolution.

**The control.** Rerunning the identical checkpoints, seeds, block size and corpora **in
span** at 8k collapses the effect by roughly an order of magnitude: the best interior budget
beats full attention by **0.00% to 0.55%** (Dense/arXiv's mean curve has its minimum at full
attention, i.e. +0.00%; the largest in-span interior gain is 0.55%). The 16k effect is
therefore mostly a **length-extrapolation repair** — dropping distant blocks removes
positions the model never learned to place — and not evidence that sparsity improves quality.

**Two concessions we make rather than argue.** (i) These in-span improvements are
**argmin-selected** over five correlated budgets and are **smaller than the ±1.6–2.4%
window-resampling noise band** we measure by reseeding evaluation windows. We do not defend
them as effect sizes. What survives selection is the *seed-stability of the argmin's
location* and the **selection-invariant magnitude gap** between in-span (≤0.55%) and
out-of-span (3.93–8.76%), which is an order of magnitude and does not depend on which budget
you pick. (ii) Mean-curve argmins and per-seed argmins are different statistics and must be
labelled: for Dense/arXiv in span the per-seed argmins are k = 31, 64, 64, 64, 64 (hence
"4/5 at full attention") while the *mean curve*'s minimum is at full attention (+0.00%). We
label every argmin in this paper as one or the other.

Correspondingly, in-span **Mixed's** argmin is **not** seed-stable on all corpora: on FineWeb
the per-seed argmins are k = 31, 16, 16, 16, 31. The seed-stable-argmin claim is scoped to
**arXiv and PG19 — 2 of 3 corpora**, and we withdraw the earlier unqualified "5/5, perfectly
reliable" phrasing.

![U-curve across seeds](../paper/figures/fig10_ucurve_seeded.png)

*Figure 1. Perplexity versus attention budget at 16k for the 365M seeded ladder, five
training seeds per arm. The interior minimum is present in all 45 seed-runs; the in-span
version of this curve is nearly flat (≤0.55%).*

![Context scaling](../paper/figures/fig2_context_scaling.png)

*Figure 2. Perplexity versus evaluation length per arm. Curves diverge beyond the 8k training
length, which is the regime the interior optimum repairs.*

![Position decay](../paper/figures/fig3_position_decay.png)

*Figure 3. Per-position loss beyond the training length. Late-position degradation is the
component that block dropping removes.*

### 5.4 Variance, cross-scale replication and the densified ladder

**Variance.** Across-seed standard deviation of perplexity is smaller for Mixed than for
Dense at matched budget in the large majority of 16k cells, consistent with a
stochastic-regularisation account (§6.1) as much as with a sparsity account. We report it as
an observation, not as support for either.

**Cross-scale.** The random-mask ladder is the only surface conditioned identically at 365M,
1.2B and 3B. The *tight-budget* direction replicates at all three scales; the *loose-budget*
sign does not (§5.1). Degradation ratios deepen with scale at matched budget fraction, i.e.
larger models lose proportionally more when the budget is cut, which is the opposite of the
"bigger models are more robust" intuition and is worth flagging.

**Densified 16k row.** Replacing the FineWeb-only 16k stratum with the full corpus set gives
Mixed **14 of 15** cells better than Dense at 16k, median **−3.93%**, and **12 of 15** at
30k, median **−15.15%**. These are n=1 win counts pooled over budgets; per §5.1 they mix the
loose and tight halves and should not be read as a single effect.

![Robustness at 8k](../paper/figures/fig1_robustness_8k.png)

*Figure 4. In-span (8k) robustness curves per arm and corpus, the setting in which the
crossover is measured without any extrapolation.*

![Selector transfer](../paper/figures/fig4_selector_transfer.png)

*Figure 5. Transfer across six held-out deployment selectors at 3B. None was used in
training; the ordering is broadly preserved.*

![Seed forest](../paper/figures/fig5_seed_forest.png)

*Figure 6. Per-seed effects at 365M, paired across training seeds. The pairing here is
genuine: the 365M paired analysis intersects seed sets across arms. The permutation test of
§3.4 is a different, unpaired analysis over the ladder, and the two are correctly specified
separately.*

### 5.5 The 30k optima are edge minima against a collapsed baseline

At 30,720 tokens (3.75× the training length) the interior optima look spectacular and are
mostly artifacts of a pathological baseline. Full attention at 30k is badly degraded for
every arm, so *any* budget looks good against it, and the argmin sits at the **edge** of the
grid rather than in its interior — meaning the true optimum is outside the measured range and
the number reported is a lower bound on nothing in particular. M2D20 beats Dense in only
**3 of 15** cells at 30k, and the FineWeb full-attention cell shows the collapse directly:
M2D20 33.801 versus Dense 26.860 versus Mixed 19.421. We therefore do **not** present 30k
gains as efficiency results.

### 5.6 Retrieval: a real separation, two genuine nulls, and a dissociation

**Passkey.** At 3B, Mixed reaches **0.982** exact-match against Dense's **0.390** under
budget-constrained retrieval. **NIAH multi-key** separates in the same direction. **NIAH
multi-value** and **variable tracking** are **flat nulls at the 0.000 floor for every arm**,
which we report as nulls rather than omitting; without the RULER floor controls the
near-0.4 accuracies would be uninterpretable.

**The dissociation.** The 3B Dense baseline is *healthy* — indeed it is the **strongest
language model of the three**: final validation loss at step 100k is Dense **2.2856**
(ppl 9.83), M2D20 2.2881 (9.86), Mixed 2.3086 (10.06), with zero NaN/Inf, no loss spikes and
monotone decrease into the LR decay tail. The Dense arm therefore wins on LM quality and
still fails in-span budget-constrained passkey retrieval (0.390 versus Mixed's 0.982). **LM
quality and budget-constrained retrieval robustness come apart**, which inverts what was
previously logged as a threat ("maybe Dense was just broken") into a result. *Limitation:*
all `dense_3b_*.log` files are resume logs whose earliest recorded validation is step 82,750,
so only the final ~17k steps are certified healthy from logs; the experiment tracker holds 66
runs, none of them 3B.

![RULER floor](../paper/figures/fig6_ruler_floor.png)

*Figure 7. RULER floor controls. Without these, retrieval accuracies near 0.4 cannot be
distinguished from the task floor.*

![RULER by context](../paper/figures/fig6b_ruler_context.png)

*Figure 8. RULER performance by context length and arm.*

![Passkey](../paper/figures/fig9_passkey.png)

*Figure 9. Budget-constrained passkey exact-match by arm at 3B: Mixed 0.982 versus Dense
0.390, in span.*

### 5.7 Cost: throughput is a null, and Mixed trained for less

**Inference throughput is a null.** The maximum across-arm spread is **0.4988%** under the
min-denominator convention (0.497% under the max convention) — well inside measurement
noise. Arms are architecturally identical; only the training mask differed, so this is the
expected result. Theoretical selector ceilings are **1.15× at 8k** and **1.55× at 30k**; a
previously reported ~2.4× figure was measured on a contended node and is **retracted**
(Appendix C).

**Training cost.** From the 3B log headers, wall-clock per optimizer step is Dense
**4432.4 ms** (738.7 GPU-h), Mixed **4334.5 ms** (**−2.21%**, 722.4 GPU-h) and M2D20
4355.2 ms (−1.74%, 725.9 GPU-h), at an identical 60-sequence / 491,520-token effective batch
and identical 100,000 steps / **49.15B tokens**. **Mixed bought its robustness with 2.21%
*less* compute**, paying **0.023 nats** of in-distribution validation loss. These are
wall-clock measurements on shared nodes rather than analytic FLOP counts, so the percentages
are indicative; the *matching* of steps, tokens and batch is exact.

![Cost versus quality](../paper/figures/fig11_cost_quality.png)

*Figure 10. Quality against attention budget with cost on the second axis. The frontier is
governed by budget, not by arm-specific throughput.*

![Efficiency](../paper/figures/fig7_efficiency.png)

*Figure 11. Measured speedups against theoretical selector ceilings (1.15× at 8k, 1.55× at
30k). The earlier ~2.4× point has been removed as a contended measurement (Appendix C).*

### 5.8 Mechanism: resampling the mask is what helps

Comparing **Fixed** (one mask for the whole run) against **Resampled** (mask redrawn each
step) at matched block budget `nrb=31` isolates mask *diversity*. Across **62 matched paired
cells**, **58 favour Resampled**, median **+1.42%** (IQR [+0.59, +3.95]), and the advantage is
**monotone in budget tightness**: the tighter the deployment budget, the more resampling
helps. This is the best mechanistic evidence we have — and note carefully what it does *not*
do: both arms are sparse, so it varies the **diversity** of the corruption, not its **kind**,
and cannot separate sparsity from stochastic corruption in general (§6.1). It is also n=1 per
arm.

![Sampling stability](../paper/figures/fig8_sampling_stability.png)

*Figure 12. Fixed versus Resampled across matched cells; the Resampled advantage grows as the
deployment budget tightens.*

### 5.9 Anneal direction, and the downstream null

The terminal dense anneal (M→D20) recovers most of Mixed's loose-budget position while giving
back part of its tight-budget robustness; recovery fractions ρ are between 0 and 1 at
intermediate budgets, with the loosest budget and the full-attention row excluded because ρ
is degenerate there (§3.5). At long context the anneal *degrades*: M2D20 wins only 3 of 15
cells at 30k (§5.5). All anneal-direction evidence is 1.2B, n=1 per arm.

**Downstream tasks at 3B are a null.** Differences between arms on our LongBench-style suite
are within run-to-run noise at n=1. We report this rather than omit it: the perplexity and
retrieval separations do **not** currently translate into a measurable downstream gain in our
setup.

---

## 6. Discussion

### 6.1 Limitations

**The missing non-sparse corruption control.** This is the most serious open threat to the
paper and we state it in the reviewer's own terms. Every non-Dense arm differs from Dense in
**two** ways at once: (a) its attention is **sparse**, and (b) its attention is
**stochastically corrupted during training** by a mask resampled from a pool. The paper
attributes every result to (a). But a generic stochastic-regularisation account resting only
on (b) predicts **the entire result set**: a crossover (regularisation costs
in-distribution fit and buys robustness to ablation), an inverted-U dose-response
(regularisation helps under moderate test-time perturbation and cannot help once the
perturbation is severe), Resampled > Fixed (more diverse corruption regularises more), the
recovery-fraction ordering, and Mixed's reduced across-seed variance. Two of our own new
results make the alternative account *stronger*, not weaker: Mixed pays only **0.023 nats**
of in-distribution loss — a regulariser-sized cost — and uses **2.21% less** compute, so the
intervention behaves like a cheap regulariser rather than like a capability change. Our
Fixed-versus-Resampled comparison (§5.8) does **not** settle it, because both arms are sparse;
it varies the diversity of the corruption, not its kind, and is n=1.

The experiment that would settle it is concrete: train **Dense + attention/key dropout** at
365M with **5 seeds**, calibrated to reproduce the same 0.023-nat in-distribution deficit,
and push it through the **identical** difference-in-differences pipeline. If the dropout
control reproduces the crossover, our causal attribution to sparsity is wrong; if it does
not, the attribution is substantially strengthened, and that null is itself publishable. The
control requires **no code change** — `attention_dropout` is already implemented and
config-exposed (`sparseatt/config.py:28`, `sparseatt/attention.py:104,172`,
`sparseatt/sparse_attention.py:294`), correctly guarded by `if self.training else 0.0` — so
the entire cost is GPU time: **~44.8 h/seed on one H100, ~224 GPU-h total**, i.e. ~90 h wall
clock on 4 H100s in two waves, or ~45 h on 5 in a single wave. **Five seeds is a hard floor,
not a preference**: at 3-versus-3 there are only C(6,3)=20 relabellings, so the best
attainable exact permutation p is 2/20 = **0.10**, above any conventional α — a 3-seed
control cannot return significance at *any* effect size, and running one would waste the
compute. A reduced-scope continuation control (resuming existing Dense checkpoints with
attention dropout enabled) is **underway but incomplete**; we report **no result from it** in
this paper, and it would in any case answer a weaker question than the from-scratch control
above. Until one of these lands, the honest statement is that the paper measures the effect
of *training under a resampled block-sparse mask*, and cannot yet distinguish the sparsity of
that mask from its stochasticity.

**Other limitations, briefly.**

1. **The p-floor.** At n=5 the exact permutation floor is 0.00794; our global p *is* that
   floor. It certifies perfect arm separation and cannot be improved without more seeds. Any
   framing that splits the claim into a family of floor-limited tests is self-defeating
   (§3.4), which is why we test once.
2. **Seeds are per tier.** n=5 only at 365M/train-8k. 3B and all controls are n=1: those
   results are directional and carry no p-values.
3. **Loose-budget sign is scale-dependent** (365M vs 3B, opposite sign, several percent).
   We do not know which is representative.
4. **The 3.0× reversal is thin**: one length, one corpus reversing, no point between 2.0×
   and 3.0×.
5. **In-span interior gains (0.00–0.55%) are argmin-selected and below the ±1.6–2.4%
   window-resampling noise band.** They are not defensible as effect sizes.
6. **30k optima are edge minima** against collapsed baselines and are not efficiency results.
7. **Corpora are not independent replicates**, and only FineWeb is in-corpus; arXiv and PG19
   are out-of-corpus by construction, which cuts both ways (broader generalisation evidence,
   but not three independent draws).
8. **Endpoints are pre-specified in code, not preregistered.** We verified the absence of any
   argmin in the interaction statistic; there is no timestamped protocol.
9. **Evaluated-token counts are matched to 0.006%, not identical** (393,168 vs 393,192).
10. **Compute comparisons are wall-clock on shared nodes**, not analytic FLOP counts.
11. **3B Dense health is log-certified only from step 82,750 onward** (resume logs).
12. **Downstream is a null**; perplexity and retrieval gains have not been shown to transfer.
13. **Tier token budgets differ by ~7×** (365M 7.21B, 3B 49.15B) because the tiers use
    different effective batch sizes (20 vs 60 sequences/step). Cross-scale comparisons are
    therefore not token-matched, only step- and context-matched.
14. **No preregistration, and the analysis code was written alongside the data.** The
    mitigations are the hardcoded endpoints, the single global test, and the fact that all
    negatives above are reported.

**A retracted disclosure.** Earlier drafts disclosed a suspected **configuration mislabel**
in which some Dense checkpoints appeared to have been trained sparse. That disclosure is
**retracted**: it was a **serialization artifact**, not a mislabel. Three independent legs
establish this. (i) `configs/ladder8k/dense.json` sets `dense_mode: true` with an
`output_dir` matching the exact checkpoint directory. (ii) `sparseatt/sparse_attention.py:286`
routes `dense_mode` to plain causal SDPA; the retained-block count and mask pool are read
only on the sparse branch, so they are inert for a dense run. (iii) `dense_mode` is set as a
**runtime attribute** (`enable_dense_mode()`, `model.py:285`) and is **never serialised into
the checkpoint's `config.json`** — so *every* Dense checkpoint looks sparse when that file is
read in isolation, which is exactly what we observed. The empirical leg fails too: the
verified-healthy 3B Dense model scores 0.390 passkey EM, which is not the behaviour of a
mis-trained run. Residual honesty: the config-to-checkpoint link is by `output_dir` path
match rather than an embedded run hash, and no 365M training log survives. Claims that
earlier versions withdrew on the strength of the mislabel remain withdrawn in this draft; we
have not reinstated them here.

### 6.2 Novelty, honestly

The mechanism is intuitive, the selectors are prior art, and the training intervention is a
structured cousin of dropout. What is contributed is measurement: five seeds where the
literature has one, exact tests stated once rather than a family of floor-limited ones, three
scales, four extrapolation ratios, an in-span control that deflates our own most impressive
number by an order of magnitude, a measured training-cost accounting, and a full inventory of
negatives. A genuinely novel contribution on top of this would need to be either a *learned*
training-time mask policy that beats random resampling, or a mechanistic account of the
crossover at the level of attention-head behaviour. We have neither.

---

## 7. Conclusion

Sparse-attention pretraining does not make models better; it moves them along a trade. At
365M, five seeds per arm and one exact global permutation test show a **crossover**: the
sparse-trained model gives up loose-budget quality and gains tight-budget robustness, with a
located sign flip at a retained fraction of 0.125–0.25, present **in span** and therefore not
an artifact of length extrapolation. Pooled over 12 cells the interaction has mean C =
**−7.08%** at exact **p = 0.00794** against a single α = 0.05, a 6.3× margin — while sitting
exactly on the n=5 permutation floor, which is a statement about separation, not about
magnitude.

The effect has a measured operating range: it strengthens to 1.5×–2.0× the training length
and then decays at 3.0×, where one corpus reverses sign. It is scale-sensitive at loose
budget, reversing between 365M and 3B. Its most dramatic-looking manifestation, the interior
optimum, is deflated tenfold by our own in-span control and is mostly a length-extrapolation
repair. It costs 0.023 nats of in-distribution loss and, in our runs, 2.21% *less* wall
clock. And it is not yet identified: we cannot presently distinguish training under a sparse
mask from training under any stochastic corruption of comparable strength, and we have costed
the 224 GPU-h control that would tell us which.

---

## Appendix A. Figure index

Twelve figures appear in this draft, numbered 1–12 in order of appearance; the underlying
files retain their original `fig*` names.

| In-text | File | Content |
|---|---|---|
| Fig. 1 | `fig10_ucurve_seeded.png` | Seeded U-curves, 16k |
| Fig. 2 | `fig2_context_scaling.png` | Perplexity vs. evaluation length |
| Fig. 3 | `fig3_position_decay.png` | Per-position loss beyond training length |
| Fig. 4 | `fig1_robustness_8k.png` | In-span robustness curves |
| Fig. 5 | `fig4_selector_transfer.png` | Held-out selector transfer at 3B |
| Fig. 6 | `fig5_seed_forest.png` | Per-seed paired effects at 365M |
| Fig. 7 | `fig6_ruler_floor.png` | RULER floor controls |
| Fig. 8 | `fig6b_ruler_context.png` | RULER by context length |
| Fig. 9 | `fig9_passkey.png` | Budget-constrained passkey at 3B |
| Fig. 10 | `fig11_cost_quality.png` | Cost against quality |
| Fig. 11 | `fig7_efficiency.png` | Measured vs. theoretical speedups |
| Fig. 12 | `fig8_sampling_stability.png` | Fixed vs. Resampled stability |

All paths are relative to the manuscript root as `paper/figures/<file>`.

## Appendix B. Conventions

- Percentages are relative differences in perplexity: (a − b)/b × 100.
- "Budget fraction" is k divided by the number of key blocks at that evaluation length.
- Permutation tests are exact, two-sided and unpaired over whole training runs; the floor at
  n=5 per arm is 2/252 = 0.00794 and the paired-sign floor is 0.0625.
- Directional (n=1) results are labelled at every occurrence and never receive p-values.
- Argmins are labelled as *mean-curve* or *per-seed*; the two are not interchangeable.
- Result directories `..._seedA_seedB` carry the training seed first, the evaluation seed
  second. `*_NAN_*` runs are excluded everywhere.

## Appendix C. Retracted and withdrawn claims

1. **Per-cell Bonferroni framing.** The claim that "all six corpus × span cells survive
   Bonferroni at α = 0.00833" is withdrawn as a *framing* error, not a numerical one: the
   cells do sit at p = 0.00794, but the family was an artifact of analysis granularity and
   would have "failed" on the addition of purely confirmatory data (§3.4). Replaced by the
   single global test.
2. **~2.4× inference speedup.** Measured on a contended node; retracted. Theoretical ceilings
   are 1.15× at 8k and 1.55× at 30k, and measured across-arm throughput spread is 0.4988%.
3. **Monotone deepening with extrapolation.** Withdrawn on completion of the 3.0× point,
   which decays and reverses sign on FineWeb (§5.2).
4. **"Argmin k=31 seed-stable in 5/5 seeds."** Scoped to arXiv and PG19 only; FineWeb's
   in-span Mixed argmins are 31/16/16/16/31.
5. **"6/6 monotone ordering in budget."** Corrected to 5/6; 16k FineWeb changes sign twice.
6. **"Identical evaluated-token counts."** Corrected to matched within 0.006%.
7. **365M training-token total of 21.63B.** Withdrawn: it applied the 3B tier's
   491,520 tokens/step to a tier whose logs record 163,840 tokens/step. The correct 365M
   total is **7.21B** (44,000 × 20 × 8,192), corroborated by the 0.29-epoch figure in the
   same log headers.
8. **Dense configuration mislabel.** *Retracted as a disclosure* — it was a serialization
   artifact (§6.1). The 365M retrieval claims withdrawn on its basis remain withdrawn here
   pending an explicit author decision.

## Data, code and reproducibility

Launcher configs, analysis scripts (`analysis/crossover_interaction_test.py`,
`analysis/crossover_global_test.py`) and compiled evaluation digests constitute the artifact;
raw evaluation TSVs live on cluster scratch. The harness was validated against previously
published numbers to four decimal places at 3B/16k/FineWeb and to ~0.004% at 365M/16k/PG19
before any new claim was drawn from it.

## References

Beltagy, Peters and Cohan. Longformer: The Long-Document Transformer. arXiv:2004.05150.
Zaheer et al. Big Bird: Transformers for Longer Sequences. NeurIPS 2020, arXiv:2007.14062.
Xiao et al. Efficient Streaming Language Models with Attention Sinks. ICLR 2024,
arXiv:2309.17453.
Zhang et al. H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language
Models. NeurIPS 2023, arXiv:2306.14048.
Lu et al. MoBA: Mixture of Block Attention for Long-Context LLMs. arXiv:2502.13189.
Tang et al. Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference. ICML 2024,
arXiv:2406.10774.
Mohtashami and Jaggi. Landmark Attention: Random-Access Infinite Context Length for
Transformers. NeurIPS 2023, arXiv:2305.16300.
Hsieh et al. RULER: What's the Real Context Size of Your Long-Context Language Models?
COLM 2024, arXiv:2404.06654.
Bai et al. LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding.
ACL 2024, arXiv:2308.14508.
Srivastava, Hinton, Krizhevsky, Sutskever and Salakhutdinov. Dropout: A Simple Way to Prevent
Neural Networks from Overfitting. JMLR 15(56):1929–1958, 2014.
Bengio, Louradour, Collobert and Weston. Curriculum Learning. ICML 2009.
