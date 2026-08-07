# Sparsity Tolerance Is Bought, Not Free: Differential Degradation Under Deployment-Time Attention Budgets at 365M, 1.2B and 3B

**Draft v9 — TMLR submission format. All numbers trace to training logs, launcher configs and
raw evaluation TSVs. Four things changed from v8: the design is *paired*, so v8's unpaired
permutation test was inadmissible (§3.4); 37.2% of the effect is deployment-time miscalibration
(§5.3); the released artifact could not reproduce the paper and has been repaired and verified
(§8); and the v8 "located crossover" is reframed as differential degradation.**

---

## Abstract

Block-sparse attention is usually applied at inference to a model that was pretrained densely.
We ask what changes if the training distribution is matched to the deployment perturbation. The
answer is not "the sparse-trained model is better", and — correcting our own earlier framing —
it is not a located sign flip either. What we measure is **differential degradation**: how much
more a densely trained model loses than a sparse-trained one when the budget is cut.

Our statistic is the interaction C = [log(mixed_tight) − log(dense_tight)] −
[log(mixed_full) − log(dense_full)], with C < 0 meaning Dense degrades more under budget
restriction. At 365M with **five paired training seeds per arm**, pooled over 12 cells
(4 extrapolation ratios × 3 corpora), **mean C = −7.085%**, with **all 5 of 5 seed pairs
negative** and a bootstrap 95% CI of **[−7.83%, −6.50%]** excluding zero; the sign is stable
under leave-one-corpus-out (worst case −4.199%) and leave-one-length-out (worst case −6.343%).

Because the arms share seeds, the randomisation unit is the seed pair and the reference
distribution is the 2^5 = 32 within-pair sign flips. **At n=5, no two-sided paired test can reach
α=0.05 at any effect size**: the two-sided floor is 0.0625. The paired one-sided test gives
p = 0.03125, which sits exactly on its own floor and is admissible only if the direction is
treated as prespecified; a reader may reasonably decline to grant that. We rest the claim on
consistency and robustness, which do not depend on which scheme is granted.

A new evaluation-only probe shows that a large minority of the effect is not sparsity at all.
Granting **both** arms an oracle per-budget softmax temperature at deployment — a scalar, fitted
post hoc, no retraining — moves mean C from **−6.889%** to **−4.327%**: **37.2%** of the effect
is **deployment-time miscalibration**, and because the temperature is fitted on the windows it
is scored on, that is an *upper bound*. The remaining ~63% survives with all 5 seeds still
negative, so calibration does not explain the effect away — but every claim about what sparse
training *teaches* is here reduced by roughly a third. Practitioners should tune this scalar;
not tuning it overstates the benefit of sparse training by about a third.

Differential degradation is not a crossover. Per-cell marginals at 365M do change sign at an
interior budget and we tabulate them, but §3.4 designates them descriptive and we build no claim
on them; the clearest evidence that the two quantities differ is our own 3B tier, where C is
strongly negative and **no crossover occurs anywhere**. We also report a non-monotone
dose-response in extrapolation ratio, an in-span control that deflates our most eye-catching
number tenfold, and the identification confound we have not closed: every non-Dense arm is both
sparse *and* stochastically corrupted, and a purely regularisation-based account predicts our
entire result set. Seed coverage is per tier (365M n=5, 1.2B anneal n=2, 3B n=1, controls n=1).

---

## 1. Introduction

Deployment-time sparse attention is now routine: a pretrained transformer is served with an
attention kernel that scores blocks of keys and keeps only the top-*k*, though the model was
never trained that way. The obvious hypothesis — *train under the perturbation you deploy under*
— is unsurprising, and we say so plainly. This paper is not about establishing it but about
measuring its **price**, its **shape**, its **boundaries**, and — new in this version — how much
of it is not about sparsity at all.

**A framing correction we owe the reader.** Earlier versions titled themselves on a "crossover
with a located sign flip". That was wrong, and the paper's own evidence shows it. The quantity we
test is C, a difference-in-differences, and C < 0 is compatible with a sign flip and equally
compatible with none. Our 3B tier is the demonstration: C is strongly negative in every corpus
while Mixed beats Dense at *every* budget, so there is no crossover to locate. Worse, the
located-flip claim rested on the per-cell marginals of Tables 2 and 3, which §3.4 designates
descriptive — one cannot disclaim inference from a table and then put it in the title. v9 is
reframed around differential degradation throughout.

**Contributions.** (i) The first multi-seed (n=5) characterisation of the
sparse-training/deployment interaction, reported as **differential degradation** with
design-appropriate paired inference and an explicit statement of the n=5 inferential ceiling.
(ii) A **quantified decomposition** into a deployment-calibration component (37.2%, upper bound)
and a residual (~63%) that survives oracle recalibration of both arms with the sign holding 5/5.
(iii) A **within-tier in-span control** separating differential degradation from the interior
optimum, deflating the latter ~10× while leaving C intact. (iv) **Measured training cost**: arms
are step-, token- and batch-matched, and Mixed bought its robustness with **2.21% less**
wall-clock, paying 0.023 nats. (v) A **repaired, verified artifact**: the released repo could not
regenerate the paper's numbers and failed silently; it now reproduces them bit-identically to 15
significant digits (§8). (vi) Explicit negative results, withdrawn claims (Appendix B) and scope
restrictions, including the identification confound we could not close.

---

## 2. Related Work

**Sparse and block-sparse attention.** Fixed-pattern methods (Longformer, BigBird) and
streaming/eviction methods (StreamingLLM, H2O) reduce attention cost with a pattern chosen a
priori or from running statistics; block top-*k* selectors (MoBA, Quest) score blocks per query
and retain the top-*k*. We use these as *deployment-time selectors* only; none is our
contribution.

**Training under the deployment perturbation.** Matching training to the inference-time
perturbation is standard in quantisation-aware training and dropout-style robustness work, and
has been explored for attention sparsity in the block-routing line (MoBA, Lu et al.,
arXiv:2502.13189; Quest, Tang et al., ICML 2024, arXiv:2406.10774). Our contribution is not the
idea but a controlled, multi-scale, multi-seed, multi-length measurement of the trade it entails
— including the loss side, which is usually not reported. We invoke the quantisation-aware
principle generically; we cannot cite a specific source for it.

**Attention dropout and stochastic regularisation.** Our Mixed arm resamples its block mask
every optimizer step, making it a close relative of dropout (Srivastava et al., JMLR 2014)
applied to the attention map: both train under a stochastic ablation of internal pathways, and
both cost in-distribution fit while buying robustness to ablation at test time. A resampled
block mask is a structured stochastic corruption and dropout an unstructured one, so this
literature supplies the leading *alternative explanation* for everything we measure; §7.1 states
that confound in full.

**Calibration of attention.** The rival quantified in §5.3 belongs to the calibration literature:
a model trained with fewer attended keys is habituated to different softmax denominators and
attention entropies, so at a tight budget a densely trained model is simply out of calibration.
Temperature scaling is the standard minimal intervention for that class of problem and we adopt
it in its attention-logit form. We are not aware of prior work isolating this component of a
sparse-training effect.

**Conditional computation.** Our training intervention is the *complement* of the routing
literature: where that work learns a router picking a good subset of key blocks, we make the
subset **random and resampled** during training, then let an *unrelated, held-out* router pick it
at deployment.

**Long-context evaluation.** We use perplexity on held-out windows plus needle-style retrieval
(passkey, Mohtashami and Jaggi 2023; RULER NIAH and variable tracking, Hsieh et al. 2024) and
LongBench (Bai et al. 2024), reporting RULER floor controls alongside every retrieval number —
without them, token-accuracy numbers near 0.4 are uninterpretable (§5.8).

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

Two further families exist at some tiers: **Fixed** vs. **Resampled**, identical sparse
exposure at matched block budget (`nrb=31`) differing only in mask-pool size (1 versus
effectively unbounded); and **D→M10 / D→M20**, the reverse anneal, plus **M→D10**, a shorter
terminal dense anneal.

### 3.2 The training intervention, specified

All values below are read from the launcher configs in `configs/` and the training-log headers.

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

Shared across tiers and arms: learning rate 5e-4, cosine schedule, 750 warmup steps, weight decay
0.01, gradient clipping 1.0, bf16 mixed precision, DDP, initialised from scratch on the Qwen3
architecture family. Base seed 42; the 365M seed sweep is 42–46. The 3B batch is pinned at 60
sequences / 491,520 tokens per step in all 18 3B log headers, with gradient accumulation
offsetting world size, so GPU count confounds nothing; 100,000 steps gives **49.15B tokens**. The
365M logs state 20 sequences / 163,840 tokens per step, so 44,000 steps gives **7.21B tokens**,
corroborated by the 0.29-epoch figure the same headers report. An earlier compilation applied the
3B tier's tokens/step to the 365M tier and reported 21.63B; that figure is withdrawn (Appendix
B).

**Mixed's mixture.** The number of retained random blocks is drawn per step from
**nrb ∈ {63, 47, 31, 21, 11}** at block size 128 from a **10,000-mask pool**. At 8k there are 64
blocks, so nrb=63 is effectively full attention and nrb=11 the sparsest exposure. **Fixed** is the
same construction with a pool of size 1, **Resampled** with an effectively unbounded pool; masks
are drawn independently per layer.

**Training data is FineWeb only** (`data/fineweb_large/tokenized`: 12,748,481 pre-tokenized
examples at `stored_len=2048`, `pack_factor=4`, giving 3,187,120 packed 8,192-token examples). No
arXiv or PG19 text is seen during training at any tier, so **two of our three evaluation corpora
are out-of-corpus by construction**: the cross-corpus consistency of C is one in-corpus and two
out-of-corpus evaluations, not three views of the training distribution.

### 3.3 Deployment-time sparsification

At inference, attention is restricted to a top-*k* set of key blocks of size 128. We report
the **budget fraction** `k / (eval_len / 128)`; 1.0 is full attention. Six selectors appear in
the 3B sweep (`moba_topk`, `moba`, `quest`, `h2o`, `sink_local`, `sliding`) plus a
full-attention reference. All are *held out*: none was used during training. A separate
random-mask ladder exists at all three scales and is the only fully conditioned cross-scale
surface.

### 3.4 Statistics: the design is paired, and what that costs

**The statistic.** The claim is an *interaction*, not a marginal: whether the Mixed-minus-Dense
gap differs between tight and full budgets. We define

C = [log(mixed_tight) − log(dense_tight)] − [log(mixed_full) − log(dense_full)],

at budget-matched endpoints per evaluation length. C < 0 means **Dense degrades more than Mixed
when the budget is cut**. The log scale makes C invariant to each arm's absolute perplexity
level, neutralising the objection that arm-relative statistics flatter a weaker baseline.

**What C is not.** C is *differential degradation*, not a located sign flip: a negative C arises
whenever Dense's budget-induced loss exceeds Mixed's, whether or not the arms change rank. Our 3B
tier is the proof — C is strongly negative in all three corpora there (Table 4's tight-budget
deltas are far more negative than its full-attention deltas) while Mixed beats Dense at *every*
budget, so no crossover exists to be located. v8 titled itself on the crossover; v9 does not.

**The design is paired.** Dense and Mixed runs **share seed numbers** — verified in the training
logs, where `dense8k365m_s43.run.log` and `mixed8k365m_s43.run.log` both record `"seed": 43`. The
seed fixes initialisation and data order in both arms, so run *i* of Dense is matched to run *i*
of Mixed and the randomisation unit is the **seed pair**.

v8 permuted all ten runs freely over C(10,5) = 252 relabellings and reported p = 0.00794. That
test is **inadmissible**: free permutation assumes the ten runs are exchangeable across arms,
which the paired construction contradicts. The v8 p-value is withdrawn (Appendix B), along with
the margin-over-alpha framing built on it. Its own seed-forest caption already said "the pairing
here is genuine" (Figure 4 here), so v8 was internally inconsistent; v9 fixes the test, not the
caption.

**The inferential ceiling, stated before any p-value.** The design-appropriate reference
distribution is the 2^5 = 32 within-pair sign flips. Therefore:

> **At n = 5 seed pairs, no two-sided paired test can reach α = 0.05 at any effect size.**
> The two-sided floor is 2/32 = 0.0625.

This is a property of the design, not of our data; no recomputation changes it.

| scheme | p | admissible under this design? |
|---|---|---|
| unpaired, C(10,5) = 252 (v8 headline) | 0.00794 | **no** — assumes arms exchangeable |
| paired two-sided, 2^5 = 32 | 0.0625 | yes — but the floor exceeds α = 0.05 |
| paired one-sided, 2^5 = 32 | 0.03125 | yes, *if* the direction was prespecified |

We report the paired one-sided **p = 0.03125** with two flags. First, it sits **exactly on its
own floor**: it certifies only that all five pairs fell the same way, and cannot go lower at this
sample size no matter how large the effect. Second, it is admissible only if the direction is
treated as **prespecified** — ours was fixed by the hypothesis that motivated the campaign, but we
have no timestamped protocol, so **a reader may reasonably decline to grant it**, and if that
grant is withheld the admissible test is the two-sided one, which cannot clear α = 0.05.

We therefore do not lean on significance. We lean on consistency and robustness, which do not
depend on which scheme is granted: the point estimate, the per-seed sign pattern, a bootstrap
interval over seed pairs, and stability under leaving out each corpus and each evaluation length
(§5.2).

**Per-budget marginals remain descriptive only.** Corpora are not independent replicates, so the
15 marginals per length are correlated as well as uncorrected, and at n=5 the paired floors bind
here too. We label them descriptive and **draw no inference from them** — including, now, no
title. Earlier versions reported a per-cell family with Bonferroni correction; that framing is
withdrawn (Appendix B), because the verdict depended on how many cells we happened to have
measured. Where only one seed exists (all 3B arms, all controls) we report **directional**
results with no p-values, and say so at each occurrence.

### 3.5 Robustness statistics

- **Degradation ratio** = arm PPL at budget *b* over the *same arm's* full-attention PPL at that
  eval length and corpus; this removes baseline LM quality and isolates curve shape, and a ratio
  below 1.0 means sparsifying beats full attention.
- **Recovery fraction** ρ(a) = (PPL_Dense − PPL_a) / (PPL_Dense − PPL_Mixed): ρ=1 is "as robust
  as Mixed", ρ=0 "as fragile as Dense". It is degenerate wherever the denominator is small or
  reverses sign, so every recovery table excludes the loosest budget and the full-attention row.

---

## 4. Experimental Setup

### 4.1 Scales, seeds and what each tier can support

The 3B campaign (`SCALE3B_20260802`) trains Qwen3-3B-shaped models at 8k context for **49.15B
tokens / 100k steps**, seed 42, for all three arms; the 365M and 1.2B tiers come from the earlier
ladder campaigns.

**Table 1. Seed coverage by tier. Never quote a global n.**

| Tier | Dense | Mixed | M2D20 (M→D20) | Other arms |
|---|---|---|---|---|
| 365M / train-8k | **n=5** (42–46) | **n=5** (42–46, paired) | **n=5** | M→D10 n=3; Fixed/Resampled n=1 |
| 365M / train-30k | n=1 | n=1 | — | Fixed/Resampled n=1 |
| 1.2B / train-8k | n=1 | n=2 | n=2 | M→D10 n=2; D→M10/D→M20 n=1; Fixed/Resampled seed-confounded |
| 1.2B / train-30k | n=1 | n=1 | n=1 | Fixed/Resampled n=1 |
| 3B / train-8k | n=1 | n=1 | n=1 | no Fixed arm; Resampled has zero eval rows |

Result directories of the form `365m_dense_seed44_seed43` carry the **training** seed first and
the eval seed second; `*_NAN_*` checkpoints are dead runs, excluded everywhere. We enforce
throughout: **no multi-seed statement at 1.2B or 3B**; the mechanism ablation exists only at 365M
and 1.2B, the anneal-direction control only at 1.2B/train-8k, n=1 per arm.

### 4.2 Corpora and contexts

Perplexity is measured on held-out windows from **arXiv**, **FineWeb** and **PG19** at eval
lengths **8,192** (in span), **12,288** (1.5×), **16,384** (2×), **24,576** (3×) and **30,720**
(3.75×). The two primary seeded 365M ladders share checkpoint (`checkpoint-44000`, all 15),
block size (128) and evaluated-token count to within 0.006%: 48 × 8,191 = **393,168** tokens at
8k against 24 × 16,383 = **393,192** at 16k. (One token per window is dropped for next-token
prediction; the counts are matched for practical purposes but are *not* identical, and earlier
drafts wrongly said they were.) Their budget ladders — k ∈ {64, 31, 16, 8, 4} at 8k and
k ∈ {128, 64, 32, 16, 8} at 16k — span the same budget *fractions*; only the span differs, which
is what makes the in-span control of §5.5 a control rather than a separate experiment.

### 4.3 Coverage restrictions we disclose up front

- `moba_topk` is the only selector with a full five-point ladder at 8k; at 16k and 30k the
  *original* selector grid had only full / 0.25 / 0.125, and the original 16k row of our frontier
  analysis was **FineWeb-only** (10 cells); §5.6 reports the densified replacement.
- **We never aggregate the 8k / 16k / 30k rows into a single perplexity number** — they differ in
  corpus coverage, selector set and budget grid. §5.2 is a different object: it pools *the same
  statistic C* computed identically at each length.
- RULER 30k cells use n=25 examples per depth, not 50; 8k and 16k use 50 (NIAH) or 100
  (passkey), and 30k passkey uses n=50.

### 4.4 Harness validation

The seeded-ladder harness was validated twice against already-published numbers before any new
claim was drawn from it: 3B/16k/FineWeb at k=128/32/16 for all three arms reproduces to **four
decimal places**, and the 365M/16k PG19 seed-42 ladder to **~0.004%** (kernel reduction-order
noise). The *variation across k* also proves sparsity is genuinely applied rather than silently
falling back to dense — a failure mode we have hit twice, once with `--compile` omitted and once
in the released artifact itself (§8), which is why we check it explicitly.

---

## 5. Results

### 5.1 Differential degradation: sparse training trades full-attention quality for budget robustness

This is the paper's primary claim. At 365M with five paired training seeds per arm, **Dense
degrades more than Mixed when the deployment attention budget is cut**, consistently across
corpora and evaluation lengths. Descriptively the per-budget marginals also change rank at an
interior budget at this tier, but per §3.4 those marginals are descriptive and no claim rests on
them.

**In span (8k).** Campaign `SEED365M_8K_20260806`, 45/45 jobs, same checkpoints and seeds as the
16k ladder, k ∈ {64, 31, 16, 8, 4}.

**Table 2. Mixed minus Dense, 365M, eval 8,192 (in span), n=5 paired. Negative = Mixed better.
Per-budget marginals: uncorrected, descriptive only, no inference drawn (§3.4).**

| k (frac) | arXiv | FineWeb | PG19 |
|---|---|---|---|
| 64 (1.0) | +3.49% | +1.72% | +1.80% |
| 31 (0.48) | +2.60% | +1.38% | +1.27% |
| 16 (0.25) | +0.10% | +0.59% | −0.08% |
| 8 (0.125) | −3.00% | −0.63% | −2.05% |
| 4 (0.0625) | −7.04% | −2.39% | −4.41% |

**Out of span (16k).** Campaign `SEED365M_16K_20260806`, 45/45 jobs, ladder
k ∈ {128, 64, 32, 16, 8} — same budget *fractions* at twice the context.

**Table 3. Mixed minus Dense, 365M, eval 16,384 (out of span), n=5 paired. Same descriptive-only
status.**

| k (frac) | arXiv | FineWeb | PG19 |
|---|---|---|---|
| 128 (1.0) | +4.11% | −0.21% | +1.59% |
| 64 (0.5) | +3.83% | +1.06% | +1.49% |
| 32 (0.25) | +0.52% | +0.89% | +0.64% |
| 16 (0.125) | −4.71% | −1.10% | −2.32% |
| 8 (0.0625) | −10.14% | −4.21% | −6.59% |

The two tables have the same shape — a widening Mixed advantage as the budget tightens — and it
is that shape C summarises. Magnitudes are larger out of span (−10.14% versus −7.04% at the
tightest budget) but the structure does not depend on extrapolation: **differential degradation
is a property of the training scheme, not of evaluating outside the training length.**
Descriptively, the marginal rank ordering changes sign at a retained fraction of 0.125–0.25 in
3 of 3 corpora in span and 2 of 3 out of span (16k FineWeb changes sign twice). We do not test
that observation and do not claim it.

**Scale dependence, and the proof that C is not a crossover.** The 3B per-cell ladder states
the disagreement exactly.

**Table 4. Mixed minus Dense at 3B, eval 16k, per budget. n=1 seed, no error bars, directional.**

| corpus | k=128 (full) | k=62 | k=32 | k=16 | k=8 |
|---|---:|---:|---:|---:|---:|
| arXiv | −3.46% | −2.82% | −5.86% | −8.58% | −14.55% |
| FineWeb | −2.30% | −0.67% | +0.05% | −1.09% | −4.19% |
| PG19 | −5.38% | −3.93% | −3.01% | −4.14% | −7.95% |

At 3B, Mixed beats Dense at *every* budget including full attention, in all three corpora
(−2.30% to −5.38% at k=128). **There is no crossover at 3B** — no arm ever changes rank — and yet
C is strongly negative in every corpus, because the tight-budget deltas are far more negative
than the full-attention ones. That is the dissociation: differential degradation and a located
sign flip are different quantities, and the 3B tier has the first without the second. It is also
why the v8 title was indefensible.

At 365M the loose-budget marginal goes the other way on arXiv and PG19, at both spans. The tiers
therefore **disagree at loose budget** — opposite sign, both sides several percent — and we do
not know which is representative; only the tight-budget win and the deepening toward tighter
budgets replicate at both scales. Any aggregate win-count mixing budgets (§5.6) inherits this
contradiction and must be read per budget.

**Selection bias.** The statistic contrasts **hardcoded ladder endpoints** (k=64 vs k=4 in span,
k=128 vs k=8 at 16k) fixed in advance by the ladder design; the analysis script contains no
`argmin` and no "best", so the headline carries **no selection component**. That is verified from
the code, not preregistered — which is also why §3.4's prespecified-direction requirement is
something a reader may decline to grant. By contrast §5.5 *does* argmin over five correlated
budgets, and we concede the objection there.

**What we state:** at 365M, sparse-attention pretraining reduces the perplexity cost of cutting
the deployment attention budget, and does not improve — and on two of three corpora nominally
harms — full-attention perplexity. We do **not** state that "Mixed beats Dense", and no longer
state that the effect is a located crossover.

### 5.2 What the five seed pairs support

The observed statistic is unchanged by the move to paired inference (the paired decomposition is
algebraically the same estimand): pooled over 12 cells, **mean C = −7.085%**.

**Table 5. Per-seed mean C, 365M, 12 pooled cells. These five numbers are what the entire
inference rests on.**

| seed pair | mean C |
|---|---:|
| 42 | −7.019% |
| 43 | −7.098% |
| 44 | −6.380% |
| 45 | −6.362% |
| 46 | −8.565% |

**All five are negative**, spanning a 2.2-point range. A bootstrap over seed pairs (10,000
resamples) gives a **95% CI of [−7.83%, −6.50%]**, excluding zero; with five clusters this
interval is indicative rather than exact. Per §3.4 the design ceiling comes first: at n=5 the
**two-sided paired test cannot reach α = 0.05 at any effect size** (floor 0.0625). The **paired
one-sided test gives p = 0.03125**, sitting exactly on its floor and admissible only under a
prespecified direction a reader may decline to grant. Nothing below depends on granting it.

**Robustness.** The sign never flips under leaving out any single corpus or any single
evaluation length.

**Table 6. Leave-one-out stability of mean C.**

| dropped | cells | mean C |
|---|---:|---:|
| arXiv | 8 | −4.199% |
| FineWeb | 8 | −9.662% |
| PG19 | 8 | −7.392% |
| 1.0× (8,192) | 9 | −7.098% |
| 1.5× (12,288) | 9 | −6.343% |
| 2.0× (16,384) | 9 | −6.426% |
| 3.0× (24,576) | 9 | −8.471% |

The weakest configuration drops arXiv (−4.199%); the effect is not carried by any single corpus
or extrapolation ratio, and the one-sided paired p stays at its floor in every leave-one-out
variant. This is what we ask the reader to weigh: a point estimate near −7%, five of five paired
seeds negative, an interval excluding zero, and a sign that survives every leave-one-out we can
construct — none of which depends on which permutation scheme is granted.

One dilution we retain rather than remove: including the 3.0× ratio pulls the pooled mean from
−8.471% (9 cells, ≤2.0×) to −7.085% (12 cells). Excluding it *after observing that it weakens
the result* would be the selection bias we disclaim elsewhere, so the diluted number is
primary.

### 5.3 About 37% of the effect is deployment miscalibration, not sparsity

There is a rival explanation in which sparsity learns nothing structural: a model trained with
fewer attended keys is habituated to smaller softmax denominators and different attention
entropies, so under a tight deployment budget **Dense is simply out of calibration and Mixed is
not**. That account predicts the tight-budget win, the marginal rank change, the deepening with
budget tightness, and the passkey dissociation of §5.8 — the whole picture — and it is *not*
addressed by the attention-dropout control we cost in §7.1, because unstructured dropout does
not change the deployment-time attention normalisation. We tested it directly.

**Method.** We apply a scalar softmax temperature τ at evaluation time only — no training — by
rescaling the query RMSNorm gain by 1/τ. Since logits are (q·k)/√d and RoPE is a rotation (hence
linear), this scales the attention logits by exactly 1/τ. It deliberately leaves the MoBA top-*k*
block **selection** unchanged, because the gate scores are scaled by the same positive constant
and top-*k* is invariant to that; the probe therefore isolates the *calibration* of the attention
distribution from the *choice* of which blocks are attended. Both arms are granted their
oracle-optimal temperature per budget over τ ∈ {0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3, 1.45}, and
the optimum is interior, not at a grid edge. Setup: 365M, 8k, 5 seeds × 3 corpora = 15 cells,
k_full = 64, k_tight = 4, 24 windows; at τ = 1 the probe reproduces the published perplexities
exactly (18.896344592992996 at k=64; 20.42647247825297 at k=4).

**Table 7. Effect of oracle recalibration, 365M, 8k, 15 cells. Both arms recalibrated.**

| quantity | mean C |
|---|---:|
| published path (τ = 1) | **−6.889%** |
| both arms oracle-recalibrated | **−4.327%** |
| **fraction explained by calibration** | **37.2%** |

**Table 8. Per-seed, published → recalibrated.**

| seed | published | recalibrated |
|---|---:|---:|
| 42 | −7.525% | −3.818% |
| 43 | −5.844% | −3.813% |
| 44 | −5.464% | −3.714% |
| 45 | −6.809% | −4.343% |
| 46 | −8.803% | −5.945% |

The selected temperatures are identical in every one of the 15 cells: **Dense 1.00 at k=64 and
1.10 at k=4; Mixed 0.95 at k=64 and 1.05 at k=4.** Both arms need *more* flattening at the tight
budget by the same increment (+0.10), so the budget-induced shift is not itself differential;
what differs is the level, Mixed sitting a constant 0.05 sharper at both budgets. The arms
operate at different logit scales, which is what the rival predicts.

**Both readings are true.**

1. **The rival is real and material.** A single scalar per budget, fitted post hoc with no
   retraining, removes **37.2%** of the effect, so the paper cannot attribute the whole of C to
   sparsity and this draft does not. Every claim of the form "sparse training buys robustness to
   budget restriction" is reduced by roughly a third throughout: of the pooled −7.085%, the share
   attributable to something other than deployment calibration is on the order of −4.3% to
   −4.5%, and the rest is a scalar a practitioner could have tuned.
2. **The effect is not only calibration.** 63% survives an oracle-optimal, self-fitted
   temperature — a deliberately generous treatment — and **all 5 seeds remain negative**, so the
   one-sided paired sign test stays at its floor of 0.03125. Calibration does not explain the
   effect away.

**37.2% is an upper bound, not an estimate.** τ is fitted on the same windows it is scored on, so
the probe is granted strictly more information than any deployment could have. The true share is
at most this and plausibly less; fitting τ on held-out windows would convert the bound into an
estimate, is cheap, and we have not done it.

**Practitioner recommendation.** Tune this scalar. It is one number per deployment budget, needs
no retraining, and is the cheapest intervention in this paper. A practitioner who deploys a
densely trained model under a tight budget *without* tuning it will conclude that
sparse-attention pretraining is worth about a third more than it is.

Two scope notes. The probe is 365M / 8k / k=64→4 only, which is why its baseline mean C (−6.889%
over 15 cells) differs from the 12-cell pooled −7.085% of §5.2 — different cell sets, not to be
subtracted. And it speaks only to the *attention* normalisation, not the positional rival of §6.

### 5.4 The extrapolation dose-response is non-monotone

Campaign `SEED365M_EXTRAP_20260807` (**90/90 jobs, zero failures, no training**) evaluates the
*same* ten 365M checkpoints at two **new** sequence lengths, 12,288 and 24,576, at which they
had never been evaluated. Together with the existing 8,192 and 16,384 ladders this gives a
four-point dose-response in the extrapolation ratio.

**Table 9. Interaction statistic C by extrapolation ratio and corpus, 365M, n=5 paired.**

| ratio | eval len | arXiv | FineWeb | PG19 | mean C |
|---|---|---|---|---|---|
| 1.0× | 8,192 | −10.72% | −4.12% | −6.29% | −7.04% |
| 1.5× | 12,288 | −13.69% | −5.78% | −8.46% | **−9.31%** |
| 2.0× | 16,384 | −14.70% | −4.09% | −8.39% | −9.06% |
| 3.0× | 24,576 | −12.31% | **+6.27%** | −2.74% | −2.93% |

**The effect is not monotone in extrapolation ratio.** It strengthens from 1.0×, peaks around
1.5×–2.0×, and then **decays sharply at 3.0×**, where FineWeb **reverses sign outright** (+6.27%)
and PG19 falls to −2.74%, close to the ±1.6–2.4% window-resampling noise band. An earlier reading
of the partial data (1.0×–2.0× only) suggested monotone deepening; the completed 3.0× point
refutes that, and we describe the trend as monotone nowhere in this paper (we do use "monotone"
about *budget tightness*, a different axis, where it remains correct).

We report the inverted U as a finding rather than a weakness: the benefit has an **operating
range** rather than growing without bound, ending somewhere between 2× and 3× the training
length, at 365M, on these corpora. A saturation account, offered as hypothesis not result: the
advantage requires the tight budget to remain *informative*, and by 3.0× the retained context is
too small a fraction of the sequence. Three cautions: the 3.0× row is a single length and the
FineWeb reversal a single cell, so we do not know whether the decay is smooth; we have no point
between 2.0× and 3.0×; and because C is a difference of differences, a reversal there is equally
consistent with Mixed degrading and with Dense degrading less badly than expected.

### 5.5 The interior optimum, and the in-span control that deflates it

Out of span at 16k, every arm's perplexity-versus-budget curve has a deep **interior optimum**:
sparsifying beats that arm's own full attention.

**Table 10. Best interior budget versus own full attention, 365M, eval 16k, mean ± sd over 5
training seeds. Negative = sparsifying helps. The k reported is the argmin of the mean curve.**

| Arm | Corpus | best k | improvement | interior optimum in seed-runs |
|---|---|---|---|---|
| Dense | arXiv | 64 | −6.10% ± 0.31 | 5/5 |
| Dense | FineWeb | 64 | −8.76% ± 0.42 | 5/5 |
| Dense | PG19 | 64 | −7.55% ± 0.29 | 5/5 |
| Mixed | arXiv | 32 | −5.02% ± 0.24 | 5/5 |
| Mixed | FineWeb | 32 | −3.93% ± 0.36 | 5/5 |
| Mixed | PG19 | 32 | −4.44% ± 0.21 | 5/5 |

It appears in **45 of 45** seeded runs at 16k and **9 of 9** cells at 3B (n=1, directional).

**The control.** Rerunning the identical checkpoints, seeds, block size and corpora **in span**
at 8k collapses the effect by roughly an order of magnitude: the best interior budget beats full
attention by **0.00% to 0.55%**. The 16k effect is therefore mostly a **length-extrapolation
repair** — dropping distant blocks removes positions the model never learned to place — not
evidence that sparsity improves quality.

**Two concessions we make rather than argue.** (i) These in-span improvements are
**argmin-selected** over five correlated budgets and are **smaller than the ±1.6–2.4%
window-resampling noise band**; we do not defend them as effect sizes. What survives selection is
the **selection-invariant magnitude gap** between in-span (≤0.55%) and out-of-span (3.93–8.76%),
which does not depend on which budget you pick. (ii) Mean-curve and per-seed argmins are
different statistics and we label every one: for Dense/arXiv in span the per-seed argmins are
k = 31, 64, 64, 64, 64 while the mean curve's minimum is at full attention, and in-span
**Mixed's** argmin is **not** seed-stable on all corpora (FineWeb: 31, 16, 16, 16, 31). The
seed-stable-argmin claim is therefore scoped to **arXiv and PG19, 2 of 3 corpora**, and we
withdraw the earlier unqualified "5/5, perfectly reliable" phrasing.

This is a control we ran against our own most impressive number and lost; we keep it in the body
for that reason.

![U-curve across seeds](../paper/figures/fig10_ucurve_seeded.png)

*Figure 1. Perplexity versus attention budget at 16k, five training seeds per arm. The interior
minimum is present in all 45 seed-runs; the in-span version is nearly flat (≤0.55%).*



### 5.6 Variance, cross-scale replication and the densified ladder

Across-seed standard deviation of perplexity is smaller for Mixed than for Dense at matched
budget in the large majority of 16k cells — consistent with a stochastic-regularisation account
(§7.1) as much as with a sparsity one, so we report it as an observation. The random-mask ladder
is the only surface conditioned identically at 365M, 1.2B and 3B: the *tight-budget* direction
replicates at all three scales, the *loose-budget* sign does not (§5.1), and degradation ratios
deepen with scale at matched budget fraction — larger models lose proportionally more when the
budget is cut, the opposite of the "bigger models are more robust" intuition. Replacing the FineWeb-only 16k stratum with the full corpus set gives Mixed **14 of 15** cells
better than Dense at 16k (median **−3.93%**) and **12 of 15** at 30k (median **−15.15%**); these
are n=1 win counts pooled over budgets, mixing the loose and tight halves, and are not a single
effect.

![Robustness at 8k](../paper/figures/fig1_robustness_8k.png)

*Figure 2. In-span (8k) robustness curves per arm and corpus.*

![Selector transfer](../paper/figures/fig4_selector_transfer.png)

*Figure 3. Transfer across six held-out deployment selectors at 3B; ordering broadly preserved.*

![Seed forest](../paper/figures/fig5_seed_forest.png)

*Figure 4. Per-seed effects at 365M, paired across training seeds. The pairing here is genuine:
Dense and Mixed runs share seed numbers, which fix initialisation and data order in both arms.
The inference of §3.4 is the matching paired analysis over the 2^5 = 32 within-pair sign flips;
v8's unpaired permutation contradicted this caption and has been withdrawn.*

### 5.7 The 30k optima are edge minima against a collapsed baseline

At 30,720 tokens (3.75× the training length) the interior optima look spectacular and are mostly
artifacts of a pathological baseline. Full attention at 30k is badly degraded for every arm, so
*any* budget looks good against it, and the argmin sits at the **edge** of the grid — meaning the
true optimum is outside the measured range. M2D20 beats Dense in only **3 of 15** cells at 30k,
and the FineWeb full-attention cell shows the collapse directly: M2D20 33.801 versus Dense 26.860
versus Mixed 19.421. We do **not** present 30k gains as efficiency results.

### 5.8 Retrieval: a real separation, two genuine nulls, and a dissociation

**Passkey.** At 3B and 8k, Mixed reaches **0.982** exact-match against Dense's **0.390** under
**full attention** (M→D20 0.922); these are unconstrained-budget numbers. The separation is not
an artefact of sparse inference — it persists, and widens in relative terms, under budget
constraint: at 8k/k=31 Mixed scores **0.746** against Dense's **0.042**, and at 30k/k=60
Mixed **0.172** against Dense's **0.004**. **NIAH multi-key** separates in the same direction. **NIAH
multi-value** and **variable tracking** are **flat nulls at the 0.000 floor for every arm**,
which we report as nulls rather than omitting; without the RULER floor controls the near-0.4
accuracies would be uninterpretable.

**The dissociation.** The 3B Dense baseline is *healthy* — indeed the **strongest language model
of the three**: final validation loss at step 100k is Dense **2.2856** (ppl 9.83), M2D20 2.2881
(9.86), Mixed 2.3086 (10.06), with zero NaN/Inf and no loss spikes. Dense wins on LM quality and
still fails in-span budget-constrained passkey retrieval, so **LM quality and budget-constrained
retrieval robustness come apart** — inverting what was previously logged as a threat ("maybe
Dense was just broken") into a result. The calibration rival of §5.3 also predicts a passkey
dissociation and our probe did not test retrieval, so the share of this gap attributable to
miscalibration is **unknown** and we decline to guess it. *Limitation:* all `dense_3b_*.log`
files are resume logs whose earliest recorded validation is step 82,750.

![RULER floor](../paper/figures/fig6_ruler_floor.png)

*Figure 5. RULER floor controls; without them, accuracies near 0.4 are indistinguishable from
the task floor.*



![Passkey](../paper/figures/fig9_passkey.png)

*Figure 6. Passkey exact-match by arm at 3B, in span (8k) and beyond. Under full attention at 8k,
Mixed 0.982 versus Dense 0.390; the gap persists under budget constraint (k=31: 0.746 versus
0.042).*

### 5.9 Cost: throughput is a null, and Mixed trained for less

**Inference throughput is a null.** The maximum across-arm spread is **0.4988%** (0.497% under
the max-denominator convention) — inside measurement noise; arms are architecturally identical
and only the training mask differed. Theoretical selector ceilings are **1.15× at 8k** and
**1.55× at 30k**; a previously reported ~2.4× figure was measured on a contended node and is
**retracted** (Appendix B).

**Training cost.** From the 3B log headers, wall-clock per optimizer step is Dense **4432.4 ms**
(738.7 GPU-h), Mixed **4334.5 ms** (**−2.21%**, 722.4 GPU-h) and M2D20 4355.2 ms (−1.74%), at an
identical 60-sequence / 491,520-token batch and 100,000 steps / **49.15B tokens**. **Mixed bought
its robustness with 2.21% *less* compute**, paying **0.023 nats** of in-distribution validation
loss. These are wall-clock measurements on shared nodes, so the percentages are indicative; the
*matching* of steps, tokens and batch is exact.



![Efficiency](../paper/figures/fig7_efficiency.png)

*Figure 7. Measured speedups against theoretical ceilings (1.15× at 8k, 1.55× at 30k); the
earlier ~2.4× point is removed as a contended measurement (Appendix B).*

### 5.10 Mechanism: resampling the mask is part of what helps

Comparing **Fixed** (one mask for the whole run) against **Resampled** (mask redrawn each step)
at matched block budget `nrb=31` isolates mask *diversity*. Across **62 matched paired cells**,
**58 favour Resampled**, median **+1.42%** (IQR [+0.59, +3.95]), with the advantage **monotone in
budget tightness**. This is the best mechanistic evidence we have for the training-side story —
and note what it does *not* do: both arms are sparse, so it varies the **diversity** of the
corruption, not its **kind** (§7.1), and it is n=1 per arm. Nor does it speak to the
deployment-side calibration component of §5.3, which is not a training effect.

![Sampling stability](../paper/figures/fig8_sampling_stability.png)

*Figure 8. Fixed versus Resampled; the Resampled advantage grows as the budget tightens.*

### 5.11 Anneal direction, and the downstream null

The terminal dense anneal (M→D20) recovers most of Mixed's loose-budget position while giving
back part of its tight-budget robustness; recovery fractions ρ are between 0 and 1 at
intermediate budgets, with the loosest budget and the full-attention row excluded because ρ is
degenerate there (§3.5). At long context the anneal *degrades*: M2D20 wins only 3 of 15 cells at
30k (§5.7). All anneal-direction evidence is 1.2B, n=1 per arm. **Downstream tasks at 3B are a
null**: differences between arms on our LongBench-style suite are within run-to-run noise at
n=1, so the perplexity and retrieval separations do **not** currently translate into a
measurable downstream gain.

---

## 6. Mechanism: what is actually producing C

We can now name three candidate contributors and say which are measured.

**(a) Deployment-time miscalibration — measured, 37.2% (upper bound).** Dense and Mixed operate
at different attention-logit scales (Dense's oracle τ is a constant 0.05 above Mixed's at both
budgets), and cutting the budget shifts both arms' optimum by the same +0.10. A scalar applied at
eval time absorbs 37.2% of C. This is not a limitation to be listed but a component of the effect
with a number attached, and it means the sparsity story is entitled to roughly two-thirds of what
v8 claimed.

**(b) Structured stochastic corruption during training — not separated from sparsity.** Every
non-Dense arm is both sparse and stochastically corrupted. Fixed-vs-Resampled (§5.10) shows
corruption *diversity* matters but cannot vary corruption *kind* (§7.1).

**(c) Positional/RoPE augmentation — untested, and the strongest unexamined rival.** Contiguous
block deletion during training changes the realised distribution of key–query distances. That
predicts the larger out-of-span effect (§5.1), the inverted-U in extrapolation ratio (§5.4), and our per-position loss curves beyond the training length. It is addressed by **neither** the calibration probe of
§5.3 **nor** the dropout control of §7.1, and we have not tested it.

C is therefore partly a deployment-time calibration artifact and partly not, in roughly a 1:2
split, and the surviving two-thirds is not yet attributed between (b) and (c).

---

## 7. Discussion

### 7.1 Limitations

**The missing non-sparse corruption control.** Every non-Dense arm differs from Dense in **two**
ways at once: its attention is **sparse**, and it is **stochastically corrupted during training**
by a mask resampled from a pool. A generic stochastic-regularisation account resting only on the
second predicts a large share of our result set — the loose-budget cost, the inverted-U
dose-response, Resampled > Fixed, the recovery-fraction ordering, Mixed's reduced across-seed
variance — and two of our own results make it *stronger*: Mixed pays only **0.023 nats** of
in-distribution loss, a regulariser-sized cost, and uses **2.21% less** compute.

The experiment that would settle it: train **Dense + attention/key dropout** at 365M with **5
seeds**, calibrated to the same 0.023-nat deficit, through the **identical** pipeline. It needs
**no code change** — `attention_dropout` is implemented and config-exposed, guarded by
`if self.training else 0.0` — so the cost is GPU time: **~44.8 h/seed, ~224 GPU-h total**. We did
**not** run it, and the reason is not only budget: it cannot discriminate the positional rival
(§6c), and — as §5.3 shows — it could not have discriminated the calibration rival either, which a
20-minute evaluation-only probe did settle. Spending 224 GPU-h on a control addressing one of
three live rivals was the wrong ordering, and we say so. Until it or an equivalent lands, the honest statement is that this paper measures the effect of
*training under a resampled block-sparse mask* and cannot yet distinguish the sparsity of that
mask from its stochasticity.

**Other limitations, briefly.** (1) *The inferential ceiling at n=5*: the paired two-sided floor is
0.0625, above α = 0.05, and the one-sided p = 0.03125 sits on its own floor and requires a
prespecified direction we cannot document with a timestamped protocol; more seeds, not more
cells, is the only fix. (2) *37.2% is an upper bound*, because τ was fitted on the scored
windows, and *the calibration probe covers one configuration* — 365M, 8k, k=64→4 — so the
calibration share at 16k, at 3B and on retrieval is unmeasured. (3) *The positional/RoPE rival is
untested* (§6c). (4) *Seeds are per tier*: n=5 only at 365M/train-8k; 3B and all controls are
n=1, directional, no p-values. (5) *Loose-budget sign is scale-dependent* (365M vs 3B, opposite
sign) and we do not know which is representative. (6) *The 3.0× reversal is thin*: one length,
one corpus reversing, no point between 2.0× and 3.0×. (7) *In-span interior gains (0.00–0.55%)
are argmin-selected and below the ±1.6–2.4% noise band*, and *30k optima are edge minima* against
collapsed baselines, so neither is an efficiency result. (10) *Corpora are not independent
replicates*, and only FineWeb is in-corpus. (11) Endpoints are pre-specified in code, not
preregistered, and the analysis code was written alongside the data; the mitigations are the
hardcoded endpoints, the single pooled statistic, and the fact that all negatives are reported.
(12) Evaluated-token counts are matched to 0.006%, not identical; compute comparisons are
wall-clock on shared nodes, not analytic FLOPs; 3B Dense health is log-certified only from step
82,750 onward; downstream is a null. (13) *Tier token budgets differ by ~7×* (365M 7.21B, 3B
49.15B) because the tiers use different effective batch sizes, so cross-scale comparisons are
step- and context-matched, not token-matched. (14) *The published results were produced by a
two-clone hybrid* whose defect was found and repaired only after the campaign (§8).

**A retracted disclosure.** Earlier drafts disclosed a suspected **configuration mislabel** in
which some Dense checkpoints appeared to have been trained sparse. That disclosure is
**retracted**: it was a **serialization artifact**. `dense_mode` is a runtime attribute
(`enable_dense_mode()`, `model.py:285`) never serialised into a checkpoint's `config.json`, so
*every* Dense checkpoint looks sparse when that file is read in isolation — exactly what we
observed — while `configs/ladder8k/dense.json` sets `dense_mode: true` and
`sparseatt/sparse_attention.py:286` routes it to plain causal SDPA, leaving the mask pool inert.
The empirical leg fails too: the verified-healthy 3B Dense model scores 0.390 passkey EM.
Residual honesty: the config-to-checkpoint link is by `output_dir` path match rather than an
embedded run hash, and no 365M training log survives. Claims that earlier versions withdrew on
the strength of the mislabel remain withdrawn.

### 7.2 Novelty, honestly

The mechanism is intuitive, the selectors are prior art, and the training intervention is a
structured cousin of dropout. What is contributed is measurement: five paired seeds where the
literature has one, design-appropriate inference with its ceiling stated rather than hidden, a
*decomposition* removing a third of the effect from the sparsity account, three scales, four
extrapolation ratios, an in-span control that deflates our own most impressive number tenfold, a
training-cost accounting, a repaired artifact, and a full inventory of negatives. A genuinely
novel contribution beyond this would need a *learned* training-time mask policy that beats random
resampling, or a mechanistic account at the level of attention-head behaviour. We have neither.

---

## 8. Data, code and reproducibility

**The released artifact previously could not reproduce this paper. It now can. We report both.**

The published numbers were produced by a **hybrid of two clones** joined by `PYTHONPATH`:
`SparseAtt/` (the live repo, with the eval harnesses and analysis) plus `SparseAtt-baselines/`
(the MoBA model and mixed-sparsity training support). Neither alone could regenerate them, and
two capabilities missing from the released repo both failed **silently**:

1. **The deployment top-*k* budget was ignored entirely.** `eval/moba_eval.py` set
   `attention_type="moba"` and `moba_top_k`, but `Qwen3Config` had no such fields, so `from_dict`
   discarded them and `is_layer_sparse()` returned `False` for `"moba"` — every layer was built
   as plain dense attention. Measured before the fix on the published Dense seed-42 checkpoint,
   `top_k=64` and `top_k=4` returned **bit-identical** `nll = 2.896248`: the entire top-*k*
   ladder, the axis C is defined on, collapsed to one number with no error and no warning.
2. **The Mixed arm could not be trained.** `sparse_mixed_nrb_set` — which makes each mask-pool
   entry resample its sparsity level, and is therefore the definition of the Mixed arm — was
   absent from config, model and trainer, so a Mixed config run against the released repo would
   have silently trained a **fixed-nrb** model instead.

The missing pieces have been ported surgically (the clones had diverged in both directions, so a
wholesale copy would have regressed the live repo): the MoBA and ASEntmax attention modules, the
`sparse_mixed_nrb_set` / `moba_block_size` / `moba_top_k` config fields, `attention_type`
dispatch, per-pool-entry nrb resampling, and the trainer plumbing.

**Verification.** Re-running the published command with **only** `SparseAtt` on the path (no
`-baselines` anywhere), Dense seed 42, FineWeb, 48 windows:

| deploy top-*k* | published | released repo, after fix |
|---|---|---|
| 64 | 18.896344592992996 | 18.896344592992996 |
| 4 | 20.42647247825297 | 20.42647247825297 |

**Bit-identical to all 15 significant digits at both budgets.** This is the strongest
verification statement available to us: the repaired standalone repo computes exactly what the
campaign computed.

**What we do not claim.** The repair happened **after** the campaign: the results in this paper
were produced by the hybrid, not by the artifact we are releasing. The exact reproduction above
licenses us to say the two paths are the same computation; it is not a claim that the artifact
was correct when the results were generated, and it was not. For the record, the same check
*with* `-baselines` on `PYTHONPATH` gives 18.896103 at k=64 — close but **not** identical — which
is how we confirmed the published run used `SparseAtt`'s sparse attention together with
`-baselines`' MoBA, the combination now unified in one tree.

**Released.** Launcher configs; the analysis scripts, including the paired test
(`analysis/crossover_paired_test.py`) and the calibration probe
(`analysis/r2_calibration_probe.py`, `analysis/r2_merge.py`); the per-cell perplexity TSVs rather
than only compiled digests; and the training-log headers.

---

## 9. Conclusion

Sparse-attention pretraining does not make models better; it moves them along a trade, and less
far than we previously claimed. At 365M, across five paired training seeds, the sparse-trained
model **degrades less than a densely trained one when the deployment attention budget is cut**:
pooled over 12 cells, mean C = **−7.085%**, with 5 of 5 seed pairs negative, a bootstrap 95% CI
of [−7.83%, −6.50%] excluding zero, and a sign that survives dropping any corpus (worst case
−4.199%) or any evaluation length (worst case −6.343%). We state the inferential ceiling rather
than work around it: the arms share seeds, so the design is paired, and at n=5 **no two-sided
paired test can reach α = 0.05 at any effect size**. The one-sided paired test gives p = 0.03125,
exactly at its floor, and only if the direction is granted as prespecified — which a reader may
decline. The robustness above does not depend on that grant, and is what we ask to be weighed.

This is **differential degradation**, not a located crossover. Our own 3B tier separates the
two: C is strongly negative there while Mixed wins at every budget, so there is no sign flip to
locate. The v8 title claimed one, on the strength of per-cell marginals that our own methods
section disclaims inference from. That claim is withdrawn.

And roughly a third of what remains is not sparsity. Granting both arms an oracle per-budget
softmax temperature at deployment — one scalar, no retraining — removes **37.2%** of the effect,
and because τ was fitted on the scored windows that is an upper bound. Sixty-three percent
survives that generous treatment with all five seeds still negative, so calibration does not
explain the effect away; but any practitioner comparing sparse-trained against dense-trained
models under a tight budget should tune this scalar first, or credit sparsity with about a third
more than it is owed.

The effect has a measured operating range — it strengthens to 1.5×–2.0× the training length and
decays at 3.0×, is scale-sensitive at loose budget, and its most dramatic-looking manifestation,
the interior optimum, is deflated tenfold by our own in-span control. And it is still not
identified: after removing the calibration component we cannot distinguish training under a
sparse mask from training under any stochastic corruption of comparable strength, nor from the
positional augmentation induced by contiguous block deletion — the rival we now regard as the
strongest unexamined one, and which neither of our controls touches.

---

## Appendix A. Conventions

- Percentages are relative differences in perplexity: (a − b)/b × 100. "Budget fraction" is k
  divided by the number of key blocks at that evaluation length.
- **The design is paired**: Dense and Mixed share seed numbers, so permutation inference is over
  the 2^5 = 32 within-pair sign flips (two-sided floor 0.0625, one-sided 0.03125). Unpaired
  permutation over C(10,5) = 252 is **not** admissible here and is used nowhere in v9.
- C < 0 denotes **differential degradation**, not a sign flip; the two are distinct (§3.4, §5.1).
- Directional (n=1) results are labelled at every occurrence and never receive p-values; argmins
  are labelled *mean-curve* or *per-seed*; `..._seedA_seedB` directories carry the training seed
  first; `*_NAN_*` runs are excluded everywhere.

## Appendix B. Retracted and withdrawn claims

1. **Unpaired permutation test and p = 0.00794.** Withdrawn as **inadmissible**, not merely
   suboptimal: Dense and Mixed runs share seed numbers (verified in the training logs), so the ten
   runs are not exchangeable across arms and the C(10,5) = 252 relabelling scheme assumed
   exchangeability the design contradicts. Replaced by paired inference over 2^5 = 32 sign
   flips (§3.4).
2. **All margin-over-alpha rhetoric.** Withdrawn entirely: it was computed from the withdrawn
   unpaired p-value, and no margin framing is meaningful at a floor-limited sample size.
3. **A located crossover in the title, abstract and contributions.** Withdrawn as a framing error:
   C measures differential degradation, the 3B tier has C strongly negative with no crossover
   anywhere, and the located-flip claim rested on per-cell marginals §3.4 disclaims inference
   from. Reframed throughout; per-cell sign flips are retained as descriptive observations only.
4. **Full attribution of the effect to sparsity.** Reduced by 37.2%: an oracle per-budget
   softmax temperature applied at evaluation to both arms moves mean C from −6.889% to −4.327%
   (§5.3). The residual ~63% stands, with 5/5 seeds negative.
5. **Per-cell Bonferroni framing.** Withdrawn in v8 as a framing error — the family was an
   artifact of analysis granularity and would have "failed" on purely confirmatory data. Remains
   withdrawn.
6. **~2.4× inference speedup.** Measured on a contended node; retracted. Ceilings are 1.15× at
   8k and 1.55× at 30k; measured across-arm throughput spread is 0.4988%.
7. **Monotone deepening with extrapolation.** Withdrawn on completion of the 3.0× point, which
   decays and reverses sign on FineWeb (§5.4).
8. **"Argmin k=31 seed-stable in 5/5 seeds."** Scoped to arXiv and PG19 only; FineWeb's in-span
   Mixed argmins are 31/16/16/16/31. **"6/6 monotone ordering in budget"** corrected to 5/6 (16k
   FineWeb changes sign twice); **"identical evaluated-token counts"** corrected to matched
   within 0.006%.
9. **365M training-token total of 21.63B.** Withdrawn: it applied the 3B tier's 491,520
   tokens/step to a tier whose logs record 163,840. The correct total is **7.21B**
   (44,000 × 20 × 8,192), corroborated by the 0.29-epoch figure in the same headers.
10. **Dense configuration mislabel.** *Retracted as a disclosure* — a serialization artifact
    (§7.1). The 365M retrieval claims withdrawn on its basis remain withdrawn.
11. **"The released artifact reproduces the paper."** Withdrawn as stated in earlier drafts: when
    it was made it was false, and it failed silently. Replaced by the repaired-and-verified
    statement of §8, scoped to the artifact as it stands *now* and explicitly not extending
    backwards to the campaign.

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

