# Sparse-Exposure Pretraining Improves Robustness to Deployment-Time Attention Sparsity

## Abstract

Sparse attention can reduce inference cost, but imposing sparse masks only at deployment creates a train–deploy mismatch. We compare three architecturally identical Qwen3-3B models trained for 60B tokens over 100k steps with an 8k context and seed 42: **Dense**; **Mixed**, trained with block-sparse masks resampled every optimizer step; and **M2D20**, trained as Mixed for 80% of optimization and densely for the final 20%.

Within the trained span, Mixed transfers to all six held-out deployment selectors. At the tightest common 8k budget, Mixed has lower perplexity than Dense in all 18 corpus–selector cells, with a median relative reduction of 4.48% and a range of 0.31–13.32%. Under random masks—the deployment distribution most favorable to Mixed—PG19 degradation from dense deployment to a 6.25% block budget is 1.88× for Dense, 1.33× for Mixed, and 1.39× for M2D20, despite dense-deployment parity at 26.05, 25.68, and 25.56 perplexity.

Passkey exact match provides a task-level result with a verified zero floor: Mixed equals or exceeds Dense in 14 of 15 context–budget cells. At 30k, dense deployment gives zero exact match for every arm, while top-k 60 gives 0.004, 0.172, and 0.144 for Dense, Mixed, and M2D20. The associated sparse rescue is not uniform across corpora: over-sparsification eventually costs more than it repairs on arXiv, whereas PG19 remains better than dense deployment at the tightest tested budget.

M2D20 tracks Mixed at 8k but approaches Dense at 30k and exceeds Dense’s failure in the final FineWeb position bin: 451.265 versus 244.458 perplexity, while Mixed obtains 98.458. These 3B findings are single-seed observations. The only multi-seed evidence, a paired 365M study with four or five seeds per cell, shows a budget-dependent sign reversal in the Mixed advantage. Sparse-exposure pretraining is therefore promising, but the experiment cannot determine whether its effects arise from sparse exposure, per-step resampling, or their interaction.

---

# 1. Introduction

Sparse attention offers a direct means of reducing long-sequence inference cost. One practical approach is to pretrain a conventional dense model and replace full attention with a sparse selector only at deployment. This decouples deployment decisions from pretraining, but it also forces the model to operate over attention graphs it never encountered while learning.

We investigate whether exposing a model to changing sparse graphs during pretraining improves its tolerance to this mismatch. Our intervention is **sparse-exposure pretraining implemented through per-step mask resampling**. At every optimizer step, the Mixed model receives a newly sampled block-sparse attention mask. No fixed sparse pattern persists, so learned computation cannot rely on one particular sampled edge always being present. However, because no successfully trained fixed-pattern sparse control is available, the experiment cannot separate the effect of resampling from sparse exposure itself.

We compare three Qwen3-3B models with identical architecture, context length, token count, optimization length, and training seed. Dense uses full attention throughout pretraining. Mixed uses resampled block-sparse attention throughout. M2D20 uses Mixed training for the first 80% of optimization, followed by dense attention for the final 20%.

The cleanest evidence comes from evaluation within the 8k training span. At the tightest budget shared by six held-out deployment selectors, Mixed obtains lower perplexity than Dense in every evaluated selector–corpus combination: 18 wins in 18 cells. This matters because a random block-mask ladder resembles Mixed’s training intervention and is consequently the most favorable deployment distribution for that arm. Transfer to H2O, MoBA, MoBA-top-k, Quest, sink-plus-local, and sliding attention is a more general test.

Passkey retrieval provides complementary task-level evidence. At 8k dense deployment, Dense displays a recency profile: it fails for early needles and recovers only for late needles. Mixed is near ceiling across depths. Under sparse deployment, Mixed maintains exact-match retrieval across budgets where Dense collapses. Beyond the training length, moderate sparsification can even outperform dense deployment, although this result is confounded with positional extrapolation.

The observations are not uniformly favorable. M2D20 behaves similarly to Mixed within 8k but much more like Dense at 30k, and its final-position FineWeb perplexity is worse than Dense. A paired 365M study further shows that the Mixed advantage reverses sign as deployment budgets tighten. Thus sparse exposure does not yield a monotonic advantage under every selector or budget.

The evaluation campaign also identifies two integrity failures that could otherwise produce incorrect conclusions. Raw RULER token accuracy has a substantial format-only floor and is not valid retrieval evidence here; under exact match, the complete NIAH/VT family is a null. Separately, an apparent 2.4× throughput difference between training arms was caused by GPU contention and was discarded. Clean serial measurements differ by less than 0.3%, as required by the arms’ identical architecture and kernels.

## Contributions

1. **Held-out selector transfer within the trained span.** At a common 12.5% deployment budget, Mixed has lower perplexity than Dense in all 18 combinations of six held-out selectors and three corpora.

2. **A deployment-budget robustness ladder.** Under 8k random masks, Mixed and M2D20 degrade much less than Dense while retaining comparable dense-deployment perplexity.

3. **Depth-by-budget retrieval with a zero-floor metric.** Passkey exact match shows that Mixed retains retrieval across more depths, contexts, and budgets than Dense.

4. **A corpus-dependent account of 30k sparse rescue.** Moderate sparsification repairs part of the dense-deployment collapse, but over-sparsification eventually reverses this benefit, with the crossover depending on corpus.

5. **An observation about dense annealing.** M2D20 remains close to Mixed at 8k but approaches or exceeds Dense’s degradation in the far tail at 30k.

6. **Multi-seed evidence of a budget-dependent sign reversal.** A paired 365M study shows that Mixed can outperform Dense at loose budgets and underperform it at tighter budgets.

7. **An evaluation-integrity protocol.** We distinguish exact retrieval from format prediction, report the NIAH/VT null, reconcile aggregate and position-binned perplexity, test sampling stability, and discard an impossible arm-specific speed artifact.

---

# 2. Related Work

## 2.1 Sparse attention

Sparse-attention architectures replace the quadratic dense attention graph with local windows, global tokens, blocks, routing, or content-selected interactions [CITATION NEEDED: Child et al.; Beltagy et al.; Zaheer et al.]. Deployment-oriented selectors attempt to preserve useful interactions under restricted compute or cache budgets [CITATION NEEDED: H2O authors; Quest authors; MoBA authors].

Most such work focuses on selecting edges for an already trained model. Our question is complementary: whether pretraining weights under sparse exposure produces models that tolerate a wider family of deployment graphs.

## 2.2 Structured stochasticity

Dropout, stochastic depth, and structured masking can discourage reliance on individual computational paths [CITATION NEEDED: Srivastava et al.; Huang et al.]. Resampling sparse attention masks applies related stochasticity to token communication. Unlike a fixed sparse architecture, it repeatedly changes which long-range edges are available.

Our design does not establish that resampling itself causes the observed behavior. Mixed differs from Dense in both sparse exposure and mask stochasticity. A fixed-pattern sparse arm intended to separate these factors terminated at step 19,250.

## 2.3 Long-context generalization

Performance beyond the trained context can degrade because positional representations and attention logits are evaluated at relative distances absent during training [CITATION NEEDED: RoPE authors; position-interpolation authors; long-context extrapolation authors]. Local attention may sometimes improve extrapolation by excluding problematic long-distance interactions [CITATION NEEDED: local-attention extrapolation work].

This issue is central at 30k because every model in our 3B comparison was trained at 8k. Improvements from sparse deployment can reflect both tolerance to missing edges and a locality-based repair of positional extrapolation.

## 2.4 Long-context evaluation

Passkey, needle-in-a-haystack, RULER, and LongBench-style benchmarks probe different long-context capabilities [CITATION NEEDED: RULER authors; LongBench authors]. Exact-match metrics are especially important when output formatting can produce partial token overlap without successful retrieval. Our NIAH/VT results demonstrate this failure mode directly.

---

# 3. Method

## 3.1 Training arms

| Arm | Pretraining attention |
|---|---|
| Dense | Dense throughout |
| Mixed | Block-sparse throughout; mask resampled every optimizer step |
| M2D20 | Mixed for the first 80% of training, then dense for the final 20% |

All three arms use the Qwen3-3B architecture, an 8k training context, 60B training tokens, 100k optimizer steps, and seed 42. They differ only in their training attention masks.

The intervention should therefore be described as sparse-exposure pretraining implemented by stochastic resampling. The present arms do not permit separate attribution to sparse exposure and resampling.

## 3.2 Deployment masks

Evaluation includes random block masks and six structured selectors: H2O, MoBA, MoBA-top-k, Quest, sink-plus-local, and sliding attention. These structured selectors were not used during training.

For selector evaluation, the nominal budget fraction is

\[
b=\frac{\mathrm{top}\text{-}k}{L/B},
\]

where \(L\) is evaluation length and \(B\) is block size.

Random deployment masks most closely resemble Mixed’s training intervention. They therefore test the matched sparse condition but are not the most general transfer test. Held-out structured selectors provide the more demanding evidence that any learned tolerance transfers across graph-construction rules.

## 3.3 Metrics

Language modeling is measured using perplexity. We report absolute values and, where useful, the degradation ratio

\[
R=\frac{\mathrm{PPL}_{\text{sparse}}}
        {\mathrm{PPL}_{\text{dense}}}.
\]

For selector transfer, relative improvement is

\[
I=\frac{\mathrm{PPL}_{\text{Dense}}-\mathrm{PPL}_{\text{Mixed}}}
        {\mathrm{PPL}_{\text{Dense}}}.
\]

Retrieval is evaluated primarily with exact match. Raw token accuracy is retained only as a diagnostic because it has a substantial format-only floor.

## 3.4 Statistical scope

Every 3B arm uses one seed. These results are descriptive observations, not statistical evidence.

The paired 365M comparison contains four or five seeds per cell and is the only experiment supporting across-seed confidence intervals. With five seeds, a two-sided exact sign-flip test has a minimum \(p\)-value of \(1/16=0.0625\); with four seeds, the minimum is \(1/8=0.125\). Conventional \(p<0.05\) significance is therefore mathematically unattainable.

---

# 4. Experimental Setup

## 4.1 Perplexity evaluation

Perplexity ladders are evaluated on arXiv, FineWeb, and PG19 at 8k, 16k, and 30k where available. Random masks vary block budgets directly. Structured-selector experiments evaluate H2O, MoBA, MoBA-top-k, Quest, sink-plus-local, and sliding attention.

Position-binned perplexity divides each sequence into contiguous regions, allowing aggregate loss to be localized within the context.

## 4.2 Retrieval

Passkey retrieval places one target at five normalized depths. Each depth uses 100 examples at 8k and 16k and 50 examples at 30k. We report both depth-resolved exact match and the mean across depths.

The RULER-family evaluation includes NIAH multi-key, NIAH multi-value, and variable tracking. The evidence digest’s floor-control section is empty. Approximate format-floor values—0.41–0.48 token accuracy and 0.000 exact match—are reported from run logs rather than tabulated in the evidence base.

## 4.3 Downstream tasks

We evaluate 2WikiMQA, MultiFieldQA-en, NarrativeQA, and Qasper from LongBench, plus aggregate MMLU and ARC-Challenge.

## 4.4 Throughput

Throughput is measured serially with one job per GPU. This protocol replaces an earlier contended measurement that incorrectly produced an apparent arm-specific speed difference.

## 4.5 Paired smaller-scale study

A separate 365M-scale experiment compares Dense and Mixed at 30k using four or five paired seeds per cell. Relative perplexity differences are summarized with paired confidence intervals.

---

# 5. Results

## 5.1 Held-out selector transfer at 8k

The principal in-span result is transfer to six selectors absent from training. The tightest budget shared by all selectors is top-k 8, corresponding to a nominal 12.5% budget at 8k.

**Table 1. Relative perplexity reduction of Mixed versus Dense at the common top-k 8 budget.**

| Selector | arXiv | FineWeb | PG19 |
|---|---:|---:|---:|
| H2O | 6.22% | 1.70% | 6.00% |
| MoBA | 13.32% | 1.85% | 6.62% |
| MoBA-top-k | 13.07% | 1.85% | 6.59% |
| Quest | 10.12% | 1.45% | 5.80% |
| Sink+Local | 4.43% | 0.47% | 4.13% |
| Sliding | 4.53% | 0.31% | 4.04% |

Mixed has lower perplexity in all 18 cells. Across those cells, the median relative improvement is 4.48%, with a range from 0.31% for FineWeb sliding attention to 13.32% for arXiv MoBA.

The absolute values show that the result is not created by one anomalous baseline.

**Table 2. Absolute perplexity at top-k 8 for held-out selectors.**

| Corpus | Selector | Dense | Mixed | M2D20 |
|---|---|---:|---:|---:|
| arXiv | H2O | 16.952 | 15.898 | 15.958 |
| arXiv | MoBA | 16.117 | 13.970 | 13.975 |
| arXiv | MoBA-top-k | 16.040 | 13.943 | 13.952 |
| arXiv | Quest | 15.289 | 13.741 | 13.785 |
| arXiv | Sink+Local | 15.534 | 14.846 | 14.858 |
| arXiv | Sliding | 15.422 | 14.724 | 14.703 |
| FineWeb | H2O | 10.866 | 10.681 | 10.705 |
| FineWeb | MoBA | 10.620 | 10.424 | 10.434 |
| FineWeb | MoBA-top-k | 10.620 | 10.423 | 10.432 |
| FineWeb | Quest | 10.566 | 10.413 | 10.424 |
| FineWeb | Sink+Local | 10.546 | 10.496 | 10.497 |
| FineWeb | Sliding | 10.491 | 10.458 | 10.442 |
| PG19 | H2O | 29.499 | 27.730 | 27.905 |
| PG19 | MoBA | 28.302 | 26.428 | 26.559 |
| PG19 | MoBA-top-k | 28.285 | 26.420 | 26.556 |
| PG19 | Quest | 27.848 | 26.234 | 26.370 |
| PG19 | Sink+Local | 28.328 | 27.159 | 27.236 |
| PG19 | Sliding | 28.127 | 26.991 | 27.010 |

M2D20 is generally close to Mixed at 8k. It is occasionally slightly better, as for FineWeb sliding, but usually slightly worse. At this length, the final dense phase does not erase the observed sparse-deployment tolerance.

## 5.2 Random block-mask ladders

Random masks provide the condition most closely matched to Mixed’s training exposure and should be interpreted accordingly.

**Table 3. PG19 perplexity at 8k under random block masks.**

| Deployment | Dense | Mixed | M2D20 |
|---|---:|---:|---:|
| Dense | 26.054 | 25.676 | 25.560 |
| Top-k 31 | 29.746 | 26.219 | 26.407 |
| Top-k 16 | 35.228 | 27.615 | 28.091 |
| Top-k 8 | 42.139 | 30.291 | 31.136 |
| Top-k 4 | 49.023 | 34.144 | 35.528 |
| Top-k 4 / dense ratio | 1.88× | 1.33× | 1.39× |

Dense-deployment perplexity is closely matched. As the budget tightens, the curves separate: Dense’s relative degradation is substantially larger than that of Mixed or M2D20.

The observation repeats on other corpora. On arXiv, dense-deployment perplexity is 12.980, 13.006, and 12.907 for Dense, Mixed, and M2D20; at top-k 4 it is 38.468, 22.609, and 23.867. On the FineWeb validation set, dense values of 10.271, 10.368, and 10.314 become 17.903, 13.658, and 14.206.

These random-mask results are consistent with the held-out selector sweep, but the latter provides broader evidence because its graph-construction rules were absent from training.

## 5.3 Passkey retrieval across depth and budget

Passkey exact match has a verified zero floor and provides the clearest task-level observation.

**Table 4. Mean passkey exact match over five needle depths.**

| Context | Deployment | Dense | Mixed | M2D20 |
|---|---|---:|---:|---:|
| 8k | Dense | 0.390 | 0.982 | 0.922 |
| 8k | Top-k 31 | 0.042 | 0.746 | 0.636 |
| 8k | Top-k 16 | 0.004 | 0.486 | 0.468 |
| 8k | Top-k 8 | 0.000 | 0.146 | 0.142 |
| 8k | Top-k 4 | 0.000 | 0.054 | 0.044 |
| 16k | Dense | 0.038 | 0.400 | 0.398 |
| 16k | Top-k 64 | 0.040 | 0.498 | 0.400 |
| 16k | Top-k 32 | 0.008 | 0.318 | 0.256 |
| 16k | Top-k 16 | 0.000 | 0.114 | 0.046 |
| 16k | Top-k 8 | 0.000 | 0.026 | 0.000 |
| 30k | Dense | 0.000 | 0.000 | 0.000 |
| 30k | Top-k 120 | 0.000 | 0.048 | 0.088 |
| 30k | Top-k 60 | 0.004 | 0.172 | 0.144 |
| 30k | Top-k 30 | 0.000 | 0.052 | 0.020 |
| 30k | Top-k 15 | 0.000 | 0.020 | 0.012 |

Mixed equals or exceeds Dense in 14 of 15 cells, with a three-way zero tie at 30k dense deployment.

### Depth structure at 8k

At dense deployment, Dense exact match is 0.000 at depth 0.3 and 0.060 at depth 0.5, then rises to 0.930 at depth 0.7 and 0.960 at depth 0.9. Mixed scores 1.000, 0.980, 1.000, and 1.000 at those depths.

Thus Dense has a recency-shaped retrieval profile at the trained length, whereas Mixed is at or near ceiling across positions. The 8k dense-deployment difference—0.390 versus 0.982 when averaged across depths—is an in-span full-attention capability difference. It is not itself evidence of robustness to deployment sparsity.

Sparse deployment provides the mismatch comparison. At 8k top-k 31 and depth 0.9, Dense scores 0.030 while Mixed and M2D20 both score 0.990. Averaged across depths, the same budget gives 0.042, 0.746, and 0.636.

### Beyond 8k

Dense’s late-depth recovery does not persist beyond the training length. At 16k dense deployment, Dense is 0.000 at depth 0.7 and 0.190 at depth 0.9. Mixed obtains 0.800 and 0.670, while M2D20 obtains 0.830 and 0.810.

At 16k top-k 64, Mixed scores 0.350 at depth 0.3 and 0.540 at depth 0.5, versus 0.000 for Dense at both depths. Mixed’s mean exact match at top-k 64 is 0.498, exceeding its own dense-deployment value of 0.400.

At 30k, every arm scores zero under dense deployment. Moderate sparsification restores nonzero retrieval for Mixed and M2D20: top-k 60 gives 0.172 and 0.144, compared with 0.004 for Dense. Tightening further reduces retrieval again.

These results reproduce a U-shaped budget response on a task metric with a genuine zero floor. Because 30k is beyond the training length, however, the result mixes sparse-deployment tolerance with length extrapolation.

## 5.4 The 30k U-curve is corpus-dependent

Sparse deployment often repairs part of the 30k dense-attention collapse, but this repair is not uniform and does not persist under arbitrarily tight budgets.

**Table 5. Random-mask perplexity at 30k. PG19 uses the 12-window evaluation.**

| Corpus | Arm | Dense | Top-k 120 | Top-k 60 | Top-k 30 | Top-k 15 |
|---|---|---:|---:|---:|---:|---:|
| arXiv | Dense | 29.273 | 18.577 | 19.493 | 24.718 | 32.174 |
| arXiv | Mixed | 21.872 | 16.053 | 15.549 | 17.068 | 20.151 |
| arXiv | M2D20 | 27.280 | 18.795 | 17.071 | 18.046 | 21.124 |
| PG19 | Dense | 66.328 | 35.903 | 32.888 | 37.477 | 43.671 |
| PG19 | Mixed | 43.636 | 31.948 | 29.028 | 29.674 | 31.935 |
| PG19 | M2D20 | 63.266 | 39.345 | 32.022 | 31.098 | 33.167 |

On arXiv, moderate sparsification improves Dense from 29.273 to 18.577 at top-k 120, but tightening to top-k 15 raises perplexity to 32.174—worse than Dense’s own dense deployment. For Mixed, top-k 60 is best at 15.549; top-k 15 rises to 20.151 but remains slightly better than its dense value of 21.872.

PG19 has a different crossover. Even the tightest top-k 15 budget remains substantially better than dense deployment for all three arms: Dense improves from 66.328 to 43.671, Mixed from 43.636 to 31.935, and M2D20 from 63.266 to 33.167.

The defensible generalization is therefore: at 30k, sparsification repairs the dense-deployment collapse up to a corpus- and arm-dependent point. Beyond that point, removing further edges adds enough damage to offset the repair. Whether the curve crosses above the dense baseline depends on the corpus.

Tight structured local selectors also cause the arms to converge. At 30k with sink-plus-local top-k 30, PG19 perplexities are 25.460, 25.102, and 25.070 for Dense, Mixed, and M2D20. On arXiv they are 12.530, 12.483, and 12.434; on FineWeb, 10.364, 10.468, and 10.419. This convergence is consistent with a locality or RoPE-extrapolation explanation shared across arms.

## 5.5 Dense annealing and far-tail behavior

M2D20 generally tracks Mixed at 8k. At 30k dense deployment, however, it is much closer to Dense than to Mixed. Aggregate PG19 perplexities are 66.100 for Dense, 43.565 for Mixed, and 63.164 for M2D20. On FineWeb they are 26.860, 19.421, and 33.801.

Position bins show where the difference emerges.

**Table 6. FineWeb position-binned perplexity at 30k under dense deployment.**

| Token positions | Dense | Mixed | M2D20 |
|---|---:|---:|---:|
| 1–3,840 | 10.148 | 10.215 | 10.156 |
| 3,841–7,680 | 9.480 | 9.619 | 9.558 |
| 7,681–11,520 | 10.247 | 10.305 | 10.201 |
| 11,521–15,360 | 13.012 | 12.087 | 12.361 |
| 15,361–19,199 | 19.270 | 14.702 | 21.469 |
| 19,200–23,039 | 37.664 | 21.965 | 62.045 |
| 23,040–26,879 | 119.020 | 52.003 | 231.561 |
| 26,880–30,719 | 244.458 | 98.458 | 451.265 |

The arms are similar early in the sequence. M2D20 begins separating after the training span and exceeds Dense in the final bins. This is an observation from one seed, not evidence that dense annealing causally removes robustness.

One hypothesis is that the final dense phase encourages behavior that remains effective within 8k but extrapolates poorly when full attention exposes the model to unseen relative positions. Other explanations, including seed variation or optimization trajectory effects, remain viable.

## 5.6 Multi-seed evidence: budget-dependent sign reversal at 365M

The paired 365M study provides the only statistical evidence in the campaign. Positive relative improvement means lower perplexity for Mixed; negative values favor Dense.

**Table 7. Selected paired effects at 30k.**

| Corpus | Selector | Top-k | \(n\) | Dense | Mixed | Mixed improvement | 95% CI |
|---|---|---:|---:|---:|---:|---:|---:|
| FineWeb | Quest | 240 | 4 | 35.555 | 30.899 | +13.1% | [+10.7%, +16.0%] |
| FineWeb | Quest | 120 | 4 | 29.721 | 26.628 | +10.3% | [+7.8%, +13.3%] |
| FineWeb | Quest | 60 | 4 | 21.781 | 22.021 | −1.1% | [−3.8%, +0.5%] |
| FineWeb | Quest | 30 | 4 | 19.501 | 20.225 | −3.7% | [−5.6%, −2.3%] |
| PG19 | Dense | 240 | 5 | 72.571 | 67.888 | +6.4% | [+5.6%, +7.3%] |
| PG19 | H2O | 120 | 5 | 55.977 | 55.205 | +1.4% | [+0.7%, +2.1%] |
| PG19 | H2O | 60 | 5 | 47.277 | 48.714 | −3.0% | [−3.8%, −2.4%] |
| PG19 | H2O | 30 | 5 | 46.320 | 47.133 | −1.8% | [−2.7%, −1.0%] |
| PG19 | Sink+Local | 120 | 5 | 64.947 | 61.425 | +5.4% | [+3.6%, +7.2%] |
| PG19 | Sink+Local | 60 | 5 | 47.177 | 49.773 | −5.5% | [−7.9%, −2.7%] |
| PG19 | Sink+Local | 30 | 5 | 44.967 | 45.685 | −1.6% | [−2.6%, −0.6%] |
| arXiv | Sliding | 60 | 4 | 23.642 | 26.289 | −11.2% | [−13.9%, −8.7%] |

The multi-seed evidence strongly supports a budget-dependent sign reversal rather than a universal Mixed advantage. On FineWeb with Quest, Mixed improves perplexity by 13.1% at top-k 240 and 10.3% at top-k 120, but is worse by 3.7% at top-k 30. PG19 shows a similar reversal for H2O and sink-plus-local.

Confidence intervals summarize paired variation, but they should not be converted into conventional significance claims. With the available seeds, exact two-sided testing cannot attain \(p<0.05\).

## 5.7 NIAH and variable tracking are null results

Across every evaluated NIAH multi-key, NIAH multi-value, and variable-tracking cell, exact match is 0.000 for all arms. There are no exceptions across the evaluated contexts, budgets, and depths.

Token accuracy is nonzero but does not indicate retrieval. At 8k, NIAH multi-value token accuracy ranges from 0.474 to 0.491 for Dense, 0.471 to 0.484 for Mixed, and 0.467 to 0.484 for M2D20, while exact match remains zero throughout.

This null is useful. It shows that the task configurations do not separate the arms and that raw token accuracy would create a false appearance of capability. The positive retrieval evidence in this campaign comes from passkey exact match, not RULER token overlap.

## 5.8 Downstream tasks

**Table 8. LongBench results.**

| Task | Examples | Dense | Mixed | M2D20 |
|---|---:|---:|---:|---:|
| 2WikiMQA | 200 | 9.595 | 9.349 | 9.662 |
| MultiFieldQA-en | 150 | 12.638 | 11.835 | 12.129 |
| NarrativeQA | 200 | 0.953 | 1.082 | 1.000 |
| Qasper | 200 | 6.209 | 6.478 | 5.990 |

No arm leads every task. Dense is highest on 2WikiMQA and MultiFieldQA-en; Mixed is highest on NarrativeQA and Qasper.

**Table 9. Aggregate MMLU and ARC-Challenge.**

| Task | Shots | Dense | Mixed | M2D20 |
|---|---:|---:|---:|---:|
| MMLU | 0 | 0.2552 | 0.2531 | 0.2513 |
| MMLU | 5 | 0.2533 | 0.2623 | 0.2657 |
| ARC-Challenge accuracy | 0 | 0.3319 | 0.3464 | 0.3524 |
| ARC-Challenge normalized | 0 | 0.3498 | 0.3660 | 0.3660 |
| ARC-Challenge accuracy | 25 | 0.3652 | 0.3524 | 0.3532 |
| ARC-Challenge normalized | 25 | 0.3814 | 0.3976 | 0.3968 |

These single-seed measurements do not show a large general-knowledge penalty from sparse-exposure pretraining, but they are compatibility checks rather than statistical comparisons.

---

# 6. Interpretation and Possible Mechanisms

## 6.1 Redundant communication

Changing the sparse graph each optimizer step may discourage reliance on individual attention edges. A model could respond by distributing information over multiple tokens, layers, or communication paths.

This hypothesis is consistent with Mixed’s lower in-span degradation and its ability to retrieve passkeys under budgets where Dense reaches zero exact match. It is not directly demonstrated: the experiments do not measure path redundancy, edge sensitivity, or representation transport.

## 6.2 Sparse exposure versus resampling

The behavioral difference cannot be attributed specifically to resampling. Mixed differs from Dense in both sparse exposure and per-step stochasticity. A fixed sparse control would be necessary to distinguish:

- robustness caused by seeing missing edges during training;
- robustness caused by changing which edges are missing;
- an interaction between the two.

Because the intended control terminated at step 19,250, all three explanations remain compatible with the data.

## 6.3 Locality and positional extrapolation

The 30k U-curves and convergence under tight local selectors are consistent with a locality or RoPE-extrapolation explanation. Dense attention exposes models trained at 8k to relative positions never encountered during training. Moderate sparsification may remove harmful interactions at those distances. Excessive sparsification then removes useful interactions as well.

This produces a corpus-dependent crossover. On arXiv, Dense top-k 15 becomes worse than dense deployment. On PG19, the same tight budget remains substantially better. The optimal balance between excluding extrapolative interactions and preserving context therefore depends on the corpus and arm.

## 6.4 Dense annealing

M2D20’s 8k behavior resembles Mixed, while its 30k dense-deployment behavior resembles Dense and can be worse in the far tail. This is consistent with—but does not establish—the hypothesis that the final dense phase shifts the model toward computations that work within the trained span but extrapolate poorly.

Multiple anneal durations, intermediate checkpoints, and replicated seeds are required before making a causal claim.

## 6.5 Robustness as a curve

The 365M sign reversal shows that robustness cannot be summarized by one sparse-versus-dense comparison. It is a response surface over:

- training intervention;
- deployment budget;
- selector;
- corpus;
- context length;
- model scale.

A useful deployment study should report full budget curves and absolute perplexity, not only the best sparse point or a ratio to a potentially collapsed dense baseline.

---

# 7. Measurement Validity and Evaluation Integrity

## 7.1 Retrieval floors

The RULER floor-control section in the evidence digest is empty. Approximate floor values of 0.41–0.48 token accuracy and 0.000 exact match come from run logs and are not tabulated measurements in the digest.

This distinction does not change the observed NIAH/VT null: exact match is 0.000 in every measured cell. It does require that future reporting regenerate and publish the missing needle-removed controls.

## 7.2 Aggregate reconciliation

For 30k FineWeb dense deployment, perplexity reconstructed from position bins exactly matches aggregate perplexity.

| Arm | From bins | Aggregate | Relative error |
|---|---:|---:|---:|
| Dense | 26.860 | 26.860 | 0.000% |
| Mixed | 19.421 | 19.421 | 0.000% |
| M2D20 | 33.801 | 33.801 | 0.000% |

This verifies that the reported far-tail values and aggregate measurements use consistent accounting.

## 7.3 Sampling stability

The 30k PG19 random ladder was evaluated using both 12 and 24 windows. Shifts range from −1.6% to +2.4%.

For dense deployment, Dense changes from 66.328 to 67.949, Mixed from 43.636 to 43.273, and M2D20 from 63.266 to 63.269. Rankings remain unchanged. Any table or figure using these measurements must label which window count is reported.

## 7.4 Selector execution

Selector evaluation requires compilation; otherwise the attention implementation silently executes densely. The reported selector results use compilation. The random-mask evaluation passes its block mask explicitly and was not affected.

## 7.5 Throughput null

Because all arms share architecture, kernels, and tensor shapes, their weights cannot produce a meaningful arm-specific throughput difference.

**Table 10. Clean serial throughput at 8k dense deployment.**

| Arm | Tokens/s |
|---|---:|
| Dense | 47,794 |
| Mixed | 47,889 |
| M2D20 | 47,919 |

The spread is below 0.3%. An earlier apparent 2.4× difference was a GPU-contention artifact and is discarded. Efficiency figures must use the serial measurements from the clean table, not the contended data currently read by the figure generator.

Deployment masks can affect throughput and memory, but this is a property of deployment density and the kernel—not of which training arm supplied the weights.

---

# 8. Limitations

## 8.1 Single-seed 3B comparison

All 3B arms use seed 42. The selector sweep, random ladders, passkey results, and M2D20 far-tail collapse are descriptive observations from matched runs. Their size does not substitute for replication.

## 8.2 Statistical resolution

The 365M cells contain four or five paired seeds. The minimum exact two-sided \(p\)-values are consequently 0.125 and 0.0625. Confidence intervals are appropriate summaries, but conventional \(p<0.05\) claims are impossible with this design.

## 8.3 Length-generalization confound

Every arm was trained at 8k. Evaluation at 16k and 30k mixes deployment robustness with positional extrapolation. The convergence of all arms under tight local selectors indicates that part of the apparent sparse benefit is shared across training conditions and is consistent with a locality-based repair.

The 8k selector and random-mask results are the cleanest tests of train–deploy attention mismatch.

## 8.4 Unresolved attribution

The design does not separate stochastic resampling from sparse exposure. The fixed-pattern arm that would have provided this contrast ended at step 19,250. The title and conclusions therefore attribute the intervention only to sparse-exposure pretraining, noting that resampling is its implementation in this experiment.

## 8.5 One annealing schedule

M2D20 tests only a final 20% dense phase. No shorter or longer anneals and no checkpoint-resolved transition measurements are available. Its far-tail behavior identifies a risk but not its cause or onset.

## 8.6 Retrieval scope

Passkey uses one prompt format. Each 8k and 16k depth uses 100 examples, while each 30k depth uses 50. Alternative prompts, values, distractors, and decoding settings were not measured.

The NIAH/VT null applies to the evaluated configurations. It does not establish that all implementations of those task families are uninformative.

## 8.7 Systems scope

The serial efficiency study does not constitute a full serving benchmark. It does not evaluate all hardware platforms, batch sizes, generation workloads, or cache-management strategies.

---

# 9. What Would Most Strengthen This Work

First, replicate all three 3B arms over multiple paired seeds. This is necessary to establish the reliability of the selector-transfer observation, passkey effect, and M2D20 far-tail behavior.

Second, successfully train a fixed-pattern sparse control. Comparing Dense, fixed sparse, and resampled sparse pretraining would isolate sparse exposure from graph stochasticity.

Third, train matched arms directly at longer contexts. An 8k-versus-30k training design would separate deployment sparsity from positional extrapolation. Controlled positional-scaling interventions would further test the locality/RoPE hypothesis.

Fourth, sweep dense-anneal duration and evaluate intermediate checkpoints. This would determine whether the transition from Mixed-like to Dense-like far-tail behavior is gradual or abrupt.

Fifth, regenerate and publish the missing floor-control table. Passkey should also be repeated across prompt formats and target distributions using exact-match scoring.

Sixth, test the proposed redundancy mechanism directly through edge-ablation sensitivity, information-path multiplicity, and representation recovery under changing masks.

Finally, regenerate efficiency figures from the serial data and evaluate serving performance while holding architecture, deployment mask, kernel, batch size, and hardware allocation fixed.

---

# 10. Conclusion

Sparse-exposure pretraining, implemented here with per-step block-mask resampling, produces substantial single-seed differences in deployment robustness at 3B scale. Within the trained 8k span, Mixed has lower perplexity than Dense in all 18 held-out selector–corpus cells at the tightest common budget. Random-mask ladders and passkey exact match show the same qualitative pattern.

The result is not universal. At 30k, sparsification repairs dense-deployment collapse only up to a corpus-dependent point. M2D20 tracks Mixed at 8k but approaches or exceeds Dense’s far-tail degradation at 30k. The paired 365M study supplies strong multi-seed evidence that the direction of the Mixed effect reverses with deployment budget.

The defensible conclusion is therefore conditional: sparse-exposure pretraining can improve tolerance to deployment-time attention sparsity, but the outcome depends on budget, selector, corpus, context, and scale. Multi-seed 3B replication, a fixed-sparse control, and length-matched training are required to establish generality and mechanism.

---

# Appendix A. Figure Captions

**Figure 1: Random-mask deployment robustness at 8k.** Perplexity across random block budgets on PG19, FineWeb, and arXiv. This deployment distribution most closely matches Mixed’s training exposure and should be interpreted alongside held-out selector transfer.

**Figure 2: Context scaling and corpus-dependent sparse rescue.** Perplexity across budgets at 8k, 16k, and 30k. Moderate sparsification can repair dense-deployment collapse beyond the training span, but over-sparsification reverses the gain. The crossover is corpus-dependent.

**Figure 3: Position-localized 30k degradation.** Position-binned FineWeb perplexity under dense deployment. M2D20 remains close to the other arms early but reaches 451.265 in the final bin, versus 244.458 for Dense and 98.458 for Mixed.

**Figure 4: Transfer to held-out structured selectors.** Absolute perplexity under H2O, Quest, sliding, MoBA, and sink-plus-local attention. At the common top-k 8 budget, Mixed outperforms Dense in all evaluated selector–corpus cells.

**Figure 5: Paired 365M effects.** Relative perplexity improvement of Mixed over Dense with paired 95% confidence intervals. The effect changes sign with deployment budget. Exact testing cannot attain \(p<0.05\) with four or five seeds.

**Figure 6: Passkey exact match by depth and budget.** Mixed retains retrieval across more positions and deployment budgets. The 8k dense-deployment gap is an in-span capability difference rather than a sparsity-robustness comparison.

**Figure 7: Serial throughput null.** Throughput versus deployment density using one job per GPU. The arms overlap because architecture and kernels are identical. The figure must be regenerated from the clean serial measurements.

**Figure 8: Sampling stability.** Comparison of 30k PG19 perplexity using 12 and 24 windows. Shifts range from −1.6% to +2.4%, with rankings preserved.

[Turn 2]
[Message]
IMPORTANT — PARTIAL RETRACTION OF CONSTRAINT 7, AND NOTICE OF INCOMING DATA.

# Constraint 7 is retracted as written.
I told you: "Stochastic resampling vs. mere sparse exposure cannot be separated — the arm that would have separated them died at step 19,250." That is true **only at 3B**. It is FALSE for the study as a whole.

At **1.2B and 365M** there are both a `Fixed` arm (a STATIC sparse pattern held constant throughout training) and a `Resampled` arm (pattern resampled every optimizer step). Their difference isolates exactly the resampling-vs-sparse-exposure question. Verified examples, 1.2B trained at 30k, random masks (Dense / Fixed / Resampled):
  pg19  30720 top-16:  32.965 / 24.657 / 22.845
  pg19  30720 top-31:  27.194 / 20.902 / 20.165
  pg19  30720 top-60:  22.697 / 18.559 / 18.300
  arxiv 30720 top-16:  29.445 / 19.068 / 17.112
  arxiv 30720 top-31:  21.225 / 14.395 / 13.649
Resampled beats Fixed in every one of these cells, and the margin widens as the budget tightens — which is the signature you would predict if per-step resampling is the active ingredient rather than sparse exposure alone.

So: **do not write that the mechanism question is unanswerable.** The correct framing is that it is unresolved *at 3B*, and directly addressed at smaller scale. Rewrite the corresponding limitation accordingly.

# Also retracted: the study is not 3B-only.
PAPER_CONTEXT.txt is the **3B campaign only**. The full study spans **365M, 1.2B and 3B**, roughly 31,500 eval rows across 90 distinct (scale, train-context, arm, seed) identities. Arms you have not been told about include, at 1.2B: `Fixed`, `Fixed50`, `Resampled`, `Resampled50`, `Resampled65`, `MoBA`, `MoBA-m`, `Pool10`, `R->D`, and critically **`D->M10` / `D->M20` — the REVERSE anneal (dense first, then a sparse anneal)**, which is the natural control for the whole M->D anneal story. At 365M there are 5 training seeds across Dense / Mixed / M->D10 / M->D20 plus `Fixed`, `Fixed-s1`, `Fixed-s2`, `MoBA` and `Resampled`.

A dedicated agent is compiling a verified cross-scale brief right now (`CROSS_SCALE_CONTEXT.txt`), covering: the Fixed-vs-Resampled mechanism ablation, the M->D vs D->M anneal-direction control, cross-scale consistency of each headline claim, and the multi-seed inventory.

# What to do now
Finish your current draft, but:
1. Do not assert that resampling and sparse exposure are inseparable — say it is unresolved at 3B and addressed at smaller scale, pending the cross-scale numbers.
2. Do not describe the work as a single-scale 3B study. Frame it as a multi-scale study whose 3B tier is single-seed.
3. **Structure the paper so a scaling section and a mechanism-ablation section can be dropped in** — leave clearly marked placeholders rather than writing around their absence.
4. One caution for when the brief arrives: some 1.2B runs were **trained at 30k**, not 8k. For those, 30k evaluation is IN-span and says nothing about length extrapolation. Never pool train8k and train30k rows.

I will send the compiled brief when it is ready and ask you to revise.

[Response]
Understood. The revision will:

- Frame the work as multi-scale, with a single-seed 3B tier.
- State that Fixed vs. Resampled is unresolved only at 3B and directly tested at smaller scales.
- Add placeholders for **Cross-Scale Results** and **Mechanism/Anneal Ablations**.
- Reserve conclusions about resampling and anneal direction until the verified brief arrives.
- Keep train-8k and train-30k experiments strictly separated when interpreting 30k evaluation.
- Avoid presenting the current 3B context as the complete study.
