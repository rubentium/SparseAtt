# Response to Review

- **B1–B7: Accept.** Corrected row counts, budget counts, train-30k within-arm controls, 3B checkpoint status, tight-budget summary, and passkey win count.
- **B8: Reject.** Each occurrence states that \(p<0.05\) is unattainable, as required.
- **C1–C9: Accept.** Monotonicity is restricted to random-mask ladders; pooled strata are disclosed; provenance caveats are added; anneal asymmetry is promoted.
- **D1–D4, D7–D8: Accept.** Added 1.2B passkey, retrieval U-curve, Dense’s length-limited recency result, D→M dose response, pending evaluation status, and application of sampling variation.
- **D5: Reject as a substantive claim.** P6 makes the relevant 365M Dense retrieval checkpoint unsafe; the apparent Fixed-over-Dense result is disclosed but not used.
- **D6: Reject.** The source does not support “within ~2% at every position”; several 8k bins differ by more than 2%.
- **E1–E7: Accept or partially accept.** Results are reordered around novelty, failures are consolidated, figure provenance is clarified, and derived quantities must be recomputed from cell tables.
- **F: Agree.** The 3B/train-8k arXiv attribution was already correct.

---

# Training Attention Graphs for Deployment Robustness: Sparse Exposure, Resampling, and Anneal Asymmetry Across Scale

## Abstract

Deploying a densely pretrained language model with sparse attention changes its computational graph after training. We study how sparse-attention exposure, per-step graph resampling, and the direction of dense–sparse training transitions affect robustness to inference-time attention budgets. The experiments span 365M, 1.2B, and 3B models trained at 8k or 30k context.

The central annealing result is asymmetric. At 1.2B, models trained sparsely for most of pretraining and densely for the final 10–20% retain 0.87–0.94 of the Dense-to-Mixed robustness gap at 7 of 9 nondegenerate deployment budgets. Models trained densely for most of pretraining and sparsely at the end recover only 0.03–0.61 and never reach the sparse-majority arms. A longer terminal sparse phase improves recovery at all 9 budgets, but its ceiling remains below sparse-majority training. Robustness therefore tracks the majority training regime more than the final phase.

A Fixed-versus-Resampled ablation isolates mask stochasticity at smaller scales. Across 62 fully conditioned evaluation conditions, 58 favor Resampled, with a median advantage of 1.42%. This omnibus count spans separately reported train-8k and train-30k strata and is not an inferential pooled estimate. Within all three in-span random-mask ladders, the Resampled advantage grows as the budget tightens; at the tightest pooled budget fraction of 0.0625, the median advantage is 7.90%. Every relevant checkpoint pair is single-seed. An independently config-verified 1.2B comparison places Fixed strictly between Dense and Resampled on selection-agnosticism and shows passkey exact match of 0.01, 0.93, and 0.79 for Dense, Resampled, and Fixed under native attention.

The underlying deployment-robustness effect agrees quantitatively across scale. At the tightest shared in-span FineWeb budget, Dense perplexity degrades by 1.732×, 1.743×, and 1.743× at 365M, 1.2B, and 3B, while Mixed degrades by 1.318×, 1.275×, and 1.317×. At 3B, sparse-trained arms beat Dense in all 18 held-out selector–corpus cells. Mixed strictly exceeds Dense in 14 of 15 passkey context–budget cells and ties it in the fifteenth.

An earlier framing that terminal dense annealing globally destroys robustness is retracted. The large damage is confined to far-out-of-span full-attention deployment at 1.2B and 3B; under sparse deployment, M→D remains close to Mixed. The 3B tier is single-seed, and the only multi-seed evidence comes from 365M. In the seven best-powered paired PG19 cells, Mixed wins at loose budgets and Dense wins at tight budgets, each at the minimum attainable exact \(p=0.0625\).

---

# 1. Introduction

Sparse attention can reduce long-sequence inference cost by limiting which token pairs interact. A common deployment strategy is to pretrain densely and impose a sparse selector only at inference. This is operationally convenient, but it forces learned computations to run on attention graphs absent from training.

We ask three questions:

1. Does sparse-attention exposure during pretraining improve robustness to deployment-time sparsification?
2. Does repeatedly resampling the sparse graph help beyond exposure to one static sparse graph?
3. If training changes between dense and sparse regimes, is robustness governed by the final phase or by the regime occupying most of pretraining?

The study spans three scales and several arm families:

- **Dense:** dense attention throughout training.
- **Mixed:** sparse exposure with changing attention masks.
- **Fixed:** one static sparse pattern reused throughout training.
- **Resampled:** a new sparse pattern every optimizer step.
- **M→D10/M→D20:** sparse-majority training followed by a final 10% or 20% dense phase.
- **D→M10/D→M20:** dense-majority training followed by a final 10% or 20% sparse phase.

The anneal-direction control produces the study’s most novel result. M→D and D→M models with the same nominal minority-phase duration do not meet in the middle. Sparse-majority models retain nearly all Mixed robustness after a terminal dense phase, while dense-majority models acquire only part of it after a terminal sparse phase. The training-to-robustness mapping is asymmetric.

The Fixed-versus-Resampled ablation supplies a complementary mechanism result. Static sparse exposure improves robustness relative to Dense, but per-step resampling generally improves further, particularly as deployment budgets tighten. This ablation exists at 365M and 1.2B. It cannot be tested at 3B using the existing run: the 3B Resampled training terminated at step 19,250, versus 100,000 steps for the completed 3B Dense and Mixed arms. That approximately fivefold training-budget mismatch makes the checkpoint unusable for a mechanism comparison.

At 3B, Dense, Mixed, and M→D20 are architecturally identical Qwen3-3B models trained at 8k for 60B tokens over 100k steps using seed 42. The 3B tier supplies the deepest evaluation: held-out selectors, random-mask perplexity ladders, position-binned perplexity, passkey and RULER tasks, LongBench, MMLU/ARC, and clean serial throughput.

The results also establish a boundary between sparse robustness and length extrapolation. For train-8k models, random-mask full attention remains best at 16k but collapses by 30k at 1.2B and 3B. Structured selectors reveal an earlier inversion at 16k. Models trained at 30k provide an in-span control: within the Dense arm, full attention is better than sparse deployment. Thus the long-context U-curve depends jointly on training span and selector.

## Contributions

1. **Anneal-direction asymmetry.** Sparse-majority M→D models retain most sparse robustness; dense-majority D→M models recover only part of it.

2. **A regime boundary for dense-anneal damage.** Terminal dense annealing is not globally destructive. Its large cost is concentrated under full attention far beyond the training span.

3. **A direct resampling ablation.** Resampled usually outperforms Fixed under matched sparse exposure, with widening differences along in-span random-mask budget ladders.

4. **A two-scale retrieval result.** Sparse-trained arms substantially outperform Dense on config-verified 1.2B passkey and detailed 3B passkey sweeps; retrieval independently reproduces the long-context U-curve.

5. **Three-scale in-span robustness.** Dense degradation under sparse deployment is substantially greater than Mixed degradation at 365M, 1.2B, and 3B.

6. **Held-out selector transfer at 3B.** A sparse-trained arm wins all 18 in-span corpus–selector cells at a 12.5% budget.

7. **Multi-seed evidence of a budget reversal.** In the best-powered paired 365M PG19 cells, Mixed wins at loose budgets while Dense wins at tight budgets.

8. **An evaluation-integrity analysis.** We identify pooled summaries, a missing retrieval-floor table, a mislabeled checkpoint risk, an anomalous in-span cell, and a retracted throughput artifact.

---

# 2. Related Work

## 2.1 Sparse attention

Sparse-attention architectures replace all-to-all interaction with local windows, global tokens, blocks, routing, or content-dependent selection [CITATION NEEDED: Child et al.; Beltagy et al.; Zaheer et al.]. Deployment selectors such as H2O, Quest, and MoBA attempt to preserve useful interactions under constrained compute or cache budgets [CITATION NEEDED: H2O authors; Quest authors; MoBA authors].

Most deployment work chooses edges for an already trained model. We instead study how the distribution of training attention graphs affects tolerance to deployment-time edge removal.

## 2.2 Stochastic computational structure

Dropout, stochastic depth, and structured masking can discourage dependence on individual paths [CITATION NEEDED: Srivastava et al.; Huang et al.]. Per-step attention-mask resampling applies related stochasticity to token communication. Unlike a fixed sparse architecture, it repeatedly changes which edges are available.

## 2.3 Training-regime transitions

Annealing between objectives or architectures can preserve, overwrite, or partially transfer learned behavior [CITATION NEEDED: curriculum learning; continual-learning authors]. Our bidirectional M→D and D→M comparison tests whether sparse robustness depends on the terminal phase or on the regime occupying most of training.

## 2.4 Long-context extrapolation

Beyond the trained context, positional representations and attention logits encounter relative distances absent during training [CITATION NEEDED: RoPE authors; position-interpolation authors]. Local attention can suppress problematic long-distance interactions [CITATION NEEDED: local-attention extrapolation work]. We therefore keep train-8k and train-30k evidence separate.

## 2.5 Long-context evaluation

Passkey, needle-in-a-haystack, RULER, and LongBench probe different capabilities [CITATION NEEDED: RULER authors; LongBench authors]. Partial token accuracy can reflect output formatting without successful retrieval. Exact match is consequently the primary retrieval metric.

---

# 3. Method

## 3.1 Experimental tiers

**Table 1. Principal arm availability. \(n\) denotes training seeds with evaluation rows.**

| Arm | 365M/8k | 365M/30k | 1.2B/8k | 1.2B/30k | 3B/8k |
|---|---:|---:|---:|---:|---:|
| Dense | 5 | 1 | 1 | 1 | 1 |
| Mixed | 5 | 1 | 2 | 1 | 1 |
| M→D10 | 3 | — | 2 | — | — |
| M→D20 | 5 | — | 2 | 1 | 1 |
| D→M10 | — | — | 1 | — | — |
| D→M20 | — | — | 1 | — | — |
| Fixed | 1 | 1 | 3* | 1 | — |
| Resampled | 1 | 1 | 2* | 1 | unusable† |

\*The 1.2B/8k Fixed and Resampled identities use unequal pattern/config seeds and are excluded from the primary mechanism result.

†The 3B Resampled run terminated at step 19,250 rather than the completed 100,000-step budget.

**Table 2. What each tier can and cannot establish.**

| Tier | Principal evidence | Cannot establish |
|---|---|---|
| 365M | Five-seed Dense/Mixed/M→D20 robustness; paired budget reversal; single-seed Fixed/Resampled | 30k Dense collapse pending; 365M Dense retrieval checkpoint is unsafe |
| 1.2B | Widest arm matrix; Fixed/Resampled; M→D versus D→M; train-30k controls | Anneal direction and mechanism are single-seed |
| 3B | Clean held-out selectors; passkey depth sweeps; position bins; downstream tasks; serial throughput | Multi-seed claims; Fixed/Resampled mechanism comparison |

## 3.2 Fixed versus Resampled

Fixed and Resampled receive matched sparse exposure and block budget. Fixed reuses a static pattern; Resampled redraws it every optimizer step.

The primary seed-clean strata are:

- 365M/train-8k;
- 365M/train-30k;
- 1.2B/train-30k.

Every relevant checkpoint has one training seed. The reported conditions are repeated evaluations, not independent experiments.

## 3.3 Annealing schedules

M→D10 and M→D20 use sparse-majority training followed by dense final phases. D→M10 and D→M20 reverse that ordering.

For nondegenerate budgets, we define recovery of the Dense-to-Mixed gap as

\[
G(a)=
\frac{\mathrm{PPL}_{\mathrm{Dense}}-\mathrm{PPL}_{a}}
{\mathrm{PPL}_{\mathrm{Dense}}-\mathrm{PPL}_{\mathrm{Mixed}}}.
\]

A value of 1 matches Mixed; 0 matches Dense. We exclude conditions where the denominator is small or reverses sign.

## 3.4 Evaluation conditioning

Random-mask perplexity retains evaluation length, corpus, pattern, and budget and is the primary cross-arm evidence.

The clean 3B selector data also retain context and corpus. In the smaller-scale digest:

- selector summaries discard context and corpus;
- RULER summaries discard evaluation length and pool depths;
- efficiency summaries discard evaluation length;
- LongBench summaries discard deployment configuration.

These pooled sections are suggestive only unless evaluation mixtures are demonstrably matched.

## 3.5 Distinct 1.2B families

The main 1.2B/train-8k campaign and the independently config-verified checkpoint-46000 study are distinct experiments despite sharing corpus names. Their rows must not be merged. The selection-agnosticism and passkey mechanism tables below come from the checkpoint-46000 family; the six-arm anneal analysis comes from the main campaign.

## 3.6 Statistical scope

Only the 365M Dense, Mixed, and M→D20 arms have five genuine training seeds; M→D10 has three. The general digest reports means, standard deviations, and \(n\), but not individual seed values.

A separate paired table provides confidence intervals and exact sign-flip tests. With five seeds, the smallest possible two-sided exact value is

\[
p_{\min}=\frac{1}{16}=0.0625.
\]

For four seeds it is 0.125; for three it is 0.25. No result in this study can attain \(p<0.05\).

---

# 4. Experimental Setup

## 4.1 Perplexity ladders

Random masks are evaluated over budgets on arXiv, FineWeb, PG19, and additional corpora. We report absolute perplexity and degradation relative to the same arm under full attention:

\[
R=
\frac{\mathrm{PPL}_{\mathrm{sparse}}}
{\mathrm{PPL}_{\mathrm{full}}}.
\]

## 4.2 Held-out selectors

The clean 3B selector sweep includes H2O, MoBA, MoBA-top-k, Quest, sink-plus-local, and sliding attention. None was used as a fixed training selector.

## 4.3 Retrieval

The 3B passkey sweep uses five needle depths, 100 examples per depth at 8k and 16k, and 50 at 30k. The config-verified 1.2B study reports mean passkey exact match over its evaluation set.

The RULER needle-removed floor-control section contains no rows. We therefore do not cite a measured token-accuracy floor.

## 4.4 Long-context separation

Train-8k/eval-30k results measure both attention robustness and length extrapolation. Train-30k/eval-30k results are in span and are reported separately.

## 4.5 Position, downstream, and systems evaluation

Position-binned perplexity is available only at 3B. LongBench, MMLU, ARC, and clean serial throughput are also reported at 3B.

---

# 5. Results

## 5.1 First, the underlying robustness effect replicates across scale

**Table 3. Ratio to each arm’s full-attention perplexity at the tightest shared in-span four-block budget. All models are trained and evaluated at 8k.**

| Corpus | Scale | Dense | Mixed |
|---|---:|---:|---:|
| FineWeb | 365M | 1.732 | 1.318 |
| FineWeb | 1.2B | 1.743 | 1.275 |
| FineWeb | 3B | 1.743 | 1.317 |
| PG19 | 365M | 1.829 | 1.307 |
| PG19 | 1.2B | 1.949 | 1.320 |
| PG19 | 3B | 1.882 | 1.330 |

The agreement is quantitatively close. Dense degrades substantially more than Mixed at every shared scale and corpus.

At 365M, this comparison includes five training seeds:

**Table 4. 365M in-span random-mask perplexity, mean \(\pm\) across-seed standard deviation.**

| Corpus | Deployment | Dense, \(n=5\) | Mixed, \(n=5\) |
|---|---|---:|---:|
| FineWeb | Full | 18.540 ± 0.161 | 18.877 ± 0.043 |
| FineWeb | Top-k 4 | 32.120 ± 1.063 | 24.882 ± 0.072 |
| PG19 | Full | 46.593 ± 0.698 | 47.239 ± 0.360 |
| PG19 | Top-k 4 | 85.219 ± 4.469 | 61.724 ± 0.642 |
| arXiv | Full | 22.536 ± 0.491 | 23.390 ± 0.391 |
| arXiv | Top-k 4 | 68.761 ± 1.767 | 42.585 ± 0.851 |

The result concerns degradation under deployment sparsity, not superior full-attention language modeling.

---

## 5.2 Headline: robustness follows the majority training regime

An earlier framing held that a terminal dense anneal throws away sparse-training robustness. That claim is too broad and is retracted. Across ordinary sparse budgets, M→D arms remain close to Mixed.

**Table 5. Median recovery of the Dense-to-Mixed robustness gap at 1.2B/train-8k. Degenerate top-k 120 and full-attention rows are excluded.**

| Budget | D→M10 | D→M20 | M→D10 | M→D20 |
|---:|---:|---:|---:|---:|
| 4 | 0.45 | 0.59 | 0.91 | 0.90 |
| 8 | 0.41 | 0.59 | 0.92 | 0.90 |
| 15 | 0.48 | 0.61 | 0.92 | 0.92 |
| 16 | 0.39 | 0.54 | 0.94 | 0.92 |
| 30 | 0.37 | 0.52 | 0.87 | 0.93 |
| 31 | 0.25 | 0.40 | 0.91 | 0.90 |
| 32 | 0.33 | 0.49 | 0.93 | 0.92 |
| 60 | 0.18 | 0.33 | 0.56 | 0.82 |
| 64 | 0.03 | 0.17 | 0.88 | 0.96 |

At 7 of 9 budgets, M→D recovers 0.87–0.94 of the gap. Across all listed budgets, its range is 0.56–0.96. D→M recovers only 0.03–0.61 and never reaches either M→D arm.

The result is asymmetric:

- ending sparse-majority training with an opposite-regime phase typically costs roughly 5–10% of robustness;
- ending dense-majority training with sparse training buys only part of the missing robustness.

### Terminal sparse duration

D→M20 exceeds D→M10 at all 9 nondegenerate budgets. More terminal sparse training therefore produces a monotone directional gain in this single-seed comparison, but even D→M20 remains below M→D.

### Terminal dense duration

M→D10 versus M→D20 has no consistent dose response.

| Scale | Cells favoring M→D20 | Median difference |
|---|---:|---:|
| 365M/train-8k | 11/30 | −0.75% |
| 1.2B/train-8k | 33/57 | +0.18% |

The sign reverses across scale, and the fully conditioned median differences are below 1%.

---

## 5.3 The mechanism ablation: Fixed versus Resampled

The 62-cell summary is an enumerative overview spanning distinct train-context strata, not a pooled inferential estimate.

**Table 6. Fixed-versus-Resampled directional summary. Positive values favor Resampled.**

| Stratum | Evaluation conditions | Resampled wins | Fixed wins |
|---|---:|---:|---:|
| 365M/train-8k, eval-8k | 23 | 23 | 0 |
| 365M/train-8k, eval-30k | 3 | 3 | 0 |
| 365M/train-30k | 18 | 18 | 0 |
| 1.2B/train-30k | 18 | 14 | 4 |
| **Enumerative total** | **62** | **58** | **4** |

Across all 62 conditions, the median relative advantage is 1.42%, the interquartile range is 0.59–3.95%, and the range is −0.66% to +10.27%. These descriptive quantities combine strata only to summarize the inventory; train-8k and train-30k conditions are interpreted separately.

### Random-mask budget dependence

**Table 7. Median Resampled advantage over Fixed in in-span random-mask ladders. Absolute budgets are shown explicitly.**

| Scale | Train/eval context | Budget sequence, full → tight | Median advantages |
|---|---|---|---|
| 365M | 8k/8k | full, 31, 16, 8, 4 | +1.35%, +1.02%, +2.21%, +5.12%, +7.90% |
| 365M | 30k/30k | full, 120, 60, 31, 16 | +0.16%, +0.30%, +1.03%, +2.82%, +5.11% |
| 1.2B | 30k/30k | full, 120, 60, 31, 16 | +0.43%, +0.77%, +1.94%, +4.35%, +8.80% |

The widening trend is clean in all three in-span random-mask ladders. Pooled by fractional budget, the median is +0.41% at fraction 0.5 and +7.90% at fraction 0.0625.

The claim does not extend unqualified to every non-random pattern. At 1.2B/train-30k, a 4k H2O ladder remains flat and slightly negative at its tightest point, while an 8k streaming ladder is nonmonotone at loose budgets before rising to +7.13% at top-k 4.

### Config-verified selection-agnosticism

The checkpoint-46000 comparison is a separate 1.2B family from the main annealing campaign.

**Table 8. Random-mask versus top-k perplexity gap at keep 4. Lower is more selection-agnostic.**

| Arm | FineWeb | PG19 | arXiv |
|---|---:|---:|---:|
| Dense | 8.87 | 26.31 | 26.66 |
| Fixed | 6.02 | 14.92 | 13.02 |
| Resampled | **3.79** | **8.53** | **7.86** |

The strictly monotone ordering

\[
\text{Resampled} < \text{Fixed} < \text{Dense}
\]

holds on all three corpora. Static sparse exposure supplies part of the gain; per-step resampling supplies an additional directional improvement.

The same checkpoints have FineWeb perplexities of 12.47, 12.66, and 12.71 for Dense, Resampled, and Fixed.

---

## 5.4 Retrieval replicates at 1.2B and 3B

### 5.4.1 Config-verified 1.2B passkey

**Table 9. Mean passkey exact match for the config-verified 1.2B checkpoints.**

| Deployment | Dense | Resampled | Fixed |
|---|---:|---:|---:|
| Native full | 0.01 | **0.93** | 0.79 |
| Top-k 64 | 0.03 | **0.91** | 0.80 |
| Top-k 31 | 0.00 | 0.35 | **0.40** |
| Top-k 16 | 0.00 | **0.23** | 0.17 |
| Top-k 8 | 0.00 | **0.11** | 0.00 |
| Top-k 4 | 0.00 | 0.00 | 0.00 |

The large effect is sparse-versus-dense: native-full exact match rises from 0.01 for Dense to 0.79 for Fixed and 0.93 for Resampled. Resampled exceeds Fixed in 4 of 6 deployment settings, Fixed exceeds Resampled in 1, and they tie in 1. This single-seed table supports sparse exposure more clearly than it distinguishes Fixed from Resampled.

### 5.4.2 Detailed 3B passkey

**Table 10. Mean 3B passkey exact match over five depths.**

| Context | Deployment | Dense | Mixed | M→D20 |
|---|---|---:|---:|---:|
| 8k | Full | 0.390 | 0.982 | 0.922 |
| 8k | Top-k 31 | 0.042 | 0.746 | 0.636 |
| 8k | Top-k 16 | 0.004 | 0.486 | 0.468 |
| 8k | Top-k 8 | 0.000 | 0.146 | 0.142 |
| 8k | Top-k 4 | 0.000 | 0.054 | 0.044 |
| 16k | Full | 0.038 | 0.400 | 0.398 |
| 16k | Top-k 64 | 0.040 | 0.498 | 0.400 |
| 16k | Top-k 32 | 0.008 | 0.318 | 0.256 |
| 16k | Top-k 16 | 0.000 | 0.114 | 0.046 |
| 16k | Top-k 8 | 0.000 | 0.026 | 0.000 |
| 30k | Full | 0.000 | 0.000 | 0.000 |
| 30k | Top-k 120 | 0.000 | 0.048 | 0.088 |
| 30k | Top-k 60 | 0.004 | 0.172 | 0.144 |
| 30k | Top-k 30 | 0.000 | 0.052 | 0.020 |
| 30k | Top-k 15 | 0.000 | 0.020 | 0.012 |

Mixed strictly exceeds Dense in 14 of 15 cells and ties it in the fifteenth. Dense never wins.

At 8k full attention, Dense exact match is 0.000 at depth 0.3 and 0.060 at depth 0.5, then rises to 0.930 and 0.960 at depths 0.7 and 0.9. Mixed obtains 1.000, 0.980, 1.000, and 1.000. This is an in-span capability difference, not a sparse-deployment comparison.

Dense’s late-depth retrieval survives only at the trained length. At 16k full attention it scores 0.000 at depth 0.7 and 0.190 at 0.9; at 30k it is zero at every depth.

Retrieval independently reproduces the long-context U-curve:

- at 16k, Mixed top-k 64 exact match is 0.498, above its full-attention result of 0.400;
- at 30k, all arms score 0.000 under full attention, while top-k 60 restores Mixed to 0.172 and M→D20 to 0.144.

The 3B sweep uses one training seed and one prompt format.

### 5.4.3 NIAH and variable tracking are nulls

Every evaluated 3B NIAH multi-key, NIAH multi-value, and variable-tracking exact-match cell is 0.000 for every arm. Token accuracy is nonzero but cannot establish retrieval without the missing floor control.

At 8k, NIAH multi-value token accuracy ranges from 0.474 to 0.491 for Dense, 0.471 to 0.484 for Mixed, and 0.467 to 0.484 for M→D20.

---

## 5.5 Clean 3B held-out selector transfer

At the common 12.5% budget, Mixed has lower perplexity than Dense in all 18 corpus–selector cells. A sparse-trained arm is best in all 18.

**Table 11. 3B perplexity at 8k under held-out selectors.**

| Corpus | Selector | Dense | Mixed | M→D20 |
|---|---|---:|---:|---:|
| arXiv | H2O | 16.952 | **15.898** | 15.958 |
| arXiv | MoBA | 16.117 | **13.970** | 13.975 |
| arXiv | MoBA-top-k | 16.040 | **13.943** | 13.952 |
| arXiv | Quest | 15.289 | **13.741** | 13.785 |
| arXiv | Sink+Local | 15.534 | **14.846** | 14.858 |
| arXiv | Sliding | 15.422 | 14.724 | **14.703** |
| FineWeb | H2O | 10.866 | **10.681** | 10.705 |
| FineWeb | MoBA | 10.620 | **10.424** | 10.434 |
| FineWeb | MoBA-top-k | 10.620 | **10.423** | 10.432 |
| FineWeb | Quest | 10.566 | **10.413** | 10.424 |
| FineWeb | Sink+Local | 10.546 | **10.496** | 10.497 |
| FineWeb | Sliding | 10.491 | 10.458 | **10.442** |
| PG19 | H2O | 29.499 | **27.730** | 27.905 |
| PG19 | MoBA | 28.302 | **26.428** | 26.559 |
| PG19 | MoBA-top-k | 28.285 | **26.420** | 26.556 |
| PG19 | Quest | 27.848 | **26.234** | 26.370 |
| PG19 | Sink+Local | 28.328 | **27.159** | 27.236 |
| PG19 | Sliding | 28.127 | **26.991** | 27.010 |

The Mixed-versus-Dense median reduction is 4.48%, ranging from 0.31% to 13.32%. At full attention, the arms are nearly matched.

At 16k, onset depends on selector. Under random masks, full attention remains best for Dense. Under structured selectors, sparse deployment is already better: FineWeb full-attention perplexities are 11.180, 10.924, and 10.975, while H2O at a 25% budget gives 10.476, 10.528, and 10.459. The arm ordering is small and inconsistent at 16k, but the full-versus-sparse inversion is present.

---

## 5.6 Operating envelope: long context, full attention, and over-sparsification

### 5.6.1 Random-mask onset

**Table 12. Dense-arm arXiv perplexity at 16k for train-8k models.**

| Scale | Full attention | Top-k 64 |
|---|---:|---:|
| 365M | **24.701** | 27.482 |
| 1.2B | **16.674** | 18.572 |
| 3B | **13.989** | 15.553 |

Under random masks, full attention remains best at 16k. At 30k, 1.2B and 3B show a U-curve.

**Table 13. Train-8k arXiv perplexity at 30k.**

| Scale | Arm | Full | Top-k 120 | Top-k 60 | Top-k 30 | Top-k 15 |
|---|---|---:|---:|---:|---:|---:|
| 1.2B | Dense | 31.672 | 20.764 | 22.773 | 28.940 | 38.353 |
| 1.2B | Mixed | 27.927 | 19.552 | 18.759 | 20.906 | 24.889 |
| 3B | Dense | 29.273 | 18.577 | 19.493 | 24.718 | 32.174 |
| 3B | Mixed | 21.872 | 16.053 | 15.549 | 17.068 | 20.151 |

Moderate sparsification repairs part of the full-attention collapse. At tighter budgets, perplexity rises again. For Dense on arXiv, top-k 15 is worse than full attention at both scales.

On 3B PG19 using 12 windows, top-k 15 remains better than full attention:

| Arm | Full | Top-k 15 |
|---|---:|---:|
| Dense | 66.328 | 43.671 |
| Mixed | 43.636 | 31.935 |
| M→D20 | 63.266 | 33.167 |

The crossover is therefore corpus-dependent.

The 365M Dense 30k evaluation is pending. Mixed alone shows a U-curve—38.924 under full attention, 29.465 at top-k 120, 29.128 at top-k 60, and 32.484 at top-k 30—but Dense collapse cannot yet be assessed at that scale.

### 5.6.2 Train-30k controls

For train-30k models, 30k evaluation is in span.

**Table 14. Within-arm 365M Dense controls at 30k.**

| Corpus | Full attention | Top-k 120 | Sparse penalty |
|---|---:|---:|---:|
| arXiv | **14.723** | 17.893 | 21.5% |
| PG19 | **27.108** | 30.865 | 13.9% |

Full attention is best within the Dense arm. This control supports interpreting the train-8k U-curve as a training-span effect rather than a universal property of 30k text.

The 1.2B/train-30k PG19 full-attention cell is anomalous: Dense, Fixed, and Resampled obtain 65.112, 64.454, and 64.747, while Mixed and M→D20 obtain 19.832 and 18.794. We exclude it from substantive interpretation.

### 5.6.3 Terminal dense annealing under far-out-of-span full attention

**Table 15. Train-8k, eval-30k, full-attention perplexity. The 3B PG19 row uses 24 windows.**

| Scale | Corpus | Mixed | M→D20 | Dense |
|---|---|---:|---:|---:|
| 365M | arXiv | 38.924 | **35.169** | Not measured |
| 365M | FineWeb | 30.684 | **28.716** | Not measured |
| 365M | PG19 | 67.867 | **63.450** | Not measured |
| 1.2B | arXiv | **27.927** | 32.551 | 31.672 |
| 1.2B | FineWeb | **25.146** | 42.787 | 32.756 |
| 1.2B | PG19 | **54.945** | 83.436 | 60.877 |
| 3B | arXiv | **21.872** | 27.280 | 29.273 |
| 3B | FineWeb | **19.465** | 33.861 | 26.945 |
| 3B | PG19 | **43.273** | 63.269 | 67.949 |
| 3B | Gutenberg | **16.058** | 17.169 | 24.677 |
| 3B | PubMed | **15.190** | 21.616 | 21.037 |

M→D20 is 6–10% better than Mixed at 365M, 17–70% worse at 1.2B, and 7–74% worse at 3B. This is a genuine cross-scale disagreement.

The 3B PG19 M→D20-versus-Mixed difference is approximately 46%, far above the observed 2.4% sampling shift between 12- and 24-window evaluations. The anneal-damage conclusion is therefore not explained by that sampling variation.

At 1.2B/train-8k under eval-30k full attention, M→D20 is better than M→D10 but both are worse than Mixed and Dense:

| Corpus | Mixed | Dense | M→D10 | M→D20 |
|---|---:|---:|---:|---:|
| arXiv | 27.927 | 31.672 | 38.444 | 32.551 |
| FineWeb | 25.146 | 32.756 | 56.954 | 42.787 |
| PG19 | 54.945 | 60.877 | 103.826 | 83.436 |

### 5.6.4 Resampled full-attention failure

In seed-confounded 1.2B/train-8k evaluations, Resampled is much worse than Fixed under 30k full attention: 204.402 versus 72.592 on FineWeb and 236.650 versus 116.479 on PG19.

On FineWeb, Fixed remains 2.7% better at the loosest top-k 120 budget, 18.769 versus 19.276. The ordering reverses at tighter budgets: at top-k 60, Fixed is 15.092 and Resampled 14.511; at top-k 15, 18.369 and 17.404.

These conditions are single-seed and seed-confounded.

---

## 5.7 The 365M multi-seed budget reversal

A separate paired 365M table contains 31 rows: 24 with \(n=4\) and 7 with \(n=5\). Its training/evaluation provenance is imperfectly labeled, but matching values indicate train-8k models evaluated at long context.

Across all rows:

- Mixed is better in 11 of 15 top-k 120/240 conditions;
- Dense is better in 15 of 16 top-k 30/60 conditions.

The seven best-powered \(n=5\) PG19 rows make the reversal especially clear.

**Table 16. All paired \(n=5\) PG19 cells. Positive effects favor Mixed. Every row has exact \(p=0.0625\).**

| Selector | Budget | Dense | Mixed | Effect | 95% CI |
|---|---:|---:|---:|---:|---:|
| Dense | 240 | 72.571 | 67.888 | +6.4% | [+5.6%, +7.3%] |
| H2O | 120 | 55.977 | 55.205 | +1.4% | [+0.7%, +2.1%] |
| H2O | 60 | 47.277 | 48.714 | −3.0% | [−3.8%, −2.4%] |
| H2O | 30 | 46.320 | 47.133 | −1.8% | [−2.7%, −1.0%] |
| Sink+Local | 120 | 64.947 | 61.425 | +5.4% | [+3.6%, +7.2%] |
| Sink+Local | 60 | 47.177 | 49.773 | −5.5% | [−7.9%, −2.7%] |
| Sink+Local | 30 | 44.967 | 45.685 | −1.6% | [−2.6%, −0.6%] |

Mixed wins at full/loose deployment; Dense wins at tight deployment. Three rows favor Mixed and four favor Dense. The source’s “7/31 Mixed wins” footer is direction-blind: 7/31 counts all rows attaining the \(p\)-floor, not Mixed victories.

This sign reversal is the strongest statistical structure in the study, although the source does not preserve enough evaluation metadata to reconcile its absolute top-k labels with the fractional-budget random-mask ladders.

---

## 5.8 Pattern-seed noise

Two 365M fixed-pattern variants co-occur in 37 pooled RULER cells. Their median absolute difference is 3.10%, with a maximum of 19.14%. Median absolute Fixed-versus-Resampled differences are 3.56% and 4.05%.

The apparent resampling effect on pooled RULER is therefore indistinguishable from fixed-pattern choice. The source also reports that both fixed variants outperform its Dense label in most cells, but that Dense retrieval checkpoint may be mislabeled as a static sparse model. We consequently do not use the Fixed-versus-Dense RULER contrast as evidence.

---

## 5.9 Downstream compatibility at 3B

**Table 17. 3B LongBench results.**

| Task | Examples | Dense | Mixed | M→D20 |
|---|---:|---:|---:|---:|
| 2WikiMQA | 200 | 9.595 | 9.349 | 9.662 |
| MultiFieldQA-en | 150 | 12.638 | 11.835 | 12.129 |
| NarrativeQA | 200 | 0.953 | 1.082 | 1.000 |
| Qasper | 200 | 6.209 | 6.478 | 5.990 |

No arm leads all tasks. Smaller-scale LongBench summaries omit deployment configuration and are not used for cross-arm claims.

**Table 18. Aggregate 3B MMLU and ARC-Challenge.**

| Task | Shots | Dense | Mixed | M→D20 |
|---|---:|---:|---:|---:|
| MMLU | 0 | 0.2552 | 0.2531 | 0.2513 |
| MMLU | 5 | 0.2533 | 0.2623 | 0.2657 |
| ARC-Challenge accuracy | 0 | 0.3319 | 0.3464 | 0.3524 |
| ARC-Challenge normalized | 0 | 0.3498 | 0.3660 | 0.3660 |
| ARC-Challenge accuracy | 25 | 0.3652 | 0.3524 | 0.3532 |
| ARC-Challenge normalized | 25 | 0.3814 | 0.3976 | 0.3968 |

These single-seed measurements reveal no large general-capability penalty from sparse exposure.

---

# 6. Interpretation and Mechanism

## 6.1 Sparse exposure establishes robustness

Fixed generally improves sparse-deployment tolerance relative to Dense. Static sparse training therefore changes the learned solution even without graph resampling.

## 6.2 Resampling adds selection-agnosticism

The clearest mechanism ordering is

\[
\text{Resampled} < \text{Fixed} < \text{Dense}
\]

for the random-versus-top-k perplexity gap in the config-verified 1.2B study. Resampling is most useful at tight budgets, where dependence on a particular graph is most costly.

This is consistent with—but does not directly prove—the hypothesis that resampling encourages redundant or graph-agnostic communication.

## 6.3 Robustness depends on training composition

The anneal-direction result rejects a simple “last phase wins” account. Sparse-majority models remain sparse-robust after a dense ending. Dense-majority models improve after a sparse ending but do not catch up.

The directional D→M dose response strengthens this interpretation: doubling the terminal sparse phase from 10% to 20% improves recovery in all 9 budgets, but still cannot substitute for sparse-majority training.

## 6.4 Full attention beyond the trained span is a separate regime

The out-of-span U-curves, train-30k controls, and position-localized 3B failure are consistent with a locality or RoPE-extrapolation account. Moderate sparsity may remove interactions at unseen relative distances; excessive sparsity then removes useful information.

This explains why terminal dense annealing can retain sparse-budget robustness yet fail under far-out-of-span full attention.

## 6.5 Scale disagreement is evidence, not noise to hide

M→D20 improves over Mixed at 365M but degrades at 1.2B and 3B in the far-out-of-span full-attention regime. Possible explanations include a scale threshold, insufficient long-range capability at 365M, or seed variation. The current design cannot adjudicate among them.

## 6.6 Retrieval and perplexity agree

At 16k and 30k, passkey exact match improves under moderate sparsification relative to full attention, paralleling perplexity. This agreement across generative loss and exact retrieval supports a real operating-regime transition rather than a metric-specific artifact.

---

# 7. Measurement Validity and Evaluation Integrity

## 7.1 Pooling caveat

Only fully conditioned random-mask perplexity and the context/corpus-preserving 3B selector table support unqualified comparisons.

Smaller-scale structured-selector, RULER, efficiency, and LongBench summaries drop conditioning dimensions and may compare different evaluation mixtures.

## 7.2 Distinct 1.2B families

The checkpoint-46000 selection-agnosticism/passkey study and the main six-arm 1.2B campaign are separate run families. Their shared corpus names must not be used to merge rows.

## 7.3 365M Dense checkpoint provenance

The 365M “Dense” checkpoint used in the config-verified retrieval source records a static-sparse configuration identical to Fixed-s1. Its retrieval behavior is not dense-like, so no 365M Dense-versus-sparse retrieval claim is made.

The extent to which this labeling issue affects other digest rows cannot be established from the available files. The random-mask perplexity ladders behave like genuine Dense models—degrading by as much as 3.05× under sparsification—which is inconsistent with static-sparse training. This supports, but does not prove, that the problem is limited to the retrieval checkpoint.

## 7.4 Missing floor control

The RULER needle-removed floor-control section is empty. No measured token-accuracy floor is available. Exact-match NIAH/VT values are reported directly as zeros.

## 7.5 Perplexity reconciliation

For 3B FineWeb at 30k full attention, position-bin reconstruction matches aggregate perplexity exactly.

| Arm | From bins | Aggregate | Relative error |
|---|---:|---:|---:|
| Dense | 26.860 | 26.860 | 0.000% |
| Mixed | 19.421 | 19.421 | 0.000% |
| M→D20 | 33.801 | 33.801 | 0.000% |

## 7.6 Sampling stability

Repeating 3B 30k PG19 with 12 and 24 windows changes cells by −1.6% to +2.4%:

| Arm | 12 windows | 24 windows |
|---|---:|---:|
| Dense | 66.328 | 67.949 |
| Mixed | 43.636 | 43.273 |
| M→D20 | 63.266 | 63.269 |

Differences smaller than approximately 2.4% in this evaluation are within observed sampling variation. The reported M→D20-versus-Mixed damage of approximately 46% is much larger.

## 7.7 Selector execution

The 3B selector implementation requires compilation; without it, sparse evaluation silently executes densely. Reported selector values use compilation. Random-mask evaluation was unaffected because it passes its mask explicitly.

## 7.8 Throughput null and retraction

All 3B arms share architecture and kernels, so their weights cannot create meaningful arm-specific throughput differences.

**Table 19. Clean serial throughput at 8k full attention.**

| Arm | Tokens/s |
|---|---:|
| Dense | 47,794 |
| Mixed | 47,889 |
| M→D20 | 47,919 |

The spread is below 0.3%. An earlier apparent 2.4× M→D20 speedup was caused by GPU contention and is retracted. The existing efficiency figure generator reads the discarded values and must be repaired.

## 7.9 Derived-value discipline

Every count, median, win fraction, and scale/train-context attribution in the final analysis was recomputed from cell-level tables. Prose summaries were not treated as authoritative when they disagreed with printed cells.

---

# 8. Limitations

## 8.1 Uneven replication

Only 365M Dense, Mixed, and M→D20 have five genuine training seeds; M→D10 has three. All 3B arms are single-seed. Fixed/Resampled and D→M have no multi-seed evidence.

## 8.2 Exact-test resolution

With five paired seeds, the minimum exact two-sided \(p\)-value is 0.0625. No result can support \(p<0.05\). At \(n=1\), no permutation test exists.

## 8.3 No valid 3B mechanism ablation

The 3B Resampled run stopped at step 19,250 versus 100,000 for the completed 3B arms. Evaluating that checkpoint would confound resampling with a roughly fivefold training-compute difference. The mechanism remains untested at 3B.

## 8.4 Anneal direction is single-scale

D→M10 and D→M20 exist only at 1.2B/train-8k and are single-seed. Their 9-of-9 directional dose response requires replication.

## 8.5 M→D length has no consistent dose response

M→D10 versus M→D20 changes sign between 365M and 1.2B. No monotonic 10%-to-20% terminal-dense effect is supported.

## 8.6 Length-generalization confound

Train-8k/eval-30k comparisons combine sparse robustness and positional extrapolation. Train-30k controls help, but arm coverage differs and one 1.2B PG19 cell is anomalous. Train contexts must remain separate.

## 8.7 Nonuniform sparse rescue

Moderate sparsification can repair full-attention extrapolation failure, but tighter budgets eventually raise perplexity. The crossover varies by corpus, selector, and arm.

## 8.8 Pattern-seed sensitivity

On pooled 365M RULER cells, fixed-pattern choice changes results by an amount comparable to the Fixed-versus-Resampled contrast. Retrieval cannot support a resampling-specific claim there.

## 8.9 Retrieval scope

The 1.2B and 3B passkey results are single-seed. The 3B sweep uses one prompt format. NIAH/VT exact match is uniformly zero.

## 8.10 Provenance gaps

The paired 365M table does not explicitly preserve training context or fractional budget, and the smaller-scale pooled sections discard important dimensions.

---

# 9. What Would Most Strengthen This Work

1. **Train a second Fixed/Resampled seed at one scale.** This would make the central mechanism comparison testable rather than directional.

2. **Retrain a complete 3B Resampled arm.** The existing step-19,250 checkpoint is unusable; a matched 100,000-step run is required.

3. **Complete the pending 365M Dense 30k evaluation.** This would determine whether Dense’s out-of-span U-curve extends across all three scales.

4. **Replicate D→M10 and D→M20.** The majority-regime asymmetry and terminal-sparse dose response are single-seed.

5. **Run matched train-8k and train-30k arm matrices.** This would isolate positional extrapolation while holding arm coverage fixed.

6. **Regenerate retrieval floor controls.** Needle-removed controls should be tabulated, and passkey should be repeated across prompts and targets.

7. **Measure representation-level redundancy.** Edge-ablation sensitivity, path multiplicity, and information recovery could test the selection-agnosticism hypothesis.

8. **Repair provenance and figure generation.** Every digest key should retain context, corpus, depth, selector, density, checkpoint, and seed; efficiency plots must use serial data.

---

# 10. Conclusion

Sparse-attention exposure improves deployment-budget robustness across 365M, 1.2B, and 3B models. At the tightest shared in-span FineWeb budget, Dense degrades by approximately 1.74× at every scale, while Mixed degrades by 1.28–1.32×. At 3B, sparse-trained arms also win every held-out selector cell.

The most novel result is anneal asymmetry. Sparse-majority M→D models retain nearly all Mixed robustness after a terminal dense phase, while dense-majority D→M models acquire only part of it after a terminal sparse phase. Increasing the D→M sparse ending from 10% to 20% helps at every measured budget, but does not reach sparse-majority training. Robustness tracks the majority training regime more than the final phase.

Static sparse exposure explains part of the robustness effect. Per-step resampling adds a further directional advantage that grows along in-span random-mask budget ladders. A config-verified 1.2B comparison places Fixed between Dense and Resampled on selection-agnosticism and reproduces the sparse-versus-dense passkey advantage.

Terminal dense annealing is not globally destructive. Its large cost appears specifically under full attention far beyond the training span at 1.2B and 3B. Moderate sparsification repairs this failure, while excessive sparsification creates a corpus-dependent second failure mode.

The existing evidence supports training models on variable sparse graphs when deployment attention will be constrained or changeable. Multi-seed Fixed/Resampled and D→M experiments are now the main requirement for converting the directional mechanism findings into general training principles.

---

# Appendix A. Figure Captions

**Figure 1: Cross-scale in-span robustness.** Ratio of four-block deployment perplexity to each arm’s full-attention perplexity at 365M, 1.2B, and 3B.

**Figure 2: Anneal-direction asymmetry.** Dense-to-Mixed gap recovery for M→D10, M→D20, D→M10, and D→M20. Degenerate top-k 120 and full-attention conditions are omitted.

**Figure 3: Fixed versus Resampled budget dependence.** Per-stratum relative advantage along fully conditioned random-mask ladders. Each checkpoint pair is single-seed.

**Figure 4: Config-verified 1.2B selection-agnosticism.** Random-versus-top-k perplexity gap for the checkpoint-46000 family, which is distinct from the main 1.2B annealing campaign.

**Figure 5: Config-verified 1.2B passkey.** Mean exact match for Dense, Fixed, and Resampled checkpoints across native and top-k deployments.

**Figure 6: 3B held-out-selector transfer.** Perplexity at 8k and a 12.5% budget under six selectors absent from training.

**Figure 7: 3B passkey depth and budget.** Exact match across context, deployment budget, and needle depth. Retrieval reproduces the perplexity U-curve beyond 8k.

**Figure 8: Long-context operating envelope.** Separate panels for train-8k and train-30k models evaluated at 30k. Training contexts are never pooled.

**Figure 9: Position-localized 3B full-attention failure.** M→D20 reaches 451.265 perplexity in the final FineWeb bin, versus 244.458 for Dense and 98.458 for Mixed.

**Figure 10: Cross-scale dense-anneal disagreement.** M→D20 relative to Mixed under train-8k/eval-30k full attention: improvement at 365M, degradation at 1.2B and 3B.

**Figure 11: Paired 365M PG19 sign reversal.** The seven \(n=5\) cells show Mixed winning at loose budgets and Dense winning at tight budgets.

**Figure 12: Serial throughput null.** Clean 3B throughput measurements. The retracted contended data must not be plotted.

---

# Appendix B. Reporting Checklist

- Report training and evaluation contexts separately.
- Never pool train-8k and train-30k when interpreting an effect.
- Label 3B 30k PG19 values as 12- or 24-window.
- Treat Fixed/Resampled and D→M as single-seed.
- Do not treat 62 evaluation conditions as independent experiments.
- Restrict monotonic resampling claims to fully conditioned random-mask ladders.
- Keep the checkpoint-46000 and main 1.2B families separate.
- Do not make 365M Dense retrieval claims from the potentially mislabeled checkpoint.
- Do not cite a measured RULER floor; its control table is empty.
- Do not interpret NIAH/VT token accuracy as retrieval.
- Do not report \(p<0.05\); it is unattainable.
- Do not claim an arm-specific speed advantage.
- Scope “no anneal-length dose response” to M→D; D→M20 exceeds D→M10 at all 9 budgets.
- Do not imply that the incomplete 3B Resampled checkpoint is comparable.
- Recompute every count, median, win fraction, and attribution from cell-level tables rather than prose summaries.