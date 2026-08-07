# Training Attention Graphs for Deployment Robustness: Evidence Across 365M, 1.2B, and 3B Language Models

## Abstract

Deploying a densely pretrained language model with sparse attention creates a train–deploy mismatch. We study whether sparse-attention exposure during pretraining improves robustness to changing inference budgets and whether robustness comes specifically from resampling the sparse graph rather than merely training with one fixed sparse pattern. The study spans 365M, 1.2B, and 3B models, training contexts of 8k and 30k, and dense, mixed-sparse, fixed-mask, per-step-resampled, and annealed training schedules.

In-span random-mask evaluations agree quantitatively across scales. At the tightest shared budget on FineWeb, Dense perplexity degrades by 1.732×, 1.743×, and 1.743× at 365M, 1.2B, and 3B, while Mixed degrades by only 1.318×, 1.275×, and 1.317×. At 3B, sparse-trained arms also beat Dense in all 18 held-out selector–corpus cells at a 12.5% budget. A Fixed-versus-Resampled ablation directly addresses mechanism at smaller scales: across 62 matched, fully conditioned evaluation cells, 58 favor Resampled, with a median advantage of 1.42% that rises from 0.41% near full attention to 7.11% at the tightest budgets. These are repeated evaluations of single checkpoint pairs, not independent experiments, so the result is directional rather than statistical. An independently config-verified 1.2B comparison places Fixed strictly between Dense and Resampled on selection-agnosticism.

Annealing is asymmetric. At 1.2B, models trained sparsely for most of pretraining and densely for the final 10–20% retain 0.87–0.94 of the Dense-to-Mixed robustness gap at 7 of 9 nondegenerate sparse budgets. Reversing the schedule recovers only 0.03–0.61 and never reaches the sparse-majority models. Thus robustness tracks the majority of training rather than the final phase. Terminal dense annealing is damaging specifically under far-out-of-span full-attention deployment at 1.2B and 3B, but not at 365M.

The 3B tier supplies the deepest evaluation but uses one training seed. The 365M tier supplies the only genuine multi-seed evidence; with five seeds, the minimum exact two-sided \(p\)-value is \(1/16=0.0625\). Overall, sparse exposure improves deployment-budget robustness across scales, and per-step graph resampling contributes beyond static sparse exposure, but several mechanism and extrapolation findings remain single-seed.

---

# 1. Introduction

Sparse attention can reduce the cost of processing long sequences, but a deployment-only intervention changes the computational graph after training. A dense model may have learned computations that depend on attention edges unavailable under an inference-time budget. This motivates a training question: should models experience sparse attention graphs during pretraining if they will later be deployed under sparse or changing selectors?

We study this question across three scales. The principal training conditions are:

- **Dense:** dense attention throughout training.
- **Mixed:** sparse-attention exposure with changing masks.
- **Fixed:** the same static sparse pattern throughout training.
- **Resampled:** the sparse pattern is redrawn every optimizer step.
- **Mixed-to-Dense (M→D):** sparse-majority training followed by a terminal dense phase.
- **Dense-to-Mixed (D→M):** dense-majority training followed by a terminal sparse phase.

The Fixed-versus-Resampled contrast isolates graph resampling under matched sparse exposure and block budget. This mechanism ablation exists at 365M and 1.2B but not at 3B: there is no evaluated 3B Fixed arm, and an already-trained 3B Resampled checkpoint has no evaluation rows.

The M→D and D→M arms address a second question: does robustness depend mainly on the final training phase, or on the regime occupying most of training? The six-arm direction control exists only at 1.2B and is single-seed. It shows a pronounced asymmetry. Sparse-majority M→D models retain nearly all Mixed robustness at ordinary sparse deployment budgets, whereas a short terminal sparse phase gives dense-majority D→M models only a minority of that robustness.

At 3B, all primary arms are architecturally identical Qwen3-3B models trained at 8k for 60B tokens over 100k steps with seed 42. This tier supports detailed selector, position, retrieval, downstream, and efficiency analyses. Its clearest in-span result is transfer to deployment selectors absent from training: at the tightest common 8k budget, Mixed has lower perplexity than Dense in every one of 18 corpus–selector cells.

The cross-scale results also establish an important boundary. For models trained at 8k, dense deployment remains best at 16k under random masks but collapses by 30k at 1.2B and 3B. Moderate sparsification repairs part of that collapse, while over-sparsification eventually introduces its own cost. Models trained at 30k do not show the same in-span pattern. Thus the long-context U-curve is associated with exceeding the training span, not merely with processing long text.

Our conclusions are deliberately tiered:

1. The in-span robustness result agrees across 365M, 1.2B, and 3B.
2. The Fixed-versus-Resampled mechanism ablation is directional and exists only at smaller scales.
3. The anneal-direction result exists only at 1.2B and is single-seed.
4. The 3B observations are detailed but single-seed.
5. The 365M study provides the only multi-seed uncertainty and paired tests.

## Contributions

1. **A three-scale robustness result.** Dense models degrade much more than sparse-trained models under in-span deployment sparsification, with closely matched effect sizes from 365M to 3B.

2. **A direct resampling ablation.** Under matched sparse exposure and block budget, Resampled outperforms Fixed in 58 of 62 matched evaluation conditions, and its advantage increases as deployment budgets tighten.

3. **An independent selection-agnosticism control.** A config-verified 1.2B experiment places Fixed strictly between Dense and Resampled on all three evaluated corpora.

4. **An asymmetric anneal-direction result.** Robustness follows the majority training regime, not simply the final phase: M→D retains most sparse robustness, while D→M acquires only part of it.

5. **A narrow regime boundary for dense-anneal damage.** Terminal dense annealing is not globally destructive; its large cost appears specifically under far-out-of-span full-attention deployment at 1.2B and 3B.

6. **Detailed 3B held-out-selector and retrieval observations.** Sparse-trained arms win all 18 in-span held-out-selector cells, and Mixed equals or exceeds Dense in 14 of 15 passkey context–budget cells.

7. **An evaluation-integrity analysis.** We report the 3B NIAH/VT family as a uniform exact-match null, identify pooled summaries that cannot support unqualified comparisons, verify perplexity aggregation, and retract an impossible arm-specific speed result.

---

# 2. Related Work

## 2.1 Sparse attention

Sparse-attention methods replace all-to-all token interaction with local windows, global tokens, fixed blocks, routing, or content-dependent selection [CITATION NEEDED: Child et al.; Beltagy et al.; Zaheer et al.]. Deployment selectors such as H2O, Quest, and MoBA attempt to preserve useful interactions under constrained computation or cache budgets [CITATION NEEDED: H2O authors; Quest authors; MoBA authors].

Most deployment work asks which edges to retain for a pretrained model. We instead ask how the distribution of training attention graphs changes tolerance to deployment-time edge removal.

## 2.2 Stochastic structure during training

Dropout, stochastic depth, and structured masking can discourage dependence on individual computational paths [CITATION NEEDED: Srivastava et al.; Huang et al.]. Per-step attention-mask resampling applies related stochasticity to token communication. Unlike a fixed sparse architecture, it repeatedly changes which interactions are available.

Our Fixed-versus-Resampled comparison directly tests whether changing the sparse graph adds value beyond sparse exposure alone.

## 2.3 Training-regime transitions

Annealing between objectives or architectures can preserve, overwrite, or partially transfer learned behavior [CITATION NEEDED: curriculum and continual-learning work]. Our bidirectional M→D and D→M comparison tests whether sparse robustness is determined by the terminal phase or by the regime occupying most of training.

## 2.4 Long-context extrapolation

Models evaluated beyond their training span may encounter positional representations and relative distances absent during training [CITATION NEEDED: RoPE authors; position-interpolation authors; long-context extrapolation authors]. Local attention can suppress problematic long-distance interactions [CITATION NEEDED: local-attention extrapolation work]. We therefore keep train-8k and train-30k experiments separate and do not interpret in-span 30k evaluations as extrapolation evidence.

## 2.5 Long-context evaluation

Passkey, needle-in-a-haystack, RULER, and LongBench probe different long-context capabilities [CITATION NEEDED: RULER authors; LongBench authors]. Partial token accuracy can reflect format completion without successful retrieval. Exact match is consequently essential when evaluating discrete retrieval.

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
| Resampled | 1 | 1 | 2* | 1 | 0 evaluated |

\*The 1.2B/8k Fixed and Resampled identities use unequal pattern/config seeds and are seed-confounded; they are excluded from the primary mechanism result.

The 3B Dense, Mixed, and M→D20 arms use identical Qwen3-3B architecture, 8k training context, 60B tokens, 100k optimization steps, and seed 42.

## 3.2 Fixed versus Resampled

Fixed and Resampled receive matched sparse exposure at a matched block budget. Fixed reuses one static mask; Resampled redraws the mask every optimizer step. Their comparison therefore isolates the contribution of graph resampling within the evaluated configurations.

The primary analysis uses only seed-clean strata:

- 365M trained at 8k;
- 365M trained at 30k;
- 1.2B trained at 30k.

Every Fixed and Resampled arm in these strata has one training seed. The 62 reported cells are evaluation conditions on the same checkpoint pairs, not 62 independent training experiments.

## 3.3 Annealing schedules

M→D10 and M→D20 use sparse-majority training followed by a dense final 10% or 20%. D→M10 and D→M20 reverse that ordering.

For nondegenerate sparse budgets, we summarize robustness using

\[
G(a)=\frac{\mathrm{PPL}_{\text{Dense}}-\mathrm{PPL}_{a}}
{\mathrm{PPL}_{\text{Dense}}-\mathrm{PPL}_{\text{Mixed}}}.
\]

A value of 1 means arm \(a\) matches Mixed’s robustness; 0 means it matches Dense. This statistic is not used when the Dense–Mixed denominator is near zero or reverses sign.

## 3.4 Deployment evaluation

Random-mask perplexity is keyed by evaluation length, corpus, deployment pattern, and budget and is therefore fully conditioned. It is the primary cross-arm evidence.

The 3B structured-selector data retain context and corpus and are also clean. In the 365M/1.2B digest, however, structured-selector cells pool evaluation lengths and corpora. RULER summaries pool evaluation lengths and depths; efficiency summaries pool evaluation lengths; and LongBench summaries omit deployment configuration. Those pooled sections are treated as suggestive unless the compared arms demonstrably share the same mixture.

## 3.5 Statistical analysis

Only the 365M Dense, Mixed, and M→D20 arms have five genuine training seeds; M→D10 has three. Per-seed values are unavailable in the general digest, which reports only mean, standard deviation, and \(n\).

A separate paired 365M table provides exact sign-flip tests and confidence intervals. With five paired seeds, the minimum possible two-sided exact \(p\)-value is

\[
p_{\min}=\frac{1}{16}=0.0625.
\]

For four seeds it is \(1/8=0.125\), and for three seeds \(1/4=0.25\). No result in this study can attain \(p<0.05\).

---

# 4. Experimental Setup

## 4.1 Perplexity ladders

Random and unstructured masks are evaluated over deployment budgets on arXiv, FineWeb, PG19, and additional corpora where available. We report absolute perplexity and degradation relative to each arm’s own dense-deployment baseline:

\[
R=\frac{\mathrm{PPL}_{\text{sparse}}}
{\mathrm{PPL}_{\text{dense}}}.
\]

Values below 1 at long evaluation lengths indicate that sparse deployment outperforms full attention for that same checkpoint.

## 4.2 Held-out selectors

The clean 3B selector sweep includes H2O, MoBA, MoBA-top-k, Quest, sink-plus-local, and sliding attention. These selectors were not used during 3B training.

## 4.3 Retrieval

The 3B passkey sweep places one target at five normalized depths. Each depth has 100 examples at 8k and 16k and 50 examples at 30k. Exact match is the primary metric.

The evidence base contains no populated needle-removed floor-control table. We therefore do not cite a measured token-accuracy floor. The observed 3B NIAH/VT exact-match values are reported directly.

## 4.4 Position-binned perplexity

Position bins are available only at 3B. They localize where dense-deployment loss grows within 30k sequences.

## 4.5 Downstream and efficiency evaluation

LongBench and MMLU/ARC are available at 3B. Smaller-scale LongBench summaries pool deployment configurations and are not used for unqualified cross-arm claims.

The valid 3B efficiency measurement is a clean serial run with one job per GPU. Earlier contended measurements are retracted.

---

# 5. Results

## 5.1 Cross-scale headline: in-span deployment robustness

All three scales agree that sparse-trained arms degrade less than Dense under in-span deployment sparsification.

**Table 2. Ratio to each arm’s own dense-deployment perplexity at the tightest shared four-block budget. All models are trained at 8k and evaluated at 8k.**

| Corpus | Scale | Dense | Mixed |
|---|---:|---:|---:|
| FineWeb | 365M | 1.732 | 1.318 |
| FineWeb | 1.2B | 1.743 | 1.275 |
| FineWeb | 3B | 1.743 | 1.317 |
| PG19 | 365M | 1.829 | 1.307 |
| PG19 | 1.2B | 1.949 | 1.320 |
| PG19 | 3B | 1.882 | 1.330 |

The agreement is quantitatively close. On FineWeb, the Dense degradation ratios are 1.732, 1.743, and 1.743 from 365M to 3B, while Mixed obtains 1.318, 1.275, and 1.317. On PG19, Dense degrades by 1.829–1.949× and Mixed by only 1.307–1.330×.

The effect does not attenuate over the measured scale range. At 365M, these means aggregate five training seeds for Dense and Mixed:

**Table 3. 365M in-span random-mask perplexity, mean \(\pm\) across-seed standard deviation.**

| Corpus | Deployment | Dense, \(n=5\) | Mixed, \(n=5\) |
|---|---|---:|---:|
| FineWeb | Dense | 18.540 ± 0.161 | 18.877 ± 0.043 |
| FineWeb | Top-k 4 | 32.120 ± 1.063 | 24.882 ± 0.072 |
| PG19 | Dense | 46.593 ± 0.698 | 47.239 ± 0.360 |
| PG19 | Top-k 4 | 85.219 ± 4.469 | 61.724 ± 0.642 |
| arXiv | Dense | 22.536 ± 0.491 | 23.390 ± 0.391 |
| arXiv | Top-k 4 | 68.761 ± 1.767 | 42.585 ± 0.851 |

Dense has slightly better or similar dense-deployment perplexity, but its sparse-deployment degradation is much larger. This distinction is important: the result concerns tolerance to deployment sparsity, not an overall language-model quality advantage.

---

## 5.2 The 3B tier: held-out selectors, passkey retrieval, and position-localized failure

### 5.2.1 Held-out structured selectors

At the common 12.5% budget, Mixed has lower perplexity than Dense in all 18 combinations of three corpora and six held-out selectors. A sparse-trained arm is best in all 18 cells; Mixed is best in 16 and M→D20 in 2.

**Table 4. 3B perplexity at 8k and a 12.5% selector budget. All values are single-seed.**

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

For Mixed versus Dense, the median relative perplexity reduction is 4.48%, ranging from 0.31% to 13.32%. At full attention, the arms are nearly matched—for example, arXiv perplexity is 12.978, 13.004, and 12.906—showing that the selector advantage is specific to sparse deployment.

Random masks are more closely aligned with Mixed’s training exposure and therefore provide a less demanding transfer test. On 3B PG19, dense-deployment perplexities are 26.054, 25.676, and 25.560; at top-k 4 they become 49.023, 34.144, and 35.528, corresponding to degradation ratios of 1.88×, 1.33×, and 1.39×.

### 5.2.2 Passkey retrieval

**Table 5. Mean 3B passkey exact match over five depths.**

| Context | Deployment | Dense | Mixed | M→D20 |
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

Mixed equals or exceeds Dense in 14 of 15 context–budget cells, with a three-way tie at zero under 30k dense deployment.

At 8k dense deployment, Dense has a recency profile. Its exact match is 0.000 at depth 0.3 and 0.060 at depth 0.5, rising to 0.930 and 0.960 at depths 0.7 and 0.9. Mixed obtains 1.000, 0.980, 1.000, and 1.000. This full-attention difference is an in-span capability observation, not a sparse-deployment robustness comparison.

At 8k top-k 31 and depth 0.9, Dense scores 0.030 while Mixed and M→D20 both score 0.990. At 16k top-k 64, Mixed obtains 0.350 at depth 0.3 and 0.540 at depth 0.5, versus 0.000 for Dense at both depths.

At 30k, dense deployment produces zero exact match for all arms. Moderate sparsification restores Mixed to 0.172 and M→D20 to 0.144 at top-k 60, while Dense remains at 0.004.

These are single-seed results from one prompt format. They should not be generalized to all retrieval tasks.

### 5.2.3 NIAH and variable tracking are uniform nulls

Across every evaluated 3B NIAH multi-key, NIAH multi-value, and variable-tracking cell, exact match is 0.000 for all arms.

Token accuracy is nonzero but cannot be interpreted as successful retrieval. For 8k NIAH multi-value, token accuracy ranges from 0.474 to 0.491 for Dense, 0.471 to 0.484 for Mixed, and 0.467 to 0.484 for M→D20. The missing floor-control table prevents a measured floor correction. We therefore report this family as a null and do not use raw token accuracy as retrieval evidence.

### 5.2.4 Far-tail position behavior

**Table 6. 3B FineWeb position-binned perplexity at 30k under full attention.**

| Token positions | Dense | Mixed | M→D20 |
|---|---:|---:|---:|
| 1–3,840 | 10.148 | 10.215 | 10.156 |
| 3,841–7,680 | 9.480 | 9.619 | 9.558 |
| 7,681–11,520 | 10.247 | 10.305 | 10.201 |
| 11,521–15,360 | 13.012 | 12.087 | 12.361 |
| 15,361–19,199 | 19.270 | 14.702 | 21.469 |
| 19,200–23,039 | 37.664 | 21.965 | 62.045 |
| 23,040–26,879 | 119.020 | 52.003 | 231.561 |
| 26,880–30,719 | 244.458 | 98.458 | 451.265 |

M→D20 tracks Mixed early and then diverges beyond the 8k training span. Its final-bin perplexity exceeds both Mixed and Dense. Cross-scale evidence below narrows this observation: terminal dense annealing is not generally destructive under sparse deployment, but it can be damaging under far-out-of-span full attention.

---

## 5.3 The 1.2B tier: the mechanism and anneal-direction ablations

### 5.3.1 Fixed versus Resampled

The primary mechanism analysis contains 62 fully conditioned, seed-clean Fixed/Resampled cells across 365M and 1.2B. All arms are single-seed.

**Table 7. Fixed-versus-Resampled summary. Positive values favor Resampled.**

| Quantity | Result |
|---|---:|
| Matched evaluation conditions | 62 |
| Favor Resampled | 58 |
| Favor Fixed | 4 |
| Median relative advantage | +1.42% |
| Interquartile range | +0.59% to +3.95% |
| Full range | −0.66% to +10.27% |
| Near-full/loose-budget advantage | +0.41% |
| Tightest-budget advantage | +7.11% |

The budget dependence repeats within each major in-span random-mask stratum.

**Table 8. Median Resampled advantage over Fixed along in-span random-mask ladders.**

| Scale | Train context | Evaluation context | Dense | Loose | Intermediate | Tight | Tightest |
|---|---:|---:|---:|---:|---:|---:|---:|
| 365M | 8k | 8k | +1.35% | +1.02% | +2.21% | +5.12% | +7.90% |
| 365M | 30k | 30k | +0.16% | +0.30% | +1.03% | +2.82% | +5.11% |
| 1.2B | 30k | 30k | +0.43% | +0.77% | +1.94% | +4.35% | +8.80% |

The direction is monotone with tighter deployment budgets in each listed stratum. At dense or near-full attention, Fixed and Resampled are close. Their separation grows as more edges are removed.

The four Fixed wins are all at loose budgets and below 0.7%:

- 1.2B/train-30k, 8k streaming top-k 31: 24.824 versus 24.987;
- 1.2B/train-30k, 30k PG19 dense deployment: 64.454 versus 64.747;
- 1.2B/train-30k, 8k streaming top-k 16: 30.316 versus 30.370;
- 1.2B/train-30k, 4k H2O top-k 256: 28.265 versus 28.307.

The 62 conditions are not independent replicates. They reuse checkpoint pairs across budgets and corpora, and each arm has \(n=1\). No permutation test or significance claim is valid.

### 5.3.2 Config-verified selection-agnosticism

An independent 1.2B checkpoint comparison explicitly verifies the training configurations: Dense; Fixed with one mask reused throughout; and Resampled with an effectively fresh mask each step.

It compares the perplexity gap between random-mask and top-k deployment at the same keep budget. A smaller gap indicates less dependence on which tokens are retained.

**Table 9. Random-mask versus top-k perplexity gap at keep 4. Lower is more selection-agnostic.**

| Arm | FineWeb | PG19 | arXiv |
|---|---:|---:|---:|
| Dense | 8.87 | 26.31 | 26.66 |
| Fixed | 6.02 | 14.92 | 13.02 |
| Resampled | **3.79** | **8.53** | **7.86** |

The ordering is strict on all three corpora:

\[
\text{Resampled} < \text{Fixed} < \text{Dense}.
\]

Static sparse exposure accounts for part of the improvement, while per-step resampling supplies an additional directional gain.

The same checkpoints have FineWeb perplexities of 12.47, 12.66, and 12.71 for Dense, Resampled, and Fixed, indicating little clean-language-model cost in this comparison.

### 5.3.3 Pattern-seed noise

At 365M, two independently drawn fixed patterns co-occur in 37 pooled RULER cells. The median absolute difference between Fixed-s1 and Fixed-s2 is 3.10%, with a maximum of 19.14%. The corresponding median absolute Fixed-versus-Resampled differences are 3.56% and 4.05%.

Thus RULER cannot distinguish a resampling effect from fixed-pattern luck at 365M. The mechanism claim rests on fully conditioned perplexity ladders and the config-verified 1.2B selection-agnosticism comparison, not on pooled RULER token accuracy.

### 5.3.4 A failure regime for Resampled

Resampled is not uniformly better. In seed-confounded 1.2B/train-8k evaluations under full attention far beyond the training span, it is catastrophically worse than Fixed. On FineWeb at 30k dense deployment, Fixed obtains 72.592 while Resampled obtains 204.402; on PG19, the values are 116.479 and 236.650.

These cells are single-seed and seed-confounded. Once sparse deployment is applied, the ordering generally reverses. We report the observation as a warning, not as a replicated mechanism result.

---

### 5.3.5 Anneal direction

The complete six-arm anneal-direction control exists at 1.2B/train-8k.

**Table 10. Median recovery of the Dense-to-Mixed robustness gap. Degenerate top-k 120 and dense rows are excluded.**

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

At 7 of 9 budgets, the M→D arms recover 0.87–0.94 of the Dense-to-Mixed gap. Across all nondegenerate budgets, their range is 0.56–0.96. D→M recovers only 0.03–0.61 and never reaches either M→D arm.

Robustness therefore tracks the regime occupying most of training, not the final phase. Ending with 10–20% dense training costs an M→D model roughly 5–10% of its robustness at typical budgets. Ending with 20% sparse training buys a D→M model only approximately 40–60% of the robustness it lacks at many budgets, and less at the loosest nondegenerate budgets.

This mapping is asymmetric. A terminal sparse phase helps, but it does not substitute for sparse-majority pretraining.

### 5.3.6 Anneal length is not a dose response

On fully conditioned random-mask perplexity, M→D20 versus M→D10 changes direction with scale:

| Scale | Cells favoring M→D20 | Median relative difference |
|---|---:|---:|
| 365M/train-8k | 11/30 | −0.75% |
| 1.2B/train-8k | 33/57 | +0.18% |

At 365M, the shorter dense anneal is mildly better; at 1.2B, the fully conditioned result is approximately a tie. We therefore find no consistent effect of choosing a 10% versus 20% terminal dense phase.

A separate exception occurs at 1.2B/train-8k under 30k full-attention deployment:

**Table 11. Far-out-of-span full-attention perplexity at 1.2B.**

| Corpus | Mixed | Dense | M→D10 | M→D20 |
|---|---:|---:|---:|---:|
| arXiv | 27.927 | 31.672 | 38.444 | 32.551 |
| FineWeb | 25.146 | 32.756 | 56.954 | 42.787 |
| PG19 | 54.945 | 60.877 | 103.826 | 83.436 |

The longer dense anneal is better than the shorter one in this regime, but both annealed arms are worse than both Mixed and Dense.

---

## 5.4 The 365M tier: the only multi-seed statistical evidence

The 365M/train-8k Dense, Mixed, and M→D20 arms each have five genuine training seeds; M→D10 has three. The in-span random-mask means in Table 3 show that the robustness gap persists across this replicate set.

A separate paired analysis reports relative Mixed-versus-Dense effects under 30k evaluation. Its source labels the experiment “30k” without explicitly stating the training context. Coverage accounting and matching values indicate train-8k models evaluated at long context, but this is inferred rather than directly recorded.

**Table 12. Selected paired 365M effects. Positive values favor Mixed.**

| Corpus | Selector | Top-k | \(n\) | Dense | Mixed | Effect | 95% CI | Exact \(p\) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| FineWeb | Quest | 240 | 4 | 35.555 | 30.899 | +13.1% | [+10.7%, +16.0%] | 0.125 |
| FineWeb | Quest | 120 | 4 | 29.721 | 26.628 | +10.3% | [+7.8%, +13.3%] | 0.125 |
| FineWeb | Quest | 60 | 4 | 21.781 | 22.021 | −1.1% | [−3.8%, +0.5%] | 0.750 |
| FineWeb | Quest | 30 | 4 | 19.501 | 20.225 | −3.7% | [−5.6%, −2.3%] | 0.125 |
| PG19 | H2O | 120 | 5 | 55.977 | 55.205 | +1.4% | [+0.7%, +2.1%] | 0.0625 |
| PG19 | H2O | 60 | 5 | 47.277 | 48.714 | −3.0% | [−3.8%, −2.4%] | 0.0625 |
| PG19 | H2O | 30 | 5 | 46.320 | 47.133 | −1.8% | [−2.7%, −1.0%] | 0.0625 |
| PG19 | Sink+Local | 120 | 5 | 64.947 | 61.425 | +5.4% | [+3.6%, +7.2%] | 0.0625 |
| PG19 | Sink+Local | 60 | 5 | 47.177 | 49.773 | −5.5% | [−7.9%, −2.7%] | 0.0625 |
| arXiv | Sliding | 60 | 4 | 23.642 | 26.289 | −11.2% | [−13.9%, −8.7%] | 0.125 |

The sign changes with budget: Mixed is better in 10 of 12 loose-budget rows and worse in 13 of 14 tight-budget rows in the complete paired table. However, the source does not state evaluation length clearly enough to map these top-k counts to comparable budget fractions. This unresolved provenance prevents a clean reconciliation with the fully conditioned in-span ladders, where Mixed’s relative advantage grows as the fractional budget tightens.

Among the seven \(n=5\) rows that attain the minimum exact \(p=0.0625\), three favor Mixed and four favor Dense. The source’s earlier “7/31 Mixed wins” summary is direction-blind and incorrect; the paired table contains 32 rows.

---

## 5.5 Long-context behavior: separating train-8k from train-30k

### 5.5.1 Onset of the out-of-span U-curve

For train-8k Dense models, full attention remains best at 16k under random masks.

**Table 13. Dense-arm arXiv perplexity at 16k.**

| Scale | Dense deployment | Best listed sparse comparison |
|---|---:|---:|
| 365M | **24.701** | 27.482 at top-k 64 |
| 1.2B | **16.674** | 18.572 at top-k 64 |
| 3B | **13.989** | 15.553 at top-k 64 |

The collapse appears at 30k for the scales with measured Dense arms.

**Table 14. Train-8k arXiv perplexity at 30k.**

| Scale | Arm | Dense | Top-k 120 | Top-k 60 | Top-k 30 | Top-k 15 |
|---|---|---:|---:|---:|---:|---:|
| 1.2B | Dense | 31.672 | 20.764 | 22.773 | 28.940 | 38.353 |
| 1.2B | Mixed | 27.927 | 19.552 | 18.759 | 20.906 | 24.889 |
| 3B | Dense | 29.273 | 18.577 | 19.493 | 24.718 | 32.174 |
| 3B | Mixed | 21.872 | 16.053 | 15.549 | 17.068 | 20.151 |

At both 1.2B and 3B, moderate sparsification improves perplexity relative to full attention. Over-sparsification eventually reverses the gain. For Dense on arXiv, top-k 15 becomes worse than dense deployment: 38.353 versus 31.672 at 1.2B and 32.174 versus 29.273 at 3B.

The crossover is corpus-dependent. On 3B PG19 using the 12-window evaluation, Dense improves from 66.328 under full attention to 43.671 at top-k 15; Mixed improves from 43.636 to 31.935; M→D20 improves from 63.266 to 33.167. Thus sparsification rescues the collapse up to a point, but whether the tightest budget crosses above the dense baseline depends on corpus and arm.

At 365M, the Mixed arm shows a U-curve at 30k—38.924 under full attention, 29.465 at top-k 120, 29.128 at top-k 60, and 32.484 at top-k 30—but the 365M Dense arm was not measured at this evaluation length. The Dense-collapse claim is therefore confirmed at 1.2B and 3B, not at 365M.

### 5.5.2 Train-30k controls

For train-30k models, 30k evaluation is in span and must not be pooled with train-8k extrapolation results.

At 365M/train-30k on arXiv, Dense deployment is best: 14.723 versus 15.079 at top-k 120. On PG19, dense deployment and top-k 120 are approximately tied at 27.108 and 27.057. This control supports interpreting the train-8k 30k U-curve as a training-span phenomenon rather than an intrinsic property of long documents.

The 1.2B/train-30k PG19 dense-deployment row is anomalous: Dense, Fixed, and Resampled obtain 65.112, 64.454, and 64.747, while Mixed and M→D20 obtain 19.832 and 18.794. The corresponding arXiv values are normal and tightly clustered. We treat the PG19 cell as a likely data or evaluation defect and do not use it for a substantive claim.

---

## 5.6 Dense-anneal damage is narrow and scale-dependent

**Table 15. Train-8k, 30k evaluation, full-attention perplexity. Lower is better. The 3B PG19 row uses the 24-window values.**

| Scale | Corpus | Mixed | M→D20 | Dense | Observation |
|---|---|---:|---:|---:|---|
| 365M | arXiv | 38.924 | **35.169** | Not measured | Anneal better |
| 365M | FineWeb | 30.684 | **28.716** | Not measured | Anneal better |
| 365M | PG19 | 67.867 | **63.450** | Not measured | Anneal better |
| 1.2B | arXiv | **27.927** | 32.551 | 31.672 | M→D20 worse than both |
| 1.2B | FineWeb | **25.146** | 42.787 | 32.756 | M→D20 worse than both |
| 1.2B | PG19 | **54.945** | 83.436 | 60.877 | M→D20 worse than both |
| 3B | arXiv | **21.872** | 27.280 | 29.273 | Worse than Mixed |
| 3B | FineWeb | **19.465** | 33.861 | 26.945 | Worse than both |
| 3B | PG19 | **43.273** | 63.269 | 67.949 | Worse than Mixed |
| 3B | Gutenberg | **16.058** | 17.169 | 24.677 | Mildly worse than Mixed |
| 3B | PubMed | **15.190** | 21.616 | 21.037 | Worse than both |

Relative to Mixed, M→D20 is 6–10% better at 365M, 17–70% worse at 1.2B, and 7–74% worse at 3B. FineWeb agrees closely between 1.2B and 3B: +70.2% and +74.0% anneal damage. PG19 likewise gives +51.9% and +46.2%.

This is a clean cross-scale disagreement. The large damage appears at 1.2B and 3B but not at 365M, where the Dense control is also missing. Possible explanations include a scale threshold, absent long-context capability at 365M, or single-seed variation.

Crucially, the damage is confined to far-out-of-span full attention. Under sparse deployment, the 1.2B M→D arms remain close to Mixed. For example, at 30k arXiv top-k 60, Mixed obtains 18.759 and M→D20 19.476. At 8k and 16k, M→D retains approximately 90% of the Dense-to-Mixed robustness gap.

---

## 5.7 Downstream compatibility at 3B

**Table 16. 3B LongBench results.**

| Task | Examples | Dense | Mixed | M→D20 |
|---|---:|---:|---:|---:|
| 2WikiMQA | 200 | 9.595 | 9.349 | 9.662 |
| MultiFieldQA-en | 150 | 12.638 | 11.835 | 12.129 |
| NarrativeQA | 200 | 0.953 | 1.082 | 1.000 |
| Qasper | 200 | 6.209 | 6.478 | 5.990 |

No arm leads every task. Smaller-scale LongBench aggregates omit deployment configuration and are not used for cross-arm conclusions.

**Table 17. Aggregate 3B MMLU and ARC-Challenge.**

| Task | Shots | Dense | Mixed | M→D20 |
|---|---:|---:|---:|---:|
| MMLU | 0 | 0.2552 | 0.2531 | 0.2513 |
| MMLU | 5 | 0.2533 | 0.2623 | 0.2657 |
| ARC-Challenge accuracy | 0 | 0.3319 | 0.3464 | 0.3524 |
| ARC-Challenge normalized | 0 | 0.3498 | 0.3660 | 0.3660 |
| ARC-Challenge accuracy | 25 | 0.3652 | 0.3524 | 0.3532 |
| ARC-Challenge normalized | 25 | 0.3814 | 0.3976 | 0.3968 |

These single-seed measurements show no large general-capability penalty associated with sparse exposure.

---

# 6. Interpretation and Mechanism

## 6.1 Sparse exposure supplies baseline robustness

Fixed is generally more robust than Dense, showing that sparse exposure alone changes the learned solution. A model trained while some communication edges are consistently absent can adapt to operating with fewer edges.

## 6.2 Resampling adds selection-agnosticism

Resampled improves over Fixed most clearly at tight deployment budgets. The config-verified selection-agnosticism experiment gives the decisive ordering:

\[
\text{Resampled} < \text{Fixed} < \text{Dense}
\]

for random-versus-top-k perplexity gap on all three corpora.

This pattern is consistent with resampling discouraging dependence on one particular sparse graph. Static exposure teaches the model to function on one restricted graph; resampling additionally teaches it to tolerate changes in which edges survive.

The conclusion remains directional because every Fixed/Resampled checkpoint pair is single-seed.

## 6.3 Training majority matters more than training endpoint

If robustness were controlled mainly by the final phase, D→M should approach Mixed and M→D should approach Dense. The opposite pattern appears. M→D retains most Mixed robustness, while D→M remains much closer to Dense.

This suggests that robust communication strategies are learned cumulatively during the majority training regime. A short terminal phase can adjust them but does not symmetrically create or erase them.

## 6.4 Why is annealing asymmetric?

One hypothesis is that sparse-majority training builds redundant information pathways that remain useful after a short dense phase. Dense-majority training may instead consolidate reliance on globally available edges; a short sparse phase can reduce this reliance but cannot reconstruct the full set of distributed strategies.

This interpretation is compatible with the recovery fractions but is not directly established by representation-level measurements.

## 6.5 Full attention beyond the training span is a distinct regime

The 30k U-curve, tight-local-selector convergence, and train-30k controls are consistent with a locality or RoPE-extrapolation explanation. At 30k, an 8k-trained model encounters relative positions absent during training. Moderate sparsification may suppress harmful interactions at those distances. Excessive sparsification then removes useful context, producing the rising right arm of the U-curve.

The severe full-attention failures of M→D20 and seed-confounded Resampled models should therefore not be generalized to ordinary sparse deployment.

## 6.6 Scale disagreement is informative

M→D20 improves over Mixed at 365M but degrades sharply at 1.2B and 3B under far-out-of-span full attention. This disagreement may identify a capability threshold: larger models may learn long-range computations that are more vulnerable to terminal dense recalibration. The current evidence cannot distinguish that explanation from seed effects.

---

# 7. Measurement Validity and Evaluation Integrity

## 7.1 Conditioning and pooling

Random-mask perplexity retains evaluation context, corpus, pattern, and budget and is the primary evidence.

For 365M and 1.2B:

- structured-selector cells pool context and corpus;
- RULER cells pool context and depth;
- efficiency cells pool context;
- LongBench cells omit deployment configuration.

These summaries are not used for unqualified cross-arm claims unless the compared arms share the same evaluation mixture. The clean 3B structured-selector table is exempt because it retains context and corpus.

## 7.2 Missing floor control

The RULER needle-removed floor-control section contains no rows. No measured floor value is therefore available in the evidence base. We rely on exact-match observations and report the 3B NIAH/VT family as a null.

## 7.3 Perplexity reconciliation

For 3B FineWeb at 30k dense deployment, position-bin reconstruction matches aggregate perplexity exactly:

| Arm | From bins | Aggregate | Relative error |
|---|---:|---:|---:|
| Dense | 26.860 | 26.860 | 0.000% |
| Mixed | 19.421 | 19.421 | 0.000% |
| M→D20 | 33.801 | 33.801 | 0.000% |

## 7.4 Sampling stability

Repeating the 3B 30k PG19 evaluation with 12 and 24 windows changes cells by −1.6% to +2.4%. Dense dense-deployment perplexity changes from 66.328 to 67.949, Mixed from 43.636 to 43.273, and M→D20 from 63.266 to 63.269.

Differences below approximately 2.4% in this evaluation are within observed sampling variation. All cited PG19 30k values are labeled by window count where ambiguity matters.

## 7.5 Selector execution

The 3B selector implementation requires compilation; otherwise it silently executes dense attention. Reported selector results use compilation. The random-mask entry point passes its mask explicitly and was unaffected.

## 7.6 Throughput null

All 3B arms share architecture and inference kernels. Their weights cannot cause a meaningful arm-specific speed difference.

**Table 18. Clean serial throughput at 8k dense deployment.**

| Arm | Tokens/s |
|---|---:|
| Dense | 47,794 |
| Mixed | 47,889 |
| M→D20 | 47,919 |

The spread is below 0.3%. An earlier apparent 2.4× M→D20 advantage was caused by GPU contention and is retracted. The current efficiency figure generator reads those discarded values and must be corrected before use.

## 7.7 Provenance of the paired 365M table

The paired 365M table provides the only exact tests, but its “30k” label does not explicitly distinguish training from evaluation context. Coverage and matching values indicate train-8k models evaluated at long context, but this remains an inference. Its budget labels also cannot be converted confidently into fractional densities from the available source. We therefore report its sign reversal without forcing it into the fully conditioned budget trend.

---

# 8. Limitations

## 8.1 Uneven replication

Only the 365M Dense, Mixed, M→D20, and M→D10 arms have at least three genuine training seeds. Every 3B arm is single-seed. Fixed versus Resampled and D→M have no multi-seed evidence at any scale.

## 8.2 No conventional significance threshold

With five paired seeds, the smallest possible exact two-sided \(p\)-value is 0.0625. No result can support \(p<0.05\). For single-seed arms, no permutation test exists.

## 8.3 Mechanism not evaluated at 3B

The Fixed-versus-Resampled ablation exists at 365M and 1.2B only. There is no 3B Fixed arm, and the trained 3B Resampled checkpoint has zero evaluation rows. The resampling mechanism therefore remains unverified at the largest scale.

## 8.4 Anneal direction is single-scale

D→M10 and D→M20 exist only at 1.2B/train-8k and have one seed each. The anneal asymmetry is a directional result requiring replication.

## 8.5 No anneal-length dose response

M→D10 versus M→D20 changes sign between 365M and 1.2B, with median fully conditioned differences below 1%. The data do not support a monotonic effect of annealing for 10% versus 20%.

## 8.6 Length-generalization confound

For train-8k models, 30k evaluation mixes deployment sparsity with positional extrapolation. Train-30k models provide an in-span control, but the arm matrix differs and one 1.2B PG19 dense-deployment cell is anomalous.

Train-8k and train-30k results must never be pooled.

## 8.7 Nonuniform sparse rescue

Moderate sparsification often repairs 30k full-attention collapse, but tighter sparsity can erase or reverse the gain. The crossover varies by corpus and arm. “Sparsity rescues long context” is therefore incomplete without a budget qualifier.

## 8.8 Pattern-seed sensitivity

At 365M, changing the static mask alters pooled RULER token accuracy by a median absolute 3.10%, comparable to the Fixed-versus-Resampled difference on that benchmark. Mechanism claims from RULER are consequently unsupported.

## 8.9 Retrieval scope

The 3B passkey result uses one prompt format and one training seed. The NIAH/VT configurations produce zero exact match throughout and do not distinguish arms.

## 8.10 Pooled evaluation sections

Several smaller-scale selector, RULER, efficiency, and LongBench summaries discard conditioning dimensions. They are useful for diagnostics but cannot generally support causal cross-arm comparisons.

---

# 9. What Would Most Strengthen This Work

1. **Evaluate the trained 3B Resampled checkpoint.** A single complete perplexity ladder would extend the mechanism ablation to the largest scale.

2. **Train another Fixed and Resampled seed.** One additional matched seed at any scale would make the central mechanism comparison statistically testable rather than purely directional.

3. **Evaluate 365M Dense at 30k.** This would determine whether the out-of-span Dense collapse extends across all three scales.

4. **Replicate the 1.2B D→M arms.** The majority-regime asymmetry is currently single-scale and single-seed.

5. **Run matched train-8k and train-30k arm matrices.** This would isolate positional extrapolation without changing scale or available arms.

6. **Regenerate floor-controlled retrieval evaluations.** Needle-removed controls should be tabulated, and passkey should be repeated across prompts and target formats.

7. **Measure representation-level redundancy.** Edge ablations, path multiplicity, and information recovery could directly test the proposed selection-agnostic mechanism.

8. **Repair evaluation provenance.** Future digests should retain context, corpus, depth, selector, deployment density, checkpoint, and seed in every cell key.

9. **Regenerate efficiency figures from serial data.** Serving benchmarks should vary density while holding weights, hardware allocation, batch size, and kernels fixed.

---

# 10. Conclusion

Sparse-attention exposure during pretraining improves robustness to deployment-time sparsification across 365M, 1.2B, and 3B models. The cross-scale agreement is unusually close: on in-span FineWeb at the tightest shared budget, Dense degrades by approximately 1.74× at every scale, while Mixed degrades by approximately 1.28–1.32×. At 3B, sparse-trained arms also beat Dense across all 18 held-out selector cells.

The smaller-scale mechanism ablation shows that static sparse exposure explains only part of this behavior. Across 62 matched evaluation conditions, Resampled usually outperforms Fixed, and the advantage grows as the deployment budget tightens. A separate config-verified comparison places Fixed strictly between Dense and Resampled on selection-agnosticism. Because all relevant checkpoint pairs are single-seed, this is a consistent directional finding rather than statistical evidence.

Annealing reveals an additional asymmetry. Sparse-majority M→D models retain most of the robustness learned during sparse training. Dense-majority D→M models gain only a minority of it. Robustness therefore tracks the majority training regime rather than simply the final phase. Terminal dense annealing is damaging chiefly under far-out-of-span full attention, not under ordinary sparsified deployment, and the damage appears at 1.2B and 3B but not at 365M.

The evidence supports training models on variable sparse graphs when deployment attention will be constrained or changeable. It does not support a universal advantage under every budget, context, or full-attention extrapolation regime. Replicated Fixed/Resampled and anneal-direction experiments are the next requirement for turning these directional findings into general training principles.

---

# Appendix A. Figure Captions

**Figure 1: Cross-scale in-span robustness.** Ratio of sparse-deployment perplexity to each arm’s own dense-deployment perplexity at 365M, 1.2B, and 3B. Dense degradation is closely matched across scales and substantially exceeds Mixed degradation.

**Figure 2: Fixed versus Resampled budget dependence.** Relative perplexity improvement of Resampled over Fixed across seed-clean, fully conditioned random-mask ladders. The same checkpoints contribute multiple conditions; error bars must not imply independent experiments.

**Figure 3: Selection-agnosticism ablation.** Difference between random-mask and top-k perplexity at keep 4 for config-verified Dense, Fixed, and Resampled 1.2B checkpoints. Fixed is strictly intermediate on FineWeb, PG19, and arXiv.

**Figure 4: Anneal-direction asymmetry.** Recovery of the Dense-to-Mixed robustness gap for M→D10, M→D20, D→M10, and D→M20. Degenerate top-k 120 and dense-deployment rows are omitted.

**Figure 5: 3B held-out-selector transfer.** Perplexity at 8k and a 12.5% budget under H2O, MoBA, MoBA-top-k, Quest, sink-plus-local, and sliding attention. A sparse-trained arm is best in all 18 corpus–selector cells.

**Figure 6: Passkey exact match by depth and deployment budget.** Mixed retains retrieval across more positions and budgets than Dense. The 8k full-attention gap is an in-span capability difference; sparse-budget comparisons test deployment robustness.

**Figure 7: Out-of-span U-curves.** Train-8k models evaluated at 30k. Moderate sparsification improves over full attention at 1.2B and 3B, while tighter budgets eventually raise perplexity. The crossover is corpus-dependent.

**Figure 8: Train-context control.** Separate panels for train-8k and train-30k models evaluated at 30k. The train-30k panel is in-span and must not be pooled with length-extrapolation results.

**Figure 9: Position-localized 3B failure.** FineWeb position-binned perplexity under 30k full attention. M→D20 reaches 451.265 in the final bin, compared with 244.458 for Dense and 98.458 for Mixed.

**Figure 10: Cross-scale dense-anneal disagreement.** M→D20 relative to Mixed under train-8k, 30k full-attention deployment. The anneal improves at 365M but degrades at 1.2B and 3B.

**Figure 11: Paired 365M budget reversal.** Relative Mixed-versus-Dense effects with paired confidence intervals. The source’s unresolved evaluation-length provenance must be stated in the caption.

**Figure 12: Serial throughput null.** Clean 3B throughput measurements as a function of deployment density. Arms overlap because architecture and kernels are identical. The discarded contended measurements must not be plotted.

---

# Appendix B. Reporting Checklist

- Report training context separately from evaluation context.
- Never pool train-8k and train-30k rows.
- Label 3B 30k PG19 results as 12-window or 24-window.
- Treat Fixed/Resampled and D→M results as single-seed.
- Do not treat 62 evaluation cells as 62 independent experiments.
- Do not use pooled smaller-scale selector, RULER, efficiency, or LongBench values without their provenance caveat.
- Do not cite a measured RULER floor; the floor-control table is empty.
- Do not interpret raw NIAH/VT token accuracy as retrieval.
- Do not report \(p<0.05\); it is unattainable.
- Do not claim an arm-specific throughput advantage.
- Do not claim a 10%-to-20% anneal-length dose response.
- Do not imply that resampling was verified at 3B.
