# Training Attention Graphs for Deployment Robustness: Sparse Exposure, Resampling, and Anneal Asymmetry Across Scale

## Abstract

Deploying a densely pretrained language model with sparse attention changes its computational graph after training. We study how sparse-attention exposure, per-step graph resampling, and the direction of dense–sparse training transitions affect robustness to inference-time attention budgets. The experiments span 365M, 1.2B, and 3B models trained at 8k or 30k context.

The central annealing result is asymmetric. At 1.2B, models trained sparsely for most of pretraining and densely for the final 10–20% retain 0.87–0.94 of the Dense-to-Mixed robustness gap at 7 of 9 nondegenerate deployment budgets. Models trained densely for most of pretraining and sparsely at the end recover only 0.03–0.61 and never reach the sparse-majority arms. A longer terminal sparse phase improves recovery at all 9 budgets, but its ceiling remains below sparse-majority training. Robustness therefore tracks the majority training regime more than the final phase.

A Fixed-versus-Resampled ablation isolates mask stochasticity at smaller scales. Across 62 fully conditioned evaluation conditions, 58 favor Resampled, with a median advantage of 1.42%. This omnibus count spans separately reported train-8k and train-30k strata and is not an inferential pooled estimate. Within all three in-span random-mask ladders, the Resampled advantage grows as the budget tightens; at the tightest pooled budget fraction of 0.0625, the median advantage is 7.90%. Every relevant checkpoint pair is single-seed. An independently config-verified 1.2B comparison places Fixed strictly between Dense and Resampled on selection-agnosticism and shows passkey exact match of 0.01, 0.93, and 0.79 for Dense, Resampled, and Fixed under native attention.

The underlying deployment-robustness effect agrees quantitatively across scale. At the tightest shared in-span FineWeb budget, Dense perplexity degrades by 1.732×, 1.743×, and 1.743× at 365M, 1.2B, and 3B, while Mixed degrades by 1.318×, 1.275×, and 1.317×. For train-8k models evaluated at 30k, the out-of-span U-curve appears in both Dense and Mixed at 365M and agrees qualitatively with 1.2B and 3B. In a seed-43 matched comparison, Dense reaches its minimum at top-k 120, while Mixed reaches a deeper and wider minimum at top-k 60. On arXiv, Dense rises beyond its own full-attention baseline to ratios of 1.170 at top-k 30 and 1.525 at top-k 15, while Mixed remains at or below 0.988 throughout. At 3B, sparse-trained arms beat Dense in all 18 held-out selector–corpus cells. Mixed strictly exceeds Dense in 14 of 15 passkey context–budget cells and ties it in the fifteenth. A raw-TSV audit further recovers an independent NIAH multi-key result that was miscompiled as floor data: Mixed beats Dense in all 9 context–budget cells, including 0.268 versus 0.100 exact match at 8k and top-k 32, with a 0.000 exact-match floor.

The robustness difference has a measurable deployment value. Because throughput varies by at most 0.497% across arms at matched context and budget, matched-budget comparisons are iso-throughput and iso-memory. At 8k and top-k 16, Dense pays 1.06% perplexity per 1% throughput gained on arXiv while Mixed pays 0.21%, a 5.0× cheaper exchange rate; on PG19 the rates are 0.31% and 0.05%, a 6.2× difference. Mixed beats Dense in 38 of 42 in-span sparsified cells at matched throughput. The absolute 8k speedup ceiling is nevertheless only 1.15×; it rises to 1.55× at 30k, where large Pareto gains primarily reflect rescue of pathological out-of-span full attention. These 3B frontier results remain single-seed and descriptive.

An earlier framing that terminal dense annealing globally destroys robustness is retracted, and so is the narrower claim that the damage is confined to full attention. The penalty is monotone in deployment budget: negligible at tight budgets (1–5%), already 18–30% at the loosest sparsified budget measured (top-k 120), and severe at full attention (38–126%) at 1.2B and 3B. At 365M, M→D20 instead outperforms both Mixed and Dense under full attention on PG19 (63.450 against 73.462 and 67.867), sharpening the cross-scale disagreement; the corresponding arXiv margin is not resolvable because the Dense value comes from a different measurement family (see §5.6.3). The 3B tier is single-seed, and the only multi-seed evidence comes from 365M. In the seven best-powered paired PG19 cells, Mixed wins at loose budgets and Dense wins at tight budgets, each at the minimum attainable exact \(p=0.0625\).
---

# 1. Introduction

Sparse attention can reduce long-sequence inference cost by limiting which token pairs interact. A common deployment strategy is to pretrain densely and impose a sparse selector only at inference. This is operationally convenient, but it forces learned computations to run on attention graphs absent from training.

We ask four questions:

1. Does sparse-attention exposure during pretraining improve robustness to deployment-time sparsification?
2. Does repeatedly resampling the sparse graph help beyond exposure to one static sparse graph?
3. If training changes between dense and sparse regimes, is robustness governed by the final phase or by the regime occupying most of pretraining?
4. At a fixed inference budget—and therefore fixed throughput and memory—does training-time sparse exposure improve the attainable quality–cost frontier?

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

Clean serial measurements make the practical value measurable without attributing speed to model weights. At a matched context and sparse budget, all arms execute the same architecture and kernel; the maximum measured throughput spread is 0.497%. Budget determines speed, while training arm changes quality. Sparse exposure therefore does not make a model intrinsically faster: it lowers the quality cost of buying throughput by sparsifying deployment.

The results also establish a boundary between sparse robustness and length extrapolation. For train-8k models, random-mask full attention remains best at 16k but collapses by 30k at 1.2B and 3B. Structured selectors reveal an earlier inversion at 16k. Models trained at 30k provide an in-span control: within the Dense arm, full attention is better than sparse deployment. Thus the long-context U-curve depends jointly on training span and selector.

## Contributions

1. **A cost–quality frontier.** At matched 3B deployment budgets, throughput is arm-independent to within 0.497%, so quality comparisons are iso-throughput and iso-memory. Mixed buys 8k throughput at a 3–6× cheaper perplexity exchange rate in representative cells and beats Dense in 38 of 42 in-span sparsified cells.

2. **Anneal-direction asymmetry.** Sparse-majority M→D models retain most sparse robustness; dense-majority D→M models recover only part of it.

3. **A deployment-budget gradient for dense-anneal damage.** Terminal dense annealing is not globally destructive or confined to full attention: its penalty grows from roughly 1–5% at tight sparse budgets to 18–30% at top-k 120 and 38–126% at full attention.

4. **A direct resampling ablation.** Resampled usually outperforms Fixed under matched sparse exposure, with widening differences along in-span random-mask budget ladders.

5. **Two independent retrieval results.** Sparse-trained arms substantially outperform Dense on config-verified 1.2B and detailed 3B passkey sweeps; corrected 3B NIAH multi-key exact match independently agrees, with Mixed beating Dense in all 9 context–budget cells.

6. **Three-scale in-span robustness.** Dense degradation under sparse deployment is substantially greater than Mixed degradation at 365M, 1.2B, and 3B.

7. **Held-out selector transfer at 3B.** A sparse-trained arm wins all 18 in-span corpus–selector cells at a 12.5% budget.

8. **Multi-seed evidence of a budget reversal.** In the best-powered paired 365M PG19 cells, Mixed wins at loose budgets while Dense wins at tight budgets.

9. **An evaluation-integrity analysis.** We identify pooled summaries, a compiler swap between real RULER measurements and floor controls, a mislabeled checkpoint risk, an anomalous in-span cell, and a retracted throughput artifact.
---

# 2. Related Work

## 2.1 Sparse attention

Sparse Transformer factorizes attention into structured patterns [1], Longformer combines local windows with task-motivated global attention [2], and BigBird combines local, random, and global edges [3]. These systems establish that sparse graphs can support long sequences, but they primarily prescribe an architecture or attention pattern.

Deployment-time methods instead select a subset of cached tokens or blocks for an already trained model. H2O retains recent and heavy-hitter tokens [4]; Quest uses query-aware page selection [5]; and MoBA routes queries to selected key-value blocks [6]. We study a complementary question: how the distribution of attention graphs during pretraining changes tolerance to such deployment-time edge removal.

## 2.2 Stochastic computational structure

Dropout [7] and stochastic depth [8] discourage dependence on individual activations or residual paths by changing the computational graph during training. Per-step attention-mask resampling applies related stochasticity to token communication: unlike a fixed sparse architecture, it repeatedly changes which token-block edges are available. Our Fixed-versus-Resampled comparison isolates this distinction under matched sparse exposure.

## 2.3 Training-regime transitions

Curriculum learning demonstrates that the ordering of training examples or objectives can affect optimization [9], while continual-learning work documents asymmetric retention and overwriting across sequential regimes [10]. Our bidirectional M→D and D→M comparison asks whether sparse robustness follows the terminal phase, the majority regime, or a symmetric interpolation between them.

## 2.4 Long-context extrapolation

RoPE represents relative position through rotations whose phases extend beyond the positions observed during training [11]. Position Interpolation was proposed precisely because direct extrapolation of RoPE-based models can produce unstable attention scores [12]. Sparse or local deployment can remove never-observed long-distance interactions, so train-8k/eval-30k gains cannot be interpreted as pure sparse robustness. We keep train-8k and train-30k evidence separate.

## 2.5 Long-context evaluation

RULER expands needle-in-a-haystack testing into multiple retrieval, tracing, and aggregation tasks [13]. LongBench evaluates long-context behavior across question answering, summarization, few-shot learning, synthetic tasks, and code [14]. These benchmarks probe different capabilities and can have task-specific formatting floors. We therefore make exact match the primary retrieval metric and use needle-removed controls where available.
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
| 365M | Five-seed Dense/Mixed/M→D20 robustness; paired budget reversal; single-seed Fixed/Resampled; seed-matched 30k Dense/Mixed U-curves | 365M Dense retrieval checkpoint is unsafe; FineWeb Dense was not measured in G2 |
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

## 4.1 Sparse mask and budget definition

The sparse evaluations use 128-token blocks. For evaluation length \(L\), the evidence base defines the full block count as \(B=L/128\) and the nominal budget fraction as

\[
f=\frac{k}{B},
\]

where \(k\) is the reported top-k block budget. Thus \(B=64,128,240\) at 8,192, 16,384, and 30,720 tokens. The principal ladders use \(k=31/16/8/4\) at 8k, \(64/32/16/8\) at 16k, and \(120/60/30/15\) at 30k; “dense” denotes full attention. Realized densities differ slightly from nominal fractions. The evidence files do not isolate how much of that difference comes from causal feasibility or other implementation details.

The random-mask evaluator supplies a resampled block mask explicitly to all attention layers. Fixed training reuses one sampled sparse pattern, whereas Resampled and Mixed redraw a pattern every optimizer step. The source establishes matched exposure and block budget for Fixed-versus-Resampled comparisons; it does not tabulate one universal training budget shared by every scale and arm. The structured deployment selectors—H2O, MoBA, MoBA-top-k, Quest, sink-plus-local, and sliding—operate under their reported top-k budgets.

All experiments are autoregressive language-model evaluations. The evidence files do not specify the exact implementation order between causal masking and top-k block selection, whether any training layers are exempted from sparsification, or the handling of partially filled boundary blocks. We therefore do not infer those details.

## 4.2 Perplexity ladders

Random masks are evaluated over budgets on arXiv, FineWeb, PG19, and additional corpora. We report absolute perplexity and degradation relative to the same arm under full attention:

\[
R=
\frac{\mathrm{PPL}_{\mathrm{sparse}}}
{\mathrm{PPL}_{\mathrm{full}}}.
\]

## 4.3 Held-out selectors

The clean 3B selector sweep includes H2O, MoBA, MoBA-top-k, Quest, sink-plus-local, and sliding attention. None was used as a fixed training selector.

## 4.4 Retrieval

The 3B passkey sweep uses five needle depths, 100 examples per depth at 8k and 16k, and 50 at 30k. The config-verified 1.2B study reports mean passkey exact match over its evaluation set.

The compiled RULER floor-control section contains no rows because the compiler wrote the floor records into the real-data section. Corrected RULER analyses therefore use the raw real and needle-removed TSVs directly, including their matched exact-match and token-accuracy floors.

## 4.5 Long-context separation

Train-8k/eval-30k results measure both attention robustness and length extrapolation. Train-30k/eval-30k results are in span and are reported separately.

## 4.6 Position, downstream, and systems evaluation

Position-binned perplexity is available only at 3B. LongBench, MMLU, ARC, and clean serial throughput are also reported at 3B.

The 3B tier uses Qwen3-3B architecture, 8k training context, 60B training tokens, 100,000 optimizer steps, and seed 42. The supplied evidence does not document the optimizer type or hyperparameters, learning-rate schedule, tokenizer identity/version, exact pretraining data mixture, batch construction, or corresponding token/step budgets for every smaller-scale family. These items must be recovered from training configurations before archival publication; we do not guess them here.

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

## 5.1.1 What robustness buys: the 3B cost–quality frontier

The clean serial measurements cover 45 arm–context–budget rows. At every matched context and budget, the three arms use the same model shape, kernel, realized density, and peak-memory allocation; only their weights differ. The maximum across-arm throughput spread is 0.497%. Consequently, matched-budget comparisons are empirical iso-throughput, iso-memory comparisons: budget determines cost, while the training arm determines quality. This does **not** license an arm-specific speed claim.

**Table 4A. Mean serial throughput across arms and speedup over full attention.**

| Evaluation length | Full attention | Sparse operating points, tokens/s (speedup) |
|---|---:|---|
| 8,192 | 47,868 | top-k 31: 49,812 (1.04×); 16: 52,356 (1.09×); 8: 54,128 (1.13×); 4: 55,026 (1.15×) |
| 16,384 | 42,444 | top-k 64: 45,439 (1.07×); 32: 50,409 (1.19×); 16: 53,359 (1.26×); 8: 55,061 (1.30×) |
| 30,720 | 34,883 | top-k 120: 39,185 (1.12×); 60: 46,407 (1.33×); 30: 51,278 (1.47×); 15: 54,241 (1.55×) |

### Exchange rate in span

For arm \(a\), define the quality cost per percentage point of throughput gained relative to that arm’s own full-attention deployment as

\[
E_a = \frac{100(\mathrm{PPL}_{a,k}/\mathrm{PPL}_{a,\mathrm{full}}-1)}{100(T_k/T_{\mathrm{full}}-1)}.
\]

A smaller value buys throughput more cheaply; a negative value means perplexity improves while throughput increases.

**Table 4B. In-span 8k exchange rate under MoBA-top-k deployment. Units are percentage perplexity increase per 1% throughput increase.**

| Corpus | Budget | Throughput gain | Dense | Mixed | Relative exchange rate |
|---|---:|---:|---:|---:|---:|
| arXiv | 16 | 9.4% | 1.06 | **0.21** | **5.0× cheaper** |
| arXiv | 8 | 13.1% | 1.80 | **0.55** | 3.3× cheaper |
| arXiv | 4 | 15.0% | 3.15 | **1.18** | 2.7× cheaper |
| FineWeb | 16 | 9.4% | 0.12 | **−0.01** | Mixed improves |
| FineWeb | 4 | 15.0% | 0.55 | **0.17** | 3.2× cheaper |
| PG19 | 16 | 9.4% | 0.31 | **0.05** | **6.2× cheaper** |
| PG19 | 4 | 15.0% | 1.26 | **0.55** | 2.3× cheaper |

FineWeb Mixed also has a negative exchange rate at top-k 31. Sparse exposure therefore does not create speed by itself; it reduces the quality price of purchasing speed through deployment sparsity. The exchange-rate advantage is approximately 3–6× in the representative positive-cost cells, but the absolute in-span speed ceiling is only 1.15× because attention is not the sole 3B/8k bottleneck.

### Matched-throughput wins and Pareto dominance

**Table 4C. Mixed-versus-Dense quality at matched sparse budgets. Contexts are not pooled.**

| Context | Cells where Mixed beats Dense | Median relative PPL difference | Best cell |
|---|---:|---:|---:|
| 8k, in span | **38/42** | **−3.3%** | −19.8% |
| 16k, out of training span | 3/10 | +0.4% | −1.1% |
| 30k, far out of training span | 10/20 | +0.8% | −15.1% |

The 16k stratum is weak: Mixed wins only 3 of 10 cells. At 30k the median is also slightly unfavorable despite strong wins in some selectors. These contexts cannot be aggregated into a single headline count.

Across the evaluated frontier, 34 Mixed configurations strictly dominate Dense at full attention by achieving both lower perplexity and higher throughput. Only four occur in span, all on PG19: MoBA-top-k 31 gives −1.6% perplexity at 1.04× throughput, while Quest 16, MoBA 16, and MoBA-top-k 16 give −1.2%, −1.0%, and −1.0% at 1.09×. ArXiv and FineWeb have no in-span strict Pareto win because Mixed full-attention perplexity is respectively 0.2% and 0.9% worse than Dense.

The remaining 30 strict wins are out of span. At 16k/FineWeb they improve perplexity by 5.6–6.9% at 1.19–1.26× throughput. At 30k, selected arXiv and FineWeb configurations improve perplexity by 44–61% at 1.33–1.47×. These large values are not general efficiency gains: their baseline is a train-8k Dense model run pathologically under full attention at 30k. They re-express the already documented U-curve as a deployment result—**sparsification rescues out-of-span extrapolation**—and must be interpreted with the same length-generalization confound. Figure 11 (`fig11_cost_quality`) shows the in-span frontier, the out-of-span rescue, and the exchange-rate comparison.

All frontier results use the single 3B training seed and are descriptive.

---

## 5.2 Headline: robustness follows the majority training regime

An earlier framing held that a terminal dense anneal throws away sparse-training robustness. That claim is too broad and is retracted. The penalty is instead monotone in deployment budget: at tight budgets M→D arms remain close to Mixed (1.3–5.0% on FineWeb at top-k 15–60), but at the loosest sparsified budget, top-k 120, the M→D10 penalty is already 18.0% on arXiv, 27.8% on FineWeb and 29.8% on PG19, before reaching 37.7% / 126.5% / 89.0% at full attention. We report a gradient, not a threshold.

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

Mixed strictly exceeds Dense in 14 of 15 cells and ties it in the fifteenth. Dense never wins. Figure 9 (`fig9_passkey`) shows this count, the 8k depth profile, and the depth-averaged budget curves at 8k, 16k, and 30k.

At 8k full attention, Dense exact match is 0.000 at depth 0.3 and 0.060 at depth 0.5, then rises to 0.930 and 0.960 at depths 0.7 and 0.9. Mixed obtains 1.000, 0.980, 1.000, and 1.000. This is an in-span capability difference, not a sparse-deployment comparison.

Dense’s late-depth retrieval survives only at the trained length. At 16k full attention it scores 0.000 at depth 0.7 and 0.190 at 0.9; at 30k it is zero at every depth.

Retrieval independently reproduces the long-context U-curve:

- at 16k, Mixed top-k 64 exact match is 0.498, above its full-attention result of 0.400;
- at 30k, all arms score 0.000 under full attention, while top-k 60 restores Mixed to 0.172 and M→D20 to 0.144.

The 3B sweep uses one training seed and one prompt format.

### 5.4.3 NIAH multi-key independently corroborates passkey

A raw per-run TSV audit revealed that the compiled digest’s `niah_*` rows were not the real measurements. They were the needle-removed floor controls, written into the real-data section by the compiler. This explains both the digest’s all-zero NIAH rows and its empty floor-control section. The earlier retraction of the 8k NIAH multi-key result is itself retracted.

**Table 10A. Corrected 3B NIAH multi-key exact match, averaged over five depths with 50 examples per depth. The needle-removed exact-match floor is 0.000 in every arm and condition.**

| Context | Budget | Dense | Mixed | M→D20 | EM floor |
|---|---:|---:|---:|---:|---:|
| 8k | 8 | 0.008 | 0.100 | **0.108** | 0.000 |
| 8k | 16 | 0.056 | 0.200 | **0.208** | 0.000 |
| 8k | 32 | 0.100 | 0.268 | **0.280** | 0.000 |
| 16k | 16 | 0.008 | **0.124** | 0.076 | 0.000 |
| 16k | 32 | 0.024 | **0.192** | 0.168 | 0.000 |
| 16k | 64 | 0.064 | 0.228 | **0.248** | 0.000 |
| 30k | 30 | 0.008 | **0.032** | 0.024 | 0.000 |
| 30k | 60 | 0.000 | **0.032** | 0.016 | 0.000 |
| 30k | 120 | 0.000 | 0.008 | 0.008 | 0.000 |

Mixed beats Dense in all 9 context–budget cells. The 8k top-k 32 result—0.100, 0.268, and 0.280 for Dense, Mixed, and M→D20—is real; it was absent from the digest because the real 8k NIAH multi-key rows were never compiled.

At 8k and 16k, exact match rises as the budget loosens. Retrieval is substantially weaker at 30k, where the trend reverses in all three arms: Dense scores 0.008/0.000/0.000, Mixed 0.032/0.032/0.008, and M→D20 0.024/0.016/0.008 at budgets 30/60/120. At the matched quarter-context fraction—budgets 32, 64, and 120 at 8k, 16k, and 30k—exact match falls monotonically with context for every arm. At the tightest matched fraction—budgets 8, 16, and 30—Dense remains flat at 0.008, while Mixed rises from 0.100 to 0.124 before collapsing to 0.032. The context effect is therefore a pronounced 30k degradation rather than a strict monotone law in every individual cell.

**Table 10B. Corrected NIAH multi-key token accuracy and matched needle-removed floor. Each entry is score/floor.**

| Context | Budget | Dense | Mixed | M→D20 |
|---|---:|---:|---:|---:|
| 8k | 8 | 0.436/0.384 | 0.626/0.428 | 0.620/0.432 |
| 8k | 16 | 0.519/0.392 | 0.768/0.428 | 0.760/0.434 |
| 8k | 32 | 0.681/0.419 | 0.842/0.429 | 0.839/0.432 |
| 16k | 16 | 0.439/0.414 | 0.620/0.422 | 0.582/0.427 |
| 16k | 32 | 0.489/0.430 | 0.730/0.426 | 0.698/0.429 |
| 16k | 64 | 0.617/0.428 | 0.779/0.427 | 0.779/0.432 |
| 30k | 30 | 0.435/0.414 | 0.534/0.427 | 0.510/0.427 |
| 30k | 60 | 0.424/0.378 | 0.599/0.421 | 0.574/0.429 |
| 30k | 120 | 0.170/0.110 | 0.532/0.308 | 0.596/0.391 |

The sparse arms sit well above their token floors; for example, 8k top-k 32 Mixed obtains 0.842 against a 0.429 floor. Dense is generally much closer to its floor. The prior argument that real token accuracy was at or below the format floor compared the floor data against itself and is withdrawn.

NIAH multi-key therefore supplies a second retrieval result independent of passkey. It agrees in direction with passkey while using a different task construction: Mixed exceeds Dense in every evaluated context–budget condition. The result uses one 3B training seed and is descriptive. The raw-real/raw-floor separation is plotted correctly by `fig6_ruler_floor` and `fig6b_ruler_context`.

### 5.4.4 NIAH multi-value and variable tracking remain nulls

The correction does not create a result for every RULER task. Real NIAH multi-value exact match is 0.000 in every evaluated 8k cell, with a 0.000 floor. Variable tracking is 0.000 everywhere except one M→D20 cell at 8k and budget 8, where exact match is 0.008. We treat both families as nulls and do not extend that conclusion to NIAH multi-key.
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

Under random masks, full attention remains best at 16k. At 30k, all three scales show an out-of-span U-shaped response.

**Table 13. Train-8k arXiv perplexity at 30k.**

| Scale | Arm | Full | Top-k 120 | Top-k 60 | Top-k 30 | Top-k 15 |
|---|---|---:|---:|---:|---:|---:|
| 1.2B | Dense | 31.672 | 20.764 | 22.773 | 28.940 | 38.353 |
| 1.2B | Mixed | 27.927 | 19.552 | 18.759 | 20.906 | 24.889 |
| 3B | Dense | 29.273 | 18.577 | 19.493 | 24.718 | 32.174 |
| 3B | Mixed | 21.872 | 16.053 | 15.549 | 17.068 | 20.151 |

Moderate sparsification repairs part of the full-attention collapse. At tighter budgets, perplexity rises again. For Dense on arXiv, top-k 15 is worse than full attention at both scales.

A newly completed seed-43 evaluation closes the missing 365M Dense comparison. Dense and Mixed were evaluated together at train context 8k, evaluation length 30,720, using 12 windows. The re-measured Mixed ratios agree with the previously published \(n=2\) Mixed ratios within 0.005 in all eight shared arXiv and PG19 cells, providing an internal replication check.

**Table 13A. Ratio to each arm’s own full-attention perplexity at 365M/train-8k and eval-30k. ArXiv and PG19 are the seed-43 matched pair; FineWeb Mixed uses the published \(n=2\) mean because Dense was not run.**

| Corpus | Arm | Full | Top-k 120 | Top-k 60 | Top-k 30 | Top-k 15 |
|---|---|---:|---:|---:|---:|---:|
| arXiv | Dense | 1.000 | **0.805** | 0.916 | 1.170 | 1.525 |
| arXiv | Mixed | 1.000 | 0.758 | **0.744** | 0.832 | 0.988 |
| FineWeb | Mixed | 1.000 | 0.720 | **0.703** | 0.749 | 0.813 |
| PG19 | Dense | 1.000 | **0.742** | 0.765 | 0.868 | 0.992 |
| PG19 | Mixed | 1.000 | 0.779 | **0.744** | 0.774 | 0.832 |

The U-curve holds within both 365M arms. Dense reaches its minimum at top-k 120 on both measured corpora, whereas Mixed reaches its minimum at top-k 60 on arXiv, FineWeb, and PG19. Sparse exposure therefore changes the shape of the curve rather than merely translating it: Mixed has a deeper and wider basin (Figure 10; `fig10_g2_365m_ucurve`).

The distinction is clearest on arXiv. Dense crosses back above its own full-attention baseline between top-k 60 and 30, reaching 1.170 at top-k 30 and 1.525 at top-k 15. Mixed never crosses above its baseline and remains at 0.988 even at top-k 15. On PG19, both arms remain below their full-attention baselines at every tested budget, but Mixed degrades more slowly on the tight side of the curve.

**Table 13B. Seed-43 absolute perplexity and Dense/Mixed ratio at 365M/train-8k and eval-30k. Values above 1 in the final column favor Mixed.**

| Corpus | Budget | Dense | Mixed | Dense/Mixed |
|---|---:|---:|---:|---:|
| arXiv | Full | **36.769** | 40.086 | 0.917 |
| arXiv | 120 | **29.598** | 30.397 | 0.974 |
| arXiv | 60 | 33.665 | **29.837** | 1.128 |
| arXiv | 30 | 43.019 | **33.340** | 1.290 |
| arXiv | 15 | 56.064 | **39.616** | 1.415 |
| PG19 | Full | 73.462 | **68.125** | 1.078 |
| PG19 | 120 | 54.486 | **53.099** | 1.026 |
| PG19 | 60 | 56.192 | **50.701** | 1.108 |
| PG19 | 30 | 63.773 | **52.737** | 1.209 |
| PG19 | 15 | 72.870 | **56.682** | 1.286 |

The relative position of the two arms shifts monotonically toward Mixed as the budget tightens. On arXiv, Dense is better under full attention and remains slightly better at top-k 120, but Mixed takes the lead at top-k 60 and its advantage grows through top-k 15. On PG19, Mixed is already better under full attention and its advantage likewise grows with tighter budgets.

Thus the Mixed advantage at 365M/30k is deployment-dependent rather than a universal quality advantage. The full-attention arXiv counter-cell—36.769 for Dense versus 40.086 for Mixed—shows this directly.

On 3B PG19 using 12 windows, top-k 15 remains better than full attention:

| Arm | Full | Top-k 15 |
|---|---:|---:|
| Dense | 66.328 | 43.671 |
| Mixed | 43.636 | 31.935 |
| M→D20 | 63.266 | 33.167 |

The right-arm crossover is therefore corpus- and arm-dependent. Dense overshoots its full-attention baseline on arXiv at every measured scale, while Mixed retains a wider basin.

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

**Table 15. Train-8k, eval-30k, full-attention perplexity. The 365M Dense values are the new seed-43 measurements; the 365M Mixed values are published \(n=2\) means; the 3B PG19 row uses 24 windows.**

| Scale | Corpus | Mixed | M→D20 | Dense |
|---|---|---:|---:|---:|
| 365M | arXiv | 38.924 | **35.169** | 36.769 |
| 365M | FineWeb | 30.684 | **28.716** | Not measured |
| 365M | PG19 | 67.867 | **63.450** | 73.462 |
| 1.2B | arXiv | **27.927** | 32.551 | 31.672 |
| 1.2B | FineWeb | **25.146** | 42.787 | 32.756 |
| 1.2B | PG19 | **54.945** | 83.436 | 60.877 |
| 3B | arXiv | **21.872** | 27.280 | 29.273 |
| 3B | FineWeb | **19.465** | 33.861 | 26.945 |
| 3B | PG19 | **43.273** | 63.269 | 67.949 |
| 3B | Gutenberg | **16.058** | 17.169 | 24.677 |
| 3B | PubMed | **15.190** | 21.616 | 21.037 |

At 365M, M→D20 is better than Mixed on all three corpora. Against Dense the comparison must be split by corpus, because the two available Dense values do not come from the same measurement family as the Mixed and M→D20 values: `CROSS_SCALE_CONTEXT.txt` records Dense as **not measured** at 365M full attention, and the number used here is supplied by the seed-43 G2 run. G2's own replication control shows the two families differ by 3.0% in absolute arXiv full-attention perplexity for the *same* arm (Mixed 40.086 in G2 against 38.924 published). On **PG19 the ordering survives that offset comfortably**: M→D20 obtains 63.450 against 73.462 for Dense, a 13.6% reduction. On **arXiv it does not**: M→D20 obtains 35.169 against 36.769, a 4.3% margin that is of the same order as the 3.0% cross-family offset, so we do not claim an arXiv win. We therefore scope the 365M anneal-advantage claim to PG19.

This sharpens the cross-scale disagreement. M→D20 is 6–10% better than Mixed at 365M, but 17–70% worse at 1.2B and 7–74% worse at 3B under the same train-8k/eval-30k/full-attention regime. On PG19, where the cross-family margin survives the observed offset, the 365M Dense anchor shows that M→D20 is best among the three reported arm values. We make no corresponding three-arm ordering claim on arXiv.

The 365M Dense and Mixed values in Table 13B form a seed-matched pair and should be used for direct Dense-versus-Mixed contrasts. Table 15 instead uses the published \(n=2\) Mixed means to preserve the existing cross-scale arm summary, so its 365M columns are descriptive rather than a wholly seed-matched three-arm comparison.

The 3B PG19 M→D20-versus-Mixed difference is approximately 46%, far above the observed 2.4% sampling shift between 12- and 24-window evaluations. The anneal-damage conclusion is therefore not explained by sampling variation.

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

At 16k and 30k, passkey exact match improves under moderate sparsification relative to full attention, paralleling perplexity. Corrected NIAH multi-key provides an independent task-level corroboration: Mixed beats Dense in all 9 context–budget cells with a zero exact-match floor. Agreement across generative loss and two retrieval constructions argues against a metric-specific artifact.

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

## 7.4 RULER compiler correction and floor controls

The compiled digest swapped the roles of real and floor data for the `niah_*` rows: needle-removed controls were written into the real-data section, while the nominal floor section remained empty. Column-by-column comparison against the raw TSVs identifies an exact match between the digest rows and the floor files.

Consequently, the earlier E2/E3 interpretation is retracted. The all-zero digest rows describe the floor, not real NIAH multi-key performance, and the 8k top-k 32 exact-match triple 0.100/0.268/0.280 is a valid real measurement. The separate multivalue claim of 0.503/0.76 remains unsupported.

All corrected RULER values in this paper come from raw real and needle-removed TSVs. The exact-match floor is 0.000 in all 27 NIAH multi-key arm–condition cells. The existing `fig6_ruler_floor` and `fig6b_ruler_context` loaders already read the two file families separately and were not affected by the digest compiler error.

The compilation bug is confined to Section 4 of the source digest. Needle-removed controls existed only for RULER: 15 TSVs covering multi-key at 8k, 16k, and 30k and multi-value and variable tracking at 8k for each of the three arms. Passkey, held-out selector sweeps, perplexity ladders, serial efficiency measurements, and paired-seed statistics contain no floor-control rows and are unaffected.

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

## 7.8 Throughput null, iso-cost comparisons, and retraction

All 3B arms share architecture and kernels, so their weights cannot create a meaningful arm-specific throughput difference. Across all 45 clean serial rows, the maximum across-arm spread at a matched evaluation length and budget is 0.497%. Peak memory is likewise fixed at a matched operating point. This empirical null is what licenses the cost–quality frontier: comparing arm quality at the same budget is an iso-throughput, iso-memory comparison.

**Table 19. Clean serial throughput at 8k full attention.**

| Arm | Tokens/s |
|---|---:|
| Dense | 47,794 |
| Mixed | 47,889 |
| M→D20 | 47,919 |

The 8k full-attention spread is below 0.3%. An earlier apparent 2.4× M→D20 speedup was caused by GPU contention and is retracted. No arm-specific speed claim is made anywhere in this paper; speed changes only when deployment budget changes.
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

Train-8k/eval-30k comparisons combine sparse robustness and positional extrapolation. The U-shaped response now appears within both Dense and Mixed at 365M and agrees qualitatively with the 1.2B and 3B results. In the seed-43 365M comparison, Dense reaches its basin at top-k 120, while Mixed reaches a deeper and wider basin at top-k 60. The Dense-versus-Mixed difference grows toward Mixed as the budget tightens, but this is one seed pair and is descriptive only.

The 365M result covers arXiv and PG19; FineWeb Dense was not measured. Train-30k controls help isolate the training-span contribution, but arm coverage differs and one 1.2B PG19 cell is anomalous. Train contexts must remain separate.
## 8.7 Nonuniform sparse rescue

Moderate sparsification can repair full-attention extrapolation failure, but tighter budgets eventually raise perplexity. The crossover varies by corpus, selector, and arm.

## 8.8 Pattern-seed sensitivity

On pooled 365M RULER cells, fixed-pattern choice changes results by an amount comparable to the Fixed-versus-Resampled contrast. Retrieval cannot support a resampling-specific claim there.

## 8.9 Retrieval scope

The 1.2B and 3B passkey results are single-seed, and the 3B passkey sweep uses one prompt format. Corrected 3B NIAH multi-key is also single-seed. NIAH multi-value remains uniformly zero, while variable tracking has only one nonzero cell at 0.008.

## 8.10 Frontier scope

The cost–quality frontier is measured only for the single-seed 3B tier, one serial kernel implementation, batch size 1, and three sequence lengths. At 8k the maximum measured speedup is only 1.15×, so even a favorable exchange rate has modest absolute value. The largest 30k Pareto gains use a pathological train-8k/full-attention baseline and should be understood as extrapolation rescue, not general efficiency. Hardware, batch size, generation mode, and alternative sparse kernels may shift the frontier.

## 8.11 Provenance gaps

The paired 365M table does not explicitly preserve training context or fractional budget, and the smaller-scale pooled sections discard important dimensions.

---

# 9. What Would Most Strengthen This Work

1. **Train a second Fixed/Resampled seed at one scale.** This would make the central mechanism comparison testable rather than directional.

2. **Retrain a complete 3B Resampled arm.** The existing step-19,250 checkpoint is unusable; a matched 100,000-step run is required.

3. **Replicate the 365M G2 comparison.** The completed seed-43 Dense/Mixed result establishes the U-curve shape, but additional matched seeds are needed to estimate its magnitude.

4. **Replicate D→M10 and D→M20.** The majority-regime asymmetry and terminal-sparse dose response are single-seed.

5. **Run matched train-8k and train-30k arm matrices.** This would isolate positional extrapolation while holding arm coverage fixed.

6. **Repair and rerun the RULER compiler.** Real and needle-removed rows should be emitted into separate tabulated sections, and passkey and NIAH multi-key should be repeated across seeds, prompts, and targets.

7. **Measure representation-level redundancy.** Edge-ablation sensitivity, path multiplicity, and information recovery could test the selection-agnosticism hypothesis.

8. **Replicate the cost–quality frontier.** Measure multiple 3B seeds, hardware targets, batch sizes, and generation workloads to determine whether the observed exchange rates generalize.

9. **Repair provenance and figure generation.** Every digest key should retain context, corpus, depth, selector, density, checkpoint, and seed; efficiency plots must use serial data.

---

# 10. Conclusion

Sparse-attention exposure improves deployment-budget robustness across 365M, 1.2B, and 3B models. At 3B, this robustness buys a better measured cost–quality frontier: at matched budgets the maximum across-arm throughput spread is 0.497%, Mixed beats Dense in 38 of 42 in-span sparsified cells, and representative 8k perplexity-per-speed exchange rates are 3–6× cheaper. The absolute in-span speedup ceiling is only 1.15×, while the larger 30k gains are best understood as sparsification rescuing out-of-span extrapolation.

At the tightest shared in-span FineWeb budget, Dense degrades by approximately 1.74× at every scale, while Mixed degrades by 1.28–1.32×. At 3B, sparse-trained arms also win every held-out selector cell.

The most novel result is anneal asymmetry. Sparse-majority M→D models retain nearly all Mixed robustness after a terminal dense phase, while dense-majority D→M models acquire only part of it after a terminal sparse phase. Increasing the D→M sparse ending from 10% to 20% helps at every measured budget, but does not reach sparse-majority training. Robustness tracks the majority training regime more than the final phase.

Static sparse exposure explains part of the robustness effect. Per-step resampling adds a further directional advantage that grows along in-span random-mask budget ladders. A config-verified 1.2B comparison places Fixed between Dense and Resampled on selection-agnosticism and reproduces the sparse-versus-dense passkey advantage. At 3B, corrected NIAH multi-key independently corroborates passkey: Mixed beats Dense in all 9 context–budget cells against a 0.000 exact-match floor.

Terminal dense annealing is not globally destructive, but its penalty grows monotonically as deployment attention loosens: roughly 1–5% at tight sparse budgets, 18–30% at top-k 120, and 38–126% at full attention. Moderate sparsification limits this damage, while excessive sparsification creates a corpus-dependent second failure mode.

The existing evidence supports training models on variable sparse graphs when deployment attention will be constrained or changeable. Multi-seed Fixed/Resampled and D→M experiments are now the main requirement for converting the directional mechanism findings into general training principles.

---

# References

[1] Rewon Child, Scott Gray, Alec Radford, and Ilya Sutskever. “Generating Long Sequences with Sparse Transformers.” arXiv:1904.10509, 2019.

[2] Iz Beltagy, Matthew E. Peters, and Arman Cohan. “Longformer: The Long-Document Transformer.” arXiv:2004.05150, 2020.

[3] Manzil Zaheer et al. “Big Bird: Transformers for Longer Sequences.” *Advances in Neural Information Processing Systems 33*, 2020.

[4] Zhenyu Zhang et al. “H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models.” arXiv:2306.14048, 2023.

[5] Jiaming Tang, Yilong Zhao, Kan Zhu, Guangxuan Xiao, Baris Kasikci, and Song Han. “Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference.” *International Conference on Machine Learning*, 2024.

[6] Enzhe Lu et al. “MoBA: Mixture of Block Attention for Long-Context LLMs.” arXiv:2502.13189, 2025.

[7] Nitish Srivastava, Geoffrey Hinton, Alex Krizhevsky, Ilya Sutskever, and Ruslan Salakhutdinov. “Dropout: A Simple Way to Prevent Neural Networks from Overfitting.” *Journal of Machine Learning Research* 15:1929–1958, 2014.

[8] Gao Huang, Yu Sun, Zhuang Liu, Daniel Sedra, and Kilian Q. Weinberger. “Deep Networks with Stochastic Depth.” *European Conference on Computer Vision*, pp. 646–661, 2016.

[9] Yoshua Bengio, Jérôme Louradour, Ronan Collobert, and Jason Weston. “Curriculum Learning.” *International Conference on Machine Learning*, pp. 41–48, 2009.

[10] James Kirkpatrick et al. “Overcoming Catastrophic Forgetting in Neural Networks.” *Proceedings of the National Academy of Sciences* 114(13):3521–3526, 2017.

[11] Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, and Yunfeng Liu. “RoFormer: Enhanced Transformer with Rotary Position Embedding.” arXiv:2104.09864, 2021.

[12] Shouyuan Chen, Sherman Wong, Liangjian Chen, and Yuandong Tian. “Extending Context Window of Large Language Models via Positional Interpolation.” arXiv:2306.15595, 2023.

[13] Cheng-Ping Hsieh et al. “RULER: What’s the Real Context Size of Your Long-Context Language Models?” *Conference on Language Modeling*, 2024.

[14] Yushi Bai et al. “LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding.” *Annual Meeting of the Association for Computational Linguistics*, 2024.

---

# Appendix A. Figure Captions

**Figure 1 (`fig1_robustness_8k`): 3B in-span deployment robustness.** Perplexity versus deployment budget at 8k for Dense, Mixed, and M→D20 across arXiv, FineWeb, and PG19.

**Figure 2 (`fig2_context_scaling`): Context scaling on PG19.** Perplexity versus deployment budget at 8k, 16k, and 30k, highlighting the out-of-span full-attention collapse and U-shaped sparse operating regime. All models were trained at 8k.

**Figure 3 (`fig3_position_decay`): Position-binned long-context degradation.** FineWeb perplexity by position at 30k under full attention, showing where Dense and especially M→D20 fail in the far tail.

**Figure 4 (`fig4_selector_transfer`): Held-out selector transfer.** 3B perplexity at 8k under H2O, MoBA, MoBA-top-k, Quest, sink-plus-local, and sliding selectors not used as fixed training patterns.

**Figure 5 (`fig5_seed_forest`): Paired 365M seed effects.** Mixed-versus-Dense ratios with 95% confidence intervals. Exact two-sided sign-flip tests cannot attain \(p<0.05\) with five or fewer pairs.

**Figure 6 (`fig6_ruler_floor`): RULER real-versus-floor controls.** Exact match and token accuracy for real and needle-removed 3B RULER evaluations at 8k. NIAH multi-key rises above the zero exact-match floor; multi-value and variable tracking remain null or nearly null.

**Figure 6B (`fig6b_ruler_context`): NIAH multi-key across context and budget.** Corrected real and floor measurements at 8k, 16k, and 30k. Context-specific budgets are shown separately rather than pooled.

**Figure 7 (`fig7_efficiency`): Discarded contended efficiency diagnostic.** The current renderer reads the invalid concurrent measurements that produced the spurious 2.4× arm difference. The figure is retained only to document the artifact and must not support any scientific claim. All efficiency and frontier results instead use the clean serial Section 10 table and Figure 11.

**Figure 8 (`fig8_sampling_stability`): 30k sampling stability.** PG19 perplexity using 12 versus 24 evaluation windows, establishing an observed cell-level variation range of approximately −1.6% to +2.4%.

**Figure 9 (`fig9_passkey`): Passkey depth and deployment-budget sweep.** Four panels show the 8k full-attention depth profile and depth-averaged exact match versus deployment budget at 8k, 16k, and 30k. Mixed is at or above Dense in all 15 cells—strictly above in 14 and tied at zero in the fifteenth. At 30k, Mixed peaks at top-k 60 with 0.172 exact match while full attention scores 0.000.

**Figure 10 (`fig10_g2_365m_ucurve`): Seed-matched 365M out-of-span U-curves.** Ratio to each arm’s own full-attention perplexity for Dense and Mixed on arXiv and PG19, plus the Dense/Mixed ratio across budgets. Dense reaches its basin at top-k 120, Mixed at top-k 60, and the relative advantage shifts monotonically toward Mixed as budget tightens.

**Figure 11 (`fig11_cost_quality`): Cost–quality frontier.** The in-span panel marks strict Pareto improvements over Dense full attention; the out-of-span panel shows sparsification rescue of pathological train-8k/full-attention extrapolation; the exchange-rate panel reports perplexity cost per throughput gained. The 8k speedup ceiling is 1.15×, and all 3B frontier points are single-seed.
---

# Appendix B. Reporting Checklist

- Report training and evaluation contexts separately.
- Report sparse block size, top-k budget, nominal budget fraction, realized density, and layer coverage where available.
- Mark optimizer, tokenizer, data mixture, and unrecorded mask implementation details as undocumented rather than inferring them.
- Treat matched-budget arm comparisons as iso-throughput, not as arm-specific speedups.
- Keep 8k frontier claims separate from 16k and 30k; label 30k Pareto gains as out-of-span extrapolation rescue.
- Never pool train-8k and train-30k when interpreting an effect.
- Label 3B 30k PG19 values as 12- or 24-window.
- Treat Fixed/Resampled and D→M as single-seed.
- Do not treat 62 evaluation conditions as independent experiments.
- Restrict monotonic resampling claims to fully conditioned random-mask ladders.
- Keep the checkpoint-46000 and main 1.2B families separate.
- Do not make 365M Dense retrieval claims from the potentially mislabeled checkpoint.
- Do not use compiled digest Section 4 as real NIAH data; those rows are needle-removed floor controls misplaced by the compiler.
- Use raw paired real/floor TSVs for RULER, and require exact match above the 0.000 floor for retrieval claims.
- Scope the RULER null to NIAH multi-value and variable tracking; NIAH multi-key is a positive result.
- Do not report \(p<0.05\); it is unattainable.
- Do not claim an arm-specific speed advantage.
- Scope “no anneal-length dose response” to M→D; D→M20 exceeds D→M10 at all 9 budgets.
- Do not imply that the incomplete 3B Resampled checkpoint is comparable.
- Recompute every count, median, win fraction, and attribution from cell-level tables rather than prose summaries.
