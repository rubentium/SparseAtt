# Sparse-Training Exposure Reduces Degradation Under Tight Attention Budgets

## Abstract

Sparse attention is usually evaluated as an inference-time approximation. We instead ask how the training attention distribution changes *differential degradation* as deployment attention tightens. We compare Dense, Mixed sparse-attention training, and Mixed followed by a dense final 20% (M→D20) at 365M, 1.2B, and 3B parameters. At 365M, the fixed-endpoint interaction averaged over 12 corpus-by-length cells is C=−7.085%: all five matched seed pairs are negative (−7.019, −7.098, −6.380, −6.362, and −8.565%), and a seed-pair bootstrap gives 95% CI [−7.83, −6.50]. The sign survives every leave-one-corpus-out and leave-one-length-out analysis. Per-budget marginals descriptively show sign changes at 365M, but C measures differential degradation; the 3B tier proves that C<0 need not imply a crossover.

The design is paired because Dense and Mixed runs share seed numbers, initialisation, and data order. At n=5, no two-sided paired test can reach α=.05 at any effect size: its floor is 2/32=.0625. A paired one-sided test gives p=.03125, exactly at its floor, only if the negative direction was prespecified; a reader may decline to grant that premise. We therefore emphasize consistency and robustness rather than significance.

A deployment-only calibration probe narrows attribution. Granting both arms an oracle temperature per budget changes mean C from −6.889% on the published path to −4.327%; 37.2% is explained by attention-logit miscalibration. Because temperature is fitted on the scored windows, this is an upper bound. All five seeds remain negative, so 63% survives a deliberately generous calibration treatment. At 3B, matched-budget throughput differs by at most 0.499%, with speedup ceilings of 1.15× at 8k and 1.55× at 30k. The surviving claim is budget robustness partly, but not wholly, explained by calibration—not a universally located crossover or blanket sparse-training superiority.

## 1. Introduction

Long-context language models face a deployment mismatch. Training commonly uses dense self-attention, while serving systems increasingly restrict attention through block selection, local windows, heavy-hitter retention, or other structured approximations. The standard evaluation asks whether a selector can preserve a dense-trained model’s quality under a fixed compute budget. That framing treats the model as fixed and the sparse attention graph as an external approximation. A complementary question is whether training on a distribution of sparse graphs changes the model’s response to later budget constraints.

A model can be best at full attention yet fail rapidly as the budget tightens; another can pay a small cost at loose budgets but retain quality under severe compression. Reporting only one deployment budget can reverse the apparent conclusion. 

We study these issues at 365M, 1.2B, and 3B parameters using three principal training arms. **Dense** uses full attention throughout training. **Mixed** receives sparse-attention exposure during training. **M→D20** receives mixed exposure and then returns to dense attention for the final 20% of training. Additional 365M and 1.2B controls compare fixed versus per-step-resampled sparse masks and reverse annealing from dense to mixed. Evaluation covers perplexity on arXiv, FineWeb, and PG19; in-span 8k, extended 16k, and extrapolated 30k contexts; random masks and held-out selectors; passkey and RULER retrieval; and clean serial throughput.

At 365M, the principal arms have five matched seed pairs at both 8k and 16k evaluation. The two campaigns use the same checkpoint-44000 models, block size, and total evaluated-token count, isolating context span.

First, Mixed degrades less than Dense as deployment attention tightens. At 365M, per-budget means descriptively cross in span: Mixed is worse at full attention, approximately tied around k=16, and better at k=8 and k=4. Under 16k extrapolation, arXiv and PG19 show the same descriptive sign change, while FineWeb is non-monotone. Our inferential object is C, not the crossing location. The distinction is necessary because the 3B tier has strongly negative C without any sign flip.

Second, the U-shaped basin changes magnitude with span. Dense has no meaningful in-span interior optimum: full attention is best in 5/5 seeds on FineWeb and PG19 and 4/5 on arXiv. Mixed does have a small, stable in-span optimum, with 0.18–0.55% gains and zero seed variance in its minimizing budget on arXiv and PG19. At 16k, all nine arm–corpus cells have deep, bracketed interior minima of 3.93–8.76%. Thus it is too strong to call the in-span result a universal null. Extrapolation amplifies the basin by roughly an order of magnitude; Mixed also has a smaller descriptive in-span basin, but calibration reduces the portion attributable to sparse training.

The larger-scale evidence gives both corroboration and a warning against overgeneralization. A matched 3B 16k ladder across all three corpora favors Mixed in 3/3 cells at full budget, 3/3 at approximately half budget, 2/3 at quarter budget, 3/3 at one-eighth budget, and 3/3 at one-sixteenth budget. The only loss is the already measured FineWeb quarter-budget cell. Thus the tight-budget direction and U-shape agree with 365M, but the full-budget direction does not: sparse exposure improves full-budget quality at 3B while degrading it on arXiv and PG19 at 365M. The loose-budget sign is scale-dependent.

We connect these quality curves to deployment cost. Clean serial measurements at 3B show that weights from Dense, Mixed, and M→D20 have nearly identical throughput at the same evaluation length and budget; the maximum spread is 0.499%. Hence matched-budget quality comparisons are also iso-throughput comparisons. At 8k, sparsification buys at most 1.15× throughput, so even a favorable exchange rate has modest absolute value. At 30k the ceiling rises to 1.55×, but that regime has a separate pathology: full attention for a model trained at 8k can itself extrapolate poorly, and all minima of the densified 3B 30k selector ladder occur at the tightest measured point. We therefore treat 30k as evidence that sparsification can rescue out-of-span behavior, not as a clean interior efficiency optimum.

Our contributions are:

1. **A five-seed paired differential-degradation analysis.** Mean C is −7.085%; all 5/5 pairs are negative, the bootstrap 95% CI is [−7.83, −6.50], and the sign survives all leave-one-corpus-out and leave-one-length-out analyses. The two-sided test is resolution-limited at .0625; one-sided p=.03125 sits at its floor and requires a prespecified direction.
2. **A measured calibration decomposition.** Oracle per-budget temperature explains 37.2% of the interaction, while 63% and a 5/5 negative sign remain.
3. **A non-monotone extrapolation response and self-refuting shape control.** The interaction peaks near 1.5×–2.0× and decays at 3.0×; the in-span control deflates the apparent basin by roughly an order of magnitude.
4. **Cross-scale cost and scope.** Tight-budget robustness recurs across scales while loose-budget quality differs. At 3B, arm choice changes quality but not matched-budget throughput.
5. **Boundaries and repaired reproducibility.** Calibration, retrieval nulls, edge minima, annealing failure, and unresolved corruption and positional rivals delimit attribution; the post-campaign repair now reproduces published values exactly from one repository.

## 2. Related Work

### 2.1 Sparse and structured attention

Sparse Transformer, Longformer, and BigBird established that restricted attention patterns can extend context or reduce attention cost while retaining task performance [1-3]. These systems primarily prescribe an architecture or graph. Our focus is different: we hold the model family and deployed block-sparse mechanism fixed while varying the graph distribution seen during training, then evaluate the full quality curve over deployment budgets.

Several inference-time selectors retain blocks or tokens estimated to be important. H2O uses heavy-hitter information, Quest uses query-aware selection, and MoBA routes attention through block selection [4-6]. Sliding-window and sink-plus-local patterns offer non-content-adaptive baselines. We use these methods as held-out deployment perturbations, not as claims that one selector is universally best. Selector-specific results remain conditioned on context, corpus, and budget.

### 2.2 Training under stochastic structure

Dropout and stochastic depth show that randomized computational structure during training can change robustness and generalization [7,8]. Sparse graph resampling is related but acts directly on communication paths between token blocks. A fixed sparse mask and a per-step-resampled mask can have the same nominal sparsity while exposing very different graph support. Our fixed/resampled controls are designed to test this distinction. Because those controls have one training seed per clean comparison, we interpret them as consistent directional evidence rather than as a confirmed causal mechanism. Attention dropout is the closer non-sparse analogue: it stochastically removes attention links while retaining a nominally dense operator. This literature makes clear that stochastic corruption itself can regularize a model, which is why sparse exposure cannot yet be identified causally without a dense attention/key-dropout control.

Conditional computation instead changes which parameters or communication routes execute for each input. Sparse attention is one form of conditional communication, but our question differs from the usual routing objective: deployment compute is fixed, and we ask whether the *training distribution of routes* changes robustness to a later route budget. The measured differential degradation complements inference-time routing work by exposing a quality tradeoff across budgets rather than proposing a new router.

Curriculum and annealing methods alter training conditions over time [9]. Our M→D and D→M controls ask whether deployment robustness follows the terminal phase or the majority regime. This is related to, but distinct from, curriculum learning: the target is not task difficulty but the distribution of available attention edges.

### 2.3 Long-context extrapolation and evaluation

Rotary position embeddings and context-extension methods such as position interpolation address positional extrapolation [10,11]. Our study does not propose a positional method. Instead, it documents an interaction between context extrapolation and attention density: beyond the training span, more attention is not always better for these checkpoints.

RULER and LongBench provide long-context evaluation suites [12,13]. We use passkey and RULER retrieval to test whether perplexity findings correspond to information access, while treating general downstream suites as compatibility checks rather than primary evidence. Retrieval metrics require particular care: a compiler once mixed needle-removed floor controls into real RULER rows. The corrected analysis reads real and floor data separately; multi-key retrieval is positive, while multi-value and variable-tracking tasks are null.

## 3. Method

### 3.1 Training arms

Let an input of length \(L\) be partitioned into blocks of size \(B=128\). For each query block, a deployed selector retains at most \(k\) key blocks, with nominal budget fraction

\[
\rho = \frac{k}{L/B}.
\]

Realized density can exceed \(\rho\) slightly because implementation constraints preserve required blocks. We report top-k and, for throughput, measured realized density.

The three principal arms are:

- **Dense:** full causal attention throughout training.
- **Mixed:** training with sparse block-attention exposure. The number of random blocks is drawn per step from the set {63, 47, 31, 21, 11} at block size 128, backed by a 10,000-mask pool. At 8k context with block size 128 there are 64 blocks, so nrb=63 is effectively full attention and nrb=11 is the sparsest exposure.
- **M→D20:** the Mixed regime followed by dense attention for the last 20% of optimization.

The 1.2B controls additionally include M→D10, D→M10, and D→M20. The reverse schedules spend the majority of training dense and switch to sparse attention only for the final 10% or 20%. Fixed and Resampled controls receive matched nominal sparse exposure and block budget; Fixed reuses a static graph, whereas Resampled redraws graphs across optimizer steps. These controls are available only at 365M and 1.2B and are single-seed in every clean paired stratum.

“Mixed” and “Resampled” are not synonyms. Mixed is the principal training arm and may draw from a broader training distribution. Resampled is a specific mechanism control paired with Fixed. We keep these names distinct throughout.

### 3.2 Deployment operators

We evaluate two operator families.

**Random block masks** are selection-agnostic stress tests. At each evaluation budget, a resampled mask is applied to all sparse layers. These ladders provide the cleanest cross-scale comparison because context, corpus, mask pattern, and budget are explicitly conditioned.

**Structured selectors** include H2O, Quest, MoBA, MoBA-top-k, sink-plus-local, and sliding-window variants. They test transfer to deployment patterns not identical to the training perturbation. The fully conditioned 3B selector digest preserves corpus and context. An older 365M/1.2B compiled selector digest pooled context and corpus for some entries; we do not use those pooled cells for unqualified arm comparisons.

All sparse evaluations use the compiled block-sparse path. Earlier uncompiled selector evaluations silently executed dense-equivalent attention; those results are excluded. The current harness was validated twice: the 3B 16k FineWeb values at top-k 128/32/16 match the established results to four decimal places, and the 365M seed-42 16k PG19 five-point ladder matches within approximately 0.004%. The change in perplexity across k also confirms that sparsity is actually applied.

### 3.3 Metrics

Our primary metric is autoregressive perplexity. For arm \(a\), corpus \(c\), and budget \(k\), let \(P_{a,c,k}\) denote perplexity. Matched-budget arm difference is

\[
\Delta_{c,k}=100\left(\frac{P_{\text{Mixed},c,k}}{P_{\text{Dense},c,k}}-1\right),
\]

so negative values favor Mixed. Robustness to sparsification is also expressed relative to an arm’s own full-attention baseline,

\[
R_{a,c,k}=\frac{P_{a,c,k}}{P_{a,c,\mathrm{full}}}.
\]

This ratio separates baseline language-model quality from sensitivity to deployment sparsity.

For efficiency we report latency, tokens per second, realized density, and peak memory. Because the three arms have the same architecture and kernel, training can affect quality but should not directly affect inference cost. Section 5.5 verifies this empirically.

Retrieval uses exact match and token accuracy over needle depth. RULER multi-key results are compared with a needle-removed floor. Passkey uses 100 examples per depth at 8k and 16k and 50 at 30k. RULER uses 50 examples per depth at 8k/16k and 25 at 30k. Training-seed replication remains n=1 for all 3B retrieval results.

### 3.4 Statistical analysis

The primary analysis uses five matched Dense/Mixed seed pairs (42–46). A shared seed fixes initialisation and data order in both arms, so the randomisation unit is the seed pair. For each length and corpus we define the fixed-endpoint interaction

\[
C=[\log P_{\mathrm{Mixed},\mathrm{tight}}-\log P_{\mathrm{Dense},\mathrm{tight}}]-[\log P_{\mathrm{Mixed},\mathrm{full}}-\log P_{\mathrm{Dense},\mathrm{full}}],
\]

where C<0 means Mixed degrades less as attention tightens. It does **not** establish a located sign flip: both endpoints may favor Mixed, as at 3B, while C remains negative. Endpoints are fixed by design (k=64/4 at 8k, with matched extremes elsewhere); the code contains no argmin selection.

The design-appropriate exact reference distribution is the 2^5=32 within-pair sign flips. Before quoting any p-value, its resolution must be stated: at n=5, no two-sided paired test can reach α=.05 at any effect size because the minimum p is 2/32=.0625. The paired two-sided result is p=.0625. A paired one-sided test gives p=.03125, exactly its floor, if the negative direction is treated as prespecified. That premise is substantive, and a reader may decline to grant it.

The observed evidence is stronger as robustness than as thresholded significance. Mean C over 12 cells is −7.085%. Per-seed means for 42–46 are −7.019, −7.098, −6.380, −6.362, and −8.565%: all 5/5 are negative. A 10,000-resample bootstrap over seed pairs gives 95% CI [−7.83, −6.50], excluding zero, although five clusters make it indicative rather than exact. Leave-one-corpus-out means are −4.199% (drop arXiv), −9.662% (FineWeb), and −7.392% (PG19). Leave-one-length-out means are −7.098% (drop 1.0×), −6.343% (1.5×), −6.426% (2.0×), and −8.471% (3.0×). The sign never flips; the weakest case is −4.199%. These facts do not depend on which permutation scheme a reader grants.

Per-budget marginals remain descriptive and are not used to locate an inferentially established crossover. Curve minima are also descriptive and selection-inflated: the 0.18–0.55% in-span improvements are smaller than the measured −1.6% to +2.4% window-resampling sensitivity. Other tiers remain descriptive: n=2 for 1.2B M→D and n=1 for 3B, reverse annealing, Fixed/Resampled, and retrieval.

## 4. Experimental Setup

### 4.1 Models and training

The study uses decoder-only models initialised from scratch from Qwen3 architecture configurations at 8k context in bfloat16. The 365M tier has hidden size 768, intermediate size 3072, 28 layers, 6 attention heads, and 2 key-value heads; it trains for 44,000 steps with an effective batch of 20 sequences (163,840 tokens) per step, for **7.21B tokens** total. The 3B tier is 2304/7936/36/24/8 and trains for 100,000 steps with an effective batch of 60 sequences (491,520 tokens) per step, for **49.15B tokens** total. All arms use learning rate 5e-4, cosine decay, 750 warmup steps, weight decay .01, gradient clipping at 1.0, bf16 DDP, and seed 42; the 365M sweep uses seeds 42–46. At 3B, all 18 log headers record the same effective batch, with gradient accumulation 15 on four GPUs and 10 on six, so GPU count does not confound arm comparisons.

Training data is **FineWeb only**: 12,748,481 pre-tokenized examples packed into 3,187,120 sequences of 8,192 tokens. arXiv and PG19 are evaluation-only and therefore out-of-corpus by construction. The tokenizer revision hash and 1.2B token budget remain unpinned.

The seeded 365M evaluations use matched checkpoint-44000 checkpoints for all 15 model runs: three arms times five training seeds. The 8k and 16k campaigns evaluate the same models from the 8k training family. Dead checkpoint directories containing `_NAN_` are excluded. Directory names containing two seed tokens encode training seed first and evaluation/sampling seed second; they are not duplicate or fallback runs.

### 4.2 Contexts, corpora, and ladders

Evaluation contexts are 8,192, 16,384, and 30,720 tokens, called 8k, 16k, and 30k. The principal corpora are arXiv out-of-distribution windows, FineWeb held-out/validation text, and PG19 long-form books. Some legacy random-mask evaluations additionally include Gutenberg and PubMed, but cross-context headline counts use only explicitly stated corpora.

The primary within-tier comparison uses two MoBA-top-k ladders. At 8k, k=64, 31, 16, 8, and 4; at 16k, k=128, 64, 32, 16, and 8. Both span nominal fractions near 1, 1/2, 1/4, 1/8, and 1/16. The 8k campaign uses 48 windows (393,168 evaluated tokens) and the 16k campaign 24 (393,192 tokens), a 0.006% difference. Both use batch size one and 128-token blocks. Each campaign contains 45 jobs; all 90 jobs succeeded.

The densified 3B ladders use the same five nominal fractions at 16k and 30k over all three corpora. At 30k the corresponding k values are 240, 120, 60, 30, and 15. Legacy selector grids are not identical across contexts: 8k has broader selector coverage, the original 16k grid was FineWeb-only, and 30k differs again. We therefore never aggregate 8k, 16k, and 30k into one win rate.

### 4.3 Retrieval and downstream evaluation

Passkey evaluation varies needle depth from 0.1 to 0.9. RULER multi-key uses the same depth structure with explicit needle-removed controls. Corrected RULER values are taken from real and floor TSVs separately. Multi-value and variable-tracking serve as null checks. LongBench is evaluated on 2WikiMQA, MultiFieldQA-en, NarrativeQA, and Qasper at 3B. MMLU and ARC are reported only as broad compatibility checks because scores are low and the experiments are single-seed.

### 4.4 Efficiency protocol

The authoritative efficiency run is clean and serial: one job per GPU, batch size one, with three warmup iterations and ten repeats for the principal 8k/16k measurements and a reduced protocol at 30k as recorded by the evaluation driver. We use Section 10 of the primary digest, not a discarded contended run. Across 15 matched `(context, budget)` cells, we compute the spread as `(maximum arm throughput - minimum arm throughput) / minimum arm throughput`; the largest value is 0.4988%, rounded consistently to 0.499%.


## 5. Results

### 5.1 Primary result: differential degradation holds in span

The within-tier 8k campaign isolates differential degradation from length extrapolation. It uses the same five matched seed pairs and checkpoint-44000 models as the 16k ladder. Table 1 reports Mixed relative to Dense; positive values mean Mixed is worse.

**Table 1: Mixed relative to Dense at 365M/8k, mean over five matched seeds. Marginals are descriptive.**

| k | Fraction | arXiv | FineWeb | PG19 |
|---:|---:|---:|---:|---:|
| 64 | 1 | +3.49% | +1.72% | +1.80% |
| 31 | ≈1/2 | +2.60% | +1.38% | +1.27% |
| 16 | 1/4 | +0.10% | +0.59% | −0.08% |
| 8 | 1/8 | −3.00% | −0.63% | −2.05% |
| 4 | 1/16 | −7.04% | −2.39% | −4.41% |

The same structure appears in all three corpora. Mixed is worse at full attention, nearly tied at k=16, and better under tighter budgets. The transition occurs at k=16 in every corpus: arXiv and FineWeb remain slightly positive there, while PG19 is slightly negative, and all three are negative by k=8. This descriptive in-span sign change cannot be caused by evaluation beyond the training length, but it is not an inferentially located crossover.

The 16k ladder replicates the structure under extrapolation.

**Table 2: Mixed relative to Dense at 365M/16k, mean over five matched seeds. Marginals are descriptive.**

| k | Fraction | arXiv | FineWeb | PG19 |
|---:|---:|---:|---:|---:|
| 128 | 1 | +4.11% | −0.21% | +1.59% |
| 64 | 1/2 | +3.83% | +1.06% | +1.49% |
| 32 | 1/4 | +0.52% | +0.89% | +0.64% |
| 16 | 1/8 | −4.71% | −1.10% | −2.32% |
| 8 | 1/16 | −10.14% | −4.21% | −6.59% |

Here Mixed-minus-Dense is positive at k=32 and negative by k=16 in all three corpora. FineWeb’s full-attention endpoint is the one loose-budget exception, but its k=64 and k=32 means are positive before the tight-budget reversal. The in-span and out-of-span grids differ in absolute k but align in retained fraction: both cross near one-quarter to one-eighth of blocks.

The marginals are not tested as a family. Primary evidence comes from the paired global interaction and robustness analyses in Section 3.4. Descriptively, all three in-span corpora show a loose-to-tight sign change. At 16k, arXiv and PG19 do so cleanly; FineWeb begins at −0.21%, crosses above zero, and becomes favorable again at tight budgets. Thus the endpoint interaction is present without a monotone single crossing in every cell. “Mixed beats Dense” remains false as a blanket statement.

### 5.2 Extrapolation dose-response: a finite operating range

A 90-job evaluation-only campaign added 12,288 and 24,576 tokens using the same five Dense and five Mixed checkpoints; all jobs succeeded. These lengths were not inspected for these checkpoints before the campaign. Together with 8k and 16k they produce a four-point dose-response.

**Table 3: Endpoint interaction C by evaluation-length ratio. Negative values favor Mixed increasingly at the tight endpoint.**

| Ratio | Length | arXiv | FineWeb | PG19 | Mean C |
|---:|---:|---:|---:|---:|---:|
| 1.0× | 8,192 | −10.72% | −4.12% | −6.29% | −7.04% |
| 1.5× | 12,288 | −13.69% | −5.78% | −8.46% | **−9.31%** |
| 2.0× | 16,384 | −14.70% | −4.09% | −8.39% | −9.06% |
| 3.0× | 24,576 | −12.31% | **+6.27%** | −2.74% | −2.93% |

The extrapolation trend is **non-monotone**. It strengthens from 1.0×, peaks around 1.5×–2.0×, and decays sharply at 3.0×; FineWeb reverses sign there. The benefit therefore has an operating range rather than growing without bound. One plausible saturation account is that the tight budget must remain informative: by 3.0×, the retained context may be too small a fraction of the sequence. This interpretation is consistent with the independent 365M 30k random-mask U-curve, but the experiment does not identify a mechanism.

The 3.0× point dilutes rather than creates the global result: mean C is −7.08% over all 12 cells versus −8.47% over the nine cells through 2.0×. We nevertheless retain all 12 in the primary test because dropping the observed reversal would be outcome-dependent selection.

### 5.2.1 Deployment calibration explains 37.2% of the interaction

We tested a concrete rival without retraining. Rescaling the query RMSNorm gain by 1/τ scales attention logits exactly while leaving top-k block selection unchanged, because gate scores receive the same positive scaling. Both arms received an oracle-optimal temperature per budget from τ∈{0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3, 1.45}. The probe covers 365M/8k, five seeds × three corpora, k=64 and k=4, with 24 windows.

Mean C is −6.889% at τ=1, the published path, and −4.327% after oracle recalibration. Calibration therefore explains 37.2% of differential degradation. This is an **upper bound**, because τ is fitted on the same windows it is scored on. All five seeds remain negative. Selected temperatures are identical across all 15 cells: Dense uses 1.00 at k=64 and 1.10 at k=4; Mixed uses 0.95 and 1.05. Deployment miscalibration is thus measured and material. It does not explain the result away: 63% survives a deliberately generous oracle treatment, with the sign holding 5/5.

### 5.3 Curve shape: moderate extrapolation amplifies magnitude

The within-tier control also revises the U-curve claim. The 8k and 16k campaigns use the same tier, checkpoints, five training seeds, block size, and 393,168 evaluated tokens per corpus. Only evaluation span changes.

**Table 4: Best-budget change relative to each arm’s own full-attention perplexity. Negative means the sparse budget is better.**

| Corpus | Arm | 8k in span | 16k out of span |
|---|---|---:|---:|
| arXiv | Dense | +0.00% | −5.50% |
|  | Mixed | −0.55% | −8.76% |
|  | M→D20 | −0.23% | −6.51% |
| FineWeb | Dense | +0.00% | −7.12% |
|  | Mixed | −0.27% | −7.14% |
|  | M→D20 | −0.01% | −3.93% |
| PG19 | Dense | +0.00% | −5.70% |
|  | Mixed | −0.18% | −7.17% |
|  | M→D20 | +0.00% | −4.27% |

The selected basin is roughly an order of magnitude deeper at 16k: 0–0.55% at 8k versus 3.93–8.76%. The small in-span magnitudes are below window-resampling sensitivity and should not be treated as reliable effect sizes; the robust observation is the magnitude gap under the identical selection procedure. Its *existence* is more nuanced. Dense has no reliable in-span interior optimum: full attention minimizes all five FineWeb and PG19 seeds and four of five arXiv seeds. Mixed has a small, selection-inflated in-span optimum. Its argmin location is seed-stable at k=31 on arXiv and PG19; FineWeb argmins are 31/16/16/16/31 and are not stable. Dense sits at full attention in 5/5 seeds on FineWeb and PG19 and 4/5 on arXiv. The location evidence is stronger than the selected magnitudes.

At 16k, all 45 seed-level curves have a bracketed interior minimum. Table 5 provides the underlying means.

**Table 5: 365M/16k perplexity, mean ± SD over five training seeds. Bold entries are arm minima.**

| Corpus | k | Dense | Mixed | M→D20 |
|---|---:|---:|---:|---:|
| arXiv | 128 | 24.689 ± 0.544 | 25.704 ± 0.473 | 24.779 ± 0.538 |
|  | 64 | 23.622 ± 0.527 | 24.527 ± 0.435 | 23.910 ± 0.497 |
|  | 32 | **23.331 ± 0.726** | **23.453 ± 0.468** | **23.167 ± 0.481** |
|  | 16 | 24.827 ± 0.917 | 23.657 ± 0.652 | 23.674 ± 0.608 |
|  | 8 | 28.118 ± 1.025 | 25.268 ± 0.744 | 25.669 ± 0.809 |
| FineWeb | 128 | 20.713 ± 0.255 | 20.670 ± 0.042 | 19.926 ± 0.021 |
|  | 64 | 19.797 ± 0.261 | 20.006 ± 0.020 | 19.510 ± 0.040 |
|  | 32 | **19.238 ± 0.232** | 19.410 ± 0.034 | 19.177 ± 0.093 |
|  | 16 | 19.407 ± 0.221 | **19.194 ± 0.036** | **19.143 ± 0.073** |
|  | 8 | 20.184 ± 0.213 | 19.335 ± 0.065 | 19.421 ± 0.065 |
| PG19 | 128 | 50.750 ± 0.543 | 51.557 ± 0.256 | 49.536 ± 0.427 |
|  | 64 | 49.076 ± 0.760 | 49.808 ± 0.249 | 48.359 ± 0.298 |
|  | 32 | **47.856 ± 0.520** | 48.161 ± 0.240 | **47.423 ± 0.275** |
|  | 16 | 48.995 ± 0.391 | **47.861 ± 0.334** | 47.749 ± 0.360 |
|  | 8 | 52.452 ± 0.812 | 48.997 ± 0.430 | 49.432 ± 0.411 |

The 16k minimizing k is seed-invariant in all nine arm–corpus cells: 32/32/32 on arXiv, 32/16/16 on FineWeb, and 32/16/32 on PG19 for Dense/Mixed/M→D20. Blocks contain 128 tokens, so the matched near-half points expose at most 3,968 tokens at 8k (k=31) and 4,096 at 16k (k=32). The same absolute attended budget produces a sub-percent basin in span and a 4–9% basin out of span. Yet a pure “restore the training span” account is incomplete: the 16k optimum is near half the 8k training length, not equal to it, and Mixed shifts to 2,048 attended tokens on FineWeb and PG19.

**Figure 1:** Five-seed 8k and 16k ladders for arXiv, FineWeb, and PG19. Perplexity is normalized to each arm's full-attention point; bars show across-seed SD, and annotations report seed-level argmins.

![fig10_ucurve_seeded](../paper/figures/fig10_ucurve_seeded.png)


A secondary observation is variance reduction. On FineWeb at 16k full budget, the across-seed SD is 0.255 for Dense, 0.042 for Mixed, and 0.021 for M→D20, approximately 6× and 12× smaller than Dense. The same ordering is visible elsewhere but is not universal enough to claim a general variance theorem.

### 5.4 Cross-scale replication and disagreement

Random-mask ladders provide a fully conditioned cross-scale view. Table 6 gives each arm’s perplexity at a four-block deployment divided by its own full-attention perplexity. Lower is more robust.

**Table 6: In-span degradation ratio at top-k 4 for 8k-trained models evaluated at 8k.**

| Corpus | 365M Dense / Mixed | 1.2B Dense / Mixed | 3B Dense / Mixed |
|---|---:|---:|---:|
| FineWeb | 1.732 / 1.318 | 1.743 / 1.275 | 1.743 / 1.317 |
| PG19 | 1.829 / 1.307 | 1.949 / 1.320 | 1.882 / 1.330 |
| arXiv | 3.051 / 1.821 | 3.157 / 1.798 | 2.964 / 1.738 |

Every shared cell shows the same tight-budget ordering. Dense degrades by 1.73–3.16×; Mixed degrades by 1.28–1.82×. The FineWeb ratios are especially stable across scale: 1.732/1.743/1.743 for Dense and 1.318/1.275/1.317 for Mixed at 365M/1.2B/3B. This is the strongest cross-scale result because it uses an arm-relative robustness statistic and fully matched evaluation conditions.

The 3B densified 16k selector ladder gives the per-budget scale-up in Table 7. These are also 8k-trained models evaluated outside their training length. Every 3B arm has one training seed; these values are descriptive and carry no training-seed error bars.

**Table 7: 3B/16k Mixed relative to Dense by corpus and budget. Negative favors Mixed.**

| k | arXiv | FineWeb | PG19 | Wins | Median |
|---:|---:|---:|---:|---:|---:|
| 128 | −3.46% | −2.30% | −5.38% | 3/3 | −3.46% |
| 62 | −2.82% | −0.67% | −3.93% | 3/3 | −2.82% |
| 32 | −5.86% | +0.05% | −3.01% | 2/3 | −3.01% |
| 16 | −8.58% | −1.09% | −4.14% | 3/3 | −4.14% |
| 8 | −14.55% | −4.19% | −7.95% | 3/3 | −7.95% |

The 365M-versus-3B loose-budget disagreement is now exact. At full attention, 365M Mixed differs from Dense by +4.11%, −0.21%, and +1.59% on arXiv, FineWeb, and PG19; at 3B the corresponding values are −3.46%, −2.30%, and −5.38%. At k=8, however, both scales favor Mixed: 365M by 10.14%, 4.21%, and 6.59%, and 3B by 14.55%, 4.19%, and 7.95%. The tight-budget direction replicates closely; full-budget quality does not.

All nine 3B arm–corpus minima at 16k are interior. The minimizing k values are 62/32/32 on arXiv, 32/16/16 on FineWeb, and 32/32/16 on PG19 for Dense/Mixed/M→D20. As at 365M, the location depends on training arm rather than only architecture or training length.

The original claim that 16k was the weakest stratum was a coverage artifact. The old 16k table contained only FineWeb, five selectors, and two sparse budgets, giving 3/10 Mixed wins and a +0.4% median delta. Adding arXiv and PG19 with the matched five-point ladder changes coverage, not any previously measured cell: the complete 3B 16k ladder has 14/15 wins and median −3.93%. Because that aggregate mixes budgets and conflicts with the 365M loose endpoint, it is descriptive rather than a universal headline.

### 5.5 Cost–quality frontier: budget fixes speed, training fixes quality

The efficiency comparison has a useful null result. At every matched context and deployment budget, the three training arms execute the same model shape and sparse kernel. The largest observed across-arm throughput spread is 0.499%, at 16k and top-k 64: Dense processes 45,302.588 tokens/s, Mixed 45,486.302, and M→D20 45,528.568. We treat these as equivalent throughput.

**Table 8: Mean throughput over the three 3B arms. Parentheses give speedup over full attention at the same context.**

| Context | Full | Approximately half | Quarter | Eighth | Tightest |
|---|---:|---:|---:|---:|---:|
| 8k | 47,868 | k31: 49,812 (1.04×) | k16: 52,356 (1.09×) | k8: 54,128 (1.13×) | k4: 55,026 (1.15×) |
| 16k | 42,444 | k64: 45,439 (1.07×) | k32: 50,409 (1.19×) | k16: 53,359 (1.26×) | k8: 55,061 (1.30×) |
| 30k | 34,883 | k120: 39,185 (1.12×) | k60: 46,407 (1.33×) | k30: 51,278 (1.47×) | k15: 54,241 (1.55×) |

The practical conclusion is two-sided. First, quality differences at matched k are iso-throughput and approximately iso-memory, so sparse exposure can move the cost–quality frontier without changing the inference engine. Second, attention is not the dominant 3B/8k cost: the maximum available speedup is only 1.15×. The absolute prize becomes larger with context, reaching 1.55× at 30k.

The broader 3B selector grid supports the same matched-budget direction in span: across 42 sparsified 8k selector–corpus cells, Mixed beats Dense in 38, with median delta −3.3% and best cell −19.8%. At 30k, after restoring previously omitted PG19 cells, Mixed wins 17/30 cells, with median −0.42% and best −17.84%. These context rows must not be combined: their corpus coverage, selector sets, and budget grids differ.

**Figure 2:** Throughput versus realized density at 8k, 16k, and 30k from clean serial measurements. Arm curves overlap; the maximum matched-budget spread is 0.499%.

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



![fig7_efficiency](../paper/figures/fig7_efficiency.png)


**Figure 3:** Cost–quality points at matched 3B budgets, separated by context. The 30k panel is an out-of-span rescue regime; no strict-Pareto total is reported because the earlier count omitted PG19 30k cells.

![fig11_cost_quality](../paper/figures/fig11_cost_quality.png)


### 5.6 The 30k regime: rescue, edge minima, and an annealing failure

At 30k, a model trained at 8k is evaluated at 3.75× its training span. Full attention is not a benign baseline. On 3B PG19, Dense full-attention perplexity is 66.100. On FineWeb it is 26.860, and on arXiv it is 29.192. Position-binned FineWeb perplexity shows where the failure occurs: Dense rises from 10.148 in the first bin to 244.458 in the final bin; Mixed rises from 10.215 to 98.458; M→D20 rises from 10.156 to 451.265. The aggregate full-attention comparison is therefore dominated by late-position extrapolation.

The per-budget 30k comparison is shown in Table 9.

**Table 9: 3B/30k Mixed relative to Dense by corpus and budget. Negative favors Mixed.**

| k | arXiv | FineWeb | PG19 | Wins | Median |
|---:|---:|---:|---:|---:|---:|
| 240 | −25.20% | −27.69% | −34.09% | 3/3 | −27.69% |
| 120 | −22.25% | −27.57% | −30.61% | 3/3 | −27.57% |
| 60 | −15.15% | −7.45% | −17.90% | 3/3 | −15.15% |
| 30 | −8.73% | +6.09% | −0.49% | 2/3 | −0.49% |
| 15 | −10.54% | +1.35% | +0.50% | 1/3 | +0.50% |

The densified 3B 30k MoBA-top-k ladder therefore favors Mixed in 12/15 cells, but every arm–corpus minimum occurs at the tightest measured point, k=15. This is an edge minimum, not a bracketed optimum. We cannot infer where the true minimum lies or call k=15 an efficient optimum. The correct interpretation is that stronger sparsification continues to rescue a pathological extrapolation baseline over the measured range. The arm comparison also becomes less favorable to Mixed at the tight edge on FineWeb and PG19, reinforcing that the aggregate 12/15 count is not a monotone arm advantage.

M→D20 provides an important negative result. It beats Dense in only 3/15 cells on the 30k densified ladder. At full attention on FineWeb, M→D20 reaches approximately 33.79 perplexity versus 26.86 for Dense and 19.42 for Mixed. Terminal dense annealing can therefore erase long-context robustness and even underperform both endpoint regimes in this far-out-of-span setting.

A separate 365M random-mask control closes a previously missing Dense anchor at 30,720 tokens. For seed 43 on arXiv, Dense has full-attention perplexity 36.769 and reaches its minimum 29.598 at k=120; Mixed has full 40.086 and reaches 29.837 at k=60. At tighter budgets Dense climbs to 43.019 and 56.064 at k=30 and 15, while Mixed remains at 33.340 and 39.616. On PG19, Dense moves from 73.462 full to a minimum 54.486 at k=120; Mixed moves from 68.125 to a minimum 50.701 at k=60. This n=1 pair shows that sparse exposure can widen and deepen the rescue basin, but it is not the same operator family as the 3B selector edge result and should not be pooled with it.

**Figure 4:** PG19 perplexity against deployment budget at 8k, 16k, and 30k. The plotted primary values use 24 windows and expose the 30k full-attention collapse.

![fig2_context_scaling](../paper/figures/fig2_context_scaling.png)


**Figure 5:** Position-binned 30k FineWeb perplexity under full attention. Late positions expose the extrapolation pathology in all three arms.

![fig3_position_decay](../paper/figures/fig3_position_decay.png)


**Figure 6:** Single-seed 365M seed-43 random-mask curves on arXiv and PG19, normalized to each arm's full-attention baseline; this is descriptive and distinct from the five-seed result.

![fig10b_g2_365m_ucurve](../paper/figures/fig10b_g2_365m_ucurve.png)


### 5.7 Anneal direction: robustness follows the majority regime at 1.2B

The six-arm 1.2B comparison asks whether the last phase of training determines deployment behavior. At sparsified budgets, M→D10 and M→D20 retain most of Mixed’s robustness, whereas D→M10 and D→M20 recover only part of it. Define recovery as `(Dense − arm)/(Dense − Mixed)`, where one equals Mixed and zero equals Dense. Across non-degenerate budgets, M→D recovers 0.56–0.96 of the gap and lies between 0.87 and 0.94 at seven of nine budgets. D→M recovers 0.03–0.61 and never reaches the corresponding M→D level.

For example, at 1.2B/8k on arXiv and top-k 4, perplexities are 48.016 for Dense, 27.399 for Mixed, 29.155 for M→D10, 29.439 for M→D20, 39.801 for D→M10, and 36.946 for D→M20. FineWeb gives 22.451, 16.616, 17.267, 17.288, 19.810, and 19.022. PG19 gives 59.445, 42.196, 42.682, 42.921, 50.629, and 47.419. A terminal sparse phase helps a mostly dense model, and 20% helps more than 10%, but neither catches a model exposed to sparsity for most of training.

This asymmetry is conditional. D→M10 and D→M20 each have one training seed and exist only at 1.2B. The M→D arms have n=2. Moreover, M→D damage is concentrated in far-out-of-span full-attention deployment; in span and under sparse deployment the annealed arms often sit close to Mixed. We therefore state: *at 1.2B in this single-seed reverse-anneal control, deployment robustness tracks the majority training regime more strongly than the final phase.* We do not elevate this to a scale-general law.

Anneal length itself has no consistent cross-scale dose response. On fully conditioned random-mask cells, M→D20 versus M→D10 is nearly neutral at 1.2B (33/57 wins, median +0.18%) and mildly favors the shorter anneal at 365M (11/30 wins for M→D20, median −0.75%). The sign differs by scale and the magnitudes are small. The paper makes no universal claim that 20% is better than 10%.

### 5.8 Fixed versus resampled masks: directional mechanism evidence

Fixed and Resampled are intended to separate sparse exposure from graph variation. Across 62 fully conditioned, seed-clean evaluation cells at 365M and 1.2B, Resampled has lower perplexity in 58, with median improvement 1.42%. The advantage generally grows as deployment tightens. For 365M train-8k models evaluated at 8k, the median advantage is 1.35% at full attention, 1.02% at k=31, 2.21% at k=16, 5.12% at k=8, and 7.90% at k=4. At 1.2B train-30k evaluated at 30k, the corresponding sequence is 0.43%, 0.77%, 1.94%, 4.35%, and 8.80%.

These 62 cells are not 62 independent experiments. Each stratum reuses the same checkpoint pair, and every clean Fixed/Resampled arm has one training seed. No valid training-seed p-value exists. The result licenses a directional statement—per-step resampling consistently improves tight-budget robustness under matched nominal sparse exposure—not “statistically significant mechanism identification.” A config-verified 1.2B comparison also places the static-mask model between Dense and Resampled on all three reported corpora, but it remains single-seed.

The control suggests that seeing more attention graphs matters beyond seeing fewer edges. One plausible account is that resampling discourages dependence on any particular communication route and distributes predictive information across alternative paths. This remains a hypothesis: the study does not directly measure path redundancy or information routing.

### 5.9 Retrieval: positive multi-key and passkey results, plus null tasks

Perplexity gains need not imply retrieval gains. At 3B, two task constructions point in the same direction, although they use the same checkpoints and are not independent training replications.

For RULER multi-key at 8k and top-k 32, exact match is 0.100 for Dense, 0.268 for Mixed, and 0.280 for M→D20; needle-removed floors are 0.000. Token accuracy is 0.681, 0.842, and 0.839, against floors 0.419, 0.429, and 0.432. Across all nine context–budget cells in the corrected table, Mixed exceeds Dense in exact match. At 16k/top-k 64, exact match is 0.064, 0.228, and 0.248. At 30k/top-k 120 it falls to 0.000, 0.008, and 0.008. Retrieval degrades sharply at 30k and is not monotone in budget there: Mixed exact match is 0.032, 0.032, and 0.008 at k=30, 60, and 120.

Passkey shows a related gap. At 30k/top-k 60, mean exact match over five depths is 0.004 for Dense, 0.172 for Mixed, and 0.144 for M→D20. Under full attention at 30k all three means are 0.000. At 8k/full attention, averaging the five reported depths gives 0.390, 0.982, and 0.922. These results show that training regime can affect retrieval even without inference sparsity, but all use one 3B training seed and one prompt format. The low Dense score is not evidence of a defective baseline: at step 100,000 Dense has the best in-distribution validation loss (2.2856, perplexity 9.83), ahead of M→D20 (2.2881, 9.86) and Mixed (2.3086, 10.06), with no NaN/Inf or late loss spike. Dense is therefore the strongest language model of the three yet far weaker on this retrieval probe, a dissociation between in-distribution LM quality and long-context retrieval robustness.

The nulls are equally important. RULER multi-value exact match is zero in every real 8k cell. Variable tracking is zero everywhere except one M→D20 8k/k8 cell at 0.008. Sparse exposure does not solve long-context retrieval in general.

**Figures 7–8:** Multi-key exact match and token accuracy against needle-removed floors, followed by context-separated panels. The 30k RULER sample size is 25 per depth.

![fig6_ruler_floor](../paper/figures/fig6_ruler_floor.png)
![fig6b_ruler_context](../paper/figures/fig6b_ruler_context.png)


**Figure 9:** Passkey exact match over needle depth at 8k, 16k, and 30k, using 100 examples per depth at 8k/16k and 50 at 30k. Training-seed n=1.

![fig9_passkey](../paper/figures/fig9_passkey.png)


### 5.10 Held-out selectors and general capability

At 3B/8k, the sparse-trained arms transfer to selectors not identical to the training mask. The broad matched-budget count is 38/42 cells in favor of Mixed. This includes content-adaptive and structural selectors, but it is not uniform. At full attention on arXiv and FineWeb, Mixed is slightly worse than Dense in the original 8k selector table; on PG19 it is better. The transfer claim is therefore about constrained deployment, not baseline dominance.

The densified 16k result corrects a coverage imbalance in the original grid, as discussed in Section 5.4. At 30k, selector interactions are larger and less regular. Mixed wins 17/30 original-grid sparse cells, with arXiv 8/10, FineWeb 2/10, and PG19 7/10. The corpus split prevents the median from being read as a universal selector advantage.

Single-seed MMLU, ARC-Challenge, and four LongBench tasks show no large or consistent arm separation. They support compatibility, not superiority.

## 6. Discussion

### 6.1 The central object is differential degradation

The most informative result is how the arm difference changes over budget. At 365M, marginal means change sign, but C measures differential degradation and does not locate that crossing. At 3B, Mixed is better at both endpoints and still degrades less. Deployment decisions should therefore use the full calibrated budget–quality curve, not a universal crossover claim.

Curve magnitude adds a second dimension. Dense’s in-span edge optimum shows that its deep 16k basin is not a generic benefit of the sparse kernel or perplexity metric. Mixed’s smaller in-span basin shows that sparse exposure changes curve shape even before extrapolation. Under extension beyond the 8k training length, every arm’s basin deepens by roughly an order of magnitude. A useful theory must explain both this amplification and the arm-dependent optimum.

### 6.2 Possible explanations

Four non-exclusive mechanisms are consistent with the observations.

First, **deployment-time logit miscalibration is measured**. Oracle scalar temperatures remove 37.2% of C, an upper bound because fitting and scoring use the same windows. Structural or sparsity-learning accounts are therefore entitled to at most the remaining 63% in this probe.

Second, **communication-path redundancy** may reduce dependence on particular missing-edge patterns. The n=1 Fixed/Resampled ordering is consistent with, but does not identify, this account. Third, **regularization under extension** may suppress harmful extrapolative attention; Dense’s out-of-span basin and the in-span control support an inference-time component.

Fourth, **positional/RoPE augmentation** is the strongest unexamined rival: contiguous block deletion changes realized key-distance distributions and could explain the larger out-of-span effect, inverted-U, and position-decay pattern. Neither scalar calibration nor unstructured dropout tests it. Specialization may also matter, but the 3B loose-budget reversal makes any tradeoff scale-dependent. Attribution beyond measured calibration remains open.

### 6.3 Implications for deployment

When a service will operate under a known tight sparse budget, dense-only training is not automatically neutral: Mixed shows smaller arm-relative degradation at all three scales. Practitioners should tune a scalar attention temperature per deployment budget. In the oracle probe, omitting this step overstates the Mixed advantage by about 37%; the remaining 63% is not absorbed by calibration. At 3B, matched-budget cost is independent of arm.

However, the recommendation is conditional. At 8k the maximum speedup is 1.15×, limiting economic value. A deployment that frequently falls back to full attention may prefer Dense at 365M because Mixed loses on arXiv and PG19 at full budget. A deployment at longer context may benefit more from sparsity, but should validate that its apparent gain is not merely rescue from a pathological full-attention baseline.

M→D20 is not a safe universal compromise. It performs strongly in many in-span cells and often restores full-attention quality, but it fails badly at 30k. Annealing policy should be selected for the target context and budget, not assumed to interpolate smoothly between Dense and Mixed.

### 6.4 What is novel and what is not

The broad intuition that training under a perturbation improves robustness to that perturbation is unsurprising. The contribution is the empirical structure around that intuition: a five-seed differential-degradation pattern repeated in span and out of span, a within-tier separation between basin existence and magnitude, an arm-dependent optimum, scale-dependent loose-budget behavior, and a measured iso-throughput exchange rate. These are sharper claims than generic robustness and can be falsified by new scales, architectures, and graph distributions.

## 7. Limitations and Research Integrity

**Causal attribution is limited and quantitatively reduced.** Deployment miscalibration explains 37.2% of the interaction under an oracle treatment; sparsity-related accounts cannot claim that portion. Of the 63% remaining, sparse structure is not isolated from stochastic corruption. Fixed versus Resampled is n=1. Positional/RoPE augmentation from contiguous block deletion is an additional untested rival.

A dense attention/key-dropout control remains useful for the corruption rival: five 365M seeds would cost about **224 GPU-hours** from measured training times. It was not run, partly because it cannot distinguish the positional/RoPE rival and the available budget did not fit. Even a null would not identify the remaining effect as sparsity-specific without a positional control.

**Replication and inference remain narrow.** Only the 365M principal comparison has n=5; 1.2B M→D has n=2, while 3B, reverse annealing, Fixed/Resampled, and retrieval have n=1. At five matched pairs, the two-sided exact floor is .0625, above α=.05. The one-sided p=.03125 is admissible only with a prespecified direction, which readers may reject. The bootstrap uses five clusters, and evaluation-window uncertainty is not propagated.

**Best-budget magnitudes are selected.** The 0.18–0.55% in-span improvements are minima over five correlated budgets and smaller than −1.6% to +2.4% window-resampling sensitivity. We do not defend them as effects. Seed-stable argmin locations in two Mixed corpora and the much larger 16k basins survive as descriptive structure. The global endpoint test is unaffected because its ladder extremes are hardcoded and contain no argmin.

**Scope is conditional.** The loose-budget sign differs by scale; 30k full attention is pathological and all 3B selector minima lie at the measured boundary; M→D20 wins only 3/15 30k cells. Retrieval uses narrow prompts and has positive multi-key but null multi-value and variable-tracking results. Random-mask and selector families cannot be pooled.

**Training health and provenance have limits.** Dense has the best final 3B validation loss and no late instability, but its logs begin at step 82,750. The tokenizer revision and 1.2B token budget remain unpinned. The released repository was repaired after the campaign; original results came from a two-clone hybrid joined through `PYTHONPATH`. Exact post-repair reproduction verifies the values, not the original artifact state. Release must include scripts, per-cell TSVs, manifests, hashes, and an environment lockfile.

## 8. Conclusion

Sparse-attention exposure changes differential degradation across deployment budgets rather than uniformly improving a model or guaranteeing a located crossover. Across 12 cells, mean C is −7.085%; all five matched seeds are negative, bootstrap 95% CI is [−7.83, −6.50], and every leave-one-corpus-out and leave-one-length-out mean remains negative. At n=5, no two-sided paired test can reach α=.05; one-sided p=.03125 is exactly at its floor and requires a prespecified direction that readers may decline to grant.

Oracle per-budget temperature explains 37.2% of the interaction, an upper bound because fitting and scoring use the same windows. The surviving 63% remains negative in 5/5 seeds. The extrapolation response peaks near 1.5×–2.0× and weakens at 3.0×. At 3B, Mixed can be better at both endpoints while still degrading less, proving that C and a sign flip are distinct. Matched-budget throughput is arm-invariant within 0.499%, with ceilings of 1.15× at 8k and 1.55× at 30k. Practitioners should tune scalar temperature and validate the complete curve. Sparse structure, generic corruption, and positional augmentation remain unresolved contributors to the residual.

## References

All identifiers and titles below were verified against their primary records.

1. Rewon Child, Scott Gray, Alec Radford, and Ilya Sutskever. *Generating Long Sequences with Sparse Transformers*. arXiv:1904.10509, 2019.
2. Iz Beltagy, Matthew E. Peters, and Arman Cohan. *Longformer: The Long-Document Transformer*. arXiv:2004.05150, 2020.
3. Manzil Zaheer et al. *Big Bird: Transformers for Longer Sequences*. NeurIPS 2020. arXiv:2007.14062.
4. Zhenyu Zhang et al. *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models*. NeurIPS 2023. arXiv:2306.14048.
5. Jiaming Tang et al. *Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference*. ICML 2024. arXiv:2406.10774.
6. Enzhe Lu et al. *MoBA: Mixture of Block Attention for Long-Context LLMs*. arXiv:2502.13189, 2025.
7. Nitish Srivastava, Geoffrey Hinton, Alex Krizhevsky, Ilya Sutskever, and Ruslan Salakhutdinov. *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*. JMLR 15(56):1929-1958, 2014.
8. Gao Huang, Yu Sun, Zhuang Liu, Daniel Sedra, and Kilian Q. Weinberger. *Deep Networks with Stochastic Depth*. ECCV 2016. arXiv:1603.09382.
9. Yoshua Bengio, Jerome Louradour, Ronan Collobert, and Jason Weston. *Curriculum Learning*. ICML 2009, pp. 41-48.
10. Jianlin Su et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding*. arXiv:2104.09864, 2021.
11. Shouyuan Chen, Sherman Wong, Liangjian Chen, and Yuandong Tian. *Extending Context Window of Large Language Models via Positional Interpolation*. arXiv:2306.15595, 2023.
12. Cheng-Ping Hsieh et al. *RULER: What’s the Real Context Size of Your Long-Context Language Models?* COLM 2024. arXiv:2404.06654.
13. Yushi Bai et al. *LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding*. ACL 2024. arXiv:2308.14508.

## Appendix A. Figure inventory

All rendered panels are embedded in the main text or below. Figure numbers in prose follow order of appearance; filenames remain stable for reproducibility.

## Appendix B. Reproducibility and artifact status

The campaign did **not** run from the originally released repository alone. Published numbers came from a hybrid of `SparseAtt` evaluation code and `SparseAtt-baselines` model/training code joined by `PYTHONPATH`. Two missing capabilities failed silently: deployment `top_k` was ignored, making k=64 and k=4 bit-identical at nll=2.896248, and `sparse_mixed_nrb_set` was absent, so a Mixed configuration would train a fixed-nrb model.

Both capabilities were ported into one repository after the campaign. With only that repository on the path, published Dense seed-42 FineWeb values reproduce bit-identically to 15 significant digits: 18.896344592992996 at k=64 and 20.42647247825297 at k=4. The artifact is now self-contained for these capabilities, and exact numerical reproduction is the verification claim; the pre-repair release was not reproducible. Release contents must include analysis scripts and per-cell TSVs, not only compiled digests, plus configs, hashes, window counts, selectors, block sizes, compile flags, and an environment lockfile.

## Appendix C. Retracted and withdrawn claims

1. **Unpaired global permutation inference.** Withdrawn as design-inadmissible. Dense and Mixed share seeds, initialisation, and data order; the correct randomisation unit is the pair.
2. **Per-cell Bonferroni framing.** Withdrawn as a framing error. Marginals are descriptive and do not inferentially locate a crossover.
3. **~2.4× inference speedup.** Retracted as a contended-node measurement. Ceilings are 1.15× at 8k and 1.55× at 30k; across-arm spread is 0.4988%.
4. **Monotone deepening with extrapolation.** Withdrawn: the 3.0× point decays and FineWeb reverses sign.
5. **“Argmin k=31 seed-stable in 5/5 seeds.”** Scoped to arXiv and PG19; FineWeb argmins are 31/16/16/16/31.
6. **“6/6 monotone ordering in budget.”** Corrected to 5/6; 16k FineWeb changes sign twice.
7. **“Identical evaluated-token counts.”** Corrected to matched within 0.006%.
8. **365M total of 21.63B tokens.** Withdrawn. The correct total is **7.21B** (44,000 × 20 × 8,192).
9. **Dense configuration mislabel.** Retracted as a disclosure: it was a serialization artifact, not a mislabel. Claims previously withdrawn on that basis remain withdrawn pending explicit re-evaluation.

## Supplementary figures

![fig1_robustness_8k](../paper/figures/fig1_robustness_8k.png)

*Supplementary Figure S1:* In-span robustness by arm and corpus.

![fig4_selector_transfer](../paper/figures/fig4_selector_transfer.png)

*Supplementary Figure S2:* Transfer across deployment selectors at matched budget.

![fig5_seed_forest](../paper/figures/fig5_seed_forest.png)

*Supplementary Figure S3:* Per-seed 365M differences. The pairing here is genuine and underlies Section 3.4.

![fig8_sampling_stability](../paper/figures/fig8_sampling_stability.png)

*Supplementary Figure S4:* Window-resampling sensitivity (−1.6% to +2.4%).
