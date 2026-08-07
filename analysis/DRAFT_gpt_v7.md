# Sparse-Training Exposure Produces a Budget Crossover in Long-Context Language Models

## Abstract

Sparse attention is usually evaluated as an inference-time approximation: reduce the attended key-value blocks and measure how much quality is lost. We instead ask how the *training attention distribution* changes the quality curve over deployment budgets. We compare dense training, mixed sparse-attention training, and mixed training followed by a dense final 20% (M→D20) at 365M, 1.2B, and 3B parameters. The primary result is a five-seed budget crossover that appears both at the 8k training length and under 16k extrapolation. In span, Mixed is worse than Dense at full attention by 3.49%, 1.72%, and 1.80% on arXiv, FineWeb, and PG19, but better at top-k 4 by 7.04%, 2.39%, and 4.41%; all three differences pass through approximately zero at k=16. Out of span, the same three-corpus sign change occurs between k=32 and k=16, reaching gains of 10.14%, 4.21%, and 6.59% at k=8. Exact unpaired permutation p-values reach their floor of .0079. No *per-budget marginal* survives Bonferroni over 15 tests, whose corrected threshold of .0033 lies below that floor and is therefore unreachable at any effect size. The claim of this paper is however a single *interaction* per corpus, not fifteen marginals: tested as a difference-in-differences over whole training runs, all six corpus-by-span cells survive Bonferroni at p=.0079 against alpha=.00833, each with perfect separation between arms.

A matched within-tier control separates this crossover from the visually striking interior optimum. The 8k and 16k campaigns use the same 365M checkpoints, five seeds, 128-token blocks, and 393,168 evaluated tokens per corpus. The best-budget improvement over each arm’s own full-attention point is only 0–0.55% in span but 3.93–8.76% at 16k. Dense has no reliable in-span interior optimum, while Mixed has a small, seed-invariant one. Thus the *magnitude* of the basin is a length-extrapolation effect; the crossover and the existence of a small Mixed optimum are properties of the training scheme.

The same tight-budget advantage appears across scale. At an in-span four-block random-mask deployment, Dense degrades by 1.73–3.16× relative to its own full-attention perplexity, while Mixed degrades by 1.28–1.82× across all shared scale–corpus cells. At 3B, matched-budget throughput differs across training arms by at most 0.499%, so budget fixes speed while training fixes quality. Sparsity yields only a 1.15× ceiling at 8k but 1.55× at 30k. We also report boundaries: the loose-budget sign is scale-dependent; 3B 30k selector minima occur at the measured edge in a pathological full-attention regime; and M→D20 wins only 3/15 30k ladder cells. The evidence supports a deployment-specific crossover, not a blanket claim that sparse-trained models are better.

## 1. Introduction

Long-context language models face a deployment mismatch. Training commonly uses dense self-attention, while serving systems increasingly restrict attention through block selection, local windows, heavy-hitter retention, or other structured approximations. The standard evaluation asks whether a selector can preserve a dense-trained model’s quality under a fixed compute budget. That framing treats the model as fixed and the sparse attention graph as an external approximation. A complementary question is whether training on a distribution of sparse graphs changes the model’s response to later budget constraints.

This distinction matters because deployment quality is a curve, not a point. A model can be best at full attention yet fail rapidly as the budget tightens; another can pay a small cost at loose budgets but retain quality under severe compression. Reporting only one deployment budget can reverse the apparent conclusion. Likewise, reporting quality without measured throughput can make a robust model look practically useful even when attention is too small a fraction of runtime for sparsification to matter.

We study these issues at 365M, 1.2B, and 3B parameters using three principal training arms. **Dense** uses full attention throughout training. **Mixed** receives sparse-attention exposure during training. **M→D20** receives mixed exposure and then returns to dense attention for the final 20% of training. Additional 365M and 1.2B controls compare fixed versus per-step-resampled sparse masks and reverse annealing from dense to mixed. Evaluation covers perplexity on arXiv, FineWeb, and PG19; in-span 8k, extended 16k, and extrapolated 30k contexts; random masks and held-out selectors; passkey and RULER retrieval; and clean serial throughput.

The paper is organized around the strongest new evidence rather than around training scale. At 365M, the principal arms have five independent training seeds at both 8k and 16k evaluation. The two campaigns use the same checkpoint-44000 models, block size, and total evaluated-token count, isolating context span.

First, Mixed and Dense cross in span. On all three corpora Mixed is worse at full attention, approximately tied around k=16, and better at k=8 and k=4. The same pattern appears when the 8k-trained checkpoints are evaluated at 16k: differences are unfavorable through k=32 and favorable by k=16. The crossover is therefore not an artifact of length extrapolation. It is a training-scheme effect: sparse exposure trades loose-budget quality for tight-budget robustness.

Second, the U-shaped basin changes magnitude with span. Dense has no meaningful in-span interior optimum: full attention is best in 5/5 seeds on FineWeb and PG19 and 4/5 on arXiv. Mixed does have a small, stable in-span optimum, with 0.18–0.55% gains and zero seed variance in its minimizing budget on arXiv and PG19. At 16k, all nine arm–corpus cells have deep, bracketed interior minima of 3.93–8.76%. Thus it is too strong to call the in-span result a universal null. The correct separation is that extrapolation amplifies the basin by roughly an order of magnitude, while sparse training creates a smaller in-span basin and the budget crossover itself.

The larger-scale evidence gives both corroboration and a warning against overgeneralization. A matched 3B 16k ladder across all three corpora favors Mixed in 3/3 cells at full budget, 3/3 at approximately half budget, 2/3 at quarter budget, 3/3 at one-eighth budget, and 3/3 at one-sixteenth budget. The only loss is the already measured FineWeb quarter-budget cell. Thus the tight-budget direction and U-shape agree with 365M, but the full-budget direction does not: sparse exposure improves full-budget quality at 3B while degrading it on arXiv and PG19 at 365M. The loose-budget sign is scale-dependent.

We connect these quality curves to deployment cost. Clean serial measurements at 3B show that weights from Dense, Mixed, and M→D20 have nearly identical throughput at the same evaluation length and budget; the maximum spread is 0.499%. Hence matched-budget quality comparisons are also iso-throughput comparisons. At 8k, sparsification buys at most 1.15× throughput, so even a favorable exchange rate has modest absolute value. At 30k the ceiling rises to 1.55×, but that regime has a separate pathology: full attention for a model trained at 8k can itself extrapolate poorly, and all minima of the densified 3B 30k selector ladder occur at the tightest measured point. We therefore treat 30k as evidence that sparsification can rescue out-of-span behavior, not as a clean interior efficiency optimum.

Our contributions are:

1. **A five-seed budget crossover that holds in span.** At 365M/8k and 365M/16k, Mixed is worse at loose budgets and better at tight budgets in all three corpora. Exact tests are reported, but consistency—not multiplicity-corrected per-cell significance—is the evidence.
2. **A within-tier separation of existence and magnitude.** Dense has no reliable in-span interior optimum; Mixed has a small seed-invariant one. Under 16k extrapolation, all nine arm–corpus basins deepen to 3.93–8.76%, so extrapolation controls magnitude rather than the existence of every sparse-trained optimum.
3. **Cross-scale scope.** Tight-budget robustness recurs at 365M, 1.2B, and 3B, while the loose-budget sign differs by scale. We explicitly separate these claims rather than aggregate them.
4. **A cost–quality interpretation.** At 3B, budget determines throughput while training arm determines quality. Sparse exposure makes throughput cheaper to buy, but the absolute speedup ceiling is 1.15× at 8k and 1.55× at 30k.
5. **Mechanism and boundary evidence.** Single-seed fixed-versus-resampled and reverse-anneal controls suggest that per-step graph variation and majority training regime matter, but these are directional controls, not statistically established mechanisms. Retrieval corroborates the tight-budget direction; M→D20’s 30k failure and the edge minima limit the scope.

The intended venue is TMLR. The work emphasizes correctness, conditioning, nulls, and failure regimes. A novelty-weighted venue would reasonably require replicated fixed/resampled and reverse-anneal controls, a theory predicting the crossover location, and broader architecture families.

## 2. Related Work

### 2.1 Sparse and structured attention

Sparse Transformer, Longformer, and BigBird established that restricted attention patterns can extend context or reduce attention cost while retaining task performance [1-3]. These systems primarily prescribe an architecture or graph. Our focus is different: we hold the model family and deployed block-sparse mechanism fixed while varying the graph distribution seen during training, then evaluate the full quality curve over deployment budgets.

Several inference-time selectors retain blocks or tokens estimated to be important. H2O uses heavy-hitter information, Quest uses query-aware selection, and MoBA routes attention through block selection [4-6]. Sliding-window and sink-plus-local patterns offer non-content-adaptive baselines. We use these methods as held-out deployment perturbations, not as claims that one selector is universally best. Selector-specific results remain conditioned on context, corpus, and budget.

### 2.2 Training under stochastic structure

Dropout and stochastic depth show that randomized computational structure during training can change robustness and generalization [7,8]. Sparse graph resampling is related but acts directly on communication paths between token blocks. A fixed sparse mask and a per-step-resampled mask can have the same nominal sparsity while exposing very different graph support. Our fixed/resampled controls are designed to test this distinction. Because those controls have one training seed per clean comparison, we interpret them as consistent directional evidence rather than as a confirmed causal mechanism.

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

For efficiency we report latency, tokens per second, realized density, and peak memory. Because the three arms have the same architecture and kernel, training can affect quality but should not directly affect inference cost. Section 5.4 verifies this empirically.

Retrieval uses exact match and token accuracy over needle depth. RULER multi-key results are compared with a needle-removed floor. Passkey uses 100 examples per depth at 8k and 16k and 50 at 30k. RULER uses 50 examples per depth at 8k/16k and 25 at 30k. Training-seed replication remains n=1 for all 3B retrieval results.

### 3.4 Statistical analysis

The primary seeded ladder has five independent training seeds (42–46) for Dense, Mixed, and M→D20. Seeds share labels across arms but are independent training runs; we therefore do not assume pairing. For each corpus and budget, we use an exact two-sided unpaired permutation test on the difference of means. Pooling five observations from each arm gives \(\binom{10}{5}=252\) relabelings and a minimum attainable two-sided p-value of 2/252=0.0079.

Two families must be kept apart. The *per-budget marginals* number 15 per context (three corpora times five budgets); Bonferroni gives \(\alpha=.0033\), below the exact-test floor of .0079, so no marginal cell can reach familywise significance at n=5 per arm at any effect size. Those p-values are reported uncorrected and used only to describe finite-sample separation. The *interaction* is one test per corpus, so the family is six (three corpora by two spans) and \(\alpha=.00833\) sits above the floor. We define \(C=[\log \text{mixed}_{\text{tight}}-\log \text{dense}_{\text{tight}}]-[\log \text{mixed}_{\text{full}}-\log \text{dense}_{\text{full}}]\) and permute the ten whole training runs into arms of five, which preserves within-run correlation across budgets. This is both a reduction in the number of tests and a harder test than the marginals, and the log scale makes \(C\) invariant to each arm's absolute perplexity level. We use the conservative unified family of six corpus-by-span tests, giving alpha=.00833, which the observed p=.007937 clears by about 4.8%. No appeal to corpus correlation is made, since Bonferroni does not require independence.

Curve shape is evaluated separately from arm ordering. For every seed and arm–corpus pair at 8k and 16k, we compute the minimizing k and each arm’s best-budget improvement over its own full-attention point. The campaigns use identical checkpoints, seeds, block size, and total evaluated-token count; only evaluation span changes. The 45 curves per context are not treated as independent training experiments: the inferential unit for arm comparisons remains the five seeds per arm.

Other evidence tiers have different replication. The 1.2B M→D arms have n=2; the 3B principal arms have n=1; D→M and Fixed/Resampled controls have n=1. We never report a global n.

## 4. Experimental Setup

### 4.1 Models and training

The study uses decoder-only language models at nominal scales of 365M, 1.2B, and 3B parameters, all initialised from scratch on the Qwen3 architecture family at 8k context in bfloat16. The 3B tier is hidden size 2304, intermediate 7936, 36 layers, 24 attention heads and 8 key-value heads; the 365M tier is 768/3072/28/6/2. All arms share the same optimisation settings: learning rate 5e-4, cosine schedule, 750 warmup steps, weight decay 0.01, gradient clipping at 1.0, DDP with bf16, seed 42 (the 365M seed sweep uses 42-46). The effective batch is held constant at 60 sequences (491,520 tokens) per optimizer step across every run, with gradient accumulation adjusted to offset world size (15 at 4 GPUs, 10 at 6 GPUs), so GPU count does not confound any comparison between arms. The 3B campaign therefore trains on 100,000 steps x 491,520 = **49.15B tokens**, and the 365M tier on 44,000 steps = 21.63B tokens. Training data is FineWeb only (12,748,481 pre-tokenized examples packed into 3,187,120 sequences of 8192 tokens); arXiv and PG19 are evaluation-only corpora, so two of our three evaluation corpora are out-of-corpus by construction. The tokenizer revision hash and the 1.2B token budget remain unpinned. Full configuration record: `TRAINING_CONFIG_VERIFIED.md`.

The seeded 365M evaluations use matched checkpoint-44000 checkpoints for all 15 model runs: three arms times five training seeds. The 8k and 16k campaigns evaluate the same models from the 8k training family. Dead checkpoint directories containing `_NAN_` are excluded. Directory names containing two seed tokens encode training seed first and evaluation/sampling seed second; they are not duplicate or fallback runs.

### 4.2 Contexts, corpora, and ladders

Evaluation contexts are 8,192, 16,384, and 30,720 tokens, called 8k, 16k, and 30k. The principal corpora are arXiv out-of-distribution windows, FineWeb held-out/validation text, and PG19 long-form books. Some legacy random-mask evaluations additionally include Gutenberg and PubMed, but cross-context headline counts use only explicitly stated corpora.

The primary within-tier comparison uses two MoBA-top-k ladders. At 8k, k=64, 31, 16, 8, and 4; at 16k, k=128, 64, 32, 16, and 8. Both span nominal fractions near 1, 1/2, 1/4, 1/8, and 1/16. The 8k campaign uses 48 windows per corpus and the 16k campaign 24, giving the same 393,168 evaluated tokens per corpus. Both use batch size one and 128-token blocks. Each campaign contains 45 jobs; all 90 jobs succeeded.

The densified 3B ladders use the same five nominal fractions at 16k and 30k over all three corpora. At 30k the corresponding k values are 240, 120, 60, 30, and 15. Legacy selector grids are not identical across contexts: 8k has broader selector coverage, the original 16k grid was FineWeb-only, and 30k differs again. We therefore never aggregate 8k, 16k, and 30k into one win rate.

### 4.3 Retrieval and downstream evaluation

Passkey evaluation varies needle depth from 0.1 to 0.9. RULER multi-key uses the same depth structure with explicit needle-removed controls. Corrected RULER values are taken from real and floor TSVs separately. Multi-value and variable-tracking serve as null checks. LongBench is evaluated on 2WikiMQA, MultiFieldQA-en, NarrativeQA, and Qasper at 3B. MMLU and ARC are reported only as broad compatibility checks because scores are low and the experiments are single-seed.

### 4.4 Efficiency protocol

The authoritative efficiency run is clean and serial: one job per GPU, batch size one, with three warmup iterations and ten repeats for the principal 8k/16k measurements and a reduced protocol at 30k as recorded by the evaluation driver. We use Section 10 of the primary digest, not a discarded contended run. Across 15 matched `(context, budget)` cells, we compute the spread as `(maximum arm throughput - minimum arm throughput) / minimum arm throughput`; the largest value is 0.4988%, rounded consistently to 0.499%.

### 4.5 Evidence tiers

Table 1 prevents seed coverage from being flattened into a single number.

| Evidence tier | Arms/contrast | Training seeds | Interpretation |
|---|---|---:|---|
| 365M principal | Dense, Mixed, M→D20 | n=5 each | Primary statistical evidence |
| 365M M→D10 | M→D10 | n=3 | Descriptive comparison only |
| 1.2B anneal | Mixed, M→D10, M→D20 | n=2 for M→D arms | Multi-seed descriptive evidence |
| 3B principal | Dense, Mixed, M→D20 | n=1 each | Descriptive scale-up |
| Reverse anneal | D→M10, D→M20 at 1.2B | n=1 each | Directional control |
| Fixed/Resampled | Clean paired strata at 365M/1.2B | n=1 per arm | Directional mechanism control |
| Retrieval/downstream at 3B | Principal arms | n=1 each | Task-level corroboration, not seed replication |

## 5. Results

### 5.1 Primary result: the budget crossover holds in span

The within-tier 8k campaign is the cleanest test of whether the crossover belongs to the training scheme or to length extrapolation. It uses the same five training seeds and checkpoint-44000 models as the 16k ladder. Table 2 reports Mixed relative to Dense; positive values mean Mixed is worse.

**Table 2: Mixed relative to Dense at 365M/8k, mean over five training seeds. Exact two-sided unpaired permutation p-values are uncorrected.**

| k | Fraction | arXiv | FineWeb | PG19 |
|---:|---:|---:|---:|---:|
| 64 | 1 | +3.49%, p=.040 | +1.72%, p=.040 | +1.80%, p=.008 |
| 31 | ≈1/2 | +2.60%, p=.095 | +1.38%, p=.048 | +1.27%, p=.040 |
| 16 | 1/4 | +0.10%, ns | +0.59%, ns | −0.08%, ns |
| 8 | 1/8 | −3.00%, p=.040 | −0.63%, ns | −2.05%, p=.008 |
| 4 | 1/16 | −7.04%, p=.008 | −2.39%, p=.008 | −4.41%, p=.008 |

The same structure appears in all three corpora. Mixed is worse at full attention, nearly tied at k=16, and better under tighter budgets. The transition occurs at k=16 in every corpus: arXiv and FineWeb remain slightly positive there, while PG19 is slightly negative, and all three are negative by k=8. This is an in-span result, so the crossover cannot be explained by evaluation beyond the training length.

The 16k ladder replicates the structure under extrapolation.

**Table 3: Mixed relative to Dense at 365M/16k. Exact two-sided unpaired permutation p-values are uncorrected.**

| k | Fraction | arXiv | FineWeb | PG19 |
|---:|---:|---:|---:|---:|
| 128 | 1 | +4.11%, p=.0238 | −0.21%, p=.8333 | +1.59%, p=.0317 |
| 64 | 1/2 | +3.83%, p=.0238 | +1.06%, p=.1270 | +1.49%, p=.1032 |
| 32 | 1/4 | +0.52%, p=.7540 | +0.89%, p=.1429 | +0.64%, p=.3016 |
| 16 | 1/8 | −4.71%, p=.0476 | −1.10%, p=.0476 | −2.32%, p=.0079 |
| 8 | 1/16 | −10.14%, p=.0079 | −4.21%, p=.0079 | −6.59%, p=.0079 |

Here Mixed-minus-Dense is positive at k=32 and negative by k=16 in all three corpora. FineWeb’s full-attention endpoint is the one loose-budget exception, but its k=64 and k=32 differences are positive before the tight-budget reversal. The in-span and out-of-span grids differ in absolute k but align in retained fraction: both cross near one-quarter to one-eighth of blocks.

No individual *marginal* cell is familywise significant: each context contains 15 comparisons, so Bonferroni requires p<.0033, while the exact n=5-versus-n=5 test cannot produce p below .0079. The interaction test does survive, in all six corpus-by-span cells at p=.0079 against alpha=.00833, every one at perfect arm separation. The raw p-values show that the endpoint separation is large relative to seed variation, but the inferential case rests on structure: the direction changes in all three corpora at both contexts, and the tightest point favors Mixed in 6/6 context–corpus comparisons. “Mixed beats Dense” remains false as a blanket statement; sparse exposure trades loose-budget quality for constrained-deployment robustness.

### 5.2 Curve shape: extrapolation controls magnitude, not all existence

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

The basin is roughly an order of magnitude deeper out of span: 0–0.55% at 8k versus 3.93–8.76% at 16k. Its *magnitude* is therefore predominantly a length-extrapolation effect. Its *existence* is more nuanced. Dense has no reliable in-span interior optimum: full attention minimizes all five FineWeb and PG19 seeds and four of five arXiv seeds. Mixed has a small but seed-stable in-span optimum: k=31 minimizes all five seeds on arXiv and PG19, with gains of 0.55% and 0.18%; FineWeb also has an interior best point and a 0.27% gain. It is incorrect to call the entire in-span result a null.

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

**Figure 1 (new primary figure):** a 2×3 plot for arXiv, FineWeb, and PG19. The top row shows the five-seed 8k ladders and the bottom row the five-seed 16k ladders. The x-axis is retained block fraction, with absolute attended-token capacity labeled secondarily; the y-axis is perplexity normalized to each arm’s full-attention point. Each panel includes across-seed SD bars. A difference strip shows Mixed-minus-Dense crossing zero in both rows. Annotations report seed-level argmins, making Dense’s in-span edge optimum, Mixed’s small in-span interior optimum, and the deeper 16k basins visible without conflating them.

![fig10_ucurve_seeded](../paper/figures/fig10_ucurve_seeded.png)


A secondary observation is variance reduction. On FineWeb at 16k full budget, the across-seed SD is 0.255 for Dense, 0.042 for Mixed, and 0.021 for M→D20, approximately 6× and 12× smaller than Dense. The same ordering is visible elsewhere but is not universal enough to claim a general variance theorem.

### 5.3 Cross-scale replication and disagreement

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

### 5.4 Cost–quality frontier: budget fixes speed, training fixes quality

The efficiency comparison has a useful null result. At every matched context and deployment budget, the three training arms execute the same model shape and sparse kernel. The largest observed across-arm throughput spread is 0.499%, at 16k and top-k 64: Dense processes 45,302.588 tokens/s, Mixed 45,486.302, and M→D20 45,528.568. We treat these as equivalent throughput.

**Table 8: Mean throughput over the three 3B arms. Parentheses give speedup over full attention at the same context.**

| Context | Full | Approximately half | Quarter | Eighth | Tightest |
|---|---:|---:|---:|---:|---:|
| 8k | 47,868 | k31: 49,812 (1.04×) | k16: 52,356 (1.09×) | k8: 54,128 (1.13×) | k4: 55,026 (1.15×) |
| 16k | 42,444 | k64: 45,439 (1.07×) | k32: 50,409 (1.19×) | k16: 53,359 (1.26×) | k8: 55,061 (1.30×) |
| 30k | 34,883 | k120: 39,185 (1.12×) | k60: 46,407 (1.33×) | k30: 51,278 (1.47×) | k15: 54,241 (1.55×) |

The practical conclusion is two-sided. First, quality differences at matched k are iso-throughput and approximately iso-memory, so sparse exposure can move the cost–quality frontier without changing the inference engine. Second, attention is not the dominant 3B/8k cost: the maximum available speedup is only 1.15×. The absolute prize becomes larger with context, reaching 1.55× at 30k.

One way to quantify the value of training is the perplexity paid per percentage point of throughput gained, measured against each arm’s own full-attention baseline. At 8k on arXiv and k=16, Dense pays 1.06% perplexity per 1% speed while Mixed pays 0.21%, a 5.0× better exchange rate. At PG19 and k=16 the rates are 0.31 and 0.05, a 6.2× difference. At FineWeb and k=16, Mixed’s exchange rate is slightly negative (−0.01). Across representative in-span cells, sparse exposure makes speed approximately 3–6× cheaper in perplexity terms. This ratio should not be confused with a 3–6× speedup; the speedup itself remains bounded by Table 8.

The broader 3B selector grid supports the same matched-budget direction in span: across 42 sparsified 8k selector–corpus cells, Mixed beats Dense in 38, with median delta −3.3% and best cell −19.8%. At 30k, after restoring previously omitted PG19 cells, Mixed wins 17/30 cells, with median −0.42% and best −17.84%. These context rows must not be combined: their corpus coverage, selector sets, and budget grids differ.

**Figure 7 (existing registry):** throughput versus realized density at 8k, 16k, and 30k using the clean serial measurements. The three arm curves should overlap; annotations should state the 0.499% maximum spread and the context-dependent speedup ceilings. This is a deliberate null result and must not be captioned with the discarded contended measurements.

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


**Figure 11 (existing registry):** cost–quality points at matched 3B budgets. Points should be separated by context, with full-attention Dense marked as a reference and the 30k panel explicitly labeled “out-of-span rescue regime.” No strict-Pareto total is reported here because an earlier total was computed after accidentally dropping all PG19 30k cells and is therefore an undercount.

![fig11_cost_quality](../paper/figures/fig11_cost_quality.png)


### 5.5 The 30k regime: rescue, edge minima, and an annealing failure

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

**Figure 2 (existing registry):** PG19 perplexity against deployment budget at 8k, 16k, and 30k, emphasizing that the 30k full-attention baseline collapses. The caption must state the window count used for PG19. The primary digest’s Section 2 values use 24 windows; older figures sometimes used 12.

![fig2_context_scaling](../paper/figures/fig2_context_scaling.png)


**Figure 3 (existing registry):** position-binned 30k FineWeb perplexity under full attention for all three arms. The final bins should make the extrapolation pathology visible rather than compressing the y-axis to highlight early positions.

![fig3_position_decay](../paper/figures/fig3_position_decay.png)


**Figure 10 (existing registry):** the 365M seed-43 random-mask U-curves on arXiv and PG19, with Dense and Mixed normalized to their own full-attention baselines. Label this as a single-seed descriptive control, distinct from the five-seed 16k result.

![fig10b_g2_365m_ucurve](../paper/figures/fig10b_g2_365m_ucurve.png)


### 5.6 Anneal direction: robustness follows the majority regime at 1.2B

The six-arm 1.2B comparison asks whether the last phase of training determines deployment behavior. At sparsified budgets, M→D10 and M→D20 retain most of Mixed’s robustness, whereas D→M10 and D→M20 recover only part of it. Define recovery as `(Dense − arm)/(Dense − Mixed)`, where one equals Mixed and zero equals Dense. Across non-degenerate budgets, M→D recovers 0.56–0.96 of the gap and lies between 0.87 and 0.94 at seven of nine budgets. D→M recovers 0.03–0.61 and never reaches the corresponding M→D level.

For example, at 1.2B/8k on arXiv and top-k 4, perplexities are 48.016 for Dense, 27.399 for Mixed, 29.155 for M→D10, 29.439 for M→D20, 39.801 for D→M10, and 36.946 for D→M20. FineWeb gives 22.451, 16.616, 17.267, 17.288, 19.810, and 19.022. PG19 gives 59.445, 42.196, 42.682, 42.921, 50.629, and 47.419. A terminal sparse phase helps a mostly dense model, and 20% helps more than 10%, but neither catches a model exposed to sparsity for most of training.

This asymmetry is conditional. D→M10 and D→M20 each have one training seed and exist only at 1.2B. The M→D arms have n=2. Moreover, M→D damage is concentrated in far-out-of-span full-attention deployment; in span and under sparse deployment the annealed arms often sit close to Mixed. We therefore state: *at 1.2B in this single-seed reverse-anneal control, deployment robustness tracks the majority training regime more strongly than the final phase.* We do not elevate this to a scale-general law.

Anneal length itself has no consistent cross-scale dose response. On fully conditioned random-mask cells, M→D20 versus M→D10 is nearly neutral at 1.2B (33/57 wins, median +0.18%) and mildly favors the shorter anneal at 365M (11/30 wins for M→D20, median −0.75%). The sign differs by scale and the magnitudes are small. The paper makes no universal claim that 20% is better than 10%.

### 5.7 Fixed versus resampled masks: directional mechanism evidence

Fixed and Resampled are intended to separate sparse exposure from graph variation. Across 62 fully conditioned, seed-clean evaluation cells at 365M and 1.2B, Resampled has lower perplexity in 58, with median improvement 1.42%. The advantage generally grows as deployment tightens. For 365M train-8k models evaluated at 8k, the median advantage is 1.35% at full attention, 1.02% at k=31, 2.21% at k=16, 5.12% at k=8, and 7.90% at k=4. At 1.2B train-30k evaluated at 30k, the corresponding sequence is 0.43%, 0.77%, 1.94%, 4.35%, and 8.80%.

These 62 cells are not 62 independent experiments. Each stratum reuses the same checkpoint pair, and every clean Fixed/Resampled arm has one training seed. No valid training-seed p-value exists. The result licenses a directional statement—per-step resampling consistently improves tight-budget robustness under matched nominal sparse exposure—not “statistically significant mechanism identification.” A config-verified 1.2B comparison also places the static-mask model between Dense and Resampled on all three reported corpora, but it remains single-seed.

The control suggests that seeing more attention graphs matters beyond seeing fewer edges. One plausible account is that resampling discourages dependence on any particular communication route and distributes predictive information across alternative paths. This remains a hypothesis: the study does not directly measure path redundancy or information routing.

### 5.8 Retrieval: positive multi-key and passkey results, plus null tasks

Perplexity gains need not imply retrieval gains. At 3B, two task constructions point in the same direction, although they use the same checkpoints and are not independent training replications.

For RULER multi-key at 8k and top-k 32, exact match is 0.100 for Dense, 0.268 for Mixed, and 0.280 for M→D20; needle-removed floors are 0.000. Token accuracy is 0.681, 0.842, and 0.839, against floors 0.419, 0.429, and 0.432. Across all nine context–budget cells in the corrected table, Mixed exceeds Dense in exact match. At 16k/top-k 64, exact match is 0.064, 0.228, and 0.248. At 30k/top-k 120 it falls to 0.000, 0.008, and 0.008. Retrieval degrades sharply at 30k and is not monotone in budget there: Mixed exact match is 0.032, 0.032, and 0.008 at k=30, 60, and 120.

Passkey shows a related gap. At 30k/top-k 60, mean exact match over five depths is 0.004 for Dense, 0.172 for Mixed, and 0.144 for M→D20. Under full attention at 30k all three means are 0.000. At 8k/full attention, averaging the five reported depths gives 0.390, 0.982, and 0.922. These results show that training regime can affect retrieval even without inference sparsity, but all use one 3B training seed and one prompt format.

The nulls are equally important. RULER multi-value exact match is zero in every real 8k cell. Variable tracking is zero everywhere except one M→D20 8k/k8 cell at 0.008. Sparse exposure does not solve long-context retrieval in general.

**Figure 6 and Figure 6b (existing registry):** multi-key exact match and token accuracy against needle-removed floors at 8k, followed by separate 8k/16k/30k panels. Budgets must remain context-specific; the 30k RULER sample size is 25 per depth.

![fig6_ruler_floor](../paper/figures/fig6_ruler_floor.png)
![fig6b_ruler_context](../paper/figures/fig6b_ruler_context.png)


**Figure 9 (existing registry):** passkey exact match over needle depth at 8k, 16k, and 30k. The caption should state 100 examples per depth at 8k/16k and 50 at 30k and identify training-seed n=1.

![fig9_passkey](../paper/figures/fig9_passkey.png)


### 5.9 Held-out selectors and general capability

At 3B/8k, the sparse-trained arms transfer to selectors not identical to the training mask. The broad matched-budget count is 38/42 cells in favor of Mixed. This includes content-adaptive and structural selectors, but it is not uniform. At full attention on arXiv and FineWeb, Mixed is slightly worse than Dense in the original 8k selector table; on PG19 it is better. The transfer claim is therefore about constrained deployment, not baseline dominance.

The densified 16k result corrects a coverage imbalance in the original grid, as discussed in Section 5.3. At 30k, selector interactions are larger and less regular. Mixed wins 17/30 original-grid sparse cells, with arXiv 8/10, FineWeb 2/10, and PG19 7/10. The corpus split prevents the median from being read as a universal selector advantage.

General downstream evaluations reveal no large observed arm separation, but their evidentiary weight is low. On 3B MMLU five-shot, accuracies are 0.2533, 0.2623, and 0.2657 for Dense, Mixed, and M→D20. On ARC-Challenge zero-shot, normalized accuracies are 0.3498, 0.3660, and 0.3660. LongBench scores are mixed: on 2WikiMQA the arms score 9.595, 9.349, and 9.662; on MultiFieldQA-en, 12.638, 11.835, and 12.129; on NarrativeQA, 0.953, 1.082, and 1.000; and on Qasper, 6.209, 6.478, and 5.990. These single-seed, limited-task results support compatibility, not superiority.

## 6. Discussion

### 6.1 The central object is a crossover curve

The most informative result is not an average win count but the change in sign over budget. Sparse exposure shifts the model toward constrained attention. At 365M, that shift is costly at the loose endpoint and beneficial at the tight endpoint. This makes the result operational: deployment teams can choose a training regime based on the intended attention budget rather than ask which checkpoint is globally best.

Curve magnitude adds a second dimension. Dense’s in-span edge optimum shows that its deep 16k basin is not a generic benefit of the sparse kernel or perplexity metric. Mixed’s smaller in-span basin shows that sparse exposure changes curve shape even before extrapolation. Under extension beyond the 8k training length, every arm’s basin deepens by roughly an order of magnitude. A useful theory must explain both this amplification and the arm-dependent optimum.

### 6.2 Possible explanations

Three non-exclusive mechanisms are consistent with the observations.

First, **communication-path redundancy**: random sparse exposure may force prediction to remain possible under multiple missing-edge patterns. This would flatten degradation as k decreases. The Fixed/Resampled ordering is consistent with this account.

Second, **regularization under extension**: at 16k, suppressing some remote interactions may reduce harmful extrapolative attention. Dense’s out-of-span basin versus its in-span edge optimum supports an inference-time component specific to length extrapolation; Mixed’s small in-span basin shows that this is not the whole mechanism.

Third, **specialization tradeoff**: Mixed may allocate capacity toward robust local and alternative routes at the expense of exploiting complete attention at small scale. This explains why it can lose at full budget and win under tight budget. The fact that 3B does not pay the same loose-budget cost shows that the tradeoff depends on scale, optimization, or both.

The study cannot distinguish these mechanisms causally. Attention-edge interventions, representation analysis, and replicated controls are needed.

### 6.3 Implications for deployment

When a service will operate under a known tight sparse budget, dense-only training is not the neutral default. At all three scales, the four-block random-mask stress test shows substantially smaller arm-relative degradation after Mixed training. At 3B, matched-budget cost is independent of arm, so the quality difference is directly actionable.

However, the recommendation is conditional. At 8k the maximum speedup is 1.15×, limiting economic value. A deployment that frequently falls back to full attention may prefer Dense at 365M because Mixed loses on arXiv and PG19 at full budget. A deployment at longer context may benefit more from sparsity, but should validate that its apparent gain is not merely rescue from a pathological full-attention baseline.

M→D20 is not a safe universal compromise. It performs strongly in many in-span cells and often restores full-attention quality, but it fails badly at 30k. Annealing policy should be selected for the target context and budget, not assumed to interpolate smoothly between Dense and Mixed.

### 6.4 What is novel and what is not

The broad intuition that training under a perturbation improves robustness to that perturbation is unsurprising. The contribution is the empirical structure around that intuition: a five-seed crossover repeated in span and out of span, a within-tier separation between basin existence and magnitude, an arm-dependent optimum, scale-dependent loose-budget behavior, and a measured iso-throughput exchange rate. These are sharper claims than generic robustness and can be falsified by new scales, architectures, and graph distributions.

For TMLR, careful characterization and boundary conditions are a reasonable contribution. For a novelty-weighted conference, the current study would need a predictive model of crossover location, replicated mechanism controls, and evidence beyond one architecture family.

## 7. Limitations and Research Integrity

**Replication is tier-specific.** Only the 365M principal comparison has n=5. The 1.2B M→D arms have n=2, 3B has n=1, and Fixed/Resampled and D→M controls have n=1. Evaluation cells sharing a checkpoint are not independent experiments.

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

**Marginal per-cell familywise significance is unavailable, but the interaction is significant.** Each context has 15 exact marginal tests; Bonferroni requires p<.0033 while the permutation floor is .0079, so no marginal cell can survive. Tested as the interaction the paper actually claims, one difference-in-differences per corpus, all six corpus-by-span cells survive at p=.0079 against alpha=.00833. The residual caveats are that .0079 is the floor itself, certifying perfect separation at n=5 rather than a small p-value, and that under the conservative unified family of six tests the threshold is .00833, which p=.007937 clears by only about 4.8%.

**Architecture and training metadata have been recovered from the primary configuration files and training-log headers** (`TRAINING_CONFIG_VERIFIED.md`). Two items remain open: the exact tokenizer revision hash, which the configs do not pin, and the 1.2B tier token budget. Recovering these records also corrected a factual error: the 3B token budget is 49.15B, not the 60B previously stated, which had been read off a checkpoint directory name.

**The raw result store is not archival.** `eval/results/` is gitignored and raw TSVs live on cluster scratch. The paper’s evidence memos and scripts are insufficient substitutes for an immutable public artifact. Release should include the 90 TSVs from the seeded 8k and 16k campaigns, densified 3B ladders, retrieval real/floor files, efficiency files, manifests, and hashes.

**30k is a pathological-baseline regime.** For the 3B selector ladder, all minima are at the k=15 boundary, and full-attention perplexity explodes late in the sequence. We cannot call those minima interior or generalize the resulting large relative improvements to in-span deployment.

**The loose-budget sign is not universal.** At 365M, Mixed is worse at the in-span full endpoint on all three corpora and worse on arXiv and PG19 at the 16k full endpoint, while it wins at the 3B full endpoint. These are descriptive/raw-test statements, not multiplicity-corrected discoveries. Any blanket “Mixed beats Dense” statement would be false.

**M→D20 has a material failure.** At 30k it beats Dense in only 3/15 densified cells, including FineWeb full-attention perplexity near 33.79 versus 26.86. This limits claims that a terminal dense phase preserves sparse robustness.

**Retrieval is narrow.** Passkey and RULER use the same single-seed 3B checkpoints. Multi-key is positive, but multi-value and variable-tracking are null. Prompt and metric generalization are unknown.

**Measurement families cannot always be pooled.** The 365M seed-43 30k random-mask control and the 3B 30k selector ladder use different operators and sampling designs. Legacy small-scale compiled selector sections also drop context and corpus in some keys. We use only conditioned contrasts.

**Data corrections changed earlier conclusions.** The 30k selector count originally omitted all PG19 cells; the original 16k “weakest stratum” claim reflected FineWeb-only coverage; a RULER compiler wrote floor controls into the real-data section; and contended throughput once implied a false arm speed difference. Each issue has been corrected with primary-data checks. These events motivate releasing raw, machine-readable provenance rather than relying on a prose digest.

**The extrapolation mechanism is unresolved.** The strongest remaining experiment is evaluation-only: sweep the same 8k-trained checkpoints at 12k, 16k, 24k, and 32k and locate the optimum. A fixed absolute attended-token optimum would suggest a learned span; an optimum that scales with evaluation length would implicate extrapolation ratio. Either result would distinguish mechanisms without new training.

## 8. Conclusion

Sparse-attention exposure changes the budget–quality curve rather than uniformly improving a model. At 365M, five seeds show the same crossover in span and out of span: Mixed is worse at loose budget and better at tight budget across all three corpora. No individual cell can survive 15-test Bonferroni correction at this sample size, so the evidence is the repeated sign structure and seed-stable optima. The within-tier control separates curve shape from extrapolation: Dense has no reliable in-span interior optimum, Mixed has a small one, and all arms develop 3.93–8.76% basins at 16k. Extrapolation therefore controls basin magnitude, while the crossover belongs to the training scheme. Tight-budget robustness recurs at 1.2B and 3B, but full-budget quality is scale-dependent. At 3B, budget determines throughput, with a speedup ceiling from 1.15× at 8k to 1.55× at 30k; 30k edge minima and M→D20’s failure prevent a universal efficiency claim.

## References

Every arXiv identifier below was verified by fetching the corresponding arXiv abstract page and confirming the title matches; none is reconstructed from memory. Entries 7 and 9 predate arXiv posting for their venues and are cited by journal and proceedings record. Author lists are given in short form and should be expanded for the camera-ready version.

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

## Appendix A. Figure and evidence registry

The existing figure renderer contains 12 panels: robustness at 8k (Figure 1 in the old registry), context scaling, position decay, selector transfer, a seed forest plot, two RULER panels, serial efficiency, sampling stability, passkey, the 365M seed-43 30k curve, and the cost–quality frontier. This draft replaces the old headline with a matched five-seed 8k/16k crossover-and-shape figure; final numbering must be regenerated consistently rather than patched around the old registry.

- **Old fig1, robustness at 8k:** supporting random-mask/selector evidence.
- **fig2, context scaling:** 8k/16k/30k PG19 budget curves.
- **fig3, position decay:** late-position 30k FineWeb collapse.
- **fig4, selector transfer:** held-out structured selectors, with contexts separated.
- **fig5, seed forest:** legacy 365M effects; should be replaced or relabeled if it uses the old paired-sign analysis rather than the new unpaired permutation design.
- **fig6/fig6b:** corrected RULER real-versus-floor and context panels.
- **fig7:** clean serial efficiency null, sourced only from Section 10.
- **fig8:** 30k PG19 sampling stability; n=12 versus n=24 shifts range from −1.6% to +2.4%.
- **fig9:** passkey depth sweep.
- **fig10:** single-seed 365M 30k random-mask control.
- **fig11:** cost–quality frontier.

## Appendix B. Reproducibility checklist

1. Pin the tokenizer revision hash and the 1.2B token budget; all other architecture, optimizer, schedule, data-mixture and batch metadata are recorded in `TRAINING_CONFIG_VERIFIED.md`.
2. Archive raw TSVs for both 45-job seeded ladders and the 18-job densified 3B campaign; all three had zero failures.
3. Archive the exact analysis scripts and environment lockfile.
4. Record every checkpoint path, training seed, evaluation seed, corpus file hash, window count, selector, k, block size, and compile flag.
5. Keep 8k, 16k, and 30k summaries separate.
6. Keep real RULER rows separate from needle-removed controls.
7. Exclude `_NAN_` checkpoints and document the two-seed-token naming convention.
8. Recompute all table values directly from released machine-readable data, with the corrections memo as a regression test.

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
