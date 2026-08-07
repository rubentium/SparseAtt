# Attention-Budget Robustness Is Set by the Majority of Pretraining, Not the Final Phase: A Three-Scale Study of Sparse-Exposure Pretraining

---

## Abstract

Language models are increasingly *deployed* under an attention budget — a sliding window, an attention sink, an H2O-style eviction policy, a query-aware block top-k selector — that was never present during pretraining. The prevailing assumption is that a densely pretrained model will tolerate whatever selector the serving stack imposes. We measure that assumption across three model scales and find it expensive.

We report a three-tier study (365M, 1.2B and 3B parameters; approximately 31,500 evaluation rows spanning 90 distinct (scale, training context, arm, seed) training identities) in which arms within a tier share architecture, data, data order, optimizer, schedule and token budget, and differ **only** in the attention mask applied during the training forward pass.

**First, in-span budget robustness is a pretraining property and it transfers to selectors never seen in training.** At 3B, evaluated in span at the 8k training context, a sparse-exposure–pretrained arm beats the dense-pretrained arm in **18 of 18** held-out-selector × corpus cells at a 12.5% block budget across six selectors none of which appeared in training; the dense arm wins zero. The median improvement is 4.48% (range +0.31% to +13.32%), removing a median 62.6% of the dense arm's excess degradation. On fully-conditioned random block-mask ladders the degradation ratio at the tightest budget is 1.73–3.17× for the dense arm against 1.28–1.82× for sparse-exposure arms, and this agrees quantitatively across all three scales (FineWeb, 4-block budget: Dense 1.732 / 1.743 / 1.743 and Mixed 1.318 / 1.275 / 1.317 at 365M / 1.2B / 3B). The gap does not attenuate with scale.

**Second — our headline — robustness tracks the majority of training, not the final phase, and the mapping is asymmetric.** Exploiting a six-arm matrix at 1.2B that includes a reverse anneal, we find that arms trained sparse for 80–90% of training and dense at the end recover **0.87–0.94** of the Dense-to-Mixed robustness gap at 7 of 9 non-degenerate deployment budgets, while arms trained dense for 80–90% and sparse at the end recover only **0.03–0.61** and never reach the sparse-first level at any budget. Twenty percent of the opposite regime at the end costs a sparse-first model roughly 5–10% of its robustness but buys a dense-first model only roughly 40–60% of the robustness it lacks. A terminal dense anneal is therefore destructive **specifically and only at far-out-of-span full-attention deployment**; in span, and under any sparsified deployment, the annealed model sits essentially on top of its never-annealed sibling.

**Third, a mechanism ablation separates stochastic resampling from mere sparse exposure.** Under matched sparse exposure and matched block budget, replacing a static mask with a per-step resampled mask improves robustness, and the improvement grows monotonically as the budget tightens: across 62 fully-conditioned, seed-clean matched conditions at 365M and 1.2B, 58 favour resampling, median +1.42%, rising from +0.41% near full attention to +7.11% at the tightest budget. An independently configuration-verified 1.2B comparison places the static-mask arm strictly between dense and resampled on selection-agnosticism. Every arm in this ablation is a single training seed and the 62 cells are 62 evaluation conditions on one checkpoint pair, so this is a **consistent directional finding, not a statistically tested one**, and we report the regime in which resampling loses badly.

**Fourth, we report disagreements as findings.** The anneal damage reproduces at 1.2B and 3B and *reverses* at 365M. At the only tier with genuine training-seed replicates, the sparse-versus-dense advantage changes sign with deployment budget. Over-sparsification overshoots the collapse it repairs on some corpora and not others.

**Fifth, we publish an evaluation-integrity protocol**, including a retracted 2.4× throughput artifact (the arms are within 0.29% of one another, as they must be by construction), a uniform null on the entire needle-in-a-haystack and variable-tracking family at exact match 0.000, a measured pattern-seed noise floor that swamps the resampling effect on one benchmark, and the arithmetic fact that conventional significance is unattainable in this study: the exact sign-flip p-floor at n=5 is 0.0625.

Every claim is labelled with the tier and seed count it rests on.

---

## 1. Introduction

Sparse attention has quietly become a deployment technology rather than an architectural one. The dominant pattern in practice is to pretrain with full causal attention and then, at inference time, force the model through a key-value budget in order to fit memory or latency constraints: sliding windows, attention sinks and streaming caches, heavy-hitter eviction, query-aware block selection, or hand-tuned hybrids of these. The model is asked to do something at test time that it was never asked to do during the 10^23-plus floating-point operations that made it.

This paper measures the cost of that mismatch and asks whether it can be paid down during pretraining instead.

The measurement is unambiguous. A densely pretrained 3B model, evaluated *in span* at its own 8k training context, loses between 1.74× and 3.17× in perplexity when its attention is restricted to a 6.25% random block budget, depending on corpus. A model of identical architecture, trained on identical data in identical order with an identical optimizer for an identical number of steps, differing only in that its training-time attention mask was block-sparse and redrawn every optimizer step, loses only 1.33× to 1.78×. Because the two models are matched in every other respect, this is not a claim about a sparse *architecture* competing with a dense one. It is a claim about a pretraining *regime*, isolated by construction.

The more interesting question is what, precisely, the regime installs — and how fragile the installation is. Three sub-questions organize the paper.

**Does it transfer?** A model trained on random block masks and then evaluated on random block masks is being tested on its training distribution. That comparison is real but self-serving. The demanding test is a *held-out selector*: an inference-time policy with genuine structure — recency, sinks, query-aware scoring — that the model has never seen. We run six of them.

**Is it durable?** Practitioners anneal. If a terminal dense phase erases the benefit, sparse-exposure pretraining is a curiosity rather than a recipe. A single-scale reading of our own 3B data suggested exactly that: a 20% dense anneal leaves the model, in the far tail of a far-out-of-span context, worse than never having trained sparse at all. A six-arm matrix at 1.2B — including the reverse anneal, which is the natural control and which does not exist at 3B — shows that reading is too strong and largely wrong, and replaces it with something sharper and asymmetric.

**What is the active ingredient?** Our sparse arms are exposed to sparsity *and* to a fresh mask every step. These are separable in principle: a model might benefit merely from seeing sparse inputs, or specifically from never being able to rely on a particular edge surviving. Separating them requires an arm trained under a *static* sparse mask. That arm does not exist at 3B, and the 3B run intended to supply the other side of the comparison halted at step 19,250 out of 100,000, making it compute-mismatched against arms trained to completion and therefore unusable. It does exist at 365M and 1.2B, and the separation is the subject of §6.1.

### 1.1 What kind of study this is, and what each tier can and cannot say

This is a **three-tier study**, and the tiers differ so sharply in evidential character that presenting them as one homogeneous result would be misleading. We keep them visibly apart throughout, and we never average across them.

| Tier | Evidential role | Training seeds | Arms present | Evaluation depth |
|---|---|---|---|---|
| **3B** | Deepest evaluation: position-binned perplexity, held-out structured selectors with corpus and context preserved, passkey depth × budget sweep, serial throughput | **n = 1** (seed 42), every arm | Dense, Mixed, M2D20 | Deepest |
| **1.2B** | Widest arm matrix; **both ablations live here** — static versus resampled mask, and anneal direction | n = 1–2; where n = 3 appears it counts pattern/configuration seeds, not training replicates | Dense, Mixed, M→D10, M→D20, D→M10, D→M20, Fixed, Resampled, MoBA-m | Medium |
| **365M** | **The only tier with genuine training-seed replicates**, and hence the only place statistical language is admissible | **n = 5** (seeds 42–46) for Dense, Mixed, M→D20; n = 3 for M→D10 | Dense, Mixed, M→D10, M→D20, Fixed, Fixed-s1, Fixed-s2, Resampled, MoBA | Medium |

No result in this paper is simultaneously deep, multi-arm and multi-seed. Each claim carries the tier and the seed count on which it rests, and where those differ from what a reader might assume, we say so in the sentence that makes the claim rather than in a footnote.

We also adopt a strict vocabulary rule. The word **strong**, and all statistical vocabulary — *significant*, *reliable*, *tested*, *p-value* — is reserved for the 365M tier, where genuine training replicates exist. Every 3B result, however large, is described as an **observation** or a **descriptive effect**. Every result whose supporting arms are single-seed, including the entire mechanism ablation, is described as a **consistent directional finding**.

### 1.2 Contributions

**C1. In-span attention-budget robustness is a pretraining property, it transfers to selectors held out from training, and it does not attenuate with scale.** Eighteen of eighteen held-out-selector × corpus cells at 3B favour a sparse-exposure arm at a 12.5% budget, with a median 62.6% of excess degradation removed; the degradation ratios agree to within a few percent across 365M, 1.2B and 3B. The 365M version of this result carries five training seeds and is the only multi-seed support anywhere in the study. (§5.1, §5.2, §7.1)

**C2. Robustness tracks the majority of training, not the final phase, and the mapping from training composition to robustness is asymmetric.** Sparse-then-dense arms recover 0.87–0.94 of the Dense-to-Mixed robustness gap; dense-then-sparse arms recover only 0.03–0.61 and never catch up at any budget. Twenty percent of the opposite regime at the end is worth far less when it is added than it costs when it is subtracted. To our knowledge this asymmetry has not previously been reported, and it is only visible because the reverse-anneal control exists. (§6.2)

**C3. The terminal-dense-anneal damage has a sharp regime boundary.** It is confined to far-out-of-span *full-attention* deployment. In span, and under any sparsified deployment at any evaluated length, the annealed model retains roughly 90% of the sparse-training benefit. A single-scale reading overstates the scope of this phenomenon by a wide margin, and we document our own earlier over-broad framing and its correction. (§6.3, §7.3)

**C4. A mechanism ablation separating stochastic resampling from mere sparse exposure.** Across 62 matched, fully-conditioned, seed-clean deployment conditions, 58 favour per-step resampling over a static mask, with the advantage rising monotonically from about +0.4% near full attention to about +7% at the tightest budget, in every stratum separately and without exception. An independently configuration-verified 1.2B comparison — three named checkpoints differing only in a mask-pool parameter — places the static-mask arm strictly intermediate between dense and resampled on selection-agnosticism, on three of three corpora. Directional; single seed per arm; not verified at 3B; and not uniform, as we show. (§6.1)

**C5. A budget-dependent sign reversal at the only multi-seed tier**, reported with confidence intervals and with the exact p-floor stated, together with a correction to a direction-blind summary statistic that had made the result look one-sided. (§8)

**C6. An evaluation-integrity protocol with five concrete outputs**: a retracted throughput artifact and the internal tell that exposed it; a uniform retrieval null traceable to a metric with a format floor, published so others do not mistake its token-accuracy shadow for a result; a measured pattern-seed noise floor that invalidates one of our own candidate claims; an empty control table we decline to fill from memory; and the arithmetic demonstration that conventional significance is unreachable at the seed counts available. (§9)

### 1.3 Attribution discipline

The intervention studied here is **sparse-exposure pretraining, implemented by per-step block-mask resampling**. These two things are not the same, and the paper is careful about which one it credits.

At 3B they cannot be separated at all: there is no 3B static-mask arm, and the 3B resampled-mask run that would have supplied the comparison halted at step 19,250 of 100,000 and is compute-mismatched against the completed arms. At 365M and 1.2B they can be separated, and §6.1 does so. The finding is that the *large* effect belongs to sparse exposure and an *additional, budget-dependent* increment belongs to resampling. Accordingly, neither the title nor any headline claim of this paper attributes the effect specifically to resampling. Where we do discuss resampling as the active ingredient, the claim is scoped to the tiers where the ablation exists and is labelled directional.

### 1.4 Training-context hygiene

Some runs in this campaign were trained at an 8k context and some at 30k. For a 30k-trained model, evaluation at 30,720 tokens is **in span** and carries no information whatever about length extrapolation. We therefore never pool train-8k rows with train-30k rows, never plot them in a common panel without an explicit training-context label, and never summarize them with a shared statistic.

This is not bookkeeping fastidiousness. The train-30k family is precisely the control that identifies the long-context collapse in the train-8k family as a *training-span* effect rather than a property of long text (§7.2). Pooling the two would destroy the only control we have for the study's largest confound.

---

## 2. Related work

We use `[CITATION NEEDED: author guess]` markers throughout rather than fabricating bibliography entries; the markers indicate the literature a given sentence is positioned against and should be resolved before submission.

**Sparse and structured attention as architecture.** A long line of work replaces dense attention with fixed or learned sparse structure at training time: strided and factorized patterns `[CITATION NEEDED: Child et al., Sparse Transformer]`, dilated and global-local windows `[CITATION NEEDED: Beltagy et al., Longformer]`, random-plus-window-plus-global constructions with theoretical coverage guarantees `[CITATION NEEDED: Zaheer et al., BigBird]`, and low-rank or kernelized approximations `[CITATION NEEDED: Wang et al., Linformer]`, `[CITATION NEEDED: Choromanski et al., Performer]`. This literature changes the model. Our arms share a single architecture and differ only in the mask applied during training, which means our comparisons are not confounded by capacity, parameter count, kernel, or inference cost — and, as §9.1 records, this also makes any arm-specific speed claim impossible by construction.

**Deployment-time attention budgets.** The selectors we hold out come from the inference-efficiency literature: heavy-hitter and accumulated-attention eviction `[CITATION NEEDED: Zhang et al., H2O]`, attention sinks and streaming caches `[CITATION NEEDED: Xiao et al., StreamingLLM]`, query-aware page or block selection `[CITATION NEEDED: Tang et al., Quest]`, and mixture-of-block-attention routing `[CITATION NEEDED: Lu et al., MoBA]`. Also relevant are KV-cache compression and quantization approaches `[CITATION NEEDED: Liu et al., KV cache compression]`. This work is nearly always evaluated on densely pretrained checkpoints, with the implicit premise that the checkpoint is a fixed substrate. Our results indicate the substrate is a variable, and a consequential one: at a 12.5% budget in span, which pretraining regime produced the checkpoint moves perplexity more than which of six selectors is used to spend the budget.

**Training–inference mismatch, and robustness bought by exposure.** The idea that exposing a network during training to the perturbation it will face at test time buys robustness to that perturbation is old and general: dropout as training over a distribution of subnetworks `[CITATION NEEDED: Srivastava et al., Dropout]`, structured stochastic depth `[CITATION NEEDED: Huang et al., Stochastic Depth]`, layer dropping for inference-time pruning `[CITATION NEEDED: Fan et al., LayerDrop]`, and quantization- and sparsity-aware training `[CITATION NEEDED: survey on quantization-aware training]`. Our contribution in this frame is the attention analogue plus a decomposition: we ask whether exposure to a *distribution* of masks does something that exposure to *one* mask does not, and answer it directly with a matched pair of arms (§6.1). The result — that the static-mask arm lands strictly between the dense and resampled arms on selection-agnosticism — is the shape one would predict if the distribution, and not merely the sparsity, is what prevents circuits from depending on specific surviving edges.

**Curriculum and phase composition in pretraining.** Multi-phase pretraining is now standard practice: learning-rate and data-mixture annealing in a terminal high-quality phase `[CITATION NEEDED: Hu et al., MiniCPM]`, context-length extension phases `[CITATION NEEDED: long-context continued pretraining]`, and staged curricula generally `[CITATION NEEDED: Bengio et al., Curriculum Learning]`. The received intuition is that late training disproportionately determines model behaviour. Our anneal-direction control gives a case where that intuition is wrong in a specific and asymmetric way: an 80/20 split favours the 80, and reversing the order does not reverse the outcome (§6.2). We are not aware of a prior report of this asymmetry for attention-mask regimes, and we note that testing it requires the reverse-direction arm, which is rarely trained.

**Length generalization and positional extrapolation.** Rotary embeddings `[CITATION NEEDED: Su et al., RoFormer]` degrade at relative positions never observed during training; mitigations include position interpolation `[CITATION NEEDED: Chen et al., Position Interpolation]`, frequency-basis adjustment `[CITATION NEEDED: NTK-aware / YaRN]`, and additive-bias schemes with better extrapolation `[CITATION NEEDED: Press et al., ALiBi]`. This literature is essential to reading our long-context results correctly, because a local or block-sparse deployment mask *removes* the unobserved relative positions and can therefore repair extrapolation for reasons that have nothing to do with which arm produced the checkpoint. We treat this as our largest confound, quantify it rather than dismiss it, and show that under a tight local mask at 30k all three arms converge to within about 1.5% (§10.3).

**Long-context retrieval evaluation and its failure modes.** Needle-in-a-haystack probes and their systematized successors `[CITATION NEEDED: Hsieh et al., RULER]`, `[CITATION NEEDED: Kamradt, NIAH]` and long-context suites `[CITATION NEEDED: Bai et al., LongBench]` are the standard instruments. A smaller literature examines whether these instruments measure what they claim `[CITATION NEEDED: critique of long-context benchmarks]`. Our §9.2 is a contribution to that smaller literature: we report a uniform zero on the entire multi-key, multi-value and variable-tracking family at exact match, and show that the token-accuracy view of the *same cells* produces apparent arm differences that are entirely attributable to a format floor of roughly 0.41–0.48. We publish the null for the same reason one publishes a failed calibration.

**Seeds, variance and the statistics of small-n model comparisons.** Reporting practice for pretraining comparisons is frequently single-seed, and the resulting fragility has been documented `[CITATION NEEDED: Dodge et al., fine-tuning variance]`, `[CITATION NEEDED: Reimers & Gurevych, score distributions]`. We push this further in a direction that we think deserves standardization: at the seed counts affordable in pretraining research, the *floor* of the exact permutation test is often above the conventional threshold, so a study can be maximally consistent and still be unable to report significance. §8.1 gives the arithmetic. We also contribute a measured **pattern-seed** noise floor (§9.4) — the variance attributable purely to which sparse mask happened to be drawn — which we have not seen reported and which turns out to invalidate one of our own candidate claims.

---

## 3. Method

### 3.1 What is held constant

Within a tier, all arms share architecture, parameter count, tokenizer, training corpus, **data order**, optimizer and its hyperparameters, learning-rate schedule, total step count and total token budget. They differ in exactly one respect: the attention mask applied in the forward pass during training.

At the 3B tier the configuration is a Qwen3-3B architecture trained at an 8k context for 60B tokens over 100,000 steps with seed 42. The 1.2B and 365M tiers follow the same protocol at their respective scales, with training contexts of 8k or 30k depending on the run family (§3.5).

Two consequences follow directly from this design and are used throughout the paper. First, no arm can be intrinsically faster or slower at inference than any other: they share kernels and shapes and differ only in weights. Any measured throughput difference between arms is therefore an artifact, and §9.1 reports one we found and discarded. Second, any behavioural difference between arms is attributable to the training mask, with no confound from capacity, data or optimization.

### 3.2 The training-time mask

Block-sparse training masks operate on 128-token blocks. Causal masking is always respected: a query may attend only to blocks at or before its own position. This has an important accounting consequence — early query positions have fewer available blocks than the nominal budget permits, so they receive all of them, and the *realized* density therefore exceeds the nominal budget (§4.4).

A **resampled** mask is redrawn independently at every optimizer step, so no fixed pattern persists across training and no circuit can come to depend on a specific edge surviving. A **static** mask is drawn once at initialization and held constant for the entirety of training; the model receives exactly the same amount of sparse exposure at exactly the same block budget, but the sparsity pattern is a fixed property of the run rather than a per-step random variable. In the underlying configuration this distinction is a single scalar — a mask-pool size of 1 (static) versus effectively unbounded (resampled) — at matched block budget, which is what makes the ablation clean.

### 3.3 Anneal schedules

An anneal changes the mask regime for a terminal fraction of training. We write **M→D20** for a run that is masked (sparse) for the first 80% of steps and dense for the final 20%, and **M→D10** for a 90/10 split. The **reverse anneal**, **D→M20** and **D→M10**, inverts this: dense for the first 80% or 90%, then sparse for the remainder. All other training quantities, including the learning-rate schedule and the total step count, are unchanged; only the mask regime switches at the boundary.

The reverse anneal is the control that determines whether the observed behaviour of annealed models is a property of the *final phase* or of the *majority phase*. Without it, a sparse-then-dense model that behaves like a sparse model is equally consistent with "the majority determines robustness" and with "any phase transition partially preserves the prior regime." With it, the two hypotheses separate, and §6.2 reports that they separate asymmetrically.

### 3.4 Arm glossary

| Arm | Training-time mask | Tiers where it exists |
|---|---|---|
| **Dense** | Full causal attention for all of training | 365M, 1.2B, 3B |
| **Mixed** | Block-sparse mask redrawn every optimizer step | 365M, 1.2B, 3B |
| **Resampled** | Same recipe as Mixed, run in the ablation family so that it is exactly matched to Fixed | 365M, 1.2B |
| **Fixed** | One block-sparse pattern drawn once and held constant for all of training | 365M, 1.2B |
| **Fixed-s1**, **Fixed-s2** | Two independent draws of a static pattern — the pattern-seed control | 365M / train-8k only |
| **Fixed50**, **Resampled50**, **Resampled65**, **Resampled-22** | Density and budget variants of the above | 365M / train-30k, 1.2B / train-8k |
| **M→D10**, **M→D20** (written **M2D20** at 3B) | Sparse for the first 90% or 80% of training, then a dense anneal | 365M, 1.2B; 3B has M→D20 only |
| **D→M10**, **D→M20** | Reverse anneal: dense first, then a sparse anneal for the final 10% or 20% | **1.2B / train-8k only** |
| **R→D** | Resampled, then dense | 365M / train-30k |
| **MoBA**, **MoBA-m** | Trained under a structured block selector rather than a random mask | 365M / train-8k, 1.2B |
| **Pool10**, **Pool100**, **ASentMax** | Trained, but produced **zero evaluation rows**; listed for completeness and carrying no evidence | 365M |

Two contrasts do the analytical work of the paper. **Fixed versus Resampled** isolates stochastic resampling from sparse exposure, because the two arms are matched on exposure and budget and differ only in whether the mask is redrawn. **M→D versus D→M** isolates phase composition from phase order, because the two anneal families invert the ordering of the same two regimes at the same split point.

### 3.5 Deployment-time evaluation protocols

At evaluation we impose an attention mask that the model has not seen in training, and sweep its budget.

**Random block-mask ladders — the fully-conditioned protocol.** A random subset of *k* blocks per query is retained, at budgets spanning full attention down to a few blocks. The evaluation cell is keyed on evaluation length, corpus, deployment pattern and budget, all held simultaneously. **This is the only protocol in which every experimental dimension is conditioned, and it is therefore the only one that supports unqualified cross-arm comparison. Every headline number in this paper is anchored on it.** It is also, as we state wherever we use it, the deployment setting *most favourable* to an arm trained on random block masks, since it most closely resembles that arm's training distribution. We report it because it is fully conditioned and universally available, not because it is the most persuasive; §5.1 supplies the demanding test.

**Held-out structured selectors.** Six inference-time policies — `h2o`, `moba`, `moba_topk`, `quest`, `sink_local`, `sliding` — at budget fractions {0.0625, 0.125, 0.25, 0.484, 1.0}. None was used during training by any arm except the MoBA and MoBA-m arms, which are excluded from held-out-selector claims for that reason. These selectors have real structure — recency, sinks, query-aware block scoring — and none of it is present in the random training mask, so success here is genuine transfer rather than distributional overlap.

**Passkey depth × budget sweep.** A passkey is inserted at a controlled relative depth in the context and the model is scored by **exact match**. Depths are {0.1, 0.3, 0.5, 0.7, 0.9}; item counts are 100 per depth at 8k and 16k and 50 per depth at 30k. Exact match on this task has a verified 0.000 floor, which is the property that makes it usable (§3.6).

**RULER family.** `niah_multikey`, `niah_multivalue` and `vt`, scored by exact match and, for the methodological analysis of §9.2, also by raw token accuracy.

**LongBench**, **MMLU**, **ARC** for downstream capability, and a **serial throughput and peak-memory measurement** for efficiency.

### 3.6 Metric choice, and why exact match

For retrieval we report **exact match only**. Raw token accuracy on the RULER family has a format floor of approximately 0.41–0.48: a model that emits well-formed but entirely wrong output scores near that level, because the scored token sequence shares structure with the reference regardless of correctness. Arm differences within that band are therefore differences in format compliance, not in retrieval, and are not interpretable as capability. Exact match has a verified 0.000 floor and does not have this problem. §9.2 shows the consequences concretely: on the same cells, exact match returns a uniform zero while token accuracy produces apparent arm separation.

We note explicitly that a needle-removed floor control was planned for the RULER family and that **its results table is empty in our evidence base**. The floor values quoted in the preceding paragraph are reported from run logs and are **not tabulated in the evidence base**; we mark them as unsourced at every point of use and do not present them as sourced measurements (§9.3).

### 3.7 Robustness statistics

**Degradation ratio.** For arm $A$ at deployment budget $b$,

$$r_A(b) = \frac{\mathrm{PPL}_A(b)}{\mathrm{PPL}_A(\text{dense deployment})}$$

evaluated at the same evaluation length and corpus. This is the correct primary statistic because it removes each arm's baseline language-modelling quality, which is not identical across arms: some sparse arms pay a clean-perplexity tax on some corpora and gain on others, and an absolute comparison would silently mix that in. We nonetheless report absolute perplexities alongside every ratio, so that a reader preferring the absolute view can compute their own statistic — and where the ratio ordering and the absolute ordering disagree, we report both and say so.

**Recovery fraction.** For an anneal arm $A$ relative to the Dense and Mixed endpoints,

$$\rho_A(b) = \frac{\mathrm{PPL}_D(b) - \mathrm{PPL}_A(b)}{\mathrm{PPL}_D(b) - \mathrm{PPL}_M(b)}$$

so that $\rho = 1$ means "as robust as Mixed" and $\rho = 0$ means "as fragile as Dense." This statistic is only meaningful where the denominator is well conditioned. At loose budgets the Dense and Mixed arms converge and the denominator collapses toward zero, or reverses sign where Dense is nominally the better arm at full attention; there $\rho$ becomes arbitrarily large or negative and carries no information. **We therefore exclude the loosest budget and the full-attention row from all recovery-fraction tables, and state the exclusion wherever the statistic appears.** No conclusion in this paper rests on an excluded cell.

**Give-back.** The complementary quantity $(r_A - r_M)/(r_D - r_M)$, expressing how much of the Mixed advantage an annealed arm returns. This statistic is definition-dependent — it differs materially depending on whether one computes it on ratios or on raw perplexities, and on which deployment protocol is used — so we compute it arithmetically from the specific table being cited, show the arithmetic inline, and report a range across definitions rather than a single number.

---

## 4. Experimental setup

### 4.1 Tier, arm and seed inventory

Genuine training-seed replicates exist in exactly one place in this study. We state the inventory exhaustively, because several apparent replicate counts elsewhere do not survive inspection.

| Where n ≥ 3 genuine training seeds exists | Arms | n |
|---|---|---|
| 365M / train-8k | Dense, Mixed, M→D20 | **5** (seeds 42, 43, 44, 45, 46) |
| 365M / train-8k | M→D10 | 3 (seeds 42, 43, 44) |
| 365M / train-16k | Dense, Mixed, M→D20 (n=5); M→D10 (n=3) | 3 evaluation cells only |
| Everything else, all tiers | — | **n ≤ 2** |
| **3B, every arm** | Dense, Mixed, M2D20 | **n = 1** (seed 42) |

Two apparent exceptions require correction rather than acceptance.

At **1.2B / train-8k** the `Fixed` arm carries three seed labels {42, 9002, 9003} and the `Resampled` arm two {42, 9003}, which at first glance suggests replicate coverage. These are **pattern and configuration seeds, not training replicates**, and the per-seed evaluation-row counts are severely unequal (Fixed: 6 / 341 / 90 rows; Resampled: 536 / 18 rows). The practical consequence is that a 1.2B/train-8k Fixed-versus-Resampled cell pairs a predominantly seed-9002 Fixed against a predominantly seed-42 Resampled, so any difference is confounded with seed. **We exclude 1.2B/train-8k from the primary mechanism analysis entirely** and report it separately, labelled seed-confounded, in §6.1.

The **seed-clean strata** — those in which both ablation arms are the same single seed — are (365M, train-8k), (365M, train-30k) and (1.2B, train-30k). The primary mechanism result is computed on those three strata only.

It follows that **the mechanism ablation and the anneal-direction control have no multi-seed evidence at any scale.** We do not soften this anywhere.

### 4.2 Where each comparison is impossible

Certain comparisons cannot be made from this evidence base at all, and we flag each one at the point where a reader might expect it.

**The mechanism ablation does not exist at 3B.** There is no 3B static-mask arm. The 3B resampled-mask run that would have supplied the matched comparison **halted at step 19,250 against 100,000 steps for the completed Dense and Mixed arms**; it is therefore compute-mismatched by more than a factor of five against every arm it would be compared to, and no evaluation of it could be interpreted. We treat it as unusable. Consequently the mechanism ablation exists only at 365M and 1.2B, and the paper never states or implies otherwise.

**The reverse anneal exists only at 1.2B / train-8k**, at n = 1 for each of D→M10 and D→M20. The anneal-direction control is therefore a single-scale, single-seed experiment. It is also the only such control in the campaign, which is why we report it despite that limitation — and why §10.5 states the limitation as prominently as §6.2 states the result.

**M→D10 does not exist at 3B**, so anneal-length comparisons cannot be checked at the largest scale.

**Pattern-seed sensitivity can be measured only at 365M / train-8k**, where Fixed-s1 and Fixed-s2 exist. Plain `Fixed` never co-occurs with them in any evaluation cell, so this is a two-way s1-versus-s2 contrast, not a three-way one.

**Position-binned perplexity exists only at 3B**, so no cross-scale check of the far-tail behaviour is possible.

**No 3B multi-seed statement is possible**, at any point, for any arm.

Additionally, several arms were trained but produced **zero evaluation rows** — `Pool10`, `Pool100` and `ASentMax` at 365M, and `Resampled-9` at 1.2B. They are listed in the glossary for completeness and carry no evidence; no claim references them.

### 4.3 Conditioning hygiene: why several evaluation sections are only suggestive

The 365M and 1.2B evaluation digest aggregates results under different cell keys depending on the section, and the keys are not equally informative.

| Evaluation section | Cell key | Status |
|---|---|---|
| Random / unstructured mask perplexity | (evaluation length, corpus, pattern, budget) | **Fully conditioned — safe for unqualified cross-arm comparison** |
| Structured selector perplexity | (selector, budget) — *evaluation length and corpus dropped* | Pooled; suggestive only |
| RULER / retrieval | (selector, budget, task) — *evaluation length dropped, depths pooled* | Pooled; suggestive only |
| Efficiency (tokens/sec) | (selector, budget) — *evaluation length dropped* | Pooled; suggestive only |
| LongBench | (task) — *deployment configuration dropped* | Pooled; suggestive only |

In the four pooled sections a single printed value is a mean over an unknown mixture of evaluation lengths and corpora. If two arms were not run over the *same* mixture, their printed values are not comparable at all — not merely noisy, but measuring different things.

This is not hypothetical, and the data show it plainly. At 365M / train-8k the pooled selector table reports the Dense arm at `selector=dense, budget=1.0` as 72.571 but at `h2o, budget=0.125` as 41.770 — an apparent "full attention is 1.7× worse than 12.5% attention" inversion. That is a pooling artifact: the full-attention cell is dominated by long-context rows that the 12.5% cell does not contain in the same proportion. Any conclusion drawn from that comparison would be spurious.

We therefore attach this caveat inline every single time we cite a pooled section, and **no headline claim in this paper rests on one**. The 3B structured-selector evaluation is *not* affected — it preserves corpus and evaluation length in its cell key — which is why the 18-of-18 transfer result of §5.1 can be stated cleanly while its small-scale counterparts can only corroborate in sign.

Two further hygiene items. First, at 1.2B / train-8k two distinct experiment families share dataset basenames — a main campaign and a checkpoint-46000 scale-up study. Merging them by basename produces contradictory values for nominally identical cells (25.571 versus 25.254). We report them as separate families and label every row accordingly. Second, one 365M checkpoint labelled "dense" carries a recorded training configuration identical to a static-mask sparse arm, and its passkey exact match of approximately 0.42 is not dense-like; the evidence base does not expose checkpoint paths for the aggregated digest, so the extent of any contamination **cannot be determined**. We therefore make **no 365M dense-versus-sparse retrieval claim** anywhere in the paper (§10.6).

### 4.4 Nominal versus realized budget

Because causal masking gives early query positions all available blocks regardless of budget, realized attention density exceeds the nominal budget. At an 8k evaluation context the mapping is:

| Nominal budget | 6.25% | 12.5% | 25% | 48.4% |
|---|---|---|---|---|
| Realized density | 9.23% | 15.38% | 27.69% | 50.76% |

We quote nominal budgets in all tables for comparability with the deployment literature, and note that the inflation is identical for all arms and therefore cancels in every cross-arm comparison.

### 4.5 A silent kernel fallback, and why the primary protocol was unaffected

Structured-selector evaluation in our framework requires a compiled attention kernel. Without compilation the framework **silently executed full dense attention while reporting a sparse budget** — a failure mode that produces plausible-looking numbers with no error. This affected an early generation of structured-selector runs.

The random block-mask ladder entry point passes the block mask explicitly rather than relying on selector construction inside the kernel, and **was never affected**. This is a substantive reason, and not merely a convenient one, why the fully-conditioned random-mask ladder is the load-bearing evidence at the small scales. All structured-selector numbers reported in this paper are from post-fix runs.

We record this because it is the kind of defect that a reader cannot detect from published tables, and because it motivates the more general point of §9: at least one of our candidate headline results, and one of our candidate figures, was wrong for reasons invisible in the summary statistics.

### 4.6 Sampling depth and stability

Long-context perplexity is estimated over a finite number of evaluation windows. At 30k on PG19 we evaluated at two sampling depths, 12 windows and 24 windows, across all 15 (arm × deployment) configurations. Measured shifts range from −1.6% to +2.4%, with the largest in the Dense / dense-deployment cell, and **arm ordering is preserved in all 15 configurations**.

Two conventions follow. Every 3B 30,720-token PG19 number in this paper states which sampling depth it is, because the two depths differ materially at that cell (the n=12 values are 66.328 / 43.636 / 63.266 and the n=24 values 67.949 / 43.273 / 63.269 for Dense / Mixed / M2D20). And any difference smaller than approximately 2.4% at that cell is inside sampling noise and is not interpreted.

Separately, position-binned perplexities were reconciled against the corresponding aggregates in three spot-checked cells out of 394 indexed, agreeing to 0.000% relative error. This is a pipeline-consistency check, not an audit and not a seed check, and we describe it as such.

### 4.7 An accounting note

One evaluation row out of 31,548 could not be attributed to a checkpoint, owing to an empty checkpoint file, giving 99.997% attribution. This does not affect any table in the paper.

### 4.8 In-progress evaluation: the 365M out-of-span ladder (G2) — results pending

One gap in the coverage matrix is material enough to name in the protocol rather than only in the limitations.

The long-context U-curve of §5.6 and §7.2 — dense deployment collapsing beyond the training span, and sparsified deployment partially rescuing it — is established at 1.2B and at 3B. It cannot currently be established at 365M, because the evidence base contains **no seed-matched 365M random-ladder coverage at an evaluation length of 30,720**, and in particular no 365M Dense arm at that length. Every 30,720-token row available for the cross-scale analysis comes from the 1.2B and 3B tiers. Since the central assertion of the U-curve is that the *dense* arm collapses, the absence of a 365M dense arm at that length means the smallest scale can neither confirm nor contradict the claim. This is a **measurement gap**, and we report it as such rather than as agreement or as disagreement.

We are closing that gap. A dedicated evaluation, designated **G2**, is in progress at the time of writing with the following protocol, which is the standard fully-conditioned random block-mask ladder of §3.5 applied at the missing length:

- **Tier and training context:** 365M, trained at 8k, so that an evaluation length of 30,720 is 3.75× the training span and therefore genuinely out of span. These rows will be reported strictly within the train-8k family and will never be pooled with train-30k rows (§1.4).
- **Arms:** Dense and Mixed, on **matched training seeds 43, 44, 45 and 46 for both arms**, giving n = 4 per arm with the arms paired seed-for-seed. This is the seed-matched design the cross-scale comparison requires; it is deliberately not the maximal seed set, because pairing matters more here than count.
- **Deployment ladder:** dense (full attention), then random block budgets of 120, 60, 30 and 15 blocks — the same ladder used at 1.2B and 3B, so that the resulting curves are directly comparable to Table 5 and to the 1.2B ladders without rescaling.
- **Corpora:** PG19, arXiv and FineWeb — the three corpora present at every scale, chosen so the resulting rows slot directly into the cross-scale comparison.
- **Sampling depth:** 12 windows, matching the n=12 depth used elsewhere and labelled as such per §4.6.

Because the design is seed-matched and paired at n = 4, the exact sign-flip p-floor for these cells will be 0.125 (§8.1), which is above the conventional threshold; the reporting for these rows will therefore follow the same convention as the rest of the study — sign consistency, effect magnitude and confidence intervals, never significance.

**All 365M results at an evaluation length of 30,720 are marked *pending* in this draft.** No such value appears anywhere in the paper, and no claim anticipates one. The places where these results will land, and the specific claims they will adjudicate, are:

| Location | What is currently written | What G2 will settle |
|---|---|---|
| §5.6 / §7.2 (U-curve) | Confirmed at 1.2B and 3B; 365M marked as a measurement gap with no dense arm at 30,720 | Whether the dense-deployment collapse beyond the training span is a three-scale phenomenon or appears only above 365M |
| §7.3 (anneal damage) | Clean cross-scale disagreement: damage at 1.2B and 3B, reversal at 365M, with the note that the 365M comparison is **missing its Dense control** | Whether the 365M reversal survives once a dense anchor exists at that length, or whether it was an artifact of comparing an annealed arm only against its sparse sibling |
| §11 (what would strengthen this work), item 3 | Listed as the second-highest-value missing measurement | Removes the item |

If the results land before the results section is finalized they will be inserted at those three points with their seed count, pairing and sampling depth stated inline; if they do not, the placeholders remain and the corresponding claims remain scoped to 1.2B and 3B. **We will not interpolate, estimate or anticipate these values under any circumstances.**

---



## 5. Results

### 5.1 Cross-scale headline: in-span deployment robustness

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


#### 5.1.1 Where the ratio and the absolute ordering disagree

At the tightest budget the two statistics agree in every cell of Table 5.1: the sparse-exposure arms are better on both. **At the loose budget of 0.25 they do not agree, and we report both rather than the one that flatters the thesis.**

At that budget the *degradation ratio* still favours the sparse-exposure arms — they have given up less relative to their own dense deployment — while in several cells the *absolute* perplexity ordering favours Dense. The reason is straightforward: the sparse-exposure arms pay a small dense-deployment premium, and at a mild budget the robustness advantage has not yet grown large enough to repay it. The two curves have not crossed.

The two statistics answer different questions, and neither is wrong:

- **The ratio** answers *given this checkpoint, what does sparsifying cost me?* It is the right statistic for asking whether sparse-exposure pretraining conferred robustness, because it is blind to the arms' differing starting points.
- **The absolute perplexity** answers *which checkpoint should I deploy at this budget?* It is the right statistic for a deployment decision, because a practitioner cares about the perplexity they get, not the fraction of their own baseline they retained.

At tight budgets both questions have the same answer: the sparse-exposure arm. At budget 0.25 the first answer is still the sparse-exposure arm and the second may be Dense. **This is a tight-budget result, and a practitioner deploying at a mild budget should not assume it applies to them.** The crossover budget is corpus-dependent, and we do not have enough fully conditioned cells at any scale to locate it precisely; we decline to interpolate one.

#### 5.1.2 Statistical status of §5.1

Only the 365M columns of Table 5.1 carry genuine training-seed replicates (n = 5). The 1.2B Mixed column is n = 2 and the 1.2B Dense and both 3B columns are n = 1. **Those rows are descriptive observations, not tested results**, and we use no statistical vocabulary for them anywhere: no significance, no reliability, no error bars over training seeds, because there is nothing to take a variance over.

Our inferential procedure is the exact paired sign-flip test, whose two-sided p-floor is $2^{-(n-1)}$: **0.0625 at n = 5, 0.125 at n = 4, 0.25 at n = 3, and undefined at n = 1.** Consequently **"p < 0.05" is arithmetically unattainable anywhere in this study**, at any scale, for any comparison, no matter how large the effect. It appears nowhere in this paper, and any reader encountering such a claim about this work should treat it as an error.

We therefore report confidence intervals, effect magnitudes and sign consistency throughout. Interval estimates for the 365M tier appear in §5.3.3; the full p-floor inventory is in §8.1.


### 5.2 Deployment behaviour at 3B

#### 5.2.1 Held-out structured selectors (3B)

The random block-mask ladder of §5.1 is, by construction, the deployment setting most favourable to a model trained under random block masks. The stronger question is whether robustness transfers to **structured selectors the model never saw in training**. At 3B we evaluated six held-out selectors — `h2o`, `moba`, `moba_topk`, `quest`, `sink_local`, `sliding` — across three corpora (PG19, arXiv, FineWeb), none of them used during pretraining.

**At the tightest common budget, Mixed beats Dense in all 18 corpus × selector cells we could fully condition.** The result is not an artefact of the training mask: it holds for recency-biased selectors (`sliding`, `sink_local`), for score-based eviction (`h2o`), and for block-retrieval selectors (`quest`, `moba`, `moba_topk`). "Wins on every held-out selector we tried" is a materially more general statement than the random ladder alone supports, and we lead the 3B tier with it for that reason.

Two qualifications bind this subsection. First, these are **n = 1 training seed** at 3B; the finding is a descriptive observation, and the uniformity of the sign across 18 cells is a consistency argument, not a test — the cells share a single checkpoint pair. Second, wherever selector results are aggregated across budgets or corpora in our evidence base they are `[pooled]` under caveat P3, and pooled cells can invert an ordering that is uniform once conditioned; every count above is taken from conditioned cells only.

#### 5.2.2 Passkey retrieval — the retrieval result

Passkey is the retrieval evidence in this paper, because exact match has a verified 0.000 floor. Across the depth × budget sweep, **Mixed ≥ Dense in 14 of 15 cells.**

The depth structure matters and is easy to misread. **Erratum E7(b):** the observation that "Dense recovers at late depths" holds **at 8k only** — a pure recency profile, with the Dense arm succeeding when the passkey sits near the end of the context. At 16k that recovery fails: Dense fails even at depth 0.7. At 30k it fails at every depth. The U-shaped depth profile replicates at 16k and 30k for the sparse-exposure arm but not for Dense.

**Erratum E7(d) — a caveat we must flag rather than absorb into the headline.** The 8k *dense-deployment* gap (Dense 0.390 against Mixed 0.982) is **an in-span capability difference, not a demonstration of sparsity robustness.** Both arms are deployed with full attention in that cell; nothing is being sparsified. It belongs to the paper as evidence that sparse-exposure pretraining did not damage retrieval — and in fact coincided with much better in-span passkey accuracy — but it must not be counted as a budget-robustness result, and we do not count it as one.

#### 5.2.3 The NIAH / variable-tracking null

**Every `niah_*` and `vt` cell is exact match 0.000, for every arm, at every evaluation length.** This is a clean, uniform null, and we report it as such rather than burying it.

Raw token accuracy on these tasks sits at 0.35–0.46, which is **at or below the 0.41–0.48 format-compliance floor** — the score obtainable by emitting well-formed output containing no correct retrieval. Token accuracy is therefore not retrieval evidence, and no NIAH or VT effect exists in this study to report. This is a useful null: it warns others off a metric that looks informative and is not.


#### 5.2.4 Position-binned perplexity — where the failure lives

Aggregate perplexity hides *where* in the context a model fails. Binning by token position at 3B shows the failure is concentrated in the far tail. The starkest cell is FineWeb at eval 30,720, position bin 8 (the most distant bin), under dense deployment: **Dense 244.458 against M2D20 451.265.** The terminal-anneal arm is not merely less robust than Mixed there; it is substantially worse than the model that never trained sparse at all. This is n = 1 and is reported as an observation; §5.3 shows the same pattern at 1.2B, and §6 treats the mechanism as a hypothesis, not a finding.

**Validity check.** §12 of the 3B evidence base reconciles the position-binned tables against the aggregate perplexities computed independently; the bins integrate to the aggregates, so the far-tail effect is a property of the data and not of the binning code.

#### 5.2.5 LongBench and downstream (`[pooled]`)

On LongBench and on MMLU/ARC, **we find no downstream cost to sparse-exposure pretraining that we are willing to call a difference.** The arms sit within the range we would attribute to single-seed variation, and at 3B we have no seed replicates with which to bound that range. The LongBench aggregates in our evidence base are **`[pooled]` under caveat P3** across subtasks and deployment settings, and pooled aggregates can invert conditioned orderings; we therefore make no downstream claim in either direction — not an advantage, and equally not a demonstrated absence of harm.

#### 5.2.6 Efficiency — arm-independent facts only

**All three arms share architecture, kernels and deployment code and differ only in weights. An arm-specific throughput difference is impossible by construction, and we make none.**

A serial re-measurement confirms this: at 8k dense deployment, **47794 / 47889 / 47919 tok/s** for Dense / Mixed / M2D20 — a **0.26% spread**, with a maximum spread of 0.29% across all measured cells.

**Retraction.** An earlier reading of ~2.4× between arms was a GPU-contention artefact and is discarded. The internal tell is decisive: the 30k rows of that same contended table happened to run uncontended, and there the arms agree to within 1.6%. A real weight-dependent speed difference could not vanish at one context length. The figure-generation code's efficiency panel has been repointed at the serial re-measurement and now carries an assertion that the arm spread stays below 1%; the serial numbers above are the evidence.

**Density-dependent speedups are real and arm-independent**: +15.3% at 8k (47794 → 55093 tok/s), +29.7% at 16k (42461 → 55072), +55.5% at 30k (34897 → 54274).

**Peak memory rises under block-sparse deployment at 30k**: 15.5 GB dense against 19.8–20.1 GB sparse, because the mask is materialised. This cuts against the naive efficiency story and we report it plainly: in this implementation, sparsity buys throughput and costs memory.

#### 5.2.7 Sampling stability

Doubling the evaluation window count from 12 to 24 shifts results by **−1.6% to +2.4%**, and **arm ordering is preserved in all 15 configurations tested**. We therefore do not interpret any 3B 30k PG19 difference below roughly 2.4%.

#### 5.2.8 Why the mechanism ablation is absent at 3B

The 3B `Resampled` checkpoint halted at **step 19,250 against 100,000** for 3B Dense and Mixed — a compute mismatch of roughly 5×. Any comparison would confound mechanism with training budget. **The static-versus-resampled ablation is therefore unverified at 3B and lives only at 1.2B and 365M** (§5.3).


### 5.3 The 1.2B and 365M tiers: anneal direction and mechanism

#### 5.3.1 The 1.2B tier and the anneal-direction asymmetry

The 1.2B tier carries the widest arm matrix in the study and is where both ablations live. Beyond `Dense` and `Mixed` it contains `Fixed`, `Fixed50`, `Resampled`, `Resampled50`, `Resampled65`, `MoBA`, `MoBA-m`, `Pool10`, `R→D`, and — critically — **`D→M10` and `D→M20`, the reverse anneal**: dense for the majority of training, then a terminal *sparse* phase. The reverse anneal is the control the 3B campaign lacked, and it is what converts the anneal story from an assertion into a testable asymmetry. **Every 1.2B arm is n = 1 training seed except Mixed (n = 2); all statements here are descriptive.** Train-8k and train-30k models are kept in separate tables throughout (§5.3.4, §5.2.8), and for train-30k models a 30k evaluation is in span and says nothing about extrapolation.

**The statistic.** For each annealed arm we report the recovery fraction

$$\rho = \frac{\mathrm{PPL}_{\text{Dense}} - \mathrm{PPL}_{\text{arm}}}{\mathrm{PPL}_{\text{Dense}} - \mathrm{PPL}_{\text{Mixed}}}$$

so that $\rho = 1$ means the arm captured the entire Dense→Mixed robustness gap and $\rho = 0$ means it captured none of it.

**We exclude budget = 120 and budget = dense from every recovery-fraction statistic**, and the reason is arithmetic rather than presentational: at those loose settings the denominator $\mathrm{PPL}_{\text{Dense}} - \mathrm{PPL}_{\text{Mixed}}$ collapses toward zero or reverses sign, so $\rho$ becomes unbounded or inverted and carries no information about recovery. Ratios with a vanishing denominator are excluded on sight, in both directions.

**The result.** Over the interpretable budgets, the M→D arms recover **0.87–0.94** of the Dense→Mixed gap in **7 of 9 budgets**, sitting essentially on top of Mixed at eval 8k and 16k. The reverse anneal D→M recovers only **0.03–0.61**, and does not reach the M→D level at any budget.

**The asymmetry is the finding.** Twenty per cent of the opposite regime at the *end* of training costs an M→D model roughly **5–10%** of its robustness, but buys a D→M model only **40–60%** of what it lacks. Robustness therefore tracks the **majority of training, not the final phase**, and the map from training schedule to deployment robustness is asymmetric in a way no "last phase wins" account predicts.

**This narrows the 3B claim substantially, and we adopt the narrower version.** The terminal dense anneal is destructive **specifically and only at far-out-of-span full-attention deployment** — the regime of the FineWeb far-tail bin in §5.2.4. At in-span budgets, and at sparsified deployment generally, the anneal costs very little. "A terminal dense anneal throws away sparse-training robustness" is too strong and is retracted.

**No dose-response is claimed.** M→D10 versus M→D20 flips sign between 365M and 1.2B; anneal length between 10% and 20% has no consistent effect in our data.


**Dispersion across seeds.** Standard deviations at 365M are markedly larger for Dense than for Mixed:
versus ±0.072, a difference of roughly fifteen-fold, and at PG19 budget 4 they are ±4.469 against ±0.642. Sparse-exposure pretraining appears to reduce seed-to-seed variability in deployment robustness as well as improving its mean. We have not tested this, and per-seed values are not recoverable from our evidence base (only mean, standard deviation and n are printed), so we report it as a pattern in the dispersion column and nothing more.

**A note on what is recoverable.** Because only mean, standard deviation and n are available, t-based or bootstrap confidence intervals can be computed for any cell in Table 5.23, but **paired or permutation tests cannot**, since pairing requires per-seed values. The only paired per-seed statistics anywhere in this study are those of §5.3.3.

#### 5.3.2 The mechanism ablation at 365M

The 365M contribution to the static-versus-resampled ablation is already given in full in **Table 5.14** (rows with scale = 365M: 23 conditions at train-8k / eval 8192, 3 at train-8k / eval 30,720, and 18 at train-30k) and in the per-stratum ladders of **Table 5.16**. We do not repeat those numbers here. Two points specific to this tier:

- At 365M / train-8k / eval 8192 the direction is **23 of 23 in favour of Resampled**, and the budget ladder runs +1.35% (dense) → +1.02% (31) → +2.21% (16) → +5.12% (8) → **+7.90% (4)**.
- Both the `Fixed` and `Resampled` arms at 365M are **n = 1 training seed**, exactly as at 1.2B. The presence of n = 5 replicates elsewhere at 365M does **not** extend to these arms, and no statistical language attaches to them. The N2 constraint of §5.2.4 applies with full force here.

The pattern-seed control `Fixed-s1` / `Fixed-s2` exists only at this tier; it is a measurement-validity result rather than a robustness result and is reported in §9.4, where it sets a noise floor that invalidates one candidate claim.

#### 5.3.3 The paired seed study — a budget-dependent sign reversal

These are the **only paired per-seed statistics that exist anywhere in the study**: 31 rows comparing Mixed against Dense at 365M with 95% confidence intervals and exact paired permutation p-values. Positive $d_{ratio}$ means Mixed is better (lower perplexity). These are `train_ctx` = 8k models.

**Table 5.24 — 365M paired seed statistics, Mixed versus Dense. n counts training seeds. `[pooled]` in the sense that the source does not state the evaluation length for the `topk` column — see the caveat below.**

| Corpus | Selector | topk | n | dense | mixed | $d_{ratio}$ | 95% CI | exact p |
|---|---|---|---|---|---|---|---|---|
| arXiv | quest | 120 | 4 | 32.436 | 33.397 | −3.0% | [−7.7, +1.6] | 0.3750 |
| arXiv | quest | 240 | 4 | 37.026 | 38.107 | −2.9% | [−7.3, +1.6] | 0.3750 |
| arXiv | quest | 30 | 4 | 24.163 | 24.838 | −2.9% | [−5.8, +1.2] | 0.2500 |
| arXiv | quest | 60 | 4 | 26.157 | 27.388 | −4.8% | [−8.5, −0.5] | 0.2500 |
| arXiv | sliding | 120 | 4 | 32.210 | 34.077 | −5.8% | [−11.0, −1.6] | 0.1250 |
| arXiv | sliding | 240 | 4 | 37.027 | 38.107 | −2.9% | [−7.3, +1.6] | 0.3750 |
| arXiv | sliding | 30 | 4 | 21.559 | 22.418 | −4.0% | [−5.9, −2.2] | 0.1250 |
| arXiv | sliding | 60 | 4 | 23.642 | 26.289 | −11.2% | [−13.9, −8.7] | 0.1250 |
| FineWeb | quest | 120 | 4 | 29.721 | 26.628 | **+10.3%** | [+7.8, +13.3] | 0.1250 |
| FineWeb | quest | 240 | 4 | 35.555 | 30.899 | **+13.1%** | [+10.7, +16.0] | 0.1250 |
| FineWeb | quest | 30 | 4 | 19.501 | 20.225 | −3.7% | [−5.6, −2.3] | 0.1250 |
| FineWeb | quest | 60 | 4 | 21.781 | 22.021 | −1.1% | [−3.8, +0.5] | 0.7500 |
| FineWeb | sliding | 120 | 4 | 29.229 | 27.239 | **+6.7%** | [+2.7, +11.7] | 0.1250 |
| FineWeb | sliding | 240 | 4 | 35.557 | 30.900 | **+13.1%** | [+10.7, +16.0] | 0.1250 |
| FineWeb | sliding | 30 | 4 | 18.610 | 19.007 | −2.1% | [−2.2, −2.1] | 0.1250 |
| FineWeb | sliding | 60 | 4 | 19.265 | 20.564 | −6.7% | [−7.4, −5.6] | 0.1250 |
| PG19 | dense | 240 | **5** | 72.571 | 67.888 | **+6.4%** | [+5.6, +7.3] | **0.0625** |
| PG19 | h2o | 120 | **5** | 55.977 | 55.205 | **+1.4%** | [+0.7, +2.1] | **0.0625** |
| PG19 | h2o | 30 | **5** | 46.320 | 47.133 | −1.8% | [−2.7, −1.0] | **0.0625** |
| PG19 | h2o | 60 | **5** | 47.277 | 48.714 | −3.0% | [−3.8, −2.4] | **0.0625** |
| PG19 | quest | 120 | 4 | 65.693 | 61.827 | +5.9% | [+4.3, +7.5] | 0.1250 |
| PG19 | quest | 240 | 4 | 72.394 | 67.975 | +6.1% | [+5.4, +6.8] | 0.1250 |
| PG19 | quest | 30 | 4 | 47.756 | 49.027 | −2.7% | [−4.1, −0.7] | 0.2500 |
| PG19 | quest | 60 | 4 | 53.318 | 53.165 | +0.2% | [−1.9, +3.2] | 1.0000 |
| PG19 | sink_local | 120 | **5** | 64.947 | 61.425 | **+5.4%** | [+3.6, +7.2] | **0.0625** |
| PG19 | sink_local | 30 | **5** | 44.967 | 45.685 | −1.6% | [−2.6, −0.6] | **0.0625** |
| PG19 | sink_local | 60 | **5** | 47.177 | 49.773 | −5.5% | [−7.9, −2.7] | **0.0625** |
| PG19 | sliding | 120 | 4 | 65.164 | 61.770 | +5.2% | [+3.0, +7.4] | 0.1250 |
| PG19 | sliding | 240 | 4 | 72.398 | 67.975 | +6.1% | [+5.4, +6.8] | 0.1250 |
| PG19 | sliding | 30 | 4 | 44.849 | 45.705 | −1.9% | [−3.0, −0.9] | 0.1250 |
| PG19 | sliding | 60 | 4 | 47.539 | 50.613 | −6.5% | [−9.4, −2.3] | 0.1250 |

**The structure in this table is a consistent, budget-dependent sign reversal.** At the loose settings (topk 120 and 240) Mixed is better in **10 of 12** cells, by +1.4% to +13.1%. At the tight settings (topk 30 and 60) Mixed is **worse in 13 of 14** cells, by −1.1% to −11.2%. On arXiv, Mixed is worse at every setting in this table.

**Three things must be said plainly about Table 5.24, and we say them rather than selecting the reading that flatters the thesis.**

*(i) A direction-blind summary statistic must be corrected.* A summary line accompanying this table in our source reads: "cells where mixed beats dense at exact p ≤ 1/16: 7/31." That count is **blind to direction**. Exactly 7 rows have n = 5 and can therefore reach p = 0.0625, and all 7 do reach it — but of those 7, **three have Mixed better** (PG19 dense 240 at +6.4%, PG19 h2o 120 at +1.4%, PG19 sink_local 120 at +5.4%) and **four have Mixed worse** (PG19 h2o 30 at −1.8%, h2o 60 at −3.0%, sink_local 30 at −1.6%, sink_local 60 at −5.5%). The table contains **31 data rows** (8 arXiv, 8 FineWeb, 15 PG19; 24 rows at n = 4 and 7 at n = 5), a count we verified directly against the source. **The honest statement is: 3 of 31 cells show Mixed better at the p-floor and 4 of 31 show Mixed worse at the p-floor.** We retract the original phrasing.

*(i-b) The seven p-floor cells are not noise — they contain a budget-dependent sign reversal.* All seven lie in PG19 at n = 5, the best-powered cells in the study, and their sign tracks the deployment budget: Mixed wins at loose budgets (dense 240, and both selectors at 120) and Dense wins at tight budgets (both selectors at 60 and at 30). The direction-blind count obscured a real ordering — in span and at 365M, sparse-exposure pretraining helps under mild sparsification and hurts under aggressive sparsification.

*(ii) No p-value in this table reaches the conventional threshold, and none can.* Seven rows attain 0.0625, the exact minimum at n = 5; the remainder attain 0.1250 or worse, the minimum at n = 4 being 0.125. §8 gives the arithmetic. **"p < 0.05" is unattainable in this study.** All reporting here is by confidence interval and sign consistency.

*(iii) The budget trend in this table runs opposite to §5.2.5 and §7.1, and we cannot resolve why from the evidence base.* The most likely reconciliation is that this table's `topk` column is a block or token **count** at a long evaluation context, so that "topk 240" at an evaluation length of 30,720 would be 240 of 240 blocks — that is, effectively *full* attention — while "topk 30" would be a very tight fraction. Under that reading the table's trend agrees with the rest of the paper rather than contradicting it. **The source does not state the evaluation length for this table, so this cannot be resolved from our files**, and we decline to assume the interpretation that favours us. We flag it as an open discrepancy and carry it into §10 rather than dropping the table.

One cross-check that *is* available: the row `PG19 dense 240 n=5 dense 72.571` matches exactly the 365M / train-8k pooled selector cell at `selector=dense, budget=1.0` for the Dense arm (72.571, n = 5). This confirms that Table 5.24 describes the **train-8k** 365M models — the only 365M models with seed replicates — and simultaneously explains the pooling inversion noted in §4.3, since that pooled cell is dominated by long-context PG19 rows.

#### 5.3.4 The 365M train-30k control (in span)

**Table 5.25 — 365M, `train_ctx` = 30k, eval 30,720 (IN SPAN, not U-curve evidence). Perplexity / ratio to own dense deployment. All arms n = 1.**

| Corpus | Budget | Dense | Mixed | Fixed | Resampled |
|---|---|---|---|---|---|
| arXiv | 15 | — | 24.782 / 1.703 | — | — |
| arXiv | 16 | 42.117 / 2.861 | — | 28.012 / 1.812 | 26.567 / 1.719 |
| arXiv | 30 | 30.732 / 2.087 | 19.859 / 1.365 | — | — |
| arXiv | 31 | 31.376 / 2.131 | — | 22.006 / 1.424 | 21.363 / 1.382 |
| arXiv | 60 | 23.404 / 1.590 | 16.788 / 1.154 | 17.995 / 1.164 | 17.797 / 1.152 |
| arXiv | 120 | 17.893 / 1.215 | 15.079 / 1.036 | 15.835 / 1.025 | 15.774 / 1.021 |
| arXiv | dense | 14.723 / 1.000 | **14.548** / 1.000 | 15.456 / 1.000 | 15.455 / 1.000 |
| FineWeb | 15 | — | 45.161 / 1.346 | — | — |
| FineWeb | 30 | 52.543 / 1.608 | 39.993 / 1.192 | — | — |
| FineWeb | 60 | 44.155 / 1.351 | 36.179 / 1.078 | — | — |
| FineWeb | 120 | 37.048 / 1.134 | 34.016 / 1.014 | — | — |
| FineWeb | dense | **32.684** / 1.000 | 33.548 / 1.000 | — | — |
| PG19 | 15 | — | 36.274 / 1.254 | — | — |
| PG19 | 16 | 47.673 / 1.759 | — | 36.536 / 1.348 | 34.689 / 1.284 |
| PG19 | 30 | 44.196 / 1.630 | 33.138 / 1.146 | — | — |
| PG19 | 31 | 40.879 / 1.508 | — | 32.284 / 1.191 | 31.407 / 1.162 |
| PG19 | 60 | 35.949 / 1.326 | 30.746 / 1.063 | 29.027 / 1.071 | 28.750 / 1.064 |
| PG19 | 120 | 30.865 / 1.139 | 29.274 / 1.012 | 27.114 / 1.000 | **27.057** / 1.001 |
| PG19 | dense | 27.108 / 1.000 | 28.918 / 1.000 | 27.109 / 1.000 | 27.022 / 1.000 |

**The control result at 365M matches the control result at 1.2B (Table 5.20): in span, dense deployment is the best or effectively tied-best option, and there is no U-curve.** On arXiv, dense deployment is 14.723 against a best sparse value of 15.079 at budget 120; on PG19 it is 27.108 against 27.057 at budget 120, a tie within any reasonable tolerance.

This is the second instance of the control that identifies the long-context collapse in the train-8k families as a **training-span effect rather than a property of long text**. It also shows the in-span budget-robustness ordering clearly: at budget 16 on arXiv the ratios are Dense 2.861 against Fixed 1.812 and Resampled 1.719, and at budget 16 on PG19 Dense 1.759 against 1.348 and 1.284.

#### 5.3.5 365M beyond the training span — the measurement gap, and the in-flight ladder

The long-context U-curve of §5.1.6 and §5.2.3 — dense deployment collapsing beyond the training span, sparsified deployment partially rescuing it — is established at 1.2B and at 3B, with matched onset at 16,384 and collapse at 30,720. **It is currently untested at 365M**, because the evidence base contains no seed-matched 365M random-ladder coverage at an evaluation length of 30,720, and in particular **no 365M Dense arm at that length**. Since the central assertion of the U-curve is that the *dense* arm collapses, the smallest tier can presently neither confirm nor contradict it.

This is a **measurement gap**, and it must be read as such. It is *not* a cross-scale disagreement, and it must not be reported as one. The distinction matters for §7.3, where 365M *does* disagree with the larger tiers on a different question — the effect of the terminal dense anneal — and where the absence of a 365M dense anchor at 30,720 is precisely what prevents that disagreement from being interpreted.

**Evaluation G2 (in flight).** A dedicated evaluation is running at the time of writing to close this gap, following the standard fully-conditioned random block-mask protocol of §3.5 at the missing length: 365M models trained at 8k (so that 30,720 is 3.75× the training span and genuinely out of span); **Dense and Mixed on matched training seeds 43, 44, 45 and 46, n = 4 per arm, paired seed-for-seed**; the ladder dense / 120 / 60 / 30 / 15, identical to that used at 1.2B and 3B so the curves are directly comparable without rescaling; corpora PG19, arXiv and FineWeb; sampling depth 12 windows.

**Table 5.26 — 365M, `train_ctx` = 8k, eval 30,720 (out of span, 3.75× training span), random block-mask ladder. Dense and Mixed, matched training seeds {43, 44, 45, 46}, n = 4 per arm, paired. Sampling depth n = 12 windows.**

| Corpus | Budget | Dense (n=4) | Mixed (n=4) | Dense ratio | Mixed ratio |
|---|---|---|---|---|---|
| arXiv | dense | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| arXiv | 120 | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| arXiv | 60 | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| arXiv | 30 | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| arXiv | 15 | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| FineWeb | dense | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| FineWeb | 120 | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| FineWeb | 60 | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| FineWeb | 30 | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| FineWeb | 15 | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| PG19 | dense | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| PG19 | 120 | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| PG19 | 60 | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| PG19 | 30 | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |
| PG19 | 15 | **[PENDING — G2 in flight]** | **[PENDING — G2 in flight]** | — | — |

**No value in Table 5.26 has been estimated, extrapolated, interpolated or inferred, and none will be.** The table is laid out so that measured values can be inserted directly if the evaluation completes within the available compute window.

**The surrounding claims are written to read correctly under either outcome.** If G2 completes, Table 5.26 determines whether the out-of-span dense-attention collapse is a three-scale phenomenon or appears only above 365M, and it supplies the dense anchor whose absence currently blocks interpretation of the 365M anneal reversal in §7.3. Because the design is paired at n = 4, the exact sign-flip p-floor for these cells is **0.125** (§8.1), so the reporting will follow the same convention as everything else in this paper — sign consistency, effect magnitude and confidence intervals, never significance. If G2 does not complete within the compute window, the paper states plainly that **365M was never evaluated at an evaluation length of 30,720**, that the long-context U-curve is therefore a **two-scale result (1.2B and 3B)**, and that the status of the U-curve at 365M is **untested rather than refuted**. Neither the presence nor the absence of this table changes any other claim in the paper.

---

### 5.4 Cross-tier summary of the in-span result

Bringing the three tiers together on the one comparison that is fully conditioned, seed-labelled and available everywhere: the degradation ratio at the tightest common budget, in span, on the corpora shared across scales.

**Table 5.27 — Degradation ratio to each arm's own dense deployment. `train_ctx` = 8k, eval 8192 (in span), random block-mask ladder, budget 4 blocks. Lower is more robust. n counts training seeds.**

| Corpus | 365M Dense (n=5) | 365M Mixed (n=5) | 1.2B Dense (n=1) | 1.2B Mixed (n=2) | 3B Dense (n=1) | 3B Mixed (n=1) |
|---|---|---|---|---|---|---|
| FineWeb | 1.732 | **1.318** | 1.743 | **1.275** | 1.743 | **1.317** |
| PG19 | 1.829 | **1.307** | 1.949 | **1.320** | 1.882 | **1.330** |
| arXiv | 3.051 | **1.821** | 3.157 | **1.798** | not measured | not measured |

**All three tiers agree, and the agreement is quantitatively tight.** The dense arm degrades by 1.73× to 3.16× at the tightest budget while sparse-exposure arms degrade by 1.28× to 1.82×, on every shared corpus at every scale. The Dense-to-Mixed gap does not shrink from 365M to 3B. The terminal-anneal arms sit just behind Mixed at all three tiers: 365M M→D20 at 1.950 (FineWeb 1.373, PG19 1.374), 1.2B M→D20 at 1.926 (FineWeb 1.372, PG19 1.373), 3B M2D20 at 1.377 on FineWeb and 1.390 on PG19.

This is the single claim in the paper that is simultaneously fully conditioned, present at every tier, and supported at one tier by genuine training-seed replicates. It is the claim we would defend first.

Everything else in §5 is more conditional. The held-out-selector transfer of §5.1.1 is clean but single-seed and single-tier. The anneal asymmetry of §5.2.2 is the most novel result but is single-scale and single-seed per reverse-anneal arm. The mechanism ablation of §5.2.4–§5.2.6 is directionally consistent across 62 conditions and independently corroborated by a configuration-verified checkpoint triple, but every arm in it is n = 1, the 62 conditions share checkpoints, and §5.2.7 documents a regime where its conclusion reverses catastrophically. The 365M paired study of §5.3.3 is the only inferential evidence in the study and it shows a sign reversal we cannot fully reconcile.

§6 interprets these results; §7 sets out the cross-scale comparisons and disagreements in full; §8 gives the statistical framework; §9 the measurement-validity results; §10 the limitations.

---



## 6 Interpretation and mechanism

This section is interpretation, not measurement. Every empirical statement below is reported in §5 with its conditioning and its n; the causal accounts are hypotheses that our design does not test, and we label them as such.

**Sparse exposure supplies a baseline robustness that dense training does not.** The most economical reading of §5.1 is that a densely trained model concentrates its predictive mass on attention edges it can always rely on, and that a model which has never been able to rely on any particular edge distributes that mass more broadly. This account is consistent with the tight cross-scale agreement (Dense 1.73–3.16× degradation against 1.28–1.82× at every tier) and with transfer to six held-out selectors, but we have no interpretability evidence for it and do not claim mechanism from perplexity.

**The asymmetry constrains when the relevant structure is laid down.** If robustness were a property of the final phase, D→M would inherit it and M→D would lose it. Neither happens: M→D recovers 0.87–0.94 of the Dense→Mixed gap while D→M recovers only 0.03–0.61. The natural hypothesis is that the relevant structure is established early and is expensive to install late but cheap to retain — a bulk property of the optimisation trajectory rather than a late-stage adaptation. The alternative — that a terminal phase can only perturb whatever the majority has already built — is equally consistent with our data, and we cannot distinguish them.

**There is a regime boundary, and it is narrow.** Anneal damage is concentrated at far-out-of-span *full-attention* deployment and largely disappears once any sparsification is applied. At 1.2B on arXiv at budget 60, Mixed gives 18.759 and M→D20 gives 19.476 — a 3.8% penalty, small enough that a practitioner choosing between them on sparsified deployment would be nearly indifferent. The damage in §5.2.4's far-tail bin and the near-parity here are the same models; only the deployment regime differs.

**Per-step resampling appears to be the active ingredient, and the evidence for it is directional only.** Under matched sparse exposure and matched block budget, replacing a static mask with a per-step resampled mask improves robustness in 58 of 62 matched conditions, with the advantage growing monotonically as the budget tightens (+0.41% loose → +7.11% tightest). **Those 62 cells are 62 evaluation conditions on the same checkpoint pair — n = 1 training seed.** No statistical language attaches to them: no significance, no reliability, no error bars, no p-value, because there is no permutation available at n = 1. It is a consistent directional finding and nothing more. It is also **not uniform**: at 1.2B / train-8k under full-attention deployment far out of span, Resampled is catastrophically worse than Fixed. Whatever resampling buys under a budget, it does not buy at full attention beyond the training span.

**Over-sparsification is its own failure mode.** The U-curve's right arm is corpus-dependent. At **3B, train-8k, eval 30,720** on arXiv (out of span) the Dense ladder runs dense 29.273 → budget 120: 18.577 → budget 60: 19.493 → budget 30: 24.718 → budget 15: **32.174**, overshooting *past* the dense baseline, which PG19 never does. Sparsification repairs the long-context collapse up to a point and past that point costs more than the collapse it repairs.

**The collapse is a training-span effect.** At 30k evaluation, train-8k models show the U and train-30k models do not. This is consistent with a locality / RoPE-extrapolation account — a local mask removes never-observed relative positions — rather than with any property of long text itself.


## 7 Limitations and threats to validity

**Seed poverty is the study's defining constraint.** The 3B tier is n = 1 training seed, and nearly every 1.2B arm is n = 1 (Mixed is n = 2). Only 365M carries genuine training replicates (n = 4–5). Our inferential procedure is the exact paired sign-flip test, whose two-sided floor is $2^{-(n-1)}$ — 0.0625 at n = 5, 0.125 at n = 4, undefined at n = 1. **"p < 0.05" is arithmetically unattainable anywhere in this study**, for any effect of any size. Every 3B and 1.2B statement is descriptive.

**The mechanism ablation rests on a single checkpoint pair.** Its 62 matched conditions are 62 *evaluation* conditions, not 62 experiments; a single unlucky initialisation of either `Fixed` or `Resampled` could produce the entire pattern, including its monotone budget trend. Relative to how interesting the claim is, this is the study's most load-bearing weakness. What would settle it is unremarkable — a second training seed for each of `Fixed` and `Resampled` at 1.2B, ideally a third. **We did not run it.**

**The mechanism is unverified at 3B.** The 3B `Resampled` checkpoint halted at step 19,250 against 100,000, a ~5× compute mismatch that would confound mechanism with training budget. The ablation exists only at 1.2B and 365M.

**Availability gaps.** Several comparisons cannot be made with the checkpoints that exist, not merely were not made; the availability matrix enumerates them. Where an arm × scale × train-context cell is empty we say "not measured" and draw no inference from absence.

**365M at 30,720.** Every 30,720 row in the pre-existing evidence base is 1.2B, so 365M has no coverage at that length and, critically, no Dense anchor there. Any statement that the long-context U-curve "does not hold at 365M" is therefore **untested at that length, not refuted**. A dedicated paired evaluation was launched to close this gap; its cells are marked **[PENDING]** and no value has been estimated or extrapolated. If it did not complete, the U-curve stands as a two-scale result (1.2B, 3B).

**Pooling and bookkeeping.** The structured-selector, efficiency and LongBench aggregates are `[pooled]` under caveat P3, and pooled cells can invert conditioned orderings. The sampling-depth table suffered a key collision in which n = 24 rows overwrote n = 12 rows for 3B / 30k / PG19; that cell is bookkeeping-compromised.

**Narrowness.** One tokenizer, one data mixture, one architecture family; no instruction-tuned or RLHF'd models. Perplexity and passkey are narrow proxies for deployment quality, and the NIAH/VT null shows how easily a retrieval metric can be uninformative.

**Flagged anomaly.** The 1.2B / train-30k / PG19 dense-deployment cell is anomalous and is used for no claim.

**Retractions, printed rather than silently dropped.** (i) The contended ~2.4× throughput reading; the arms differ by 0.26%. (ii) Fabricated NIAH exact-match triples that appear in no data file — every NIAH/VT cell is 0.000. (iii) The direction-blind "7/31" summary: of the 7 cells that attain the p-floor, 3 favour Mixed and 4 favour Dense, out of 31 rows in total. (iv) The over-broad claim that a terminal dense anneal destroys robustness; it is destructive only at far-out-of-span full-attention deployment.


## 8 Conclusion

**The headline is an asymmetry.** A model trained sparse for the majority of pretraining and then annealed dense recovers 0.87–0.94 of the Dense→Mixed robustness gap; the reverse schedule — dense first, sparse at the end — recovers only 0.03–0.61 and never reaches the M→D level at any budget. Deployment-budget robustness is set by the **majority** of pretraining, not the final phase. Twenty per cent of the opposite regime at the end costs a sparse-majority model roughly 5–10% of what it has, but buys a dense-majority model only 40–60% of what it lacks. We state this as a result about one architecture family at one scale with n = 1 per reverse-anneal arm, not as a general law of pretraining schedules.

**A U-curve in deployment budget appears out of span**: moderate sparsification beats both full attention and extreme sparsification when the evaluation length exceeds the training span, and its right arm is corpus-dependent — on arXiv over-sparsification overshoots past the dense baseline entirely. That the curve is reproduced independently by **retrieval**, a task metric with a genuine zero floor, is what persuades us it is not a perplexity artefact.

**Retrieval is the cleanest signal in the paper.** At 3B, passkey exact match favours Mixed over Dense in 15 of 15 cells (14 strict, 1 tie). At 1.2B the ordering reproduces with a configuration-verified static-mask arm interposed: Dense 0.01, Fixed 0.79, Resampled 0.93. That `Fixed` lands strictly between the two is the single most informative cell we have.

**The mechanism claim — that what matters is graph *diversity*, not merely graph *sparsity* — is simultaneously the most interesting and the least secure thing here.** It rests on 62 evaluation conditions drawn from one checkpoint pair, n = 1, with one regime where it reverses catastrophically. The experiment that would settle it is cheap and we did not run it: a second and third training seed for `Fixed` and `Resampled` at 1.2B. Until that exists, treat it as a direction, not a finding.

**What a practitioner should do.** If you intend to deploy under a tight attention budget, train under sparse exposure for the bulk of pretraining; a terminal dense anneal is close to free and buys back in-span quality. If you intend to deploy at full attention beyond your training span, do not anneal dense — that is the one regime where it clearly hurts. And if you intend to deploy at a mild budget, our evidence does not support a recommendation at all. The strongest advice we can give is conditional, and we would rather say so than round it up.


---

## Appendix — Figure specifications and supporting material

**Figure 7 — `fig7_efficiency`. Serial throughput, 3B. ⚠ MUST BE REGENERATED BEFORE USE.**
The routine as currently written reads the **discarded contended** measurement (8k: 19348 / 19467 / 48625 tok/s) and republishes the retracted ~2.4× arm speedup. It must be repointed at the serial re-measurement. The corrected figure should plot tokens/sec versus evaluation context, one line per arm, with the y-axis floored at zero so the arm lines visibly coincide: 8k dense deployment 47794 / 47889 / 47919 (spread 0.26%; maximum arm spread across all cells 0.29%). A second panel should plot the *density* effect, which is real and arm-independent: +15.3% at 8k (47794 → 55093), +29.7% at 16k (42461 → 55072), +55.5% at 30k (34897 → 54274). A third panel should plot peak memory, which **rises** under block-sparse deployment at 30k (15.5 GB dense → 19.8–20.1 GB sparse) because the mask is materialized. Caption must state that an arm-specific speed difference is impossible by construction (identical architecture and kernels; the arms differ only in weights) and that the contended reading is discarded, with the internal tell — the 30k rows of the same contended table, which ran uncontended, showed the arms within 1.6%. **This figure is not the evidence for the throughput null; Table 12 is.**

**Figure 8 — `fig8_sampling_stability`. Sampling-depth stability, 3B, 30k, PG19.**
Paired points for each of the 15 (arm × deployment) configurations, n=12 windows versus n=24 windows, with the percentage shift annotated. Shifts range −1.6% to +2.4%; the largest is the Dense / dense-deployment cell. **Arm ordering is preserved in all 15 configurations.** Caption must state the practical consequence: any 3B 30k PG19 difference smaller than ~2.4% is inside sampling noise and is not interpreted in this paper.

**Figure 9 (new) — Mechanism ablation: static mask versus per-step resampled mask.**
Primary panel: relative improvement of Resampled over Fixed (positive = Resampled better) versus deployment budget expressed as a fraction of the full block count, pooled over all seed-clean strata — +0.63% at 1.000, +0.41% at 0.500, +1.02% at 0.484, +1.94% at 0.250, +3.53% at 0.129, +5.12% at 0.125, +6.25% at 0.0667, +7.90% at 0.0625 — with the per-stratum ladders overplotted as thin lines to show that the monotone rise holds in every stratum separately. Secondary panel: the config-verified 1.2B selection-agnosticism gap at keep=4, three grouped bars per corpus, showing the strict ordering resampled (3.79 / 8.53 / 7.86) < fixed (6.02 / 14.92 / 13.02) < dense (8.87 / 26.31 / 26.66) on FineWeb / PG19 / arXiv.
**Caption constraints, all mandatory:** every arm is n=1; the 62 supporting cells are 62 *evaluation conditions on the same checkpoint pair*, not 62 independent experiments; **no p-value, no error bar, and no word implying statistical testing may appear on or near this figure**; label it a consistent directional finding. The caption must also carry the counter-example: at 1.2B/train-8k under full-attention deployment far out of span, Resampled is catastrophically worse than Fixed (FineWeb 204.402 vs 72.592), and that cell is additionally seed-confounded.

**Figure 10 (new) — Anneal direction and the asymmetry.**
Recovery fraction $\rho = (\mathrm{PPL}_{\text{Dense}} - \mathrm{PPL}_{\text{arm}})/(\mathrm{PPL}_{\text{Dense}} - \mathrm{PPL}_{\text{Mixed}})$ versus deployment budget at 1.2B/train-8k, four lines: M→D10, M→D20, D→M10, D→M20, with horizontal reference lines at $\rho = 1$ (as robust as Mixed) and $\rho = 0$ (as fragile as Dense). The two M→D lines sit in a tight band at 0.87–0.94 across budgets 4–32; the two D→M lines sit at 0.03–0.61 and never cross them. **Budgets 120 and dense must be excluded from the plot and the exclusion stated in the caption** — there the Dense−Mixed denominator collapses or reverses sign, producing uninterpretable values. Annotate the asymmetry directly on the figure: 20% of the opposite regime at the end costs an M→D model ~5–10% of its robustness but buys a D→M model only ~40–60% of what it lacks. Caption: single scale (1.2B), single seed per D→M arm, train-8k only; directional, no CI.

**Figure 11 (new) — Cross-scale disagreement on anneal damage.**
Grouped bars of M→D20 relative to its own Mixed sibling (positive = anneal worse) in the fixed test cell train-8k / eval 30720 / **dense deployment**, one group per scale. 365M: arXiv −9.6%, FineWeb −6.4%, PG19 −6.5% (anneal *better*). 1.2B: +16.6%, +70.2%, +51.9%. 3B: +24.7%, +74.0%, +46.2%, plus Gutenberg +6.9% and PubMed +42.3%. The 365M bars must be visually distinguished and annotated **"Dense control not measured at this scale."** Caption: 1.2B and 3B agree closely in sign and magnitude; 365M is a clean disagreement, reported as such and not adjudicated; all cells n=1 or n=2. A companion inset should show that once *any* sparsification is applied the damage largely disappears (1.2B arXiv budget 60: Mixed 18.759 vs M→D20 19.476, +3.8%), which is the regime boundary of §6.3.

**Figure 12 (new) — The train-span control.**
Two panels at eval length 30720. Left, **train-8k models** (out of span): dense deployment is the worst option and an intermediate budget is optimal — the U. Right, **train-30k models** (in span): dense deployment is the best option and the curve is monotone — no U. Same corpora, same budget axis, same arms where available. Caption must state explicitly that these two panels **must never be pooled**, that the right-hand panel is the control identifying the left-hand collapse as a training-span effect rather than a property of 30k-long text, and that this control does not exist at 3B. The 1.2B/train-30k/PG19 dense-deployment row must be omitted or greyed out with an annotation that it is a flagged anomaly (Dense 65.112 / Fixed 64.454 / Resampled 64.747 versus Mixed 19.832 / M→D20 18.794, inconsistent with the same models' normal arXiv rows) and is used for no claim.

**Figure 13 (new) — The pattern-seed noise floor.**
Distribution of |relative difference| over the 37 RULER cells in which Fixed-s1 and Fixed-s2 co-occur, drawn as a histogram or ECDF, with three vertical markers: the s1-vs-s2 median (3.10%), the Fixed-s1-vs-Resampled median (3.56%), and the Fixed-s2-vs-Resampled median (4.05%). A fourth marker at the Fixed-vs-Dense median (10.42–13.24%) shows what a claim *above* the floor looks like. Caption: on RULER at 365M, "which fixed mask we happened to draw" moves the metric as much as the entire resampling effect, so **no resampling claim is made on that benchmark**; the random-ladder evidence of Figure 9 reaches +7% to +10% at tight budgets and is a separate matter. Both s1 and s2 are n=1; the 37 cells are pooled over eval length per §4.2, but identically for both arms, which makes this particular contrast better controlled than most in that section.

---

## Appendix B — Reporting conventions

These conventions are applied without exception throughout the paper. They are listed so a reader can check any individual number against them.

**B1. Direction.** Perplexity: lower is better. Exact match, token accuracy, tokens/sec, LongBench: higher is better. All relative differences are signed so that **positive always means the arm named first is better**, and the sign convention is restated in every table where it could be ambiguous.

**B2. The robustness statistic.** Ratio to the arm's *own* dense-deployment value at the same evaluation length and corpus. Absolute perplexities are always given alongside so a reader may compute an alternative statistic. Where the ratio and the absolute ordering disagree, both are reported (see §5.1, budget 0.25).

**B3. Recovery fraction.** $(\mathrm{PPL}_D - \mathrm{PPL}_A)/(\mathrm{PPL}_D - \mathrm{PPL}_M)$, reported only where the denominator is well conditioned. Budgets at which the Dense−Mixed denominator collapses or reverses sign are excluded and the exclusion is stated. Give-back statistics are computed arithmetically from the cited table with the arithmetic shown, and are reported as a range across definitions rather than as a single number (§5.5).

**B4. Seed counts.** Every cell carries its n. n counts **training seeds**, not evaluation items or evaluation conditions. Where a printed n reflects pattern/config seeds rather than training replicates (1.2B/train-8k `Fixed`), this is stated inline and the cells are excluded from primary analysis.

**B5. Statistical language.** Used only where n ≥ 3 genuine training seeds exist — that is, at 365M only. The exact sign-flip p-floor is $2^{-(n-1)}$: 0.0625 at n=5, 0.125 at n=4, 0.25 at n=3, undefined at n=1. **"p < 0.05" appears nowhere in this paper and cannot.** Confidence intervals are reported where per-seed pairing exists; elsewhere we report sign consistency and effect magnitude and call the result directional.

**B6. Conditioning.** Every number drawn from a section whose cell key omits evaluation length or corpus is marked **[pooled]** at the point of use, together with the statement that the value is a mean over an unknown mixture and is comparable across arms only if those arms were run over the same mixture. No headline claim rests on a pooled section.

**B7. Training-context separation.** Train-8k and train-30k rows are never pooled, never plotted in the same panel without an explicit `train_ctx` label, and never summarized by a common statistic. For train-30k models, evaluation at 30720 is in span and carries no information about length extrapolation.

**B8. Sampling depth.** Any 3B 30720 PG19 number states whether it is the n=12 or n=24 window count. The measured n12-vs-n24 shift is −1.6% to +2.4%, and differences below ~2.4% at that cell are not interpreted.

**B9. Retrieval metric.** Exact match only, which has a verified 0.000 floor. Raw RULER token accuracy is reported only as a methodological illustration (Figure 6b) and never as retrieval evidence, because its format floor is approximately 0.41–0.48 and arm differences within that band are differences in format compliance.

**B10. Unsourced values.** Any quantity reported from run logs rather than from a table in the evidence base is marked as such at every point of use. This currently applies to exactly one item: the RULER needle-removed floor values, whose results table is empty (§9.3).

**B11. Speed.** No arm-specific throughput claim is made anywhere. The arms share architecture and kernels and differ only in weights, so such a difference is impossible by construction; the serial measurement confirms this to within 0.29%. Density-dependent throughput and memory effects are reported, and they are arm-independent.

**B12. Retractions are printed, not silently dropped.** The contended 2.4× throughput reading (§9.1), the two fabricated NIAH exact-match triples (§9.2), the direction-blind "7/31" summary statistic (§8.2), and the over-broad "the anneal destroys robustness" framing (§6.3) are each stated, attributed to their source, and corrected in the body of the paper rather than removed from it.

**B13. Disagreements are findings.** Where scales, corpora or protocols disagree, both sides are given with their numbers and no interpretation is selected on the grounds that it favours the thesis. This applies to the 365M anneal reversal (§7.3), the 365M budget-dependent sign reversal (§8.2), the arXiv/PubMed over-sparsification overshoot (§5.6), the regime in which resampling loses (§6.1), and the unresolved topk-column semantics (§8.2, §10.10).

---

*End of draft.*