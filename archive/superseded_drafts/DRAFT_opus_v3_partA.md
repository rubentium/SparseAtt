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

*End of Part 1. Part 2 follows with §5 Results in full.*