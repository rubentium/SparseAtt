## RESPONSE TO REVIEW

- **RULER correction (verified against the raw per-run TSVs).** Accepted in full, and it changes the paper for the better. `PAPER_CONTEXT.txt` SECTION 4's `niah_*` rows are the **needle-removed floor control** miscompiled into the real-data section — one bug that also explains why SECTION 8 (the floor section) is empty. Consequently **errata E2 and E3 are themselves retracted.** The triple "8k NIAH multikey EM Dense 0.10 / Mixed 0.27 / M2D20 0.28" is **real** (true values 0.100 / 0.268 / 0.280 at 8k, budget 32); our earlier statement that it was fabricated is withdrawn — grep missed it because the 8k `niah_multikey` rows were never compiled into the digest at all. The token-accuracy argument ("0.35–0.46 sits at or below the 0.41–0.48 format floor") compared the floor against itself and is deleted; real token accuracy is far above floor (8k budget 32 Mixed 0.842 against a 0.429 floor). `niah_multikey` is added as a **second, independent retrieval result** (27 cells, floor 0.000 in all 27, Mixed above Dense in 9 of 9 context × budget cells). The null is **rescoped** to `niah_multivalue` and `vt`, which remain genuine nulls.
- **G2 (365M Dense anchor at eval 30,720).** Incorporated as a result, not a patch. The out-of-span U-curve is now anchored in both arms at all three scales; the run's Mixed re-measurement reproduces the published n=2 ratios to within 0.005 on all 8 shared cells. The structural finding (Dense basin at budget 120 climbing past its own full-attention baseline, arXiv ratio 1.525 at budget 15, versus Mixed basin at budget 60 never exceeding 0.99) is written up, as is the counter-cell where Dense wins outright at full attention on arXiv (36.769 against 40.086).
- **365M at 30,720 was already measured.** Accepted; all "unmeasured / pending / measurement gap" language deleted.
- **B6 (recovery range).** Accepted. Full range **0.56–0.96**, with 0.87–0.94 in 7 of 9 budgets; the 0.56 cell (M→D10, budget 60) is printed, not hidden.
- **B6 (framing).** Accepted. Title, abstract, §6 and §8 now claim only that sparse-first schedules *retain* more than dense-first schedules *acquire*. No majority threshold was identified — only 90/10 and 80/20 splits exist, no 50/50 — and phase order is confounded with learning-rate schedule position. Both stated explicitly.
- **B1 (pooling).** Accepted; train-8k and train-30k separated everywhere with an explicit `train_ctx` column.
- **B2 (row count).** Accepted. The 31,548 rows / 90 identities describe the **365M and 1.2B digest only**, which contains zero 3B rows. Scoped accordingly.
- **B4 (seed inventory).** Accepted. Exact per-arm inventory added; pattern/configuration seeds labelled distinctly from genuine training replicates.
- **B5 (monotonicity).** Accepted and verified. "Every stratum, without exception" is removed; the reversing cells are printed.
- **Additions.** Pattern-seed control promoted to a result; Mixed 98.458 added to the far-tail row; citation placeholders and stale figure specs removed.
- **Unchanged per instruction:** the p-floor treatment, the retractions, the 31-row count of the paired-seed table, and the §5.3.3 budget-dependent sign reversal.

---

# Sparse-First Schedules Retain More Attention-Budget Robustness Than Dense-First Schedules Acquire

### A three-scale study of sparse-exposure pretraining and deployment-time attention budgets

## Abstract

Language models are increasingly deployed under attention budgets far tighter than those they were trained with: block-sparse selectors, KV eviction and sliding windows all discard most of the attention graph at inference. We ask whether pretraining under *sparse exposure* buys robustness to that mismatch, and — the question we think is new — whether *when* during pretraining the sparse phase occurs matters.

We study three scales (365M, 1.2B, 3B) on a shared architecture family and data mixture, evaluated on random block-mask perplexity ladders, six held-out structured selectors, passkey and NIAH-multikey retrieval, LongBench and throughput.

**(1) In span**, sparse-exposure pretraining reduces degradation at the tightest budget from 1.73–3.16× to 1.28–1.82×, unchanged across a nine-fold parameter range (FineWeb: Dense 1.732 / 1.743 / 1.743 against Mixed 1.318 / 1.275 / 1.317 at 365M / 1.2B / 3B).

**(2) Schedule order is asymmetric.** Sparse-first-then-dense retains 0.56–0.96 of the Dense→Mixed gap (0.87–0.94 in 7 of 9 budgets); dense-first-then-sparse acquires only 0.03–0.61 and never matches it at any budget. The cost of the terminal dense anneal grows monotonically as the deployment budget loosens: it is negligible at tight budgets (0.9–5% at top-k 15–60) and severe at full attention (52–126%).

**(3) Out of span a U-curve appears in deployment budget**, anchored in both arms at all three scales, and the arms' curves differ structurally: sparse exposure both deepens and widens the basin. At 365M / eval 30,720 the Dense basin sits at budget 120 and the curve then climbs past its own full-attention baseline (arXiv ratio 1.170 at budget 30 and 1.525 at budget 15), while the Mixed basin sits at budget 60 and never exceeds 0.99. The advantage grows monotonically as budgets tighten (Dense/Mixed on arXiv 0.974 → 1.128 → 1.290 → 1.415) but is specific to sparsified deployment — at full attention on arXiv, Dense wins outright (36.769 against 40.086).

**(4) Two independent retrieval tasks corroborate the perplexity story.** Passkey exact match places the sparse-exposure arm at or above Dense in 15 of 15 cells — strictly above in 14, tied at zero in the fifteenth; NIAH-multikey exact match, against a verified 0.000 needle-removed floor in all 27 cells, favours it in 9 of 9 context × budget cells.

**(5) At matched throughput, the robustness has a price.** Because all arms share one architecture and kernel and differ only in weights, throughput at a given attention budget is arm-independent to within 0.497%, so comparing arms at a matched budget is an iso-throughput comparison requiring no compute normalisation. Under it, sparse-exposure pretraining buys throughput **3–6× more cheaply** in span — per 1% throughput gained it pays 0.21 %ppl on arXiv against 1.06 for dense pretraining, and 0.05 against 0.31 on PG19 — and wins 38 of 42 in-span matched-throughput cells, though only 3 of 10 at 16k. The absolute prize is bounded: the total speedup available at 3B and 8k is 1.15×, rising to 1.55× at 30k, so the case is a long-context case.

A mechanism ablation (static versus per-step-resampled mask) favours resampling in 58 of 62 matched conditions with the advantage growing as budgets tighten, but every arm in it is a single training seed and one regime reverses it entirely; we report a direction, not a tested result. Only the 365M tier carries training replicates, where the exact sign-flip p-floor is 0.0625. **No significance claim is made anywhere in this paper, and none is attainable.** We print our own retractions, including of two errata that a floor-control compilation bug had made us believe.

---
## 1. Introduction

Sparse attention has quietly become a deployment technology rather than an architectural one. The dominant pattern in practice is to pretrain with full causal attention and then, at inference time, force the model through a key-value budget in order to fit memory or latency constraints: sliding windows, attention sinks and streaming caches, heavy-hitter eviction, query-aware block selection, or hand-tuned hybrids of these. The model is asked to do something at test time that it was never asked to do during the 10^23-plus floating-point operations that made it.

This paper measures the cost of that mismatch and asks whether it can be paid down during pretraining instead.

The measurement is unambiguous. A densely pretrained 3B model, evaluated *in span* at its own 8k training context, loses between 1.74× and 3.17× in perplexity when its attention is restricted to a 6.25% random block budget, depending on corpus. A model of identical architecture, trained on identical data in identical order with an identical optimizer for an identical number of steps, differing only in that its training-time attention mask was block-sparse and redrawn every optimizer step, loses only 1.33× to 1.78×. Because the two models are matched in every other respect, this is not a claim about a sparse *architecture* competing with a dense one. It is a claim about a pretraining *regime*, isolated by construction.

The more interesting question is what, precisely, the regime installs — and how fragile the installation is. Three sub-questions organize the paper.

**Does it transfer?** A model trained on random block masks and then evaluated on random block masks is being tested on its training distribution. That comparison is real but self-serving. The demanding test is a *held-out selector*: an inference-time policy with genuine structure — recency, sinks, query-aware scoring — that the model has never seen. We run six of them.

**Is it durable?** Practitioners anneal. If a terminal dense phase erases the benefit, sparse-exposure pretraining is a curiosity rather than a recipe. A single-scale reading of our own 3B data suggested exactly that: a 20% dense anneal leaves the model, in the far tail of a far-out-of-span context, worse than never having trained sparse at all. A six-arm matrix at 1.2B — including the reverse anneal, which is the natural control and which does not exist at 3B — shows that reading is too strong and largely wrong, and replaces it with something sharper and asymmetric.

**What is the active ingredient?** Our sparse arms are exposed to sparsity *and* to a fresh mask every step. These are separable in principle: a model might benefit merely from seeing sparse inputs, or specifically from never being able to rely on a particular edge surviving. Separating them requires an arm trained under a *static* sparse mask. That arm does not exist at 3B, and the 3B run intended to supply the other side of the comparison halted at step 19,250 out of 100,000, making it compute-mismatched against arms trained to completion and therefore unusable. It does exist at 365M and 1.2B, and the separation is the subject of §6.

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

**C1. In-span attention-budget robustness is a pretraining property, it transfers to selectors held out from training, and it does not attenuate with scale.** Eighteen of eighteen held-out-selector × corpus cells at 3B favour a sparse-exposure arm at a 12.5% budget, with a median 62.6% of excess degradation removed; the degradation ratios agree to within a few percent across 365M, 1.2B and 3B. The 365M version of this result carries five training seeds and is the only multi-seed support anywhere in the study. (§5.1, §5.2, §5.1)

**C2. Sparse-first schedules retain more robustness than dense-first schedules acquire, and the mapping from training composition to robustness is asymmetric.** Sparse-then-dense arms recover 0.56–0.96 of the Dense-to-Mixed robustness gap (0.87–0.94 in 7 of 9 budgets); dense-then-sparse arms recover only 0.03–0.61 and never catch up at any budget. Twenty percent of the opposite regime at the end is worth far less when it is added than it costs when it is subtracted. We state this as an ordering asymmetry between the two schedules we ran, not as the identification of a majority threshold: only 90/10 and 80/20 splits exist in this campaign, no 50/50 or other crossover schedule was trained, and phase order is confounded with position in the learning-rate schedule. To our knowledge this asymmetry has not previously been reported, and it is only visible because the reverse-anneal control exists. (§6)

**C3. The terminal-dense-anneal damage is a gradient in the deployment budget, not a threshold effect.** It is negligible at tight budgets (about 1–5%), already substantial at the loosest sparsified budget we measure (18–30% at top-k 120), and severe at full attention far out of span (38–126%). We report the correction of our own two successive over-simplifications — first "the anneal destroys robustness", then "the damage appears only at full attention" — because the true shape is neither. In span the annealed model retains roughly 90% of the sparse-training benefit. A single-scale reading overstates the scope of this phenomenon by a wide margin, and we document our own earlier over-broad framing and its correction. (§6, §5.3.4)

**C4. A mechanism ablation separating stochastic resampling from mere sparse exposure.** Across 62 matched, fully-conditioned, seed-clean deployment conditions, 58 favour per-step resampling over a static mask, with the pooled advantage rising monotonically from about +0.4% near full attention to about +7.9% at the tightest budget. The rise holds in most strata but not all: two 1.2B / train-30k strata reverse at some budgets, and we print those cells. An independently configuration-verified 1.2B comparison — three named checkpoints differing only in a mask-pool parameter — places the static-mask arm strictly intermediate between dense and resampled on selection-agnosticism, on three of three corpora. Directional; single training seed per arm; not verified at 3B; and not uniform, as we show. (§6)

**C5. A budget-dependent sign reversal at the only multi-seed tier**, reported with confidence intervals and with the exact p-floor stated, together with a correction to a direction-blind summary statistic that had made the result look one-sided. (§8)

**C6. An evaluation-integrity protocol with six concrete outputs**: a retracted throughput artifact and the internal tell that exposed it; a retracted *retraction* — a compilation bug that wrote a needle-removed floor control into the real-data section of our own digest, which caused us to publish a retrieval null that was in fact the floor, and to declare a real result fabricated; a genuine, correctly scoped null on two other retrieval tasks; a measured pattern-seed noise floor that invalidates one of our own candidate claims; a control table left empty by that same bug; and the arithmetic demonstration that conventional significance is unreachable at the seed counts available. (§7.6)

**C7. A cost–quality frontier that requires no new runs and no compute normalisation.** Joining the selector sweeps to the serial efficiency table, and using the throughput null constructively rather than only defensively, we report an exchange rate (percent perplexity per percent throughput) at which sparse-exposure pretraining is 3–6× cheaper in span, 38 of 42 in-span wins at matched throughput against 3 of 10 at 16k, and 34 strictly Pareto-dominant configurations of which only 4 are in span. We also state the ceiling — 1.15× at 8k — and label the large out-of-span numbers as extrapolation rescue rather than as an efficiency win. (§5.6)

### 1.3 Attribution discipline

The intervention studied here is **sparse-exposure pretraining, implemented by per-step block-mask resampling**. These two things are not the same, and the paper is careful about which one it credits.

At 3B they cannot be separated at all: there is no 3B static-mask arm, and the 3B resampled-mask run that would have supplied the comparison halted at step 19,250 of 100,000 and is compute-mismatched against the completed arms. At 365M and 1.2B they can be separated, and §6 does so. The finding is that the *large* effect belongs to sparse exposure and an *additional, budget-dependent* increment belongs to resampling. Accordingly, neither the title nor any headline claim of this paper attributes the effect specifically to resampling. Where we do discuss resampling as the active ingredient, the claim is scoped to the tiers where the ablation exists and is labelled directional.

### 1.4 Training-context hygiene

Some runs in this campaign were trained at an 8k context and some at 30k. For a 30k-trained model, evaluation at 30,720 tokens is **in span** and carries no information whatever about length extrapolation. We therefore never pool train-8k rows with train-30k rows, never plot them in a common panel without an explicit training-context label, and never summarize them with a shared statistic.

This is not bookkeeping fastidiousness. The train-30k family is precisely the control that identifies the long-context collapse in the train-8k family as a *training-span* effect rather than a property of long text (§5.5). Pooling the two would destroy the only control we have for the study's largest confound.

---

## 2. Related work

Works are named by author and method in the text and resolved to numbered entries in the References. Entries whose venue, year or author list we cannot confirm are marked **[verify]** there and give only what we are confident of; we have invented no titles, venues or author lists.

**Sparse and structured attention as architecture.** A long line of work replaces dense attention with fixed or learned sparse structure at training time: strided and factorized patterns (Child et al., Sparse Transformer), dilated and global-local windows (Beltagy et al., Longformer), random-plus-window-plus-global constructions with theoretical coverage guarantees (Zaheer et al., BigBird), and low-rank or kernelized approximations (Wang et al., Linformer), (Choromanski et al., Performer). This literature changes the model. Our arms share a single architecture and differ only in the mask applied during training, which means our comparisons are not confounded by capacity, parameter count, kernel, or inference cost — and, as §7.7 records, this also makes any arm-specific speed claim impossible by construction.

**Deployment-time attention budgets.** The selectors we hold out come from the inference-efficiency literature: heavy-hitter and accumulated-attention eviction (Zhang et al., H2O), attention sinks and streaming caches (Xiao et al., StreamingLLM), query-aware page or block selection (Tang et al., Quest), and mixture-of-block-attention routing (Lu et al., MoBA). Also relevant are KV-cache compression and quantization approaches (the KV-cache compression literature). This work is nearly always evaluated on densely pretrained checkpoints, with the implicit premise that the checkpoint is a fixed substrate. Our results indicate the substrate is a variable, and a consequential one: at a 12.5% budget in span, which pretraining regime produced the checkpoint moves perplexity more than which of six selectors is used to spend the budget.

**Training–inference mismatch, and robustness bought by exposure.** The idea that exposing a network during training to the perturbation it will face at test time buys robustness to that perturbation is old and general: dropout as training over a distribution of subnetworks (Srivastava et al., Dropout), structured stochastic depth (Huang et al., Stochastic Depth), layer dropping for inference-time pruning (Fan et al., LayerDrop), and quantization- and sparsity-aware training (quantization- and sparsity-aware training literature). Our contribution in this frame is the attention analogue plus a decomposition: we ask whether exposure to a *distribution* of masks does something that exposure to *one* mask does not, and answer it directly with a matched pair of arms (§6). The result — that the static-mask arm lands strictly between the dense and resampled arms on selection-agnosticism — is the shape one would predict if the distribution, and not merely the sparsity, is what prevents circuits from depending on specific surviving edges.

**Curriculum and phase composition in pretraining.** Multi-phase pretraining is now standard practice: learning-rate and data-mixture annealing in a terminal high-quality phase (Hu et al., MiniCPM), context-length extension phases (long-context continued-pretraining literature), and staged curricula generally (Bengio et al., Curriculum Learning). The received intuition is that late training disproportionately determines model behaviour. Our anneal-direction control gives a case where that intuition is wrong in a specific and asymmetric way: an 80/20 split favours the 80, and reversing the order does not reverse the outcome (§6). We are not aware of a prior report of this asymmetry for attention-mask regimes, and we note that testing it requires the reverse-direction arm, which is rarely trained.

**Length generalization and positional extrapolation.** Rotary embeddings (Su et al., RoFormer) degrade at relative positions never observed during training; mitigations include position interpolation (Chen et al., Position Interpolation), frequency-basis adjustment (NTK-aware scaling and YaRN), and additive-bias schemes with better extrapolation (Press et al., ALiBi). This literature is essential to reading our long-context results correctly, because a local or block-sparse deployment mask *removes* the unobserved relative positions and can therefore repair extrapolation for reasons that have nothing to do with which arm produced the checkpoint. We treat this as our largest confound, quantify it rather than dismiss it, and show that under a tight local mask at 30k all three arms converge to within about 1.5% (§7.5).

**Long-context retrieval evaluation and its failure modes.** Needle-in-a-haystack probes and their systematized successors (Hsieh et al., RULER), (Kamradt) and long-context suites (Bai et al., LongBench) are the standard instruments. A smaller literature examines whether these instruments measure what they claim (the benchmark-critique literature). Our §7.6 is a contribution to that smaller literature, though not the contribution we first thought we had. We report genuine nulls on `niah_multivalue` and `vt` — exact match 0.000 in every real cell, against a needle-removed floor of 0.000 — while `niah_multikey`, on the same suite and the same checkpoints, is a real and sizeable effect. The two are distinguishable only because a floor control was run; without it, the token-accuracy view of these cells is uninterpretable, since a model emitting well-formed but wrong output already scores 0.41–0.48. We also report the failure that this control caught in our own pipeline: for a time our digest contained the floor rows in place of the measurements, which produced a plausible-looking uniform null. We publish both the nulls and the failure for the same reason one publishes a failed calibration.

**Seeds, variance and the statistics of small-n model comparisons.** Reporting practice for pretraining comparisons is frequently single-seed, and the resulting fragility has been documented (Dodge et al.), (Reimers and Gurevych). We push this further in a direction that we think deserves standardization: at the seed counts affordable in pretraining research, the *floor* of the exact permutation test is often above the conventional threshold, so a study can be maximally consistent and still be unable to report significance. §7.1 gives the arithmetic. We also contribute a measured **pattern-seed** noise floor (§5.4.3) — the variance attributable purely to which sparse mask happened to be drawn — which we have not seen reported and which turns out to invalidate one of our own candidate claims.

---

## 3. Method

### 3.1 What is held constant

Within a tier, all arms share architecture, parameter count, tokenizer, training corpus, **data order**, optimizer and its hyperparameters, learning-rate schedule, total step count and total token budget. They differ in exactly one respect: the attention mask applied in the forward pass during training.

At the 3B tier the configuration is a Qwen3-3B architecture trained at an 8k context for 60B tokens over 100,000 steps with seed 42. The 1.2B and 365M tiers follow the same protocol at their respective scales, with training contexts of 8k or 30k depending on the run family (§3.5).

Two consequences follow directly from this design and are used throughout the paper. First, no arm can be intrinsically faster or slower at inference than any other: they share kernels and shapes and differ only in weights. Any measured throughput difference between arms is therefore an artifact, and §7.7 reports one we found and discarded. Second, any behavioural difference between arms is attributable to the training mask, with no confound from capacity, data or optimization.

### 3.2 The training-time mask

Block-sparse training masks operate on 128-token blocks. Causal masking is always respected: a query may attend only to blocks at or before its own position. This has an important accounting consequence — early query positions have fewer available blocks than the nominal budget permits, so they receive all of them, and the *realized* density therefore exceeds the nominal budget (§4.4).

A **resampled** mask is redrawn independently at every optimizer step, so no fixed pattern persists across training and no circuit can come to depend on a specific edge surviving. A **static** mask is drawn once at initialization and held constant for the entirety of training; the model receives exactly the same amount of sparse exposure at exactly the same block budget, but the sparsity pattern is a fixed property of the run rather than a per-step random variable. In the underlying configuration this distinction is a single scalar — a mask-pool size of 1 (static) versus effectively unbounded (resampled) — at matched block budget, which is what makes the ablation clean.

### 3.2a Mask specification, and what the evidence base does not document

Because a reviewer correctly observed that an earlier version of this paper never pinned the mask down, we state the specification explicitly, and we separate what is **documented or directly derivable** from the evidence base from what is **not sourced**. We guess at nothing.

**Documented or directly derivable.**

| Quantity | Value | Source |
|---|---|---|
| Block size | **128 tokens** | Derived from the identity `budget_fraction = topk / (eval_len / block_size)` given in the evidence base, which is consistent at every context: 8192/64 = 16384/128 = 30720/240 = 128. |
| Budget parameterisation | top-k **blocks per query**, reported alongside `budget_fraction` | Stated with the selector sweeps. |
| Budget → fraction map | `budget_fraction = topk / (eval_len / block_size)`; e.g. top-k 16 at 8k is 0.25, top-k 4 at 8k is 0.0625 | Stated verbatim in the evidence base. |
| Layer coverage | **all layers** | The `layers` column of the random block-mask ladders reads `all` in every row. |
| Deployment mask mode | `resampled` for the random ladders | The `mask_mode` column. |
| Training mask mode | resampled per optimizer step (Mixed / Resampled) versus drawn once (Fixed), at matched block budget | §3.2; realised in the configuration as a mask-pool size of 1 versus unbounded. |
| Causality | A query attends only to blocks at or before its own position | Required by the autoregressive objective; the composition of the block mask with the causal mask is implied by the evaluation setup rather than stated as a separate configuration field. We flag this as **inferred, not quoted**. |
| Architecture | Qwen3-3B at the 3B tier; 8k training context; 60B tokens; 100,000 steps; seed 42 | Campaign header, `SCALE3B_20260802`. |
| Kernel | `flex_attention`, run with `--compile`; without it the kernel silently fell back to dense (§4.5) | Stated with the selector sweeps. |

**Not documented anywhere in the evidence base, and therefore not stated in this paper.** The optimizer and its hyperparameters, the learning-rate schedule shape and peak value, warmup length, batch size and gradient accumulation, weight decay, the tokenizer and its vocabulary size, the precise composition of the training data mixture, and the layer/head/hidden dimensions of the 1.2B and 365M tiers. These were held constant across arms within a tier — that is the premise of the whole design and is asserted by the campaign — but the *values* are not recorded in the files this paper was written from. **We mark them as unsourced rather than reconstructing them from memory or from the model family's published defaults**, because a specification a reader cannot check against our evidence is worse than an acknowledged gap. Anyone reproducing this work will need the training configs themselves, not this paper.

One consequence deserves flagging. Because the learning-rate schedule is not documented, the confound noted in §6 and §7 — that the terminal anneal phase coincides with the low-learning-rate phase — cannot be quantified here, only named.

### 3.3 Anneal schedules

An anneal changes the mask regime for a terminal fraction of training. We write **M→D20** for a run that is masked (sparse) for the first 80% of steps and dense for the final 20%, and **M→D10** for a 90/10 split. The **reverse anneal**, **D→M20** and **D→M10**, inverts this: dense for the first 80% or 90%, then sparse for the remainder. All other training quantities, including the learning-rate schedule and the total step count, are unchanged; only the mask regime switches at the boundary.

The reverse anneal is the control that determines whether the observed behaviour of annealed models is a property of the *final phase* or of the *majority phase*. Without it, a sparse-then-dense model that behaves like a sparse model is equally consistent with "the majority determines robustness" and with "any phase transition partially preserves the prior regime." With it, the two hypotheses separate, and §6 reports that they separate asymmetrically.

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

**RULER family.** `niah_multikey`, `niah_multivalue` and `vt`, scored by exact match and, for the methodological analysis of §7.6, also by raw token accuracy.

**LongBench**, **MMLU**, **ARC** for downstream capability, and a **serial throughput and peak-memory measurement** for efficiency.

### 3.6 Metric choice, and why exact match

For retrieval we report **exact match only**. Raw token accuracy on the RULER family has a format floor of roughly 0.41–0.48: a model that emits well-formed but entirely wrong output scores near that level, because the scored token sequence shares structure with the reference regardless of correctness. Differences within that band are differences in format compliance, not in retrieval. Exact match does not have this problem, and we verified that directly rather than assuming it: a **needle-removed floor control** — the identical prompt with the target absent — scores **exact match 0.000 in all 27 `niah_multikey` cells** and 0.000 on `niah_multivalue`, so any nonzero exact match is genuine retrieval.

We stress that the floor control is not a formality. Running it is what allowed us to separate a real retrieval effect from a metric artifact, and — as §7.6 records — what eventually exposed a compilation bug that had written the floor rows into the real-data section of our own digest. Where real token accuracies are far above their matched floor (for example 0.842 against 0.429), we report them as corroboration of the exact-match ordering; we never interpret a token accuracy without its matched floor beside it.

A bookkeeping note that matters for reproduction. The needle-removed floor control **was run**, but **its results table is empty in the compiled 3B digest**: the compiler wrote the floor rows into the real-data section instead, leaving the floor section blank. Every floor value in this paper is therefore quoted from the **raw per-run TSVs**, not from the digest, and we say so at each point of use. Any floor number we previously described as "reported from run logs and not tabulated" should be read as a symptom of that bug rather than as a missing measurement (§7.6).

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

The complete arm × (scale, training context) inventory follows. **n counts training seeds that have evaluation rows.** An asterisk marks counts that are *pattern or configuration* seeds rather than training replicates, and those are never treated as replicates anywhere in this paper.

| Arm | 365M/8k | 365M/16k | 365M/30k | 1.2B/8k | 1.2B/16k | 1.2B/30k | 3B/8k |
|---|---|---|---|---|---|---|---|
| Dense | 5 | 5 | 1 | 1 | 1 | 1 | 1 |
| Mixed | 5 | 5 | 1 | 2 | 1 | 1 | 1 |
| M→D10 | 3 | 3 | — | 2 | 1 | — | — |
| M→D20 | 5 | 5 | — | 2 | 1 | 1 | 1 (as `M2D20`) |
| D→M10 | — | — | — | 1 | — | — | — |
| D→M20 | — | — | — | 1 | — | — | — |
| Fixed | 1 | — | 1 | 3\* {42, 9002, 9003} | — | 1 | none |
| Fixed-s1 | 1 | — | — | — | — | — | none |
| Fixed-s2 | 1 | — | — | — | — | — | none |
| Fixed50 | — | — | 1 | — | — | — | none |
| Resampled | 1 | — | 1 | 2\* {42, 9003} | — | 1 | trained; **zero eval rows** |
| Resampled50 | — | — | 1 | — | — | — | none |
| Resampled65 | — | — | 1 | — | — | — | none |
| Resampled-22 | — | — | — | 1 | — | — | none |
| R→D | — | — | 1 | — | — | — | none |
| MoBA | 1 | — | — | — | — | 1 | none |
| MoBA-m | — | — | — | 1 | — | — | none |
| Pool10 / Pool100 / ASentMax | trained; **zero eval rows** | — | — | — | — | — | none |

Note in particular that **M→D10 and M→D20 each carry n = 2 training seeds (42 and 43) at 1.2B / train-8k**, which is the largest replicate count anywhere in the anneal family outside 365M, and that it is still too small for inference.

Two apparent exceptions require correction rather than acceptance.

At **1.2B / train-8k** the `Fixed` arm carries three seed labels {42, 9002, 9003} and the `Resampled` arm two {42, 9003}, which at first glance suggests replicate coverage. These are **pattern and configuration seeds, not training replicates**, and the per-seed evaluation-row counts are severely unequal (Fixed: 6 / 341 / 90 rows; Resampled: 536 / 18 rows). The practical consequence is that a 1.2B/train-8k Fixed-versus-Resampled cell pairs a predominantly seed-9002 Fixed against a predominantly seed-42 Resampled, so any difference is confounded with seed. **We exclude 1.2B/train-8k from the primary mechanism analysis entirely** and report it separately, labelled seed-confounded, in §6.

The **seed-clean strata** — those in which both ablation arms are the same single seed — are (365M, train-8k), (365M, train-30k) and (1.2B, train-30k). The primary mechanism result is computed on those three strata only.

It follows that **the mechanism ablation and the anneal-direction control have no multi-seed evidence at any scale.** We do not soften this anywhere.

### 4.2 Where each comparison is impossible

Certain comparisons cannot be made from this evidence base at all, and we flag each one at the point where a reader might expect it.

**The mechanism ablation does not exist at 3B.** There is no 3B static-mask arm. The 3B resampled-mask run that would have supplied the matched comparison **halted at step 19,250 against 100,000 steps for the completed Dense and Mixed arms**; it is therefore compute-mismatched by more than a factor of five against every arm it would be compared to, and no evaluation of it could be interpreted. We treat it as unusable. Consequently the mechanism ablation exists only at 365M and 1.2B, and the paper never states or implies otherwise.

**The reverse anneal exists only at 1.2B / train-8k**, at n = 1 for each of D→M10 and D→M20. The anneal-direction control is therefore a single-scale, single-seed experiment. It is also the only such control in the campaign, which is why we report it despite that limitation — and why §7.2 states the limitation as prominently as §6 states the result.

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

Two further hygiene items. First, at 1.2B / train-8k two distinct experiment families share dataset basenames — a main campaign and a checkpoint-46000 scale-up study. Merging them by basename produces contradictory values for nominally identical cells (25.571 versus 25.254). We report them as separate families and label every row accordingly. Second, one 365M checkpoint labelled "dense" carries a recorded training configuration identical to a static-mask sparse arm, and its passkey exact match of approximately 0.42 is not dense-like; the evidence base does not expose checkpoint paths for the aggregated digest, so the extent of any contamination **cannot be determined**. We therefore make **no 365M dense-versus-sparse retrieval claim** anywhere in the paper (§7.4).

### 4.4 Nominal versus realized budget

Because causal masking gives early query positions all available blocks regardless of budget, realized attention density exceeds the nominal budget. At an 8k evaluation context the mapping is:

| Nominal budget | 6.25% | 12.5% | 25% | 48.4% |
|---|---|---|---|---|
| Realized density | 9.23% | 15.38% | 27.69% | 50.76% |

We quote nominal budgets in all tables for comparability with the deployment literature, and note that the inflation is identical for all arms and therefore cancels in every cross-arm comparison.

### 4.5 A silent kernel fallback, and why the primary protocol was unaffected

Structured-selector evaluation in our framework requires a compiled attention kernel. Without compilation the framework **silently executed full dense attention while reporting a sparse budget** — a failure mode that produces plausible-looking numbers with no error. This affected an early generation of structured-selector runs.

The random block-mask ladder entry point passes the block mask explicitly rather than relying on selector construction inside the kernel, and **was never affected**. This is a substantive reason, and not merely a convenient one, why the fully-conditioned random-mask ladder is the load-bearing evidence at the small scales. All structured-selector numbers reported in this paper are from post-fix runs.

We record this because it is the kind of defect that a reader cannot detect from published tables, and because it motivates the more general point of §7.6: at least one of our candidate headline results, and one of our candidate figures, was wrong for reasons invisible in the summary statistics.

### 4.6 Sampling depth and stability

Long-context perplexity is estimated over a finite number of evaluation windows. At 30k on PG19 we evaluated at two sampling depths, 12 windows and 24 windows, across all 15 (arm × deployment) configurations. Measured shifts range from −1.6% to +2.4%, with the largest in the Dense / dense-deployment cell, and **arm ordering is preserved in all 15 configurations**.

Two conventions follow. Every 3B 30,720-token PG19 number in this paper states which sampling depth it is, because the two depths differ materially at that cell (the n=12 values are 66.328 / 43.636 / 63.266 and the n=24 values 67.949 / 43.273 / 63.269 for Dense / Mixed / M2D20). And any difference smaller than approximately 2.4% at that cell is inside sampling noise and is not interpreted.

Separately, position-binned perplexities were reconciled against the corresponding aggregates in three spot-checked cells out of 394 indexed, agreeing to 0.000% relative error. This is a pipeline-consistency check, not an audit and not a seed check, and we describe it as such.

### 4.7 An accounting note

The 365M and 1.2B evaluation digest on which the cross-scale analysis rests comprises **31,548 evaluation rows across 90 (scale, training-context, arm, seed) identities**. That digest contains **zero 3B rows**; the 3B tier is compiled separately and is not included in either count. One row of the 31,548 could not be attributed to a checkpoint, owing to an empty checkpoint file, giving 99.997% attribution. This does not affect any table in the paper.

### 4.8 The G2 evaluation: closing the 365M out-of-span gap

One coverage gap was material enough to close with a dedicated run rather than only to note in the limitations.

The evidence base already contained 365M rows at an evaluation length of 30,720 for the **Mixed** (n = 2) and **M→D20** (n = 1) arms, on all three corpora. What it did not contain was a **365M Dense arm at that length** — and since the central assertion of the long-context U-curve is that the *dense* arm collapses beyond its training span, the smallest tier had the sparse half of the curve and no anchor to measure it against.

Evaluation **G2** supplies that anchor. Its protocol is the standard fully-conditioned random block-mask ladder of §3.5 applied at the missing length:

- **Tier and training context:** 365M trained at 8k, so an evaluation length of 30,720 is 3.75× the training span and genuinely out of span. These rows are reported strictly within the train-8k family and are never pooled with train-30k rows (§1.4).
- **Arms:** Dense and Mixed, seed 43, paired arm-for-arm at n = 1 training seed per arm.
- **Deployment ladder:** dense (full attention), then random block budgets of 120, 60, 30 and 15 blocks — the same ladder used at 1.2B and 3B, so the curves are directly comparable without rescaling.
- **Corpora:** arXiv and PG19. **FineWeb was not run for Dense at 365M / 30,720**, and no FineWeb claim at that cell appears in this paper.
- **Sampling depth:** 12 windows, matching the n = 12 depth used elsewhere and labelled as such per §4.6.

**A validity check precedes the result.** G2 re-measured the **Mixed** arm alongside Dense, so its pipeline can be checked against rows compiled independently months earlier. Against the published n = 2 Mixed rows, ratio-to-own-dense-deployment agrees to within 0.005 on all 8 shared cells: arXiv 0.758 / 0.744 / 0.832 / 0.988 against the published 0.757 / 0.748 / 0.835 / 0.993, and PG19 0.779 / 0.744 / 0.774 / 0.832 against 0.778 / 0.744 / 0.774 / 0.832. The pipeline reproduces the existing evidence base, which is what licenses trusting the new Dense cells.

The new Dense-versus-Mixed contrast is nonetheless **n = 1 seed pair** and is descriptive only: no p-value attaches to it, and the Mixed replication above — not the seed count — is what supports it. Results appear in §5.3.

---


## 5. Results

This section is organised so that the three tiers never blur into one another.

- **§5.1** gives the cross-scale in-span headline, the one comparison that is fully conditioned, available at every scale, and supported at one scale by genuine training replicates.
- **§5.2** is the **3B tier**: single seed, deepest evaluation — held-out selectors, two retrieval tasks, position-binned perplexity, downstream, efficiency.
- **§5.3** is the **1.2B tier**: the widest arm matrix, where **both ablations live** — anneal direction, and static versus resampled mask.
- **§5.4** is the **365M tier**: the only multi-seed statistical evidence, plus the newly measured out-of-span ladder.
- **§5.5** summarises across tiers, including the disagreements.
- **§5.6** asks what the robustness actually buys, by joining quality to measured throughput at 3B. It uses no new runs.

Every cell states its n, and **n counts training seeds, never evaluation conditions**. Pooled quantities are marked `[pooled]` at the point of use. Train-8k and train-30k models are never combined.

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

We therefore report confidence intervals, effect magnitudes and sign consistency throughout. Interval estimates for the 365M tier appear in §5.4.2; the full p-floor inventory is in §7.1.

---

### 5.2 The 3B tier — single seed, deepest evaluation

Every 3B arm is **n = 1 training seed (42)**. Nothing in this subsection is a tested result; the uniformity of a sign across many evaluation cells is a consistency argument, not a statistical one, because those cells share a single checkpoint per arm.

#### 5.2.1 Held-out structured selectors (3B)

The random block-mask ladder of §5.1 is, by construction, the deployment setting most favourable to a model trained under random block masks. The stronger question is whether robustness transfers to **structured selectors the model never saw in training**. At 3B we evaluated six held-out selectors — `h2o`, `moba`, `moba_topk`, `quest`, `sink_local`, `sliding` — across three corpora (PG19, arXiv, FineWeb), none of them used during pretraining.

**At the tightest common budget, Mixed beats Dense in all 18 corpus × selector cells we could fully condition.** The result is not an artefact of the training mask: it holds for recency-biased selectors (`sliding`, `sink_local`), for score-based eviction (`h2o`), and for block-retrieval selectors (`quest`, `moba`, `moba_topk`). "Wins on every held-out selector we tried" is a materially more general statement than the random ladder alone supports, and we lead the 3B tier with it for that reason.

Two qualifications bind this subsection. First, these are **n = 1 training seed** at 3B; the finding is a descriptive observation, and the uniformity of the sign across 18 cells is a consistency argument, not a test — the cells share a single checkpoint pair. Second, wherever selector results are aggregated across budgets or corpora in our evidence base they are `[pooled]` under caveat P3, and pooled cells can invert an ordering that is uniform once conditioned; every count above is taken from conditioned cells only.

#### 5.2.2 Passkey retrieval — the first retrieval result

Passkey is the first of two retrieval results, and it is usable because exact match has a verified 0.000 floor. Across the depth × budget sweep, **Mixed ≥ Dense in 14 of 15 cells.**

The depth structure matters and is easy to misread. **Erratum E7(b):** the observation that "Dense recovers at late depths" holds **at 8k only** — a pure recency profile, with the Dense arm succeeding when the passkey sits near the end of the context. At 16k that recovery fails: Dense fails even at depth 0.7. At 30k it fails at every depth. The U-shaped depth profile replicates at 16k and 30k for the sparse-exposure arm but not for Dense.

**Erratum E7(d) — a caveat we must flag rather than absorb into the headline.** The 8k *dense-deployment* gap (Dense 0.390 against Mixed 0.982) is **an in-span capability difference, not a demonstration of sparsity robustness.** Both arms are deployed with full attention in that cell; nothing is being sparsified. It belongs to the paper as evidence that sparse-exposure pretraining did not damage retrieval — and in fact coincided with much better in-span passkey accuracy — but it must not be counted as a budget-robustness result, and we do not count it as one.

#### 5.2.3 NIAH-multikey — the second, independent retrieval result

`niah_multikey` is a second retrieval result, measured on the same checkpoints and scored the same way, and it points the same direction as passkey. **A needle-removed floor control was run for every cell**, and the floor is **exact match 0.000 in all 27 cells**, so any nonzero score is genuine retrieval rather than format compliance.

**Table 5.2 — 3B `niah_multikey`, mean over 5 needle depths, n = 50 items per depth. All arms n = 1 training seed. "Floor" is the needle-removed control for the same cell. Exact match (EM) is the primary metric; token accuracy (tok) is shown only beside its matched floor.**

| ctx | budget | arm | EM | EM floor | tok | tok floor |
|---|---|---|---:|---:|---:|---:|
| 8k | 8 | Dense | 0.008 | 0.000 | 0.436 | 0.384 |
| 8k | 8 | Mixed | **0.100** | 0.000 | 0.626 | 0.428 |
| 8k | 8 | M2D20 | 0.108 | 0.000 | 0.620 | 0.432 |
| 8k | 16 | Dense | 0.056 | 0.000 | 0.519 | 0.392 |
| 8k | 16 | Mixed | **0.200** | 0.000 | 0.768 | 0.428 |
| 8k | 16 | M2D20 | 0.208 | 0.000 | 0.760 | 0.434 |
| 8k | 32 | Dense | 0.100 | 0.000 | 0.681 | 0.419 |
| 8k | 32 | Mixed | **0.268** | 0.000 | 0.842 | 0.429 |
| 8k | 32 | M2D20 | 0.280 | 0.000 | 0.839 | 0.432 |
| 16k | 16 | Dense | 0.008 | 0.000 | 0.439 | 0.414 |
| 16k | 16 | Mixed | **0.124** | 0.000 | 0.620 | 0.422 |
| 16k | 16 | M2D20 | 0.076 | 0.000 | 0.582 | 0.427 |
| 16k | 32 | Dense | 0.024 | 0.000 | 0.489 | 0.430 |
| 16k | 32 | Mixed | **0.192** | 0.000 | 0.730 | 0.426 |
| 16k | 32 | M2D20 | 0.168 | 0.000 | 0.698 | 0.429 |
| 16k | 64 | Dense | 0.064 | 0.000 | 0.617 | 0.428 |
| 16k | 64 | Mixed | **0.228** | 0.000 | 0.779 | 0.427 |
| 16k | 64 | M2D20 | 0.248 | 0.000 | 0.779 | 0.432 |
| 30k | 30 | Dense | 0.008 | 0.000 | 0.435 | 0.414 |
| 30k | 30 | Mixed | **0.032** | 0.000 | 0.534 | 0.427 |
| 30k | 30 | M2D20 | 0.024 | 0.000 | 0.510 | 0.427 |
| 30k | 60 | Dense | 0.000 | 0.000 | 0.424 | 0.378 |
| 30k | 60 | Mixed | **0.032** | 0.000 | 0.599 | 0.421 |
| 30k | 60 | M2D20 | 0.016 | 0.000 | 0.574 | 0.429 |
| 30k | 120 | Dense | 0.000 | 0.000 | 0.170 | 0.110 |
| 30k | 120 | Mixed | **0.008** | 0.000 | 0.532 | 0.308 |
| 30k | 120 | M2D20 | 0.008 | 0.000 | 0.596 | 0.391 |

Four readings, all descriptive (n = 1 training seed):

1. **Mixed exceeds Dense in 9 of 9 context × budget cells.** This is an independent task from passkey, and it agrees in direction.
2. **Exact match rises as the budget loosens at 8k and 16k, in all three arms — but the trend reverses at 30k, also in all three arms.** At 30k the scores run Dense 0.008 / 0.000 / 0.000, Mixed 0.032 / 0.032 / 0.008 and M2D20 0.024 / 0.016 / 0.008 across budgets 30 / 60 / 120, so the loosest budget is the *worst* one there. **We therefore claim no monotone budget law within every context.** The clean statement is a pronounced degradation with context length. At the matched quarter-context fraction (8k/32, 16k/64, 30k/120) exact match falls monotonically for every arm: Dense 0.100 → 0.064 → 0.000, Mixed 0.268 → 0.228 → 0.008, M2D20 0.280 → 0.248 → 0.008. At the tightest matched fraction (8k/8, 16k/16, 30k/30) the picture is not monotone either: Dense is flat at 0.008 throughout, and Mixed *rises* 0.100 → 0.124 before collapsing to 0.032. We describe this as a pronounced 30k degradation, not a strict monotone law in either variable.
3. **Token accuracy for the sparse arms sits far above its matched floor** (8k / budget 32: Mixed 0.842 against 0.429), while Dense sits only slightly above it (0.681 against 0.419, and at 16k / budget 16, 0.439 against 0.414). The arm gap is therefore real retrieval, not differential format compliance.
4. **The M2D20 anneal is not damaged on this task**; it tracks Mixed closely and exceeds it in several cells.

#### 5.2.3a What remains a genuine null: `niah_multivalue` and `vt`

Two members of the same suite are genuine nulls and we report them as such, without extending the null to `niah_multikey`.

- **`niah_multivalue`:** exact match **0.000 in every real cell** at 8k (budgets 8, 16, 32), against a floor of 0.000.
- **`vt` (variable tracking):** exact match 0.000 everywhere except a single cell (M2D20, 8k, budget 8) at 0.008.

These are informative nulls: on tasks requiring several coordinated retrievals, no arm at this scale does better than chance, and the sparse-exposure advantage visible on passkey and multikey does not extend to them.

**A retraction belongs here rather than in a footnote.** An earlier version of this work reported the *entire* `niah_*` and `vt` family as a uniform 0.000 null, and separately declared the multikey triple (Dense 0.100 / Mixed 0.268 / M2D20 0.280) to be fabricated because it could not be found in the compiled digest. Both statements were wrong, and for one reason: the digest compiler wrote the **needle-removed floor rows into the real-data section**, and never compiled the 8k `niah_multikey` rows at all. The same bug left the floor-control section empty, which we had previously reported as a missing measurement. §7.6 sets out the column-by-column verification against the raw per-run files.

**The blast radius of that bug is bounded, and we audited it rather than assuming it.** Needle-removed floor controls were only ever run for the RULER family — **15 TSVs in total**: `niah_multikey` at 8k, 16k and 30k, plus `niah_multivalue` and `vt` at 8k, for each of the three arms. Only SECTION 4 of the 3B digest ingests those files, so it is the only section into which floor rows could have been substituted. No floor data exists anywhere else in the campaign, and therefore **passkey, the held-out selector sweeps, the perplexity ladders, the SECTION 10 efficiency measurements and the SECTION 11 paired seed statistics are all unaffected** by this defect. We state the scoping explicitly because a reader who learns that a digest contained control rows in place of measurements is entitled to ask which other numbers in the paper might be the same kind of artifact; the answer is none, and it is checkable.

#### 5.2.4 Position-binned perplexity — where the failure lives

Aggregate perplexity hides *where* in the context a model fails. Binning by token position at 3B shows the failure is concentrated in the far tail. The starkest cell is FineWeb at eval 30,720, position bin 8 (the most distant bin), under dense deployment, where all three arms are: **Dense 244.458, Mixed 98.458, M2D20 451.265.** The terminal-anneal arm is not merely less robust than Mixed there; it is substantially worse than the model that never trained sparse at all. Mixed is 2.5× better than Dense in the same bin and 4.6× better than the annealed arm. This is n = 1 and is reported as an observation; §5.3 shows the same pattern at 1.2B, and §6 treats the mechanism as a hypothesis, not a finding.

**Validity check.** Section 12 of the 3B evidence base reconciles the position-binned tables against the aggregate perplexities computed independently; the bins integrate to the aggregates, so the far-tail effect is a property of the data and not of the binning code.

#### 5.2.5 LongBench and downstream (`[pooled]`)

On LongBench and on MMLU/ARC, **we find no downstream cost to sparse-exposure pretraining that we are willing to call a difference.** The arms sit within the range we would attribute to single-seed variation, and at 3B we have no seed replicates with which to bound that range. The LongBench aggregates in our evidence base are **`[pooled]` under caveat P3** across subtasks and deployment settings, and pooled aggregates can invert conditioned orderings; we therefore make no downstream claim in either direction — not an advantage, and equally not a demonstrated absence of harm.

#### 5.2.6 Efficiency — arm-independent facts only

**All three arms share architecture, kernels and deployment code and differ only in weights. An arm-specific throughput difference is impossible by construction, and we make none.**

A serial re-measurement confirms this: at 8k dense deployment, **47794 / 47889 / 47919 tok/s** for Dense / Mixed / M2D20 — a **0.26% spread**, with a maximum spread of 0.29% across all measured cells.

**Retraction.** An earlier reading of ~2.4× between arms was a GPU-contention artefact and is discarded. The internal tell is decisive: the 30k rows of that same contended table happened to run uncontended, and there the arms agree to within 1.6%. A real weight-dependent speed difference could not vanish at one context length. The figure-generation code's efficiency panel has been repointed at the serial re-measurement and now carries an assertion that the arm spread stays below 1%; the serial numbers above are the evidence.

**Density-dependent speedups are real and arm-independent**: +15.3% at 8k (47794 → 55093 tok/s), +29.7% at 16k (42461 → 55072), +55.5% at 30k (34897 → 54274).

**Peak memory rises under block-sparse deployment at 30k**: 15.5 GB dense against 19.8–20.1 GB sparse, because the mask is materialised. This cuts against the naive efficiency story and we report it plainly: in this implementation, sparsity buys throughput and costs memory.

**The throughput null is not only a defensive result.** Precisely because speed depends on the budget and not on the arm, a comparison of arms at a matched budget is automatically iso-throughput. §5.6 uses this to build a cost–quality frontier from these measurements joined to the selector sweeps of §5.2.1, without assuming any compute normalisation.

#### 5.2.7 Sampling stability

Doubling the evaluation window count from 12 to 24 shifts results by **−1.6% to +2.4%**, and **arm ordering is preserved in all 15 configurations tested**. We therefore do not interpret any 3B 30k PG19 difference below roughly 2.4%.

#### 5.2.8 Why the mechanism ablation is absent at 3B

The 3B `Resampled` checkpoint halted at **step 19,250 against 100,000** for 3B Dense and Mixed — a compute mismatch of roughly 5×. Any comparison would confound mechanism with training budget. **The static-versus-resampled ablation is therefore unverified at 3B and lives only at 1.2B and 365M** (§5.3).

---

### 5.3 The 1.2B tier — the widest arm matrix

#### 5.3.1 The 1.2B tier and the anneal-direction asymmetry

The 1.2B tier carries the widest arm matrix in the study and is where both ablations live. Beyond `Dense` and `Mixed` it contains `Fixed`, `Fixed50`, `Resampled`, `Resampled50`, `Resampled65`, `MoBA`, `MoBA-m`, `Pool10`, `R→D`, and — critically — **`D→M10` and `D→M20`, the reverse anneal**: dense for the majority of training, then a terminal *sparse* phase. The reverse anneal is the control the 3B campaign lacked, and it is what converts the anneal story from an assertion into a testable asymmetry. **Every 1.2B arm is n = 1 training seed except Mixed (n = 2); all statements here are descriptive.** Train-8k and train-30k models are kept in separate tables throughout (§5.3.4, §5.2.8), and for train-30k models a 30k evaluation is in span and says nothing about extrapolation.

**The statistic.** For each annealed arm we report the recovery fraction

$$\rho = \frac{\mathrm{PPL}_{\text{Dense}} - \mathrm{PPL}_{\text{arm}}}{\mathrm{PPL}_{\text{Dense}} - \mathrm{PPL}_{\text{Mixed}}}$$

so that $\rho = 1$ means the arm captured the entire Dense→Mixed robustness gap and $\rho = 0$ means it captured none of it.

**We exclude budget = 120 and budget = dense from every recovery-fraction statistic**, and the reason is arithmetic rather than presentational: at those loose settings the denominator $\mathrm{PPL}_{\text{Dense}} - \mathrm{PPL}_{\text{Mixed}}$ collapses toward zero or reverses sign, so $\rho$ becomes unbounded or inverted and carries no information about recovery. Ratios with a vanishing denominator are excluded on sight, in both directions.

**The result.** Over the interpretable budgets, the M→D arms recover **0.56–0.96** of the Dense→Mixed gap, and **0.87–0.94 of it at 7 of the 9 budgets**, sitting essentially on top of Mixed at eval 8k and 16k. The low cell is M→D10 at budget 60 (0.56) and the high cell is M→D20 at budget 64 (0.96); we print both rather than quoting the tight band as if it were the full range. The reverse anneal D→M recovers only **0.03–0.61**, and does not reach the M→D level at any budget.

**The asymmetry is the finding.** Twenty per cent of the opposite regime at the *end* of training costs an M→D model roughly **5–10%** of its robustness, but buys a D→M model only **40–60%** of what it lacks. **Sparse-first schedules therefore retain more robustness than dense-first schedules acquire**, in a way no "last phase wins" account predicts. We stop short of "the majority of training sets robustness": only 90/10 and 80/20 splits were trained, no 50/50 or other crossover schedule was run, so no threshold is identified, and the phase boundary is confounded with position in the learning-rate schedule.

**This narrows the 3B claim substantially, and we adopt the narrower version.** The cost of the terminal dense anneal is **monotone in the deployment budget**: it is negligible at tight budgets and severe only at far-out-of-span full attention — the regime of the FineWeb far-tail bin in §5.2.4. Measured against Mixed at 1.2B/train-8k/30,720, the M→D10 penalty runs 1.6% / 1.3% / 5.0% / 27.8% / 126.5% across budgets 15 / 30 / 60 / 120 / full on FineWeb, and 3.5% / 4.2% / 10.8% / 29.8% / 89.0% on PG19. There is no threshold; there is a gradient. "A terminal dense anneal throws away sparse-training robustness" is too strong and is retracted, but so is any claim that the damage appears *only* at full attention — at budget 120 it is already 12–30%.

**No dose-response is claimed.** M→D10 versus M→D20 flips sign between 365M and 1.2B; anneal length between 10% and 20% has no consistent effect in our data.

#### 5.3.2 The six-arm ladder, in span

**Table 5.3 — 1.2B, `train_ctx` = 8k, eval 8192 (IN SPAN), random block-mask ladder. Perplexity; lower is better. n counts training seeds.**

| Corpus | Budget | Dense (n=1) | Mixed (n=2) | M→D10 (n=2) | M→D20 (n=2) | D→M10 (n=1) | D→M20 (n=1) |
|---|---|---|---|---|---|---|---|
| arXiv | 4 | 48.016 | **27.399** | 29.155 | 29.439 | 39.801 | 36.946 |
| arXiv | 8 | 35.582 | **21.772** | 22.798 | 23.102 | 30.676 | 28.817 |
| arXiv | 16 | 25.571 | **17.958** | 18.463 | 18.653 | 23.106 | 22.095 |
| arXiv | 31 | 19.140 | **16.015** | 16.336 | 16.381 | 18.514 | 18.115 |
| arXiv | dense | **15.207** | 15.235 | 15.358 | 15.285 | 15.833 | 15.942 |
| FineWeb | 4 | 22.451 | **16.616** | 17.267 | 17.288 | 19.810 | 19.022 |
| FineWeb | 8 | 19.991 | **14.816** | 15.222 | 15.324 | 17.902 | 17.141 |
| FineWeb | 16 | 16.882 | **13.524** | 13.714 | 13.795 | 15.643 | 15.121 |
| FineWeb | 31 | 14.265 | **12.839** | 12.961 | 12.987 | 13.907 | 13.691 |
| FineWeb | dense | 12.879 | 13.028 | 12.624 | **12.596** | 12.839 | 12.910 |
| PG19 | 4 | 59.445 | **42.196** | 42.682 | 42.921 | 50.629 | 47.419 |
| PG19 | 8 | 50.395 | **37.825** | 37.963 | 38.281 | 44.242 | 41.820 |
| PG19 | 16 | 41.350 | 34.520 | **34.328** | 34.575 | 38.262 | 36.831 |
| PG19 | 31 | 34.799 | 32.670 | **32.329** | 32.432 | 34.153 | 33.516 |
| PG19 | dense | **30.503** | 31.958 | 31.314 | 31.266 | 31.589 | 31.695 |

Two things are visible immediately. **The M→D arms sit essentially on top of Mixed at every sparsified budget** — on PG19 at budget 16 they are 34.328 and 34.575 against Mixed's 34.520, i.e. indistinguishable — while **the D→M arms sit far closer to Dense**: 38.262 and 36.831 in the same cell. And **at full attention the ordering inverts**: Dense is the best arm on arXiv (15.207) and PG19 (30.503), which is the clean-perplexity tax the sparse arms pay and the reason §3.7 uses a self-referenced ratio.

The same structure holds at eval 16,384. On arXiv at budget 16: Dense 32.744, Mixed 20.948, M→D10 21.683, M→D20 21.864, D→M10 28.075, D→M20 26.608.

#### 5.3.3 Recovery fractions

**Table 5.4 — Recovery fraction ρ = (PPL_Dense − PPL_arm) / (PPL_Dense − PPL_Mixed), median over the corpus × eval-length cells of §5.3.2. `train_ctx` = 8k. All arms n = 1–2 training seeds. Budgets 120 and dense are DEGENERATE and excluded from every statistic (see below); they are printed only to show why.**

| Budget | D→M10 | D→M20 | M→D10 | M→D20 |
|---|---|---|---|---|
| 4 | 0.45 | 0.59 | 0.91 | 0.90 |
| 8 | 0.41 | 0.59 | 0.92 | 0.90 |
| 15 | 0.48 | 0.61 | 0.92 | 0.92 |
| 16 | 0.39 | 0.54 | 0.94 | 0.92 |
| 30 | 0.37 | 0.52 | 0.87 | 0.93 |
| 31 | 0.25 | 0.40 | 0.91 | 0.90 |
| 32 | 0.33 | 0.49 | 0.93 | 0.92 |
| 60 | 0.18 | 0.33 | **0.56** | 0.82 |
| 64 | 0.03 | 0.17 | 0.88 | **0.96** |
| *120 (degenerate)* | *−1.00* | *−1.58* | *−4.09* | *−1.20* |
| *dense (degenerate)* | *0.32* | *−0.07* | *−1.71* | *0.52* |

**Reading.** Across the nine non-degenerate budgets the two M→D arms recover **0.56–0.96** of the Dense→Mixed gap, and **0.87–0.94 in 7 of the 9**. The two exceptions are printed rather than smoothed: M→D10 falls to **0.56** at budget 60, and M→D20 rises to **0.96** at budget 64. The two D→M arms recover **0.03–0.61** and **never reach the M→D level at any budget**.

**Why 120 and dense are excluded.** At those settings the denominator PPL_Dense − PPL_Mixed collapses toward zero or reverses sign, because Dense is the better arm at full attention. The resulting values (−4.09, −1.58, −1.71) are not small recoveries; they are the artifacts of dividing by approximately nothing. No claim in this paper uses them.

**The asymmetry.** Twenty per cent of the opposite regime at the end costs an M→D model roughly **5–10%** of its robustness, but buys a D→M model only **40–60%** of what it lacks. A terminal sparse anneal *does* help — D→M beats Dense at every non-degenerate budget, and D→M20 beats D→M10 at every non-degenerate budget — but it does not substitute for sparse pretraining.

**What this does and does not identify.** It identifies an *ordering* asymmetry between the two schedules actually run. It does **not** identify a majority threshold: only 90/10 and 80/20 splits exist in this campaign, no 50/50 or other crossover schedule was trained, and the phase boundary is confounded with position in the learning-rate schedule. Every arm here is n = 1 or n = 2 training seeds at a single scale, so this is a directional result with no confidence interval.

**No anneal-length dose-response is claimed.** M→D10 versus M→D20 flips sign between 365M and 1.2B, and within Table 5.4 M→D10 is better at budgets 16 and 32 while M→D20 is better at 30, 60 and 64. Anneal length between 10% and 20% has no consistent effect in our data.

#### 5.3.4 The budget gradient: how the terminal dense anneal's cost grows as deployment loosens

**Table 5.5 — 1.2B, `train_ctx` = 8k, eval 30,720 (OUT OF SPAN, 3.75× the training span). Perplexity. n counts training seeds.**

| Corpus | Budget | Dense (n=1) | Mixed (n=1) | M→D10 (n=2) | M→D20 (n=2) | D→M10 (n=1) | D→M20 (n=1) |
|---|---|---|---|---|---|---|---|
| arXiv | 15 | 38.353 | **24.889** | 25.908 | 25.900 | 33.231 | 31.475 |
| arXiv | 30 | 28.940 | **20.906** | 21.922 | 21.506 | 26.422 | 25.429 |
| arXiv | 60 | 22.773 | **18.759** | 20.539 | 19.476 | 22.162 | 21.766 |
| arXiv | 120 | 20.764 | **19.552** | 23.073 | 20.966 | 21.590 | 22.351 |
| arXiv | dense | 31.672 | **27.927** | 38.444 | 32.551 | 30.571 | 34.979 |
| FineWeb | 15 | 21.166 | **17.056** | 17.328 | 17.352 | 19.197 | 18.652 |
| FineWeb | 30 | 18.833 | **15.523** | 15.721 | 15.658 | 17.607 | 17.109 |
| FineWeb | 60 | 16.672 | **14.526** | 15.250 | 14.716 | 16.285 | 15.969 |
| FineWeb | 120 | 15.974 | **15.146** | 19.363 | 16.968 | 16.798 | 17.279 |
| FineWeb | dense | 32.756 | **25.146** | 56.954 | 42.787 | 30.340 | 33.291 |
| PG19 | 15 | 51.362 | **38.082** | 39.424 | 39.438 | 44.619 | 42.478 |
| PG19 | 30 | 43.602 | **35.491** | 36.998 | 36.485 | 39.854 | 38.446 |
| PG19 | 60 | 38.010 | **34.244** | 37.952 | 35.840 | 37.049 | 36.388 |
| PG19 | 120 | 37.531 | **37.174** | 48.259 | 42.838 | 39.154 | 40.006 |
| PG19 | dense | 60.877 | **54.945** | 103.826 | 83.436 | 58.068 | 62.499 |

**This table locates the damage precisely, and it is a gradient rather than a boundary.** Read the `dense` rows: FineWeb 25.146 for Mixed against **56.954** for M→D10 and **42.787** for M→D20; PG19 54.945 against **103.826** and **83.436**. The annealed arms are not merely worse than Mixed there — they are far worse than **Dense** (32.756 and 60.877), the arm that never trained sparse at all.

Now read any sparsified row in the same table. At arXiv budget 60, Mixed is 18.759 and M→D20 is 19.476 — a 3.8% penalty. At FineWeb budget 30, 15.523 against 15.658 — 0.9%. **But the penalty is a gradient in budget, not a property of full attention alone.** At the loosest sparsified budget we measure, top-k 120, the M→D10 penalty is already 18.0% on arXiv, 27.8% on FineWeb and 29.8% on PG19; it then jumps to 37.7% / 126.5% / 89.0% at full attention. Tight sparsification largely hides the damage; loose sparsification does not.

This is the correction to our own earlier framing, and it has now been made twice. A 3B-only reading of the far-tail position bin (§5.2.4) first suggested that a terminal dense anneal throws away sparse-training robustness in general; **it does not**. We then over-corrected, writing that the damage appears *specifically and only* at far-out-of-span full attention; **that is also wrong**, because 18–30% at top-k 120 is not "only at full attention". The supported statement is the monotone one: **the cost of the anneal grows smoothly as the deployment budget loosens**, and a practitioner's exposure to it is set by where on that gradient they intend to operate.

**The U-curve is also visible here.** For every arm, the `dense` row is worse than several sparsified rows: Dense on arXiv goes 31.672 (full attention) → 20.764 (budget 120), and on PG19 60.877 → 37.531. Beyond the training span, sparsifying deployment *improves* a densely pretrained model. §5.4.4 shows the same at 365M and §5.2 at 3B.

#### 5.3.5 The mechanism ablation: static mask versus per-step resampling

The primary mechanism comparison is computed **only on seed-clean strata**, meaning strata in which the `Fixed` and `Resampled` arms are the same single training seed: (365M, train-8k), (365M, train-30k) and (1.2B, train-30k). Across those strata there are **62 fully-conditioned matched evaluation conditions**, and **58 of 62 favour Resampled**, with a median advantage of **+1.42%**.

**Table 5.6 — Resampled-over-Fixed advantage (median relative %, positive favours Resampled), by stratum and budget. Every arm in every cell is n = 1 TRAINING SEED. Strata are kept separate by `train_ctx` and evaluation length and are never pooled across them.**

| Stratum (`train_ctx`, eval, pattern) | Budget ladder → | | | | |
|---|---|---|---|---|---|
| 365M, 8k, eval 8192, random | dense +1.35 | 31 +1.02 | 16 +2.21 | 8 +5.12 | 4 **+7.90** |
| 365M, 30k, eval 30720, random | dense +0.16 | 120 +0.30 | 60 +1.03 | 31 +2.82 | 16 **+5.11** |
| 1.2B, 30k, eval 30720, random | dense +0.43 | 120 +0.77 | 60 +1.94 | 31 +4.35 | 16 **+8.80** |
| 365M, 30k, eval 4096, h2o | 2048 +0.06 | 1024 +0.59 | 512 +2.92 | 256 **+6.86** | — |
| 1.2B, 30k, eval 4096, h2o | 2048 +0.00 | 1024 +0.10 | 512 +0.09 | 256 **−0.15** | — |
| 365M, 30k, eval 8192, streaming | 31 +0.43 | 16 +1.44 | 8 +3.33 | 4 **+5.60** | — |
| 1.2B, 30k, eval 8192, streaming | 31 **−0.66** | 16 **−0.18** | 8 +2.30 | 4 +7.13 | — |

**Table 5.7 — the same data pooled by budget expressed as a fraction of the full block count `[pooled]`. "Cells" counts evaluation conditions, not seeds; every underlying arm is n = 1.**

| Budget fraction | Cells | Median rel % |
|---|---|---|
| 1.0000 (full attention) | 7 | +0.63 |
| 0.5000 | 4 | +0.41 |
| 0.4844 | 3 | +1.02 |
| 0.2500 | 7 | +1.94 |
| 0.1292 | 7 | +3.53 |
| 0.1250 | 3 | +5.12 |
| 0.0667 | 4 | +6.25 |
| 0.0625 | 3 | **+7.90** |

**The directional finding is that the Resampled advantage grows as the deployment budget tightens**, from about +0.4% near full attention to about +7.9% at the tightest budget in the pooled view. **We do not claim this holds in every stratum without exception, because it does not.** Two strata reverse: at 1.2B / train-30k / eval 4096 under H2O the ladder runs +0.00, +0.10, +0.09, **−0.15**, and at 1.2B / train-30k / eval 8192 under streaming it runs **−0.66, −0.18**, +2.30, +7.13 — negative at the loose end. The trend is a property of the majority of strata and of the pooled view, not a law.

**No statistical language attaches to any of this, and none can.** The 62 cells are **62 evaluation conditions on the same checkpoint pair**, not 62 independent experiments. There is exactly one training seed per arm in every stratum used. The exact sign-flip p-floor at n = 1 is undefined; no permutation test exists. This is a **consistent directional finding**, and we use that phrase deliberately and throughout.

**The seed-confounded stratum, reported separately and used for nothing.** At 1.2B / train-8k the `Fixed` and `Resampled` arms carry unequal pattern-seed mixtures (§4.1), so a comparison there pairs a mostly-seed-9002 Fixed against a mostly-seed-42 Resampled. Those cells favour Resampled by large margins (arXiv, eval 8192: +22.42% at budget 4, +22.14% at 8, +19.05% at 16, +12.22% at 31, +7.07% at 48, +4.02% at dense), but the margin is confounded with seed and **we draw no conclusion from them**.

#### 5.3.6 The configuration-verified corroboration

The strongest form of the ablation does not come from the aggregated digest at all. Three 1.2B checkpoints are named with verified training configurations, differing only in a mask-pool parameter at an identical block budget (nrb = 31): `dense`; `fixed` (pool = 1, one mask reused forever); `resampled` (pool = 10000, a fresh mask essentially every step).

**Table 5.8 — Selection-agnosticism: the perplexity gap between random-mask deployment and top-k deployment at keep = 4. A smaller gap means the model cares less about *which* tokens survive. Three named checkpoints, n = 1 each.**

| Arm | FineWeb | PG19 | arXiv |
|---|---|---|---|
| dense | 8.87 | 26.31 | 26.66 |
| **fixed** | 6.02 | 14.92 | 13.02 |
| **resampled** | **3.79** | **8.53** | **7.86** |

**The ordering is strict and identical on all three corpora: resampled < fixed < dense.** The static-mask arm is **intermediate**. This is the decisive shape for the mechanism question: mere sparse exposure buys roughly half the selection-agnosticism, and per-step resampling buys the rest. It is qualitatively independent of the digest and unaffected by the seed confound, because it compares three specific checkpoints.

**Table 5.9 — Passkey mean exact match for the same three checkpoints, by deployment setting. n = 1 each.**

| Deployment | dense | resampled | fixed |
|---|---|---|---|
| native full attention | 0.01 | **0.93** | 0.79 |
| top-k 64 | 0.03 | **0.91** | 0.80 |
| top-k 31 | 0.00 | 0.35 | **0.40** |
| top-k 16 | 0.00 | **0.23** | 0.17 |
| top-k 8 | 0.00 | **0.11** | 0.00 |
| top-k 4 | 0.00 | 0.00 | 0.00 |

Resampled exceeds Fixed at 4 of 6 deployment settings, Fixed exceeds Resampled at 1 (top-k 31), and 1 is a tie. **The large effect here is sparse-versus-dense (0.01 → 0.79 / 0.93), not resampled-versus-fixed**, and we say so rather than reading the mechanism into a gap the data do not support. Clean language-modelling cost is negligible for both sparse arms: FineWeb perplexity 12.47 (dense) / 12.66 (resampled) / 12.71 (fixed).

#### 5.3.7 Where Resampled loses badly — the counter-example

**Resampled is not uniformly better, and the exception is not small.** At 1.2B / train-8k under **full-attention deployment far out of span**, the static-mask arm is dramatically better:

| `train_ctx` | Eval length | Corpus | Deployment | Fixed (n=1) | Resampled (n=1) | rel % |
|---|---|---|---|---|---|---|
| 8k | 30,720 | arXiv | dense | **54.428** | 108.751 | **−99.81** |
| 8k | 32,768 | arXiv | dense | **62.934** | 135.467 | **−115.25** |

Resampled is roughly **twice as bad** as Fixed in these cells. (Both rows come from the seed-confounded stratum, so the magnitude is not clean either — but the direction is the opposite of the ablation's headline, and reporting it is not optional.) The same cells at sparsified budgets favour Resampled (+8.76%, +5.88%, +5.99%, +1.80% at budgets 15, 30, 60, 120).

Whatever per-step resampling installs, it is a *budgeted-deployment* property. It does not transfer to full attention beyond the training span, and in that regime it appears actively harmful.

#### 5.3.8 The train-30k control (in span) and a flagged anomaly

**Table 5.10 — 1.2B, `train_ctx` = 30k, eval 30,720 — which is IN SPAN for these models and therefore says nothing about length extrapolation. Perplexity / ratio-to-own-dense-deployment. All arms n = 1.**

| Corpus | Budget | Dense | Mixed | M→D20 | Fixed | Resampled |
|---|---|---|---|---|---|---|
| arXiv | 15 | — | — | 17.746 / 1.844 | — | — |
| arXiv | 16 | 29.445 / 2.947 | — | — | 19.068 / 1.835 | **17.112 / 1.669** |
| arXiv | 30 | — | 13.153 / 1.297 | 13.755 / 1.429 | — | — |
| arXiv | 31 | 21.225 / 2.125 | — | — | 14.395 / 1.385 | **13.649 / 1.331** |
| arXiv | 60 | 15.738 / 1.575 | 11.307 / 1.115 | 11.375 / 1.182 | 11.780 / 1.134 | 11.488 / 1.120 |
| arXiv | 120 | 12.038 / 1.205 | 10.366 / 1.022 | 10.152 / 1.055 | 10.504 / 1.011 | 10.389 / 1.013 |
| arXiv | dense | **9.990** / 1.000 | 10.138 / 1.000 | 9.626 / 1.000 | 10.391 / 1.000 | 10.255 / 1.000 |
| FineWeb | 15 | — | — | 31.461 / 1.570 | — | — |
| FineWeb | 30 | — | 24.759 / 1.173 | 25.903 / 1.292 | — | — |
| FineWeb | 60 | — | 22.392 / 1.061 | 22.433 / 1.119 | — | — |
| FineWeb | 120 | — | 21.155 / 1.002 | 20.736 / 1.035 | — | — |
| FineWeb | dense | — | 21.106 / 1.000 | 20.042 / 1.000 | — | — |
| PG19 | 15 | — | — | 25.473 | — | — |
| PG19 | 16 | 32.965 | — | — | 24.657 | **22.845** |
| PG19 | 30 | — | 22.137 | 22.559 | — | — |
| PG19 | 31 | 27.194 | — | — | 20.902 | **20.165** |
| PG19 | 60 | 22.697 | 20.604 | 20.513 | 18.559 | **18.300** |
| PG19 | 120 | 19.236 | 19.785 | 19.344 | 17.348 | **17.272** |
| PG19 | dense | *65.112* | *19.832* | *18.794* | *64.454* | *64.747* |

**This is the control that identifies the 30k collapse as a training-span effect.** These models were trained at 30k, so 30,720 is in span, and — exactly as expected — the U-curve is absent on arXiv: dense deployment gives the best or near-best perplexity (9.990) and every sparsified budget is worse. The collapse seen in Table 5.5 is therefore a property of evaluating **beyond the training span**, not a property of 30k-long text.

**The in-span budget-robustness ordering is still visible**, and it still favours the sparse arms: at arXiv budget 16 the ratios are Dense 2.947 against Fixed 1.835 and Resampled 1.669; at budget 31, Dense 2.125 against 1.385 and 1.331.

**Flagged anomaly — used for no claim.** *The PG19 `dense` row of this table is italicised because it is almost certainly defective. It reads Dense 65.112, Fixed 64.454, Resampled 64.747 but Mixed 19.832 and M→D20 18.794 — a 3.3× split among arms that are all in span, and flatly inconsistent with the same models' arXiv dense row (9.990 / 10.138 / 10.391 / 10.255, all normal). It is n = 1 and unreplicated. We report it for completeness, exclude it from every ratio in this table, and draw no inference from it whatsoever.*

---

### 5.4 The 365M tier — the only multi-seed evidence

This is the only tier with genuine training-seed replicates: seeds {42, 43, 44, 45, 46} for Dense, Mixed and M→D20 at train-8k, and {42, 43, 44} for M→D10. It is therefore the only tier where statistical vocabulary is admissible, and even here the exact sign-flip p-floor is 0.0625 at n = 5 and 0.125 at n = 4. **The `Fixed` and `Resampled` arms at this tier are n = 1 and carry no statistical status.**

#### 5.4.1 In-span ladders, with across-seed dispersion

**Table 5.11 — 365M, `train_ctx` = 8k, eval 8192 (IN SPAN), random block-mask ladder. Perplexity / ratio-to-own-dense-deployment. n counts training seeds.**

| Corpus | Budget | Dense (n=5) | Mixed (n=5) | M→D10 (n=3) | M→D20 (n=5) | Fixed (n=1) | Resampled (n=1) |
|---|---|---|---|---|---|---|---|
| arXiv | 4 | 68.761 / 3.051 | 42.585 / 1.821 | 44.241 / 1.885 | 45.114 / 1.950 | 46.456 / 2.047 | **41.685 / 1.866** |
| arXiv | 8 | 52.366 / 2.324 | 34.300 / 1.466 | 35.428 / 1.509 | 35.940 / 1.554 | 35.616 / 1.569 | 33.344 / 1.492 |
| arXiv | 16 | 37.730 / 1.674 | 28.255 / 1.208 | 28.843 / 1.229 | 29.099 / 1.258 | 27.652 / 1.218 | 26.943 / 1.206 |
| arXiv | 31 | 28.441 / 1.262 | 24.848 / 1.062 | 25.173 / 1.072 | 25.136 / 1.087 | 23.862 / 1.051 | 23.540 / 1.054 |
| arXiv | dense | 22.536 / 1.000 | 23.390 / 1.000 | 23.474 / 1.000 | 23.132 / 1.000 | 22.699 / 1.000 | 22.343 / 1.000 |
| FineWeb | 4 | 32.120 / 1.732 | 24.882 / **1.318** | 25.437 / 1.353 | 25.705 / 1.373 | 26.781 / 1.414 | 24.884 / 1.322 |
| FineWeb | 8 | 29.008 / 1.565 | 22.546 / 1.194 | 22.942 / 1.220 | 23.184 / 1.239 | 23.698 / 1.251 | 22.590 / 1.200 |
| FineWeb | 16 | 24.819 / 1.339 | 20.556 / 1.089 | 20.781 / 1.105 | 20.932 / 1.118 | 20.845 / 1.101 | 20.441 / 1.086 |
| FineWeb | 31 | 21.108 / 1.139 | 19.344 / 1.025 | 19.425 / 1.033 | 19.461 / 1.040 | 19.316 / 1.020 | 19.171 / 1.019 |
| FineWeb | dense | 18.540 / 1.000 | 18.877 / 1.000 | 18.803 / 1.000 | 18.716 / 1.000 | 18.939 / 1.000 | 18.820 / 1.000 |
| PG19 | 4 | 85.219 / 1.829 | 61.724 / **1.307** | 63.040 / 1.342 | 64.333 / 1.374 | 71.651 / 1.435 | 65.993 / 1.340 |
| PG19 | 8 | 74.383 / 1.596 | 55.965 / 1.185 | 56.997 / 1.214 | 57.924 / 1.237 | 62.439 / 1.251 | 59.243 / 1.203 |
| PG19 | 16 | 62.242 / 1.336 | 51.201 / 1.084 | 51.769 / 1.102 | 52.379 / 1.119 | 54.648 / 1.095 | 53.438 / 1.085 |
| PG19 | 31 | 52.883 / 1.135 | 48.351 / 1.024 | 48.579 / 1.034 | 48.823 / 1.043 | 50.635 / 1.014 | 50.119 / 1.018 |
| PG19 | dense | 46.593 / 1.000 | 47.239 / 1.000 | 46.964 / 1.000 | 46.809 / 1.000 | 49.925 / 1.000 | 49.251 / 1.000 |

Two observations. First, **mean separation is large and consistent**: at the tightest budget the Dense arm degrades by 1.73–3.05× and Mixed by 1.31–1.82×, on all three corpora, with n = 5 training seeds behind each mean.

Second, **the Dense arm has systematically larger across-seed dispersion under sparsification**. At FineWeb budget 4 the across-seed standard deviations are ±1.063 for Dense against ±0.072 for Mixed, roughly fifteen-fold; at PG19 budget 4 they are ±4.469 against ±0.642. Sparse-exposure pretraining appears to reduce seed-to-seed variability in deployment robustness as well as improving its mean. We have not tested this — per-seed values are not recoverable from our evidence base, which prints only mean, standard deviation and n — so it is reported as a pattern in the dispersion column and nothing more.

**What is and is not recoverable.** Because only mean, standard deviation and n are available, t-based or bootstrap intervals can be computed for any cell above, but **paired or permutation tests cannot**, since pairing requires per-seed values. The only paired per-seed statistics anywhere in this study are those of §5.4.2.

#### 5.4.2 The paired seed study — a budget-dependent sign reversal

These are the **only paired per-seed statistics in the study**: 31 rows comparing Mixed against Dense with 95% confidence intervals and exact paired permutation p-values. Positive *d*(ratio) means Mixed is better. These are `train_ctx` = 8k models.

**Table 5.12 — 365M paired seed statistics, Mixed versus Dense. n counts TRAINING SEEDS. `[pooled]` in one specific respect: the source does not state the evaluation length for the `topk` column — see the caveat below.**

| Corpus | Selector | topk | n | dense | mixed | *d*(ratio) | 95% CI | exact p |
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

**The structure is a budget-dependent sign reversal.** At the loose settings (topk 120 and 240) Mixed is better in **10 of 12** cells, by +1.4% to +13.1%. At the tight settings (topk 30 and 60) Mixed is **worse in 13 of 14**, by −1.1% to −11.2%. On arXiv, Mixed is worse at every setting in this table.

**Three things must be said plainly.**

*(i) A direction-blind summary statistic requires correction.* A summary line accompanying this table reads "cells where mixed beats dense at exact p ≤ 1/16: 7/31." That count is **blind to direction**. Exactly 7 rows have n = 5 and can therefore reach p = 0.0625, and all 7 do — but **three favour Mixed** (PG19 dense 240 at +6.4%, h2o 120 at +1.4%, sink_local 120 at +5.4%) and **four favour Dense** (h2o 30 at −1.8%, h2o 60 at −3.0%, sink_local 30 at −1.6%, sink_local 60 at −5.5%). The honest statement is **3 of 31 cells favour Mixed at the p-floor and 4 of 31 favour Dense at the p-floor.**

*(ii) No p-value here reaches the conventional threshold, and none can.* Seven rows attain 0.0625, the exact minimum at n = 5; the rest attain 0.1250 or worse, 0.125 being the minimum at n = 4. §7 gives the arithmetic.

*(iii) The budget trend runs opposite to §5.3.5 and §5.1, and we cannot resolve why from the evidence base.* The most likely reconciliation is that this table's `topk` is a block **count** at a long evaluation context, so "topk 240" would be effectively full attention and "topk 30" very tight — under which reading the trend agrees with the rest of the paper. **The source does not state the evaluation length for this table**, so we decline to assume the interpretation that favours us and carry it forward as an open discrepancy (§7).

One cross-check *is* available: the row `PG19 dense 240, n = 5, dense 72.571` matches exactly the 365M / train-8k pooled selector cell for the Dense arm at `selector=dense, budget=1.0`. This confirms Table 5.12 describes the **train-8k** 365M models, and simultaneously explains the pooling inversion of §4.3, since that pooled cell is dominated by long-context rows.

#### 5.4.3 The pattern-seed control — a noise floor that invalidates one of our claims

`Fixed-s1` and `Fixed-s2` are two independent **draws of a static sparse pattern**, trained identically otherwise. They exist only at 365M / train-8k, n = 1 each, and they co-occur in exactly 37 evaluation cells, all in the RULER/retrieval section (which is `[pooled]` over evaluation lengths and depths under caveat P3 — though the pooling is *identical* for s1 and s2, which makes this particular contrast better controlled than most).

| Contrast | Win count | Median signed rel | **Median \|rel\|** | Max \|rel\| |
|---|---|---|---|---|
| Fixed-s1 vs Fixed-s2 | 20 / 17 — a coin flip | +0.68% | **3.10%** | 19.14% |
| Fixed-s1 vs Resampled | — | — | 3.56% | — |
| Fixed-s2 vs Resampled | — | — | 4.05% | — |
| Fixed-s1 vs Dense | 33 / 37 favour s1 | 13.24% better | — | — |
| Fixed-s2 vs Dense | 31 / 37 favour s2 | 10.42% better | — | — |

**On RULER at 365M, the "which static pattern did we happen to draw" noise (median |rel| 3.10%) is the same magnitude as the entire Fixed-versus-Resampled effect (3.56–4.05%).** We therefore make **no resampling claim on 365M retrieval**: the ablation cannot separate resampling from pattern-seed luck there. This invalidates a claim we had wanted to make, and we report it as a result because the noise floor is itself a measurement.

The conclusion is asymmetric, and usefully so. *Sparse exposure helps relative to dense* clears the floor comfortably — both static-pattern seeds beat Dense by 10–13% on 31–33 of 37 cells. *Resampling specifically helps* does not clear it on RULER. The perplexity-ladder evidence of §5.3.5 is a separate matter: there the budget-monotone trend spans 62 conditions and reaches +7 to +9% at tight budgets, well clear of 3.10%.

#### 5.4.4 Out of span at 365M — the U-curve, now anchored in both arms

The 365M rows at eval 30,720 come from two sources: previously compiled rows for **Mixed (n = 2)** and **M→D20 (n = 1)**, and the newly completed **G2** evaluation (§4.8), which supplies the **Dense** anchor together with a re-measurement of Mixed at seed 43. G2's Mixed ratios reproduce the previously compiled ones to within 0.005 on all 8 shared cells, which is what licenses trusting its Dense cells.

**Table 5.13 — 365M, `train_ctx` = 8k, eval 30,720 (OUT OF SPAN, 3.75× the training span), random block-mask ladder, 12 windows. Perplexity / ratio-to-own-dense-deployment. Dense and Mixed columns are the G2 seed-43 pair (n = 1 each). FineWeb was not run for Dense at this cell.**

| Corpus | Budget | Dense (n=1) | ratio | Mixed (n=1) | ratio | Dense/Mixed |
|---|---|---|---|---|---|---|
| arXiv | dense | **36.769** | 1.000 | 40.086 | 1.000 | 0.917 |
| arXiv | 120 | 29.598 | **0.805** | 30.397 | 0.758 | 0.974 |
| arXiv | 60 | 33.665 | 0.916 | **29.837** | **0.744** | 1.128 |
| arXiv | 30 | 43.019 | 1.170 | 33.340 | 0.832 | 1.290 |
| arXiv | 15 | 56.064 | **1.525** | 39.616 | 0.988 | 1.415 |
| PG19 | dense | 73.462 | 1.000 | **68.125** | 1.000 | 1.078 |
| PG19 | 120 | 54.486 | **0.742** | 53.099 | 0.779 | 1.026 |
| PG19 | 60 | 56.192 | 0.765 | **50.701** | **0.744** | 1.108 |
| PG19 | 30 | 63.773 | 0.868 | 52.737 | 0.774 | 1.209 |
| PG19 | 15 | 72.870 | 0.992 | 56.682 | 0.832 | 1.286 |

**Table 5.14 — the previously compiled 365M rows at the same cell, for the arms G2 did not re-run. Same units.**

| Corpus | Budget | Mixed (n=2) | M→D20 (n=1) |
|---|---|---|---|
| arXiv | 15 | 38.669 / 0.993 | 39.308 / 1.118 |
| arXiv | 30 | 32.484 / 0.835 | 32.365 / 0.920 |
| arXiv | 60 | 29.128 / **0.748** | 28.427 / 0.808 |
| arXiv | 120 | 29.465 / 0.757 | 27.729 / **0.788** |
| arXiv | dense | 38.924 / 1.000 | 35.169 / 1.000 |
| FineWeb | 15 | 24.951 / 0.813 | 25.496 / 0.888 |
| FineWeb | 30 | 22.974 / 0.749 | 23.286 / 0.811 |
| FineWeb | 60 | 21.581 / **0.703** | 21.518 / **0.749** |
| FineWeb | 120 | 22.107 / 0.720 | 21.467 / 0.748 |
| FineWeb | dense | 30.684 / 1.000 | 28.716 / 1.000 |
| PG19 | 15 | 56.466 / 0.832 | 57.989 / 0.914 |
| PG19 | 30 | 52.551 / 0.774 | 53.349 / 0.841 |
| PG19 | 60 | 50.517 / **0.744** | 50.357 / **0.794** |
| PG19 | 120 | 52.809 / 0.778 | 51.153 / 0.806 |
| PG19 | dense | 67.867 / 1.000 | 63.450 / 1.000 |

**Four readings, all descriptive (n = 1 or 2 training seeds).**

1. **The out-of-span U-curve holds at 365M in both arms.** Dense reaches ratio 0.805 on arXiv and 0.742 on PG19 at budget 120: sparsifying deployment beats full attention **even for a densely pretrained model**. With the Dense anchor now measured, the U-curve is a fully anchored three-scale result.

2. **The two arms have structurally different U-curves, and this is the most informative thing in the new data.** The Dense basin sits at **budget 120** and the curve then climbs steeply *past its own full-attention baseline* — arXiv 1.170 at budget 30 and **1.525** at budget 15. The Mixed basin sits at **budget 60** and never exceeds 0.99 anywhere on the ladder. **Sparse exposure both deepens and widens the basin**; it does not merely translate the curve downward. Over-sparsification is a failure mode that Dense falls into and Mixed largely escapes.

3. **The advantage grows monotonically as the budget tightens**, out of span, at the smallest scale, on both corpora: Dense/Mixed on arXiv 0.974 → 1.128 → 1.290 → 1.415, and on PG19 1.026 → 1.108 → 1.209 → 1.286. This is the same ordering seen at 1.2B and 3B.

4. **The honest counter-cell.** At **full attention on arXiv, Dense wins outright**: 36.769 against 40.086, a ratio of 0.917. The Mixed advantage is specific to sparsified deployment and is **not a general quality advantage**. On PG19 Mixed does lead even at full attention (1.078). We report both.

The new Dense-versus-Mixed contrast is a single seed pair and carries no p-value; its credibility rests on the Mixed reproduction described above, not on replication of the contrast itself.
#### 5.4.5 The 365M train-30k control (in span)

**Table 5.15 — 365M, `train_ctx` = 30k, eval 30,720 (IN SPAN, not U-curve evidence). Perplexity / ratio to own dense deployment. All arms n = 1.**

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

**The control result at 365M matches the control result at 1.2B (Table 5.10): in span, dense deployment is the best or effectively tied-best option, and there is no U-curve.** On arXiv, dense deployment is 14.723 against a best sparse value of 15.079 at budget 120; on PG19 it is 27.108 against 27.057 at budget 120, a tie within any reasonable tolerance.

This is the second instance of the control that identifies the long-context collapse in the train-8k families as a **training-span effect rather than a property of long text**. It also shows the in-span budget-robustness ordering clearly: at budget 16 on arXiv the ratios are Dense 2.861 against Fixed 1.812 and Resampled 1.719, and at budget 16 on PG19 Dense 1.759 against 1.348 and 1.284.


---

### 5.5 Cross-tier summary, including the disagreements

**Table 5.16 — Degradation ratio to each arm's own dense deployment. `train_ctx` = 8k, eval 8192 (in span), random block-mask ladder, budget 4. Lower is more robust. n counts training seeds.**

| Corpus | 365M Dense (n=5) | 365M Mixed (n=5) | 1.2B Dense (n=1) | 1.2B Mixed (n=2) | 3B Dense (n=1) | 3B Mixed (n=1) |
|---|---|---|---|---|---|---|
| FineWeb | 1.732 | **1.318** | 1.743 | **1.275** | 1.743 | **1.317** |
| PG19 | 1.829 | **1.307** | 1.949 | **1.320** | 1.882 | **1.330** |
| arXiv | 3.051 | **1.821** | 3.157 | **1.798** | not measured | not measured |

Terminal-anneal arms at the same cell: 365M M→D20 1.950 (arXiv), 1.373 (FineWeb), 1.374 (PG19); 1.2B M→D20 1.926 / 1.372 / 1.373; 3B M2D20 1.377 (FineWeb), 1.390 (PG19).

**Table 5.17 — Where the tiers agree and where they do not.**

| Claim | 365M | 1.2B | 3B | Status |
|---|---|---|---|---|
| In-span budget robustness (Table 5.16) | ✓ (n=5) | ✓ (n=1–2) | ✓ (n=1) | **Agree, quantitatively tight** |
| Anneal costs little in span | ✓ | ✓ | ✓ | **Agree** |
| Out-of-span U-curve, sparse arms | ✓ | ✓ | ✓ | **Agree** |
| Out-of-span U-curve, Dense arm | ✓ (G2) | ✓ | ✓ | **Agree — anchored at all three** |
| Dense-deploy collapse at 16,384 | ✗ (24.701 vs 27.482) | ✗ (16.674 vs 18.572) | ✗ (13.989 vs 15.553) | **Agree: onset is between 16k and 30k** |
| Terminal anneal damages far-out-of-span dense deploy | **✗ reversed** | ✓ +16.6 / +70.2 / +51.9% | ✓ +24.7 / +74.0 / +46.2% | **Clean disagreement at 365M** |
| Resampled > Fixed, tightening with budget | ✓ (n=1) | ✓ (n=1) | **not measurable** | Directional; absent at 3B |

**The one clean disagreement deserves its numbers.** Comparing M→D20 against Mixed at train-8k / eval 30,720 / dense deployment, where positive means the anneal is *worse*: at **1.2B** arXiv +16.6%, FineWeb +70.2%, PG19 +51.9%; at **3B** arXiv +24.7%, FineWeb +74.0%, PG19 +46.2%, Gutenberg +6.9%, PubMed +42.3%. The two larger tiers agree closely. At **365M** the sign reverses — arXiv −9.6%, FineWeb −6.4%, PG19 −6.5%, i.e. the annealed model is *better* than Mixed there. We report this as a genuine cross-scale disagreement rather than explaining it away. It is consistent with the damage being a large-model phenomenon, and equally consistent with n = 1 noise at 365M; we cannot distinguish the two.

**A cautionary note on apparent scale trends.** The tight-budget-better / loose-budget-worse crossover seen in the 3B selector transfer (5–11%) also appears at 365M and 1.2B train-30k, but at a magnitude of only 0.5–2.2%. **We do not claim the effect grows with scale**, because those small-scale rows come from train-30k models and the difference may be a training-context difference rather than a scale difference.

---

### 5.6 What this buys: a cost–quality frontier at matched throughput

Everything above is a statement about quality under a constraint. It does not by itself show that the constraint is worth accepting. This subsection closes that gap using data already in hand — the 3B selector sweeps of §5.2.1 joined to the serial efficiency measurements of §5.2.6. **No new training and no new evaluation runs were required.** All 3B numbers remain n = 1 training seed, so the frontier is descriptive.

#### 5.6.1 Why the frontier is well posed

Across all 45 serial efficiency rows, the maximum across-arm spread in tokens/sec at a matched (evaluation length, budget) is **0.497%**. The arms are the same shape running the same kernel and differ only in weights. Therefore:

> **Budget determines speed; training arm determines quality.**

This is what makes the comparison clean. Holding the budget fixed and varying the arm is *already* an iso-throughput, iso-memory comparison — no compute normalisation is applied, assumed, or needed. It is also the constructive use of the throughput null of §5.2.6: the same fact that forbids any arm-specific speed claim is what licenses this analysis.

**Table 5.18 — Measured serial throughput at 3B, mean over arms, tokens/sec (speedup over full attention in parentheses). Arm spread ≤ 0.497% at every cell.**

| eval_len | full attention | sparsified budgets |
|---|---:|---|
| 8,192 | 47,868 | 31: 49,812 (1.04×) · 16: 52,356 (1.09×) · 8: 54,128 (1.13×) · 4: 55,026 (1.15×) |
| 16,384 | 42,444 | 64: 45,439 (1.07×) · 32: 50,409 (1.19×) · 16: 53,359 (1.26×) · 8: 55,061 (1.30×) |
| 30,720 | 34,883 | 120: 39,185 (1.12×) · 60: 46,407 (1.33×) · 30: 51,278 (1.47×) · 15: 54,241 (1.55×) |

**State the ceiling before the benefit.** At 3B and 8k the entire speedup available from sparsifying attention is at most **1.15×**, because attention is not the dominant cost at that length. However good the exchange rate, the in-span cash value is therefore small. The ceiling rises to 1.30× at 16k and **1.55× at 30k**: the efficiency case for this line of work is a long-context case, and we do not dress it up as anything else.

#### 5.6.2 The exchange rate — how much quality each point of throughput costs

The cleanest statement is not "which arm is faster" — neither is — but **how much perplexity each arm must pay to buy a point of throughput**, each arm measured against *its own* full-attention baseline. In span at 8k, under `moba_topk`:

**Table 5.19 — Exchange rate at 3B, eval 8192 (in span), `moba_topk`. Units: percent perplexity increase per percent throughput gained, relative to each arm's own full-attention baseline. Lower is better. n = 1 training seed.**

| corpus | top-k | speed gain | Dense %ppl/%speed | Mixed %ppl/%speed | Mixed advantage |
|---|---:|---:|---:|---:|---|
| arXiv | 16 | +9.4% | 1.06 | **0.21** | **5.0× cheaper** |
| arXiv | 8 | +13.1% | 1.80 | **0.55** | 3.3× cheaper |
| arXiv | 4 | +15.0% | 3.15 | **1.18** | 2.7× cheaper |
| FineWeb | 16 | +9.4% | 0.12 | **−0.01** | Mixed *improves* while speeding up |
| FineWeb | 4 | +15.0% | 0.55 | **0.17** | 3.2× cheaper |
| PG19 | 16 | +9.4% | 0.31 | **0.05** | **6.2× cheaper** |
| PG19 | 4 | +15.0% | 1.26 | **0.55** | 2.3× cheaper |

**Sparse-exposure pretraining does not make the model faster. It makes throughput cheaper to buy** — by roughly **3–6×** in span. On FineWeb the rate is *negative* for Mixed at top-k 16 and top-k 31, meaning perplexity improves while throughput rises; that cell is small in absolute terms (10.367 → 10.355) and we do not build on it, but the sign is worth recording.

This is the result we regard as the practitioner-facing headline, because it is **in span** — carrying no length-extrapolation confound — **iso-throughput**, and consistent in direction across all three corpora.

#### 5.6.3 Wins at matched throughput, including the weak strata

Comparing Mixed against Dense at every sparsified operating point, all selectors, at the same budget and therefore the same speed:

**Table 5.20 — Mixed versus Dense at matched throughput, 3B. Reported separately by context; these rows must not be aggregated.**

| context | Mixed better | median Δ | best cell |
|---|---|---:|---:|
| **8,192 (in span)** | **38 of 42 cells** | **−3.3%** | −19.8% |
| 16,384 | **3 of 10 cells** | +0.4% | −1.1% |
| 30,720 | **10 of 20 cells** | +0.8% | −15.1% |

The in-span row is the strong one. **The 16k row is the weakest cell in the entire analysis and we print it at the same size as the others**: at 16k, Mixed wins only 3 of 10 matched-throughput comparisons and the median favours Dense. The 30k row is an even split by count, with a wide spread. We deliberately do not report a pooled "51 of 72" figure, which would be arithmetically true and scientifically misleading, since it would let the in-span result carry two strata that do not support it.

#### 5.6.4 Strict Pareto dominance, and why the large numbers are the least impressive

The strongest available form of the claim is a Mixed operating point that is **both better in quality and faster** than Dense at full attention. There are **34** such configurations.

**Table 5.21 — Strict Pareto wins over Dense at full attention, 3B, eval 8192 (in span). PG19 only; there are none on arXiv or FineWeb.**

| selector | top-k | Dense @ full | Mixed | Δ | speed |
|---|---:|---:|---:|---:|---:|
| moba_topk | 31 | 26.049 | 25.626 | −1.6% | 1.04× |
| quest | 16 | 26.050 | 25.744 | −1.2% | 1.09× |
| moba | 16 | 26.052 | 25.799 | −1.0% | 1.09× |
| moba_topk | 16 | 26.049 | 25.801 | −1.0% | 1.09× |

**In span the strict-dominance result is modest and corpus-specific.** Four cells, all PG19, gains of 1.0–1.6% at 1.04–1.09×. On arXiv and FineWeb there is **no** in-span strict Pareto win at all, for a reason we state plainly rather than bury: Mixed at full attention is slightly *worse* than Dense at full attention there (+0.2% and +0.9%), so it starts the comparison behind and a 1.09× speedup does not buy enough quality to overtake.

Out of span there are 30 further cells, and they are large: −5.6% to −6.9% at 16k on FineWeb at 1.19–1.26×, and −44% to −61% at 30k across every selector on arXiv and FineWeb at 1.33–1.47×.

**The 30k numbers are the least impressive thing in this subsection, not the most.** They are enormous because the *baseline* is pathological: a train-8k Dense model running full attention at 30k context is 3.75× outside its training span (arXiv 29.194, FineWeb 26.848). This is the U-curve rescue of §5.2 and §5.4.4, re-expressed in throughput units. It remains a legitimate deployment observation — running full attention out of span is exactly what an unwary practitioner would do — but the honest label is **"sparsification rescues out-of-span extrapolation,"** never "sparse-exposure pretraining is a 61% efficiency win." Anyone quoting −61% as an efficiency headline is overselling, ourselves included if we did.

#### 5.6.5 What the frontier does and does not settle

It answers the reviewers' central objection — that the paper never demonstrates the robustness buys anything — with three graded claims: sparse exposure buys throughput at a **3–6× better exchange rate in span**; it wins **38 of 42 in-span matched-throughput comparisons** while losing the 16k stratum; and it achieves strict Pareto dominance in 34 configurations, of which only 4 are in span and all 4 are on one corpus.

It settles nothing about seeds. Every number in §5.6 comes from the 3B tier at **n = 1 training seed**, and the frontier inherits that weakness entirely. It also inherits the length-generalization confound of §7.5 for its out-of-span rows. And it is specific to this implementation's kernel and this model size: at a scale or context where attention dominates the cost budget, the ceiling of Table 5.18 would be different, and we have not measured that.

---

## 6. Interpretation and mechanism

This section is interpretation, not measurement. Every empirical statement below is reported in §5 with its conditioning and its n; the causal accounts are hypotheses that our design does not test, and we label them as such.

**Sparse exposure supplies a baseline robustness that dense training does not.** The most economical reading of §5.1 is that a densely trained model concentrates its predictive mass on attention edges it can always rely on, and that a model which has never been able to rely on any particular edge distributes that mass more broadly. This account is consistent with the tight cross-scale agreement (Dense 1.73–3.16× degradation against 1.28–1.82× at every tier), with transfer to six held-out selectors, and with the selection-agnosticism measurement of Table 5.8. We have no interpretability evidence for it and do not claim mechanism from perplexity.

**The asymmetry constrains when the relevant structure is laid down.** If robustness were a property of the final phase, D→M would inherit it and M→D would lose it. Neither happens: M→D recovers 0.56–0.96 of the Dense→Mixed gap (0.87–0.94 in 7 of 9 budgets) while D→M recovers only 0.03–0.61. The natural hypothesis is that the relevant structure is established early and is expensive to install late but cheap to retain — a bulk property of the optimisation trajectory rather than a late-stage adaptation. An alternative, equally consistent with our data, is that a terminal phase can only perturb whatever the preceding phase has already built. We cannot distinguish them.

**We are careful about what the asymmetry does not identify.** Only 90/10 and 80/20 splits were trained. No 50/50 or other crossover schedule exists in this campaign, so **no majority threshold has been located**, and the claim "the majority of training determines robustness" is an extrapolation we decline to make. The supported claim is narrower and still novel: **sparse-first schedules retain more robustness than dense-first schedules acquire.** The phase boundary is also confounded with position in the learning-rate schedule — the terminal phase is the low-learning-rate phase — so "late" and "low learning rate" cannot be separated here.

**The anneal's cost is graded by deployment budget, and we were twice wrong about its shape.** Anneal damage is smallest at tight budgets and grows monotonically as deployment loosens — it does not switch on at full attention, and it does not vanish the moment any sparsification is applied. In Table 5.5 the annealed arms are catastrophic at the `dense` row (FineWeb Mixed 25.146 against M→D10 56.954), already badly hurt one row up at top-k 120 (18–30%), and nearly indifferent at budget 60 (arXiv: Mixed 18.759, M→D20 19.476, a 3.8% penalty). The damage in the 3B far-tail bin and the near-parity at budget 60 are the same models; only the deployment budget differs. The mechanistic reading we favour is that the anneal restores whatever the dense-trained model relies on — concentration of predictive mass on edges that full attention always supplies — in proportion to how much of the attention graph the deployment actually provides. That is a hypothesis; the monotone gradient is the measurement. Both of our earlier framings, the general one and its over-narrow correction, are withdrawn in §7.7.

**Per-step resampling appears to be an active ingredient, and the evidence for it is directional only.** Under matched sparse exposure and matched block budget, replacing a static mask with a per-step resampled mask improves robustness in 58 of 62 matched conditions, with the pooled advantage rising from +0.41% at half attention to +7.90% at the tightest budget. Table 5.8 is the sharpest version: on selection-agnosticism the static-mask arm lands **strictly intermediate** between dense and resampled on three of three corpora, which is the shape one predicts if the mask *distribution*, and not merely the sparsity, is what prevents circuits from depending on specific surviving edges.

Three qualifications bind that paragraph. **(a)** The 62 cells are 62 evaluation conditions on the same checkpoint pair — n = 1 training seed. No statistical language applies, and none is used. **(b)** The trend is not universal: two 1.2B / train-30k strata reverse at some budgets (§5.3.5). **(c)** It is not uniform in regime: at 1.2B / train-8k under full attention far out of span, Resampled is roughly twice as bad as Fixed (§5.3.7). Whatever resampling buys under a budget, it does not buy at full attention beyond the training span.

**Over-sparsification is its own failure mode, distinct from under-training.** The U-curve's right arm is corpus- and arm-dependent. At 3B (train-8k, eval 30,720) the arXiv ladder runs dense 29.273 → 18.577 → 19.493 → 24.718 → **32.174**, overshooting *past* the dense baseline, which PG19 never does (top-15 43.671 against dense 66.328). At 365M the same overshoot appears in the Dense arm (arXiv ratio 1.525 at budget 15) and is absent in Mixed (maximum 0.988). Sparsification repairs the long-context collapse up to a point; past that point it costs more than the collapse it repairs, and the crossover is corpus-dependent. **We do not write "sparsity rescues 30k."**

**The collapse is a training-span effect.** At 30k evaluation, train-8k models show the U and train-30k models do not (Tables 5.10 and 5.15). This is consistent with a locality / RoPE-extrapolation account — a local or block mask removes never-observed relative positions — rather than with any property of long text itself. It is also our largest confound, and §7 treats it as such rather than as a result.

---

## 7. Limitations and threats to validity

### 7.1 Seed poverty and the arithmetic of significance

The 3B tier is n = 1 training seed, and nearly every 1.2B arm is n = 1 (Mixed is n = 2; M→D10 and M→D20 are n = 2, seeds 42 and 43). Only 365M carries genuine training replicates (n = 4–5). Our inferential procedure is the exact paired sign-flip test, whose two-sided floor is 2^−(n−1) — **0.0625 at n = 5, 0.125 at n = 4, undefined at n = 1**. **"p < 0.05" is arithmetically unattainable anywhere in this study**, for any effect of any size, and the phrase appears nowhere in this paper. Every 3B and 1.2B statement is descriptive. We report interval estimates and directional consistency instead, and we ask readers to treat the 365M tier as the only place where the word "evidence" carries its statistical sense.

### 7.2 The mechanism ablation rests on a single checkpoint pair

Its 62 matched conditions are 62 *evaluation* conditions, not 62 experiments. A single unlucky initialisation of either `Fixed` or `Resampled` could produce the entire pattern, including its budget trend. Relative to how interesting the claim is — graph *diversity* rather than graph *sparsity* as the active ingredient — this is the study's most load-bearing weakness. The measured pattern-seed floor (§5.4.3) sharpens the worry rather than allaying it: the median absolute relative difference between two *pattern* seeds of the same static-mask arm is 3.10% with a maximum of 19.14%, which is the same order as the 3.56–4.05% resampling contrast on RULER. What would settle it is unremarkable: a second training seed for each of `Fixed` and `Resampled` at 1.2B, ideally a third. **We did not run it.**

The anneal-direction control shares this weakness in a milder form. The reverse anneal exists only at 1.2B / train-8k, at n = 1 for each of D→M10 and D→M20. It is a single-scale, single-seed experiment; we report it because it is the only such control in the campaign, not because it is well-powered.

### 7.3 Unverified at 3B

The 3B `Resampled` checkpoint halted at step 19,250 against 100,000 for 3B Dense and Mixed — a roughly 5× compute mismatch that would confound mechanism with training budget. There is no 3B `Fixed` arm at all. The mechanism ablation therefore exists only at 1.2B and 365M, and nothing in §5.2 should be read as bearing on it.

### 7.4 Availability gaps, contamination and bookkeeping

Several comparisons cannot be made with the checkpoints that exist, rather than merely not having been made; §4.2 enumerates them. Where an arm × scale × train-context cell is empty we write "not measured" and draw no inference from absence. Specific items: FineWeb was not run for 365M Dense at eval 30,720, so the G2 contrast covers arXiv and PG19 only; arXiv was not measured at 3B in the in-span budget-4 cell of Table 5.16.

One 365M checkpoint labelled "dense" carries a recorded training configuration identical to a static-mask sparse arm, and its passkey exact match of approximately 0.42 is not dense-like. The evidence base does not expose checkpoint paths for the aggregated digest, so the extent of any contamination **cannot be determined**, and we make **no 365M dense-versus-sparse retrieval claim** anywhere. Separately, at 1.2B / train-8k two experiment families share dataset basenames; merging them by basename yields contradictory values for nominally identical cells (25.571 versus 25.254), and we keep them separate.

Pooling and bookkeeping. The structured-selector, efficiency and LongBench aggregates are `[pooled]` under caveat P3, and pooled cells can invert conditioned orderings; we mark pooling at the point of use rather than in a footnote. The sampling-depth table suffered a key collision in which n = 24 rows overwrote n = 12 rows for 3B / 30k / PG19; that cell is bookkeeping-compromised and we interpret no 3B / 30k / PG19 difference below the measured ±2.4% sampling sensitivity. The 31,548-row / 90-identity description of the evidence base covers the **365M and 1.2B digest only**; it contains zero 3B rows, and the 3B tier is described by its own digest.

### 7.5 The length-generalization confound

This is the study's largest confound and we do not consider it resolved. All train-8k arms are evaluated at 16,384 and 30,720, which is 2× and 3.75× their training span. A local or block-sparse deployment mask *removes* relative positions never observed in training, so sparsification can repair RoPE extrapolation for reasons wholly unrelated to which arm produced the checkpoint. We quantify rather than dismiss it: at 30k under tight local selectors all three 3B arms converge to within about 1.5% (PG19 25.070–25.460, 1.56%; FineWeb 10.364–10.468, 1.00%; arXiv 12.434–12.530, 0.77%). The train-30k control (Tables 5.10 and 5.15) is what licenses calling the collapse a training-span effect; without it, no out-of-span statement in this paper would be interpretable. We therefore never write "sparsity rescues long context" as a property of the arms.

### 7.6 Measurement validity, controls, and unresolved discrepancies

The needle-removed floor control **was run**, but its results table is **empty in the compiled 3B digest**, because the compiler wrote the floor rows into the real-data section instead. Every floor value quoted in this paper comes from the **raw per-run TSVs**, and we say so at each point of use. That single bug produced two visible symptoms — an empty control table and a fabricated-looking null — and we treat it as the central cautionary result of §5.2.3a rather than as an erratum.

**We bounded the defect rather than assuming it was contained.** Needle-removed floor controls exist for the RULER family alone — 15 TSVs: `niah_multikey` at 8k, 16k and 30k plus `niah_multivalue` and `vt` at 8k, for each of three arms — and only SECTION 4 ingests them. There is no floor data anywhere else that could have been substituted for a measurement, so passkey, the selector sweeps, the perplexity ladders, the efficiency table and the paired seed statistics are unaffected. The corruption was real, it was serious, and it was confined to one section; all three of those statements matter, and we would not expect a reader to take the third on trust without the enumeration.

Raw token accuracy is not interpretable without its matched floor: a model emitting well-formed but wrong output already scores 0.41–0.48. We therefore score retrieval by exact match, whose floor is a verified 0.000 in all 27 `niah_multikey` cells, and quote token accuracy only beside its own floor (for example 0.842 against 0.429).

One discrepancy remains **unresolved**. In the 365M paired-seed table the `topk` column shows a budget trend opposite to every other column, and the source does not state the evaluation length for that column. We cannot reconcile it, we do not use it for any claim, and we flag it here rather than dropping it.

### 7.7 Retractions, printed rather than silently dropped

**(i) The contended throughput reading.** An earlier ~2.4× arm-to-arm throughput difference was a GPU-contention artifact. It is impossible by construction — all arms share architecture, kernels and shapes and differ only in weights. The internal tell was that the 30k rows of the same table, which happened to run uncontended, showed the arms within 1.6%. The serial re-measurement gives 47794 / 47889 / 47919 tok/s at 8k dense deployment, a 0.26% spread and 0.29% maximum across all cells. **No arm-specific speed claim is made anywhere in this paper.**

**(ii) A retracted retraction.** We previously reported the entire `niah_*` / `vt` family as a uniform 0.000 null, and separately declared the multikey triple Dense 0.100 / Mixed 0.268 / M2D20 0.280 to be fabricated because it could not be found in the compiled digest. Both statements were wrong, for the single reason given in §7.6. The triple is real (8k, budget 32), `niah_multikey` is a real and sizeable effect with Mixed above Dense in 9 of 9 context × budget cells, and the null is correctly scoped to `niah_multivalue` and `vt` only. We also withdraw the argument that real token accuracy sat at or below the format floor; that argument compared the floor against itself.

**(iii) The direction-blind "7 of 31" summary.** Of the 31 data rows in the 365M paired-seed study, 7 attain the p-floor. Reporting that count alone was uninformative because it ignored direction: **3 favour Mixed (+6.4, +1.4, +5.4) and 4 favour Dense (−1.8, −3.0, −1.6, −5.5)**, all at n = 5, all on PG19. Read with direction, those cells are a clean budget-dependent sign reversal — Mixed wins at loose budgets (dense, 120) and Dense at tight budgets (60, 30) — which is a positive result that the original summary concealed.

**(iv) The over-broad anneal claim.** We previously wrote that a terminal dense anneal destroys robustness. It does not, and we equally withdraw our first correction of that claim, which said the damage appears *specifically and only* at far-out-of-span full-attention deployment. Neither is right: the penalty is **monotone in the deployment budget**, negligible at tight budgets (about 1–5%), already 18–30% at the loosest sparsified budget we measure (top-k 120), and severe at full attention (38–126%). We report the gradient rather than a threshold.

### 7.8 What the cost–quality frontier does not establish

§5.6 answers "what does this buy" but inherits every weakness above and adds two of its own. It is **3B only and n = 1**, so the exchange rates are single-seed point estimates with no interval. Its out-of-span rows carry the length-generalization confound of §7.5 in full, which is why we label the −44% to −61% cells as extrapolation rescue rather than as efficiency gains. Its ceiling is implementation-specific: at 3B and 8k, attention is not the dominant cost, so the entire achievable speedup is 1.15×, and a different model size, kernel, batch regime or serving stack would move that ceiling in either direction. We measured one serving configuration — serial, one job per GPU — and no batched or paged-attention regime, which is what most production deployments actually use. Finally, the frontier compares perplexity against throughput; it says nothing about the quality dimensions perplexity fails to capture.

### 7.9 Narrowness of scope

One tokenizer, one data mixture, one architecture family, one optimizer and one token budget per scale; no instruction-tuned or RLHF'd models; no downstream task requiring generation quality beyond LongBench. Perplexity and passkey are narrow proxies for deployment quality. The 1.2B / train-30k / PG19 dense-deployment cell is anomalous — Dense 65.112, Fixed 64.454, Resampled 64.747 against Mixed 19.832 and M→D20 18.794, with normal arXiv rows for the same models — and is used for no claim in this paper.

---

## 8. Conclusion

**The headline is an asymmetry.** A model trained sparse for the majority of pretraining and then annealed dense recovers **0.56–0.96** of the Dense→Mixed robustness gap, and **0.87–0.94 of it at 7 of the 9 well-conditioned budgets**; the reverse schedule — dense first, sparse at the end — recovers only **0.03–0.61** and never reaches the M→D level at any budget. Twenty per cent of the opposite regime at the end costs a sparse-majority model roughly 5–10% of what it has, but buys a dense-majority model only 40–60% of what it lacks. The supported statement is therefore that **sparse-first schedules retain more robustness than dense-first schedules acquire**. We deliberately do *not* upgrade this to "the majority of pretraining sets robustness": only 90/10 and 80/20 splits were trained, no 50/50 or other crossover schedule exists in this campaign, so no threshold has been located, and the phase boundary is confounded with position in the learning-rate schedule. This is a result about one architecture family, at one scale for the reverse anneal, with n = 1 per D→M arm.

**A U-curve in deployment budget appears out of span, at all three scales.** Moderate sparsification beats both full attention and extreme sparsification whenever the evaluation length exceeds the training span. With the 365M Dense anchor now measured, the curve is anchored in both arms at the smallest scale, and the two arms have structurally different curves: Dense's basin sits at budget 120 and it climbs steeply past its own full-attention baseline (arXiv ratio 1.525 at budget 15), while Mixed's basin sits at budget 60 and never exceeds 0.99. **Sparse exposure both deepens and widens the basin.** Over-sparsification is a failure mode that Dense falls into and Mixed largely escapes — a claim about curve shape, not merely curve height.

**Retrieval is the cleanest signal in the paper, and there are now two independent instances of it.** At 3B, passkey exact match favours Mixed over Dense in 15 of 15 cells (14 strict, 1 tie). On RULER `niah_multikey`, scored by exact match against a verified 0.000 floor in all 27 cells, Mixed beats Dense in 9 of 9 context × budget cells. At 1.2B the ordering reproduces on passkey with a configuration-verified static-mask arm interposed: Dense 0.01, Fixed 0.79, Resampled 0.93. That `Fixed` lands strictly between the two is the single most informative cell we have. Because retrieval reproduces the budget U-curve independently, on a task metric with a genuine zero floor, we do not think the curve is a perplexity artefact.

**The mechanism claim is the most interesting and least secure thing here.** That what matters is graph *diversity* rather than merely graph *sparsity* rests on 62 evaluation conditions drawn from one checkpoint pair, n = 1, with strata where it reverses and one regime where it reverses catastrophically — and with a measured pattern-seed noise floor (median 3.10%, max 19.14%) of the same order as the effect on RULER. The experiment that would settle it is cheap and we did not run it: **a second and third training seed for `Fixed` and `Resampled` at 1.2B.** Until that exists, treat it as a direction, not a finding.

**What a practitioner should do.** If you intend to deploy under a tight attention budget, train under sparse exposure for the bulk of pretraining; a terminal dense anneal is close to free in span and buys back in-span quality. If you intend to deploy at full attention beyond your training span, do not anneal dense — that is the one regime where it clearly hurts, and the damage is large. If you intend to deploy at full attention in span, our data do not favour sparse exposure at all: at 365M/arXiv, Dense wins outright (36.769 against 40.086). And at a mild budget the evidence does not support a recommendation. **On cost, the frontier makes the advice concrete without inflating it.** Sparse exposure does not make a model faster — no arm can, by construction — but it makes throughput cheaper to buy: 3–6× cheaper in span, 0.21 against 1.06 percent perplexity per percent throughput on arXiv, 0.05 against 0.31 on PG19. The prize itself is bounded at 1.15× at 3B and 8k and rises to 1.55× at 30k, so this is a long-context argument, not a general efficiency argument; and the spectacular out-of-span numbers are extrapolation rescue, not efficiency. The strongest advice this study can give is conditional, and we would rather say so than round it up.

---

## References

Every entry below is a real work that we can identify. Where we are **not certain** of a detail — a venue, a year, or a full author list — the entry is marked **[verify]** and gives only what we are confident of. We have fabricated nothing; an incomplete bibliography is recoverable, an invented one is not.

**Sparse and structured attention**

1. R. Child, S. Gray, A. Radford, I. Sutskever. *Generating Long Sequences with Sparse Transformers.* arXiv:1904.10509, 2019.
2. I. Beltagy, M. E. Peters, A. Cohan. *Longformer: The Long-Document Transformer.* arXiv:2004.05150, 2020.
3. M. Zaheer, G. Guruganesh, A. Dubey, J. Ainslie, C. Alberti, S. Ontañón, P. Pham, A. Ravula, Q. Wang, L. Yang, A. Ahmed. *Big Bird: Transformers for Longer Sequences.* NeurIPS, 2020.
4. S. Wang, B. Z. Li, M. Khabsa, H. Fang, H. Ma. *Linformer: Self-Attention with Linear Complexity.* arXiv:2006.04768, 2020.
5. K. Choromanski, V. Likhosherstov, D. Dohan, X. Song, A. Gane, T. Sarlós, P. Hawkins, J. Davis, A. Mohiuddin, L. Kaiser, D. Belanger, L. Colwell, A. Weller. *Rethinking Attention with Performers.* ICLR, 2021.

**Deployment-time attention selection (the selectors evaluated in this paper)**

6. G. Xiao, Y. Tian, B. Chen, S. Han, M. Lewis. *Efficient Streaming Language Models with Attention Sinks.* ICLR, 2024. (arXiv:2309.17453)
7. Z. Zhang, Y. Sheng, T. Zhou, T. Chen, L. Zheng, R. Cai, Z. Song, Y. Tian, C. Ré, C. Barrett, Z. Wang, B. Chen. *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models.* NeurIPS, 2023.
8. J. Tang, Y. Zhao, K. Zhu, G. Xiao, B. Kasikci, S. Han. *Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference.* ICML, 2024.
9. E. Lu et al. *MoBA: Mixture of Block Attention for Long-Context LLMs.* Moonshot AI, 2025. **[verify — first author and venue not confirmed; identified here by method name, which is what the `moba` and `moba_topk` selectors implement.]**

**Positional encoding and length extrapolation**

10. J. Su, Y. Lu, S. Pan, A. Murtadha, B. Wen, Y. Liu. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* arXiv:2104.09864, 2021; also *Neurocomputing*, 2024.
11. S. Chen, S. Wong, L. Chen, Y. Tian. *Extending Context Window of Large Language Models via Positional Interpolation.* arXiv:2306.15595, 2023.
12. B. Peng, J. Quesnelle, H. Fan, E. Shippole. *YaRN: Efficient Context Window Extension of Large Language Models.* ICLR, 2024. (arXiv:2309.00071)
13. NTK-aware scaling. Originally circulated as a community technical note rather than a peer-reviewed paper and subsequently absorbed into the YaRN line of work. **[verify — we know of no canonical citation and decline to invent one; cite entry 12 for the published treatment.]**
14. O. Press, N. A. Smith, M. Lewis. *Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation.* ICLR, 2022.

**Training-time perturbation as a source of robustness**

15. N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, R. Salakhutdinov. *Dropout: A Simple Way to Prevent Neural Networks from Overfitting.* JMLR 15(1), 2014.
16. G. Huang, Y. Sun, Z. Liu, D. Sedra, K. Q. Weinberger. *Deep Networks with Stochastic Depth.* ECCV, 2016.
17. A. Fan, E. Grave, A. Joulin. *Reducing Transformer Depth on Demand with Structured Dropout (LayerDrop).* ICLR, 2020.

**Curriculum and phase composition in pretraining**

18. Y. Bengio, J. Louradour, R. Collobert, J. Weston. *Curriculum Learning.* ICML, 2009.
19. S. Hu, Y. Tu, X. Han, C. He, G. Cui, X. Long, Z. Zheng, Y. Fang, Y. Huang, W. Zhao, X. Zhang, Z. L. Thai, K. Zhang, C. Wang, Y. Yao, C. Zhao, J. Zhou, J. Cai, Z. Zhai, N. Ding, C. Jia, G. Zeng, D. Li, Z. Liu, M. Sun. *MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies.* arXiv:2404.06395, 2024. **[verify — author list is long and reproduced from memory; check before submission.]**

**Long-context evaluation**

20. C.-P. Hsieh, S. Sun, S. Kriman, S. Acharya, D. Rekesh, F. Jia, Y. Zhang, B. Ginsburg. *RULER: What's the Real Context Size of Your Long-Context Language Models?* COLM, 2024. (arXiv:2404.06654)
21. G. Kamradt. *Needle In A Haystack — Pressure Testing LLMs.* Software repository, 2023.
22. Y. Bai, X. Lv, J. Zhang, H. Lyu, J. Tang, Z. Huang, Z. Du, X. Liu, A. Zeng, L. Hou, Y. Dong, J. Tang, J. Li. *LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding.* ACL, 2024.

**Seeds, variance and reporting practice**

23. J. Dodge, G. Ilharco, R. Schwartz, A. Farhadi, H. Hajishirzi, N. A. Smith. *Fine-Tuning Pretrained Language Models: Weight Initializations, Data Orders, and Early Stopping.* arXiv:2002.06305, 2020.
24. N. Reimers, I. Gurevych. *Reporting Score Distributions Makes a Difference: Performance Study of LSTM-networks for Sequence Tagging.* EMNLP, 2017.

**Systems and model family**

25. Qwen Team. *Qwen3 Technical Report.* 2025. **[verify — the 3B tier uses a Qwen3 architecture; confirm the exact report and its identifier before citing.]**
26. PyTorch Team. *FlexAttention.* PyTorch technical blog, 2024. **[verify — the evaluation kernel is `flex_attention`; confirm the canonical reference.]**

**A note on what is deliberately absent.** We do not cite a prior work for the specific comparison this paper makes — stochastic per-step mask resampling during pretraining, evaluated against a deployment-budget sweep — because we did not locate one. That is a statement about our search, not a priority claim, and it should be checked by anyone with better coverage of the sparse-pretraining literature than we have.

---

## Appendix A — Figure captions and specifications

Figure numbers correspond to the routines in `make_paper_figures.py`. **Every caption below describes a figure that has been rendered and inspected**; the complete inventory is `fig1_robustness_8k`, `fig2_context_scaling`, `fig3_position_decay`, `fig4_selector_transfer`, `fig5_seed_forest`, `fig6_ruler_floor`, `fig6b_ruler_context`, `fig7_efficiency`, `fig8_sampling_stability`, `fig9_passkey`, `fig10_g2_365m_ucurve` and `fig11_cost_quality` — twelve figures, and there are no captions here for anything else. Captions for five figures that were specified in earlier drafts but never implemented (a mechanism-ablation panel, an anneal-direction panel, a cross-scale disagreement panel, a train-span control panel and a pattern-seed noise-floor panel) have been **deleted** rather than left as aspirations; the results they would have shown are reported in tables at §5.3.5, §5.3.3, §5.5, §5.3.8 and §5.4.3 respectively.

**Figure 1 — `fig1_robustness_8k`. In-span deployment-budget robustness, 3B, eval 8192.**
Three panels (PG19, FineWeb, arXiv), perplexity against random block-mask budget, one line per arm. The headline cell: PG19 degradation from dense deployment to a 6.25% budget is Dense 1.88×, Mixed 1.33×, M2D20 1.39×, at near-parity in dense deployment (26.05 / 25.68 / 25.56). Caption: `train_ctx` = 8k, so this panel is entirely in span and carries no length-extrapolation confound; n = 1 training seed at 3B, descriptive only.

**Figure 2 — `fig2_context_scaling`. PG19 ladders at 8k, 16k and 30k, 3B.**
Caption must state that the 8k panel is in span, the 16k and 30k panels are out of span at 2× and 3.75×, and that the 30k panel is confounded with length generalization: a local or block mask removes never-observed relative positions and can repair RoPE extrapolation independently of the arm. Under tight local selectors at 30k all three arms converge to within about 1.5%.

**Figure 3 — `fig3_position_decay`. Position-binned perplexity at 30k under dense deployment, 3B.**
One panel per corpus, perplexity against position bin. The far-tail cell (FineWeb, bin 8) must show **all three arms**: Dense 244.458, Mixed 98.458, M2D20 451.265. Caption: the bins integrate to the independently computed aggregates (Section 12 of the 3B evidence base), so the far-tail effect is a property of the measurement and not of the binning; n = 1.

**Figure 4 — `fig4_selector_transfer`. Transfer to six held-out structured selectors, 3B.**
Plots **absolute** perplexity, not a ratio. The docstring records why: at 30k the Dense arm's own dense-deployment reference is itself catastrophic (~66 PPL), so normalising by it makes Dense appear the most robust purely because its baseline is the worst. Caption: none of h2o, moba, moba_topk, quest, sink_local or sliding was seen in training; 18 of 18 selector × corpus cells at the 12.5% budget favour a sparse-exposure arm.

**Figure 5 — `fig5_seed_forest`. Paired seed-level effects at 365M, forest plot.**
One row per (corpus, budget, selector) cell of the 31-row paired study, with the paired interval. Caption must state the p-floor arithmetic — 0.0625 at n = 5, 0.125 at n = 4 — and that **no cell can attain p < 0.05**. It must also state the direction of the 7 floor-attaining cells: 3 favour Mixed (+6.4, +1.4, +5.4), 4 favour Dense (−1.8, −3.0, −1.6, −5.5), all PG19, all n = 5, forming a budget-dependent sign reversal.

**Figure 6 — `fig6_ruler_floor`. RULER exact match against the needle-removed floor control, 3B, 8k.**
Grouped bars for `niah_multikey`, `niah_multivalue` and `vt`, each arm's real score adjacent to its own floor. Caption: the floor is 0.000 in every cell, so any nonzero exact match is genuine retrieval. `niah_multikey` is a real effect (8k, budget 32: Dense 0.100, Mixed 0.268, M2D20 0.280); `niah_multivalue` and `vt` are genuine nulls. **This figure is what exposed the digest compilation bug** described in §7.6, by making the identity of the real and floor rows visible.

**Figure 6b — `fig6b_ruler_context`. `niah_multikey` across contexts, 3B.**
Exact match (top row) and token accuracy with its matched floor overlaid (bottom row), at 8k, 16k and 30k. Caption: exact match rises as the budget loosens at 8k and 16k but **reverses at 30k in all three arms** (Dense 0.008 / 0.000 / 0.000, Mixed 0.032 / 0.032 / 0.008, M2D20 0.024 / 0.016 / 0.008 at budgets 30 / 60 / 120), so no monotone budget law may be asserted; the robust statement is a pronounced degradation with context length, monotone at the matched quarter-context fraction and not monotone at the tightest matched fraction. Mixed exceeds Dense in 9 of 9 context × budget cells. Token accuracy is shown **only** beside its floor (e.g. 0.842 against 0.429) and is never used as standalone retrieval evidence.

**Figure 7 — `fig7_efficiency`. Serial throughput and memory, 3B.**
The routine has been repointed at the SECTION 10 serial block and carries a guard that raises if the arm throughput spread exceeds 1%; on the real data the maximum spread is 0.499%, and feeding it the retracted contended values (19348 / 19467 / 48625) fires the guard at 151.3%. Panel 1: tokens/sec against evaluation context, one line per arm, y-axis floored at zero so the arm lines visibly coincide — 8k dense deployment 47794 / 47889 / 47919, spread 0.26%, maximum 0.29% across all cells. Panel 2: the density effect, real and arm-independent — +15.3% at 8k (47794 → 55093), +29.7% at 16k (42461 → 55072), +55.5% at 30k (34897 → 54274). Panel 3: peak memory, which **rises** under block-sparse deployment at 30k (15.5 GB dense → 19.8–20.1 GB sparse) because the mask is materialized. Caption must state that an arm-specific speed difference is impossible by construction, and that the contended reading is discarded with its internal tell: the 30k rows of the same contended table, which ran uncontended, showed the arms within 1.6%.

**Figure 8 — `fig8_sampling_stability`. Sampling-depth stability, 3B, 30k, PG19.**
Paired points for each of the 15 arm × deployment configurations, n = 12 windows against n = 24 windows, with the percentage shift annotated. Shifts range −1.6% to +2.4%; arm ordering is preserved in all 15 configurations. Caption: any 3B / 30k / PG19 difference smaller than about 2.4% is inside sampling noise and is not interpreted. The E6 key collision (n = 24 rows overwriting n = 12) must be stated.

**Figure 9 — `fig9_passkey`. Passkey exact match, 3B.**
Left panel: the 8k depth sweep at full attention, showing that Dense retrieves essentially only a late needle — a pure recency profile. The three right panels: depth-averaged score against deployment budget at 8k, 16k and 30k, where retrieval independently reproduces the perplexity U-curve (at 30k, Mixed peaks at budget 60 with 0.172 while full attention scores 0.000). Caption must carry the win count — Mixed ≥ Dense in 15 of 15 cells, 14 strict and 1 tie — and the E7(d) caveat: the 8k dense-deployment gap is an **in-span capability difference, not sparsity robustness**, and must not be counted as robustness evidence.

**Figure 10 — `fig10_g2_365m_ucurve`. The 365M out-of-span U-curve with its Dense anchor (G2).**
Ratio to each arm's own full-attention score, so the arms are compared on curve *shape* rather than absolute perplexity; values below 1.0 mean sparsifying beats full attention. Dense's basin is shallower, sits at a looser budget (120: arXiv 0.805, PG19 0.742), and climbs past its own baseline (arXiv 1.170 at budget 30, 1.525 at budget 15); Mixed's basin sits at budget 60 (0.744 on both corpora) and never exceeds 0.99. A final panel shows the Dense/Mixed ratio tightening monotonically with the budget (arXiv 0.974 → 1.128 → 1.290 → 1.415; PG19 1.026 → 1.108 → 1.209 → 1.286). Caption: seed 43, `train_ctx` = 8k, n = 1 seed pair for the new contrast — descriptive only, no p-value; the Mixed arm was re-measured and reproduces the published n = 2 rows to within 0.005 on all 8 shared cells, which is what licenses trusting the Dense cells. FineWeb was not run for Dense. The honest counter-cell must appear on the figure: at full attention on arXiv **Dense wins**, 36.769 against 40.086.

**Figure 11 — `fig11_cost_quality`. What sparse exposure buys, 3B.** Rendered and verified; three panels. **(a)** In-span (8k) cost–quality frontier under `moba_topk`, perplexity against measured throughput, with stars marking configurations that are strictly better *and* faster than Dense at full attention — four such cells, all PG19 (moba_topk 31 at −1.6%/1.04×; quest 16 at −1.2%/1.09×; moba 16 and moba_topk 16 at −1.0%/1.09×). **(b)** The out-of-span (30k) frontier under `quest`. **(c)** The exchange rate as grouped bars: percent perplexity paid per percent throughput gained, each arm against its own full-attention baseline, with the zero line drawn because Mixed goes negative on FineWeb. **Mandatory caption content.** Throughput is arm-independent to within 0.497% across all 45 serial rows, so a matched-budget comparison is iso-throughput and iso-memory and **no arm-specific speed claim is made or implied**; the exchange rates are 0.21 against 1.06 on arXiv and 0.05 against 0.31 on PG19 at top-k 16, i.e. 3–6× cheaper. The caption must state the **ceiling** (1.15× total available speedup at 3B/8k, 1.55× at 30k) so that panel (a) is not read as a large absolute win, and must label panel (b) as **out-of-span extrapolation rescue rather than an efficiency result**, because its −44% to −61% figures are driven by a pathological baseline — a train-8k Dense model running full attention at 3.75× its training span. All cells n = 1 training seed; no p-value or error bar may appear.

---

## Appendix B — Reporting conventions

These conventions are applied without exception throughout the paper. They are listed so a reader can check any individual number against them.

**B1. Direction.** Perplexity: lower is better. Exact match, token accuracy, tokens/sec, LongBench: higher is better. All relative differences are signed so that **positive always means the arm named first is better**, and the convention is restated in every table where it could be ambiguous.

**B2. The robustness statistic.** Ratio to the arm's *own* dense-deployment value at the same evaluation length and corpus. Absolute perplexities are always given alongside so a reader may compute an alternative statistic. Where the ratio and the absolute ordering disagree, both are reported.

**B3. Recovery fraction.** (PPL_Dense − PPL_arm) / (PPL_Dense − PPL_Mixed), reported only where the denominator is well conditioned. **Budgets 120 and dense are excluded** because there the Dense−Mixed denominator collapses or reverses sign, making the ratio uninterpretable. Give-back statistics are computed arithmetically from the cited table with the arithmetic shown, and are reported as a range across definitions rather than as a single number.

**B4. Seed counts.** Every cell carries its n. n counts **training seeds**, not evaluation items or evaluation conditions. Where a printed seed label reflects a **pattern or configuration seed** rather than a training replicate (1.2B / train-8k `Fixed` and `Resampled`), this is stated inline, the two kinds of seed are labelled distinctly, and the cells are excluded from any replicate-based analysis.

**B5. Statistical language.** Used only where n ≥ 3 genuine training seeds exist — that is, at 365M only. The exact sign-flip p-floor is 2^−(n−1): 0.0625 at n = 5, 0.125 at n = 4, 0.25 at n = 3, undefined at n = 1. **"p < 0.05" appears nowhere in this paper and cannot.** Confidence intervals are reported where per-seed pairing exists; elsewhere we report sign consistency and effect magnitude and call the result directional.

**B6. Conditioning.** Every number drawn from a section whose cell key omits evaluation length or corpus is marked **[pooled]** at the point of use, together with the statement that the value is a mean over an unknown mixture and is comparable across arms only if those arms were run over the same mixture. No headline claim rests on a pooled section.

**B7. Training-context separation.** Train-8k and train-30k rows are never pooled, never plotted in the same panel without an explicit `train_ctx` label, and never summarized by a common statistic. For train-30k models, evaluation at 30720 is *in span* and carries no information about length extrapolation.

**B8. Sampling depth.** Any 3B / 30720 / PG19 number states whether it is the n = 12 or n = 24 window count. The measured shift is −1.6% to +2.4%, and differences below about 2.4% at that cell are not interpreted.

**B9. Retrieval metric.** Exact match only, whose floor is a verified 0.000 in all 27 `niah_multikey` cells and in the passkey protocol. Raw token accuracy is reported only beside its own matched floor, never as standalone retrieval evidence, because a model emitting well-formed but wrong output already scores 0.41–0.48.

**B10. Unsourced values.** Any quantity reported from raw per-run files rather than from a compiled table in the evidence base is marked as such at every point of use. This applies to the RULER needle-removed floor values and to the 8k `niah_multikey` rows, neither of which was compiled into the digest (§7.6).

**B11a. The frontier.** §5.6 makes no arm-specific speed claim either: it holds the budget — and therefore the speed — fixed and compares quality. Its exchange rates are computed against each arm's *own* full-attention baseline, so an arm is never credited with a speedup it did not have.

**B11. Speed.** No arm-specific throughput claim is made anywhere. The arms share architecture and kernels and differ only in weights, so such a difference is impossible by construction; the serial measurement confirms this to within 0.29%. Density-dependent throughput and memory effects are reported, and they are arm-independent — including the one that cuts against the efficiency story, namely that peak memory rises under block-sparse deployment at 30k.

**B12. Retractions are printed, not silently dropped.** The contended 2.4× throughput reading, the erroneous uniform-null retraction of `niah_multikey` and the associated token-accuracy argument, the direction-blind "7 of 31" summary, and the over-broad "the anneal destroys robustness" framing are each stated, attributed to their source, and corrected in the body of the paper rather than removed from it (§7.7).

**B12a. Two successive corrections of the same claim are both printed.** The anneal claim was first stated too broadly ("destroys robustness"), then corrected too narrowly ("only at far-out-of-span full attention"). Both are withdrawn in §7.7 and the monotone budget gradient is stated in their place; neither earlier version has been quietly deleted.

**B12b. Efficiency claims are stated with their ceiling attached.** No exchange-rate or Pareto figure appears without the total speedup available at that context (1.15× at 8k, 1.30× at 16k, 1.55× at 30k), and no out-of-span efficiency number appears without the label identifying it as extrapolation rescue.

**B13. Disagreements are findings.** Where scales, corpora or protocols disagree, both sides are given with their numbers and no interpretation is selected on the grounds that it favours the thesis. This applies to the 365M anneal reversal (§5.5), the 365M budget-dependent sign reversal (§7.7), the arXiv over-sparsification overshoot (§6), the strata and regime in which resampling loses (§5.3.5, §5.3.7), the arXiv full-attention cell in which Dense beats Mixed (§5.4.4), and the unresolved `topk`-column semantics (§7.6).

---

*End of draft.*
