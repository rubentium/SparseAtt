Agent is idle (waiting for messages). agent_id: reviewer-constructive, agent_type: general-purpose, status: idle, description: Construct strongest paper, elapsed: 844s, total_turns: 1, model: claude-opus-5

[Turn 0]
I read the full digest (2,246 lines) and the prior strategy review, and re-derived every headline number. Several of your stated key numbers are **wrong or absent**, and correcting them substantially changes the paper — mostly in your favour.

---

# 0. Corrections to your premises (verify these before anything else)

| Your claim | What the digest actually says |
|---|---|
| "1.2B absolute PPL: Dense 34.13 / Mixed 34.17; at 8/64 Mixed 39.77 / Resampled 40.81 / Fixed 45.18 / Dense 57.44" | **These numbers do not exist in the digest.** The ARM INVENTORY shows the 1.2B/train-8k ladder contains only `D->M10, D->M20, M->D10, M->D20, Mixed, MoBA-m`. **There is no 1.2B/8k Dense, Fixed, or Resampled run at all.** You currently cannot make *any* 1.2B/8k Dense-vs-Mixed claim. |
| "R→D reaches 39.23 dense-deploy" | **No R→D arm exists anywhere in the digest** (0 matches). Cut it or produce the run. |
| "D→M tested at 1.2B, Pareto-dominated by Mixed" | Supported. `D->M10/D->M20` lose to `Mixed` on essentially every 1.2B/8k random-mask cell (e.g. 16k/pg19/8: 48.117 / 45.326 vs 40.030). Keep. |
| "At 16k EVERY arm including Dense inverts (19.150 @25% < 20.609 @100%)" | **False, and the truth is better.** With n=5, **Dense never inverts** on any corpus (fineweb +2.9%, arxiv +11.6%, pg19 +2.1% going 100%→50%). **Only the mask-diverse arms invert**, and the effect is a monotone dose-response in anneal fraction on all 3 corpora: Mixed −3.8/−2.7/−4.9%, M→D10 −2.3/−1.3/−3.2%, M→D20 −0.6/+0.9/−1.5%, Dense +2.9/+11.6/+2.1%. |
| "R1: headline is confounded with length extrapolation; needs an 8k re-run" | **The 8k grid already exists at n=5.** At 6.25% density, *8k eval*: Dense +73.2/+204.6/+83.4% vs Mixed +31.9/+82.2/+30.7% — ratios **2.30×/2.49×/2.72×**. At 16k: 2.48×/2.80×/3.74×. The effect is entirely present in-distribution; length merely amplifies it. **R1 requires no new experiment.** |
| "Structured selectors: sliding ~zero gap (0.4301 vs 0.4321)" | That is the **365M/8k-trained model evaluated at 30k** — where *every* arm and *every* selector returns 0.43–0.44 (Dense 0.436, Mixed 0.431, MoBA 0.442, M→D20 0.432). **That is a floor, not a null.** On the **native-30k** models the same cell separates cleanly: 365M Dense 0.374 vs Mixed 0.433; 1.2B Dense 0.333 vs Mixed 0.423. |
| "3B Mixed ~72k, 3B Resampled ~9.75k" | **No 3B results in the digest**, and critically **no 3B Dense run is planned**. A 3B Mixed with no 3B control is uninterpretable. |
| "92/835 files had an inf bug, now fixed" | The residual corruption is larger and structured — see §6/R6. Notably: 365M/8k structured-selector `('dense','1.0')` gives Dense **72.571**, Fixed **102.318**, while `('topk','1.0')` on the same models gives Dense **32.549**, and the true dense-deploy PPL is 18.5–46.8. And every selector at density **0.5** is catastrophically worse than at **0.484375** (Dense quest 37.910 vs 29.190). The high-density branch of the structured-selector harness is broken. |

**Net effect: R1 is dead on arrival, R2 is far weaker than the reviewer thinks, R4 is killed by the table the reviewer told you to cut, and the real hole is somewhere neither of you looked (1.2B/8k has no Dense control; the RULER token-accuracy floor).**

---

# 1. THE PAPER

## Title
**Train Sparse, Anneal Dense: One Checkpoint for Any Attention Budget**

*(alternates: "Deployment Regret: Pretraining Language Models for an Unknown Attention Budget"; "Budget-Elastic Attention")*

## Abstract (150 words)

> Attention sparsity is chosen at deployment time — by a serving budget, a KV-cache policy, or a context length — but models are pretrained under one fixed attention pattern, usually dense. We measure the cost of that mismatch with **deployment regret**: the worst-case excess loss, in nats, of committing to one checkpoint before the deployment budget is known. Across a 16× density range at the native training length, dense pretraining incurs 0.360 nats of regret at 365M and 0.331 at 1.2B; pretraining across a distribution of block-sparse budgets and masks reduces this to 0.028, and adding a short dense anneal over the final 20% of steps reduces it to 0.006 while *improving* full-attention perplexity over dense pretraining (9.626 vs 9.990 at 1.2B/30k). We decompose the effect: mask diversity buys curve **flatness**, high-budget coverage buys the dense **anchor**, and the anneal buys the anchor back at a measured, monotone cost in flatness. Gains transfer to three never-trained selectors. We report a downstream null.

## Section-by-section

**1. Introduction.**
Fig. 1 = **the deployment-regret frontier**: x = full-attention PPL (anchor), y = max regret over the density envelope; points {Dense, Fixed, Resampled, Mixed, M→D10, M→D20, MoBA}, one panel per scale. Lead with the trade-off, not a win.

**2. Related work.** Two clusters, both currently missing. (a) Supernet/slimmable lineage: Slimmable Nets, Once-for-All, MatFormer, LayerDrop, stochastic depth. (b) Sparse attention: BigBird, Longformer, StreamingLLM, H2O, SnapKV, Quest, MInference, MoBA. **BigBird differentiation** (§5 below).

**3. Method.** Block-sparse mask pool (block 128), per-step budget sampling nrb∈{63,47,31,21,11}/64, mask resampling, dense anneal. One diagram. Six arms as a 2×2 ablation lattice (mask-diverse? × budget-diverse?) plus anneal.

**4. Setup + the honesty table.** Scale ladder, tokens/param, **iso-step *and* iso-FLOP accounting** (Table 2, §R4), and **Table 3: the evaluation matrix** — selector × density × length × corpus, with every cell explicitly marked *in-distribution* / *held-out budget* / *held-out family* / *held-out length*. This table is your single best defense; put it in the main body.

**5. Primary result — deployment regret.**
Table 4 (365M/8k, n=5, native length, 3 corpora × 5 densities): Dense 0.360 / Fixed 0.110 / M→D20 0.051 / M→D10 0.037 / Mixed 0.028 / Resampled 0.028 nats.
Table 5 (1.2B/30k, native length, arXiv, aligned budgets {1.0, 0.5, 0.25}): Dense 0.331 / Fixed 0.077 / Resampled 0.063 / Mixed 0.052 / **M→D20 0.006**.
Fig. 2: PPL-vs-density curves at native length, per corpus, per-seed dots.

**6. Why the metric matters — resolving relative vs absolute (this section *is* your answer to R3).**
Table 6 reports **both** metrics side by side and shows they disagree, and that the disagreement is exactly the anchor term. Flatness (Δln PPL over 16×): Mixed 0.381 ≈ Resampled 0.399 < M→D10 0.410 < M→D20 0.434 < Fixed 0.475 ≪ Dense 0.757. Anchor cost vs Dense: M→D20 +1.3% < M→D10 +2.1% ≈ Resampled +2.1% < Mixed +2.3% < Fixed +3.2%.

**7. Mechanism — the flatness/anchor decomposition.** The four-rung ladder (Table 7) + the free diagnostics of §3 below.

**8. Held-out families (the anti-circularity section).**
8a. Held-out *budgets*: 6.25% and 12.5% density lie **below the minimum trained density (11/64 = 17%)** — mark this everywhere.
8b. Held-out *selectors*, RULER niah_multikey at 12.5%, native-30k models: **Mixed > Dense in 6/6 cells** (365M +15.8/+12.2/+4.8%, 1.2B +27.0/+28.9/+25.7% for sliding / sink+local / H2O), sign test p=0.031. Mixed > Resampled 6/6. Fixed inconsistent across scale.
8c. Held-out *mask families* (the new 2×2, §4).
8d. **Explicitly report the decay gradient** — random ≫ H2O/sliding/sink-local > Quest ≈ 0 — and explain it (§R2), don't hide it.

**9. Length: sparsity as an extrapolation regularizer.**
Fig. 3: at 2× trained length, mask-diverse models are **better at 50% density than at 100%** (Mixed −3.8/−2.7/−4.9% on fineweb/arXiv/PG19, n=5), dense models are not (+2.9/+11.6/+2.1%), and the anneal removes the inversion monotonically. Free speed *and* free quality. Position as a secondary highlighted finding, cite LM-Infinite/StreamingLLM, claim only the content-based + arm-specific part.

**10. The anneal as a knob.** Monotone in anneal fraction on *both* axes across 4 points (Mixed → M→D10 → M→D20 → Dense) on 3 corpora. The M→D20 native-30k cell (9.626 < Dense 9.990 at full attention, and 11.375 vs Dense 15.738 at 25%) is the money cell — and it is at **native length**, so R1 cannot touch it.

**11. Baselines.** MoBA is the least elastic arm: 1.2B/30k RULER dense 0.842 vs Mixed 0.921; 365M topk@0.25 PPL 35.219 vs Mixed 30.633; 30k random-mask arXiv nrb=31 132.114 vs Resampled 94.531. D→M is Pareto-dominated by Mixed at 1.2B on every cell.

**12. Efficiency — explicitly not a contribution.** One table (§R5). At matched deployment density, throughput is **identical across training arms** (1.2B/30k: 56266 / 56144 / 56150 tok/s at d=0.075; 33132 / 32921 / 32959 at d=1.0; spread 0.2%). Sparsity buys 1.70× at 7.5% density, 1.45× at 25.7%, 1.21× at 50.6%. No peak-memory reduction. MoBA's gather kernel is faster (74937 vs ~56000). State plainly: *the contribution is which checkpoint you can afford to run at a given density, not the kernel.*

**13. Negative results and limitations.** LongBench null with power analysis and per-task breakdown; no memory savings; n=1 cells; the eval-integrity audit.

**Cut entirely:** all structured-selector PPL cells at density ≥ 0.484 and all `('dense','1.0')` selector cells (harness bug); all 365M/8k-trained RULER at 30k (floor); the 1.2B/30k PG19 `dense` triple (65.112/64.454/64.747 — broken).

---

# 2. THE PRIMARY CLAIM AND THE R3 PROBLEM

## The claim (one sentence)

> **A single checkpoint pretrained across a distribution of block-sparse attention budgets and masks, followed by a dense anneal over the final 20% of steps, attains near-minimal deployment regret across a 16× range of test-time attention densities — 0.006 nats at 1.2B/30k versus 0.331 for dense pretraining — while matching or beating dense pretraining at full attention.**

## Pre-registered primary metric

**Max deployment regret**, in nats/token:

$$\mathcal{R}(a) \;=\; \operatorname*{mean}_{c\,\in\,\mathcal{C}} \; \max_{d\,\in\,\mathcal{D}} \Big[\log \mathrm{PPL}_{a}(c,d) \;-\; \min_{a'} \log \mathrm{PPL}_{a'}(c,d)\Big]$$

with $\mathcal{D}=\{1.0, 0.5, 0.25, 0.125, 0.0625\}$, $\mathcal{C}=\{$FineWeb-val, arXiv-OOD, PG19-OOD$\}$, **evaluated at the model's native training length**. Report mean regret as secondary, per-seed dots always.

## Why this is the honest metric and not a post-hoc rescue — the direct answer to R3

The reviewer is right that switching from relative degradation to absolute PPL *because* relative ranks Resampled first would be metric-shopping. **So don't switch. Report both, pre-register regret, and make the disagreement the mechanism section.** Five reasons regret is the honest choice, all statable *before* seeing which arm wins:

1. **It never self-normalizes.** Relative degradation divides each arm by *its own* dense anchor. That is a metric an arm can improve by getting *worse* at full attention. Resampled's #1 rank on relative degradation (+2.2%) is partly bought this way: at 1.2B/30k arXiv its anchor is 10.255 vs Mixed 10.138 vs M→D20 9.626. No practitioner ever deploys "your own anchor."
2. **It is a max, not a mean.** It cannot be won by dominating extreme budgets nobody deploys — the arm must be near-best at *every* density including 100%. This is the constraint that makes the metric adversarial toward the sparse arms, not toward Dense.
3. **It is literally the decision problem the paper poses.** You ship one checkpoint before knowing the serving budget; regret is the minimax loss of that decision. The metric is derived from the framing, not fitted to the result.
4. **It is in log units**, so it is scale-free and composes across corpora of wildly different difficulty (PG19 ~50 PPL vs FineWeb ~18.5).
5. **It is pre-committed on a fixed grid**, not on the best cell.

And then the crucial move — **turn R3 into Section 6**:

> The two metrics disagree. Relative degradation ranks Resampled first (flatness 0.399 vs Mixed 0.381 — statistically indistinguishable); deployment regret ranks M→D20 first at 1.2B (0.006 vs Resampled 0.063). *The entire disagreement is the anchor term.* Relative degradation measures flatness alone; deployment regret measures flatness plus anchor. This is not a metric dispute — it is the paper's decomposition, and each metric is the right one for the quantity it isolates.

Report the sentence "on relative degradation, Resampled ranks first" **in your own abstract-adjacent text**. A reviewer who finds it themselves writes a rejection; a reviewer who is handed it writes a revision request.

---

# 3. MECHANISM

## Evaluate the reviewer's proposed decomposition

The decomposition is right in structure but **the reviewer has the credit assignment wrong**, and the corrected version is more interesting. The ladder (365M/8k, n=5 for Dense/Mixed/M→D*, n=1 for Fixed/Resampled — this is the weak link):

| Rung | Flatness (Δln PPL over 16×) | Δ flatness | Anchor cost | Max regret |
|---|---|---|---|---|
| Dense | 0.757 | — | 0 | 0.360 |
| + any sparse training (**Fixed**) | 0.475 | **−0.282 (75% of total)** | +3.2% | 0.110 |
| + mask diversity (**Resampled**) | 0.399 | −0.076 (20%) | +2.1% | 0.028 |
| + budget diversity (**Mixed**) | 0.381 | −0.017 (5%) | +2.3% | 0.028 |
| + dense anneal (**M→D20**) | 0.434 | +0.053 (gives back 14%) | **+1.3%** | 0.051 (365M) / **0.006 (1.2B/30k)** |

**Corrected story:**
- **Flatness is bought almost entirely by training sparse at all** (75%), with mask diversity a real but secondary 20%. Budget diversity contributes ~nothing to flatness. Do *not* claim "diversity buys flatness" — the data says "sparsity buys flatness, diversity refines it."
- **Budget diversity earns its keep somewhere else entirely**: (i) **held-out selector transfer** — Mixed beats Resampled on 6/6 native-30k RULER cells and beats Dense on 6/6, while Resampled beats Dense on only 3/6 and Fixed is sign-inconsistent across scale; (ii) **the length inversion**, which only mask+budget-diverse arms exhibit; (iii) **anchor preservation at scale** — at 1.2B/30k arXiv, Mixed's anchor (10.138) is better than both Fixed (10.391) and Resampled (10.255).
- **The anneal trades flatness for anchor at a measured, monotone, convex-favourable rate**: it gives back 14% of flatness for 42% of the anchor cost, and at 1.2B native-30k it overshoots — beating dense pretraining at full attention (9.626 vs 9.990).

## Diagnostics that would evidence it (all inference-only, ~hours)

Ranked by decisiveness. Each is a **falsifiable prediction**, not a fishing trip.

1. **The mass-reliance reparameterization (highest value).** Plot PPL against *fraction of attention mass removed* rather than *fraction of blocks removed*. **Prediction:** if flatness is entirely "Mixed spreads its mass," the Dense and Mixed curves **collapse onto each other** under this reparameterization. If they don't, there is a genuine redundancy/re-routing effect beyond mass spreading. Either outcome is publishable and it is the single most informative plot you can make for free.
2. **Ablation-KL redundancy.** Per head, mask the top-1 attention block and measure KL(full ‖ ablated) on held-out text. **Prediction of the decomposition:** Mixed ≪ Dense; and critically **M→D20 ≈ Mixed** (retains redundancy) while its *mass concentration* moves back toward Dense. That double dissociation is the direct mechanistic proof that "the anneal buys the anchor without spending the redundancy," and it is exactly what the regret numbers imply.
3. **Mass concentration curves.** Fraction of attention mass in top-m blocks (m = 1,2,4,8), per layer, per arm, as a function of length. Report Gini. **Prediction:** Dense > M→D20 > Mixed.
4. **Attention entropy vs context length** at matched density — this is the proposed mechanism for the extrapolation inversion.
5. **Long-range selection fraction:** what fraction of top-k-selected keys lie beyond the trained relative distance at 16k. Distinguishes RoPE-OOD from entropy dilution.
6. **Position-restricted control at 16k:** compare content top-k vs a mask keeping only pairs within 8k relative distance (plus sinks) vs random, at matched density. If (ii) ≈ (i), the inversion is RoPE-OOD and content selection is incidental.
7. **Induction-head survival under masking** (n_heads with head-ablation-induced ICL loss above threshold), per arm.

---

# 4. EXPERIMENT PLAN (ranked, costed, with falsifiers)

Budget assumption: ~4 preemptible 4–6 GPU pods × 3 weeks ≈ 28 nominal 365M/8k-44k-step slots, ≈ **13–14 usable** after preemption; plus one large pod currently held by 3B.

### Tier 0 — free (eval-only, ≈1–3 days on 4 workers). Do all of these; they are non-negotiable.

| # | Experiment | Cost | Buys | Falsifier |
|---|---|---|---|---|
| **0.1** | **RULER re-scoring: span-level exact-match / recall@answer-span, plus a no-context and shuffled-context floor control.** | ~50 jobs | The entire held-out-selector defense (R2). **This is the highest value-per-GPU-hour item in the whole plan and it gates everything else.** | **If Mixed 0.433 vs Dense 0.374 collapses to ≈0 under span-EM** — i.e. 0.43 is a template-copying floor, not retrieval — the 6/6 result is an artifact and §8b dies. Given every arm/selector returns 0.43–0.44 in the 365M/8k-at-30k cells, this risk is **real and material**. |
| **0.2** | **Eval-integrity audit.** Re-run and quarantine: all structured-selector cells at density ≥0.484 (Dense quest 37.910@0.5 vs 29.190@0.484); all `('dense','1.0')` selector cells (Dense 72.571 vs true 18.5); the 1.2B/30k PG19 dense triple (65.112/64.454/64.747); all cells with σ/μ > 0.3 (e.g. M→D10 1.2B 30k fineweb dense 56.954±20.956). | ~200 jobs | Kills R6. Prevents a reviewer finding it. | If >30% of the structured-selector suite is unrecoverable, drop the PPL-selector suite and rest §8b on RULER alone. |
| **0.3** | **Held-out budget sweep** at 365M/8k, n=5: densities {0.031, 0.09, 0.19, 0.38, 0.75}, interleaved with and below trained budgets. Table marks in-distribution vs held-out. | ~90 jobs | Direct evidence for budget *interpolation and extrapolation*, not just the trained grid. | If regret spikes at *interpolated* held-out budgets (0.09, 0.19, 0.38), the model memorized 5 budgets rather than learning a family — serious. |
| **0.4** | **Never-trained perturbation families**: random head ablation (10/25/50%), layer drop, KV 4-bit/8-bit quantization, SnapKV eviction. 365M n=5 + 1.2B n=1. | ~120 jobs | Potentially converts the paper from "sparse attention" to "**mask-diverse pretraining induces general representational redundancy**" — a strictly better paper, and the total answer to R2. | If Mixed ≈ Dense under head ablation and quantization, the redundancy story is dead and you must say so; the paper stays a sparse-attention paper. |
| **0.5** | **Paired-by-seed statistics** (shared init/data order), + BH-FDR across the pre-registered cell family, + per-seed dots in every figure. Replace all "σ" language with "k/n seeds separated" and paired CIs. | free | Kills R6's second half. Paired analysis on the 365M/8k grid buys real power for nothing. | — |
| **0.6** | **All mechanism diagnostics** (§3, items 1–7). | ~1 day | Section 7. | If the mass-reliance reparameterization collapses Dense onto Mixed, the mechanism is "mass spreading," which is a weaker but still honest story. |

### Tier 1 — the compute plan (ranked)

| Rank | Experiment | Cost | Buys | Falsifier |
|---|---|---|---|---|
| **1** | **Cross-family 2×2: train `Mixed-S`** — budget-diverse but with *structured* training masks (sink + sliding of randomly sampled width + strided/BigBird-style), 365M/8k, **3 seeds**. Evaluate {Dense, Mixed, Mixed-S} on both random and structured deployment families. | **3 runs (~9 days wall / 3 pods)** | **The single highest-value compute spend.** It is the only experiment that converts R2 from *defended* to *answered*, and R2 is the objection that decides the paper. | **KILL CRITERION K1:** if the matrix is diagonal-dominant — off-diagonal regret reduction < 25% of on-diagonal — the effect is train/test matching and the paper must be retitled to a mask-family-specific finding. |
| **2** | **Fixed ×2 and Resampled ×2 additional seeds** at 365M/8k → n=3. | **4 runs** | The *entire mechanism section* currently rests on **n=1** for both Fixed and Resampled. This is the most embarrassing hole in the paper and the cheapest to fix. Seed variance at 365M/8k is tiny (Mixed ±0.040 on 18.877), so n=3 with paired analysis is sufficient. | **K5:** if Fixed's regret comes in ≤0.038 (within 0.01 of Mixed), "diversity" is not the active ingredient and the paper collapses to "train sparse," which is BigBird. Currently 0.110 vs 0.028 — a 4× gap — so this is unlikely, but it is the pre-registered line. |
| **3** | **Iso-FLOP Dense**: Dense at 365M/8k with **+26% tokens**, 2 seeds. (Mixed's mean trained density is 173/320 = 54.1%; at 8k with d_model 1024, attention is s/(s+6d) = 57% of FLOPs, so a *theoretically* efficient Mixed kernel would be 0.57×0.459 = **26% cheaper**, not the 5–10% you assumed.) | **2 runs** | Closes R4 completely and pre-empts the most technically credible attack. | **K3:** if +26%-token Dense closes ≥60% of the regret gap, the result is a compute artifact — abandon. |
| **4** | **365M/30k, seed 43, Dense + Mixed** (native-long ladder). Cost ≈4× an 8k run each. | **2 runs ≈ 8 slots** | Turns the native-30k story — where the *anchor* result, the M→D20 win, and the held-out-selector result all live — from n=1 into n=2. Take only if Tier 0.1 comes back positive. | If seed 43 reverses the M→D20 < Dense anchor result at native length, the anneal headline is n=1 noise. |
| **5** | **3B: kill Resampled, start Dense.** 3B Resampled is at 9.75k/100k and **cannot finish**; its marginal value is ~zero (a mechanistic ablation at n=1/3B answers nothing the 365M n=5 answers better). Redirect that pod to **3B Dense** and compare **iso-step** with 3B Mixed at the largest common step count — you do **not** need 100k steps, you need matched steps. | reallocation, no new budget | Converts 3B from "uninterpretable n=1 with no control" into a legitimate iso-step Dense-vs-Mixed sign check at a third scale. | **K4:** if the iso-step 3B comparison reverses sign on the random-mask grid, the trend is anti-scaling — restrict all claims to ≤1.5B and say so explicitly. |
| — | **D→M at 365M**, LongBench expansion, more 1.2B seeds | — | **Skip.** D→M is already answered at 1.2B (Pareto-dominated). More LongBench at 365M buys precision on a floor. An n=2 variance estimate at 1.2B has 1 df. |

**I disagree with the reviewer on three of its cuts.**
- **Do not cut 3B** — cut *3B Resampled* and fix the missing *3B Dense* control. The reviewer diagnosed the symptom (n=1 is uninterpretable) and prescribed deletion when the cure (a matched-step control, using compute already allocated to a run that cannot finish) is nearly free.
- **Do not cut the efficiency table** — it is your proof for R4 (identical throughput across arms ⇒ the runs were iso-realized-FLOP). Cutting it removes your only evidence.
- **Do not cut LongBench** — report it as a pre-specified null (§R6). Deleting a measured negative and having a reviewer ask "you ran LongBench, where is it?" is strictly worse than reporting it with a power analysis.

---

# 5. REBUTTAL STRATEGY (R1–R6)

### R1 — "headline confounds sparsity fragility with length extrapolation." → **(a) DEFUSABLE BY REFRAMING. No experiment needed; the data already exists.**
The 8k-eval grid is in the digest at **n=5**. At 6.25% density, *at the trained length*: Dense degrades +73.2/+204.6/+83.4% vs Mixed +31.9/+82.2/+30.7% — ratios **2.30×/2.49×/2.72×** (16k: 2.48×/2.80×/3.74×). **Move the headline to the 8k grid, demote 16k to §9.** Additionally: (i) the reviewer's premise that "every arm inverts at 16k" is false — Dense never inverts on any corpus; the inversion is arm-specific and shows a monotone dose-response in anneal fraction across 4 points × 3 corpora; (ii) the strongest anneal cell (1.2B/30k, M→D20 9.626 < Dense 9.990) is at **native** length and is untouchable by R1. **Cost: zero. Rewrite, don't re-run.**

### R2 — "circularity: trained on random block masks, gains decay with distance from that family." → **(b) REQUIRES ONE EXPERIMENT, but is already 70% answered.**
Four-part response:
1. **The reviewer's own evidence is wrong.** "Sliding ≈ 0" comes from 365M/8k-trained models evaluated at 30k, where *every arm and selector* returns 0.43–0.44 — a floor, not a null. On **native-30k** models: **Mixed > Dense on 6/6 held-out-selector cells** (sliding, sink+local, H2O at 12.5%, two scales), +4.8% to +28.9%, sign test p=0.031. None of these is a random block mask; H2O is an eviction policy, not a static mask at all.
2. **Frame random masks as a diagnostic, not a deployment mechanism** — the sparse-attention analogue of Gaussian noise in ImageNet-C: parameterized, monotone, and selector-free, so it isolates sensitivity from selector quality.
3. **The headline budgets are already extrapolation.** 12.5% and 6.25% density are **below the minimum trained density (11/64 = 17.2%)**. Mark this in every table.
4. **Explain the residual gradient rather than hiding it.** The transfer decays with the *residual information loss of the selector*: a good selector (Quest at 12.5%, near ceiling at 0.877–0.936) destroys little, so there is little to be robust to. This is a **testable prediction**: the Mixed-minus-Dense advantage should be proportional to the Dense-model's own degradation under that selector. Plot it. If the relationship is monotone, "circularity" is reframed as a *dose-response law*.
5. **The experiment that closes it:** the Mixed-S 2×2 (Tier-1 #1).

### R3 — "metric switching." → **(a) DEFUSABLE, and convertible into a contribution.**
Pre-register deployment regret; report relative degradation alongside; state explicitly that **Resampled ranks first on relative degradation**; and show that the two metrics differ by exactly the anchor term, which is the paper's decomposition. Volunteer the disagreement in §6. Also note the reviewer's implicit premise — that absolute PPL "rescues" Mixed — is only half right: on *max regret at 365M/8k*, Mixed (0.0277) and Resampled (0.0276) are **tied**. Mixed's separation appears at 1.2B/30k and on held-out selectors, not on the 365M PPL grid. Say that.

### R4 — "no iso-FLOP accounting." → **(a) DEFUSABLE BY DATA + (b) one cheap confirmatory run.**
The efficiency table the reviewer told you to cut is the answer: at matched deployment density, **Dense, Fixed and Resampled achieve identical throughput** (1.2B/30k: 56266 / 56144 / 56150 tok/s at d=0.075; 33132 / 32922 / 32959 at d=1.0; spread 0.2%). The block-sparse path materializes and masks, so **all arms consumed identical wallclock and identical realized FLOPs**. The comparison is iso-step *and* iso-realized-FLOP. Then concede the theoretical point precisely: an efficient kernel would make Mixed ~26% cheaper at 8k (not 5–10% — compute it and report it), and run **Dense +26% tokens** at 365M ×2 seeds to close it empirically.

### R5 — "no efficiency contribution; MoBA has a better kernel." → **(c) CONCEDE FULLY, then reframe.**
Concede: no kernel contribution, no memory reduction, MoBA's gather kernel is faster (74937 vs ~56000 tok/s). Never use "efficient" in the abstract. **Reframe:** efficiency is not a claim, it is the **exchange rate** that gives the robustness its value — sparsity buys 1.70× at 7.5% density, and *which training arm you use changes throughput by 0.2%*, so the only lever on quality-at-a-given-speed is the checkpoint. Add: the recipe is **selector- and kernel-agnostic** and composes with MoBA's kernel; indeed MoBA-as-a-training-arm is the *least* elastic arm we measure (1.2B/30k RULER dense 0.842 vs Mixed 0.921; 365M topk@0.25 35.219 vs Mixed 30.633), which is an argument for applying our recipe *to* MoBA, not against it.

### R6 — "statistical discipline." → **(b) REQUIRES WORK, partly (c) CONCEDE.**
Concede the corrupted evals; report the root cause (aggregate NLL in log space, never `math.exp` an aggregated sum), state the audit protocol, and publish the quarantine list. **Then go further than the reviewer asked**, because there is more corruption than you flagged: the structured-selector harness is broken at density ≥0.484 (Dense quest 37.910@0.5 vs 29.190@0.484 — monotonicity violated) and at `('dense','1.0')` (Dense 72.571 vs a true dense-deploy PPL of 18.5); the 1.2B/30k PG19 dense cells read 65.112/64.454/64.747 against a 120-budget value of 19.2. Finding these yourself and reporting them is worth more than they cost. Fix n: Tier-1 #2 takes Fixed and Resampled to n=3. Adopt paired-by-seed tests, BH-FDR over the pre-registered family, per-seed dots, and delete every "σ" claim.

**On LongBench specifically — the reviewer says cut; I say report as a null, and I have data it doesn't.** The macro average (Dense 3.703 vs Mixed 3.333) is **not a valid single measurement**: it is dominated by one task. **54% of the entire gap comes from 2wikimqa alone** (Dense 5.594±0.283 vs Mixed 4.195±0.360, t=+6.11 — the only task with real separation). Dense wins **5/7** tasks (sign test p=0.45), and the two tasks that go the *other* way include **passage_retrieval_en** (Dense 2.428±1.266 vs M→D10 3.028±0.884) — consistent with the RULER retrieval result. Report the per-task table, the sign test, and a power statement ("powered to detect >0.5 macro-F1; observed 0.37"), and note that at 1.2B there is **no Dense LongBench control at all** so no scale-reversal claim is possible. That is a competent negative-results section, not a weakness.

---

# 6. VENUE + TIMELINE

**Recommendation: COLM 2027 as the primary target, with ICLR 2027 as a conditional opportunistic shot, and a workshop submission now.**

| Date | Action |
|---|---|
| **Aug 2–5** | Tier 0.1 (RULER span-EM re-scoring + floor controls) and Tier 0.2 (integrity audit). **These gate everything.** Kill 3B Resampled; launch 3B Dense. |
| **Aug 5** | **Go/no-go on §8b.** If span-EM kills the RULER gap → K2 triggers, go TMLR-only. |
| **Aug 5–8** | Launch Tier-1 #1 (Mixed-S ×3), #2 (Fixed/Resampled ×4), #3 (Dense-isoFLOP ×2). Tier 0.3–0.6 run concurrently on eval workers. |
| **Aug 15** | Submit the **length-extrapolation-inversion** result to a NeurIPS 2026 workshop (near-certain accept; timestamps the finding; generates free reviews). |
| **Aug 25–Sept 5** | Tier-1 runs land. **Go/no-go on K1** (the 2×2). Write the paper against the surviving evidence. |
| **Sept 15** | **Decision point.** If the 2×2 is off-diagonal-positive *and* span-EM held → submit **ICLR 2027** (abstract ~Sept 18, full ~Sept 24). Otherwise → do not submit; keep running. |
| **Oct–Feb** | 3B Dense/Mixed iso-step lands; 365M/30k seeds; incorporate ICLR reviews if submitted. |
| **~March 2027** | **Submit COLM 2027** (primary target). |
| Fallback | **TMLR** any time — rolling, no novelty bar, action-editor model turns R2 into a revision request rather than a rejection. |

**Acceptance probabilities (justified):**

| Venue / state | P(accept) | Reasoning |
|---|---|---|
| ICLR 2027, **as-is today** | **10–12%** | Matches the adversarial review. Three reviewers need to find two of {circularity, no efficiency, n=1 at scale, corrupted evals, negative downstream}. |
| ICLR 2027, Tier 0 + Tier 1 #1–#3, **positive 2×2** | **30–35%** | R1 dead, R2 answered, R3 converted, R4 dead, R5 conceded, R6 fixed. Still an unflashy empirical paper with no efficiency contribution; ICLR variance dominates. |
| ICLR 2027, **diagonal-dominant 2×2** | **12–15%** | You must retitle to a mask-family-specific finding; the contribution shrinks below ICLR's bar. Don't submit. |
| **COLM 2027**, full plan + 3B iso-step + 30k seeds | **40–48%** | COLM's pool rewards careful LM-training empiricism and honest negatives; seven extra months converts every n=1 cell into n≥2 and lets 3B finish. **Best expected value.** |
| **TMLR**, Tier 0 + Tier 1 | **70–80%** | No novelty bar; explicit tolerance for careful unflashy work; the decomposition and the honesty table are exactly what TMLR rewards. |
| EMNLP/ACL | **<15%** | Benchmark-driven pool; the LongBench null and the weak speedups are exactly what that community punishes. Avoid. |

The ICLR shot is +EV *only* under a positive 2×2, because an OpenReview-public rejection containing the word "circular" is a cost you carry into COLM. Under a negative or ambiguous 2×2, skip ICLR entirely.

---

# 7. KILL CRITERIA (stated in advance, before the data)

**K1 — Cross-family transfer (the primary kill).** In the Mixed-S 2×2 at 365M/8k, define off-diagonal transfer as the fraction of the on-diagonal regret reduction that survives when train-family ≠ eval-family. **If mean off-diagonal transfer < 25%, abandon the "elasticity/robustness" framing entirely.** The result is train/test matching, and the honest residual paper is a short note: "sparse-attention pretraining robustness is mask-family-specific" — a negative result worth a workshop, not a main-track paper.

**K2 — RULER scoring artifact.** If span-level exact-match re-scoring plus a no-context floor control shows that the Mixed-vs-Dense gap on native-30k held-out selectors (0.433 vs 0.374; 0.423 vs 0.333) is template-copying rather than retrieval — i.e. Mixed span-EM − Dense span-EM < 20% of the token-accuracy gap — **delete §8b and all downstream claims.** Only the PPL-frontier claim survives; the paper becomes TMLR-only. *(This is the most likely of the seven to trigger: 0.43–0.44 is the exact value every arm and every selector returns in the known-degenerate 365M/8k-at-30k cells.)*

**K3 — Compute artifact.** If Dense trained with +26% tokens closes ≥60% of the deployment-regret gap at 365M/8k, the effect is a compute confound. **Abandon.**

**K4 — Anti-scaling.** If the iso-step 3B Dense-vs-Mixed comparison reverses sign on the random-mask density grid at the largest common step count, **abandon**, or restrict every claim to ≤1.5B and state the boundary in the abstract.

**K5 — Diversity is not the ingredient.** If at n=3 the Fixed arm's max deployment regret at 365M/8k falls within 0.010 nats of Mixed's (i.e. ≤0.038 against the current 0.110), then "diversity" contributes nothing beyond "train sparse at all," the contribution is BigBird's training recipe re-measured, and the paper is not publishable as framed. **Abandon or reframe as a pure measurement paper.**

**K6 — Integrity.** If the Tier-0.2 audit finds that the *random-mask* suite (not just the structured-selector suite) is corrupted at a rate above ~5% in the n=5 365M/8k cells, **stop and rebuild the eval harness before writing anything.** Everything in this document rests on those cells.

**K7 — The anchor result is a single seed.** If the 365M/30k seed-43 replication reverses M→D20's full-attention win over Dense at native length, **drop the anneal-beats-dense claim** and demote the anneal to a pure trade-off knob. (The claim survives as a knob either way; only the "free lunch" framing dies.)

---

## The one-paragraph summary

The paper is real, and it is stronger than either you or the adversarial reviewer believes — but for different reasons than either of you argued. **R1 is already refuted by data you have** (the 8k grid at n=5 shows 2.3–2.7× gaps with no length extrapolation, and Dense never inverts). **R4 is refuted by the efficiency table the reviewer told you to delete** (0.2% throughput spread across arms ⇒ iso-realized-FLOP). **R2 is 70% refuted by the native-30k RULER ladder** (Mixed > Dense on 6/6 held-out-selector cells, p=0.031) — provided that result survives span-level re-scoring, which is the single most urgent thing you can do and which costs nothing. **R3 becomes your mechanism section** rather than a wound. What is genuinely missing is not what the reviewer listed: it is a 1.2B/8k Dense control (which does not exist), a 3B Dense control (which is not planned, while a 3B Resampled run that cannot finish burns a pod), and n>1 on Fixed and Resampled — the two arms the entire decomposition rests on. Fix those, run the Mixed-S 2×2, and you have a COLM paper at ~45%.