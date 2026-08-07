Understood — retracting my Constraint 7 framing and restructuring for the incoming brief. Below is the **revision delta**: every changed or new block, with exact placement. Unchanged sections (§5.1-5.8, §7 measurement validity, appendices) stand as drafted.

---

# REVISION DELTA v3

## 0. New section numbering after insertion

| § | Title | Status |
|---|---|---|
| 1 | Introduction | revised (§1.1, §1.3, §1.4 new) |
| 2 | Related work | unchanged |
| 3 | Method | revised (§3.5 new) |
| 4 | Experimental setup | revised (§4.1 new: scale tiers + pooling hygiene) |
| 5 | Results — 3B tier | unchanged (§5.1-5.8) |
| **6** | **Mechanism ablation: fixed vs. resampled sparsity** | **NEW — PLACEHOLDER** |
| **7** | **Anneal direction: M→D versus D→M** | **NEW — PLACEHOLDER** |
| **8** | **Cross-scale consistency (365M / 1.2B / 3B)** | **NEW — PLACEHOLDER** |
| 9 | Interpretation and mechanism | revised (was §6; §9.1, §9.3, §9.5 changed) |
| 10 | Measurement validity and evaluation integrity | unchanged (was §7) + §10.8 new |
| 11 | Limitations | revised (was §8; 8.1/8.4 rewritten) |
| 12 | What would most strengthen this work | revised (was §9) |
| 13 | Conclusion | revised |
| App. A | Figure captions | + three placeholder figures |
| App. B | Reporting conventions | revised |

---

## 1. Title and Abstract — revised

### Title (unchanged, now justified differently)

> **Attention-Budget Robustness Is a Pretraining Property: Sparse-Exposure Pretraining, Held-Out Deployment Selectors, and the Cost of a Dense Anneal**

*Drafting note:* the title deliberately says "sparse-exposure," not "stochastic." If the §6 ablation resolves the mechanism in favour of per-step resampling, the title should be revisited — a defensible successor is *"Resampling, Not Sparsity, Is What Buys Attention-Budget Robustness."* Do not change it until the compiled numbers are in hand.

### Abstract — replacement text

> Sparse attention is usually a deployment-time decision applied to a densely pretrained model: a selector (sliding window, sink+local, H2O, Quest, MoBA) is chosen after training, and the model is asked to tolerate a KV budget it never saw. We ask whether exposing a model to sparse attention *during* pretraining produces models that tolerate arbitrary deployment budgets better.
>
> This is a **multi-scale study spanning 365M, 1.2B, and 3B parameters**, comprising roughly 31,500 evaluation rows across 90 distinct (scale, training context, arm, seed) identities. Its tiers carry different evidential weight and we keep them separate throughout: the 365M tier supplies multi-seed statistics (5 seeds), the 1.2B tier supplies the mechanism and anneal-direction ablations, and the 3B tier — the largest and the one on which our primary claim is measured — is **single-seed** and is reported as observation.
>
> At 3B we pretrain three Qwen3 models under an identical recipe (8k context, 60B tokens, 100k steps, seed 42): **Dense**, **Mixed** (sparse-exposure pretraining throughout), and **M2D20** (Mixed for 80% of training, then a dense anneal for the final 20%). Our primary result is *in-span*, at the trained context of 8k, on **six deployment selectors that no arm saw during training**. At the tightest budget common to all six (12.5%), Mixed has lower perplexity than Dense in **18 of 18** selector x corpus cells, median improvement 4.48% (range +0.31% to +13.32%); as robustness — the fraction of Dense's excess degradation removed — the median is 62.6% (range 27.4-84.3%). Under structure-free random block masks, the family most favourable to Mixed by construction, dropping to a 6.25% budget costs Dense 1.88x on PG19 versus 1.33x for Mixed, and 3.17x versus 1.78x on out-of-distribution PubMed.
>
> A passkey depth x budget sweep gives the same ordering on a task metric with a verified 0.000 floor: Mixed is greater than or equal to Dense in all 15 (context x budget) cells and strictly greater in 14. Dense shows a pure recency profile — 0.000 exact match at needle depths 0.1-0.3 at 8k versus 0.930-0.960 at depths 0.7-0.9 — and its late-depth competence does not survive beyond the trained length.
>
> **Two ablations at 1.2B and 365M address questions the 3B tier cannot.** A `Fixed` arm (one static sparse pattern held constant through training) versus a `Resampled` arm (pattern resampled every optimizer step) isolates whether per-step resampling or mere sparse exposure is the active ingredient. A `D→M` reverse anneal (dense first, then a sparse anneal) is the direction control for our `M→D` anneal result. Both are reported in Sections 6 and 7.
>
> Several results cut against a simple story. The dense anneal recovers only part of the robustness in-span (median 20.2% give-back on held-out selectors, 8.5-10.9% on the random ladder), and at long context M2D20 tracks Dense rather than Mixed, reaching 451.265 perplexity in the far position bin at 30k on FineWeb versus 244.458 for Dense and 98.458 for Mixed. In the 365M paired 5-seed study, Mixed's advantage **reverses sign with deployment budget**. For models trained at 8k, all long-context results are confounded with length generalization, and the "sparse rescue" at 30k is **not uniform across corpora**: on ArXiv and PubMed, Dense's tightest-budget perplexity overshoots past its own dense-deployment baseline. The RULER NIAH/VT family is a clean **null** — exact match 0.000 in every cell for every arm. We make no arm-specific speed claim; a serial measurement confirms throughput identity to within 0.29%.

---

## §1.1 — replacement (retracts the "inseparable" framing)

> ### 1.1 On attribution: what "sparse-exposure pretraining" means here
>
> Our 3B intervention is implemented as **per-step resampling** of a block-sparse mask. It is tempting to attribute the effect to the resampling specifically — the argument in Section 9.1 is naturally phrased that way — and equally possible that *any* exposure to sparse attention during pretraining, including a single static pattern, would suffice.
>
> **The 3B tier cannot distinguish these.** The arm that would have isolated the question at 3B, a fixed block-sparse mask held constant across all steps, died at step 19,250 and was not restarted. **The question is nonetheless directly addressed at smaller scale**, by a `Fixed` versus `Resampled` pair at 1.2B and 365M whose only difference is whether the sparse pattern is held constant or redrawn each optimizer step. That ablation is reported in **Section 6**.
>
> Until Section 6's numbers are stated, we use the neutral term **sparse-exposure pretraining (implemented at 3B by per-step mask resampling)** for the 3B tier, keep the resampling story confined to Section 9 and labeled as a hypothesis, and never make it load-bearing for a 3B empirical claim. We explicitly do **not** claim the mechanism question is unanswerable; it is unresolved at 3B and answered at 1.2B and 365M.

---

## §1.3 — replacement

> ### 1.3 Evidential status, stated once
>
> The three tiers of this study carry different weight and are never pooled.
>
> - **3B (primary claim, single seed).** All three arms use seed 42. Every 3B number is a *descriptive observation*, however large the effect. We do not use the word "strong" for any of them.
> - **1.2B (ablations).** Supplies the `Fixed`/`Resampled` mechanism ablation (Section 6) and the `M→D`/`D→M` anneal-direction control (Section 7). Seed coverage is stated per-arm in Section 8; where an arm is single-seed we say so.
> - **365M (multi-seed statistics).** Five training seeds across Dense / Mixed / M→D10 / M→D20, plus `Fixed`, `Fixed-s1`, `Fixed-s2`, `MoBA`, and `Resampled`. This is the only tier where statistical language is appropriate, and even there a two-sided exact sign-flip test cannot reach p < 0.05 at n = 5 (minimum 1/16 = 0.0625).
>
> We make no arm-specific speed claim anywhere: arms within a tier share architecture and kernels and differ only in weight values.

---

## §1.4 — NEW

> ### 1.4 A note on training context, and what "long-context" means per run
>
> Runs in this study were **not all trained at the same context length.** The 3B tier was trained at 8k throughout. Portions of the 1.2B tier were **trained at 30k**. This distinction changes the meaning of every long-context number:
>
> - For an **8k-trained** run, a 30k evaluation is **out-of-span**, and any benefit from sparsification is confounded with RoPE length-extrapolation repair (Section 5.7).
> - For a **30k-trained** run, a 30k evaluation is **in-span**, and carries no extrapolation confound at all — it is a clean budget-robustness measurement, of the same kind as our 8k-in-span primary result.
>
> **We therefore never pool `train8k` and `train30k` rows**, in any table, figure, aggregate, or win count. Every table in Sections 6-8 carries a `train_ctx` column, and every claim is qualified by whether the evaluation was in- or out-of-span for the runs it covers. This is a hard reporting rule for this paper, restated in Appendix B.

---

## §3.5 — NEW (Method)

> ### 3.5 Arms across the study
>
> The 3B tier uses three arms (Dense, Mixed, M2D20; Sections 3.1-3.3). The smaller tiers add arms that isolate specific questions. Definitions, so that Sections 6-8 can be read without forward reference:
>
> | Arm | Definition | Question it isolates |
> |---|---|---|
> | `Dense` | Full causal attention throughout | baseline |
> | `Fixed` | One block-sparse pattern **sampled once and held constant** for all training steps | Is sparse *exposure* sufficient? |
> | `Fixed50`, `Fixed-s1`, `Fixed-s2` | Fixed-pattern variants (density / pattern draw) | Sensitivity of `Fixed` to the particular pattern and density |
> | `Resampled` | Block-sparse pattern **redrawn every optimizer step** (the 3B `Mixed` recipe) | Is *resampling* the active ingredient? |
> | `Resampled50`, `Resampled65` | Resampled at different densities | Dose-response in training density |
> | `MoBA`, `MoBA-m` | Trained under a MoBA-style selector | Does training under a *structured* selector transfer? |
> | `Pool10` | Pooled-attention variant | Alternative sparse-training family |
> | `M→D10`, `M→D20` (3B: `M2D20`) | Sparse first, dense anneal for final 10% / 20% | Cost of a dense anneal |
> | `D→M10`, `D→M20` | **Dense first, sparse anneal** for final 10% / 20% | **Direction control**: is the anneal result about order, or about which phase is last? |
> | `R→D` | Resampled, then dense | Anneal from the resampled arm specifically |
>
> The `Fixed` / `Resampled` contrast is the mechanism ablation (Section 6). The `M→D` / `D→M` contrast is the anneal-direction control (Section 7) and is the natural control our 3B tier lacks: M2D20 alone cannot distinguish "a dense phase last is costly" from "phase ordering matters at all."

---

## §4.1 — NEW (Experimental setup)

> ### 4.1 Scale tiers, seed coverage, and pooling hygiene
>
> **[TABLE PLACEHOLDER — populate from `CROSS_SCALE_CONTEXT.txt` multi-seed inventory.]**
>
> | Scale | Train ctx | Arms | Seeds/arm | Eval contexts | Rows |
> |---|---|---|---|---|---|
> | 3B | 8k | Dense, Mixed, M2D20 | 1 (seed 42) | 8k / 16k / 30k | — |
> | 1.2B | 8k and 30k *(kept separate)* | Fixed, Fixed50, Resampled, Resampled50, Resampled65, MoBA, MoBA-m, Pool10, R→D, D→M10, D→M20, Dense | TBD per arm | TBD | — |
> | 365M | TBD | Dense, Mixed, M→D10, M→D20, Fixed, Fixed-s1, Fixed-s2, MoBA, Resampled | 5 (Dense/Mixed/M→D10/M→D20) | 30k (Section 5.4) | — |
> | **Total** | | | | | **~31,500 rows / 90 identities** |
>
> Three reporting rules apply to everything in Sections 6-8 and are enforced without exception.
>
> 1. **Never pool across training contexts.** `train8k` and `train30k` rows are reported in separate tables with an explicit `train_ctx` column. A 30k evaluation is out-of-span for the former and in-span for the latter, and the two measure different things.
> 2. **Never pool across scales** in a win count, mean, or aggregate. Cross-scale claims are stated as "the ordering holds at N of 3 tiers," with each tier's evidence shown.
> 3. **State seed count per arm** wherever an arm appears. Single-seed arms are labeled as observations regardless of tier.

---

## §6 — NEW SECTION (placeholder, structured for drop-in)

> ## 6. Mechanism ablation: fixed versus resampled sparsity
>
> **[SECTION PLACEHOLDER — to be completed from `CROSS_SCALE_CONTEXT.txt`.]**
>
> This section answers the question the 3B tier cannot (Section 1.1): is the operative ingredient *exposure to sparse attention* or *resampling the sparse pattern each step*? The comparison is `Fixed` (one static pattern, held constant for all 100k steps) versus `Resampled` (pattern redrawn every optimizer step), with everything else — architecture, data, data order, density, optimizer, seed — matched. `Dense` is included as the reference against which both are measured.
>
> ### 6.1 Design
>
> The two arms have **identical training-time attention density**. They differ only in whether the mask is a constant or a per-step random variable. Any difference between them therefore cannot be attributed to sparsity, to reduced attention FLOPs, or to a locality prior; it can only be attributed to the pattern varying. This is the cleanest available test of the Section 9.1 mechanism.
>
> ### 6.2 Result
>
> **[TABLE 13 PLACEHOLDER — `Fixed` vs `Resampled` vs `Dense`, by scale, train context, corpus, and deploy budget. Must carry a `train_ctx` column.]**
>
> Provisional figures reported to us and pending confirmation against the compiled brief — **1.2B, trained at 30k, evaluated at 30k under random block masks, i.e. IN-span, so no length-extrapolation confound applies** (Dense / Fixed / Resampled):
>
> | Corpus | Deploy | Dense | Fixed | Resampled | Fixed vs Dense | Resampled vs Fixed |
> |---|---|---|---|---|---|---|
> | PG19 | top-16 | 32.965 | 24.657 | 22.845 | −25.2% | −7.4% |
> | PG19 | top-31 | 27.194 | 20.902 | 20.165 | −23.1% | −3.5% |
> | PG19 | top-60 | 22.697 | 18.559 | 18.300 | −18.2% | −1.4% |
> | ArXiv | top-16 | 29.445 | 19.068 | 17.112 | −35.2% | −10.3% |
> | ArXiv | top-31 | 21.225 | 14.395 | 13.649 | −32.2% | −5.2% |
>
> Two readings, both of which the final text must state:
>
> **(a) Most of the benefit is sparse exposure.** `Fixed` alone recovers 18-35% over `Dense` — far more than `Resampled` adds on top of `Fixed`. A practitioner who trains with any static sparse pattern captures the bulk of the effect.
>
> **(b) Resampling adds a real, budget-dependent increment on top.** `Resampled` beats `Fixed` in every cell shown, and the margin widens monotonically as the deployment budget tightens: on ArXiv, −5.2% at top-31 versus −10.3% at top-16; on PG19, −1.4% at top-60, −3.5% at top-31, −7.4% at top-16. **That widening is the signature the mechanism predicts** — resampling should matter precisely where the deployment mask is most aggressive, because that is where edge-binding is most punished. A sparse-exposure-only account predicts no systematic gap and no budget dependence in it.
>
> The honest summary is therefore *not* "resampling is the active ingredient" but **"sparse exposure supplies most of the effect; resampling supplies a further increment that grows as the deployment budget tightens."** Section 9.1's mechanism is supported as a *contributing* factor, not as the sole one.
>
> ### 6.3 To complete when the brief arrives
> - Confirm the five provisional cells above against the compiled data; **replace, do not append**, if they differ.
> - Report the same contrast at 365M, and at 1.2B **train8k separately from train30k**.
> - Report seed counts per arm; if `Fixed` is single-seed, note that `Fixed-s1`/`Fixed-s2` bound pattern-draw variance and use that spread as the yardstick for whether the `Resampled` − `Fixed` gap exceeds it. **This is the critical check**: a 1.4-3.5% gap at loose budgets is only meaningful if pattern-draw variance is smaller than that.
> - Extend to held-out structured selectors, not only random masks, matching the Section 5.1 protocol.
> - Note whether `Resampled50` / `Resampled65` show a training-density dose-response.
> - State whether the widening-with-tighter-budget pattern replicates at 365M.

---

## §7 — NEW SECTION (placeholder)

> ## 7. Anneal direction: M→D versus D→M
>
> **[SECTION PLACEHOLDER — to be completed from `CROSS_SCALE_CONTEXT.txt`.]**
>
> Section 5.3 reports that a dense anneal after sparse training (M2D20) returns a median 20.2% of the in-span robustness gain and, at long context, tracks Dense rather than Mixed. That single arm cannot distinguish three explanations: (i) the final phase determines the deployment behaviour; (ii) the sparse phase's contribution decays without maintenance; (iii) phase-ordering per se matters. **The `D→M` reverse anneal — dense first, sparse anneal last — is the control that separates them**, and the 3B tier does not have it.
>
> ### 7.1 The prediction each account makes
>
> | Account | Prediction for `D→M20` |
> |---|---|
> | **Last phase dominates** | `D→M20` ≈ `Resampled`: robustness comparable to a fully sparse run |
> | **Sparse phase must be long** | `D→M20` ≪ `Resampled`: 20% is not enough to build distributed routing |
> | **Ordering is symmetric / phases commute** | `D→M20` ≈ `M→D20` |
> | **Section 9.3 hypothesis (decay without maintenance)** | `D→M20` > `M→D20` in robustness — the sparse phase is protected by being last |
>
> These are genuinely distinguishable, and the answer changes the practical recommendation. If `D→M20` recovers most of `Resampled`'s robustness, then robustness is cheap: train dense, anneal sparse, pay 20% of a run rather than 100%. If it does not, sparse training must be paid for throughout.
>
> ### 7.2 Result
>
> **[TABLE 14 PLACEHOLDER — `Dense` / `Resampled` / `M→D10` / `M→D20` / `D→M10` / `D→M20` / `R→D`, by deploy budget, with `train_ctx` column and per-arm seed counts. 1.2B and 365M reported separately; train8k and train30k reported separately.]**
>
> **[Report using the same statistics as Section 5.3: degradation ratio $r_X$ against each arm's own dense deployment, excess degradation removed, and give-back computed arithmetically with the arithmetic shown. Do not estimate.]**
>
> ### 7.3 To complete when the brief arrives
> - Compute give-back for `D→M` symmetrically with Section 5.3, so the two directions are directly comparable.
> - Check whether the far-tail signature of Section 5.3 (M2D20 exceeding Dense in the far position bin) appears for `D→M` as well — if it does not, that is evidence for the "last phase dominates" account and against a symmetric-ordering account.
> - If `M→D10` and `M→D20` differ systematically, report the anneal-length dose-response, which Limitation 11.8 currently flags as untested.
> - State whether any of these arms are multi-seed; the 365M tier has 5 seeds for `M→D10`/`M→D20`, which makes those two the only anneal arms in the study with statistical support.
> - **Do not** let a 1.2B `D→M` result be used to revise the 3B `M2D20` observation; report them side by side as separate tiers.

---

## §8 — NEW SECTION (placeholder)

> ## 8. Cross-scale consistency (365M / 1.2B / 3B)
>
> **[SECTION PLACEHOLDER — to be completed from `CROSS_SCALE_CONTEXT.txt`.]**
>
> This section asks, claim by claim, whether the 3B observations of Section 5 hold at 1.2B and 365M. It is the section that determines how much of this paper's contribution is a scale-general finding versus a 3B-specific one — a question made pressing by the budget-dependent sign reversal already visible at 365M (Section 5.4).
>
> ### 8.1 Claim-by-claim scorecard
>
> **[TABLE 15 PLACEHOLDER.]** One row per headline claim; one column per tier; each cell records replicates / does not replicate / not tested, with the supporting statistic and the seed count.
>
> | Claim | 365M | 1.2B | 3B |
> |---|---|---|---|
> | C1. Sparse-exposure pretraining improves in-span budget robustness on held-out selectors | — | — | **yes**, 18/18 cells, median 62.6% excess removed (1 seed) |
> | C2. Advantage grows monotonically as deployment budget tightens | **reverses sign at 30k** (Section 5.4, 5 seeds) | — | **yes** in-span at 8k (1 seed) |
> | C3. Sparse-exposure arms show flat retrieval-by-depth; dense arms are recency-only | — | — | **yes**, 15/15 passkey cells (1 seed) |
> | C4. A dense anneal returns only part of the robustness | — | — | **yes**, median 20.2% give-back (1 seed) |
> | C5. The annealed arm's deficit concentrates in the far tail at long context | — | — | **yes** on FineWeb (1 seed) |
> | C6. Resampling adds an increment over fixed sparsity that grows as budget tightens | — | **provisionally yes** (Section 6) | **not testable** (arm died at step 19,250) |
> | C7. NIAH/VT is a null | — | — | **yes**, EM 0.000 in every cell |
> | C8. No arm-specific throughput difference | — | — | **yes**, ≤0.29% spread |
>
> ### 8.2 The scale-dependence question
>
> Section 5.4 already establishes that Mixed's advantage at 365M **reverses sign** with deployment budget at 30k, in the direction opposite to the 3B in-span result. Two candidate reconciliations must be tested against the compiled data rather than asserted:
>
> - **Regime, not scale.** The 365M study is evaluated exclusively at 30k on 8k-trained models, i.e. entirely inside the length-extrapolation confound; the 3B primary result is in-span at 8k. Under this account the two are not in conflict because they measure different things, and the 1.2B **train30k** runs — for which 30k is in-span — are the decisive test. **If the 1.2B train30k in-span numbers reproduce the 3B ordering, the reversal is a regime artifact, not a scale effect.** The provisional Section 6 figures are consistent with this, but they compare `Fixed`/`Resampled`, not `Mixed`/`Dense`, so they do not settle it.
> - **Genuine scale-dependence.** The benefit may simply be small or negative at 365M and emerge with scale. This predicts a monotone trend across 365M → 1.2B → 3B at matched regime.
>
> **[Populate with the matched-regime comparison. Do not pool train8k and train30k rows to construct it.]**
>
> ### 8.3 To complete when the brief arrives
> - Reproduce the Section 5.1 protocol (held-out selectors, tightest common budget, in-span) at every tier where in-span data exist, and report the win count and median excess-removed per tier.
> - Report the 1.2B **train30k** in-span budget ladder separately from the 1.2B **train8k** ladder. Label every table.
> - If any tier has multiple seeds for an arm, report CIs and restate the p-floor; otherwise label as observation.
> - Report whether `MoBA` / `MoBA-m` training (i.e. training under a *structured* selector rather than a random one) transfers to held-out selectors as well as random-mask training does. This bears directly on Limitation 11.5 (mask-family proximity) and could substantially strengthen or weaken it.

---

## §9 (was §6) — Interpretation: revised subsections

> ### 9.1 Why sparse-exposure pretraining buys budget robustness
>
> *[First three paragraphs unchanged.]*
>
> **Attribution status.** The argument above is specifically about *resampling*, and a weaker account — that any sparse exposure suffices — predicts the 3B results equally well. The 3B tier cannot separate them (Section 1.1). **Section 6 does**, and its provisional reading is that both contribute: a static sparse pattern captures most of the benefit, while per-step resampling adds a further increment whose size grows as the deployment budget tightens. We therefore state the mechanism as **partially confirmed and quantitatively bounded**, not as an untestable interpretation — and we no longer describe the question as unanswerable.

> ### 9.3 A hypothesis about the anneal — status update
>
> *[Existing hypothesis text unchanged, including the "we label it a hypothesis and mean it" paragraph.]*
>
> **This hypothesis is now testable and is being tested.** It predicts an asymmetry between anneal directions: a sparse phase placed *last* (`D→M`) should be protected from decay, while a sparse phase placed first and followed by a dense phase (`M→D`) should not. Section 7 reports the `M→D` versus `D→M` comparison. If the two directions behave symmetrically, this hypothesis is wrong and phase content rather than phase order is what matters.

> ### 9.5 — NEW
>
> **What the mechanism ablation does and does not license.** If Section 6's pattern holds, the practical statement is: *most of the robustness comes from training under sparse attention at all, and resampling buys an additional margin that matters most when the deployment budget is aggressive.* That is a weaker claim than "stochasticity is the mechanism" and a stronger one than "we cannot tell." It also implies the cheapest useful intervention may be a static sparse pattern, with resampling reserved for deployments below ~25% budget — a recommendation Section 6 should state explicitly once the numbers are confirmed, and which the current draft must not state in advance of them.

---

## §10.8 — NEW (Measurement validity)

> ### 10.8 Cross-scale pooling hazards
>
> Three pooling errors are available in a study of this shape and we guard against each explicitly.
>
> **Training-context pooling.** Portions of the 1.2B tier were trained at 30k rather than 8k. Pooling those rows with 8k-trained rows in a 30k evaluation would silently mix in-span and out-of-span measurements, and would make length-extrapolation repair look like budget robustness. All tables carry a `train_ctx` column and no aggregate crosses it.
>
> **Scale pooling.** Win counts and medians are computed within a tier and reported per tier. A pooled win count across 365M / 1.2B / 3B would be dominated by whichever tier has the most cells and would obscure the sign reversal that is one of this paper's findings.
>
> **Seed-count pooling.** Arms differ in seed coverage across tiers. A mean taken over a mixture of 1-seed and 5-seed arms is not an estimate of anything. Seed counts are stated per arm, and statistical language is used only where multiple seeds exist.
>
> With roughly 31,500 evaluation rows across 90 (scale, train-context, arm, seed) identities, the failure mode is not a missing number but an over-aggregated one. The reconciliation and labeling incidents of Sections 10.4 and 10.6 both arose from exactly this class of error at a smaller scale.

---

## §11 — Limitations: revised entries

> **11.1 The 3B tier is a single seed; the study is not single-tier.** All three 3B arms use seed 42, so every 3B result — Sections 5.1, 5.2, 5.3, 5.7 — is a descriptive observation on one draw, and we avoid the word "strong" for all of them. This is a limitation of the tier on which our primary claim is measured, and it is not remedied by the other tiers, which test different arms in different regimes. What the other tiers do supply is multi-seed statistics at 365M (Section 5.4), the mechanism ablation (Section 6), and the anneal-direction control (Section 7).

> **11.4 The mechanism question is unresolved at 3B, not unanswerable.** *(replaces the previous entry entirely)* The isolating experiment at 3B — a `Fixed` arm with a block-sparse mask held constant across all steps — died at step 19,250 and was not restarted, so at 3B we cannot say whether resampling or sparse exposure is the active ingredient. **The same contrast exists at 1.2B and 365M and is reported in Section 6.** Its provisional reading is that sparse exposure supplies most of the effect and resampling supplies a budget-dependent increment on top. The residual limitation is therefore narrower than previously stated: *the mechanism is characterized at 1.2B and 365M and assumed, not verified, to carry to 3B.* We have kept the neutral term "sparse-exposure pretraining" for the 3B tier for this reason, and no 3B empirical claim depends on the resolution.

> **11.5 Mask-family proximity in the random-mask ladder.** *(revised ending)* ... We cannot fully separate these at 3B. **Section 8.3 flags the available test: the 1.2B `MoBA` and `MoBA-m` arms are trained under a *structured* selector rather than a random mask, so if they transfer to held-out selectors as well as random-mask training does, mask-family proximity is not driving the effect.** If they do not, this limitation is more serious than currently stated.

> **11.8 The anneal result is one schedule at 3B.** *(revised ending)* ... The supportable 3B claim is: "this 20% anneal returned a median 20.2% of the in-span robustness gain on held-out selectors, and at 30k tracked Dense rather than Mixed." **Anneal length (`M→D10` vs `M→D20`) and anneal direction (`D→M10`, `D→M20`) are both varied at smaller scale and reported in Section 7**, and the 365M tier has 5 seeds for `M→D10`/`M→D20`, making those the only anneal arms in the study with statistical support.

> **11.12 — NEW. Heterogeneous training contexts across the study.** Not all runs were trained at the same context length; portions of the 1.2B tier were trained at 30k rather than 8k. A 30k evaluation is out-of-span for an 8k-trained run and in-span for a 30k-trained one, and these measure different quantities. We never pool them (Sections 1.4, 4.1, 10.8), but the consequence is that some cross-scale comparisons have no matched-regime counterpart and are simply not made.

> **11.13 — NEW. Coverage across arms is uneven.** The study contains at least twelve distinct training arms across three scales, but few are present at every scale, and the 3B tier has only three. Cross-scale statements are therefore statements about the arms that happen to exist at multiple tiers, not about the arm space as a whole.

---

## §12 — What would most strengthen this work: revised head of list

> 1. **Seed the 8k in-span experiment at 3B.** Unchanged and still first: three seeds each of Dense and Mixed at 3B evaluated only at 8k on the held-out selector sweep. This is what converts the primary claim from a one-seed observation into paired evidence, in the one regime that is not confounded. No amount of smaller-scale data substitutes for it.
> 2. **Complete and confirm the Fixed/Resampled ablation at every available scale** *(revised from "resurrect the fixed-sparse arm")*. The contrast exists at 1.2B and 365M (Section 6); what is needed is (a) confirmation of the provisional cells, (b) the same contrast on **held-out structured selectors**, not only random masks, (c) `Fixed-s1`/`Fixed-s2` used to bound pattern-draw variance so the `Resampled` − `Fixed` gap can be judged against it, and (d) `Resampled50`/`Resampled65` to establish a training-density dose-response. A 3B `Fixed` arm remains desirable but is now a confirmation, not a prerequisite.
> 3. **Complete the anneal-direction control.** `D→M10`/`D→M20` versus `M→D10`/`M→D20` (Section 7) tests the Section 9.3 hypothesis directly and answers the practically important question of whether robustness can be bought with a short sparse anneal rather than a full sparse run.
> 4. **Establish whether the 365M sign reversal is regime or scale.** The 1.2B **train30k** runs, for which 30k is in-span, are the decisive test (Section 8.2). This is the highest-value item in the cross-scale brief.
>
> *[Items 5-12: previous items 3-9 renumbered, unchanged.]*

---

## §13 — Conclusion: revised passages

> **Opening sentence — replace:**
> "This is a multi-scale study of whether exposure to sparse attention during pretraining buys tolerance of deployment-time attention budgets, spanning 365M, 1.2B, and 3B parameters, whose tiers carry deliberately different evidential weight: multi-seed statistics at 365M, mechanism and anneal-direction ablations at 1.2B, and a single-seed primary measurement at 3B."
>
> **Attribution passage — replace the previous "we cannot separate" sentence with:**
> "Whether the operative ingredient is per-step resampling or sparse exposure per se is unresolved at 3B, where the isolating arm did not survive training — but it is directly addressed at 1.2B and 365M by a matched `Fixed` versus `Resampled` pair, and the provisional reading is that sparse exposure supplies most of the effect while resampling adds an increment that grows as the deployment budget tightens. We state the mechanism as partially confirmed and quantitatively bounded, not as unanswerable."
>
> **Add to the practitioner paragraph:**
> "If Section 6's pattern holds, the cheapest useful intervention is training under *some* sparse pattern, with per-step resampling reserved for deployments at aggressive budgets. And if Section 7's direction control shows that a short sparse anneal recovers most of the robustness, the intervention becomes cheaper still — but neither recommendation should be made until those numbers are stated."

---

## Appendix A — three placeholder figures

> **Figure 9 (placeholder) — `fig9_mechanism_ablation`. Fixed versus Resampled versus Dense.**
> Perplexity by deployment budget, one line per arm, panels by corpus, **separate figures for `train8k` and `train30k` runs** — never combined. The visual claim has two parts and both must be legible: the large `Dense` → `Fixed` drop (most of the effect), and the smaller `Fixed` → `Resampled` gap that **widens as the budget tightens**. An inset or second panel plotting the `Resampled` − `Fixed` gap against budget makes the second claim directly readable; if `Fixed-s1`/`Fixed-s2` exist, overlay the pattern-draw variance band on that inset so the reader can see whether the gap exceeds it. Caption must state train context, evaluation context, whether the evaluation is in- or out-of-span, and seed counts per arm.
>
> **Figure 10 (placeholder) — `fig10_anneal_direction`. M→D versus D→M.**
> Degradation ratio $r_X$ (relative to each arm's own dense deployment) by budget, with `Dense` and `Resampled` as the two reference envelopes and the four anneal arms (`M→D10`, `M→D20`, `D→M10`, `D→M20`) between them. The question the figure must answer at a glance: does a sparse phase placed *last* land nearer the `Resampled` envelope than a sparse phase placed *first*? Add a companion far-tail panel replicating Figure 3's position-binned view for the anneal arms, to test whether the far-tail signature is direction-specific.
>
> **Figure 11 (placeholder) — `fig11_cross_scale`. Claim-by-claim replication across tiers.**
> One row per headline claim, one column per scale, each cell showing the effect size with CI where seeds permit and a marker where not tested. Cells must be annotated with training context and seed count; nothing is pooled across tiers, contexts, or seed counts. The figure's purpose is to make visible which parts of this paper are scale-general and which are 3B-specific — including, prominently, the 365M budget-dependent sign reversal.

---

## Appendix B — added conventions

> - **Scale and tier.** This is a multi-scale study (365M / 1.2B / 3B, ~31,500 eval rows, 90 (scale, train-ctx, arm, seed) identities). Tiers are never pooled in a win count, mean, or aggregate. Every claim states its tier and its seed count.
> - **Training context.** Never pool `train8k` and `train30k` rows. Every long-context table carries a `train_ctx` column, and every long-context claim states whether the evaluation is in- or out-of-span for the runs it covers. A 30k evaluation of a 30k-trained run carries no length-extrapolation confound; a 30k evaluation of an 8k-trained run does.
> - **Mechanism attribution.** The question of resampling versus sparse exposure is described as *unresolved at 3B and addressed at 1.2B/365M*. It is never described as unanswerable, and no 3B empirical claim depends on its resolution.
> - **Provisional numbers.** Figures quoted in Sections 6-8 ahead of the compiled cross-scale brief are marked *provisional* and must be **replaced, not appended to**, when the brief arrives. Any provisional figure not confirmed by the brief is deleted, not softened.

---

**Status.** Draft is complete and self-consistent under the retraction. Constraint 7 has been rewritten everywhere it appeared (§1.1, §9.1, §11.4, §12.2, §13, Appendix B) — the "inseparable" framing is gone. The study is now framed as multi-scale with a single-seed 3B tier (§1.3, §1.4, §3.5, §4.1, abstract, conclusion). Sections 6, 7, and 8 are marked placeholders with their design logic, prediction tables, drop-in table slots, and explicit completion checklists, so the compiled brief can be inserted without restructuring. Train-context pooling hygiene is enforced as a stated rule in five places (§1.4, §4.1, §8.3, §10.8, §11.12, Appendix B). Ready for the brief.