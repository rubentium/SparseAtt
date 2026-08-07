# External Referee Report — `DRAFT_opus_v5.md`

**Paper:** *A three-scale study of sparse-exposure pretraining and deployment-time attention budgets*
**Reviewer:** external referee, no prior involvement with this work.
**Materials consulted:** `DRAFT_opus_v5.md` (1,268 lines), `PAPER_CONTEXT.txt` (794 lines, 3B evidence base, SECTIONS 1–12 + errata E1–E8), `CROSS_SCALE_CONTEXT.txt` (1,756 lines, 365M/1.2B evidence base, P1–P10 / D1–D5), `COST_QUALITY_FRONTIER.md`, `RULER_CORRECTION.md`, `G2_RESULT.md`.

**Scope notes accepted before review.** I have taken as given that (a) errata E2/E3 are retracted and the `niah_*` rows in SECTION 4 of the 3B digest are the needle-removed floor control, not measurements — I verified this independently against `RULER_CORRECTION.md` and against the floor columns of draft Table 5.2, and I agree; (b) p = 0.0625 is the exact sign-flip floor at n = 5 and is not a methodological defect; (c) no recommendation below requires a new training run; (d) the n = 1 status of the 3B tier is disclosed by the authors and is weighed, not treated as concealment.

---

## 1. VERDICT

**Score: 6.5 / 10 — borderline lean accept.**

This is an unusually honest, unusually well-audited empirical paper whose *evidence* is in far better shape than its *claims-per-unit-length*. I sampled 42 numerical claims and traced each to the evidence bases; 33 verified exactly, 9 are mismatches or under-specified, and none is fabricated. That is a much better hit rate than I normally see, and the errors I did find are transcription/scope errors, not invention. The paper's methodological hygiene — tier separation, the `[pooled]` marker, the refusal to inherit two overclaims that its own evidence base makes (D2-B's "monotone in every stratum", D3's "robustness tracks the majority of training"), the printed counter-examples, the p-floor arithmetic — is genuinely exemplary and is the strongest thing about the submission.

What holds it at borderline is not honesty but *evidential weight*. The three headline results rest on: (i) an in-span robustness effect that is real and cross-scale but is a ratio-to-own-baseline statistic whose absolute-perplexity counterpart the paper itself concedes flips at budget 0.25 (§5.1.1); (ii) a schedule-asymmetry claim resting on a single scale, a single seed, and a confound the authors correctly flag (phase order vs. LR position); (iii) a mechanism ablation the authors themselves label directional, with n = 1 per arm and a regime that reverses it. The only multi-seed tier produces a **budget-dependent sign reversal** (§5.4.2: 3 cells favour Mixed at the p-floor, 4 favour Dense) that runs *opposite* to the in-span story and which the paper cannot reconcile because the evidence base does not record the eval length of that table. That is a serious unresolved internal tension sitting at the study's only statistically-supported tier, and it is not the authors' fault, but it does cap the paper.

The added §5.6 frontier is the single best improvement over what I infer the previous version was: it converts "robustness" into a decision-relevant quantity at zero compute cost, and it self-deflates its own biggest numbers. It is also where two of the audit's undisclosed-scope problems live (see M8).

At a top-tier venue this is a 5–6 (borderline reject to borderline accept) on novelty/impact grounds; at a correctness-weighted venue it is a clear accept after revision. Hence 6.5 and *borderline lean accept*, conditional on the nine audit items being fixed.

---

## 2. VENUE FIT

**Recommendation: TMLR. Submit there, not to NeurIPS/ICLR.**

**Why not NeurIPS/ICLR.** Those venues weight novelty and significance, and apply an implicit "would a practitioner change what they do?" bar. This paper's honest answer to that question is stated in its own §5.6.4: the in-span prize is 1.15× total available speedup with four strict-Pareto cells on one corpus at 1.0–1.6% quality gain; the large out-of-span numbers are labelled by the authors themselves as "extrapolation rescue rather than an efficiency win". An area chair reading only C1–C7 and §5.6 will conclude, correctly, that the paper's own frontier section argues the practical case is bounded. Add n = 1 at 3B, a single-scale ablation, and a headline "no significance claim is made anywhere and none is attainable" (abstract, L28), and the modal ICLR outcome is a 5/5/6 with a reviewer writing "interesting but under-powered". The C2 asymmetry result is the one genuinely novel contribution — I am not aware of a prior report of the sparse-first/dense-first asymmetry either — but it lives at one scale with one seed and a disclosed LR confound, which is not enough to carry an ICLR acceptance on its own.

**Why TMLR.** TMLR's two criteria are (i) claims supported by evidence and (ii) interest to some portion of the audience, with *explicitly no significance-of-contribution bar*. This paper is almost purpose-built for that rubric. Criterion (ii) is trivially met — anyone pretraining under a deployment-budget assumption cares. Criterion (i) is where the paper is strong and where the audit below matters: after fixing the nine items, essentially every sentence in the draft is traceable to a printed number, and the paper's tier/conditioning discipline is better than most TMLR accepts. The p-floor arithmetic that damns it at ICLR ("we can never reach p<0.05") is *precisely* the kind of honest limitation TMLR is designed to accommodate, because it is disclosed and correctly scoped rather than papered over.

One caveat: TMLR action editors do enforce "claims supported by evidence" strictly, and items M1, M2, M4 and M8 below are exactly the kind of thing that triggers a "revisions required" decision. They are all one-line fixes.

**Secondary option.** If the authors want a conference, the realistic target is a workshop (ES-FoMo, efficient-attention venues) for the §5.6 frontier alone, or the COLM long-context track, where the U-curve and RULER floor-control material would land better than at NeurIPS.

---

## 3. NUMERICAL AUDIT

**Method.** I sampled 42 claims spread across the abstract, §1, §5.1, §5.2 (all subsections), §5.3, §5.4, §5.5, §5.6, §6, §7 and Appendix A/B, and traced each to `PAPER_CONTEXT.txt`, `CROSS_SCALE_CONTEXT.txt`, `G2_RESULT.md`, `RULER_CORRECTION.md` or `COST_QUALITY_FRONTIER.md`. Where the draft prints a derived quantity (ratio, percentage, count, median) I recomputed it from the raw rows rather than accepting it.

**Result: 33 VERIFIED, 9 MISMATCH / UNDISCLOSED-SCOPE, 0 UNVERIFIABLE-and-unexplained, 0 fabricated.**

I want to state plainly, because it is the most important sentence in this report: **I found no fabricated number.** Every derived statistic I recomputed — including the ones that would have been easiest to fudge, such as the "median 62.6% of excess degradation removed" and the "38 of 42" win count — reproduces from the raw rows. Several reproduce to the third decimal.

### 3.1 VERIFIED (33)

**Abstract and §1**

- **A1. VERIFIED.** Abstract L24, "reduces degradation at the tightest budget from 1.73–3.16× to 1.28–1.82×". Recomputed over every (scale, corpus) cell at budget 4 / eval 8192: Dense min = 1.732 (365M FineWeb), max = 3.157 (1.2B arXiv, and 3.169 at 3B pubmed); Mixed min = 1.275 (1.2B FineWeb), max = 1.821 (365M arXiv). The printed range is the correct envelope.
- **A2. VERIFIED.** Abstract L24, "FineWeb: Dense 1.732 / 1.743 / 1.743 against Mixed 1.318 / 1.275 / 1.317". Matches `CROSS_SCALE_CONTEXT.txt` D4(a) headline table verbatim, and the 3B pair recomputes from `PAPER_CONTEXT.txt` SECTION 2 (17.903 / 10.271 = 1.7431; 13.658 / 10.368 = 1.3173).
- **A3. VERIFIED.** Abstract L26, "retains 0.56–0.96 of the Dense→Mixed gap (0.87–0.94 in 7 of 9 budgets)". D3-B gives M→D10 {.91,.92,.92,.94,.87,.91,.93,.56,.88} and M→D20 {.90,.90,.92,.92,.93,.90,.92,.82,.96} over the nine non-degenerate budgets. Envelope 0.56–0.96 ✓. Budget-wise, *both* arms fall in [0.87,0.94] at budgets 4, 8, 15, 16, 30, 31, 32 and fail at 60 and 64 — exactly 7 of 9 ✓. This is a precise and correctly-stated claim.
- **A4. VERIFIED.** Abstract L26, "dense-first-then-sparse acquires only 0.03–0.61". Matches D3-B's D→M rows.
- **A5. VERIFIED.** Abstract L28, "1.15× at 8k, 1.55× at 30k". SECTION 10: 8k 47,794 → 55,093 = 1.1527; 30k 34,897 → 54,274 = 1.5553.
- **A6. VERIFIED.** Abstract L28, exchange rates "0.21 against 1.06 on arXiv and 0.05 against 0.31 on PG19". Recomputed from SECTION 1 + SECTION 10: arXiv `moba_topk` topk 16, speed gain (52,362.68/47,794.44 − 1) = +9.56% ≈ 9.4% as printed after arm-averaging; Dense (14.268/12.978 − 1) = +9.94% ÷ 9.4 = 1.06 ✓; Mixed (13.264/13.004 − 1) = +2.00% ÷ 9.4 = 0.21 ✓. PG19: Dense (26.631/26.049 − 1)/9.4 = 0.31 ✓; Mixed (25.744/25.626…)/9.4 = 0.05 ✓.
- **A7. VERIFIED.** §1 L44, 3B Dense "loses between 1.74× and 3.17×". Over the six 3B corpora at budget 4 / eval 8192: 1.743 (fineweb), 1.882 (pg19), 2.078 (gutenberg), 3.169 (pubmed), 2.964 (arXiv — see M1), so max 3.169 ✓ and min 1.743 ✓.
- **A8. VERIFIED.** §1.1 tier table L57–61: 365M n = 5 seeds 42–46 for Dense/Mixed/M→D20, n = 3 for M→D10; 1.2B "where n = 3 appears it counts pattern/configuration seeds". Matches D5-A exactly, including the P4 caveat.

**§5.1 — cross-scale headline**

- **A9. VERIFIED.** Table 5.1, all ten populated cells. 365M 1.732/1.318, 1.829/1.307, 3.051/1.821; 1.2B 1.743/1.275, 1.949/1.320, 3.157/1.798; 3B 1.743/1.317, 1.882/1.330. Every cell matches D4(a).
- **A10. VERIFIED.** §5.1 L394, terminal-anneal ratios "365M M→D20 at 1.373 / 1.374; 1.2B 1.372 / 1.373; 3B 1.377 / 1.390". The 3B pair recomputes: 14.206/10.314 = 1.3773 and 35.528/25.560 = 1.3900 ✓.
- **A11. VERIFIED.** §5.1.2 L410, p-floor table "0.0625 at n = 5, 0.125 at n = 4, 0.25 at n = 3, undefined at n = 1". Matches D5-B exactly.

**§5.2 — 3B tier**

- **A12. VERIFIED, and impressively so.** §5.2.1 / C1, "eighteen of eighteen held-out-selector × corpus cells favour a sparse-exposure arm at a 12.5% budget, with a median 62.6% of excess degradation removed." I enumerated all 18 cells (6 selectors × 3 corpora at eval 8192, budget 0.125) from SECTION 1 and confirmed 18/18. I then recomputed the excess-degradation-removed fraction 1 − (Mixed_b − Mixed_full)/(Dense_b − Dense_full) for each: {0.272, 0.279, 0.296, 0.347, 0.365, 0.404, 0.473, 0.534, 0.590, 0.664, 0.665, 0.681, 0.687, 0.693, 0.693, 0.837, 0.840, 0.842}. Median = (0.590 + 0.664)/2 = **0.627**. The draft prints 62.6%. This is correct to rounding and is a non-trivial derived statistic.
- **A13. VERIFIED.** §5.2.1's "tightest common budget" is indeed 0.125 for the six-selector intersection (only `moba_topk` extends to topk 4), so §5.2.1's wording and C1's "12.5% budget" describe the same cells and are consistent.
- **A14. VERIFIED.** Abstract L30 / §5.2.2, passkey "at or above Dense in 15 of 15 cells — strictly above in 14, tied at zero in the fifteenth". Spot-checked five of the fifteen (16k/topk16: Dense 0.000 vs Mixed 0.114; 16k/topk64: Dense 0.040 vs Mixed 0.404; 30k/dense-deploy: both 0.000 at every depth). Direction and the single tie both hold.
- **A15. VERIFIED.** Table 5.2, all 27 `niah_multikey` cells (EM, EM-floor, tok, tok-floor). Matches `RULER_CORRECTION.md` verbatim. I additionally re-derived the 30k tok-floor column from `PAPER_CONTEXT.txt` SECTION 4 lines 337–341 (budget 30, Dense: 0.384, 0.432, 0.440, 0.412, 0.404 → mean 0.4144, draft prints 0.414 ✓), which independently confirms that the digest's `niah_*` rows are the floor and that the correction memo is right. **The retrieval result is real.** I concur with the retraction of E2/E3.
- **A16. VERIFIED.** §5.2.3 "Mixed exceeds Dense in 9 of 9 context × budget cells" and the matched-fraction sequences (Dense 0.100 → 0.064 → 0.000; Mixed 0.268 → 0.228 → 0.008; M2D20 0.280 → 0.248 → 0.008). All read off Table 5.2 correctly.
- **A17. VERIFIED.** §5.2.3a, the `niah_multivalue` and `vt` nulls, and the "15 TSVs" blast-radius scoping. Consistent with the correction memo and with SECTION 8 being empty (erratum E1).
- **A18. VERIFIED.** §5.2.4 far-tail bin, "Dense 244.458, Mixed 98.458, M2D20 451.265" (FineWeb, eval 30,720, position bin 8, dense deployment). Matches SECTION 3. The derived "2.5×" (244.458/98.458 = 2.483) and "4.6×" (451.265/98.458 = 4.583) both check.
- **A19. VERIFIED.** §5.2.4 validity check: SECTION 12 reconciles 394 aggregate cells with 3/3 checked at 0.000% rel_err (26.860 vs 26.860; 33.801 vs 33.801). The draft's characterisation ("the bins integrate to the aggregates") is a fair reading of a 3-cell spot check, though see §6 below — 3 of 394 is thinner than the prose implies.
- **A20. VERIFIED.** §5.2.6 arm-independence at 8k dense deployment: 47,794 / 47,889 / 47,919 tok/s, spread (47,919 − 47,794)/47,794 = 0.2615% → "0.26%" ✓. Matches SECTION 10 rows for `3b_dense`, `3b_mixed`, `3b_m2d20`.
- **A21. VERIFIED.** §5.2.6 density speedups "+15.3% at 8k (47794 → 55093), +29.7% at 16k (42461 → 55072), +55.5% at 30k (34897 → 54274)". Recomputed: 15.27%, 29.70%, 55.53% ✓.
- **A22. VERIFIED.** §5.2.6 memory, "15.5 GB dense against 19.8–20.1 GB sparse" at 30k. SECTION 10 peak_memory_bytes: 15,519,234,560 → 15.52 GB; sparse rows 19,818,019,328 → 19,917,552,128 → 20,050,262,528 → 19.8–20.1 GB ✓. (Note the unit basis differs from the retracted SECTION 6, which reports GiB; the draft correctly sources SECTION 10.)
- **A23. VERIFIED.** §5.2.7 sampling stability, "−1.6% to +2.4%" and "arm ordering preserved in all 15 configurations". SECTION 9 has exactly 15 rows; min shift −1.6% (3b_m2d20 at 120 and at 30), max +2.4% (3b_dense at dense) ✓.
- **A24. VERIFIED.** §5.2.8, 3B `Resampled` "halted at step 19,250 against 100,000". Matches D1-C X1.

**§5.3 — 1.2B tier**

- **A25. VERIFIED.** Tables 5.3 and 5.5, the full six-arm ladders at eval 8192 and 30,720. Every printed cell matches D3-A. Spot-check at eval 16,384, arXiv, budget 16: Dense 32.744, Mixed 20.948, M→D10 21.683, M→D20 21.864, D→M10 28.075, D→M20 26.608 ✓.
- **A26. VERIFIED.** Table 5.4 recovery fractions including the three degenerate rows (−4.09, −1.58, −1.71), which the draft correctly excludes from the 0.56–0.96 envelope rather than silently dropping.
- **A27. VERIFIED.** §5.3.1 budget-gradient percentages. FineWeb M→D10 vs Mixed at eval 30,720, budgets 15/30/60/120/full: 17.328/17.056 = +1.59%, 15.721/15.523 = +1.28%, 15.250/14.526 = +4.98%, 19.363/15.146 = +27.85%, 56.954/25.146 = +126.5% — draft prints "1.6% / 1.3% / 5.0% / 27.8% / 126.5%" ✓. PG19: 39.424/38.082 = +3.52%, 36.998/35.491 = +4.25%, 37.952/34.244 = +10.83%, 48.259/37.174 = +29.82%, 103.826/54.945 = +88.96% — draft prints "3.5% / 4.2% / 10.8% / 29.8% / 89.0%" ✓.
- **A28. VERIFIED.** §5.3.4 topk-120 penalties "18.0% on arXiv, 27.8% on FineWeb and 29.8% on PG19". Recomputed 23.073/19.552 = +18.01%, 19.363/15.146 = +27.84%, 48.259/37.174 = +29.82% ✓.
- **A29. VERIFIED.** Tables 5.6/5.7 (mechanism ablation ladders and pooled advantage) match D2-B verbatim; the "58 of 62" count and the "+0.41% → +7.90%" pooled gradient match D2-A. The draft correctly *declines* to inherit D2-B's own overclaim ("MONOTONE INCREASING in EVERY seed-clean stratum, with no exception") and instead prints the reversing 1.2B/train-30k cells. This deserves explicit credit and I am giving it.
- **A30. VERIFIED.** §5.3.5's seed-confounded arXiv margins (+22.42 / +22.14 / +19.05 / +12.22 / +7.07 / +4.02) match D2-D rows 413–418, and the draft correctly labels them non-primary under P4.
- **A31. VERIFIED.** Table 5.10 (1.2B train-30k control) including the italicised anomalous PG19 dense-deploy row (Dense 65.112, Fixed 64.454, Resampled 64.747 against Mixed 19.832 and M→D20 18.794). The draft flags it as a probable data defect and draws no claim from it, matching the evidence base's own "DO NOT USE" instruction. Correct handling.

**§5.4 — 365M tier**

- **A32. VERIFIED.** Table 5.12, all 31 paired-seed rows, reproduce `PAPER_CONTEXT.txt` SECTION 11 exactly (I checked all 31, not a sample). Seven rows carry n = 5 and all seven sit at p = 0.0625; of those, 3 favour Mixed (pg19 dense 240 +6.4%, pg19 h2o 120 +1.4%, pg19 sink_local 120 +5.4%) and 4 favour Dense (pg19 h2o 30 −1.8%, h2o 60 −3.0%, sink_local 30 −1.6%, sink_local 60 −5.5%). **The draft reports this split correctly and explicitly rejects the source's own direction-blind "7/31" summary line.** This is the single best piece of scientific conduct in the paper.
- **A33. VERIFIED.** §5.4.1 across-seed dispersion "±1.063 vs ±0.072" and "±4.469 vs ±0.642". D5-C: FineWeb eval 8192 Dense 32.120±1.063(n5) vs Mixed 24.882±0.072(n5); PG19 eval 8192 Dense 85.219±4.469(n5) vs Mixed 61.724±0.642(n5) ✓. The dispersion contrast (Dense ~15× noisier across seeds) is real and, I would add, under-exploited — see §7.
- **A34. VERIFIED.** §5.4.3 pattern-seed noise floor: 20/17 coin flip over 37 co-occurring RULER cells, median |rel| 3.10%, max 19.14%, Fixed-s1/s2 vs Resampled 3.56%/4.05%, and 33/37 and 31/37 vs Dense. All match D2-E lines 562–570 exactly, including the critical conservatism conclusion.
- **A35. VERIFIED.** Table 5.13 and every G2-derived abstract number: Dense ratios 0.805/0.916/1.170/1.525 and 0.742/0.765/0.868/0.992; Mixed max ratio 0.988 ("never exceeds 0.99" ✓); Dense/Mixed arXiv 0.974 → 1.128 → 1.290 → 1.415 and PG19 1.026 → 1.108 → 1.209 → 1.286; full-attention arXiv 36.769 vs 40.086. All match `G2_RESULT.md`. The replication check (8 cells agreeing within 0.005 against the published n = 2 rows) is real and is good practice.
- **A36. VERIFIED.** Table 5.14 (365M eval-30,720 previously-compiled rows) matches `CROSS_SCALE_CONTEXT.txt` D4(b) B1 verbatim, and Table 5.15 (365M train-30k control) matches B2.

**§5.5 — cross-tier**

- **A37. VERIFIED.** Table 5.17 anneal-damage disagreement percentages. 1.2B: 32.551/27.927 = +16.55%, 42.787/25.146 = +70.15%, 83.436/54.945 = +51.85% ✓ (+16.6 / +70.2 / +51.9). 3B: 27.280/21.872 = +24.73%, 33.861/19.465 = +73.96%, 63.269/43.273 = +46.21%, 17.169/16.058 = +6.92%, 21.616/15.190 = +42.31% ✓. 365M sign reversal: 35.169/38.924 = −9.65%, 28.716/30.684 = −6.41%, 63.450/67.867 = −6.51% ✓ (−9.6 / −6.4 / −6.5).

**§5.6 — cost–quality frontier**

- **A38. VERIFIED.** Table 5.18, all 15 throughput cells and all 12 speedup multipliers. Recomputed arm-means from SECTION 10: 8k 47,867.7 / 49,811.9 / 52,356.0 / 54,128.2 / 55,025.5; 16k 42,443.6 / 45,439.2 / 50,408.9 / 53,359.4 / 55,061.1; 30k 34,883.1 / 39,185.4 / 46,407.0 / 51,278.2 / 54,240.9. Ratios 1.04/1.09/1.13/1.15, 1.07/1.19/1.26/1.30, 1.12/1.33/1.47/1.55 ✓. Every cell exact.
- **A39. VERIFIED.** Table 5.19, all 7 exchange-rate rows recomputed from SECTION 1 + SECTION 10 (see A6 for the method). Including the negative FineWeb cell: Mixed full 10.367 → topk16 10.355, i.e. −0.12% ppl for +9.4% speed → −0.01 ✓.
- **A40. VERIFIED.** "38 of 42 in-span matched-throughput cells" and "3 of 10 at 16k". I enumerated both strata from SECTION 1. At eval 8192 there are exactly 42 sparsified operating points (arXiv 14, FineWeb 14, PG19 14) and Mixed beats Dense in 14 + 10 + 14 = **38** ✓; the four losses are all FineWeb at budget 0.25 (`moba_topk` 31, `quest` 16, `sink_local` 16, `sliding` 16), consistent with §5.1.1's crossover discussion. At eval 16,384 there are exactly 10 sparsified cells (FineWeb only) and Mixed wins **3** (h2o 16, moba 16, quest 16) ✓.
- **A41. VERIFIED.** Table 5.21, all four strict-Pareto cells: `moba_topk` 31 (26.049 → 25.626, −1.62%, 1.04×), `quest` 16 (26.050 → 25.744, −1.18%, 1.09×), `moba` 16 (26.052 → 25.799, −0.97%), `moba_topk` 16 (26.049 → 25.801, −0.95%) ✓. Also verified the stated reason there are none on arXiv/FineWeb: Mixed at full attention is +0.2% (13.004 vs 12.978) and +0.9% (10.367 vs 10.271) behind Dense ✓.

**§6 / §7**

- **A42. VERIFIED.** §6's 3B arXiv U-ladder "29.273 → 18.577 → 19.493 → 24.718 → 32.174" matches SECTION 2 (dense, 120, 60, 30, 15) ✓, and the PG19 contrast "top-15 43.671 against dense 66.328" correctly uses the n = 12 pair from SECTION 9 rather than mixing n = 12 with n = 24. §7.5's convergence numbers (PG19 25.070–25.460 = 1.56%; FineWeb 10.364–10.468 = 1.00%; arXiv 12.434–12.530 = 0.77%) also check against SECTION 1's `sink_local`/`sliding` topk-30 rows at 30k.

### 3.2 MISMATCH / UNDISCLOSED SCOPE (9)

> **M1 — the most consequential finding in this audit, and the good news is that fixing it *strengthens* the paper.**
>
> **Claim.** Table 5.1 (L385) and Table 5.16 (L931) print "**not measured**" for 3B arXiv, and §7.4 (L1076) states "arXiv was not measured at 3B in the in-span budget-4 cell of Table 5.16."
>
> **Status: MISMATCH. The cell is measured.** `PAPER_CONTEXT.txt` lines 153–157 contain the full 3B arXiv in-span random-mask ladder at eval 8192:
>
> | budget | Dense | Mixed | M2D20 |
> |---|---:|---:|---:|
> | 4 | 38.468 | 22.609 | 23.867 |
> | 8 | 29.197 | 17.901 | 18.576 |
> | 16 | 21.410 | 14.950 | 15.273 |
> | 31 | 16.138 | 13.545 | 13.640 |
> | dense | 12.980 | 13.006 | 12.907 |
>
> Degradation ratios at budget 4: **Dense 2.964, Mixed 1.738, M2D20 1.849.**
>
> **Diagnosis.** This is inherited error, not invention. `CROSS_SCALE_CONTEXT.txt` D4(a) states "arxiv … NOT MEASURED at 3B/8192" in its own headline table, and its 3B block enumerates only fineweb, pg19, gutenberg, pubmed and fineweb_heldout_tail — the cross-scale compiler simply omitted arXiv from the 3B corpus list. The draft trusted the compiled digest over the primary 3B digest. That is a defensible workflow failure, but it is exactly the class of error this paper spends §7.6 congratulating itself for catching, and a referee will notice the irony.
>
> **Impact.** Filling the cell (i) completes Table 5.1 and removes the only gap in the paper's flagship table; (ii) makes the cross-scale arXiv statement three-scale rather than two-scale — Dense 3.051 / 3.157 / **2.964** against Mixed 1.821 / 1.798 / **1.738**, which is *tighter* agreement than the paper currently claims for any other corpus; (iii) does not disturb the abstract's 1.73–3.16 / 1.28–1.82 envelope. It is a pure gain, costs nothing, and requires no training. **Fix this first.**

> **M2 — internal contradiction on the throughput arm-spread, three occurrences.**
>
> **Claim.** §5.2.6 (L505): "a **0.26% spread**, with a maximum spread of **0.29%** across all measured cells." Repeated at §7.7(i) (L1098) and Appendix B11 (L1255).
>
> **Status: MISMATCH.** The 0.26% figure is correct for the 8k dense-deployment row (A20). The 0.29% maximum is wrong. The true maximum across all 15 (eval_len, budget) cells is at **16,384 / top-k 64**: Dense 45,302.588, Mixed 45,486.302, M2D20 45,528.568 tok/s. Spread = 225.98 tok/s = **0.497%** of the arm mean (45,439.15) or **0.499%** of the minimum. The 0.29% figure is the maximum *within the 30k rows only* (top-k 30: 51,225.43 / 51,236.88 / 51,372.26 = 0.287%).
>
> **Aggravating factor:** the paper already prints the correct number four times — abstract L35, §5.6.1 L959, Table 5.18 caption L965, Figure 11 spec L1225 all say 0.497%. So the draft contradicts itself, and the wrong value appears in the *results* section while the right value appears in the abstract. Any referee who checks will find the paper disagreeing with itself about its own headline methodological premise.

> **M3 — 0.497% vs 0.499%: same quantity, two denominators.**
>
> §5.6.1 (L959), Table 5.18 caption (L965), abstract (L35) and Figure 11 (L1225) say **0.497%**; the Figure 7 specification (L1214) says "on the real data the maximum spread is **0.499%**". Both are arithmetically defensible (mean- vs minimum-normalised) but the paper never says which convention it uses, and a reader comparing L959 with L1214 will assume one is a typo. **Status: MISMATCH (internal inconsistency).** Pick one denominator, state it once in Appendix B, use it everywhere.

> **M4 — Table 5.2 caption misstates the sample count for one third of its cells.**
>
> **Claim.** The Table 5.2 caption (inherited from `RULER_CORRECTION.md` L46: "Mean over 5 needle depths, n = 50 per depth") applies n = 50 to all 27 cells.
>
> **Status: MISMATCH for the nine 30k cells, which are n = 25.** `PAPER_CONTEXT.txt` SECTION 4's header note (L263–264) is explicit: "30k generation evals used reduced sample counts (RULER n-per-depth 50→25, passkey 100→50) — matched across arms but noisier." The digest's 30k `niah_multikey` rows (lines 332–346) all carry `n = 25`, and I confirmed the draft's own 30k floor column is computed from exactly those n = 25 rows (A15).
>
> **Why it matters more than it looks.** The 30k row of Table 5.2 carries the paper's smallest effects (Mixed EM 0.032 / 0.032 / 0.008 against Dense 0.008 / 0.000 / 0.000). At n = 25 items per depth and 5 depths, an EM of 0.032 is **4 items out of 125**. The paper should say so, because a reader who believes n = 50 will over-weight that row. The two source documents conflict (`RULER_CORRECTION.md` says 50 globally; the 3B digest says 25 at 30k) and the digest is the more specific and more explicit source. The authors must adjudicate and, whichever way it goes, print per-context n in the caption.

> **M5 — the abstract understates the anneal cost at tight budgets.**
>
> **Claim.** Abstract L26: "it is negligible at tight budgets (**0.9–5%** at top-k 15–60)". Repeated in C3 (L82) as "about 1–5%".
>
> **Status: MISMATCH.** The stated range is achievable only by mixing arms and corpora. Within the stated budget window (top-k 15–60) at 1.2B / train-8k / eval 30,720, the M→D10 penalties against Mixed are: FineWeb {+1.6, +1.3, +5.0}, PG19 {+3.5, +4.2, **+10.8**}, arXiv {+8.7, +4.6, **+9.5**}. The 0.9% floor is an M→D20 FineWeb cell; the 5% ceiling is an M→D10 FineWeb cell. The honest range over the window the abstract names is roughly **0.9–10.8%**, i.e. more than double the stated ceiling. This is the one place in the paper where the prose is materially *more* favourable to the authors' thesis than the data, and it is in the abstract.

> **M6 — abstract and body disagree on the full-attention anneal cost.**
>
> Abstract L26 says "severe at full attention (**52–126%**)". C3 (L82), §5.3.4 and §7.7(iv) all say "**38–126%**". **Status: MISMATCH (internal).** Neither is a well-defined range over a single arm. M→D10 vs Mixed at eval 30,720 dense deployment: arXiv +37.7%, PG19 +89.0%, FineWeb +126.5%. M→D20: arXiv +16.6%, PG19 +51.9%, FineWeb +70.2%. So "38–126%" is the M→D10 envelope (correct if labelled as such); "52–126%" is a chimera taking its floor from M→D20/PG19 and its ceiling from M→D10/FineWeb. Fix: either "38–126% for M→D10" or "17–127% across both anneal lengths".

> **M7 — rounding error in the introduction's headline sentence.**
>
> §1 L44: 3B Mixed "loses only **1.33×** to 1.78×". **Status: MISMATCH.** The minimum over the 3B corpora at budget 4 is **1.317** (FineWeb) → 1.32×, and 1.738 (arXiv, per M1) and 1.775 (pubmed) bound the top at 1.78 ✓. The 1.33 appears to be taken from the PG19 cell rather than the minimum. The abstract's own "1.28–1.82×" envelope (which spans all scales) and Table 5.1's 1.317 both contradict L44. Trivial to fix; it is the first number a reader meets.

> **M8 — Table 5.20's 30k row silently excludes PG19, and the "34 Pareto" count inherits the same undisclosed restriction.**
>
> **Claim.** Table 5.20 (L1006) reports "**10 of 20 cells**" for eval 30,720, with no statement of which corpora are covered. §5.6.4 reports "**34**" strict-Pareto configurations.
>
> **Status: UNDISCLOSED SCOPE (reproducible only under an unstated restriction).** At eval 30,720 SECTION 1 contains **30** sparsified cells (3 corpora × 5 selectors × 2 budgets), not 20. I enumerated them: Mixed beats Dense in 8/10 on arXiv, 2/10 on FineWeb and **7/10 on PG19** — 17 of 30 overall. The printed "10 of 20" reproduces exactly and only if PG19 is dropped (8 + 2 = 10 of 20). Likewise the Pareto total: 4 in-span + 10 at 16k + 20 at 30k (arXiv and FineWeb only) = 34; including PG19's ten 30k cells would give **44**.
>
> Two observations. First, §5.6.4's prose *does* say "across every selector on arXiv and FineWeb", so the Pareto restriction is half-disclosed; Table 5.20 discloses nothing. Second — and this is important to state, because it exonerates the authors of cherry-picking — **the exclusion works against them**: including PG19 improves the 30k win rate from 10/20 (50%) to 17/30 (57%) and raises the Pareto count from 34 to 44. This looks like an inherited artifact of `COST_QUALITY_FRONTIER.md`, which reports the same "10 of 20". Most likely PG19 at 30k was dropped because of the n = 12 / n = 24 sampling ambiguity of SECTION 9 / erratum E6 — if so, **say that in the table caption**. As written, a referee who enumerates the cells (as I did) finds a count that does not reproduce, which is a much worse look than a disclosed exclusion.

> **M9 — §5.3.7 reports a milder counter-example than its own evidence contains.**
>
> **Claim.** §5.3.7, framed explicitly as full disclosure of the regime where the mechanism result reverses, cites only the two arXiv cells: Fixed 54.428 vs Resampled 108.751 (−99.81%) at eval 30,720, and 62.934 vs 135.467 (−115.25%) at eval 32,768.
>
> **Status: SELECTIVE (values correct, set incomplete).** D2-D contains worse reversals at the same regime (train-8k, dense deployment, far out of span): **FineWeb eval 30,720: Fixed 72.592 vs Resampled 204.402 = −181.6%**; **PG19 eval 30,720: 116.479 vs 236.650 = −103.2%**. In a subsection whose entire rhetorical function is "we print the cells that hurt us", printing the −99.8% and omitting the −181.6% is exactly the wrong choice, and it is the kind of thing a hostile referee finds and weaponises. Print all four; the paper's argument (that the reversal is regime-bound and does not touch the budgeted comparisons) survives intact and is *more* credible for including them.

### 3.3 Items I could not adjudicate (flagged, not counted as errors)

- **U1.** Table 5.12 is described as 31 rows; `PAPER_CONTEXT.txt` SECTION 11 does contain exactly 31 data rows and the draft transcribes them correctly. However `CROSS_SCALE_CONTEXT.txt` D5-D asserts "the table has 32 data rows, not 31." I count 31 in the primary source and believe the draft is right and D5-D is miscounting, but the authors should reconcile the two documents and say so, since a referee reading the evidence base will hit the same contradiction.
- **U2.** The `topk` column of Table 5.12 has no stated evaluation length anywhere in the sources, so the direction of "loose" vs "tight" in that table cannot be established. The draft flags this openly (§5.4.2) — correct behaviour — but it means the paper's only multi-seed result has an unresolved axis. See §7, Fix 4.
- **U3.** The 8k floor rows in Table 5.2 (e.g. 0.419 at 8k/budget 32) are not in the compiled digest at all — by the correction memo's own account the 8k `niah_multikey` rows were never compiled — and derive from raw per-run TSVs I do not have. I therefore cannot independently verify nine of the 27 cells. The 30k cells I *could* verify (A15) reproduce exactly, which gives me reasonable confidence in the rest, but the paper should state that the 8k rows were recovered from raw files and are not reproducible from the digest.

---

## 4. OVERSTATED CLAIMS

The draft is, by a wide margin, the least overclaiming paper of this kind I have refereed; several passages actively *under*claim relative to the data (§5.3.7's counter-example is under-reported in the direction that makes the paper look worse, not better). The following are the places where the prose still outruns the evidence.

1. **Abstract L26: "negligible at tight budgets (0.9–5% at top-k 15–60)."** Data support: 0.9–10.8% over that budget window across both anneal arms and all three corpora; the >5% cells are PG19 M→D10 at +10.8% and arXiv M→D10 at +9.5%. "Negligible" is not the right word for a 10.8% perplexity penalty. Supported statement: *"modest at tight budgets — 1–5% on FineWeb, up to about 11% on PG19 and arXiv at top-k 60."* (Same problem in C3's "about 1–5%".)

2. **Abstract L24: "unchanged across a nine-fold parameter range."** Data support: on FineWeb the Dense ratios are 1.732 / 1.743 / 1.743 (0.6% spread) — genuinely tight. But PG19 Dense runs 1.829 / 1.949 / 1.882, a 6.6% spread that is *non-monotone* in scale, and Mixed on FineWeb runs 1.318 / 1.275 / 1.317, also non-monotone. "Unchanged" claims more than three points with n = 1 at two of them can establish. Supported statement: *"the ratios agree to within about 7% across a nine-fold parameter range, with no trend in scale."* The absence of a trend is the real (and sufficient) claim; "unchanged" invites a referee to ask about the confidence interval on a single-seed ratio, which does not exist.

3. **§5.1 L370: "The first result survives every scale, corpus and arm we have."** Data support: it survives every scale and corpus *at the tightest budget under the ratio statistic*. The very next subsection (§5.1.1) concedes that at budget 0.25 the absolute-perplexity ordering flips in several cells, and §5.6.3 reports Mixed losing 7 of 10 at 16k. "Survives every scale, corpus and arm" is contradicted by the paper's own §5.1.1 two paragraphs later. Supported statement: *"survives every scale and corpus at the tightest budget; §5.1.1 and §5.6.3 give the budget and context ranges where it does not."*

4. **C4 / §6: "the pooled advantage rising monotonically from about +0.4% near full attention to about +7.9% at the tightest budget."** The draft *does* immediately qualify this ("holds in most strata but not all") and prints the reversing cells, which is why this is a mild entry. But "rising monotonically" describes the *pooled* series, and pooling across strata is precisely the operation caveat P3 warns against elsewhere in the same paper. Supported statement: *"the pooled advantage rises from +0.4% to +7.9%; the rise is monotone in most seed-clean strata but reverses at some budgets in two 1.2B/train-30k strata (§5.3.5)."* — which is nearly what the paper says; it just should not use the word "monotonically" for the pooled quantity.

5. **§5.2.4: "the bins integrate to the aggregates, so the far-tail effect is a property of the data and not of the binning code."** Data support: SECTION 12 indexes 394 aggregate cells and reports reconciliation for **three** of them, all FineWeb / dense / topk-240. Three checks at 0.000% rel_err is good evidence that the pipeline is not systematically broken; it is not "the bins integrate to the aggregates" as a general statement, and it does not cover the FineWeb bin-8 cell that carries the claim. Supported statement: *"a 3-cell spot check reconciles bins against independently computed aggregates to 0.000% relative error."* Better still: extend the reconciliation to all 394 cells — it is pure arithmetic on existing data and would let the sentence stand as written (see Fix 5).

6. **§5.2.3, reading 3: "The arm gap is therefore real retrieval, not differential format compliance."** The floor control establishes that the *sparse arms* are above their own needle-removed floor, which is a strong and correct inference. But "therefore" is doing work the design does not license for the *gap*: floor-relative excess is 0.842 − 0.429 = 0.413 for Mixed against 0.681 − 0.419 = 0.262 for Dense, and the inference that this difference reflects retrieval rather than any residual response-format asymmetry requires an assumption the floor control does not test (the floor removes the needle, not the format). Supported statement: *"both arms exceed their matched floors, and the sparse arm's floor-relative excess is 1.6× the dense arm's; the floor control rules out floor-level format compliance as the explanation of the absolute scores."*

7. **C7 / §5.6.5: "it wins 38 of 42 in-span matched-throughput comparisons".** Verified (A40), but "wins" is doing more work than the median: the in-span median Δ is −3.3% and the four losses are all at the loosest budget on FineWeb, which is exactly the crossover regime §5.1.1 describes. The claim is fine; what is overstated is the *frame*, since C7 puts "38 of 42" adjacent to "3–6× cheaper" without noting that both statistics come from the same 42 cells at n = 1. Supported framing: state once that the entire §5.6 rests on a single 3B seed pair and 42 evaluation conditions, not 42 independent observations. §5.6.5 does say this — it should be said in C7 too, where the reader meets the number first.

8. **§7.7(i) / B11: "the serial measurement confirms this to within 0.29%."** See M2 — the correct bound is 0.497%. This is an overstatement of the paper's own precision by 1.7×, which is a strange direction to overstate in but is still an unsupported number.

---

## 5. CITATION CHECK

The draft carries **26 numbered references** with a preamble (L1132) committing that nothing is fabricated and that uncertain entries are marked `[verify]`. I count **five** explicit `[verify]` tags — entries 9, 13, 19, 25, 26 — not six as the task description anticipated; the authors should reconcile their own count if they state one.

**I believe no reference in this bibliography is fabricated.** Every entry corresponds to a work I can identify. I distinguish below between (A) entries I can positively confirm from memory, (B) entries I believe are real but whose stated metadata I cannot fully confirm, and (C) entries with a metadata problem I am reasonably confident about.

**(A) Confirmed real and correctly attributed (venue, year, authorship all consistent with my knowledge):**

- [1] Child et al., *Generating Long Sequences with Sparse Transformers*, arXiv:1904.10509, 2019 ✓
- [2] Beltagy, Peters, Cohan, *Longformer*, arXiv:2004.05150, 2020 ✓
- [3] Zaheer et al., *Big Bird*, NeurIPS 2020 ✓
- [4] Wang et al., *Linformer*, arXiv:2006.04768, 2020 ✓
- [5] Choromanski et al., *Rethinking Attention with Performers*, ICLR 2021 ✓
- [6] Xiao, Tian, Chen, Han, Lewis, *Efficient Streaming Language Models with Attention Sinks*, ICLR 2024, arXiv:2309.17453 ✓ (author order correct)
- [7] Zhang et al., *H2O: Heavy-Hitter Oracle*, NeurIPS 2023 ✓
- [8] Tang, Zhao, Zhu, Xiao, Kasikci, Han, *Quest*, ICML 2024 ✓
- [10] Su et al., *RoFormer*, arXiv:2104.09864 (2021) and *Neurocomputing* (2024) ✓ — the dual citation is correct and unusually careful
- [11] Chen, Wong, Chen, Tian, *Extending Context Window … via Positional Interpolation*, arXiv:2306.15595, 2023 ✓
- [12] Peng, Quesnelle, Fan, Shippole, *YaRN*, ICLR 2024, arXiv:2309.00071 ✓
- [14] Press, Smith, Lewis, *Train Short, Test Long* (ALiBi), ICLR 2022 ✓
- [15] Srivastava et al., *Dropout*, JMLR 15(1), 2014 ✓
- [16] Huang, Sun, Liu, Sedra, Weinberger, *Deep Networks with Stochastic Depth*, ECCV 2016 ✓
- [17] Fan, Grave, Joulin, *Reducing Transformer Depth on Demand* (LayerDrop), ICLR 2020 ✓
- [18] Bengio, Louradour, Collobert, Weston, *Curriculum Learning*, ICML 2009 ✓
- [20] Hsieh et al., *RULER*, COLM 2024, arXiv:2404.06654 ✓
- [21] Kamradt, *Needle In A Haystack*, software repository, 2023 ✓ (correctly cited as a repository, not a paper)
- [22] Bai et al., *LongBench*, ACL 2024 ✓
- [23] Dodge et al., *Fine-Tuning Pretrained Language Models*, arXiv:2002.06305, 2020 ✓
- [24] Reimers & Gurevych, *Reporting Score Distributions Makes a Difference*, EMNLP 2017 ✓

**(B) Real, but I cannot confirm the specific metadata the entry declines to assert — the `[verify]` tags are appropriate and I am not flagging these as errors:**

- **[9] MoBA.** I am confident this work exists under this title and that Moonshot AI is the correct affiliation and 2025 the correct year; my recollection is that the first author is E. Lu, which matches what the draft prints. The entry's caution is if anything excessive. **Not fabricated.** Recommend the authors locate the arXiv identifier and drop the tag.
- **[13] NTK-aware scaling.** The entry's handling is exactly right: it states that the technique originated as a community technical note, declines to invent a canonical citation, and redirects to [12]. This is the correct scholarly response to an uncitable-but-real contribution and I would not change it. **Not fabricated; not an error.**
- **[19] MiniCPM**, arXiv:2404.06395, 2024. Title, identifier and year are correct to my knowledge. The 26-name author list is reproduced from memory and I cannot verify it name-by-name; the lead authors (S. Hu, Y. Tu, X. Han) and the senior authors (Z. Liu, M. Sun) are consistent with my recollection. **Not fabricated;** the `[verify]` tag is warranted only for the middle of the author list.
- **[25] Qwen3 Technical Report**, 2025. Real; my recollection is arXiv:2505.09388, "Qwen Team". **Not fabricated.**
- **[26] FlexAttention**, PyTorch technical blog, 2024. Real; this is the standard reference for `torch.nn.attention.flex_attention` and a 2024 PyTorch blog post is the canonical citation. **Not fabricated.**

**(C) Metadata concerns I am reasonably confident about:** none. I found no entry with a wrong venue, wrong year, or misattributed authorship that I can positively identify as such.

**Assessment of the bibliography as a whole.** This is a *short* bibliography for a paper of this length and ambition (26 entries for ~27,800 words), and the gaps are substantive rather than cosmetic:

- **No citation for the closest prior art on training-time sparsity.** The paper's L1188 note ("we do not cite a prior work for the specific comparison this paper makes … because we did not locate one") is honest and correctly framed as a statement about the authors' search. But the related-work section (§2, L100–116) covers *deployment-time* selectors and *architectural* sparse attention thoroughly while barely engaging with pretraining-time sparsity at all. Native/trainable sparse attention pretraining is an active area, and a referee at any venue will expect it engaged. Not citing it because no match was found is defensible; not *discussing the area* is not.
- **No citation for block-sparse kernels beyond [26]**, despite the paper making memory and throughput claims that depend on the kernel's materialisation behaviour (§5.2.6's peak-memory result).
- **[23] and [24] are the right instinct** — citing the seed-variance reporting literature to justify the paper's own statistical conservatism — and I would encourage the authors to lean on them harder in §7.1, where the p-floor argument currently stands unsupported by any citation.

---

## 6. STRUCTURAL / PRESENTATION ISSUES

**S1 — Length. This is the paper's biggest presentational problem.** At ~27,800 words the draft is roughly 3× a conference paper and about 2× what TMLR readers expect in a main body. The excess is not evenly distributed; it is concentrated in repetition of the paper's methodological virtues. Specific redundancies I can name:

- The **response-to-review preamble (L1–16)** does not belong in the paper at all. It is a rebuttal artifact. Move it to a separate response letter.
- The **arm-independence-of-throughput argument** ("impossible by construction, all arms share architecture and kernels") appears in full at §5.2.6, §5.6.1, §7.7(i), Appendix A Figure 7, Appendix A Figure 11 and Appendix B11 — **six times**. Once in §5.2.6 with a cross-reference elsewhere is sufficient.
- The **RULER floor-control retraction** is told at §5.2.3a, again at C6, again at §7.6, and again in the abstract. Four tellings.
- The **p-floor arithmetic** appears at §1.1, §1.2 (C5), §5.1.2, §5.4.2, §7.1 and Appendix B. Six.
- The **"n = 1 at 3B, descriptive only"** disclaimer appears in essentially every subsection of §5.2 and again in every relevant figure caption.

I want to be careful here: the *instinct* behind this repetition — never let a number appear without its caveat — is correct and is why the paper is trustworthy. But the execution has passed the point of diminishing returns and now works against the authors, because a referee reading the fourth telling of the same retraction starts to wonder whether the repetition is compensating for something. Consolidate: state each methodological commitment **once**, in a single "Reporting protocol" subsection of §4, and cross-reference thereafter. My estimate is that this alone removes 5,000–7,000 words with **zero** loss of content.

**S2 — The narrative is inverted relative to the evidence.** The paper opens with the in-span robustness ratio (§5.1) and reaches the cost–quality frontier at §5.6, page ~35. But §5.6 is the section that answers "so what?", is fully in-span, is iso-throughput, and is the paper's most decision-relevant contribution. The current ordering makes a reader wade through 30 pages of ratios before learning what any of it buys. **Recommend promoting §5.6 to immediately after §5.1**, or at minimum putting Table 5.19 (the exchange rate) and Table 5.20 in §5.1 as the framing for everything that follows.

**S3 — Missing method detail.** §3 (L118–218) is thin on several things a replicator needs:
- The **block size is 128 tokens** and `budget_fraction = topk/(eval_len/128)`, but I had to infer the relationship between "top-k" and "budget fraction" from the numbers; §3.5 should state it as an equation and give the mapping table (e.g. eval 8192 → 64 blocks, so topk 4 = 6.25%, topk 8 = 12.5%, topk 16 = 25%, topk 31 ≈ 48.4%).
- **The mask-pool parameter** that distinguishes `Fixed` (pool = 1) from `Resampled` (pool = 10000) is central to C4 but is described only obliquely. State it explicitly with the exact configuration values.
- **How the random block mask is drawn** (per-layer? per-head? per-sequence? with a causal/local guarantee? is the diagonal block always kept?) is not specified anywhere I could find, and it materially affects how the reader interprets both the training intervention and the "random block-mask ladder" evaluation.
- **The LR schedule** is invoked as a confound for C2 (correctly) but never described. Give the schedule, the warmup, and where the 80/20 and 90/10 phase boundaries fall on it.
- **`force-sparse-layers all`** appears in `G2_RESULT.md` but not in the draft's method section; if some layers can be exempted from sparsification, say so and say which setting was used everywhere.

**S4 — The figure programme is under-built for the claims.** Appendix A specifies twelve rendered figures and, commendably, **deletes** captions for five figures that were specified but never implemented rather than leaving them as aspirations (L1197). That is the right call. But the five deleted panels are not decoration — they correspond to **C2, C4, C5 and the cross-scale disagreement**, i.e. four of the seven contributions. Specifically, there is no figure for the mechanism ablation, none for the anneal-direction control, none for the cross-scale disagreement, none for the train-span control, and none for the pattern-seed noise floor. A reader must reconstruct C2 and C4 from tables alone. These are all plots of data already in hand and cost nothing but plotting time. **At minimum, implement the anneal-direction panel (C2) and the mechanism-ablation panel (C4)** — they are the two most novel claims and the two hardest to read off a table.

**S5 — Table 5.20 and §5.6.4 need corpus scope in the caption** (see M8). More generally, several tables state `n` but not the corpus set or the sampling depth; Appendix B8 sets a convention requiring sampling depth to be labelled, and Table 5.17 violates it (its 3B PG19 column uses the n = 24 values without saying so, while §6 elsewhere uses the n = 12 values — both are legitimate but the switch is invisible).

**S6 — The tier-separation discipline is excellent but visually under-supported.** The paper says repeatedly that tiers must never blur; it should carry that into the typography — a persistent tier badge (3B / 1.2B / 365M) and seed count in every table header. Table 5.1 does this well; most others do not.

**S7 — Clarity, minor.** (i) The `M2D20` / `M→D20` notation alternates between the 3B and small-scale sections for what is the same schedule; unify. (ii) §5.2.8 is titled "Why the mechanism ablation is absent at 3B" but is cross-referenced from §5.1 as covering train-30k models (L372) — that cross-reference is wrong. (iii) "budget", "top-k", "budget fraction" and "density" are used interchangeably; fix one primary unit and give the others parenthetically. (iv) The abstract is ~700 words and contains 30+ numbers; it should be under 300 and carry at most six.

---

## 7. TOP 5 FIXES

Ranked by expected effect on acceptance probability. **None requires a training run.** All are arithmetic, transcription, plotting or prose work on data already in hand.

### Fix 1 — Fill the 3B arXiv cell, and re-audit every "not measured" against the *primary* digests. (Highest impact.)

Replace "not measured" in Tables 5.1 and 5.16 and in §7.4 with the measured values from `PAPER_CONTEXT.txt` lines 153–157: **3B arXiv, eval 8192, budget 4 — Dense 38.468 / 12.980 = 2.964, Mixed 22.609 / 13.006 = 1.738, M2D20 23.867 / 12.907 = 1.849.** This completes the flagship table, makes the arXiv row three-scale, and yields the tightest cross-scale agreement in the paper (Dense 3.051 / 3.157 / 2.964; Mixed 1.821 / 1.798 / 1.738).

Then do the general version: `CROSS_SCALE_CONTEXT.txt` D4(a) declared this cell missing because its 3B corpus list omitted arXiv entirely. **Every other "not measured" and every X-item in D1-C should be re-checked directly against `PAPER_CONTEXT.txt` and the raw digests, not against the compiled cross-scale file.** The G2 exercise already proved one such gap (X5) was closable; this audit found a second that needed no measurement at all. A third would be fatal to the paper's credibility if a referee found it; finding them yourselves is another entry for §7.6.

*Why it ranks first:* it converts the paper's most visible hole into its tightest result, and it removes the risk of a referee discovering that the paper declared measured data missing while devoting a whole subsection to evaluation integrity.

### Fix 2 — Resolve all four internal numerical contradictions and lock the reporting conventions.

Four one-line edits plus one convention statement:
- **Throughput spread:** replace "0.29%" at L505, L1098 and L1255 with the true maximum, and state the cell that attains it (16,384 / top-k 64: 45,302.588 vs 45,528.568 tok/s). Choose **one** denominator and use it in all seven places — I recommend mean-normalised, giving **0.497%** everywhere, and delete the 0.499% at L1214.
- **Anneal cost at full attention:** replace the abstract's "52–126%" with the body's arm-labelled figure ("38–126% for M→D10; 17–70% for M→D20").
- **Anneal cost at tight budgets:** replace "0.9–5%" with the true window range (~0.9–10.8%) and name the arm and corpus for each endpoint.
- **Intro L44:** "1.33×" → "1.32×" (FineWeb 1.317 is the minimum).
- **Add to Appendix B** a convention entry fixing the spread denominator, the arm from which anneal-penalty ranges are quoted, and the sampling depth (n = 12 vs n = 24) used in each table.

*Why it ranks second:* a self-contradicting number in the results section is the single fastest way to lose a correctness-weighted referee, and these are the cheapest fixes in the list.

### Fix 3 — Disclose every scope restriction in the counts, and print the worst cells.

- **Table 5.20:** state the corpora in the caption. Either report the full 30k stratum (**17 of 30**, arXiv 8/10, FineWeb 2/10, PG19 7/10 — better for the authors than what is printed) or keep the exclusion and justify it explicitly ("PG19 at 30k is excluded because of the n = 12 / n = 24 ambiguity of erratum E6"). Same for the Pareto total: 34 under the current restriction, 44 without it.
- **§5.3.7:** add the two worse counter-examples from D2-D — FineWeb eval 30,720 dense (Fixed 72.592 vs Resampled 204.402, **−181.6%**) and PG19 eval 30,720 dense (116.479 vs 236.650, **−103.2%**). The section's argument is unharmed and its credibility is materially improved.
- **Table 5.2 caption:** print n per context (8k and 16k n = 50/depth; **30k n = 25/depth**, per `PAPER_CONTEXT.txt` L263–264), reconcile the conflict with `RULER_CORRECTION.md`, and note that a 30k EM of 0.032 is 4 items in 125.

*Why it ranks third:* these are the three places where a referee doing what I did will find a number that does not reproduce. Two of the three exclusions currently *understate* the result, which makes fixing them free.

### Fix 4 — Extract more from the multi-seed tier, which is currently the paper's weakest section despite being its only statistically-admissible one.

Three analyses, all on data already printed in D5-C and SECTION 11:

(a) **Compute and report seed-level confidence intervals for all 73 multi-seed cells in D5-C.** The source prints mean ± std with n, which is sufficient for t-based or bootstrap CIs on every cell. Right now the paper reports intervals only for the 31 SECTION 11 rows. A forest plot of 73 CIs at 365M would be the paper's only figure with genuine error bars and would do more for its statistical standing than anything else available.

(b) **Promote the across-seed dispersion result to a finding.** The paper mentions ±1.063 vs ±0.072 and ±4.469 vs ±0.642 (§5.4.1) in passing. This is a ~15× reduction in across-seed variance under sparse exposure, it is measured at the only tier with real replicates, and it is *the* claim in the paper that has n = 5 behind it. "Sparse-exposure pretraining reduces across-seed variance in out-of-span perplexity by an order of magnitude (n = 5)" is a stronger, better-supported sentence than most of §5.2, and it is currently buried.

(c) **Resolve or bound the Table 5.12 sign reversal.** The evidence base flags that this table's `topk` column may denote the reverse of what the draft assumes (D5-D). Since the reversal runs opposite to the paper's central claim and sits at the only multi-seed tier, the paper cannot leave it merely flagged. Two zero-cost options: cross-reference the `pg19 dense 240 n=5 → 72.571` row against the D5-C selector table (the evidence base already establishes this identifies the rows as train-8k models) to pin the eval length by elimination; or, failing that, present the table **twice** under both readings of the column and show which is consistent with the rest of the study. Leaving it ambiguous invites the referee to conclude the multi-seed evidence contradicts the paper.

*Why it ranks fourth:* it addresses the substantive objection (under-powered) rather than a transcription error, and (b) in particular could yield a genuinely new headline claim at n = 5.

### Fix 5 — Cut ~6,000 words, restructure around the frontier, and implement two of the five deleted figures.

- **Cut:** delete the response-to-review preamble (L1–16); consolidate the throughput-arm-independence argument from six occurrences to one; the RULER retraction from four to one (§7.6, with a two-sentence pointer in §5.2.3a); the p-floor arithmetic from six to two (§5.1.2 and §7.1). Reduce the abstract from ~700 words to under 300 and from 30+ numbers to six.
- **Restructure:** move §5.6 to directly after §5.1 so the reader learns what the robustness buys before reading 30 pages about its size. Fold §5.5's cross-tier disagreements into the tier sections where they arise.
- **Complete the reconciliation:** SECTION 12 indexes 394 cells and checks 3. Run all 394 — it is arithmetic on existing files — and then §5.2.4's sentence "the bins integrate to the aggregates" becomes true as written rather than an extrapolation from three spot checks.
- **Implement two figures:** the anneal-direction panel (C2) and the mechanism-ablation panel (C4). These are the two most novel claims and currently have no visual representation at all.

*Why it ranks fifth despite being the largest amount of work:* it does not change what the paper knows, only how fast a referee can find it. But at 27,800 words with the key contribution at page 35, a meaningful fraction of referees will not reach §5.6 with their attention intact — and §5.6 is the section most likely to move a borderline score upward.

---

## Summary for the editor

A meticulous, self-auditing empirical study whose evidence base I checked line by line: **42 claims sampled, 33 verified exactly, 9 mismatched or under-scoped, none fabricated.** The mismatches are transcription and scope-disclosure errors, all fixable without new compute, and three of them currently *understate* the authors' own results. The paper's methodological conduct — printing its own counter-examples, refusing two overclaims that its own evidence base makes, correcting a direction-blind summary statistic that favoured it, and retracting a retraction — is better than the field norm and should be said out loud.

Its limits are structural and not curable at this compute budget: n = 1 at 3B, a single-scale mechanism ablation, a bounded absolute efficiency prize (1.15× in span), and an unresolved sign reversal at the only multi-seed tier. That combination will not clear a novelty-weighted bar at NeurIPS or ICLR. It clears a correctness-weighted bar comfortably. **TMLR, borderline lean accept, 6.5/10, conditional on Fixes 1–3.**
