# Peer Review of *Sparse-First Schedules Retain More Attention-Budget Robustness Than Dense-First Schedules Acquire*

## 1. VERDICT

**Score: 6.0/10 — borderline lean reject** for a strong ML conference.

This is an unusually transparent, data-rich empirical study with a real practical question, a valuable reverse-anneal control, and a compelling in-span robustness result that agrees closely across 365M, 1.2B, and 3B. The new cost–quality analysis materially improves the paper. The paper also handles the corrected RULER result appropriately: I accept `niah_multikey` as real and do **not** rely on retracted errata E2/E3.

The rejection-leaning judgment is driven by four issues. First, the central schedule-order and mechanism claims are single-seed and, for the reverse anneal, single-scale. Second, the manuscript still contains several numerical/provenance errors, including errors in the abstract/frontier and a serious context-label error in the practitioner recommendation. Third, the paper is far too long and internally repetitive for a conference submission. Fourth, crucial training details are unavailable, limiting reproducibility and weakening the “isolated by construction” causal language.

This is not a rejection because p = 0.0625 fails 0.05; the paper correctly explains that 0.0625 is the exact attainable floor at n=5. Nor is n=1 at 3B undisclosed. Rather, the issue is that the novelty-bearing conclusions lean more heavily on n=1 than the strongest replicated result does.

## 2. VENUE FIT

### NeurIPS / ICLR

**Borderline to weak reject.** The work has attractive novelty: training exposure as a deployment-robustness variable; phase-order asymmetry; and a cost–quality exchange rate. However, a novelty/impact-weighted venue will likely focus on:

1. the reverse-anneal result existing only at 1.2B with one training seed per D→M arm;
2. the mechanism ablation relying on one checkpoint per arm in each stratum;
3. missing training configurations and an unresolved paired-table budget semantics issue;
4. the modest absolute in-span speed ceiling (1.15× at 3B/8k); and
5. an overlong manuscript whose main contribution is difficult to identify.

The strongest conference case is the replicated cross-scale in-span robustness result plus the reverse-direction control. The current manuscript dilutes that case among many audits, retractions, caveats, and secondary tables.

### TMLR

**Weak accept after correction; recommended venue.** TMLR explicitly does not impose a significance-of-contribution bar and weights correctness, rigor, transparency, and completeness. Those are this paper’s strengths. Its exhaustive conditioning discussion, explicit seed inventory, reporting of counterexamples, correction of the RULER compilation error, and separation of in-span from out-of-span evidence fit TMLR well. The current numerical errors must still be fixed, but they are fixable using existing data.

**Recommendation: submit to TMLR after a numerical correction and substantial compression.** A conference submission could become competitive, but only if reduced to a much tighter core paper with the audit trail moved to supplementary material.

## 3. NUMERICAL AUDIT

I checked **52 specific numerical claims** across the abstract, every results subsection (§5.1–§5.6), and appendix figure specifications. I treated `RULER_CORRECTION.md` as overriding retracted errata E2/E3, as instructed. Results: **44 VERIFIED, 7 MISMATCH, 1 UNVERIFIABLE/under-specified**.

### Abstract and headline claims

1. **Line 28 / Abstract:** “FineWeb: Dense 1.732 / 1.743 / 1.743 against Mixed 1.318 / 1.275 / 1.317.” **VERIFIED.** `CROSS_SCALE_CONTEXT.txt` D4(a) gives exactly these 365M/1.2B/3B ratios.

2. **Line 30 / Abstract:** M→D recovery “0.56–0.96” and “0.87–0.94 in 7 of 9 budgets”; D→M “0.03–0.61.” **VERIFIED.** D3-B gives these ranges and counts.

3. **Line 30 / Abstract:** anneal cost “negligible at tight budgets (0.9–5% at top-k 15–60).” **MISMATCH.** Table 5.5 / D3-A supports values up to **10.8%** at top-k 60 on PG19 for M→D10, not 5%. Across the cited top-k 15–60 rows the supported range is approximately **0.9–10.8%**.

4. **Line 30 / Abstract:** full-attention anneal cost “52–126%.” **MISMATCH.** Against Mixed at full attention, Table 5.5 supports M→D10 penalties of **37.7% / 126.5% / 89.0%** and M→D20 penalties of **16.6% / 70.2% / 51.9%** on arXiv/FineWeb/PG19. “52–126%” omits smaller but relevant cells without stating a selection rule.

5. **Line 32 / Abstract:** 365M arXiv Dense ratios 1.170 at budget 30 and 1.525 at 15; Mixed maximum below 0.99. **VERIFIED.** Table 5.13 / G2 gives 1.170, 1.525, and Mixed 0.988 at budget 15.

6. **Line 32 / Abstract:** Dense/Mixed arXiv sequence “0.974 → 1.128 → 1.290 → 1.415.” **VERIFIED.** Table 5.13.

7. **Line 34 / Abstract:** passkey 15/15 non-losses, 14 strict and one tie. **VERIFIED.** `PAPER_CONTEXT.txt` E7 gives 15 cells; Mixed is strictly above Dense in 14 and tied at 30k/dense.

8. **Line 34 / Abstract:** NIAH-multikey floor 0.000 in 27 cells and Mixed wins 9/9 context×budget cells. **VERIFIED.** `RULER_CORRECTION.md`, corrected table and findings 1–2.

9. **Line 36 / Abstract:** maximum across-arm throughput spread 0.497%. **VERIFIED.** Recomputing `PAPER_CONTEXT.txt` Section 10 gives **0.4973%** at 16k/top-k 64.

10. **Line 36 / Abstract:** arXiv exchange rate 0.21 versus 1.06 at top-k 16. **VERIFIED.** Section 1 plus Section 10 gives 0.213 versus 1.060 %PPL/%speed.

11. **Line 36 / Abstract:** PG19 0.05 versus 0.31 and “6.2× cheaper.” **MISMATCH (ratio only).** The displayed rounded rates are 0.05 and 0.31, but calculation from unrounded evidence gives about **0.0536 and 0.3068**, hence **5.73×**, not 6.2×. “Approximately 5.7×” is evidence-faithful.

12. **Line 36 / Abstract:** 38 of 42 in-span matched-throughput wins and 3 of 10 at 16k. **VERIFIED.** Recomputed from `PAPER_CONTEXT.txt` Section 1; matches `COST_QUALITY_FRONTIER.md`.

13. **Line 36 / Abstract:** speed ceilings 1.15× at 8k and 1.55× at 30k. **VERIFIED.** Section 10 arm means: 55,026/47,868 = 1.150; 54,241/34,883 = 1.555.

### §5.1 Cross-scale in-span robustness

14. **Table 5.1 FineWeb ratios:** 365M 1.732/1.318; 1.2B 1.743/1.275; 3B 1.743/1.317. **VERIFIED.** D4(a).

15. **Table 5.1 PG19 ratios:** 1.829/1.307; 1.949/1.320; 1.882/1.330. **VERIFIED.** D4(a).

16. **Table 5.1 arXiv ratios:** 3.051/1.821 and 3.157/1.798. **VERIFIED.** D4(a); 3B is correctly marked unmeasured.

17. **Lines 389–390:** M→D20 ratios 365M 1.373/1.374, 1.2B 1.372/1.373, 3B 1.377/1.390 on FineWeb/PG19. **VERIFIED.** D4(a) and `PAPER_CONTEXT.txt` Section 2.

18. **Line 381:** FineWeb Dense cross-scale spread “0.6%.” **VERIFIED.** Range 1.732–1.743 relative to 1.732 is 0.64%.

### §5.2 3B results

19. **Line 423:** sparse arm beats Dense in all 18 held-out-selector × corpus cells at budget 0.125. **VERIFIED.** `PAPER_CONTEXT.txt` Section 1 / D4(d).

20. **Line 429:** “Mixed ≥ Dense in 14 of 15 [passkey] cells.” **MISMATCH.** E7 supports **Mixed ≥ Dense in 15 of 15**, with **14 strict wins and one tie**. The abstract and Appendix Figure 9 state this correctly.

21. **Table 5.2, 8k/budget32:** Dense/Mixed/M2D20 EM 0.100/0.268/0.280; Mixed token accuracy 0.842 versus floor 0.429. **VERIFIED.** `RULER_CORRECTION.md`.

22. **Table 5.2, 16k/budget64:** EM 0.064/0.228/0.248. **VERIFIED.** `RULER_CORRECTION.md`.

23. **Table 5.2, 30k budgets 30/60/120, Mixed:** 0.032/0.032/0.008. **VERIFIED.** `RULER_CORRECTION.md`.

24. **Line 471:** matched quarter-context Mixed sequence 0.268 → 0.228 → 0.008. **VERIFIED.** Corrected RULER table.

25. **Line 483:** `niah_multivalue` all 0.000; `vt` all 0.000 except M2D20 8k/budget8 = 0.008. **VERIFIED.** `RULER_CORRECTION.md` “What remains a genuine null.”

26. **Line 495:** FineWeb far-tail PPL 244.458 / 98.458 / 451.265. **VERIFIED.** `PAPER_CONTEXT.txt` Section 3.

27. **Line 505:** 8k dense throughput 47,794 / 47,889 / 47,919 and 0.26% spread. **VERIFIED.** Section 10; range/mean is 0.261%.

28. **Line 505:** “maximum spread of 0.29% across all measured cells.” **MISMATCH.** Section 10’s true maximum is **0.497%**, already reported correctly in §5.6. The 0.29% figure is not the maximum over all 45 rows.

29. **Line 509:** +15.3%, +29.7%, +55.5% density speedups using 47,794→55,093; 42,461→55,072; 34,897→54,274. **VERIFIED.** Section 10 Dense rows.

30. **Line 511:** 30k peak memory 15.5 GB dense versus 19.8–20.1 GB sparse. **VERIFIED.** Section 10 byte values (decimal GB).

31. **Line 517:** sampling shifts −1.6% to +2.4%, ordering preserved in all 15 configurations. **VERIFIED.** Section 9.

32. **Line 521:** stopped checkpoint step 19,250 versus 100,000. **VERIFIED.** Cross-scale D1-C / draft inventory.

### §5.3 1.2B results and ablations

33. **Table 5.3, arXiv budget4:** 48.016 / 27.399 / 29.155 / 29.439 / 39.801 / 36.946. **VERIFIED.** D3-A.

34. **Table 5.3, PG19 budget16:** 41.350 / 34.520 / 34.328 / 34.575 / 38.262 / 36.831. **VERIFIED.** D3-A.

35. **Table 5.4:** M→D10 = 0.56 at budget60 and M→D20 = 0.96 at budget64. **VERIFIED.** D3-B.

36. **Table 5.5, FineWeb dense:** Mixed 25.146, M→D10 56.954, M→D20 42.787. **VERIFIED.** D3-A.

37. **Line 626:** M→D10 top-k120 penalties 18.0% arXiv, 27.8% FineWeb, 29.8% PG19. **VERIFIED.** Arithmetic from Table 5.5.

38. **Line 633:** 58 of 62 seed-clean matched conditions favour Resampled; median +1.42%. **VERIFIED.** D2-A.

39. **Table 5.7:** pooled budget-fraction medians +0.63, +0.41, +1.02, +1.94, +3.53, +5.12, +6.25, +7.90. **VERIFIED.** D2-B.

40. **Table 5.8:** selection-agnostic gaps dense/fixed/resampled = 8.87/6.02/3.79 FineWeb; 26.31/14.92/8.53 PG19; 26.66/13.02/7.86 arXiv. **VERIFIED.** D2-F.

41. **Table 5.9:** native-full passkey 0.01/0.93/0.79 and top-k31 0.00/0.35/0.40. **VERIFIED.** D2-F.

42. **Table 5.10 anomaly:** PG19 dense 65.112/19.832/18.794/64.454/64.747. **VERIFIED.** D4(b) B2.

### §5.4 365M results

43. **Table 5.11 FineWeb budget4 SDs:** Dense ±1.063 versus Mixed ±0.072; PG19 ±4.469 versus ±0.642. **VERIFIED.** D5-C.

44. **Table 5.12:** PG19 dense/topk240 72.571 vs 67.888, +6.4%, CI [+5.6,+7.3], p=0.0625. **VERIFIED.** `PAPER_CONTEXT.txt` Section 11.

45. **Line 812:** loose budgets 10/12 Mixed wins; tight budgets 13/14 Mixed losses. **VERIFIED.** Section 11 / D5-D.

46. **Table 5.4.3 pattern seed:** median |rel| 3.10%, max 19.14%; Fixed-vs-Resampled 3.56–4.05%. **VERIFIED.** D2-E.

47. **Table 5.13 G2:** arXiv full 36.769 vs 40.086; budget120 29.598 vs 30.397; PG19 budget120 54.486 vs 53.099. **VERIFIED.** G2 values as incorporated in the draft and response; these supersede the older measurement-gap statement in `CROSS_SCALE_CONTEXT.txt`.

48. **Line 875:** G2 Mixed reproduction within 0.005 on all eight shared ratios. **VERIFIED.** §4.8 lists all eight pairs; maximum absolute difference is 0.005.

### §5.5–§5.6 and appendix figures

49. **Line 944:** anneal-vs-Mixed dense-deployment penalties at 1.2B +16.6/+70.2/+51.9 and 3B +24.7/+74.0/+46.2, plus +6.9 Gutenberg and +42.3 PubMed. **VERIFIED.** D4(c).

50. **Table 5.20, 30k:** median Δ reported as **+0.8%**. **MISMATCH.** Direct recomputation from the 20 arXiv/FineWeb sparsified Section 1 cells gives **+0.217%** (about +0.2%), although 10/20 and best −15.1% are correct. The +0.8% in `COST_QUALITY_FRONTIER.md` appears to be a derived-analysis error.

51. **Lines 1013–1024:** “There are 34” strict Pareto configurations, comprising 4 in-span and 30 out-of-span. **UNVERIFIABLE / under-specified from the stated definition.** Applying the stated rule—Mixed at a sparsified selector point is lower-PPL than Dense at that selector’s full-attention point, with positive measured speedup—to `PAPER_CONTEXT.txt` Section 1 yields **44** cells: 4 at 8k, 10 at 16k, and 30 at 30k. The extra ten are all 30k PG19. If PG19 is intentionally excluded because of sampling-depth concerns or a join restriction, that criterion must be stated; otherwise 34 is a mismatch.

52. **Appendix Figure 7:** “maximum spread 0.499%” and later “maximum 0.29% across all cells.” **MISMATCH / internally inconsistent.** The evidence gives **0.497%** maximum. The 0.29% statement is false; 0.499% is a slightly inaccurate rounding.

### Critical context-label error outside the counted audit

The conclusion (lines 1125–1127) says: “If you intend to deploy at full attention in span, our data do not favour sparse exposure at all: **at 365M/arXiv, Dense wins outright (36.769 against 40.086).**” Those numbers are from G2 at **train-8k/eval-30,720**, which is **3.75× out of span**, not in span. The qualitative in-span point can instead use Table 5.11’s 8k full-attention values, Dense **22.536** versus Mixed **23.390**. This is a critical transcription/context error because it reverses the conditioning label attached to a practitioner recommendation.

## 4. OVERSTATED CLAIMS

1. **Abstract, line 28:** “the effect size is essentially unchanged from 365M to 3B.” The point estimates are indeed close, but only 365M is replicated. Supported wording: *the observed degradation ratios are similar across scales; attenuation is not visible in these point estimates.*

2. **§1, line 48:** “Because the two models are matched in every other respect, this is … isolated by construction.” The evidence files do not contain the optimizer, schedule, batch, tokenizer, data-mixture, and small-scale architecture details (§3.2a admits this). In addition, n=1 comparisons are vulnerable to initialization/training noise. Supported wording: *the intended intervention is the training mask, subject to unverified configuration equality and seed variation.*

3. **§1.2 C1, line 72:** “it does not attenuate with scale.” The data support no visible attenuation in point estimates, not a demonstrated scale law.

4. **§1.2 C2, line 74:** “To our knowledge this asymmetry has not previously been reported.” The related-work search is explicitly incomplete and the sparse-pretraining literature is not systematically reviewed. This must be framed as a search-limited novelty claim.

5. **§3.1, line 128:** “any behavioural difference between arms is attributable to the training mask.” Too causal for n=1 arms and undocumented configurations. Random optimization variation is an alternative explanation for any single pair.

6. **§3.3, line 162:** the reverse anneal “determines” whether behavior is a property of final or majority phase. With only 80/20 and 90/10 splits and LR-position confounding, it constrains these hypotheses but does not determine them.

7. **§5.1, line 373:** “survives every scale, corpus and arm we have.” ArXiv is absent at 3B in the fully conditioned budget-4 comparison, and several arms are absent by scale. Better: *holds in every available matched Dense–Mixed cell.*

8. **§5.2.3a, line 484:** `niah_multivalue` and `vt` show “no arm … does better than chance.” The floor control proves zero-target exact match, not a probabilistic chance rate for the task. Supported: *no arm achieves meaningful nonzero exact match under this protocol.*

9. **§5.2.3a, line 488:** “the answer is none” regarding blast radius. The enumeration makes confinement plausible, but the review evidence does not include the compiler or all raw files needed to prove no other ingestion defect. Supported: *this specific floor-row substitution mechanism is scoped to Section 4.*

10. **§5.2.5, line 499:** “within the range we would attribute to single-seed variation.” No 3B seed distribution exists to establish that range. The following sentence correctly declines a claim; delete the unsupported attribution.

11. **§5.2.6, line 503:** “An arm-specific throughput difference is impossible by construction.” Same shapes and kernels strongly predict equal computational work, but measured throughput can differ through runtime noise, caching, or dynamic execution. Supported: *no systematic arm-dependent throughput difference is expected, and measured spreads are below 0.5%.*

12. **§5.3.1, line 543 / §6:** “The asymmetry is the finding.” It is an important observation, but only one scale and one seed per reverse arm. Everywhere it should remain “directional schedule-order observation.”

13. **§5.3.6, line 682:** “This is the decisive shape for the mechanism question.” Three named n=1 checkpoints do not decide the mechanism; they provide the clearest corroborating shape.

14. **§5.4.4, line 869:** “The U-curve is a fully anchored three-scale result.” It is anchored at all scales after G2, but the 365M Dense anchor is one seed and only two corpora. Supported: *observed at all three scales, with a one-seed 365M Dense anchor on arXiv and PG19.*

15. **§5.6.2, line 992:** “consistent in direction across all three corpora.” The exchange-rate table omits FineWeb top-k8 and PG19 top-k8, and FineWeb contains a tiny negative rate. The general direction is reasonable, but the claim should refer precisely to the reported operating points.

16. **§5.6.4, line 1013:** “There are 34” strict Pareto wins. The count is under-specified and appears to exclude ten qualifying 30k PG19 cells. This must be recomputed with an explicit inclusion rule.

17. **§8, line 1121:** “Retrieval is the cleanest signal in the paper.” This is judgmental and difficult to sustain because all 3B retrieval results are one seed and one prompt format, whereas the 365M perplexity result has five seeds.

18. **§8, line 1121:** “Because retrieval reproduces the budget U-curve independently…” Passkey shows a 30k U-curve; corrected NIAH-multikey does not—it decreases as budget loosens at 30k. The tasks are separate measurements on the same checkpoints, not statistically independent replications.

19. **§8, line 1125:** “If you intend to deploy … train under sparse exposure for the bulk of pretraining.” This deployment prescription is stronger than a one-architecture, largely single-seed study licenses. It should be an empirical hypothesis or conditional recommendation.

20. **§8, line 1125:** “If … full attention beyond your training span, do not anneal dense.” The 365M result reverses this statement, as §5.5 explicitly acknowledges. Supported: *at 1.2B and 3B, terminal dense annealing is harmful in this regime; 365M disagrees.*

## 5. CITATION CHECK

I distinguish confirmed errors from items merely requiring completion.

### Believed correct

References 1–8, 10–12, 14–18, 20–24 appear to identify real works with broadly correct titles, authors, years, and venues. In particular, the draft’s entries for H2O (NeurIPS 2023), QUEST (ICML 2024), RULER (COLM 2024), LongBench (ACL 2024), and StreamingLLM/Attention Sinks (ICLR 2024) are consistent with official records.

### Real works, but incomplete or needing correction

- **[9] MoBA:** real, not fabricated. The exact record is *MoBA: Mixture of Block Attention for Long-Context LLMs*, Enzhe Lu et al., arXiv:2502.13189 (2025), Moonshot AI and collaborators. Replace “E. Lu et al.” and the `[verify]` note with the arXiv identifier; do not imply a peer-reviewed venue.
- **[13] NTK-aware scaling:** not a conventional bibliographic reference. This is an explanatory note in the numbered bibliography, not a citable work. Either cite the original public technical post/repository with a stable URL and access date, or discuss it in prose and cite YaRN only.
- **[19] MiniCPM:** real, arXiv:2404.06395 (2024). The draft’s title and identifier are correct. The author list should be copied from the official record rather than memory; the `[verify]` flag can then be removed.
- **[25] Qwen3 Technical Report:** real, arXiv:2505.09388 (2025), first author An Yang et al. “Qwen Team” is an imprecise corporate-author placeholder; replace it with the official author list or an accepted abbreviated form.
- **[26] FlexAttention:** real, but “PyTorch Team, technical blog” is not the best canonical citation. Cite Dong et al., *Flex Attention: A Programming Model for Generating Optimized Attention Kernels*, arXiv:2412.05496 (2024), optionally with the PyTorch blog/software documentation as an additional systems citation.

### Potential author-list issue to verify carefully

- **[22] LongBench:** the work and ACL 2024 venue are real. Copy the final ACL Anthology author list verbatim; long author lists are error-prone.

I found no reference I believe to be fabricated. The main citation problem is incompleteness and noncanonical attribution, not invention.

## 6. STRUCTURAL / PRESENTATION ISSUES

1. **Length is unacceptable for a conference paper.** At ~27,800 words before rendered figures, the draft is several times a typical NeurIPS/ICLR main-paper allowance. Even TMLR would benefit from major compression.

2. **The “Response to Review” is embedded in the manuscript.** Lines 1–15 should not be part of the paper. It reads as process metadata, not scholarship.

3. **Retraction material overwhelms the scientific narrative.** Transparency is commendable, but the same four corrections recur in the response, abstract, contributions, results, limitations, conclusion, figure captions, and reporting conventions. Keep one concise “data integrity and corrections” subsection and a supplement audit log.

4. **The paper has too many headline contributions.** C1–C7 mixes scientific findings, an integrity protocol, a cost analysis, and reporting practice. The core is: (i) cross-scale in-span robustness, (ii) schedule-order asymmetry, (iii) cost–quality consequences. Mechanism and integrity are secondary.

5. **Results are table-heavy and duplicative.** Tables 5.1 and 5.16 duplicate the same cross-scale numbers. Multiple sections restate Tables 5.3–5.5. Remove duplication and use a small number of synthesis figures.

6. **The figure programme is described rather than integrated.** Appendix A gives detailed specifications for 12 figures, but the draft under review contains no rendered figures. A reviewer needs the actual figures, not implementation-oriented captions and routine names.

7. **Critical method details are missing.** The paper admits that optimizer, LR schedule, warmup, batch size, gradient accumulation, weight decay, tokenizer, data mixture, and small-scale dimensions are unavailable. This is a major reproducibility limitation. The training configs should be recovered and included; this requires no new training.

8. **Terminology is unstable.** “Mixed,” “Resampled,” M→D20, and M2D20 are related but not interchangeable. A reader can lose track of whether “Mixed” is the main random-mask arm or a family-specific ablation checkpoint.

9. **“Independent” is used too loosely.** Passkey and NIAH are different tasks, but they use the same single-seed checkpoints and related synthetic-retrieval paradigms. Call them “separate retrieval tasks,” not independent evidence.

10. **The unresolved Section 11 `topk` semantics should not remain in the main results.** Without evaluation length, the paired-seed table is difficult to interpret. Either recover the metadata from existing run files or relegate the table to the supplement as unresolved.

11. **The frontier needs an explicit inclusion schema.** State exactly which corpora, selectors, contexts, and budgets enter the 34/44 Pareto count and why. The current count cannot be reproduced from the plain-language definition.

12. **The conclusion contains policy-like recommendations stronger than the evidence.** It should summarize observed regimes rather than tell practitioners categorically what to do.

13. **Reporting-convention appendix is overengineered.** B1–B13 plus B11a/B12a/B12b reads like an internal analysis protocol. Condense to a one-page reproducibility checklist.

14. **Minor organization error:** §4.8 says results appear in “§5.3,” but G2 is in §5.4.4.

## 7. TOP 5 FIXES (NO NEW TRAINING)

1. **Run a complete programmatic numerical reconciliation and correct all seven mismatches.** In particular: abstract anneal ranges; passkey 15/15 wording; 0.497% throughput maximum; 30k frontier median; PG19 exchange-rate multiplier; strict Pareto count/inclusion rule; and the conclusion’s in-span/out-of-span mislabel. Publish the checking script and machine-readable tables.

2. **Compress the paper by at least half and move the audit trail to a supplement.** Lead with three results only: replicated in-span robustness, single-seed schedule-order asymmetry, and the in-span cost–quality exchange rate. Remove duplicate tables, repeated retractions, response-to-review prose, and routine-level figure specifications.

3. **Recover and publish existing training/evaluation configurations and metadata.** No training is needed. Add exact optimizer/LR/batch/data/tokenizer/model dimensions, mask generation, run IDs, and the missing evaluation length for the paired-seed table. This materially strengthens reproducibility and causal attribution.

4. **Reframe all n=1 novelty claims as directional observations and remove categorical practitioner advice.** Preserve effect sizes and counterexamples, but replace “determines,” “decisive,” “do not anneal,” and “does not attenuate” with claims about observed point estimates and scope. Explicitly retain the 365M anneal reversal.

5. **Rebuild the figure set around decision-relevant comparisons.** Include actual rendered figures: cross-scale in-span degradation with 365M uncertainty; M→D versus D→M recovery; in-span cost–quality frontier; and one retrieval panel with floor controls. Put far-tail diagnostics, all raw ladders, integrity incidents, and auxiliary captions in the supplement.
