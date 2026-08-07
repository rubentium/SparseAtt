# External Review of “Training Attention Graphs for Deployment Robustness”

## 1. VERDICT

**Score: 5.8/10 — borderline lean reject** for a strong ML venue.

This is an unusually broad and candid empirical study with a potentially valuable main result: sparse-majority training appears much more robust than a short terminal sparse phase, and sparse exposure improves the quality–cost tradeoff at fixed deployment budgets. The draft also handles the RULER compiler correction appropriately; I do **not** question the corrected NIAH multi-key result or the exact-test floor at \(p=0.0625\).

The current submission is nevertheless below the bar because the reverse-anneal and Fixed/Resampled controls remain single-seed (although the 1.2B M→D arms have n=2), anneal direction is single-scale, core training details are absent, and some prose generalizes beyond what the conditioned data establish. The core 365M Dense/Mixed/M→D20 evidence is genuinely five-seed and materially strengthens the paper. These are fixable without new training, but they are material in the present draft.

## 2. VENUE FIT

### NeurIPS/ICLR

I would expect **weak reject to borderline**. The topic is timely and the cross-scale scope is attractive, but novelty/impact reviewers will likely discount the central mechanism and asymmetry claims because Fixed/Resampled and D→M are single-seed despite stronger n=5 365M and n=2 1.2B M→D coverage, while the practical 8k speedup ceiling is only 1.15×. The paper also reads partly as an evaluation-forensics report rather than a crisp new method paper.

### TMLR

I recommend **TMLR**. TMLR’s correctness-and-rigor orientation, without a significance-of-contribution threshold, is a substantially better fit for a careful empirical characterization containing nulls, cross-scale disagreement, provenance caveats, and corrected measurements. Acceptance there still requires complete reproducibility details, complete configuration provenance and narrower claims. With those fixes, I would lean positive at TMLR.

## 3. NUMERICAL AUDIT

I checked **48 numerical claims** across the abstract, every Results subsection (§5.1–§5.9), the cost–quality frontier, tables, and Appendix A. After reading the subsequently supplied `G2_RESULT.md`, status counts are **48 VERIFIED, 0 MISMATCH, 0 UNVERIFIABLE**. The four distinct G2-dependent claims previously marked unverified all resolve exactly; Appendix Figure 10 repeats the first of those claims. Corrected NIAH values are verified against `RULER_CORRECTION.md`, which explicitly supersedes retracted errata E2/E3.

| # | Draft location and claim | Evidence trace | Status |
|---:|---|---|---|
| 1 | Abstract l.7: M→D retains **0.87–0.94 at 7/9 budgets** | `CROSS_SCALE_CONTEXT.txt`, D3-B | VERIFIED |
| 2 | Abstract l.7: D→M range **0.03–0.61** | Cross-scale D3-B | VERIFIED |
| 3 | Abstract l.9: **58/62**, median **1.42%** | Cross-scale D2-A summary | VERIFIED |
| 4 | Abstract l.9: fraction **0.0625**, median **7.90%** | Cross-scale D2-B pooled fractions | VERIFIED |
| 5 | Abstract l.9: native passkey **0.01/0.93/0.79** | Cross-scale D2-F / Finding D | VERIFIED |
| 6 | Abstract l.11: FineWeb Dense **1.732/1.743/1.743**, Mixed **1.318/1.275/1.317** | Cross-scale D4(a) | VERIFIED |
| 7 | Abstract l.11: seed-43 minima at top-k **120 vs 60** | `G2_RESULT.md`: Dense minima at k120; Mixed minima at k60 on both corpora | VERIFIED |
| 8 | Abstract l.11: arXiv ratios **1.170, 1.525, ≤0.988** | `G2_RESULT.md`: Dense 1.170/1.525; Mixed maximum sparse ratio 0.988 | VERIFIED |
| 9 | Abstract l.11: sparse arm wins **18/18** selector cells | `PAPER_CONTEXT.txt` §1; Cross-scale D4(d) | VERIFIED |
| 10 | Abstract l.11: passkey **14 strict wins + 1 tie** | Paper context E7; Table 10 arithmetic | VERIFIED |
| 11 | Abstract l.11: NIAH **0.268 vs 0.100**, floor **0.000**, Mixed wins **9/9** | `RULER_CORRECTION.md` corrected table/findings | VERIFIED |
| 12 | Abstract l.13: maximum throughput spread **0.497%** | Paper context §10; `COST_QUALITY_FRONTIER.md` | VERIFIED |
| 13 | Abstract/Table 4B: arXiv rates **1.06 vs 0.21; 5.0×** | Cost-quality analysis, derived from Paper context §§1,10 | VERIFIED |
| 14 | Abstract/Table 4B: PG19 **0.31 vs 0.05; 6.2×** | Cost-quality analysis | VERIFIED |
| 15 | Abstract/Table 4C: Mixed wins **38/42** in-span cells | Cost-quality analysis Result 1 | VERIFIED |
| 16 | Abstract/Table 4A: speed ceilings **1.15× at 8k, 1.55× at 30k** | Cost-quality analysis; Paper context §10 | VERIFIED |
| 17 | Abstract l.15/§5.2: loose-budget penalties **18.0/27.8/29.8%**, full **37.7/126.5/89.0%** | Cross-scale D3-A arithmetic for 1.2B M→D10 vs Mixed | VERIFIED |
| 18 | Abstract l.15: 365M PG19 **63.450 vs 73.462 and 67.867** | Cross-scale D4(c) supplies 63.450/67.867; `G2_RESULT.md` supplies Dense 73.462 | VERIFIED |
| 19 | Table 3: PG19 ratios **1.829/1.307, 1.949/1.320, 1.882/1.330** | Cross-scale D4(a) | VERIFIED |
| 20 | Table 4: 365M FineWeb full/top-k4 **18.540/32.120** Dense and **18.877/24.882** Mixed | Cross-scale D4(a), with n=5 SD table | VERIFIED |
| 21 | Table 4A: 16k throughput **42,444; 45,439; 50,409; 53,359; 55,061** | Cost-quality table; means of Paper context §10 | VERIFIED |
| 22 | Table 4C: 16k **3/10, +0.4%, −1.1%** and 30k **10/20, +0.8%, −15.1%** | Cost-quality Result 1 | VERIFIED |
| 23 | §5.1.1 l.310: **34** strict Pareto configurations, **4** in span | Cost-quality Result 3 | VERIFIED |
| 24 | Table 5, budget 64: **0.03/0.17/0.88/0.96** | Cross-scale D3-B | VERIFIED |
| 25 | §5.2 terminal dense duration: 1.2B **33/57, +0.18%**; 365M **11/30, −0.75%** | Cross-scale D3-C | VERIFIED |
| 26 | Table 6 strata **23/23, 3/3, 18/18, 14/18** | Cross-scale D2-C/D2-A | VERIFIED |
| 27 | Table 7 three ladder sequences, including 1.2B **0.43/0.77/1.94/4.35/8.80%** | Cross-scale D2-B | VERIFIED |
| 28 | Table 8 gaps Dense/Fixed/Resampled: FineWeb **8.87/6.02/3.79**, PG19 **26.31/14.92/8.53**, arXiv **26.66/13.02/7.86** | Cross-scale D2-F | VERIFIED |
| 29 | §5.3 clean FineWeb PPL **12.47/12.66/12.71** | Cross-scale D2-F | VERIFIED |
| 30 | Table 9 top-k31 passkey **0.00/0.35/0.40** | Cross-scale D2-F | VERIFIED |
| 31 | Table 10 30k/top-k60 **0.004/0.172/0.144** | Paper context E7 | VERIFIED |
| 32 | Table 10B 8k/top-k32 token score/floor **0.681/0.419, 0.842/0.429, 0.839/0.432** | RULER correction table | VERIFIED |
| 33 | §5.4.4: multivalue all zero; VT only M→D20 8k/k8 **0.008** | RULER correction, “What remains a genuine null” | VERIFIED |
| 34 | §5.5: selector median reduction **4.48%**, range **0.31–13.32%** | Recomputable from Paper context §1’s 18 rows | VERIFIED |
| 35 | Table 12: 16k arXiv **24.701/27.482**, **16.674/18.572**, **13.989/15.553** | Cross-scale D4(b) onset | VERIFIED |
| 36 | Table 13: 1.2B and 3B 30k arXiv ladders, e.g. **31.672→20.764** and **29.273→18.577** | Cross-scale D4(b); Paper context §2 | VERIFIED |
| 37 | Tables 13A/13B: seed-43 absolutes, e.g. arXiv **36.769/40.086**, PG19 **73.462/68.125** | `G2_RESULT.md`, complete arXiv and PG19 tables | VERIFIED |
| 38 | Table 14: train-30k Dense **14.723→17.893 (21.5%)**, **27.108→30.865 (13.9%)** | Cross-scale D4(b), B2 | VERIFIED |
| 39 | Table 15: 1.2B/3B full-attention values, e.g. FineWeb **25.146/42.787/32.756** and **19.465/33.861/26.945** | Cross-scale D4(c); Paper context §2 | VERIFIED |
| 40 | §5.6.4: Resampled vs Fixed **204.402/72.592** and **236.650/116.479** | Cross-scale D2-D | VERIFIED |
| 41 | Table 16: seven n=5 PG19 cells, each **p=0.0625**, including **72.571/67.888/+6.4%** | Paper context §11; Cross-scale D5-D | VERIFIED |
| 42 | §5.8: pattern-seed median **3.10%**, max **19.14%**, comparisons **3.56/4.05%** | Cross-scale D2-E | VERIFIED |
| 43 | Table 17: LongBench, e.g. 2WikiMQA **9.595/9.349/9.662** | Paper context §5 | VERIFIED |
| 44 | Table 18: MMLU-5 **0.2533/0.2623/0.2657**; ARC-0 **0.3319/0.3464/0.3524** | Paper context §7 | VERIFIED |
| 45 | §7.5 bin reconciliation **26.860/19.421/33.801**, all **0.000%** error | Paper context §12 | VERIFIED |
| 46 | Appendix Fig. 8: sampling range **−1.6% to +2.4%** | Paper context §9 | VERIFIED |
| 47 | Appendix Fig. 9: peak **0.172** at top-k60; full **0.000** | Paper context E7 | VERIFIED |
| 48 | Appendix Fig. 10: seed-43 curve/minima claim | `G2_RESULT.md`; duplicates the verified claim in row 7 | VERIFIED |

### Audit conclusion

I found **no numerical mismatch**. The four distinct G2-dependent claims are now VERIFIED: (1) Dense/Mixed minima at k120/k60; (2) arXiv ratios 1.170, 1.525, and Mixed ≤0.988; (3) the PG19 Dense anchor 73.462 completing 63.450/73.462/67.867; and (4) all Tables 13A–13B absolute values. Figure 10 repeats claim (1). `G2_RESULT.md` also documents seed 43, 12 windows, train-8k/eval-30,720, and the Mixed replication check.

## 4. OVERSTATED CLAIMS

1. **Abstract l.7:** “Robustness therefore tracks the majority training regime more than the final phase.”  
   The data support this **at 1.2B/train-8k, for one D→M seed per arm and the reported random-mask budgets**. They do not yet establish a scale-general training principle.

2. **Abstract l.9 / §3.2:** “A Fixed-versus-Resampled ablation isolates mask stochasticity.”  
   The design holds nominal exposure and block budget fixed, but all relevant checkpoint pairs are single-seed and some families differ in pattern/config seed. Say it is *designed to isolate* resampling and yields a consistent directional result.

3. **Abstract l.11:** “The underlying deployment-robustness effect agrees quantitatively across scale.”  
   The tight agreement is demonstrated at one four-block operating point on FineWeb and PG19. Other corpora/budgets differ substantially (e.g., arXiv ratios near 3× for Dense at smaller scales). Scope “quantitatively” to the displayed shared cells.

4. **Abstract l.11 / Contribution 5 / §6.6:** “Two independent retrieval results” and “independently corroborates.”  
   Passkey and NIAH are different task constructions, but use the same 3B checkpoints, seed, and campaign. They are metric/task corroboration, not independent training replication.

5. **Abstract l.15; Contributions 3; §5.2; Conclusion:** “The penalty is monotone in deployment budget.”  
   This is not literally true cell-by-cell. For example, 1.2B M→D20 vs Mixed on FineWeb changes roughly 1.7%, 0.9%, 1.3%, 12.0%, 70.2% from k15→30→60→120→full; 3B rows also contain local reversals. The data support a **strong overall gradient/envelope toward larger penalties as attention loosens**, not universal monotonicity.

6. **§5.6.1:** “Sparse exposure therefore changes the shape of the curve rather than merely translating it.”  
   This is now traceable to `G2_RESULT.md`, but it remains one seed-43 pair. The proper claim is descriptive for that pair, not yet a general property of sparse exposure.

7. **§5.7:** “This sign reversal is the strongest statistical structure in the study.”  
   The paired table has incomplete provenance and unresolved budget-label interpretation. It is suggestive multi-seed structure, but not clearly the strongest result until those metadata are repaired.

8. **§6.1:** “Static sparse training therefore changes the learned solution even without graph resampling.”  
   The evidence shows changed evaluation behavior; “learned solution” is plausible but mechanistically underspecified. The config-verified selection-gap ordering is the cleanest supported statement.

9. **§6.6:** “Agreement across generative loss and two retrieval constructions argues against a metric-specific artifact.”  
   This is directionally fair, but all 3B evidence is one training seed and one evaluation pipeline. It argues against one narrow metric artifact, not broader robustness.

10. **§5.9:** “These single-seed measurements reveal no large general-capability penalty.”  
    MMLU/ARC are near chance and LongBench coverage is four tasks. The support is only “no large observed difference on these evaluations.”

11. **Conclusion:** “The existing evidence supports training models on variable sparse graphs…”  
    This practitioner recommendation is stronger than the single-seed mechanism evidence and modest 8k speed gain. Restrict it to deployments known to use constrained/changeable sparse attention, and label it as a provisional design recommendation.

## 5. CITATION CHECK

I found **no reference I believe fabricated**.

- [1] Sparse Transformer, [2] Longformer, [3] BigBird, [5] Quest, [7] Dropout, [8] Stochastic Depth, [9] Curriculum Learning, and [10] EWC appear correct in title/authorship/year at the stated granularity.
- [4] H2O is correctly attributed as “Zhenyu Zhang et al.” and arXiv:2306.14048 (2023).
- [6] MoBA is real: arXiv:2502.13189 (2025), led by Enzhe Lu et al.
- [11] RoFormer’s listed authors and arXiv:2104.09864 are correct.
- [12] Position Interpolation’s title/authors/arXiv:2306.15595 are correct.
- [13] RULER is a COLM 2024 paper. Spell out the venue as **Conference on Language Modeling (COLM)** for precision.
- [14] LongBench is indeed in ACL 2024 long papers (ACL Anthology 2024.acl-long.172).

Minor bibliographic consistency issue: [1], [2], [4], [6], [11], and [12] cite arXiv even where later publication metadata may exist. This is not false, but the reference style should be normalized.

### Seed-coverage reassessment

The paper is **not uniformly n=1**. The 365M Dense/Mixed/M→D20 arms have five genuine training seeds, M→D10 has three, and the 1.2B M→D arms have n=2; only the 3B tier is uniformly n=1. This modestly improves my assessment and raises the score from 5.5 to 5.8. However, the most novel *controls* remain weakly replicated: D→M10/D→M20 and each seed-clean Fixed/Resampled pair are n=1. The draft does under-sell coverage when it says “the only multi-seed evidence comes from 365M”: n=2 is multi-seed, even if too small for strong inference. A precise formulation would distinguish “multi-seed descriptive coverage” from “best-powered n=5 evidence.”

## 6. STRUCTURAL / PRESENTATION ISSUES

1. **Missing reproducibility core.** §4.6 explicitly lacks optimizer, learning-rate schedule, tokenizer/version, data mixture, batch construction, and smaller-scale token/step budgets. For a training paper, this is a major archival deficiency.
2. **The G2 result is auditable after the briefing correction.** `G2_RESULT.md` supplies the complete cell table and replication check. No draft defect remains on this point; the file should simply accompany the submission artifacts.
3. **The paper is too long and internally recursive.** Retractions, compiler history, provenance warnings, and repeated limitations dominate the scientific narrative. Keep a concise integrity subsection and move forensic detail to an appendix.
4. **Figure programme and Figure 7 caption are inconsistent.** Code inspection confirms `fig7_efficiency` parses SECTION 10, refuses fallback to discarded TSVs, and asserts the across-arm null before plotting. The figure is valid and useful. The draft caption at l.984 is stale and incorrectly says the current renderer reads invalid concurrent measurements; update it to describe the clean serial null result.
5. **Result hierarchy is diffuse.** Cost–quality, anneal asymmetry, resampling, U-curves, two retrieval tasks, selectors, paired reversal, pattern noise, and downstream compatibility all compete as “headline” findings. Pick two primary claims and make the rest supporting/boundary evidence.
6. **Table numbering is patched.** “4A/4B/4C,” “10A/10B,” and “6B” signal late insertion and complicate navigation.
7. **Terminology needs tightening.** “Mixed” and “Resampled” are easy to conflate; the exact training-mask distribution and distinction should be stated once in a compact schematic/table.
8. **Theoretical mechanism is thin.** “Selection-agnosticism” is operationalized by a random-vs-top-k gap, but the bridge from that metric to redundant communication remains speculative.
9. **§9 is infeasible under the closed compute budget.** Eight of nine proposed strengthening steps require new training or reruns. Replace this section with analyses and documentation that can actually be completed from existing artifacts.
10. **The 365M paired reversal needs metadata repair.** Training context, evaluation length, and budget semantics remain insufficiently preserved, weakening an otherwise valuable multi-seed result.

## 7. TOP 5 FIXES (NO NEW TRAINING)

1. **Complete reproducibility documentation.** Include `G2_RESULT.md`; recover training configs for all principal families; provide checkpoint/seed/context/corpus/budget/window identifiers and exact extraction scripts.
2. **Narrow the headline claims.** Replace universal “majority regime,” “isolates,” “independent,” and “monotone” language with scale-, seed-, task-, and budget-conditioned statements.
3. **Rebuild the paper around two primary results.** Lead with (i) the 3B matched-budget cost–quality frontier and (ii) the 1.2B anneal-direction asymmetry; treat resampling as directional mechanism evidence and long-context U-curves as the operating boundary.
4. **Use existing evaluation replicates for uncertainty/sensitivity analyses.** Bootstrap passkey/NIAH examples and throughput repeats where available; report window-count sensitivity; show how frontier counts and exchange rates change under plausible evaluation variation. Do not treat evaluation cells as training replicates.
5. **Overhaul presentation.** Insert the actual figures, retain Figure 7 but correct its stale caption, renumber tables/figures, compress compiler/retraction history into an appendix, and replace §9 with a closed-budget checklist of achievable documentation and reanalysis tasks.
