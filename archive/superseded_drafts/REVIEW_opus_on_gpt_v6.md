# Peer Review — `DRAFT_gpt_v6.md`

**Title under review:** *Training Attention Graphs for Deployment Robustness: Sparse Exposure, Resampling, and Anneal Asymmetry Across Scale*

**Reviewer note on scope.** I did not write this draft. This is a rating round; I have made no edits to the manuscript. I read `DRAFT_gpt_v6.md` (1,016 lines), `PAPER_CONTEXT.txt` (794 lines), `CROSS_SCALE_CONTEXT.txt` (1,756 lines), `COST_QUALITY_FRONTIER.md`, and `RULER_CORRECTION.md` in full, plus `G2_RESULT.md`, which the draft cites as the provenance for Tables 13A/13B and §5.6.3 and without which those cells cannot be adjudicated.

**Four premises I have accepted and will not re-litigate**, per the review brief: (a) errata E2/E3 in `PAPER_CONTEXT.txt` are retracted — the `niah_*` rows in SECTION 4 are the needle-removed floor control, and the NIAH multi-key result is real; `RULER_CORRECTION.md` governs. Note for the authors and for future reviewers: `CROSS_SCALE_CONTEXT.txt` P7 and R2 **still assert the old, retracted position**, so any reviewer auditing NIAH against that file will wrongly conclude the result is fabricated. (b) *p* = 0.0625 is the exact minimum attainable value of a two-sided sign test at n = 5; it is a sample-size floor, not weak evidence. (c) The compute budget is permanently closed; every recommendation below is executable on existing data. (d) All 3B results are n = 1 and the authors say so.

---

# 1. VERDICT

## **6.5 / 10 — borderline lean accept**

This is an unusually honest, unusually well-audited empirical paper whose scientific claims are, with a small number of exceptions catalogued in §3, faithfully traceable to the underlying evidence. The numerical hygiene is in the top decile of submissions I have reviewed: the draft repeatedly recomputes counts from cell-level tables rather than trusting prose summaries in its own source briefs, and in at least four places it is **more accurate than the evidence briefs it was built from** (§3, "Credits"). §7 (Measurement Validity) and Appendix B are genuinely exemplary and are the strongest parts of the submission.

Against that, the two most novel contributions — anneal asymmetry (§5.2) and the Fixed-versus-Resampled mechanism split (§5.3) — rest on **single-seed checkpoint pairs at a single scale each**. The anneal-direction result (D→M vs M→D) exists only at 1.2B/train-8k, n = 1 per arm. The 3B cost–quality frontier (§5.1.1), which is the headline "so what", is n = 1 throughout and, as §3 shows, contains a silently truncated cell population. The only multi-seed evidence in the entire study (365M, n = 5) supports the *least* novel claim — that sparse exposure improves degradation ratios — and even there the paired test cannot reach *p* < 0.05 by construction.

The score is not lower because the paper does not oversell most of this. It is not higher because a strong venue asks "what is now known that was not known before, with what confidence", and the honest answer is: one well-replicated but expected effect, plus two interesting single-seed directional observations.

---

# 2. VENUE FIT

**Recommendation: TMLR, clearly and decisively. Do not send this to NeurIPS or ICLR in its current form.**

### Why NeurIPS/ICLR would reject it

NeurIPS and ICLR weight novelty and impact. Under that rubric the paper has three structural problems that no amount of rewriting fixes:

1. **The headline effect is unsurprising.** "Train under the perturbation you will deploy under" is the same prior that motivates dropout [7], stochastic depth [8], and every data-augmentation result of the last fifteen years. The draft itself makes this connection in §2.3. A NeurIPS reviewer will say: you confirmed the obvious at three scales.
2. **The genuinely novel results are n = 1.** Anneal asymmetry is the paper's best idea. It is measured at exactly one scale, with exactly one seed per arm, on six checkpoints. Area chairs discount single-seed directional findings heavily, and correctly so — §5.8's own pattern-seed noise analysis reports a **median 3.10% and maximum 19.14%** cell-level difference from mask-seed alone, which is the same order as several of the effects being claimed elsewhere in the paper.
3. **The practical payoff is small in absolute terms.** §5.1.1 is admirably candid that the in-span speedup ceiling is **1.15×**, and that the spectacular 30k numbers are "sparsification rescues out-of-span extrapolation" rather than an efficiency win. That candour is scientifically right and strategically fatal at an impact-weighted venue. A reviewer reads "1.15×" and stops.

Additionally, NeurIPS/ICLR reviewers will be actively hostile to the fact that the paper's own §9 lists nine things that would strengthen it, of which eight require new training runs — which, per the brief, can never happen. §9 currently reads as a confession that the paper is a preliminary report.

### Why TMLR fits

TMLR's acceptance criteria are (i) claims supported by evidence and (ii) interest to some portion of the community — **with an explicit instruction that significance of contribution is not a bar**. This paper is almost purpose-built for that rubric:

- The evidence-to-claim mapping is unusually tight and, where it is loose, the draft usually says so.
- The retraction discipline (§5.2 retracts an earlier framing; §5.4.3 retracts a retraction; Figure 7 is retained solely to document an artifact) is exactly the behaviour TMLR rewards and NeurIPS punishes.
- The n = 1 and *p* = 0.0625 limitations are disclosed, scoped, and never leaned on. Under TMLR that is *sufficient*; under NeurIPS it is a rejection.
- §7 and Appendix B constitute a reusable methodology contribution for anyone measuring sparse-attention deployment — which is precisely "interest to some portion of the community".

**One caveat.** TMLR is correctness-weighted, which means the audit findings in §3 below matter *more* at TMLR than they would at NeurIPS. The Table 4C cell-population truncation (§3, M2) and the Pareto undercount (M3) are the kind of thing a TMLR action editor will require fixed before acceptance. They are all fixable from existing data in an afternoon.

**Secondary option.** If the authors want a conference, the honest target is a workshop on efficient/long-context inference, where "here is a careful multi-scale measurement study with an unusually good validity section" is a strong submission rather than a marginal one.

---

# 3. NUMERICAL AUDIT

I sampled **32 numerical claims**, drawn from the abstract (5), §5.1 (3), §5.1.1 cost–quality frontier (7), §5.2 (2), §5.3 (4), §5.4 (3), §5.5 (2), §5.6 (3), §5.7 (2), §5.8–5.9 (1), and §7 + appendices (2 of the above overlap). Each was traced to a specific line block in `PAPER_CONTEXT.txt`, `CROSS_SCALE_CONTEXT.txt`, `RULER_CORRECTION.md`, `COST_QUALITY_FRONTIER.md`, or `G2_RESULT.md`, and where the claim is derived (a ratio, a percentage, a median, a win count) I recomputed it from the cells rather than accepting the source's prose summary.

**Result: 27 VERIFIED, 3 MISMATCH, 2 UNVERIFIABLE.** No fabricated measurement was found. All three mismatches are in the newly added §5.1.1 / Table 10A material, not in the older results.

## 3.1 Verified claims

**A1 — Abstract, cross-scale FineWeb degradation ratios.** *"Dense perplexity degrades by 1.732×, 1.743×, and 1.743× at 365M, 1.2B, and 3B, while Mixed degrades by 1.318×, 1.275×, and 1.317×."*
`CROSS_SCALE_CONTEXT.txt` D4(a) headline table (~line 967): `fineweb 1.732 / 1.318 | 1.743 / 1.275 | 1.743 / 1.317`. Independently reconstructed at 365M from D5-C: 32.120 / 18.540 = 1.7325. **VERIFIED.**

**A2 — Abstract, PG19 counterpart / Table 3.** Dense 1.829 / 1.949 / 1.882; Mixed 1.307 / 1.320 / 1.330. Same D4(a) table. Cross-checked at 365M: 85.219 / 46.593 = 1.8290. **VERIFIED.**

**A3 — Abstract, M→D recovery band.** *"retain 0.87–0.94 … at 7 of 9 nondegenerate deployment budgets."*
`CROSS_SCALE_CONTEXT.txt` D3-B. M→D10 = 0.91, 0.92, 0.92, 0.94, 0.87, 0.91, 0.93, 0.56, 0.88; M→D20 = 0.90, 0.90, 0.92, 0.92, 0.93, 0.90, 0.92, 0.82, 0.96. Both arms fall inside [0.87, 0.94] at budgets 4, 8, 15, 16, 30, 31, 32 — **exactly 7 of 9**; the exceptions are budget 60 (0.56 / 0.82) and budget 64 (0.88 / **0.96**). **VERIFIED**, and correctly stated as a joint band rather than a per-arm one.

**A4 — Abstract, D→M recovery and dose response.** *"recover only 0.03–0.61"* and *"A longer terminal sparse phase improves recovery at all 9 budgets."*
D3-B: D→M10 spans 0.03–0.48, D→M20 spans 0.17–0.61, union = [0.03, 0.61]. Pairwise at all nine budgets: 0.59>0.45, 0.59>0.41, 0.61>0.48, 0.54>0.39, 0.52>0.37, 0.40>0.25, 0.49>0.33, 0.33>0.18, 0.17>0.03 — **9/9 strict**. **VERIFIED.**

**A5 — Abstract, mechanism omnibus.** *"Across 62 fully conditioned evaluation conditions, 58 favor Resampled, with a median advantage of 1.42%."*
`CROSS_SCALE_CONTEXT.txt` D2-A primary summary: 62 cells, 58 Resampled-favouring, median +1.42%, IQR [0.59, 3.95], range [−0.66, +10.27]. **VERIFIED.** The draft's framing — "an omnibus count … not an inferential pooled estimate" — matches the source's own N2 caveat.

**A6 — §5.1, Table 4, 365M n = 5 random-mask cells.** All twelve entries. `CROSS_SCALE_CONTEXT.txt` D5-C, trctx 8k, eval `8192`: FineWeb full 18.540 ± 0.161 / 18.877 ± 0.043; FineWeb top-k 4 32.120 ± 1.063 / 24.882 ± 0.072; PG19 full 46.593 ± 0.698 / 47.239 ± 0.360; PG19 top-k 4 85.219 ± 4.469 / 61.724 ± 0.642; arXiv full 22.536 ± 0.491 / 23.390 ± 0.391; arXiv top-k 4 68.761 ± 1.767 / 42.585 ± 0.851. **All 12 exact. VERIFIED.**

**A7 — §5.1.1, Table 4A, throughput.** I recomputed all fifteen means from the three per-arm rows in `PAPER_CONTEXT.txt` Section 10. 8k: (47794.44 + 47919.53 + 47889.06)/3 = **47,867.7 → 47,868 ✓**; top-k 31 → 49,811.9 ✓; 16 → 52,356.0 ✓; 8 → 54,128.2 ✓; 4 → 55,025.5 ✓. 16k: 42,443.6 ✓; 45,439.2 ✓; 50,408.9 ✓; 53,359.4 ✓; 55,061.1 ✓. 30k: 34,883.1 ✓; 39,185.4 ✓; 46,407.0 ✓; 51,278.2 ✓; 54,240.9 ✓. Speedups 1.04/1.09/1.13/1.15, 1.07/1.19/1.26/1.30, 1.12/1.33/1.47/1.55 all reproduce to two decimals. **VERIFIED — 15/15 cells.**

**A8 — §5.1.1, the 0.497% throughput spread.** The tightest-binding cell is 16k / top-k 64: min 45,302.59, max 45,528.57. (45528.57 − 45302.59)/45528.57 = **0.4964% → 0.497%**. **VERIFIED**, and the draft's inference — that matched-budget comparisons are empirical iso-throughput and *do not* license an arm-specific speed claim — is the correct reading.

**A9 — §5.1.1, Table 4B exchange rates.** Recomputed from `PAPER_CONTEXT.txt` §1 8k MoBA-top-k rows. arXiv @16: Dense (14.268/12.978 − 1)·100 / 9.4 = 1.057 → **1.06 ✓**; Mixed (13.264/13.004 − 1)·100 / 9.4 = 0.213 → **0.21 ✓**; ratio 4.97 → **5.0× ✓**. arXiv @8: 1.80 / 0.55 ✓. arXiv @4: 3.14 (printed 3.15) / 1.18 ✓. FineWeb @16: 0.12 / **−0.01** ✓ (Mixed 10.355 < full 10.367). FineWeb @4: 0.55 / 0.17 ✓. PG19 @16: 0.306 / 0.0535 ✓. PG19 @4: 1.26 / 0.55 ✓. **VERIFIED** (see M4 for a rounding caveat on the PG19 headline ratio).

**A10 — §5.1.1, "FineWeb Mixed also has a negative exchange rate at top-k 31."** `PAPER_CONTEXT.txt` §1, fineweb moba_topk 31: Mixed 10.351 versus its own full attention 10.367. Negative. **VERIFIED.**

**A11 — §5.1.1, Table 4C 8k row, "38/42".** The in-span sparsified population is 6 selectors × budgets excluding 1.0 = 14 per corpus × 3 corpora = **42 ✓**. Enumerating Dense vs Mixed, Dense wins exactly four, all FineWeb: `sink_local 16` (10.339 vs 10.379), `sliding 16` (10.339 vs 10.376), `quest 16` (10.352 vs 10.355), `moba_topk 31` (10.287 vs 10.351). **38/42 VERIFIED.** Best cell −19.8% = arXiv moba_topk 4, 15.308 vs 19.091 = **−19.81% ✓**.

**A12 — §5.1.1, Table 4C 16k row, "3/10".** All ten 16k FineWeb sparsified cells enumerated from `PAPER_CONTEXT.txt` §1. Mixed wins only `h2o 16` (10.549 vs 10.565), `moba 16` (10.497 vs 10.613), `quest 16` (10.478 vs 10.537). **3/10 VERIFIED.** The draft explicitly flags this stratum as weak, which is the right call.

**A13 — §5.1.1, in-span Pareto set.** Baseline Dense full attention on PG19 = 26.049. MoBA-top-k 31 Mixed 25.626 = **−1.62%** at 1.04× ✓; Quest 16 → 25.744 = −1.17% ✓; MoBA 16 → 25.799 = −0.96% ✓; MoBA-top-k 16 → 25.801 = −0.95% ✓. And the stated reason arXiv/FineWeb have none: Mixed@full 13.004 vs 12.978 = **+0.20%** and 10.367 vs 10.270 = **+0.94%** ✓. **VERIFIED.**

**A14 — §5.1.1, out-of-span Pareto magnitudes.** 16k/FineWeb: baseline Dense@full 11.180; the ten Mixed cells improve it by 5.57%–6.85% at 1.19–1.26× → *"5.6–6.9%"* ✓. 30k: baselines Dense@full 29.194 (arXiv) and 26.848 (FineWeb); the twenty Mixed cells improve by **44.4% (arXiv sliding-60) to 61.0% (FineWeb sink-30)** at 1.33–1.47× → *"44–61%"* ✓. **VERIFIED.** The draft's framing — that these are rescue of a pathological baseline and "must not be treated as a general efficiency gain" — matches `COST_QUALITY_FRONTIER.md` line 89 and is the honest reading.

**A15 — §5.2, penalty gradient at 1.2B.** From `CROSS_SCALE_CONTEXT.txt` D3-A, 1.2B train-8k eval-30720, M→D10 vs Mixed. Top-k 120: arXiv 23.073/19.552 = **+18.01%** ✓; FineWeb 19.363/15.146 = **+27.84%** ✓; PG19 48.259/37.174 = **+29.82%** ✓. Full attention: arXiv 38.444/27.927 = **+37.66%** ✓; FineWeb 56.954/25.146 = **+126.5%** ✓; PG19 103.826/54.945 = **+88.96%** ✓. **VERIFIED** (but see M4 and §4 for how these are generalised in the abstract).

**A16 — §5.2, tight-budget band "1.3–5.0% on FineWeb at top-k 15–60".** Same block: top-k 15 → 17.328/17.056 = +1.59%; top-k 30 → 15.721/15.523 = +1.28%; top-k 60 → 15.250/14.526 = +4.98%. **VERIFIED.**

**A17 — §5.3, Table 6 stratum decomposition.** 23 + 3 + 18 + 18 = 62 ✓, with all-Resampled in the first three strata and 14/18 at 1.2B. `CROSS_SCALE_CONTEXT.txt` D2-C: 365M/8k/eval-8192 = 23 cells, 23 R; 365M/8k/eval-30720 = 3, 3 R; 365M/30k = 4 + 4 + 10 = 18, 18 R; 1.2B/30k = 4 + 4 + 10 = 18, R = 3 + 2 + 9 = 14, F = 4. **VERIFIED.**

**A18 — §5.3, Table 7 budget ladders.** 365M/8k: +1.35, +1.02, +2.21, +5.12, +7.90; 365M/30k: +0.16, +0.30, +1.03, +2.82, +5.11; 1.2B/30k: +0.43, +0.77, +1.94, +4.35, +8.80. `CROSS_SCALE_CONTEXT.txt` D2-B, exact on all fifteen values. Also verified: the 4k H2O ladder (+0.00, +0.10, +0.09, **−0.15**) and the 8k streaming ladder's non-monotonicity (−0.66, −0.18, +2.30, **+7.13**). **VERIFIED.**

**A19 — §5.3 / abstract, pooled tightest-budget median +7.90%.** D2-B pooled-by-fraction table: fraction 0.5 → +0.41%, fraction 0.0625 → **+7.90%**. **VERIFIED.** *(Credit: D2-G's prose summary line L1 says "+7.11% (tightest)", contradicting its own cell table. The draft used the cell table. This is a source-internal inconsistency the draft resolved correctly.)*

**A20 — §5.3, Table 8 selection-agnosticism.** Dense 8.87 / 26.31 / 26.66; Fixed 6.02 / 14.92 / 13.02; Resampled 3.79 / 8.53 / 7.86. `CROSS_SCALE_CONTEXT.txt` D2-F Finding B, exact. Accompanying FineWeb PPLs 12.47 / 12.66 / 12.71 for Dense / Resampled / Fixed, exact. **VERIFIED.**

**A21 — §5.3 / abstract, config-verified 1.2B passkey 0.01 / 0.93 / 0.79.** D2-F Finding D, exact. **VERIFIED.**

**A22 — §5.4.2 / abstract, Table 10, 3B passkey.** All fifteen cells checked against `PAPER_CONTEXT.txt` erratum E7: 8k 0.390/0.982/0.922, 0.042/0.746/0.636, 0.004/0.486/0.468, 0.000/0.146/0.142, 0.000/0.054/0.044; 16k 0.038/0.400/0.398, 0.040/0.498/0.400, 0.008/0.318/0.256, 0.000/0.114/0.046, 0.000/0.026/0.000; 30k 0.000/0.000/0.000, 0.000/0.048/0.088, 0.004/0.172/0.144, 0.000/0.052/0.020, 0.000/0.020/0.012. **VERIFIED — 15/15 (45 numbers) exact.**

**A23 — §5.4.3, Tables 10A and 10B, corrected NIAH multi-key.** All 27 EM cells and all 27 token-accuracy/floor pairs checked against the `RULER_CORRECTION.md` table. Exact, including the headline 8k/32 triple 0.100 / 0.268 / 0.280 against a 0.000 EM floor, and the 8k/32 Mixed token accuracy **0.842 against a 0.429 floor**. **VERIFIED — 54 numbers.** The claim *"Mixed beats Dense in all 9 context–budget cells"* is strictly true in all nine, including 30k/60 (0.032 vs 0.000). The §5.4.4 variable-tracking null — 0.000 everywhere except M→D20 at 8k/budget 8 = 0.008 — also matches. (See §4 for a caveat about margin size in the 30k cells.)

**A24 — §5.5, Table 11 and its summary statistic.** All 18 cells at budget 0.125 match `PAPER_CONTEXT.txt` §1 8k block. I recomputed the full distribution of Mixed-vs-Dense relative reductions: 0.315, 0.474, 1.45, 1.70, 1.85, 1.855, 4.039, 4.127, **4.43, 4.53**, 5.795, 5.997, 6.217, 6.594, 6.622, 10.12, 13.07, 13.32. Median = (4.43 + 4.53)/2 = **4.48%**; min 0.315% (FineWeb sliding); max 13.32% (arXiv MoBA). The draft states *"median reduction is 4.48%, ranging from 0.31% to 13.32%"*. **VERIFIED to three significant figures.** This is an impressive recomputation on the authors' part; the median is not stated anywhere in the evidence base.

**A25 — §5.5, 16k FineWeb comparison.** Full attention 11.180 / 10.924 / 10.975; H2O at 25% 10.476 / 10.528 / 10.459. `PAPER_CONTEXT.txt` §1 16k block, exact. **VERIFIED.**

**A26 — §5.6.1, Table 12, 16k dense-arm arXiv.** 365M 24.701 → 27.482 (both n = 5, from D5-C); 1.2B 16.674 → 18.572; 3B 13.989 → 15.553. `CROSS_SCALE_CONTEXT.txt` D4(b) ONSET block. **VERIFIED.**

**A27 — §5.6.3, Tables 13A/13B, seed-43 365M.** All eight arXiv/PG19 Dense and Mixed ratios and their absolute values match `G2_RESULT.md`, including Dense arXiv 1.000/0.805/0.916/**1.170**/**1.525** and Mixed 1.000/0.758/**0.744**/0.832/0.988. Verified sub-claims: (i) Mixed's minimum falls at top-k 60 on arXiv (0.744), FineWeb (0.703), and PG19 (0.744) ✓; (ii) the replication control — G2's Mixed arXiv full attention 40.086 versus the published 38.924 — is a **2.99%** offset, matching the draft's "3.0%" ✓; (iii) the re-measured Mixed ratios agree with the published n = 2 ratios within 0.005 in all eight shared cells ✓. **VERIFIED.** The draft's decision to scope the resulting anneal claim to PG19 only, because the arXiv Dense value comes from a different measurement family, is the correct and conservative handling.

**A28 — §5.6.2, Table 14 and the 1.2B PG19 anomaly.** 365M train-30k Dense arXiv 14.723 → 17.893 = **21.53%** ✓ (draft: 21.5%); PG19 27.108 → 30.865 = **13.86%** ✓ (draft: 13.9%). 1.2B train-30k PG19 65.112 / 64.454 / 64.747 against Mixed 19.832 and M→D20 18.794. `CROSS_SCALE_CONTEXT.txt` D4(b) B2, exact. **VERIFIED.**

**A29 — §5.6.3, Table 15, train-8k / eval-30k full attention.** All eleven rows checked against D4(c): 365M 38.924 / 35.169 / 36.769 (arXiv), 30.684 / 28.716 / — (FineWeb), 67.867 / 63.450 / 73.462 (PG19); 1.2B and 3B rows all exact. Derived claims: 63.450 vs 73.462 = **13.63%** reduction ✓ ("13.6%"); 35.169 vs 36.769 = **4.35%** ✓ ("4.3%"); 3B PG19 63.269/43.273 = **+46.2%** ✓. The summary *"M→D20 is 6–10% better than Mixed at 365M, but 17–70% worse at 1.2B and 7–74% worse at 3B"* reproduces from the table. **VERIFIED.**

**A30 — §5.7, Table 16 and the paired-seed counts.** All seven n = 5 PG19 rows match `PAPER_CONTEXT.txt` Section 11 exactly. Row-population claims recomputed by hand from Section 11: **31 data rows** (arXiv 8, FineWeb 8, PG19 15), of which **7 are n = 5 and 24 are n = 4** — exactly as the draft states. Loose-budget count: of the 15 rows at top-k 120 or 240, Mixed is better in **11** (all 4 FineWeb, all 7 PG19; none of the 4 arXiv). Tight-budget count: of the 16 rows at top-k 30 or 60, Dense is better in **15**, the sole exception being PG19 Quest-60 at +0.2%. **VERIFIED — 11/15 and 15/16 both confirmed.** *(Credit, and this is significant: `CROSS_SCALE_CONTEXT.txt` D5-D asserts "10 of 12" and "13 of 14" and separately claims "the table has 32 data rows, not 31". **All three of those source statements are wrong**, and the draft is right in all three. This is direct evidence that the draft's §7.9 "recompute every count from cell-level tables" discipline is real and was actually executed.)*

**A31 — §5.8, pattern-seed noise floor.** 37 pooled RULER cells, median absolute difference 3.10%, maximum 19.14%, Fixed-vs-Resampled medians 3.56% and 4.05%. `CROSS_SCALE_CONTEXT.txt` D2-E, exact. **VERIFIED.**

**A32 — §7.5–§7.8, validity numbers.** Position-bin reconciliation 26.860 / 19.421 / 33.801 at 0.000% error (`PAPER_CONTEXT.txt` Section 12) ✓; 12-versus-24-window sampling stability (Section 9), including the 3B PG19 n = 12 table quoted in §5.6.1 — full attention 66.328 / 43.636 / 63.266 and top-k 15 43.671 / 31.935 / 33.167 ✓; §7.8 serial throughput triple 47,794 / 47,889 / 47,919 with a spread of (47919.53 − 47794.44)/47794.44 = **0.262%**, matching "below 0.3%" ✓. Table 1's arm-availability matrix reproduces `CROSS_SCALE_CONTEXT.txt` D1-A cell for cell, including the starred 1.2B/8k Fixed n = 3 and Resampled n = 2. **VERIFIED.**

## 3.2 Mismatches

### **M1 — Table 10A caption misstates the sample size for the 30k rows. (MISMATCH)**

**Draft, line 470:** *"Table 10A. Corrected 3B NIAH multi-key exact match, averaged over five depths with **50 examples per depth**."* The table spans 8k, 16k **and** 30k.

**Evidence:** `PAPER_CONTEXT.txt` Section 4's own preamble states the 30k evaluations were halved — *"(RULER 50→25, passkey 100→50)"* — and every 30k `niah_multikey` row in the digest (lines 332–346) carries **`n 25`**, against `n 50` for the 16k rows (lines 292–299). The correct caption is 50 per depth at 8k and 16k, **25 at 30k**.

**Severity:** moderate, and specifically damaging because the 30k NIAH cells carry the smallest margins in the paper. At 30k/120, Mixed 0.008 versus Dense 0.000 is a difference of **one single correct example out of 125**, not out of 250. The draft's own §4.4 (line 212) correctly documents the analogous halving for passkey — *"100 examples per depth at 8k and 16k, and 50 at 30k"* — so the authors knew about the halving and failed to propagate it to NIAH. The error is inherited from `RULER_CORRECTION.md` line 46, which also says "n = 50 per depth" globally, but the digest overrides it and the draft's §7.9 discipline required checking.

### **M2 — Table 4C's 30k row silently drops one third of the eligible cells. (MISMATCH)**

**Draft, Table 4C:** `| 30k, far out of training span | 10/20 | +0.8% | −15.1% |`

**Evidence:** the 30k selector sweep in `PAPER_CONTEXT.txt` §1 contains **30** sparsified cells, not 20: five selectors × two budgets × **three** corpora (arXiv, FineWeb, **PG19**). Enumerating Dense versus Mixed: arXiv 8 Mixed wins, FineWeb 2, **PG19 7** (h2o-60 26.193 < 26.578; h2o-30 25.836 < 26.293; moba-60 34.137 < 41.550; moba-30 30.870 < 31.012; quest-60 32.403 < 36.028; sink-30 25.102 < 25.460; sliding-30 25.124 < 25.471). The complete count is **17/30**, not 10/20. The "Best cell −15.1%" figure (arXiv MoBA-60, 16.213/19.100 = −15.12%) confirms the omission: with PG19 included the best cell is **MoBA-60 at −17.8%** (34.137 vs 41.550).

**Severity: this is the most serious finding in the audit**, and it is serious for a reason the authors will not expect: **the omission works against them.** Including PG19 moves the 30k win rate from 50% to 57% and improves the best cell. There is no evidence of motivated selection. But an unexplained, unlabelled 20-of-30 denominator in a table whose caption explicitly promises *"Contexts are not pooled"* is exactly the kind of thing that destroys reviewer trust in a paper whose entire pitch is numerical discipline. The row must either include PG19 or state in the caption that PG19 is excluded and why.

### **M3 — The strict-Pareto count of 34 is an undercount, for the same reason. (MISMATCH)**

**Draft:** *"Across the evaluated frontier, **34** Mixed configurations strictly dominate Dense at full attention … The remaining **30** strict wins are out of span."*

**Evidence:** 34 = 4 (in-span PG19) + 10 (16k FineWeb) + 20 (30k arXiv + FineWeb). The ten 30k **PG19** Mixed cells all beat the Dense full-attention baseline of 66.100 — the worst of them, MoBA-60 at 34.137, is a 48.4% improvement — at 1.33–1.47× throughput. They are strict Pareto wins by the draft's own definition and are simply absent. The correct totals are **44 strict wins, 40 of them out of span**.

**Severity:** moderate. Same root cause as M2 (the frontier analysis appears to have been run on a two-corpus 30k slice), same direction (understates the paper's own result), same fix.

### **M4 — Abstract overgeneralises the full-attention anneal penalty to 3B. (MISMATCH / OVERSTATEMENT)**

**Draft, abstract:** *"severe at full attention (38–126%) **at 1.2B and 3B**."* Repeated in §10: *"38–126% at full attention."*

**Evidence:** the interval 37.7%–126.5% is derived entirely from the **1.2B, train-8k, eval-30720, M→D10-versus-Mixed** cells (A15 above). The corresponding 3B quantity is M→D20 versus Mixed at 30k full attention, from Table 15: arXiv 27.280/21.872 = **+24.7%**; FineWeb 33.861/19.465 = **+74.0%**; PG19 63.269/43.273 = **+46.2%**; Gutenberg 17.169/16.058 = **+6.9%**; PubMed 21.616/15.190 = **+42.3%**. The 3B range is **6.9%–74.0%**, of which **four of five corpora fall outside the stated 38–126% band**, and the Gutenberg value is an order of magnitude below the stated floor. The claim as written is not supportable for the 3B tier.

**Fix (no new runs):** state the band per scale — "37.7–126.5% at 1.2B (M→D10) and 6.9–74.0% at 3B (M→D20)" — and note that the two are different arms as well as different scales.

## 3.3 Unverifiable

**U1 — "the 3B Resampled training terminated at step 19,250, versus 100,000 steps."** (§1 line 40; Table 2 footnote line 113; §8 line 861; §9 line 902.) Neither `PAPER_CONTEXT.txt` nor `CROSS_SCALE_CONTEXT.txt` contains "19,250", "19250", or any step count for this arm. `CROSS_SCALE_CONTEXT.txt` states only that the 3B Resampled arm *"was TRAINED but has ZERO EVAL ROWS"*. The figure appears in earlier drafts in the same directory (`DRAFT_gpt_v2.md`, `DRAFT_gpt_v4.md`, `DRAFT_opus_v3.md`) and so is presumably real, but it is **not in the provided evidence base**, and the derived "approximately fivefold training-budget mismatch" depends on it. Not a fabrication allegation — an unsourced number that a correctness-weighted reviewer will ask you to cite.

**U2 — "§7.4: 15 TSVs covering multi-key at 8k, 16k and 30k and multi-value and variable tracking at 8k for each of the three arms."** The count is arithmetically coherent (5 task–context combinations × 3 arms) but `RULER_CORRECTION.md` does not state a file count or enumerate the TSVs. Low severity; add the manifest to an appendix.

## 3.4 Credits — places where the draft is more accurate than its own evidence briefs

I record these because they materially affect my confidence in the parts of the paper I could not independently recompute.

1. **§5.7's 11/15 and 15/16** are correct; `CROSS_SCALE_CONTEXT.txt` D5-D's "10 of 12" and "13 of 14" are wrong (A30).
2. **§5.7's "31 rows, 24 with n = 4"** is correct; D5-D's assertion that "the table has 32 data rows, not 31" is wrong (A30).
3. **§5.3's +7.90%** matches the D2-B cell table; D2-G's prose "+7.11%" does not (A19).
4. **§5.4.2's "strictly exceeds Dense in 14 of 15 … and ties it in the fifteenth"** is a strictly more precise statement than E7(a)'s "Mixed ≥ Dense in 14 of 15 cells", which understates — Mixed is ≥ Dense in **all 15**.

---

# 4. OVERSTATED CLAIMS

**O1 — "The underlying deployment-robustness effect agrees quantitatively across scale." (Abstract.)**
What the data support: the FineWeb top-k 4 degradation ratio is 1.732 / 1.743 / 1.743 (Dense) and 1.318 / 1.275 / 1.317 (Mixed) at 365M / 1.2B / 3B — a genuinely striking agreement in **one corpus at one budget**. The PG19 counterpart already spreads 1.829 / 1.949 / 1.882 and 1.307 / 1.320 / 1.330, and the 1.2B and 3B points are each a **single seed**, so "quantitative agreement" is being asserted between two unreplicated point estimates and one n = 5 mean. Supportable statement: *"the ratio is close to invariant on FineWeb and within roughly 7% on PG19; the 1.2B and 3B values are single-seed and no across-seed interval is available at those scales."* The draft's §5.1 sentence *"The agreement is quantitatively close"* is fine; the abstract's is not.

**O2 — "Mixed beats Dense in 38 of 42 in-span sparsified cells at matched throughput." (Abstract, contribution list, §10.)**
The number is correct (A11). The problem is that it appears **three times without its companion**, while "3 of 10 at 16k" appears only once, buried in Table 4C. §5.1.1 itself says *"These contexts cannot be aggregated into a single headline count"* — and then the abstract and conclusion deploy exactly one of the three as a headline count. Supportable statement: *"38 of 42 in span; 3 of 10 at 16k; 17 of 30 at 30k"* (using the corrected M2 figure). A reader who sees only the abstract will form a materially wrong impression of the 16k stratum.

**O3 — "At 3B, corrected NIAH multi-key independently corroborates passkey: Mixed beats Dense in all 9 context–budget cells." (§10; abstract variant.)**
Literally true (A23). But three of the nine cells are at 30k where, per M1, n = 25 per depth, and the margins there are 0.032 vs 0.008, 0.032 vs 0.000, and 0.008 vs 0.000 — i.e. **one to three examples out of 125**. The word "independently" also deserves scrutiny: passkey and NIAH multi-key are different tasks but come from the same RULER harness, the same single training seed, and the same prompt pipeline, so a harness-level or prompt-level artifact would affect both. Supportable statement: *"Mixed exceeds Dense in all nine cells; the 8k and 16k margins are substantial (up to 0.268 vs 0.100), while the three 30k margins are within one to three examples of the floor."* Also worth remarking on, and currently unremarked: in Table 10B the **token-accuracy floor at 30k/120 varies by arm** (0.110 / 0.308 / 0.391) rather than sitting near the ~0.42 seen elsewhere, which means the "matched floor" is not arm-invariant in that row and the floor-subtraction argument is weakest exactly where the paper needs it most.

**O4 — "at matched budgets … representative 8k perplexity-per-speed exchange rates are 3–6× cheaper." (§10.)**
The Table 4B cells span **2.3× to 6.2×**, with three of the seven cells below 3×. "3–6×" is not the observed range; it is the range after dropping the three least favourable cells. The draft's §5.1.1 wording — *"approximately 3–6× in the representative positive-cost cells"* — is defensible because it says "representative"; the conclusion drops that qualifier. Additionally, the **6.2× endpoint is a rounding artifact**: it is 0.31/0.05, computed from two-decimal rounded values, where the unrounded ratio is 0.306/0.0535 = **5.7×**. Inherited from `COST_QUALITY_FRONTIER.md`, but a reviewer will find it, and in a paper this fastidious it is a jarring lapse. Supportable statement: *"2.3–5.7× across the seven measured cells."*

**O5 — "the M→D10 penalty is already 18.0% on arXiv, 27.8% on FineWeb and 29.8% on PG19." (§5.2.)**
Verified (A15), but the surrounding prose presents this as a general property of terminal dense annealing. Every one of those numbers is **1.2B only, train-8k only, evaluated at 30,720 only, M→D10 only**. The evaluation length is out of the training span, which is exactly the regime the paper elsewhere insists must be labelled as confounded with length generalisation (§5.6, Appendix B: *"Keep 8k frontier claims separate from 16k and 30k"*). The paper's own reporting checklist is being violated by its own §5.2. Supportable statement: prefix with the conditioning, i.e. *"for the 1.2B train-8k models evaluated at 30k, the M→D10-versus-Mixed penalty is …"*.

**O6 — "A longer terminal sparse phase improves recovery at all 9 budgets, but its ceiling remains below sparse-majority training." (Abstract.)**
The 9/9 monotonicity is real (A4). What is not stated at the same volume is that this entire dose–response rests on **two checkpoints, D→M10 and D→M20, at one scale, with one seed each**. §5.8 establishes a median 3.10% and maximum 19.14% cell-level difference attributable to mask seed alone; several of the D→M10-to-D→M20 gaps (0.03 → 0.17, 0.18 → 0.33) are small enough that a reader is entitled to ask whether they clear that floor. The draft does say "single-seed" in §5.2 and §8, but the abstract states the dose response as an established regularity. Supportable statement: add "(single seed per arm)" inside the abstract sentence, and cross-reference the §5.8 noise floor at the point of claim rather than 4,000 words later.

**O7 — "Static sparse exposure explains part of the robustness effect. Per-step resampling adds a further directional advantage." (§10.)**
This is the correct, hedged form, and I note it approvingly. But contribution 5 in §1 says the Resampled arms *"substantially outperform"* Fixed, and the pooled median advantage is **+1.42%** — which is not "substantial" against a **3.56%–4.05%** median pattern-seed noise floor reported in §5.8 for the very same Fixed/Resampled pair. The ladder result (+0.41% → +7.90% as budget tightens) is the defensible version, because it is a *trend across a conditioned ladder* rather than a level difference. Supportable statement: drop "substantially" from contribution 5; lead with the ladder gradient, not the omnibus median.

**O8 — "At 365M, M→D20 instead outperforms both Mixed and Dense under full attention on PG19 (63.450 against 73.462 and 67.867)." (Abstract.)**
§5.6.3 handles this carefully — it flags that 73.462 comes from the seed-43 G2 family while 67.867 is the published n = 2 Mixed value, and that the two families differ by 3.0% on a matched arm — and it correctly refuses to make the arXiv version of the claim. The abstract states the three-way comparison flatly and defers the caveat to a parenthetical pointer. Given that the measured cross-family offset (3.0%) is comparable to a portion of the claimed margin, the caveat belongs in the sentence.

**O9 — §9, "What Would Most Strengthen This Work".**
Eight of the nine items require new training runs (items 1, 2, 3, 4, 5, 6, 8, and the retraining half of 9). Under a permanently closed compute budget these are not strengthening actions; they are a list of things that will never happen, presented in the imperative. As written the section reads as the authors conceding the paper is preliminary. It should be reframed as *"Limits of what these checkpoints can establish, and what a future study would need"* — same content, correct modality.

---

# 5. CITATION CHECK

I checked all fourteen references against my knowledge of the literature. **I found no reference I believe to be fabricated, and none I believe to be misattributed.** Two notes on precision, and one on completeness. I distinguish clearly below between "confirmed", "cannot confirm", and "believe false" — nothing falls in the last category.

**Confirmed correct (authors, venue, year, and identifiers all consistent with my knowledge):**

- **[1]** Child, Gray, Radford, Sutskever, *Generating Long Sequences with Sparse Transformers*, arXiv:1904.10509, 2019. ✓
- **[2]** Beltagy, Peters, Cohan, *Longformer*, arXiv:2004.05150, 2020. ✓
- **[3]** Zaheer et al., *Big Bird*, NeurIPS 33, 2020. ✓
- **[5]** Tang, Zhao, Zhu, Xiao, Kasikci, Han, *Quest*, ICML 2024. ✓ Author list and venue both correct.
- **[7]** Srivastava, Hinton, Krizhevsky, Sutskever, Salakhutdinov, *Dropout*, JMLR 15:1929–1958, 2014. ✓ Page range correct.
- **[8]** Huang, Sun, Liu, Sedra, Weinberger, *Deep Networks with Stochastic Depth*, ECCV 2016, pp. 646–661. ✓
- **[9]** Bengio, Louradour, Collobert, Weston, *Curriculum Learning*, ICML 2009, pp. 41–48. ✓
- **[10]** Kirkpatrick et al., *Overcoming Catastrophic Forgetting*, PNAS 114(13):3521–3526, 2017. ✓ Volume, issue and pages all correct.
- **[11]** Su, Lu, Pan, Murtadha, Wen, Liu, *RoFormer*, arXiv:2104.09864, 2021. ✓
- **[12]** Chen, Wong, Chen, Tian, *Positional Interpolation*, arXiv:2306.15595, 2023. ✓
- **[13]** Hsieh et al., *RULER*, COLM 2024. ✓ COLM is the correct venue; many papers miscite this as a NeurIPS or arXiv-only work, and the draft gets it right.
- **[14]** Bai et al., *LongBench*, ACL 2024. ✓

**Imprecise but not wrong:**

- **[4]** Zhang et al., *H2O*, cited as arXiv:2306.14048, 2023. Authors and identifier are correct. However, H2O was **published at NeurIPS 2023**, and citing the preprint for an archivally published paper is a style defect that a picky reviewer will flag — particularly since [3], [5], [13], and [14] are all cited by venue. Recommend citing the NeurIPS 2023 version.
- **[11]** Same issue in the other direction: RoFormer was subsequently published in *Neurocomputing* (2024). The arXiv citation is standard practice for this paper and I would not require a change, but note the inconsistency with the treatment of [4].

**Cannot confirm (explicitly not an allegation of falsity):**

- **[6]** Lu et al., *MoBA: Mixture of Block Attention for Long-Context LLMs*, arXiv:2502.13189, 2025. The paper is real, the title and first author are as I know them, and the identifier is consistent with a February 2025 submission. I cannot verify the exact arXiv number to the digit from memory with the confidence I have for the older references. **I have no reason to believe it is wrong** and I am not flagging it as an error — I am flagging it as the one entry I could not check to the same standard. The authors should verify the identifier before submission.

**Completeness gap.** The paper's central conceptual claim — that training-time stochastic graph perturbation confers deployment-time robustness — is positioned against dropout [7], stochastic depth [8], and curriculum learning [9]. That is a reasonable framing, but there is no citation to the **sparse-attention-training** literature specifically: no LM-Infinite, no StreamingLLM, no Native Sparse Attention, no MInference, no DuoAttention. Several of these directly address train/deploy attention mismatch and at least one would be identified by a NeurIPS reviewer as prior art for the paper's framing. This is a related-work omission, not a citation error, but it is the single most likely source of a "novelty already covered" objection. Adding them costs nothing and requires no new experiments.

---

# 6. STRUCTURAL / PRESENTATION ISSUES

**S1 — §5.1.1 is misplaced and mislabelled.** The cost–quality frontier is, by the authors' own framing, the answer to research question 4 of 4 (§1) and the paper's principal "why should a practitioner care" argument. It is currently a **sub-subsection**, wedged between §5.1 and §5.2, numbered as if it were an aside about §5.1. Promote it to §5.2 (or better, to its own top-level results section) and renumber. As it stands, a skimming reviewer will read the section number and conclude it is a minor addendum.

**S2 — Method detail is deferred rather than provided, and §4.1 says so explicitly.** Appendix B instructs the authors to *"Mark optimizer, tokenizer, data mixture, and unrecorded mask implementation details as undocumented rather than inferring them."* This is intellectually honest and I respect it. It is also, at a correctness-weighted venue, a reproducibility gap that will be raised: block size, top-k semantics, which layers carry the mask, whether the mask is causal-block or arbitrary-block, and whether resampling is per-step or per-microbatch are all load-bearing for interpreting Fixed-versus-Resampled. The draft states B = 64/128/240 at 8,192/16,384/30,720 (consistent: 30720/128 = 240), which pins the block size at 128 by implication but never says so. **No new training is required to recover any of this** — it is in the training configs and the launch scripts. Recovering and stating it would close the single largest non-numerical objection to the paper.

**S3 — Table 1's availability matrix is incomplete in a way that matters.** Table 1 has columns for 365M/8k, 365M/30k, 1.2B/8k, 1.2B/30k and 3B. `CROSS_SCALE_CONTEXT.txt` D1-A also documents a **365M/train-16k family with n = 5 for Dense, Mixed, and M→D20 and n = 3 for M→D10** — and §5.6.1's Table 12 uses exactly those cells (arXiv 24.701, n = 5). A reader who checks Table 12 against Table 1 will conclude the 16k data came from nowhere. Add the column.

**S4 — Redundancy is high enough to cost the paper credibility.** The 38/42 result appears in the abstract, in the contribution list, in §5.1.1, and in §10. The anneal-asymmetry summary appears in the abstract, in contributions 2–3, in §5.2, in §6, and in §10. The n = 1 disclaimer appears at least six times. The cumulative effect is a paper that feels like it is arguing rather than reporting, and it costs roughly a page and a half that would be better spent on S2. Adopt a rule: each result is stated once in the abstract, once at its point of measurement, and once in the conclusion, and nowhere else.

**S5 — The figure programme is described but not delivered, and one figure is actively harmful.** Appendix A contains eleven captions; no figures appear inline in the body. Two specific issues. First, **Figure 7 renders a retracted artifact.** The caption says the renderer *"reads the invalid concurrent measurements that produced the spurious 2.4× arm difference"* and that it *"must not support any scientific claim"*. Shipping a figure whose caption disowns it is a gift to a hostile reviewer; move it to a supplementary "known-bad outputs" appendix or delete it and describe the artifact in prose. Second, the paper has **no figure showing the anneal-asymmetry result**, which is its most novel contribution — Figures 1–6B, 8–10 cover robustness, context scaling, position decay, selector transfer, seeds, RULER, sampling, passkey, and the 365M U-curve, and Figure 11 covers the frontier. The recovery-fraction ladder from Table 5 (D3-B) would make an excellent figure and requires no new data.

**S6 — The reader has no signposting through nineteen numbered tables.** Tables run 1, 2, 3, 4, 4A, 4B, 4C, 5–10, 10A, 10B, 11–13, 13A, 13B, 14–19. The lettered suffixes indicate tables added late, and the numbering now obscures rather than aids. Renumber sequentially, and add a one-paragraph "roadmap of the evidence" at the head of §5 stating which scale, which arms, and how many seeds underlie each subsection. This is currently only recoverable by cross-referencing Table 1 against each subsection by hand.

**S7 — §6 (Interpretation) and §10 (Conclusion) substantially restate §5.** §6 is where the paper could do its most valuable work — proposing and adjudicating mechanisms for why majority-regime dominates final-phase — and instead it largely paraphrases results. In particular, §6's selection-agnosticism hypothesis is interesting and is supported by Table 8's clean Dense (8.87/26.31/26.66) > Fixed (6.02/14.92/13.02) > Resampled (3.79/8.53/7.86) ordering, but it is asserted rather than developed.

**S8 — The `niah_*` compiler bug deserves a short methods box, not just a narrative.** §5.4.3 and §7.4 describe the floor/real confusion in prose. Given that a previous reviewer concluded from it that the retrieval result was fabricated, and given that `CROSS_SCALE_CONTEXT.txt` still carries the erroneous version, the paper's own defence against that misreading should be a compact, self-contained figure or box — the two-column real-versus-floor comparison from `RULER_CORRECTION.md` — placed *at* §5.4.3 rather than distributed across §5.4.3, §7.4, and Appendix B. This is the single highest-leverage presentational change in the paper, because it pre-empts the most damaging possible reviewer error.

---

# 7. TOP 5 FIXES

Ranked by marginal effect on acceptance probability. **All five are executable on existing evaluation data with zero new training runs.**

### **Fix 1 — Repair the frontier cell populations (M2, M3) and re-run the frontier analysis over all three 30k corpora.**
Recompute Table 4C's 30k row over the full 30-cell population (→ 17/30, best cell −17.8%) and the strict-Pareto count over all corpora (→ 44 total, 40 out of span), or else state explicitly in the caption that PG19 is excluded and why. **Why first:** this is the only finding in the audit that a correctness-weighted action editor would treat as blocking, it is in the paper's newest and least-vetted section, and it takes under an hour. It also *improves* the reported result, which makes it a rare zero-cost fix. Requires only the existing `PAPER_CONTEXT.txt` §1 30k table.

### **Fix 2 — Correct the sample sizes and per-scale ranges that the audit found wrong (M1, M4), and re-derive the two headline ranges from unrounded values (O4).**
Specifically: Table 10A's caption becomes "50 examples per depth at 8k and 16k, 25 at 30k"; the abstract's "38–126% at 1.2B and 3B" becomes two per-scale, per-arm bands (1.2B M→D10: 37.7–126.5%; 3B M→D20: 6.9–74.0%); the exchange-rate headline becomes "2.3–5.7×" computed from unrounded rates rather than "3–6×" with a 6.2× endpoint that is a rounding artifact. **Why second:** these are the remaining discrepancies an auditing reviewer will find, and in a paper whose entire credibility rests on numerical discipline, each one found is disproportionately costly. Fixing them converts the audit from "three mismatches" to "clean", which is the difference between borderline and accept at TMLR.

### **Fix 3 — Recover and state the mask implementation from the existing training configs (S2), and complete Table 1 (S3).**
Block size, layer coverage, top-k semantics, causal-block structure, and the resampling granularity (per-step versus per-microbatch) are all recorded in the run configs; §4.1 currently declines to state them. Add the 365M/16k and 1.2B/16k columns to Table 1 so that Table 12 has visible provenance. **Why third:** this is the largest remaining *non-numerical* objection, it is the one thing every reviewer at every venue will ask for, and it costs a config-file read. The Fixed-versus-Resampled contrast is uninterpretable without knowing what "resampled" means operationally.

### **Fix 4 — Rebalance the abstract and conclusion so that each headline count carries its companion strata (O1, O2, O3, O6, O8).**
Concretely: pair "38 of 42 in span" with "3 of 10 at 16k, 17 of 30 at 30k" everywhere it appears; move the single-seed qualifier *inside* the anneal-asymmetry sentence rather than three paragraphs later; move the cross-family provenance caveat *inside* the 365M PG19 sentence; qualify "agrees quantitatively across scale" as corpus- and budget-specific; and note that the three 30k NIAH margins are within one to three examples of the floor. **Why fourth:** the body of the paper is already honest about all of these — this is purely a matter of propagating the body's own caveats upward into the two sections reviewers actually read closely. It converts the most likely "the abstract oversells" objection into a non-issue at the cost of about eighty words.

### **Fix 5 — Restructure: promote §5.1.1, reframe §9, retire Figure 7, add the RULER correction box and an anneal figure (S1, S5, S8, O9).**
Promote the cost–quality frontier to a top-level results section. Rewrite §9 from an imperative to-do list into "what these checkpoints cannot establish and what a future study would require", so that it reads as scoping rather than as a confession. Move Figure 7 to a supplementary known-artifacts appendix. Add a compact real-versus-floor box at §5.4.3 so the NIAH correction is self-contained and pre-empts the exact misreading a previous reviewer made. Add a recovery-fraction figure from the existing Table 5 / D3-B data so the paper's most novel result finally has a picture. **Why fifth:** individually cosmetic, collectively they change the paper's read from "careful but preliminary" to "careful and complete", which is precisely the axis TMLR scores on.

---

## Summary judgement

A rigorous, self-auditing, and unusually honest measurement study whose numbers I could verify at a rate of 27 clean out of 32 sampled, with three genuine mismatches — all in the newest section, all correctable from existing data, and two of which understate rather than overstate the authors' own result. Its two most novel contributions are single-seed and single-scale, which caps it below the bar at an impact-weighted conference. At TMLR, where correctness is the bar and significance explicitly is not, it should be accepted after the five fixes above.

**Final: 6.5 / 10, borderline lean accept. Recommend TMLR.**
