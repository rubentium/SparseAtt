# Review of `DRAFT_opus_v3.md`

## A. VERDICT

**Reject.** The underlying study contains several potentially valuable observations, especially the three-scale in-span degradation ratios and the 3B held-out-selector result, but this manuscript is not submission-ready. The headline “majority of pretraining” claim is substantially stronger than the single-scale, single-seed schedule comparison licenses; the primary mechanism statistic illegally pools train-8k and train-30k models; and multiple statements about coverage, seeds, monotonicity, and the 365M 30k evidence are factually wrong. The manuscript is also structurally incomplete: many load-bearing tables and sections it cites do not exist in the draft. **I found no occurrence of either known fabricated quantity and no clearly invented table entry, but I did find unsourced, misattributed, and incorrectly derived quantitative claims.** (`DRAFT_opus_v3.md:L9-L19, L408-L414, L577-L610`; `CROSS_SCALE_CONTEXT.txt:L9-L13, L222-L363, L663-L779, L1004-L1027`.)

## B. BLOCKERS

### B1. The advertised study size incorrectly applies a 365M/1.2B accounting total to the three-tier study

> “approximately 31,500 evaluation rows spanning 90 distinct (scale, training context, arm, seed) training identities”

The 31,548-row/90-identity accounting belongs to `full_eval_digest_v3.txt`, which contains **365M and 1.2B only and zero 3B rows**. The 3B campaign is separate and adds Dense, Mixed, and M2D20 identities. Thus neither “31,500 rows” nor “90 identities” is a valid total for the claimed three-tier study; the true all-tier row total is **unverifiable from the provided files**, and the identity total cannot remain 90 after adding the three 3B identities. The later “one evaluation row out of 31,548” statement has the same scope error. (Offending text: `DRAFT_opus_v3.md:L9, L269`; ground truth: `CROSS_SCALE_CONTEXT.txt:L9-L13, L31-L33, L115-L116`; 3B identities: `PAPER_CONTEXT.txt:L1-L4`.)

**Required fix:** scope 31,548 rows and 90 identities explicitly to the 365M/1.2B digest, then recompute the all-tier totals from raw manifests or report the 3B campaign separately without a global total.

### B2. The primary mechanism statistic pools train-8k and train-30k models

> “across 62 fully-conditioned, seed-clean matched conditions at 365M and 1.2B, 58 favour resampling, median +1.42%”

> “pooled over all seed-clean strata”

The 62 cells combine 365M/train-8k with 365M/train-30k and 1.2B/train-30k rows. The source table explicitly contains all three training-context strata. This violates the required train-context separation and makes the pooled median and pooled budget ladder inadmissible. (`DRAFT_opus_v3.md:L15, L63, L593, L645`; `CROSS_SCALE_CONTEXT.txt:L222-L291, L297-L359`.)

**Required fix:** delete the cross-training-context median and pooled curve. Report train-8k and train-30k results separately, with separate counts, medians, and budget ladders. Do not describe the resulting split analyses as one 62-cell estimate.

### B3. The paper falsely says that no measured 365M results exist at evaluation length 30,720

> “All 365M results at an evaluation length of 30,720 are marked *pending* in this draft. No such value appears anywhere in the paper”

> “Every 30,720 row in the pre-existing evidence base is 1.2B”

These claims are false. Existing 365M/train-8k/eval-30,720 rows include Mixed and M→D20 on arXiv, FineWeb, and PG19; for example, dense-deployment PPL is 38.924/35.169 on arXiv, 30.684/28.716 on FineWeb, and 67.867/63.450 on PG19. What is missing is the **365M Dense arm**, not all 365M coverage. (`DRAFT_opus_v3.md:L275, L287, L527, L555, L610`; `CROSS_SCALE_CONTEXT.txt:L188-L190, L1004-L1027, L1173-L1177`.)

**Required fix:** consistently state “the Dense anchor and seed-matched Dense/Mixed comparison are missing.” Retain and report the already measured sparse-arm rows; remove every assertion that all 365M 30,720 values are pending or absent.

### B4. The 1.2B seed inventory is wrong

> “Every 1.2B arm is n = 1 training seed except Mixed (n = 2)”

M→D10 and M→D20 each have seeds 42 and 43, hence n=2. Fixed has labels 42/9002/9003 and Resampled 42/9003, although these are pattern/configuration seeds and must not be presented as clean training replicates. (`DRAFT_opus_v3.md:L408`; `model_eval_coverage.txt:L58-L67, L74-L75`; `CROSS_SCALE_CONTEXT.txt:L61-L65, L133-L157`.)

**Required fix:** give the exact per-arm inventory and explicitly distinguish genuine training replicates from pattern/configuration seeds. Do not summarize the tier with a false blanket n=1 statement.

### B5. “Monotone in every stratum without exception” is contradicted by the source rows

> “the advantage rising monotonically … in every stratum separately and without exception”

At 1.2B/train-30k/eval-4096 under H2O, the Resampled-over-Fixed relative differences are +0.00% (2048), +0.10% (1024), +0.09% (512), and **−0.15%** (256): the effect does not grow monotonically as the budget tightens and reverses at the tightest budget. Even the 365M/train-8k ladder falls from +1.35% at dense deployment to +1.02% at budget 31 before increasing. (`DRAFT_opus_v3.md:L63, L593, L645`; `CROSS_SCALE_CONTEXT.txt:L324-L328, L301-L307, L361-L364`.)

**Required fix:** describe only the pooled descriptive trend or list which individual ladders are monotone. Remove “every stratum” and “without exception,” and show the negative cells.

### B6. The headline “majority sets robustness” conclusion is not identified by this design

> “Deployment-budget robustness is set by the **majority** of pretraining, not the final phase.”

The only reverse-anneal experiment is 1.2B/train-8k, with n=1 for each D→M arm, and it tests only 80/20 and 90/10 schedules. It does not test a 50/50 boundary or otherwise identify a “majority” threshold. Moreover, phase order is confounded with training time and with the learning-rate values encountered late in the shared schedule. The actual descriptive result is narrower: across the nine non-degenerate budgets, M→D recovery spans **0.56–0.96** (0.87–0.94 at seven budgets), while D→M spans **0.03–0.61**, with M→D above D→M at every tested budget. For the 20% arms specifically, M→D20 recovers 0.82–0.96 (giving back 4–18%), while D→M20 recovers 0.17–0.61; hence “costs 5–10% / buys 40–60%” is a typical-case gloss, not the full observed range. (`DRAFT_opus_v3.md:L119-L123, L13, L59, L623`; `CROSS_SCALE_CONTEXT.txt:L663-L669, L748-L779`.)

**Required fix:** retitle and reframe this as schedule path dependence under the tested 80/20 and 90/10 schedules. “Sparse-first retains more robustness than dense-first acquires” is supported; “the majority sets robustness” is not established.

### B7. The claimed full-attention-only regime boundary is false

> “A terminal dense anneal is therefore destructive **specifically and only at far-out-of-span full-attention deployment**”

> “under any sparsified deployment … the annealed model sits essentially on top of its never-annealed sibling”

Damage is largest at full attention, but it persists under sparse deployment. At 3B/train-8k/eval-30,720, M2D20 versus Mixed is 18.795 versus 16.053 on arXiv at budget 120 (+17.1%), 15.845 versus 12.897 on FineWeb (+22.9%), and 38.698 versus 31.465 on PG19 (+23.0%, n=24 windows). At budget 60 the respective penalties remain about +9.8%, +6.3%, and +10.3%. The 1.2B recovery table also contains M→D10=0.56 and M→D20=0.82 at budget 60, not “roughly 90%” for both arms under every sparse budget. (`DRAFT_opus_v3.md:L13, L61, L414, L589, L623`; `CROSS_SCALE_CONTEXT.txt:L760-L769, L1055-L1081`.)

**Required fix:** replace “only” and “any” with a graded claim: the penalty is catastrophic at far-out-of-span full attention and generally attenuates, but does not vanish, under sparsification. Report the corpus-specific sparse-budget penalties.

### B8. The RULER format-floor numbers are unverifiable from the supplied evidence and are not labelled as such at each use

> “Raw token accuracy … has a format floor of approximately 0.41–0.48”

The authoritative erratum says Section 8 is empty and that no EM/token-accuracy floor value is sourced from the digest. The draft admits these values come from run logs, but then repeatedly presents them without an inline “unsourced/run-log-only” label, contrary to its own reporting rule. (`DRAFT_opus_v3.md:L97, L159-L161, L370, L682-L684`; `PAPER_CONTEXT.txt:L580-L582, L706-L712`.)

**Required fix:** either add the underlying floor-control rows to the evidence package or mark every occurrence “run-log-only; unverifiable from provided files.” Do not cite the empty control section as evidence.

### B9. The manuscript is structurally incomplete and its load-bearing evidence is missing

The draft has Sections 1–8 only, yet repeatedly cites nonexistent Sections 9–11, §10.10, §5.1.6, §5.5, and §5.6. It also relies on absent Tables 5.14, 5.16, 5.20, 5.23, and 12. The central 62-cell mechanism result is therefore not actually shown in the paper. The draft also contains a pending-results table and promises future insertion of G2 measurements. (`DRAFT_opus_v3.md:L67, L95-L99, L209, L293, L430, L434, L521, L527, L577, L639, L670, L690`; actual section headings: `DRAFT_opus_v3.md:L25, L83, L103, L181, L301, L583, L600, L621`.)

**Required fix:** restore all missing sections/tables with stable numbering, or remove every reference and move the relevant evidence into the existing Results/Limitations sections. Remove the in-flight table from a submission draft.

## C. MAJOR ISSUES

### C1. The mechanism is misframed as resampling rather than sparse exposure plus an incremental resampling effect

> “Per-step resampling appears to be the active ingredient”

The configuration-verified passkey comparison is Dense 0.01, Fixed 0.79, Resampled 0.93 at native-full deployment. Most of the gain is already obtained by static sparse exposure; resampling adds a smaller increment. The selection-agnosticism gaps do place Fixed between Dense and Resampled, but they support “resampling adds robustness beyond exposure,” not “graph diversity, not sparsity, is what matters.” (`DRAFT_opus_v3.md:L593, L629`; `CROSS_SCALE_CONTEXT.txt:L587-L620`.)

### C2. The only multi-seed table is interpreted more strongly than its provenance permits

The paper calls the seven p-floor rows “not noise” and then says “in span” despite acknowledging that the source does not state evaluation length and that the `topk` semantics are unresolved. This table can establish the listed paired differences and their signs; it cannot safely establish an in-span budget law. (`DRAFT_opus_v3.md:L485-L491`; `PAPER_CONTEXT.txt:L655-L689`; `CROSS_SCALE_CONTEXT.txt:L1590-L1635`.)

### C3. The bootstrap statement is statistically wrong

> “Because only mean, standard deviation and n are available, t-based or bootstrap confidence intervals can be computed”

A parametric t interval can be computed from mean, standard deviation, and n. A nonparametric bootstrap interval cannot be reconstructed without the per-seed observations. The source explicitly says per-seed values are unavailable outside Section 11. (`DRAFT_opus_v3.md:L430`; `CROSS_SCALE_CONTEXT.txt:L121-L124`.)

### C4. Passkey counting and terminology are internally inconsistent

The Results say “Mixed ≥ Dense in 14 of 15 cells,” while the Conclusion says “15 of 15 cells (14 strict, 1 tie).” The raw aggregate table shows the safe statement: **14 strict wins and one tie; Mixed is never worse**. Also, “U-shaped depth profile” is misleading: the U-shape is principally across deployment budget, while depth mostly exposes recency effects. (`DRAFT_opus_v3.md:L358-L364, L627`; `PAPER_CONTEXT.txt:L752-L786`.)

### C5. The practitioner recommendation exceeds the evidence and ignores the 365M reversal

> “If you intend to deploy at full attention beyond your training span, do not anneal dense”

At 365M, M→D20 is better than Mixed in all three measured far-out-of-span dense-deployment cells, albeit without a Dense anchor. The recommendation is supported descriptively at 1.2B and 3B, not across the study. (`DRAFT_opus_v3.md:L631`; `CROSS_SCALE_CONTEXT.txt:L1173-L1203`.)

### C6. The position-binned result is selectively reported

The paper quotes Dense 244.458 versus M2D20 451.265 but omits Mixed 98.458 in the same 3B/train-8k/eval-30,720/FineWeb/final-bin/dense-deployment cell. Omitting the best arm obscures the full magnitude and structure of the anneal effect. (`DRAFT_opus_v3.md:L375`; `PAPER_CONTEXT.txt:L235`.)

### C7. Several internal quantitative/prose inconsistencies remain

The dispersion paragraph is syntactically incomplete (“versus ±0.072”) and omits the Dense value, which is ±1.063 on FineWeb budget 4; the PG19 values ±4.469 versus ±0.642 are correct. The mechanism endpoint is +7.11% in the Abstract/Interpretation but +7.90% in Figure 9, with no explanation of the different aggregation. (`DRAFT_opus_v3.md:L15, L427-L430, L593, L645`; `CROSS_SCALE_CONTEXT.txt:L631, L1510, L1515`.)

### C8. The efficiency appendix contradicts both the body and the current script

The body says the efficiency plot has been repointed; the appendix says the current routine still reads discarded data. The supplied script now calls `_load_serial_efficiency()` and asserts the arm null, so the appendix is stale. (`DRAFT_opus_v3.md:L389, L639`; `make_paper_figures.py:L617-L729`.)

## D. MISSING

1. **Show the central anneal-direction table.** The complete non-degenerate recovery values are the actual evidence for the headline: M→D10/M→D20 and D→M10/D→M20 at budgets 4, 8, 15, 16, 30, 31, 32, 60, and 64. Readers should not have to infer the result from a cherry-picked range. (`CROSS_SCALE_CONTEXT.txt:L748-L769`.)

2. **Show the 3B passkey aggregate table.** It cleanly demonstrates the retrieval budget curve: at 30k dense deployment all arms are 0.000 EM; budget 60 restores Mixed to 0.172 and M2D20 to 0.144 while Dense remains 0.004. At 16k, Mixed topk-64 is 0.498 versus 0.400 under dense deployment. (`PAPER_CONTEXT.txt:L752-L786`.)

3. **Report the already available 365M/train-8k/eval-30,720 sparse-arm rows.** They show a U-curve for Mixed and M→D20 even though the Dense anchor is absent. (`CROSS_SCALE_CONTEXT.txt:L1004-L1027`.)

4. **Report the pattern-seed control as an actual result, not only a promised absent section/figure.** Fixed-s1 versus Fixed-s2 has median absolute relative difference 3.10% and maximum 19.14%, comparable to the 3.56–4.05% resampling contrast on RULER. (`CROSS_SCALE_CONTEXT.txt:L563-L579`.)

5. **Show all three arms in the far-tail position result**, including Mixed 98.458, rather than only Dense and M2D20. (`PAPER_CONTEXT.txt:L235`.)

## E. SUGGESTIONS

1. Replace the title with a descriptive claim such as **“Sparse-First Schedules Retain More Attention-Budget Robustness Than Dense-First Schedules in a Single-Seed 1.2B Study.”** This states what was tested without inventing a majority threshold. (`CROSS_SCALE_CONTEXT.txt:L663-L779`.)

2. Organize Results by evidential strength: fully conditioned train-8k cross-scale ladders; 3B held-out selectors; 1.2B anneal direction; train-context-separated mechanism ablations; then pooled or provenance-limited analyses. (`CROSS_SCALE_CONTEXT.txt:L38-L55`.)

3. Replace categorical words—“set,” “only,” “any,” “not noise,” “active ingredient”—with effect sizes and scope labels. The paper is strongest when it reports observations rather than laws. (`DRAFT_opus_v3.md:L61, L487, L593, L623, L629`.)

4. Remove all pending experiments, stale figure specifications, and `[CITATION NEEDED]` placeholders before submission. (`DRAFT_opus_v3.md:L83-L101, L271-L299, L636-L690`.)

## F. VERIFIED-CORRECT

1. **3B held-out-selector transfer:** at 8k and budget 0.125, a sparse-exposure arm beats Dense in all 18 selector×corpus cells. Using Mixed specifically, the relative improvement is median **4.48%**, range **+0.31% to +13.32%**, and the median excess-degradation removal is **62.6%**. These derived values reconcile with the raw table. (`PAPER_CONTEXT.txt:L10-L75`; conditioned summary: `CROSS_SCALE_CONTEXT.txt:L1215-L1234`.)

2. **Three-scale in-span degradation ratios:** FineWeb Dense is 1.732/1.743/1.743 and Mixed is 1.318/1.275/1.317 at 365M/1.2B/3B. PG19 and the available arXiv rows also match the draft. (`CROSS_SCALE_CONTEXT.txt:L963-L975`.)

3. **Core asymmetry ordering:** after correctly excluding budget 120 and dense deployment, M→D is above D→M at every tested budget. The safe full ranges are M→D **0.56–0.96** and D→M **0.03–0.61**; M→D lies in **0.87–0.94 at seven of nine budgets**. (`CROSS_SCALE_CONTEXT.txt:L748-L769`.)

4. **Recovery-fraction exclusions are correct:** budget 120 and dense deployment are degenerate and must not be used. The draft consistently states this exclusion. (`DRAFT_opus_v3.md:L412, L649, L670`; `CROSS_SCALE_CONTEXT.txt:L762-L769`.)

5. **3B NIAH/VT null:** every evaluated `niah_*` and `vt` exact-match cell is 0.000. The manuscript correctly refuses to treat token accuracy as retrieval evidence. (`PAPER_CONTEXT.txt:L706-L724, L788-L793`.)

6. **Serial efficiency:** 8k dense-deployment throughput is 47,794/47,889/47,919 tok/s for Dense/Mixed/M2D20, a 0.26% spread; maximum measured arm spread is 0.29%. The density-dependent throughput increases and the 30k memory increase are also consistent with Section 10. (`PAPER_CONTEXT.txt:L605-L650`.)

7. **Sampling stability:** the n=12 versus n=24 PG19 shifts span −1.6% to +2.4%, with ordering preserved in all 15 arm×deployment configurations. (`PAPER_CONTEXT.txt:L584-L602`.)

8. **Paired-seed accounting:** Section 11 has 31 rows—8 arXiv, 8 FineWeb, 15 PG19—with 24 at n=4 and seven at n=5. The seven p-floor rows split three in favour of Mixed and four in favour of Dense, exactly as the draft reports. (`PAPER_CONTEXT.txt:L655-L689`.)

9. **Over-sparsification ladder attribution:** `29.273 → 18.577 → 19.493 → 24.718 → 32.174` is correctly identified as 3B/train-8k/eval-30,720/arXiv/Dense. (`PAPER_CONTEXT.txt:L198-L202, L220`.)

10. **No conventional significance claim:** the manuscript correctly states that p<0.05 is arithmetically unattainable at the available seed counts and does not claim such significance. (`DRAFT_opus_v3.md:L343, L489, L602, L674`; `PAPER_CONTEXT.txt:L655-L689`.)

11. **Forbidden fabricated quantities:** neither known forbidden numeric string occurs in the draft (exact-string audit of `DRAFT_opus_v3.md`; their invalidity is documented in `PAPER_CONTEXT.txt:L720-L724`).
