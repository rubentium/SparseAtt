# Adversarial review of `DRAFT_gpt_v3.md`

Verified against `PAPER_CONTEXT.txt` (+ ERRATA E1–E8) and `CROSS_SCALE_CONTEXT.txt`
(D1–D5, "WHAT THIS ADDS"), with spot-checks into `full_eval_digest_v3.txt`.
Every number quoted below was grepped, not recalled.

---

## A. VERDICT

**The direction is right and the conclusions are, with a handful of exceptions, supported.**
This draft is a large improvement over the failure mode that produced the fabricated NIAH
triples: I could not find a single hallucinated perplexity, EM, throughput or ratio in the
result tables — Tables 2–6, 9–11, 13–18 all reconcile to source, including the harder derived
quantities (the 4.48% median selector reduction, the 1.732/1.743/1.743 and 1.318/1.275/1.317
degradation ratios, the 0.87–0.94 recovery band, the four Fixed wins, the 47,794/47,889/47,919
serial throughput). All ten hard constraints are *substantively* honoured: no significance
claim on the mechanism ablation, retrieval restricted to passkey EM with NIAH/VT reported as a
null, throughput retracted, budget=120/dense excluded from recovery fractions, no anneal-length
dose-response, train-8k and train-30k kept apart, pooled sections caveated, the anneal damage
correctly narrowed to far-out-of-span full attention, and the arXiv over-sparsification arm
reported. The remaining defects are concentrated in one place — **§5.4 and §5.5.2, where the
draft uncritically inherited three arithmetic errors from the cross-scale brief instead of
recomputing from the primary table** — plus one recommendation (§9.1) that is actively wrong
about what a missing experiment would buy. The bigger structural problem is emphasis, not
truth: the draft buries the one genuinely new headline (the anneal **asymmetry**) behind a
three-scale replication result, and it under-claims at least four real findings that are
sitting in the evidence base unused.

---

## B. BLOCKERS

### B1. The paired 365M table has 31 rows, not 32
> **Draft §5.4:** "The source's earlier '7/31 Mixed wins' summary is direction-blind and
> incorrect; the paired table contains 32 rows."

`PAPER_CONTEXT.txt` SECTION 11 contains exactly **31** data rows (8 arxiv + 8 fineweb + 15
pg19; counted mechanically). The source's own footer, `cells where mixed beats dense at exact
p<=1/16: 7/31`, uses 31 as the denominator. `CROSS_SCALE_CONTEXT.txt` D5-D repeats "the table
has 32 data rows, not 31" — **the brief is wrong and the draft copied it.**

**Corrected:** "The paired table has 31 rows. The source's `7/31` counts rows *attaining*
p = 0.0625 irrespective of direction; of those seven, three favour Mixed and four favour Dense."
(The direction-blindness critique itself is correct and should be kept.)

### B2. The loose/tight win counts are wrong
> **Draft §5.4:** "Mixed is better in 10 of 12 loose-budget rows and worse in 13 of 14
> tight-budget rows in the complete paired table."

12 + 14 = 26, which cannot partition a 31-row table. Recounted from SECTION 11:

| Budget class | rows | Mixed better | Mixed worse |
|---|---:|---:|---:|
| Loose (top-k 120 / 240) | 15 | **11** (0/4 arxiv, 4/4 fineweb, 7/7 pg19) | 4 |
| Tight (top-k 30 / 60) | 16 | **1** (pg19 quest 60, +0.2%) | **15** |

**Corrected:** "Mixed is better in 11 of 15 loose-budget rows and worse in 15 of 16
tight-budget rows." Note this *strengthens* the draft's point — the reversal is sharper than
reported. (D5-D's "10 of 12 / 13 of 14" is another brief-level arithmetic error; do not inherit it.)

### B3. §5.5.2 arXiv train-30k control mixes arms
> **Draft §5.5.2:** "At 365M/train-30k on arXiv, Dense deployment is best: 14.723 versus
> 15.079 at top-k 120."

`CROSS_SCALE_CONTEXT.txt` D4(b)-B2, 365M train30k arxiv block: Dense arm reads
`120 -> 17.893(n1)`, `dense -> 14.723(n1)`. **15.079 is the *Mixed* arm's top-k 120 value.**
The sentence compares Dense's full-attention PPL against a different arm's sparse PPL.
(The brief's own READING line makes this mistake; the underlying table does not.)

**Corrected:** "At 365M/train-30k on arXiv, dense deployment is best *within the Dense arm*:
14.723 at full attention versus 17.893 at top-k 120 — a 21% penalty for sparsifying in span."
This is a much stronger control than the draft's version.

### B4. §5.5.2 PG19 "tie" is spurious
> **Draft §5.5.2:** "On PG19, dense deployment and top-k 120 are approximately tied at 27.108
> and 27.057."

Same block: Dense arm is `dense -> 27.108`, `120 -> 30.865`. **27.057 is the *Resampled* arm at
top-k 120** (27.114 is Fixed). There is no tie.

**Corrected:** "On PG19 the Dense arm goes 27.108 (full attention) → 30.865 (top-k 120); dense
deployment is again best in span." Both B3 and B4 currently understate the control that carries
the draft's single most important interpretive move (the U-curve is a *training-span* effect).

### B5. §9.1 recommends an experiment that cannot be run as described
> **Draft §9.1:** "Evaluate the trained 3B Resampled checkpoint. A single complete perplexity
> ladder would extend the mechanism ablation to the largest scale."
> **Draft §1 / §8.3:** "an already-trained 3B Resampled checkpoint has no evaluation rows."

The 3B Resampled run **halted at step 19,250 against 100,000 steps** for 3B Dense and Mixed — a
~5× training-compute mismatch. Evaluating it would confound *mechanism* with *training budget*;
it cannot extend the ablation to 3B. Describing it as merely "no evaluation rows" (which is what
`full_eval_digest_v3.txt:93` and D1-C X1 record, since the digest only sees eval coverage)
misrepresents why the gap exists and invites exactly the wrong follow-up.

**Corrected:** §1/§8.3 — "the 3B Resampled run terminated at step 19,250 versus 100,000 for
Dense and Mixed, a ~5× compute mismatch that makes any comparison uninterpretable; the arm is
unusable, not merely unevaluated." §9.1 — replace with "*re-train* a 3B Resampled arm to the
full 100k-step budget," and promote G3 (a second Fixed/Resampled *training seed* at any scale)
above it, since that is the change that converts the headline mechanism result from directional
to testable.

### B6. "+7.11%" is not reproducible from any table
> **Draft abstract, Table 7:** "rises from 0.41% near full attention to 7.11% at the tightest
> budgets" / "Tightest-budget advantage | +7.11%".

`+7.11%` appears in the sources exactly once, in the *prose* licensing line D2-G/L1
(line 631). The table it purports to summarise (D2-B, pooled by budget fraction) gives
**+7.90% at fraction 0.0625** and **+6.25% at 0.0667**; the median over all tightest-budget
cells in D2-A is **+7.08%**. No arithmetic on the printed cells returns 7.11. Worse, the draft's
own Table 8 reports **+7.90%** for the tightest 365M/8k column two paragraphs later, so the
draft states two different "tightest" numbers without reconciling them.

**Corrected:** quote the table, not the summary sentence: "+0.41% at half budget rising to
+7.90% at the tightest pooled budget fraction (0.0625)", or give the range +5.1% to +8.8%
across strata. Any number that survives only in a prose summary and not in the cell-level data
should be dropped — that is precisely the failure mode that produced the retracted
`0.10/0.27/0.28` and `0.503/0.76` triples.

### B7. "equals or exceeds in 14 of 15" understates the passkey result
> **Draft §5.2.2 and Contribution 6:** "Mixed equals or exceeds Dense in 14 of 15 context–budget
> cells, with a three-way tie at zero under 30k dense deployment."

From E7's aggregate table, Mixed ≥ Dense in **15 of 15** cells; it *strictly exceeds* in 14 and
ties (at 0.000) in the fifteenth. "Equals or exceeds in 14 of 15" literally asserts one cell
where Mixed is worse. There is none. (E7(a)'s own wording is loose; do not inherit it.)

**Corrected:** "Mixed strictly exceeds Dense in 14 of 15 context–budget cells and ties it in the
fifteenth (30k dense deployment, where all three arms are 0.000). Dense never wins a cell."

### B8. The literal string "p < 0.05" appears twice
> **Draft §3.5:** "No result in this study can attain \(p<0.05\)."
> **Draft §8.2:** "No result can support \(p<0.05\)."
> **Appendix B:** "Do not report \(p<0.05\); it is unattainable."

The intent is exactly right and the arithmetic is right (p-floor 2^-(n-1): 0.0625 at n=5,
0.125 at n=4, 0.25 at n=3, undefined at n=1). But the constraint is that the string does not
appear at all, and a reader skimming will see "p<0.05" three times. **Corrected:** "conventional
significance thresholds are arithmetically unattainable in this design; the smallest exact
two-sided p available anywhere in the study is 0.0625."

---

## C. MAJOR ISSUES

### C1. The monotonicity claim has counter-examples in the source
Contribution 2 and the abstract say the Resampled advantage "increases as deployment budgets
tighten," unqualified. D2-B contains two strata where it does not: **1.2B/train-30k, eval 4096,
h2o** (+0.00 / +0.10 / +0.09 / **−0.15** as budget tightens) and **1.2B/train-30k, eval 8192,
streaming** (−0.66 / −0.18 / +2.30 / +7.13 — non-monotone at the loose end). D2-B's own
"monotone in EVERY seed-clean stratum, with no exception" verdict is contradicted by its own
table. The draft's §5.3.1 hedges correctly ("in each listed stratum") but the abstract and
contributions do not. **Fix:** scope the claim to the random-mask ladders (where it *is* clean in
all three strata) and state that the two non-random deployment patterns at 1.2B/train-30k are
flat-to-negative at loose budgets.

### C2. The 62-cell headline silently pools train-8k with train-30k
Table 7's median +1.42% / IQR / 58-of-62 pools 365M-train8k, 365M-train30k and 1.2B-train30k
cells, and eval lengths 4096, 8192 and 30720, into one statistic. Constraint 7 forbids pooling
train contexts, and §8.6 of the draft asserts "Train-8k and train-30k results must never be
pooled" — the draft violates its own rule in its second contribution. The pooling is inherited
from D2-A and is defensible *if declared*, but it is not declared. **Fix:** add one sentence
under Table 7 stating the strata composition (23 cells 365M/8k, 3 cells 365M/8k@30720, 18 cells
365M/30k, 18 cells 1.2B/30k) and report the per-stratum win counts from D2-C
(365M/8k 23–0, 365M/30k 18–0, 1.2B/30k 14–4), which are individually more persuasive than
the pooled median anyway.

### C3. Missing caveat P6 — the 365M "Dense" checkpoint may be mislabelled
`CROSS_SCALE_CONTEXT.txt` P6: the 365M checkpoint `l8k365m_dense` used in [S3] carries training
config `sparse_stochastic pool=1 nrb=31` — i.e. identical to `fixed_s1`, a static-mask *sparse*
model — and its passkey mean EM is ~0.42, not dense-like. R4 says no 365M dense-vs-sparse
*retrieval* claim may be made. The draft makes no 365M retrieval claim (good), but it leans
hard on 365M Dense **perplexity** in Table 2, Table 3 and Table 13 and never discloses the
caveat. P6 also says the extent of contamination "CANNOT BE DETERMINED from the sources."
**Fix:** one paragraph in §7 (Measurement Validity) disclosing the mislabel, the reason it
probably does not affect the ladders (365M Dense degrades up to 3.05×, inconsistent with a
sparse-trained model), and the explicit statement that no 365M dense-vs-sparse retrieval claim
is made anywhere.

### C4. Missing caveat P5 — two distinct 1.2B/train-8k result families
The draft uses the [S3] checkpoint-46000 family in §5.3.2 and the main 1.2B/8k campaign
everywhere else, without warning that both families use the same corpus names and that an
earlier analysis pass produced wrong grids by merging them (Dense 25.571 vs 25.254 for a
nominally identical cell). Any reader reproducing Table 9 against Table 10 will hit this.
**Fix:** state in §3 or §7.1 that the config-verified comparison is a *different* 1.2B run
(checkpoint-46000) and must not be merged with the main campaign.

### C5. §5.5.1's "onset at 30k" ignores the 16k structured-selector inversion
Draft: "For train-8k Dense models, full attention remains best at 16k under random masks." True,
and correctly qualified. But D4(d) records that at 16k the U-curve is **already visible for
structured selectors** at 3B: `fineweb dense budget 1.0` = 11.180 / 10.924 / 10.975 versus
`h2o 0.25` = 10.476 / 10.528 / 10.459 — sparse beats full attention for all three arms, one
scale earlier than the random-mask ladders show. Presenting the onset as a clean 16k/30k
boundary is incomplete, and the selector-versus-random discrepancy is itself informative about
*which* long-range edges are harmful. **Fix:** add the 16k selector rows and state that onset is
selector-dependent — random masks at 16k, structured selectors already at 16k.

### C6. "Decisive" overstates an n=1 comparison
§6.2: "The config-verified selection-agnosticism experiment gives the **decisive** ordering."
This is three single-seed checkpoints on three corpora. The source calls it "the decisive
*shape*" (of the mechanism), which is a different claim. Given how carefully the rest of the
draft polices its own language, this word is off-key. Use "the clearest ordering" or "strictly
monotone ordering."

### C7. §5.3.4's "the ordering generally reverses" is imprecise
Draft: "Once sparse deployment is applied, the ordering generally reverses." At 1.2B/train-8k
eval 30720 fineweb, D2-D shows budget 120 still favours **Fixed** (18.769 vs 19.276); the
reversal holds at budgets 60 and 15. "Generally" is doing real work here and should be replaced
by the actual pattern: "reverses at every budget except the loosest (120), where Fixed remains
2.7% better."

### C8. Table 8's column headers hide the budgets
"Dense / Loose / Intermediate / Tight / Tightest" maps to budgets {dense,31,16,8,4} in row 1 and
{dense,120,60,31,16} in rows 2–3. Two different absolute budgets share the label "Tightest"
(4 and 16) and two share "Tight" (8 and 31). Print the budget in each cell or add a budget-
fraction column; as it stands the table cannot be checked against D2-B without the source open.

### C9. The anneal asymmetry is structurally demoted
Per the study's own "WHAT THIS ADDS" (M2, M4), the asymmetry and its regime boundary are among
the four claims that *only* exist because of the cross-scale work; the in-span robustness result
(S1) is a *strengthened* claim that 3B already carried. The draft's abstract gives the asymmetry
its third paragraph, the contributions list it fourth and fifth, and §5.3.5 sits at the far end
of the results. This inverts novelty against evidence weight. See E1.

---

## D. MISSING (real results the draft omits or underplays)

### D1. The 1.2B passkey result ([S3] Finding D) is entirely absent — biggest omission
D2-F prints a config-verified 1.2B passkey mean-EM table:

| deploy | Dense | Resampled | Fixed |
|---|---:|---:|---:|
| native-full | 0.01 | 0.93 | 0.79 |
| top-k 64 | 0.03 | 0.91 | 0.80 |
| top-k 31 | 0.00 | 0.35 | 0.40 |
| top-k 16 | 0.00 | 0.23 | 0.17 |
| top-k 8 | 0.00 | 0.11 | 0.00 |

The draft cites §5.3.2 for the selection-agnosticism gaps and the 12.47/12.66/12.71 clean-LM
PPLs but drops this table. It is a **second-scale, config-verified replication of the 3B passkey
finding on a discrete-retrieval metric with a verified 0.000 floor**, and it adds a Fixed arm
that 3B does not have. Include it, with the source's own honest reading: the large effect is
sparse-vs-dense (0.01 → 0.79/0.93), *not* Resampled-vs-Fixed (4 of 6 settings favour Resampled,
1 favours Fixed, 1 tie). This upgrades "single-seed, one prompt format, 3B only" retrieval
evidence to two scales.

### D2. Retrieval independently reproduces the U-curve (E7(c))
E7(c): at 16k, Mixed's top-k 64 EM (0.498) **beats its own dense deployment** (0.400); at 30k
all arms are 0.000 under full attention and sparsification restores Mixed to 0.172 and M→D20 to
0.144. The draft reports the 30k half but never says that the *retrieval* metric independently
reproduces the perplexity U-curve. That is a cross-metric confirmation of the paper's central
interpretive claim (§6.5) and is currently thrown away.

### D3. E7(b) correction to the recency reading
The draft's §5.2.2 gives Dense's 8k depth profile and then jumps to 16k examples. E7(b)
explicitly corrects E4: "Dense's retrieval survives only at late depths **and only at the
trained length**; beyond 8k it fails at all depths" (16k dense deploy: 0.000 at depth 0.7,
0.190 at 0.9; 30k: zero everywhere). State it as the general finding rather than leaving the
reader to infer it from scattered examples.

### D4. D→M *does* show a terminal-sparse dose response
D3-B: "a LONGER terminal sparse anneal helps MORE (D→M20 > D→M10 at **every** non-degenerate
budget)" — visible in the draft's own Table 10 (0.59>0.45, 0.59>0.41, 0.61>0.48, 0.54>0.39,
0.52>0.37, 0.40>0.25, 0.49>0.33, 0.33>0.18, 0.17>0.03; 9 of 9). The draft's §5.3.6 declares "no
anneal-length dose response" — true for M→D, false for D→M — and never mentions the D→M
monotonicity. This is a real, clean, sign-consistent result that costs nothing to add and
sharpens the asymmetry story: *more* terminal sparse training buys monotonically more recovery,
but the ceiling is far below sparse-majority training.

### D5. The positive half of the pattern-seed noise analysis (D2-E)
The draft reports only the negative finding (pattern-seed noise 3.10% ≈ the Fixed-vs-Resampled
effect on RULER). D2-E also establishes that **both** fixed-pattern seeds beat Dense by
10–13% in 31–33 of 37 cells — i.e. "sparse exposure helps" clears the pattern-seed noise floor
on RULER even though "resampling specifically helps" does not. Reporting only the debunk is
under-claiming: the same analysis that kills one claim validates another, on a benchmark family
the draft otherwise writes off.

### D6. In-span position bins show no cost (Section 3, 8k)
The draft uses only the 30k position bins. The 8k bins (arxiv/fineweb/pg19) show the three arms
within ~2% at every position — direct evidence that sparse exposure costs nothing positionally
in span, which supports §5.1's "tolerance, not quality" framing with a second measurement type.

### D7. 365M@30k Dense is a *pending* measurement, not a permanent gap
§5.5.1 and §9.3 treat "365M Dense at 30720 was not measured" as a static limitation. Per the
study status this evaluation is currently running. Say "pending" — it changes whether a reviewer
reads the gap as a design flaw or as work in flight, and it is the single measurement that would
make the U-curve a three-scale result (G2).

### D8. The sampling-noise floor is stated but never applied
§7.4 correctly derives that 3B 30k PG19 differences below ~2.4% are inside sampling variation,
then never uses it. Two comparisons in the draft fall under it (e.g. M→D20 63.266 vs 63.269 at
12 vs 24 windows, Mixed 43.636 vs 43.273). Apply the floor explicitly wherever a 30k PG19
comparison is made, so the reader can see which differences survive it — the anneal-damage
numbers (+46% to +74%) survive by more than an order of magnitude, which is worth saying.

---

## E. SUGGESTIONS

**E1. Re-order around novelty, not around scale.** The current spine is 365M → 1.2B → 3B, which
makes the paper read as a replication study. The evidence base's own accounting (M1–M4 vs
S1–S3) says the *new* claims are: (i) the anneal asymmetry and its regime boundary, (ii) the
resampling mechanism, (iii) the pattern-seed noise floor. Lead §5 with the asymmetry (currently
§5.3.5), follow with the mechanism ablation, and demote the three-scale in-span agreement to a
"first, the effect replicates" opener. The abstract should do the same: the sentence "robustness
tracks the majority of training rather than the final phase" is the most quotable claim in the
paper and is currently the eleventh sentence.

**E2. State the retraction explicitly.** The draft narrows the anneal claim correctly but never
says it is retracting anything. Add one sentence: "An earlier framing of this campaign held that
a terminal dense anneal throws away robustness. That claim is too strong and is retracted here:
across nine sparse budgets at 1.2B the annealed arms retain 0.87–0.94 of the Dense→Mixed gap;
the damage is confined to full-attention deployment far beyond the training span." A visible
retraction is worth more than a silent narrowing, and the same applies to the 2.4× throughput
figure (currently retracted in §7.6 — good — but not flagged in the abstract's integrity claim).

**E3. Add a one-page "what each tier can and cannot say" table.** D1-C lists ten impossible
comparisons (X1–X10). The draft's Table 1 shows availability but not *impossibility*. A second
column — "cannot be tested here, and why" — would pre-empt most reviewer objections and would
have caught B5 during writing.

**E4. Give the mechanism section its per-stratum win counts.** Replace or supplement the pooled
58/62 with D2-C's stratum breakdown (365M/8k 23–0; 365M/30k 18–0; 1.2B/30k 14–4; 365M/8k@30720
3–0). Three independent strata each favouring Resampled is a stronger and more honest structure
than one pooled count, and it makes the four Fixed wins locatable (all in 1.2B/train-30k, all
under 0.7%).

**E5. Move the failure regimes out of subsections and into a single "when this fails" section.**
The draft has three of them scattered: Resampled's far-out-of-span collapse (§5.3.4), M→D20's
far-out-of-span collapse (§5.6), and over-sparsification on arXiv (§5.5.1). They share one
cause — full attention or extreme sparsity beyond the training span — and one message: the
intervention has a defined operating envelope. Collecting them makes §6.5's mechanism argument
land instead of reading as three apologies.

**E6. Fix Figure 3's caption dependency.** Figure 3 plots the [S3] keep-4 gaps; per C4 those are
a different 1.2B run from Figures 4 and 7. The caption should name the checkpoint family, or a
reader will assume all 1.2B panels come from one campaign.

**E7. Recompute every derived count from the primary tables before submission.** B1, B2, B6 and
B7 are all cases where the draft trusted a summary line in the brief over the cell-level table
the brief itself prints. Three of the four summary lines were wrong. The reporting checklist in
Appendix B should gain one item: *"Every count, median and win-fraction must be recomputed from
the cell-level table, never quoted from a prose summary."*

---

## F. VERIFIED-CORRECT: over-sparsification ladder attribution (no action required)

The review brief supplied to this reviewer attributed the arXiv over-sparsification ladder
`dense 29.273 → top-120 18.577 → top-60 19.493 → top-30 24.718 → top-15 32.174` to
**1.2B / train-30k**. That attribution is wrong, and the draft is right. Verified against the
primary source:

- `PAPER_CONTEXT.txt:198–202`, Section 2 (RANDOM BLOCK-MASK LADDERS), rows
  `30720 .../arxiv_ood_windows random {120,60,30,15,dense}` → Dense column
  `18.577 / 19.493 / 24.718 / 32.174 / 29.273`. This is the **3B** campaign digest, whose
  header states all three arms are Qwen3-3B trained at **8k** context.
- Corroborated in `CROSS_SCALE_CONTEXT.txt:1054–1060`, block "3B train8k, eval_len 30720
  ([S4] Sec 2)": arxiv `bud 15 32.174 / bud 30 24.718 / bud 60 19.493 / bud120 18.577 /
  dense 29.273`.

So the ladder is **3B, train-8k, evaluated at 30720 — i.e. 3.75× OUT of span**, not 1.2B and
not in-span train-30k. The 1.2B/train-8k arXiv equivalent is a different row
(`CROSS_SCALE_CONTEXT.txt:723–729`): `dense 31.672 / 120 20.764 / 60 22.773 / 30 28.940 /
15 38.353`.

**The draft attributes both correctly.** Its Table 14 is titled "Train-8k arXiv perplexity at
30k" and labels the two ladders `1.2B | Dense` and `3B | Dense` with exactly the values above;
§5.5.2 keeps the train-30k models in a separate subsection, as constraint 7 requires. No
blocker, no correction. Recorded here so a later pass does not "fix" a correct attribution
against the erroneous brief.

Scope note for §5.5.1: because this ladder is train-8k evaluated far out of span, the
right-arm overshoot (top-15 32.174 > dense 29.273 on arXiv at 3B; 38.353 > 31.672 at 1.2B) is
evidence that **over-sparsification is its own failure mode within the out-of-span regime** —
it is not evidence about in-span deployment, and it must not be read as a general
"sparser is worse" claim. The draft states this correctly and does not overreach.

**Methodological point this reinforces:** three of the eight blockers above (B1, B2, B6) and
this item all arise from the same cause — a *summary or secondary attribution* disagreeing with
the *cell-level table*. In every instance the cell-level table was right. Appendix B's new
checklist item (suggestion E7) should therefore read: "Every count, median, win-fraction and
tier/train-context attribution must be recomputed or re-derived from the cell-level table,
never quoted from a prose summary or a secondary brief — including this reviewer's."
