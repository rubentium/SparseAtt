# Review of "Sparsity Tolerance Is Bought, Not Free: A Crossover in Sparse-Attention Pretraining at 365M, 1.2B and 3B"

**Reviewer A**

---

## 1. Summary

The paper studies what happens when the *training* attention pattern is matched to a
*deployment-time* block-sparse attention perturbation, rather than sparsifying a densely
pretrained model at inference only. Three training arms are compared — Dense (full attention
throughout), Mixed (block-sparse mask resampled every optimizer step from a pool, with the
retained-block count drawn from `nrb ∈ {63,47,31,21,11}`), and M2D20 (Mixed followed by a
terminal 20% dense anneal) — at 365M (n=5 seeds), 1.2B (n≤2) and 3B (n=1), all trained at 8k
context on FineWeb only, then evaluated on arXiv / FineWeb / PG19 perplexity at 8k–30k with
held-out block-selector budgets.

The headline claim is a **crossover**: at 365M, Mixed is *worse* than Dense at loose attention
budgets and *better* at tight ones, with the sign flip located at a retained fraction of
0.125–0.25, present both in span (8k) and out of span (16k). The authors argue this makes the
finding a property of the training scheme rather than of length extrapolation.

Inference is via a **single exact two-sided unpaired permutation test** over the C(10,5)=252
relabellings of the ten 365M training runs, applied to one global difference-in-differences
statistic C pooled over 12 cells (4 extrapolation ratios × 3 corpora). Reported: mean
C = −7.08%, p = 0.00794 = 2/252, described as "a single test at α=0.05 surviving by 6.3×." The
authors explicitly withdraw an earlier per-cell Bonferroni framing on the grounds that every
cell sat exactly on the permutation floor, so the verdict was determined by family size rather
than by evidence.

Secondary claims: (i) an evaluation-only campaign gives a **non-monotone dose-response** in
extrapolation ratio — strengthening to 1.5×–2.0×, decaying at 3.0× where FineWeb reverses sign
(+6.27%); (ii) a striking **interior optimum** at 16k (best budget beats the arm's own full
attention by 3.93–8.76%, 45/45 seeded runs) is **deflated ~10× by the authors' own in-span
control** (0.00–0.55%) and reinterpreted as length-extrapolation repair rather than a quality
gain; (iii) mask *resampling* beats a fixed mask (58/62 cells); (iv) at 3B, budget-constrained
passkey separates arms sharply (Mixed 0.982 vs Dense 0.390) despite Dense being the *strongest*
LM by validation loss; (v) throughput is a null, and Mixed trained with 2.21% *less* wall-clock
for 0.023 nats of in-distribution loss.

The paper is unusually forthcoming about negatives: the loose-budget sign **reverses between
365M and 3B**; the 30k optima are edge minima against collapsed baselines; downstream LongBench
differences are a null; two RULER subtasks are floor nulls; and — most importantly — §6.1
concedes there is **no non-sparse corruption control**, so a generic stochastic-regularisation
account predicts the entire result set, and the causal attribution to *sparsity* is not
identified. The authors cost the missing control (~224 GPU-h) and decline to claim it resolved.

---

## 2. Overall score: **4 / 10** (borderline reject)

**Justification.** I want to be clear that this is not a 4 because the work is sloppy. It is
one of the more carefully executed and honestly reported empirical papers I have reviewed. I
independently recomputed the entire relationship between Table 2/Table 3 and Table 5 and it is
*exactly* internally consistent (see §6, item 0), the retractions in Appendix C are real
retractions rather than cosmetic ones, and §5.3 is a genuinely admirable case of an author team
running the control that destroys their own most impressive number and then reporting it.

The score is a 4 because three problems sit directly on the load-bearing claim:

1. **The reported significance is an artifact of choosing the unpaired permutation scheme over
   the design-appropriate paired one.** The paper itself states the paired-sign floor is 0.0625
   (§3.4, Appendix B) — which is *above* α=0.05. It never confronts the implication: under a
   within-seed-blocked randomization test, the headline result cannot be significant at any
   effect size. The entire p<0.05 verdict rests on an unargued and internally contradicted
   independence assumption (§7 and §6, item 1).
2. **The global test does not test the headline claim.** C<0 establishes *differential
   degradation*, not a *sign flip*. The paper's own 3B data (Table 4) is a proof of this: C is
   strongly negative there with no crossover whatsoever. The "crossover with a located sign
   flip" — the framing the title, abstract and contributions all rest on — is supported only by
   the per-cell marginals in Tables 2–3, which §3.4 explicitly designates as "descriptive only"
   and from which the authors say they "draw no inference." You cannot disclaim inference from
   a table and then build the title on it (§6, item 2).
3. **The identification confound, honestly disclosed, does undermine the headline.** The paper
   says so in §6.1 in almost exactly these terms — and then keeps a title, an abstract and a
   contributions list phrased entirely in terms of *sparsity*. Disclosure is not a substitute
   for either running the control or reframing the claim (§7).

A 5 would be defensible on the strength of the honesty and the seed count. I land at 4 because
issues (1) and (2) are not presentational — fixing them changes what the paper is entitled to
say, and one of the two fixes (the paired test) may remove the statistical claim entirely.

For the venue the authors actually name (TMLR), where the bar is "claims supported" rather than
novelty, this is *closer* to acceptable — but TMLR's bar is precisely that claims be supported
by the evidence, and issues (1) and (2) are failures of exactly that kind. My score is the
NeurIPS/ICML-calibre score I was asked for.

---

## 3. Confidence: **4 / 5**

I am confident in the statistical and identification analysis below; I verified the paper's
internal arithmetic by hand. I withhold the 5th point because the paper repeatedly refers to
internal artifacts (`ADDENDUM_v8_WHAT_CHANGED.md`, `SELECTION_BIAS.md`,
`analysis/crossover_global_test.py`, the raw TSVs) that I have not seen and, per the paper's own
"Data, code and reproducibility" section, are not released. Several of my questions could be
answered by those files, which is itself a finding (§6, item 10).

---

## 4. Strengths

- **S1. The self-refuting-control in §5.3 is exemplary.** The interior-optimum result
  (3.93–8.76%, 45/45 runs, seed-stable argmin location, 9/9 at 3B) is the most visually
  arresting result in the paper, and the authors ran the in-span control on identical
  checkpoints, seeds, block size and corpora, found it collapses to 0.00–0.55%, and reinterpreted
  their own finding as a length-extrapolation repair. They then go further and concede that the
  surviving in-span numbers are *argmin-selected over five correlated budgets* and *below their
  own ±1.6–2.4% noise band*, and identify the one thing that survives selection (the
  order-of-magnitude in-span vs out-of-span gap, which is invariant to which budget you pick).
  That last move is a genuinely correct piece of statistical reasoning and should be preserved
  verbatim in any revision.

- **S2. The §3.4 discussion of why per-cell Bonferroni was self-defeating is correct and
  pedagogically valuable.** The observation that every cell sits *exactly* on the 2/252 floor, so
  that a family of 6 passes and a family of 9 fails "at any effect size," is a real and
  under-appreciated pathology of floor-limited exact tests. Publishing the reasoning — including
  the fact that purely *confirmatory* new data would have flipped the verdict — is more useful
  than most papers' entire methods sections. Appendix C item 1 correctly labels this a *framing*
  error rather than a numerical one.

- **S3. Honest, load-bearing disclosure of the identification confound (§6.1).** The paper
  states the alternative explanation in its strongest form, notes that two of its *own new
  results* (0.023 nats, −2.21% compute) make the alternative account **stronger**, explains why
  Fixed-vs-Resampled does not settle it (both arms sparse — varies diversity of corruption, not
  kind), specifies the exact control, costs it (~224 GPU-h), and explains why n=3 would be
  worthless (2/20 = 0.10 floor). Volunteering that your own new evidence strengthens the rival
  hypothesis is rare and should be rewarded.

- **S4. Real multi-seed evidence where the literature has n=1.** Five genuine *training* seeds
  per arm at 365M, with dead `*_NAN_*` runs excluded and the training-seed/eval-seed directory
  convention documented (§4.1, Appendix B). Table 1's "never quote a global n" instruction, and
  the enforcement of "no multi-seed statement at 1.2B or 3B," is exactly the right discipline.

- **S5. Arithmetic integrity.** Table 5's C values reproduce exactly from Tables 2 and 3 under
  the stated log definition (verified: 8k arXiv −10.73% vs reported −10.72%; 16k arXiv −14.72%
  vs −14.70%; and all four remaining shared cells). The 12-cell mean is −7.085% (reported
  −7.08%) and the 9-cell ≤2.0× mean is −8.47% (reported −8.47%). 0.05/0.00794 = 6.30. Every
  number I could check, checked.

- **S6. Retaining the dilutive 3.0× point (§5.1).** The authors note that excluding 3.0× would
  improve the global mean from −7.08% to −8.47%, and refuse to exclude it on the grounds that
  dropping a subgroup *after observing it weakens the result* is the selection bias they
  disclaim elsewhere. Correct, and unusual.

- **S7. The dissociation result (§5.6) is the paper's most genuinely interesting finding.**
  Dense is the *strongest* LM by validation loss (2.2856 / ppl 9.83) and still collapses on
  budget-constrained passkey (0.390 vs 0.982). Reporting RULER floor controls alongside every
  retrieval number, and reporting the two flat-null subtasks rather than omitting them, is
  correct practice. This dissociation is arguably more publishable than the crossover.

- **S8. Explicit scope restrictions stated up front (§4.3) rather than buried**, including that
  the 16k frontier row was originally FineWeb-only, the RULER n=25-vs-50 asymmetry at 30k, and
  the refusal to aggregate the 8k/16k/30k rows.

- **S9. Honest cost accounting and retraction of the ~2.4× speedup** as a contended-node
  measurement (§5.7, Appendix C item 2), replaced with the far less flattering 1.15×/1.55×
  theoretical ceilings and a 0.4988% across-arm throughput null. Retracting your own efficiency
  headline is costly and correct.

- **S10. Section 6.2 ("Novelty, honestly")** correctly identifies that the mechanism is
  intuitive, the selectors are prior art, and the intervention is a structured cousin of
  dropout, and specifies what a genuinely novel contribution would look like. I do not penalise
  the paper for its lack of novelty *given* this framing; I penalise it only where the evidence
  fails to support what is claimed.

---

## 5. Weaknesses, ordered by severity

### W1. The significance verdict depends entirely on choosing the unpaired permutation scheme, and the paper supplies the fact that defeats it without noticing. **(Fatal to the headline statistical claim as currently stated.)**

§3.4 declares: "The test is **unpaired**: seeds share an index across arms but are independent
runs." Appendix B and §3.4 both note in passing that "the paired-sign floor is 0.0625."

**0.0625 > 0.05.** If the design is blocked by seed, the design-appropriate exact randomization
test permutes arm labels *within* seed-blocks (2^5 = 32 relabellings, two-sided floor 2/32 =
0.0625) and **cannot reach α = 0.05 at any effect size**. The paper's entire claim to
significance is therefore purchased by adopting the unrestricted C(10,5) = 252 scheme instead.
This is stated nowhere.

The paper's justification for unpaired is one clause long and is contradicted internally. Figure
6's caption says: "Per-seed effects at 365M, **paired across training seeds. The pairing here is
genuine**: the 365M paired analysis intersects seed sets across arms." So the paper asserts in
§3.4 that the runs are independent and in §5.4 that the pairing is genuine. Both cannot be true
of the same ten runs. Attempting to reconcile them by saying the two analyses are "correctly
specified separately" does not help: whether seed 42 induces shared init and/or shared data
order across arms is a *fact about the runs*, not a property of the analysis, and it determines
which permutation scheme is valid.

This matters concretely. Free permutation across all ten runs is exact only if the ten runs are
exchangeable under the sharp null. If seed *k* fixes initialization and data order identically
for Dense-*k* and Mixed-*k*, the ten runs are five positively-correlated pairs, exchangeability
across pairs fails, and the unrestricted permutation distribution is not the correct null
distribution. Worse, choosing between two schemes whose floors straddle α, *after* knowing which
side of α you need to land on, is a forking-paths decision on the single most consequential
analytic choice in the paper.

**What would fix it.** (a) State unambiguously what seed 42–46 controls — init only, data order
only, both, and whether the *same* seed value produces the *same* data order across arms. (b) If
runs are blocked by seed, report the within-block paired permutation test as primary and accept
that it yields p ≥ 0.0625; then argue the result on effect size, perfect separation and
consistency rather than on an α threshold. (c) If runs are genuinely independent (e.g. arms used
disjoint seed streams and the shared labelling is coincidental), say so explicitly, justify it,
and additionally show the paired test as a robustness check. (d) Either way, delete every claim
of "surviving α=0.05." Note that (b) is survivable — the paper would be *more* honest and only
marginally less persuasive, since it already concedes the p-value certifies separation rather
than magnitude.

### W2. The global test does not test the crossover. It tests differential degradation. **(Major, arguably fatal to the title.)**

C = [log(mix_tight) − log(dense_tight)] − [log(mix_full) − log(dense_full)] is negative whenever
Mixed degrades *less* than Dense as the budget tightens. It is **silent on whether either bracket
changes sign**. A uniform Mixed win at every budget produces C < 0. A uniform Mixed loss at every
budget produces C < 0. Neither is a crossover.

This is not a hypothetical objection: **the paper proves it on its own data**. Table 4 at 3B
shows Mixed better at every budget including full (−2.30% to −5.38%), deepening toward tight
budgets — which is a large negative C with, in the paper's own words, "no crossover at 3B."
Identical statistic, opposite qualitative phenomenon.

So the single global test — the one thing in the paper claiming inferential status — licenses
only "Mixed's degradation curve is flatter than Dense's." The *located sign flip* that gives the
paper its title, its abstract, its contribution (2), and its falsifiability argument rests
entirely on Tables 2 and 3, which §3.4 labels "descriptive only," "uncorrected," and from which
"we draw no inference." The paper is having it both ways: the marginals are disclaimed when
their multiplicity is inconvenient and relied upon when the headline needs them.

**What would fix it.** Define a statistic that is actually sensitive to the sign flip and
permute *that*. Two natural options: (i) the loose-budget arm difference D_full =
log(mix_full) − log(dense_full), tested for D_full > 0 jointly with C < 0 (an intersection-union
test — note this is *harder*, and given +1.72%/+1.80%/+3.49% at 8k it may well pass, and the
authors should find out); or (ii) a run-level statistic such as the budget fraction at which the
arm difference crosses zero, permuted over runs. If neither can be made significant at n=5,
retitle: "Mixed's degradation curve is flatter" is a true, defensible, and still-interesting
claim.

### W3. It is not stated which selector produces the headline Tables 2 and 3, and the two candidates have very different interpretations. **(Major.)**

§3.3 says six selectors appear "in the 3B sweep" and that "a separate random-mask ladder exists
at all three scales and is the only fully conditioned cross-scale surface." §4.3 says
"`moba_topk` is the only selector with a full five-point ladder at 8k." Tables 2 and 3 are
five-point ladders at 8k and 16k and are never attributed to a selector.

If the headline ladders are the **random-mask** ladder, the result is close to circular: Mixed
was *trained* under random block masks, so a random-mask deployment ladder evaluates Mixed
in-distribution and Dense out-of-distribution, and the "crossover" partly reduces to
train/test-distribution match. That is a much weaker claim than "sparse-attention pretraining
buys deployment robustness," and it would undercut the §2 claim that "our results transfer
across six selectors none of which was used during training."

If they are the **`moba_topk`** ladder, the held-out-selector framing holds and this concern
evaporates — but then §3.3's assertion that the random-mask ladder is the only fully conditioned
surface needs reconciling.

**What would fix it.** State the selector in the caption of every table. If the headline is
random-mask, add the `moba_topk` replication (or say plainly it does not exist at 5 points) and
recompute C on a genuinely held-out selector.

### W4. "Matched to the deployment perturbation" is overstated: the tight endpoint is outside Mixed's own training exposure. **(Major.)**

Mixed draws nrb ∈ {63,47,31,21,11} of 64 blocks, so its training exposure spans retained
fractions ≈ 0.98 down to ≈ 0.17, with a mean near 0.5. The headline tight endpoints are
k=4/64 = 0.0625 (8k) and k=8/128 = 0.0625 (16k) — roughly **2.7× tighter than the sparsest mask
Mixed ever saw in training**. The abstract's framing ("what changes if the training distribution
is matched to the deployment perturbation") does not describe the cell that carries the effect.

This is not fatal — arguably it makes the result *more* interesting, since the benefit
extrapolates beyond the training exposure — but the paper should say so, and the claim of
"matching" should be replaced by something accurate. It also raises an obvious and unrun
experiment: does the effect size track the *distance* between the deployment budget and the
training mask distribution? That would be a real mechanistic result and is nearly free
(evaluation-only), given the authors already ran a 90-job evaluation-only campaign for §5.2.

### W5. The loose-budget half of the crossover is at or below the paper's own stated noise floor. **(Major.)**

§5.3 and limitation 5 report a **±1.6–2.4% window-resampling noise band**. The loose-budget
deltas that make the result a *crossover* rather than a uniform win are: 8k full attention
+3.49% / +1.72% / +1.80%; 8k k=31 +2.60% / +1.38% / +1.27%; 16k full +4.11% / −0.21% / +1.59%;
16k k=64 +3.83% / +1.06% / +1.49%. **Ten of these twelve are inside or straddling the band.**
Only the arXiv column sits clearly outside it.

The authors are rightly scathing about the in-span interior gains (0.00–0.55%) being
sub-noise-band and refuse to defend them as effect sizes. That same standard, applied
consistently, would require them to concede that the FineWeb and PG19 loose-budget deltas are
not defensible as effect sizes either — and those cells are load-bearing for the "3 of 3 corpora
in span" consistency claim.

There is a legitimate rebuttal available: if all arms are evaluated on *the same* held-out
windows, window-resampling noise is common-mode and cancels in the arm difference, so the
relevant uncertainty is the across-*training*-seed sd, not the window-resampling band. **The
paper never says whether windows are shared across arms**, and never reports across-seed sds for
Tables 2/3 at all. If windows are shared, say so explicitly and this weakness largely dissolves;
if not, the loose half of the crossover is not established on 2 of 3 corpora.

### W6. No uncertainty quantification anywhere except Table 6. **(Major.)**

Tables 2, 3, 4 and 5 — every table carrying a headline number — report point estimates and, at
best, p-values. No standard deviations, no standard errors, no confidence intervals. This is a
striking omission in a paper whose stated contribution is "correctness and coverage," and it is
gratuitous: the same permutation machinery yields exact CIs by inversion, and with n=5 a
bias-corrected bootstrap or a simple across-seed sd would cost nothing.

The absence has real consequences. Readers cannot tell whether mean C = −7.08% is a tight
estimate or a mean over cells ranging from +6.27% to −14.70% with enormous spread (it is the
latter — the range spans 21 percentage points). Nor can they assess whether the 1.5× peak
(−9.31%) is meaningfully distinguishable from the 2.0× value (−9.06%), which the paper treats as
a "plateau" without evidence that the two differ by less than noise.

**Fix.** Add across-seed sd to every cell of Tables 2, 3 and 5; add permutation-inverted or
bootstrap CIs to mean C and to each per-ratio mean; and state explicitly whether the 1.5×/2.0×
difference is resolvable.

### W7. The analysis strategy was demonstrably selected after seeing that the previous strategy failed. **(Major, though honestly disclosed.)**

§3.4 says, in effect: we ran a per-cell family with Bonferroni; new confirmatory data would have
grown the family to nine and made the claim fail; therefore we replaced the test with a single
pooled global test. That is an outcome-contingent analytic decision, made with full knowledge of
which choice yields significance, on data already observed. The paper's reasoning for *why* the
old framing was bad is correct and I endorse it (S2) — but "the old test was badly specified" and
"we chose the new test because the old one stopped giving us the answer" are both true here, and
only the first is stated.

Limitation 14 discloses the absence of preregistration and offers three mitigations: hardcoded
endpoints, the single global test, and reported negatives. The second mitigation is the very
choice at issue, so it cannot mitigate itself.

Downstream forks that remain unjustified and un-sensitivity-analysed: the decision to pool
exactly 12 cells (why not include 30k? why equal weights across corpora when only one is
in-corpus? why the mean rather than a median or a run-level rank statistic?); the choice of
endpoints as ladder extremes rather than, say, the matched ~4k-attended-token points the paper
itself identifies in §4.2; and W1's permutation scheme.

**Fix.** Add a sensitivity table: mean C and exact p under (a) 9 vs 12 vs 15 cells, (b) mean vs
median vs rank statistic, (c) paired vs unpaired permutation, (d) alternative endpoint pairs.
Given perfect separation, most of these will land on the same floor — which is precisely the
argument that the forking did not matter, and the paper should *make* that argument with data
rather than assert robustness.

### W8. The "6.3× margin" framing is empty and is repeated three times. **(Minor, but it is rhetorical inflation in a paper that otherwise polices itself well.)**

0.05/0.00794 = 6.30 is not a margin, an evidence ratio, or a Bayes factor. It is a deterministic
function of the seed count: any n=5 vs n=5 comparison with perfect separation returns exactly
6.3×, whether the effect is 0.1% or 100%. The paper *knows* this — the very next sentence in the
abstract, and again in §5.1 and the conclusion, says the p-value "certifies perfect separation
between arms, not a vanishingly small p-value." Stating the correct caveat immediately after
stating the misleading quantity does not neutralise it; the "6.3×" is what a skimming reader
takes away.

**Fix.** Delete "6.3×" from the abstract, §5.1 and the conclusion. Replace with the honest
statement the authors already wrote: 5/5 perfect separation on the run-level statistic.

### W9. "Scale dependence" is confounded with a ~7× token-budget difference. **(Major, and disclosed only in fragments that are never connected.)**

The paper makes real use of the 365M-vs-3B loose-budget sign reversal: it is finding (4), Table
4, limitation 3, and a conclusion sentence ("scale-sensitive at loose budget, reversing between
365M and 3B"). But limitation 13 records that the 365M tier saw **7.21B** tokens and the 3B tier
**49.15B** — a 6.8× difference — because effective batch differs (20 vs 60 seqs/step). These two
facts are never brought into contact.

Consequently the "scale dependence" could be a *token-budget* or *tokens-per-parameter*
dependence, or an under- vs over-training effect, with parameter count playing no role. 365M at
7.21B tokens is ~20 tokens/param; 3B at 49.15B is ~16 tokens/param — closer than the raw token
ratio suggests, but the training-loss regimes are still not comparable, and a regularisation
account specifically predicts that a regulariser's sign flips with training-token budget. The
1.2B tier, which could partially disambiguate, is n≤2 and is not used for this.

Additionally, the 3B tier is **n=1**. A single seed cannot establish a sign reversal, and the
abstract states it flatly ("at 3B Mixed wins at every budget including full") without the n=1
qualifier that §5.1 does carry.

**Fix.** State explicitly that scale and token budget are confounded across tiers, and demote
"scale-dependent" to "differs between our 365M and 3B configurations, which differ in both
parameter count and token budget." Add the n=1 caveat to the abstract.

### W10. The identification confound, though exemplarily disclosed, is broader than the paper admits — and the paper's own framing still asserts the unidentified attribution. **(Major.)**

See §7 below for the full argument. In brief: §6.1 names *one* rival (generic stochastic
regularisation) and costs the control for it. At least three further rivals predict the same
results and are not mentioned: positional/RoPE augmentation, attention-denominator calibration,
and (for the extrapolation results specifically) effective-context-length reduction. Meanwhile
the title, abstract, contributions and conclusion continue to attribute everything to
*sparsity*. The honest disclosure in §6.1 is not propagated to the claims.

### W11. Reproducibility falls short of the paper's own stated value proposition. **(Minor–Major.)**

The paper's pitch is that its contribution is "correctness and coverage." Yet: raw evaluation
TSVs "live on cluster scratch"; the artifact is "compiled digests"; checkpoints are not
mentioned as released; the front matter cites eight internal memoranda
(`ADDENDUM_v8_WHAT_CHANGED.md`, `SELECTION_BIAS.md`, `CONFIG_MISLABEL_RESOLVED.md`, …) as
authority, none of which a reviewer or reader can inspect; and §5.1's key selection-bias defence
("`crossover_interaction_test.py` contains no `argmin`, no `min()` and no 'best'") is a claim
about a file I cannot open. A paper whose entire value is verifiability cannot ask to be taken on
trust about verification. Also note the mild irony that the *no-argmin* defence is offered for
`crossover_interaction_test.py` while the headline statistic is stated to come from
`crossover_global_test.py`.

**Fix.** Release the analysis scripts and the compiled per-cell perplexity tables (not just
digests) as supplementary material. This is cheap and would materially raise my score.

### W12. Correlated counts are presented as if they were independent replications. **(Minor.)**

"45 of 45 seeded runs," "9 of 9 cells at 3B," "58 of 62 matched paired cells," "14 of 15 cells,"
"12 of 15." These are counts over crossed factorial designs (5 seeds × 3 corpora × 3 arms;
budgets × corpora), not independent trials. The paper does concede that corpora are not
independent replicates (limitation 7) and that win-counts mix loose and tight halves (§5.1,
§5.4), which is good — but "45 of 45" still reads as 45 independent confirmations and should be
reported as, e.g., "all 5 seeds, in all 3 corpora, for all 3 arms."

### W13. Scholarship gaps. **(Minor.)**

- §2 states "we are unable to cite a specific source for the quantisation-aware-training
  principle." QAT has canonical references (Jacob et al., CVPR 2018; Krishnamoorthi 2018). This
  reads as a search failure rather than a genuine gap, and it is odd in a paper that verified
  every other citation by fetching arXiv abstract pages.
- Bengio et al., "Curriculum Learning" (ICML 2009) appears in the references but is cited nowhere
  in the text. Given M2D20/D→M anneal arms, it presumably *should* be cited — the anneal arms are
  a curriculum.
- The regularisation framing invokes dropout but not the more directly relevant literature on
  structured/scheduled DropConnect-style masking or on training-time perturbation for robustness
  transfer, which would sharpen §6.1's rival hypothesis.
- The paper's own front matter says "the addendum supersedes it," which is a workflow artifact
  that should not appear in a submission.

### W14. The dose-response "plateau" and "peak" are asserted without a test. **(Minor.)**

§5.2 describes the shape as strengthening to 1.5× (−9.31%), plateauing to 2.0× (−9.06%), then
decaying at 3.0× (−2.93%). The 1.5× vs 2.0× difference is 0.25 percentage points across three
correlated corpora with no reported uncertainty; calling it a plateau, and calling 1.5× a peak,
is not supported. The 3.0× decay is large enough to be real, and the paper appropriately flags
that it is one length and one reversing corpus (limitation 4). Restrict the claim to
"strengthens from 1.0× to ~1.5–2.0×, then decays."

### W15. Presentational. **(Minor.)**

Figures are referenced by dual numbering ("Fig. 1" in-text vs `fig10_*.png` on disk) with an
appendix mapping table — workable but confusing. Figure paths are `../paper/figures/`, i.e.
outside the manuscript root the appendix declares. No figure is discussed in enough detail to
carry an argument; each is illustrative only. §5.5's headline number (M2D20 33.801 vs Dense
26.860 vs Mixed 19.421) is stated without units or corpus-level context beyond "FineWeb
full-attention cell."

---

## 6. Soundness of the statistics

**Item 0 — what checks out.** I verified the paper's internal arithmetic and it is sound. Under
C = [log(mix_tight) − log(dense_tight)] − [log(mix_full) − log(dense_full)], every shared cell of
Table 5 reproduces from Tables 2 and 3 to within rounding: 8k arXiv (−7.04%, +3.49%) → −10.73%
[reported −10.72%]; 8k FineWeb → −4.12% ✓; 8k PG19 → −6.29% ✓; 16k arXiv (−10.14%, +4.11%) →
−14.72% [reported −14.70%]; 16k FineWeb → −4.09% ✓; 16k PG19 → −8.40% [reported −8.39%]. The
12-cell mean is −7.085% (reported −7.08%); the 9-cell ≤2.0× mean is −8.47% (reported −8.47%);
2/252 = 0.007937; 0.05/0.00794 = 6.30. This level of internal consistency is rarer than it should
be and I credit it.

**Item 1 — the permutation scheme is the whole ballgame, and it is unjustified.** See W1. The
paper reports both floors — 2/252 = 0.00794 (unpaired) and 0.0625 (paired-sign) — and adopts the
one that is below α while the other is above it, on the strength of a single asserted clause
("seeds share an index across arms but are independent runs") that Figure 6's caption directly
contradicts ("the pairing here is genuine"). Under the sharp null, free permutation of all ten
run labels is exact only if the ten runs are exchangeable; if seed *k* fixes initialization
and/or data order identically for Dense-*k* and Mixed-*k*, the runs form five positively
correlated pairs, the randomization was blocked, and the design-appropriate test permutes within
blocks. **This is not a technicality: it is the difference between p = 0.0079 and p ≥ 0.0625, and
therefore between the paper's headline claim standing and falling.** The paper must resolve it
explicitly and, if the design is blocked, must stop claiming α=0.05 significance.

**Item 2 — the p-value does not mean what the reader will take it to mean, and the paper half-says
so.** With perfect separation, p = 2/252 *exactly*, invariantly, regardless of effect magnitude.
The test is therefore equivalent to a two-sample rank statement: "the five Dense run-level
statistics and the five Mixed run-level statistics do not interleave." It carries no information
about how large the gap is, and the p-value would be identical if mean C were −0.1% instead of
−7.08%. The authors state this correctly and prominently ("0.00794 is the *floor* … it certifies
perfect separation between arms, not a vanishingly small p-value") — genuine credit — and then
undercut it three times with "surviving by a factor of 6.3×" (W8). The correct summary statistic
here is the effect size with a CI, plus the separation statement; the p-value adds almost
nothing.

**Item 3 — the per-run statistic is never defined.** C as written in §3.4 is a function of *arm
means* (mixed_tight, dense_tight, mixed_full, dense_full). But a permutation over ten run labels
requires a statistic computable for any relabelling, which in turn requires a *per-run* quantity
whose arm means are then differenced. Presumably that quantity is the within-run budget slope
s_r = log(ppl_r,tight) − log(ppl_r,full), with C = mean(s_Mixed) − mean(s_Dense), and "every
Dense run's pooled statistic lies below every Mixed run's" is a statement about s_r. That is a
sensible and correct construction — but it is never written down, and the reader is left to infer
the estimand from a sentence in §5.1. Given that the entire inferential content of the paper is
this one test, the statistic must be specified formally, including how the 12 cells are pooled
into a single per-run number (mean of s_r across cells? mean of standardized s_r? equal weights?)
and whether pooling is before or after the arm difference.

**Item 4 — the pooling is valid for permutation purposes, and the paper defends it correctly.**
A frequent reviewer error would be to object that the 12 cells are not independent. They are not,
but permutation validity requires exchangeability of the *unit labels* (runs), not independence
of the cells, so pooling correlated cells into one statistic is legitimate and the resulting test
remains exact. §4.3's distinction between "aggregating raw perplexities across incommensurable
grids" (refused) and "pooling the same statistic C computed identically at each length"
(permitted) is the right distinction and is well made. I raise no objection here.

**Item 5 — but the pooling weights and cell set are unjustified forks.** Twelve cells, equal
weight, arithmetic mean, no sensitivity analysis. Only 1 of 3 corpora is in-corpus (§3.2), so the
pooled mean weights two out-of-corpus evaluations at 2/3. 30k is excluded from the pool without
statement of a rule. The C values range from +6.27% to −14.70%, so the mean is not a summary of a
homogeneous quantity. See W7 for the fix.

**Item 6 — the null hypothesis being rejected is broader than the alternative being claimed.**
The exact permutation test's null is the sharp null of no arm effect on the run-level statistic.
Rejection licenses "the arms differ in budget-slope." C is level-invariant by construction — a
genuine and well-argued design choice (§3.4: "neutralises the objection that arm-relative
statistics flatter a weaker baseline") — so rejection is not driven by Mixed simply being a worse
LM. Good. But rejection still does not license "crossover" (W2), and the paper's language slides
between the two throughout.

**Item 7 — multiplicity is handled correctly for the global test and incoherently for the
marginals.** The global test genuinely requires no correction: one statistic, one test, α=0.05.
Correct. The marginals in Tables 2 and 3 are 15 tests per arm-pair per length, correctly noted as
requiring α=0.0033, correctly noted as below the floor, and correctly labelled descriptive. Also
correct. What is *not* correct is then using those descriptive cells as the evidentiary basis for
"the sign flips in 3 of 3 corpora in span and 2 of 3 out of span," which appears in the abstract,
§1, §5.1 and the conclusion, and which is the paper's actual headline. Either the marginals
support inference or they do not.

**Item 8 — garden of forking paths.** Honestly and unusually well disclosed (limitations 8 and
14; §5.1's selection-bias paragraph; Appendix C), but not resolved. Three specific forks: the
choice of permutation scheme (Item 1) — the most consequential, and the only one where the two
branches straddle α; the switch from per-cell family to global pooling, made after observing that
the former would fail (W7); and the cell set / weighting (Item 5). The paper's mitigations —
hardcoded endpoints verified by code inspection, and reported negatives — are real but partial.
Note in the paper's favour: it *did* refuse the one fork that would have helped it (dropping
3.0×, §5.1), which is meaningful evidence of good faith.

**Item 9 — the endpoint pre-specification defence is weaker than presented but not unreasonable.**
§5.1 argues the interaction contrasts "hardcoded ladder endpoints" with "no `argmin`, no `min()`
and no 'best' anywhere in the statistic," and explicitly concedes this is verified from code
rather than preregistered. That concession is appropriate. Two residual points: the *ladder
design itself* (which k values, hence which extremes) was chosen by the authors, so
"pre-specified" means "chosen before the analysis" not "chosen without knowledge of the system";
and §4.2 identifies matched ~4k-attended-token points (k=31 at 8k vs k=32 at 16k) which would
have been an equally principled endpoint choice with a much smaller effect (Table 2 row k=31 is
+2.60/+1.38/+1.27 and Table 3 row k=32 is +0.52/+0.89/+0.64). The choice of extremes maximises C.
I do not think this is misconduct — extremes are the natural endpoints of a crossover analysis —
but it should be sensitivity-analysed.

**Item 10 — power and the meaning of "perfect separation" at n=5.** Perfect separation of 5 vs 5
is achieved by a systematic difference of *any* magnitude relative to across-seed sd. With sd
unreported (W6), the reader cannot tell whether the separation reflects a large effect or a tiny
but perfectly consistent one. Table 6's sds (0.21–0.42 on quantities of size 4–9%) hint that
across-seed noise is small relative to the effects, which would be reassuring — but those sds are
for a different quantity, and the corresponding numbers for Tables 2/3/5 are absent.

**Item 11 — the noise-band inconsistency.** §5.3 establishes a ±1.6–2.4% window-resampling band
and uses it, correctly and to the authors' credit, to disqualify their own in-span interior
gains. That band is not applied to Tables 2 and 3, where 10 of 12 loose-budget deltas fall inside
it (W5). If windows are shared across arms the band is common-mode and largely cancels — but the
paper does not say, and the standard must be applied consistently in either case.

**Verdict on §6.** The statistical *machinery* is correctly chosen in kind (exact permutation
over whole training runs is exactly the right instrument here, and permuting runs rather than
cells is the right unit), the arithmetic is exact, and the self-criticism in §3.4 is better than
most published methods sections. But the *specification* is incomplete (Item 3), the
scheme choice that produces significance is unargued and internally contradicted (Item 1), the
tested estimand is not the claimed estimand (Item 2 of §5 / W2), and the p-value is repeatedly
dressed up as a margin it is not (W8). As it stands, I do not think the inference supports the
headline claim.

---

## 7. Identification / causal attribution

**The paper's own confound (§6.1), assessed.** The authors state it better than I could: every
non-Dense arm differs from Dense in *two* ways — the attention is sparse, and it is stochastically
corrupted during training — and a purely regularisation-based account predicts *the entire result
set*: the crossover (regularisation costs in-distribution fit, buys robustness to ablation), the
inverted-U dose-response (helps under moderate perturbation, cannot help under severe), Resampled
> Fixed (more diverse corruption regularises more), the recovery-fraction ordering, and Mixed's
reduced across-seed variance. They further observe that two of their *new* results strengthen the
rival account: 0.023 nats is a regulariser-sized in-distribution cost, and −2.21% compute means
the intervention behaves like a cheap regulariser rather than a capability change.

I agree with every word of that, and I want to state plainly that **the disclosure does not
rescue the claim — it identifies a gap that the title and abstract then walk straight past.** The
paper is called "Sparsity Tolerance Is Bought, Not Free"; the abstract attributes the crossover to
"a model trained under block-sparse attention"; contribution 1 claims "the sparse-training/deployment
interaction"; the conclusion says "sparse-attention pretraining … moves them along a trade." By the
paper's own §6.1, none of these is identified. The correct headline, given the evidence actually
in hand, is: *training under a resampled stochastic block mask* buys tight-budget robustness at
the cost of loose-budget quality, **and we cannot yet say whether the sparsity or the stochasticity
is responsible.** That claim is fully supported (modulo §6's statistical issues) and is still worth
publishing.

**Does the confound undermine the practical recommendation?** Partly not, and the paper should
say so. If a practitioner's question is "should I pretrain under a resampled block mask if I
intend to deploy sparse?", the answer is the same whichever mechanism is operative. The confound
bites on the *scientific* claim (sparsity as mechanism) and on *generalisation* (if it is generic
regularisation, cheaper interventions may do as well or better, and the "match training to
deployment" story is wrong). Distinguishing these two readings explicitly would strengthen the
paper at zero experimental cost.

**Rivals the paper does not name.** §6.1 treats "generic stochastic regularisation" as *the*
alternative. There are at least three more, each of which predicts specific results the paper
reports:

- **R1. Positional / effective-context augmentation.** A random block mask deletes contiguous key
  blocks, so the *realised* relative-position distribution seen by each query during Mixed
  training is far more varied than Dense's, and the realised effective context length is
  shorter and variable. This is a known route to improved length extrapolation. It predicts:
  the crossover is *larger* out of span than in span (Table 3 vs Table 2: −10.14% vs −7.04% —
  observed); an inverted-U in extrapolation ratio (observed); the interior optimum being a
  "length-extrapolation repair" (the authors' own §5.3 conclusion); and Figure 3's position-decay
  story. Critically, **unstructured attention dropout would not reproduce R1** — it does not
  delete contiguous blocks and does not alter the realised position distribution the same way. So
  the proposed 224-GPU-h control, even if it returns a null, would *not* discriminate sparsity
  from R1. This weakens the paper's claim that the named control would "substantially strengthen"
  the attribution.
- **R2. Attention-denominator / logit-scale calibration.** A model trained with fewer attended
  keys is habituated to smaller softmax denominators and different attention entropies. At
  deployment under a tight budget, Dense is out-of-calibration and Mixed is not. This predicts the
  tight-budget win, the crossover, the deepening with budget tightness, and — notably — the
  passkey dissociation of §5.6 (Dense is the better LM but mis-calibrated under budget
  constraint). It is testable cheaply and without training: measure attention entropy and
  denominator statistics per arm under each budget, or apply a per-budget temperature/norm
  recalibration to Dense and see how much of the gap closes. **This is an evaluation-only
  experiment and would cost near-zero GPU time.** I would consider it a more efficient use of
  resources than the 224-GPU-h control.
- **R3. Effective-FLOP asymmetry.** Arms are step-, token- and batch-matched (§3.2, §5.7) but
  *not* attention-FLOP-matched — Mixed attends to fewer keys, which is exactly why it is 2.21%
  faster. So Dense receives strictly more attention computation per token. This is a small effect
  and cuts *against* the paper's result (Mixed wins tight-budget despite less compute), so I raise
  it for completeness rather than as a threat; but the paper describes the arms as "compute-matched"
  in the contributions list, which is not accurate.

**Do the existing controls isolate anything?**

- **Fixed vs Resampled (§5.8)** varies the *diversity* of the corruption, not its *kind*. The
  paper says exactly this, unprompted. It also notes it is n=1 per arm. Correct on both counts;
  it supports "resampling matters" and nothing about sparsity-vs-stochasticity. Note further that
  58/62 "matched paired cells" at n=1 per arm is a count over correlated cells from two runs — it
  is one comparison, not 62.
- **In-span vs out-of-span (§5.3)** is a genuine, well-executed control and does the work claimed
  of it: it isolates the interior optimum as a length-extrapolation phenomenon. It is the best
  control in the paper. It is also, note, *consistent with R1* and does nothing to separate
  sparsity from stochasticity.
- **Anneal direction (M→D vs D→M, §5.9)** is 1.2B, n=1 per arm, and correctly flagged as
  directional. It could in principle bear on mechanism (does the benefit come from *early* or
  *late* exposure?) but at n=1 it cannot.
- **The 3B tier** cannot control anything at n=1; the loose-budget sign reversal there is
  additionally confounded with the 6.8× token-budget difference (W9), which is a second
  uncontrolled explanation for one of the paper's four headline findings.
- **Held-out selectors (§3.3, Figure 5)** would be a meaningful generalisation control *if* the
  headline tables use a held-out selector — which the paper does not say (W3). If Tables 2–3 use
  the random-mask ladder, then Mixed is evaluated in-distribution and Dense out-of-distribution,
  and train/test-distribution match is a fourth uncontrolled explanation for the headline itself.
  This is the single most important ambiguity in the paper.

**Summary of §7.** The experiments do not isolate the claimed mechanism, and the authors say so
for one of four rival explanations. The remaining three (R1 positional augmentation, R2
denominator calibration, and the possible selector circularity of W3) are not addressed, and R1
in particular would survive the very control the paper proposes as decisive. The honest disclosure
in §6.1 earns real credit and I would not want it removed or softened — but it should be
propagated into the title, abstract and contributions, and it should be *widened*.

---

## 8. Questions for the authors

1. **(Most important.)** What exactly does seed 42–46 control — initialization, data order, or
   both — and does the *same* seed value produce the *same* data order in the Dense and Mixed
   arms? If yes, why is an unrestricted C(10,5) permutation valid rather than a within-seed
   blocked permutation? Please report the paired/blocked permutation result. Given the paired
   floor you yourselves state is 0.0625, does the headline claim survive at α=0.05 under the
   design-appropriate scheme? If not, will you restate the claim without an α threshold?
2. Please reconcile §3.4 ("The test is **unpaired**: … independent runs") with Figure 6's caption
   ("**paired across training seeds. The pairing here is genuine**").
3. Write down the **per-run** statistic formally. What scalar is computed for each of the ten
   runs, and how are the 12 cells pooled into it (before or after the arm difference; equal
   weights; mean or median)?
4. **Which selector generates Tables 2 and 3** — `moba_topk`, the random-mask ladder, or
   something else? If the random mask: how do you address the objection that Mixed is being
   evaluated in-distribution and Dense out-of-distribution, making the crossover partly a
   train/test-match artifact? If `moba_topk`: how does that square with §3.3's statement that the
   random-mask ladder is "the only fully conditioned cross-scale surface"?
5. C < 0 is produced both by a crossover and by a uniform win with a flatter slope — your own 3B
   Table 4 is the latter. Since the global test is on C, what test supports the *sign flip*
   specifically? Would you run an intersection-union test (D_full > 0 **and** C < 0), and does it
   pass at n=5?
6. **Are the held-out evaluation windows identical across arms and seeds?** If yes, please say so
   explicitly — it largely neutralises the concern that 10 of 12 loose-budget deltas fall inside
   your own ±1.6–2.4% window-resampling band. If no, how do you defend the FineWeb and PG19
   loose-budget cells as effect sizes given you (rightly) refuse to defend the sub-band in-span
   gains in §5.3?
7. Please add **across-seed standard deviations to every cell of Tables 2, 3 and 5**, and a
   confidence interval (permutation-inverted or bootstrap) for mean C.
8. Mixed's sparsest training exposure is nrb=11/64 ≈ 0.17 retained, but the headline tight
   endpoint is 0.0625 — ~2.7× tighter than anything seen in training. Does the effect size track
   the distance between deployment budget and training-mask distribution? This is
   evaluation-only and you already have the checkpoints.
9. The 365M and 3B tiers differ by 6.8× in training tokens (7.21B vs 49.15B). How do you exclude
   token budget / tokens-per-parameter as the cause of the loose-budget sign reversal you
   attribute to *scale*? Can the 1.2B tier speak to this at all?
10. Would attention-entropy or softmax-denominator statistics per arm and budget (an
    evaluation-only measurement) discriminate a **calibration** account (R2 above) from your
    sparsity account? Have you tried recalibrating Dense per budget?
11. Would unstructured attention dropout — which does *not* delete contiguous blocks and does not
    reshape the realised relative-position distribution — actually discriminate sparsity from the
    **positional-augmentation** account (R1 above)? If not, is the 224-GPU-h control the right
    control?
12. §5.1 defends the absence of selection bias via inspection of
    `crossover_interaction_test.py`, but the headline statistic is attributed to
    `crossover_global_test.py`. Which file produces the reported p, and does the same no-argmin
    property hold of it?
13. Will you release the analysis scripts and the per-cell perplexity tables (not merely
    "compiled digests")? The paper's stated contribution is verifiability, but eight internal
    memoranda are cited as authority and none is available to a reader.
14. Is the 1.5× vs 2.0× difference (−9.31% vs −9.06%) resolvable at your noise level? If not,
    please drop "peaks at 1.5×" and "plateaus."
15. Appendix C item 8 says the 365M retrieval claims withdrawn on the basis of the (now retracted)
    mislabel "remain withdrawn here pending an explicit author decision." What is the decision,
    and what would change if they were reinstated?

---

## 9. What single change would most increase my score?

**Resolve the permutation-scheme question (W1 / §6 Item 1) and report the design-appropriate test
as primary.**

State unambiguously what seed 42–46 controls across arms. If the design is blocked by seed, run
and report the within-seed paired permutation test, accept p ≥ 0.0625, and rebuild the claim on
effect size plus perfect separation plus cross-corpus consistency rather than on clearing α=0.05.
If the runs are genuinely independent, justify that explicitly and show the paired test as a
robustness check anyway. Either way, delete "6.3× margin" everywhere.

This is the highest-value change because it is the *only* issue where the two branches lead to
materially different scientific conclusions, it costs zero GPU time, and it is entirely within
the authors' control today. A paper that says "the arms separate perfectly on 5 vs 5 seeds, with
mean C = −7.08% [CI], which under the design-appropriate blocked randomization test cannot reach
p < 0.0625 at this sample size — and here is why we believe it anyway" would be *more* credible
than the current draft, not less, and would be consistent with the standard of self-criticism the
authors already meet in §3.4 and §5.3.

**Close seconds**, in order: (a) answer Q4 — name the selector behind Tables 2–3, since a
random-mask ladder would make the headline partly circular; (b) either retitle to
"training under a resampled stochastic block mask" or run a control that actually discriminates
the mechanism (note R1 means attention dropout may not be that control); (c) add uncertainty
quantification to every headline table.

I want to close by noting that this paper's *disclosure* practices are better than the great
majority of submissions I review, and I have tried hard to score the evidence rather than the
candour. My criticisms are not that the authors hid things; it is that several of the things they
disclosed — the paired floor of 0.0625, the noise band of ±1.6–2.4%, the 7× token-budget gap
between tiers, and the identification confound itself — are more damaging to the headline claim
than the paper's own framing acknowledges. Propagating those disclosures into the claims, rather
than confining them to the limitations section, is what would make this a clear accept.
