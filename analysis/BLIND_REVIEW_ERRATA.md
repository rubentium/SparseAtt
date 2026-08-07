# Blind review round 2 — verified errata

Four blind reviewers (2× Claude Opus 5, 2× GPT-5.6-sol), each reading exactly one
anonymised draft with **no project context** and no access to data, figures or the other
draft. Scores: Opus→A 4.0, Opus→B 4.0, Sol→A 4.0, Sol→B 3.8.

Contrast with the earlier *contextual* rating round (5.8–6.5). Cold blind reading costs
~2 points. The blind numbers are the honest estimate.

Below: every reviewer claim I checked against primary data, and the verdict.

---

## CONFIRMED — my errors, must be fixed

### E1. Evaluated-token counts are NOT identical (raised by 2 reviewers)
I claimed "48×8192 = 24×16384 = 393,168 evaluated tokens" in
`INSPAN_CONTROL_WITHINTIER.md`, in both drafts, and verbally.

Checked the TSV `tokens` column directly:

| campaign | windows | tokens |
|---|---:|---:|
| 8k | 48 | **393,168** |
| 16k | 24 | **393,192** |

The products are 393,216, and one token is dropped per window for next-token prediction
(48×8191 = 393,168; 24×16383 = 393,192). The two campaigns differ by **24 tokens
(0.0061%)**.

**Correct wording:** "393,168 vs 393,192 evaluated tokens, a 0.006% difference" — matched
for practical purposes, but *not* identical. Do not write "the same evaluated-token count".

### E2. "Sign flip in 3/3 corpora" is false OUT OF SPAN (raised by 3 reviewers)
16k FineWeb, Mixed vs Dense: −0.21%, +1.06%, +0.89%, −1.10%, −4.21%.
Mixed is *better* at full attention, so there is no loose-budget deficit to flip from, and
the sequence has two sign changes, not one.

- In span (8k): +3.49 → −7.04 (arXiv), +1.72 → −2.39 (FineWeb), +1.80 → −4.41 (PG19).
  Monotone, single flip, **3/3 correct**.
- Out of span (16k): clean single flip in **2/3**; FineWeb is non-monotone about zero, and
  its full-attention value is p = 0.83, i.e. indistinguishable from zero.

**Correct wording:** "clean crossover in 3/3 corpora in span and 2/3 out of span; FineWeb's
16k full-attention delta is not distinguishable from zero." The "6/6 monotone" claim must
become 5/6.

### E3. Mean-curve and per-seed argmin are silently interchanged
Table 6 reports arXiv/Dense in-span as "+0.00%" (the *mean curve's* minimum is at full
attention) while the text says Dense's argmin is at full in "4/5" seeds. Both are true;
they are different statistics. Per-seed argmins for arXiv/Dense are 31/64/64/64/64.
Label which statistic is which everywhere.

### E4. In-span Mixed argmin is not seed-stable on FineWeb
Claimed "argmin k=31 in 5/5 seeds". True for arXiv and PG19. FineWeb/Mixed is
31/16/16/16/31 — **not** stable. The "perfectly reliable" characterisation covers 2 of 3
corpora.

---

## CONFIRMED — reviewer was WRONG, do not "fix"

### N1. fig5's "Paired across training seeds" is correct
An earlier audit called this a contradiction with the unpaired permutation test.
`collect_365m_paired()` intersects seed sets and takes per-seed differences on matched
seeds — the pairing is genuine. The unpaired test belongs to the ladder analysis, which
compares independently trained arms. Two different analyses, both correctly specified.
Documented in the fig5 docstring so it is not "corrected" into an error later.

---

## RESOLVED IN OUR FAVOUR — see CROSSOVER_INTERACTION_RESULT.md

### R1. "No cell survives Bonferroni" is now FALSE and must be deleted
The multiplicity failure was an artefact of testing 15 marginal cells instead of the single
arm×budget interaction the paper actually claims. Tested correctly: **6/6 corpus×span cells
survive Bonferroni**, each at the exact floor p = 0.0079, with perfect separation between
arms. This converts the most-quoted weakness into the paper's strongest statistical result.

---

## OPEN — cannot resolve without new compute

### O1. Dense baseline health — **RESOLVED, in our favour** (was: raised by 3 reviewers, most dangerous)
Three reviewers proposed the 3B Dense arm was undertrained or defective, which would
mechanically manufacture both the tight-budget robustness gap and the 3B loose-budget
reversal. Tested against the training logs in `checkpoints/*_3b_*.log`.

**Rejected.** Final validation at step 100000:

| 3B arm | val loss | val ppl |
|---|---|---|
| **Dense** | **2.2856** | **9.83** |
| M-D20 | 2.2881 | 9.86 |
| Mixed | 2.3086 | 10.06 |

Dense is the *best* of the three 3B arms on in-distribution language modelling. All arms
decrease monotonically into the LR decay tail, with zero NaN/Inf and no loss spikes.

This converts the threat into a **dissociation result**: Dense is the strongest 3B language
model and still fails in-span passkey at full attention (0.390 EM vs Mixed's 0.982). LM
quality and long-context retrieval are separate axes, and the sparse arms carry a small
in-distribution penalty — consistent with the paper's "robustness is bought, not free" framing.

**Limitation:** `dense_3b_*.log` are all resume logs, earliest validation is step 82750, and
there are no 3B runs in wandb (66 runs, all 365M-era or Aug-2 eval). Only the final ~17k
steps can be certified. Full writeup: `DENSE_BASELINE_HEALTH.md`.

**Note:** this does *not* clear the separate 365M dense-checkpoint config mislabel
(`sparse_stochastic pool=1 nrb=31`), which remains disclosed as-is.

### O2. No compute/FLOP matching (raised by 2 reviewers)
Sparse attention is cheaper per step. Nothing in the paper states whether arms are
step-, token- or FLOP-matched, and no training-time cost is reported. For a paper whose
thesis is that robustness is *bought*, the price is never measured.

### O3. Manuscript not submittable — **RESOLVED**
All citations were `[verify]`; figures were prose specifications, not rendered figures.
Both are now fixed. **`[verify]` count is 0 in both drafts.**

**Citations.** 15 works verified by fetching each arXiv abstract page and confirming the
title matches the identifier — none written from memory. Bibliography: `REFERENCES.md`.
Note the web search returned a *wrong* ID for StreamingLLM (2310.03606); the correct
2309.17453 was confirmed by direct fetch. Dropout (JMLR 2014) and Curriculum Learning
(ICML 2009) predate arXiv posting for their venues and are cited by venue record. The
quantisation-aware-training mention is invoked as a general principle with no citation
claimed, rather than attributed to an invented source.

**Figures.** All 13 rendered PNGs copied from the gitignored `eval/results/` tree into
tracked `paper/figures/`, and embedded as markdown images at their caption sites. Every
referenced path resolves and no rendered figure is orphaned; the four non-primary figures
are carried in a new "Supplementary figures" appendix.

**Metadata recovered as a side effect** (`TRAINING_CONFIG_VERIFIED.md`): full architecture,
optimizer, schedule and data settings read from `configs/` and log headers. This closed the
placeholders that were the stated "largest reproducibility gap".

#### O3a. NEW FACTUAL ERROR FOUND AND FIXED: token budget
Both drafts claimed the 3B campaign trained on **60B tokens**. The true figure is
**49.15B** (100,000 steps x 491,520 tokens/step) — an overstatement of 22%. The "60B"
came from a *directory name* (`l8k3b_dense_60b`) treated as a measurement. The 365M tier
is 21.63B. Verified: all 18 `*_3b_*.log` headers report effective batch 60 seqs /
491,520 tokens per step, with gradient accumulation compensating world size (15 at 4 GPUs,
10 at 6 GPUs), so **GPU count does not confound any arm comparison**.

#### O3b. The "dense mislabel" disclosure was itself wrong — RETRACTED
See `CONFIG_MISLABEL_RESOLVED.md`. The 365M `dense` checkpoint was described as
"a static-mask sparse model" because its config.json reads `sparse_stochastic pool=1
nrb=31`. But the launcher config sets `dense_mode: true`, and under that flag the forward
pass is plain causal SDPA (`sparseatt/sparse_attention.py:286`) — nrb and the mask pool are
read only on the sparse branch. `dense_mode` is a runtime attribute never serialised into
the checkpoint config, so *every* Dense checkpoint looks sparse when that file is read
alone. The second leg ("passkey ~0.42 is not dense-like") also fails: verified-healthy 3B
Dense scores 0.390 on the same probe. **Author decision required** on whether to reinstate
the previously withdrawn 365M retrieval claims.

### O4. Selection bias in "best budget beats full attention"
The best of 5 budgets is chosen and then compared to full attention, with no held-out
adjustment. Most damaging for the in-span 0.18–0.55% effects, which are smaller than the
documented window-sampling sensitivity (−1.6% to +2.4%).
