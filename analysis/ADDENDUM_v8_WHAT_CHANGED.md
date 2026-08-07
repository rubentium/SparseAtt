# Addendum for v8: what changed since v7, and what must change in the draft

You are revising an existing paper draft (v7) into v8. This file is the authoritative
record of evidence obtained **after** v7 was written. Where this file and the v7 draft
disagree, **this file wins**. Every number here has been verified against primary
sources (training logs, configs, raw eval TSVs) on the cluster.

---

## 0. Summary of the change in the paper's inferential spine

v7's central statistical claim was: *"all six corpus x span interaction cells survive
Bonferroni at p=.0079 against alpha=.00833"* — a margin of about **4.8%**.

That framing is now **superseded and must be removed**. It was fragile for a reason
that turned out to be diagnostic (Section 2). v8's claim is a **single global
permutation test** that clears alpha=0.05 by a factor of **6.3x**.

---

## 1. NEW RESULT: extrapolation dose-response (eval-only, zero training)

Campaign `SEED365M_EXTRAP_20260807`: **90/90 jobs, zero failures.** No training. It
evaluates the *same* ten 365M checkpoints (5 Dense, 5 Mixed) already used for the
headline result at two **new** sequence lengths, 12,288 and 24,576, neither of which
those checkpoints had ever been evaluated at. This is genuine out-of-sample evaluation.

Statistic (unchanged from v7):
`C = [log(mixed_tight) - log(dense_tight)] - [log(mixed_full) - log(dense_full)]`,
budget-matched per length; `C < 0` means the crossover is present.

| ratio | eval len | arXiv | FineWeb | PG19 | mean C |
|---|---|---|---|---|---|
| 1.0x | 8192  | -10.72% | -4.12% | -6.29% | -7.04% |
| 1.5x | 12288 | -13.69% | -5.78% | -8.46% | **-9.31%** |
| 2.0x | 16384 | -14.70% | -4.09% | -8.39% | -9.06% |
| 3.0x | 24576 | -12.31% | **+6.27%** | -2.74% | -2.93% |

### How this MUST be described

The effect is **NOT monotone in extrapolation ratio.** It strengthens from 1.0x, peaks
around 1.5x-2.0x, then **decays sharply at 3.0x**, where FineWeb **reverses sign**
(+6.27%). 

**Do not write that the effect deepens monotonically with extrapolation.** An earlier
reading of partial data (1.0x-2.0x only) suggested that; the completed 3.0x point
refutes it. Check the v7 text for any surviving "monotone"/"deepens with extrapolation"
phrasing about *extrapolation* and fix it. (Note: v7 also uses "monotone" correctly in
other contexts, e.g. monotone in *budget tightness* — do not blindly delete those.)

Frame the inverted-U as a **finding, not a weakness**: the benefit has an operating
range rather than growing without bound, and we show where it stops. It is consistent
with the independently observed G2 365M U-curve. A plausible saturation account: the
sparse-trained advantage requires the tight budget to remain informative, and by 3.0x
the retained context is too small a fraction of the sequence.

---

## 2. NEW RESULT: the global test replaces per-cell Bonferroni

**The problem with v7's framing.** Every per-cell interaction test is an exact unpaired
permutation test over 10 whole training runs, so the smallest attainable p-value is
2/252 = **0.00794** — a hard floor. Every cell sits exactly on it (perfect arm
separation). Under Bonferroni:

- family of 6 -> alpha = 0.00833 -> passes by 4.8% (v7's claim)
- family of 9 -> alpha = 0.00556 -> **nothing can pass, at any effect size**

So adding the new, entirely confirmatory 12k data would have made the v7 claim
"fail". That is a property of the *test's granularity*, not of the world. Splitting one
scientific claim into an ever-growing family of floor-limited tests is self-defeating.

**The fix.** Test the actual claim once. The **same ten training runs** underlie every
corpus and every extrapolation ratio, so a single permutation of those ten runs induces
a statistic for all cells simultaneously. We use one global statistic — the mean
difference-in-differences across all pooled cells — and one exact permutation
distribution over the C(10,5)=252 relabellings.

**Result (primary, `analysis/crossover_global_test.py`):**
- 12 cells pooled (4 extrapolation ratios x 3 corpora)
- global statistic **mean C = -7.08%**
- exact permutation **p = 0.00794 (2/252)**
- single test, **alpha = 0.05, no correction needed**
- **survives with a 6.3x margin**

**Honesty requirements for this section:**
- State plainly that p = 0.00794 **is the floor** of the permutation distribution. It
  certifies *perfect separation* between arms at n=5, not a vanishingly small p-value.
  The floor is a property of n=5; it cannot be beaten without more seeds.
- Report that including 3.0x **dilutes** the global mean (-7.08% over 12 cells versus
  -8.47% over the 9 cells at <=2.0x). We retain 3.0x in the primary analysis anyway,
  because excluding it *after observing that it weakens the result* would be exactly
  the selection bias the paper disclaims elsewhere. Say this explicitly; it is a
  credibility asset.
- Keep the marginals discussion: the 15 per-budget marginals require alpha=0.0033,
  which is below the 0.0079 floor and therefore unreachable at any effect size. Those
  are reported uncorrected and used only descriptively. This was correct in v7.

---

## 3. RESOLVED: 3B Dense baseline is healthy (was a threat to validity)

Final validation at step 100k: **Dense 2.2856 (ppl 9.83)**, M->D20 2.2881 (9.86),
Mixed 2.3086 (10.06). Zero NaN/Inf, no loss spikes.

This **inverts** a threat into a result: Dense is the **strongest language model** of
the three and *still* fails in-span passkey retrieval (0.390 EM vs Mixed 0.982). That is
a **dissociation**: LM quality and budget-constrained retrieval robustness come apart.
Present it that way.

*Limitation to state:* all `dense_3b_*.log` files are resume logs; the earliest recorded
validation is step 82,750, so only the final ~17k steps are directly certified. wandb
holds 66 runs but none are 3B.

---

## 4. RESOLVED: compute matching (reviewers asked if Mixed just got more compute)

Effective batch is pinned at **60 sequences / 491,520 tokens per step** in **all 18** 3B
log headers, with gradient accumulation offsetting world size (15 at 4 GPUs, 10 at 6
GPUs). **GPU count therefore confounds nothing.**

Wall-clock per step: Dense 4432.4 ms (738.7 GPU-h), Mixed 4334.5 ms (**-2.21%**),
M->D20 4355.2 ms (-1.74%).

**Mixed bought its robustness with 2.21% LESS compute**, paying 0.023 nats of
in-distribution loss. Arms are step-, token-, and batch-matched.

---

## 5. RESOLVED (split verdict): selection bias

- **The headline is immune.** `crossover_interaction_test.py` hardcodes the endpoints
  (k=64/4 and k=128/8). There is no `argmin`/`min()`/`best` anywhere in the statistic.
  Report this explicitly.
- **Conceded for the in-span control.** Those 0.18-0.55% effects *are* argmin-selected,
  and they are **smaller than the +/-1.6-2.4% window-resampling noise**. Do not defend
  them. What legitimately survives selection: the seed-stability of the argmin
  *location*, and the selection-invariant in-span vs out-of-span magnitude gap.

---

## 6. RETRACTED: the "dense mislabel" disclosure in v7 was itself wrong

v7 disclosed that some Dense checkpoints might be mislabelled. **That disclosure is
withdrawn**; it was a serialization artifact. Three independent legs:

1. `configs/ladder8k/dense.json` sets `dense_mode: true` with an `output_dir` matching
   the exact checkpoint directory.
2. At `sparseatt/sparse_attention.py:286`, `dense_mode` routes to plain causal SDPA;
   the nrb / mask-pool fields are read **only** on the sparse branch.
3. `dense_mode` is a **runtime** attribute (`enable_dense_mode()`, `model.py:285`) and is
   **never serialised** into the checkpoint's `config.json`. Therefore *every* Dense
   checkpoint looks sparse when that file is read in isolation.

The empirical leg of the original suspicion ("0.42 retrieval isn't dense-like") also
fails: the independently verified-healthy 3B Dense scores 0.390.

**Author decision, still open:** whether to reinstate the 365M retrieval claims that v7
withdrew on the basis of this now-retracted mislabel. Flag this in your output; do not
silently reinstate them.

---

## 7. Verified training configuration (v7 was under-specified AND wrong on tokens)

Reviewer B judged the intervention under-specified. Fold this into the method section.

- **365M:** hidden 768, intermediate 3072, 28 layers, 6 heads, 2 KV heads; 44,000 steps;
  **7.21B tokens**; effective batch **20 seqs/step** (163,840 tokens/step) at 8192 context.

  > **CORRECTION (supersedes `TRAINING_CONFIG_VERIFIED.md`).** That file lists 21.63B
  > for the 365M tier. **It is wrong by 3x.** It applied the *3B* tier's 491,520
  > tokens/step (60 seqs) to the 365M tier, but the 365M logs state
  > `Effective batch size (seqs/step): 20`, i.e. 163,840 tokens/step, giving
  > 44,000 x 20 x 8192 = **7.21B**. Independently corroborated by the same log header:
  > 44,000 x 20 = 880,000 sequences over a 3,027,764-example split = **0.29 epochs**,
  > exactly the "0.29 epochs" the header reports. Use **7.21B**. Do not write 21.63B.
- **3B:** hidden 2304, intermediate 7936, 36 layers, 24 heads, 8 KV heads; 100,000 steps;
  **49.15B tokens**.
- Shared: lr 5e-4, cosine schedule, 750 warmup, weight decay 0.01, grad clip 1.0, bf16,
  DDP. Seed 42; the 365M seed sweep is 42-46.
- **Mixed's mixture:** nrb in {63, 47, 31, 21, 11}, block size 128, 10,000-mask pool.

**CORRECTION — v7 states 60B training tokens for 3B. That is wrong; it is 49.15B**
(a 22% overstatement). The "60B" was taken from a *directory name* (`l8k3b_dense_60b`)
and treated as a measurement. Fix every occurrence.

**Important and currently unstated:** the **training data is FineWeb only**. arXiv and
PG19 are **evaluation-only** corpora. So two of the three evaluation corpora are
out-of-corpus by construction. State this plainly in the method section — it
strengthens the generalisation claim and its omission looks evasive.

---

## 8. NOT RESOLVED — the top remaining threat. Must be disclosed in Limitations.

Blind reviewer A rates this **borderline-fatal**: **there is no non-sparse corruption
control.**

Every non-Dense arm differs from Dense in **two** ways at once: attention is (a) sparse,
and (b) stochastically corrupted during training via a resampled mask pool. The paper
attributes everything to (a). A generic account resting only on (b) — "training under a
stochastic masked attention distribution acts as a regulariser" — predicts the **entire**
result set with nothing specific to attention sparsity: the crossover, the inverted-U,
Resampled > Fixed, the rho ordering, and the reduced seed variance.

Two of our *own new results* make this alternative **stronger**: Mixed pays only 0.023
nats (regulariser-sized) and uses 2.21% **less** compute.

Fixed-vs-Resampled does **not** settle it: both arms are sparse, so it varies the
*diversity* of corruption, not its *kind*. It is also n=1.

**Write a Limitations paragraph that does all of this:**
- states the confound in the reviewer's own terms, without minimising it;
- names the settling experiment concretely: Dense + attention/key dropout at 365M,
  **5 seeds**, calibrated to the same 0.023-nat deficit, run through the identical DiD;
- gives its cost honestly: **~44.8 h/seed on one H100, ~224 GPU-h total** (measured, not
  estimated);
- explains why 5 seeds is a **hard floor**: at 3v3 the permutation test's *best
  attainable* p is 2/20 = 0.10, above alpha, so a 3-seed control cannot return a
  significant result at any effect size;
- states that a null result would strengthen the causal claim and is publishable.

A short, reduced-scope continuation control (resuming the existing Dense checkpoints
with attention dropout) is **in progress but NOT complete**. **Do not report any result
from it.** You may note that a reduced-scope version is underway.

---

## 9. Housekeeping the draft still needs

- **`[verify]` tags: 0 remaining.** All 15 works were verified by fetching arXiv abstract
  pages. See `REFERENCES.md`. Note StreamingLLM is **2309.17453** (a web search returned
  a wrong ID, 2310.03606). Dropout (JMLR 2014) and Curriculum Learning (ICML 2009)
  predate arXiv posting for those venues and are cited by venue record. There is **no
  citation** for the quantisation-aware-training mention; do not invent one.
- **Figures:** all 13 render and are embedded at 17 sites under `paper/figures/`. Do not
  break these paths. Fix any caption phrased as an instruction ("this figure should
  show...") and any inconsistent figure numbering.
- Remove "existing registry" language (reviewer B flagged it as unexplained jargon).
- Reviewer A flagged a **self-contradictory sentence in Section 1**; find and fix it.
- **Related work** must position attention dropout and conditional computation — the
  same literature the Section 8 control speaks to.
- **Length: both drafts are over the 9,000-word target** (Opus 10,131; GPT 9,658).
  v8 must come in **at or under 9,000 words**. The Bonferroni-vs-global-test change is
  a net simplification and should free space.
