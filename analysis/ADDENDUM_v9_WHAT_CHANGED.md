# v8 → v9: what changed and why

Three findings from the overnight session. All are **factual corrections**, not
responses to reviewer taste. Each one changes what the paper is entitled to claim,
so the drafts cannot stand unedited.

Two blind reviewers scored v8 at 4/10. **Ignore the scores.** They were elicited
against an undefined scale and are not measurements — a 5.0→4.0 move between
reviewer instances is noise. What follows is only the subset of their findings
that was independently verified against the artifact.

---

## 1. The permutation test was wrong. The design is paired.

**Verified:** `dense8k365m_s43.run.log` and `mixed8k365m_s43.run.log` both record
`"seed": 43`. The seed fixes initialisation and data order for both arms, so run
*i* of Dense is matched to run *i* of Mixed.

v8 permuted all ten runs freely over C(10,5) = 252 relabellings. That assumes the
arms are exchangeable, which the paired construction contradicts. The
design-appropriate reference distribution is the 2^5 = 32 within-pair sign flips.

| scheme | p | admissible? |
|---|---|---|
| unpaired, 252 (v8 headline) | 0.00794 | **no** |
| paired two-sided, 32 | 0.0625 | yes — but the floor exceeds alpha = 0.05 |
| paired one-sided, 32 | 0.03125 | yes, at the floor, if direction was prespecified |

**Required edits.**
- Delete `p = 0.00794` everywhere. Delete the "6.3x margin" phrasing entirely.
- State as a property of the design, *before* quoting any p-value: at n = 5 seeds
  no two-sided paired test can reach alpha = 0.05 at any effect size.
- Report the paired one-sided p = 0.03125, flagged as requiring a prespecified
  direction, and note plainly that a reader may decline to grant that.
- Lead on robustness instead of significance: mean C = −7.085 %, all 5 seeds
  negative, bootstrap 95 % CI [−7.83, −6.50] excluding zero, sign stable under
  leave-one-corpus-out and leave-one-length-out (weakest: drop arXiv, −4.20 %).
- Note that Figure 6's caption already says "the pairing here is genuine", which
  is what makes the v8 independence assumption self-contradictory. Fix the caption
  or the test — we fixed the test.

Evidence: `analysis/PAIRED_INFERENCE_CORRECTION.md`, `analysis/crossover_paired_test.py`.

---

## 2. About a third of the crossover is deployment miscalibration, not sparsity

A rival explanation: a model trained on fewer keys is habituated to different
softmax denominators, so at a tight budget Dense is simply out-of-calibration.
This predicts the tight-budget win, the crossover, the deepening with tightness,
and the passkey dissociation — with no structural learning. The planned 224-GPU-h
dropout control could **not** have discriminated it.

Tested in ~20 min of GPU by applying a scalar softmax temperature at eval time
(rescaling the query RMSNorm gain, which scales logits exactly, leaving top-k
block selection untouched). Both arms granted an oracle per-budget temperature —
an upper bound, since tau is fitted on the scored windows.

| quantity | mean C |
|---|---|
| published path (tau = 1) | −6.889 % |
| both arms oracle-recalibrated | −4.327 % |
| **explained by calibration** | **37.2 %** |

All 5 seeds remain negative after recalibration. Selected temperatures were
identical in all 15 cells: dense 1.00 / 1.10 and mixed 0.95 / 1.05 at k = 64 / 4.

**Required edits.**
- Reduce every sparsity-attribution claim by roughly a third, explicitly.
- Add miscalibration to the mechanism discussion as a *measured*, quantified
  contributor — not a speculative limitation.
- Keep the surviving claim: 63 % survives a deliberately generous oracle
  treatment, sign holds 5/5. Calibration does not explain the effect away.
- Recommend that practitioners tune this scalar; not tuning it overstates the
  benefit of sparse training by about a third.

Evidence: `analysis/R2_CALIBRATION_RESULT.md`.

---

## 3. The released repo could not reproduce the paper. Now it can.

The published numbers came from a hybrid of two clones: `SparseAtt` (eval
harnesses) plus `SparseAtt-baselines` (MoBA model, mixed-sparsity training),
joined by `PYTHONPATH`. Neither alone could regenerate them, and both gaps failed
**silently**:

- the deployment top-k budget was ignored entirely — `top_k` 64 and 4 returned
  bit-identical `nll = 2.896248`, collapsing the whole ladder to one number;
- the Mixed arm could not be trained — `sparse_mixed_nrb_set` was absent from the
  model and trainer, so a Mixed config would have silently trained a fixed-nrb
  model.

Ported surgically (the clones had diverged in both directions). Verified: with
only `SparseAtt` on the path, the published values reproduce **bit-identically to
15 significant digits** at both budgets.

**Required edits.**
- The reproducibility section can now claim a genuinely self-contained artifact.
- Do **not** overclaim: say plainly that this was repaired after the campaign, and
  that the results were produced by the hybrid. The fix is verified by exact
  numerical reproduction, which is the strongest available statement.
- Release the analysis scripts and per-cell TSVs, not just compiled digests.

Evidence: `analysis/REPRODUCIBILITY_FIX.md`.

---

## Still open, deliberately not addressed

- **R1, positional/RoPE augmentation.** Contiguous block deletion changes the
  realised key-distance distribution. Predicts the larger out-of-span effect, the
  inverted-U in extrapolation ratio, and the position-decay story. Addressed by
  *neither* the R2 probe nor the dropout control. Currently the strongest
  unexamined rival.
- **C measures differential degradation, not a located sign flip.** The 3B tier
  has C strongly negative with no crossover at all, which proves the two are not
  the same quantity. The title and abstract still claim a located crossover that
  rests on per-cell marginals section 3.4 disclaims inference from. This is an
  authorial framing decision, not a computation.
- The 224-GPU-h continuation control was **not** run, on the grounds that it
  cannot discriminate R1 and the budget does not fit.
