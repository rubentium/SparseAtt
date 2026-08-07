# R2 probe result: about a third of the crossover is deployment miscalibration

**Cost: ~20 minutes of GPU. The alternative control was costed at 224 GPU-h and,
per reviewer A, could not have tested this at all.**

## The rival being tested

Reviewer A (v8) raised an explanation for the crossover that does not involve
sparsity learning anything structural:

> A model trained with fewer attended keys is habituated to smaller softmax
> denominators and different attention entropies. At deployment under a tight
> budget, Dense is out-of-calibration and Mixed is not.

That account predicts the tight-budget win, the crossover, the deepening with
budget tightness, and the passkey dissociation in section 5.6 — the whole
picture. Critically, it is *not* addressed by the planned attention-dropout
control, because unstructured dropout does not change the deployment-time
attention normalisation.

## Method

Applied a scalar softmax temperature at evaluation time and asked how much of the
crossover it can absorb. No training.

Temperature is applied by rescaling the query RMSNorm gain by 1/tau. Since
logits are (q·k)/sqrt(d) and RoPE is a rotation (hence linear), this scales the
logits by exactly 1/tau. It deliberately leaves the MoBA top-k block *selection*
unchanged, because the gate scores are scaled by the same positive constant and
top-k is invariant to that — so this isolates the calibration of the attention
distribution from the choice of which blocks are attended.

Both arms are granted their oracle-optimal temperature per budget, chosen over
the union grid tau in {0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3, 1.45}. The optimum is
interior, not at a grid edge. Because the temperature is fitted on the same
windows it is scored on, the result is an **upper bound** on what calibration can
explain.

Setup: 365M, 8k, 5 seeds x 3 corpora = 15 cells, k_full = 64, k_tight = 4,
24 windows. `tau = 1` reproduces the published perplexities exactly
(18.896344592992996 at k=64; 20.42647247825297 at k=4).

## Result

| quantity | mean C |
|---|---|
| published path (tau = 1) | **−6.889 %** |
| both arms oracle-recalibrated | **−4.327 %** |
| fraction of the crossover explained by calibration | **37.2 %** |

Per-seed, published → recalibrated:

| seed | published | recalibrated |
|---|---|---|
| 42 | −7.525 | −3.818 |
| 43 | −5.844 | −3.813 |
| 44 | −5.464 | −3.714 |
| 45 | −6.809 | −4.343 |
| 46 | −8.803 | −5.945 |

**All 5 seeds remain negative after recalibration**, so the paired one-sided
sign-flip test stays at its floor of 0.03125.

The selected temperatures are strikingly consistent — the same value in every one
of the 15 cells:

| arm | k = 64 | k = 4 |
|---|---|---|
| dense | 1.00 | 1.10 |
| mixed | 0.95 | 1.05 |

Two things are worth noting. Both arms need *more* flattening at the tight budget,
and by the same increment (+0.10). What differs is the level: Mixed sits a constant
0.05 sharper than Dense at both budgets. So the budget-induced calibration shift is
not itself differential; the arms simply operate at different logit scales.

## What this means for the paper

Both readings are defensible and both should be stated:

1. **The rival is real and material.** A single scalar per budget, fitted post hoc
   with no retraining, removes 37 % of the headline effect. The paper cannot
   attribute the full crossover to sparsity. Any claim of the form "sparse
   training teaches robustness to budget restriction" must be reduced by roughly a
   third, and the mechanism section should name miscalibration explicitly.

2. **The effect is not only calibration.** 63 % survives an oracle-optimal,
   self-fitted temperature — a deliberately generous treatment — and the sign
   holds in 5 of 5 seeds. Calibration does not explain the crossover away.

The honest framing is therefore: *the crossover is partly a deployment-time
calibration artifact and partly not, in roughly a 1:2 split, and the surviving
part is what the sparsity claim is entitled to.*

## Recommended follow-ups

- Report calibrated perplexities alongside raw ones. A practitioner deploying
  under a tight budget would tune this scalar; not tuning it overstates the
  benefit of sparse training by about a third.
- Fit tau on held-out windows rather than the scored ones to convert the upper
  bound into an estimate. Cheap.
- The remaining rivals from reviewer A are untested: R1 (positional/RoPE
  augmentation from contiguous block deletion) and the selector-circularity
  concern in W3. R1 in particular is *not* addressed by either this probe or the
  dropout control.

Reproduce with `analysis/r2_calibration_probe.py` and `analysis/r2_merge.py`;
raw numbers in `analysis/R2_CALIBRATION_PROBE.tsv` and `..._WIDE.tsv`.
