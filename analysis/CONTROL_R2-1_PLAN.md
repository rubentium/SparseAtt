# R2-1: Non-sparse corruption control — cost, options, and deferral

**Status: DEFERRED — does not fit the available compute window. Decision required.**
Raised by blind reviewer A (round 2) as the top remaining threat, rated borderline-fatal.
This file exists so the decision is recorded rather than silently dropped.

---

## 1. The threat, stated fairly

Every non-Dense arm in this paper differs from Dense in **two** ways at once:

1. attention is **sparse** (structured block selection), and
2. attention is **stochastically corrupted during training** (a resampled mask pool).

We attribute all observed effects to (1). A generic account resting only on (2) —
"training under a stochastic masked attention distribution acts as a regulariser" —
predicts our entire result set without anything specific to sparsity: the crossover
shape, the deepening under moderate extrapolation, Resampled > Fixed, the rho ordering,
and the reduced seed variance.

Two pieces of our own newer evidence make this alternative *stronger*, not weaker:

- Mixed pays only **0.023 nats** of in-distribution loss (`COMPUTE_MATCHING.md`), the
  small, regulariser-sized deficit such an account predicts; and
- Mixed used **2.21% less** wall-clock, so the gain cannot be attributed to extra compute.

Fixed-vs-Resampled does **not** resolve this: both arms are sparse, so it varies the
*diversity* of corruption, not its *kind*. It is also n=1.

**The missing arm is the obvious one: corruption without sparsity.**
Dense + attention/key dropout, calibrated to the same 0.023-nat deficit, pushed through
the identical DiD pipeline. If it reproduces the crossover, our causal claim is wrong.
If it does not, the claim is substantially strengthened. Reviewer A noted a null result
here is publishable.

---

## 2. Implementation cost: zero

`attention_dropout` is **already implemented and config-exposed**. No modeling work:

| location | role |
|---|---|
| `sparseatt/config.py:28` | `attention_dropout: float = 0.0` |
| `sparseatt/attention.py:104,172` | passed to SDPA `dropout_p`, dense path |
| `sparseatt/sparse_attention.py:294` | same, sparse path |

Both call sites are already guarded by `if self.training else 0.0`, so dropout is
train-only and evaluation is untouched — exactly the semantics the control requires.
**The control is a config value, not a code change.** The entire cost is GPU time.

---

## 3. Measured compute cost (from training logs, not estimated)

The 365M runs were each trained on **one H100 already**, so this is direct measurement.
Source: `train_logs/dense8k365m_s{43,44,45}.run.log`.

| quantity | value |
|---|---|
| step time | 3.644 / 3.660 / 3.702 s (seeds 43/44/45) |
| world size | 1 GPU |
| effective batch | 20 seqs/step, 8192 ctx |
| steps | 44,000 |
| **per seed** | **~44.8 h ~= 1.9 days** |
| **5 seeds** | **~224 GPU-h** |

Dense + dropout costs the same as Dense to within noise, so 224 GPU-h is the basis.

### Wall clock
- on 4 H100s: 5 seeds do not divide into 4 -> 2 waves -> **~90 h (~3.7 days)**
- on 5 H100s: single wave -> **~45 h (~1.9 days)**

Securing **one additional GPU halves the wall clock.** If the full control is ever
approved, ask for 5 cards, not 4.

---

## 4. Five seeds is a hard floor, not a preference

The DiD is an **exact unpaired permutation test over whole training runs**:

| design | permutations | best attainable p | vs alpha=0.05 |
|---|---|---|---|
| 5 v 5 | C(10,5) = 252 | 2/252 = **0.0079** | usable |
| 4 v 4 | C(8,4) = 70 | 2/70 = 0.029 | usable, thin |
| 3 v 3 | C(6,3) = 20 | 2/20 = **0.10** | **impossible** |

At 3 seeds per arm the *floor* of the permutation distribution sits above alpha, so the
control **cannot** return a significant result no matter how large the true effect is.
Cutting seeds to fit the window does not buy a cheaper experiment; it buys a
guaranteed-uninformative one. This is why reviewer A specified five.

---

## 5. Why it does not fit, and what does

**Budget: 10 h wall clock on 4 GPUs = ~40 GPU-h. Full control needs 224 GPU-h. Shortfall ~5.6x.**
From-scratch is out of reach in this window. Two honest alternatives:

### Option A — continuation ("dose") control. Fits in ~7-8 h.
Resume from the **existing** Dense 365M checkpoints (seeds 42-46, `checkpoints/l8k365m_dense*`)
and continue training two matched arms for the same short extension:

- arm 1: Dense continued, `attention_dropout = 0.0` (controls for the extra tokens)
- arm 2: Dense continued, `attention_dropout = p*` calibrated to the 0.023-nat deficit

10 runs x ~2,500 steps ~= 25.5 GPU-h -> ~6.4 h on 4 GPUs, plus ~1-2 h eval. **Fits.**
Requires a short prior calibration sweep (~1-2 GPU-h) to pick `p*`; dropout degrades loss
quickly, so hitting 0.023 nats in a short continuation is achievable.

**Limitation, to be stated in the paper and not papered over:** this measures corruption
applied as a *late, short* intervention (~1.9% of pretraining tokens), not as a property
of the whole training trajectory. A null is therefore weaker than a from-scratch null —
it cannot exclude "insufficient exposure." It is genuine evidence, not a substitute.

### Option B — declare it explicitly as a limitation. Fits in ~0 h.
State the confound in the paper, in the limitations section, in the reviewers' own terms,
and name the exact experiment that would settle it (arm, seed count, calibration target,
224 GPU-h). Reviewers punish undisclosed confounds far more harshly than disclosed ones.

**Recommendation: do both.** Run Option A inside the window and write Option B's paragraph
regardless. Option A cannot fully discharge the threat, so the disclosure is needed either
way; but a directional result from A materially strengthens the disclosure.

---

## 6. Decision required from author

- [ ] Approve Option A (continuation control) — I write the calibration sweep + launch detached
- [ ] Approve Option B only (limitations paragraph)
- [ ] Defer the full 224 GPU-h control to a revision / camera-ready, if compute is granted

Whatever is chosen, **Option B's paragraph should be written**, since neither A nor
deferral removes the confound.
