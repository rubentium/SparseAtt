# R2-1 dropout calibration: locating p*

Goal: find the attention-dropout rate that reproduces **Mixed's 0.023-nat**
in-distribution loss deficit (`COMPUTE_MATCHING.md`), so the non-sparse corruption
control is matched on the observable reviewer A specified.

## Method

Fork the Dense 365M seed-42 checkpoint (`checkpoint-44000`) and continue training for
300 steps at **constant** LR 5e-5, at four dropout rates in parallel, one per H100.
Constant LR is essential: the checkpoint sits at the end of a 44k-step cosine schedule,
so the restored LR is ~0 and a naive resume would train nothing.

Deficits are measured against the **p=0.00 continued reference**, not against the
original checkpoint. This matters: 300 extra steps improve the model on their own
(2.9127 -> 2.8945), so comparing against the pre-continuation value would have
confounded dropout damage with ordinary training progress.

Validation runs with **dropout disabled** (`if self.training else 0.0`), so these
measure residual damage to the weights, not injected noise.

## Result

| p | val loss @44250 | deficit vs reference |
|---|---|---|
| 0.00 | 2.8945 | — (reference) |
| 0.05 | 2.8960 | +0.0015 |
| 0.10 | 2.8989 | +0.0044 |
| 0.20 | 2.9077 | +0.0132 |

Monotone and well-behaved. Deficits are **flat from step 44100 onward**, so 300 steps
is enough to reach equilibrium; the numbers are not still drifting.

Power-law fit: `deficit = 0.16423 * p^1.569` (R^2 effectively 1 on three points).

**p* = 0.286 for the 0.023-nat target.** Predicted deficit at p=0.28 is +0.0223 and at
p=0.30 is +0.0248, bracketing the target. **Use p = 0.28**, and verify the achieved
deficit in the real run rather than assuming it.

## Caveats

- Single seed (42). p* is a calibration constant, not an estimate with a CI.
- Calibrated on a **300-step continuation**. A longer continuation could drift; the
  observed plateau makes large drift unlikely but does not exclude it.
- The fit extrapolates ~1.4x beyond the largest measured p (0.20 -> 0.286). The
  smoke test at p=0.30 is consistent in direction but was not run to a val plateau.

## Cost

4 GPUs x ~11 min of stepping (1.39-1.57 s/step) plus ~25 min of dataloader
fast-forward, which dominates. The fast-forward replays 440,000 micro-batches to
restore the exact data position and is a **fixed per-run startup tax** — budget ~25 min
per wave for the full control, not just compute time.
