# 3B Dense Baseline Health Check

**Status: the "defective Dense arm" objection is REJECTED.**

Three of four blind reviewers independently proposed that the 3B Dense arm might be
undertrained or broken, which would mechanically manufacture both the tight-budget
robustness gap and the 3B loose-budget reversal. This was the single most dangerous
open objection. It is now testable from the training logs and the answer is clean.

## Evidence

Source: `/mloscratch/homes/navasard/sparse/checkpoints/*_3b_*.log`
(validation is the same held-out in-distribution split, 8k context, for all arms).

### Final validation at step 100000

| 3B arm | val loss | val ppl |
|---|---|---|
| **Dense**  | **2.2856** | **9.83** |
| M→D20      | 2.2881 | 9.86 |
| Mixed      | 2.3086 | 10.06 |

**Dense is the best of the three arms on in-distribution language modelling.**
It is not undertrained, and it is not defective.

### Convergence trajectory (val loss)

| step | Dense | Mixed | M→D20 |
|---|---|---|---|
| 30000 | — | 2.4794 | — |
| 50000 | — | 2.3924 | — |
| 70000 | — | 2.3421 | — |
| 80000 | — | 2.3102 | 2.2945 |
| 90000 | 2.2857 | 2.3089 | 2.2882 |
| 100000 | 2.2856 | 2.3086 | 2.2881 |

All arms decrease monotonically and flatten into the LR decay tail
(LR at step 97500 = 7.8e-07). Dense's val loss is stable to 4 decimals over the
final 10k steps, i.e. fully converged rather than truncated.

### Stability scan

| arm | NaN/Inf step losses | max step loss (logged window) |
|---|---|---|
| Dense | 0 | 2.3139 |
| Mixed | 0 | 2.5176 |
| M→D20 | 0 | 2.3519 |
| Resampled | 0 | 12.3583 (warmup, log starts at step 0) |

No loss spikes, no divergence, no numerical failures in any arm.

## What this does to the paper's claims

The objection assumed Dense's 0.390 passkey EM **at full attention** in span was a
symptom of a broken run. It is not. Dense is the *strongest* 3B language model we
trained and still fails in-span retrieval that Mixed solves (0.982 EM).

This converts a threat into a **dissociation result**: in-distribution LM quality and
long-context retrieval are not the same axis, and training-time sparsity buys the
latter without buying the former. Note the direction — Dense pays 0.023 nats of
validation loss *less* than Mixed, so if anything the sparse arms are the ones
carrying a small in-distribution penalty, which is exactly the "robustness is bought,
not free" framing the paper argues.

## Honest limitations

1. **Dense's logged history only covers steps 82750-100000.** The available
   `dense_3b_*.log` files are all resume logs; the earliest validation record is at
   82750. There are no 3B runs in the wandb directory
   (`SparseAtt/wandb/` contains 66 runs, all 365M-era or Aug-2 eval), so early-training
   dense history could not be recovered. We can certify convergence and stability of
   the final ~17k steps only. We cannot rule out an early-training anomaly that later
   healed — though a run that finishes with the best val loss of the three and a
   flat, spike-free tail is not a plausible carrier of one.
2. Mixed's full curve from 28750 onward *is* available and is smooth, which is the
   arm the paper leans on most heavily.
3. This is validation loss on the 8k training distribution. It certifies training
   health. It says nothing directly about 16k/30k extrapolation behaviour, which is
   measured separately in the eval ladders.
4. n=1 seed at 3B. This check does not convert the 3B results into seeded claims;
   the 3B numbers remain single-seed and must stay caveated as such.

## Verdict

Report this as an appendix subsection. The Dense baseline is healthy, converged, and
in fact the best in-distribution model of the three 3B arms. The reviewer's proposed
confound does not exist.
