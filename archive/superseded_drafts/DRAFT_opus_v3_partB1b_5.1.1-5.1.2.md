## 5.1.1 Where the ratio and the absolute ordering disagree

At the tightest budget the two statistics agree in every cell of Table 5.1: the sparse-exposure arms are better on both. **At the loose budget of 0.25 they do not agree, and we report both rather than the one that flatters the thesis.**

At that budget the *degradation ratio* still favours the sparse-exposure arms — they have given up less relative to their own dense deployment — while in several cells the *absolute* perplexity ordering favours Dense. The reason is straightforward: the sparse-exposure arms pay a small dense-deployment premium, and at a mild budget the robustness advantage has not yet grown large enough to repay it. The two curves have not crossed.

The two statistics answer different questions, and neither is wrong:

- **The ratio** answers *given this checkpoint, what does sparsifying cost me?* It is the right statistic for asking whether sparse-exposure pretraining conferred robustness, because it is blind to the arms' differing starting points.
- **The absolute perplexity** answers *which checkpoint should I deploy at this budget?* It is the right statistic for a deployment decision, because a practitioner cares about the perplexity they get, not the fraction of their own baseline they retained.

At tight budgets both questions have the same answer: the sparse-exposure arm. At budget 0.25 the first answer is still the sparse-exposure arm and the second may be Dense. **This is a tight-budget result, and a practitioner deploying at a mild budget should not assume it applies to them.** The crossover budget is corpus-dependent, and we do not have enough fully conditioned cells at any scale to locate it precisely; we decline to interpolate one.

## 5.1.2 Statistical status of §5.1

Only the 365M columns of Table 5.1 carry genuine training-seed replicates (n = 5). The 1.2B Mixed column is n = 2 and the 1.2B Dense and both 3B columns are n = 1. **Those rows are descriptive observations, not tested results**, and we use no statistical vocabulary for them anywhere: no significance, no reliability, no error bars over training seeds, because there is nothing to take a variance over.

Our inferential procedure is the exact paired sign-flip test, whose two-sided p-floor is $2^{-(n-1)}$: **0.0625 at n = 5, 0.125 at n = 4, 0.25 at n = 3, and undefined at n = 1.** Consequently **"p < 0.05" is arithmetically unattainable anywhere in this study**, at any scale, for any comparison, no matter how large the effect. It appears nowhere in this paper, and any reader encountering such a claim about this work should treat it as an error.

We therefore report confidence intervals, effect magnitudes and sign consistency throughout. Interval estimates for the 365M tier appear in §5.3.3; the full p-floor inventory is in §8.1.
