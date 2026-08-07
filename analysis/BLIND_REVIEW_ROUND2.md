# Blind re-rate round 2 — results and new open items

Same protocol as round 1: drafts blinded to `paper_A.md` / `paper_B.md`, each reviewer
reads exactly one file cold, forbidden from exploring the directory or reading data.

## Scores moved

| paper | reviewer | round 1 | round 2 |
|---|---|---|---|
| A (opus lineage) | Opus 5 | 4.0 | **4.5** |
| B (gpt lineage) | GPT-5.6-sol | 3.8 | **5.0** |

The work this session (Dense health, citations, figures, config recovery, compute matching,
selection-bias split, and above all pushing the interaction result into the abstracts) is
worth roughly +0.5 to +1.2. Both reviewers now credit the interaction test explicitly.

## Confirmed hits — one was a real error of ours

**R2-1. Bonferroni family was wrong (reviewer B). FIXED.** We claimed the interaction family
is 3 (per span), giving alpha=0.0167. It is **6** (3 corpora x 2 spans), so the unified
threshold is 0.05/6 = **0.00833**. The result still survives — p = 2/252 = 0.007937 — but by
only **4.8%**, not comfortably. Now reported as the 6-way correction throughout.

**R2-2. The corpus-correlation hedge was statistically illiterate (reviewer B). REMOVED.**
We had written that correlated corpora make the "effective family smaller than 3". Bonferroni
does not require independence, so the hedge was unnecessary and wrong.

## THE NEW TOP THREAT — identification, not statistics (reviewer A, borderline fatal)

**There is no non-sparse corruption control.** Every arm that differs from Dense differs by
seeing *a stochastic masked attention distribution*. Nothing isolates "sparsity" from
"train-time stochastic perturbation of any kind". Reviewer A's account:

> Training with a stochastic block mask (i) costs a fixed amount of in-distribution LM
> quality (we measure exactly this: 0.023 nats, plus a 2.21% wall-clock saving) and (ii)
> forces the representation not to depend on any particular block. A model with those two
> properties *must* be worse at full attention and better under block removal, with a
> crossing point in between.

That single account predicts **everything**: the crossover shape, the monotone deepening
toward tight budgets, Resampled > Fixed (more corruption diversity), the rho ordering, and
even the reduced across-seed variance. **None of it is specific to attention sparsity.**

Fixed-vs-Resampled does not address this: both arms are sparse, so it varies the
corruption's *diversity* while holding its *kind* fixed, and it is n=1.

Note this threat got *stronger* because of our own new evidence — the 0.023 nats and the
2.21% cheaper training are exactly the two ingredients the alternative explanation needs.

**Required control:** a Dense arm at 365M with 5 seeds trained under attention/key dropout
calibrated to the same validation-loss deficit as Mixed (0.023 nats), run through the
identical difference-in-differences. Reviewer A's judgement: this is *one training arm x five
seeds at the cheapest tier*, far less than the alternatives, and "converts the paper's
weakest link into its strongest." A null is still publishable.

## Other new open items

- **R2-3 (A):** a contradictory sentence remains in section 1 — locate and delete.
- **R2-4 (B):** endpoint pre-specification is asserted, not documented. We verified the code
  hardcodes k=64/4 and k=128/8, but there is no preregistration. Document the provenance.
- **R2-5 (B):** evaluation-window uncertainty (48 windows at 8k, 24 at 16k) is not propagated
  into the primary inference, while resampling sensitivity is -1.6% to +2.4%.
- **R2-6 (B):** the training intervention is under-specified in the manuscript — sampling
  probabilities, mask construction, layer sharing, and how Mixed differs from Resampled.
  Much of this is now in `TRAINING_CONFIG_VERIFIED.md` and needs folding into the method.
- **R2-7 (B):** related work too thin for 2026; must position attention dropout and
  conditional computation — which is also exactly the literature R2-1's control speaks to.
- **R2-8 (B):** captions still phrased as instructions ("should show"), "existing registry"
  language, inconsistent numbering.
- **R2-9 (both):** scale claims rest on n=1 at 3B. B's single highest-value ask is 5 seeds at
  3B; A's is the dropout control. **A's is far cheaper and addresses identification rather
  than replication.**

## In flight

`SEED365M_EXTRAP_20260807` — eval-only, no training. 90 jobs adding 12k (1.5x) and 24k (3.0x)
to the existing 8k (1.0x) and 16k (2.0x), same 15 checkpoints, evaluated-token count held
~constant. Turns the crossover from a 2-point contrast into a 4-point dose-response in
extrapolation ratio. ~93s/job, 4 GPUs.
