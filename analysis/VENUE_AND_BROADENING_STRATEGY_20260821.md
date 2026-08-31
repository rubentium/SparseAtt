# Venue and broadening strategy: attention-budget robustness

**Date:** 2026-08-21  
**Role:** independent senior-ML review, with the prior positioning audit treated as a hypothesis rather than a conclusion  
**Repository:** /mloscratch/homes/navasard/sparse/SparseAtt  
**Audited commit:** 5637886f0cc760009989b14e68c6ae06d4827418 plus the uncommitted/result state visible on 2026-08-21

## Executive recommendation

Do **not** submit the current project as a main-track paper whose claim is that training over a distribution of attention budgets is the cause of robustness. The observed Dense–Mixed interaction is real and unusually seed-consistent, but the present experiment does not identify budget variation as the active ingredient. The single-seed 1.2B controls show that fixed-budget static and fixed-budget resampled sparse training can produce still larger full-to-tight interactions, albeit at a much larger full-attention quality cost.

The strongest paper direction is therefore slightly different from the first audit's wording:

> **A single LM can be trained to occupy a better quality–robustness frontier across deployment-time attention budgets, and robustness transfers from random structured training masks to a different, content-selected deployment operator.**

As-is, the defensible version must say **random structured attention-mask training** rather than **attention-budget augmentation**. If a replicated fixed/resampled control cohort shows that Mixed is the better integrated Pareto point, the stronger final claim can become:

> **Training across structured attention budgets, rather than at one fixed sparse budget, produces a model with lower loss across the deployment-budget frontier while largely preserving full-attention quality.**

The best compute sequence is:

1. Freeze and validate the evaluator and provenance. This is submission-blocking for every archival venue.
2. Run one locked 365M four-arm cohort: Dense, static fixed-mean budget, resampled fixed-mean budget, and Mixed budgets, six paired seeds. This is the highest-value experiment in the project.
3. If Mixed wins the predeclared Pareto comparison, replicate Dense–Mixed at 1.2B with five paired seeds and add a non-floor, budget-ladder retrieval evaluation. Then target a stronger venue.
4. Do not spend on more 3B runs, 30k-from-scratch training, or elaborate systems work before those gates pass.

I would not chase ICLR 2027 on the current five-week clock. Its full-paper deadline is September 25, 2026, and the recommended causal and scale experiments cannot credibly be completed, audited, and written by then without recreating the project's present provenance problems. A non-archival workshop submission can be useful for feedback; otherwise, the rational archival routes are TMLR after the 365M control cohort, or a later COLM/ARR/main-track cycle after scale and task broadening.

## 1. Independent evidence reconstruction

### 1.1 Primary 365M result

I recomputed the primary estimand directly from:

- eval/results/MATCHED365M_STANDALONE_20260818/{dense,mixed}/ppl/
- eval/results/MATCHED365M_SEED47_20260820/{dense,mixed}/ppl/

Each TSV contains average NLL, PPL, token count, windows, and the five deployment top-k values. There are 144 arm cells: 6 seeds × 4 lengths × 3 corpora × 2 arms. Each cell has approximately 393,168 scored next-token targets, using 48, 32, 24, and 16 windows at 8,192, 12,288, 16,384, and 24,576 tokens.

For seed s, length l, corpus c, and deployment budget b, define the arm gap

\[
g_{slcb}=\operatorname{NLL}_{\mathrm{Mixed},slcb}
-\operatorname{NLL}_{\mathrm{Dense},slcb},
\]

and the full-to-tight interaction

\[
C_{slc}=100\,[g_{slc,\mathrm{tight}}-g_{slc,\mathrm{full}}].
\]

Negative C means Mixed becomes relatively better as the common deployment operator is tightened. Averaging the 12 length×corpus cells within each paired training seed gives:

| Seed pair | Mean C |
|---:|---:|
| 42 | -7.0175 |
| 43 | -7.0983 |
| 44 | -6.3829 |
| 45 | -6.3660 |
| 46 | -8.5635 |
| 47 | -6.5047 |
| **Mean** | **-6.9889** |

The across-pair SD is 0.8345 and SE is 0.3407. All six signs agree. Under a paired sign-flip test, the one-sided probability is 1/64 = 0.015625 and the two-sided probability is 2/64 = 0.03125. The interaction translates to a 6.75% reduction in the Mixed/Dense PPL ratio from full to tight, because exp(-0.069889)-1 = -0.06750.

This is credible evidence of a stable relative-loss interaction. It is not confirmatory evidence in the strict sense: the sixth seed was added after the five-seed result, the analysis family was explored extensively, and no stopping rule was preregistered.

The full five-budget curve is also important:

| Nominal budget | Mean 100 × (Mixed NLL - Dense NLL) | Change from full |
|---|---:|---:|
| Full | +1.239 | 0.000 |
| Approximately 1/2 | +1.427 | +0.188 |
| Approximately 1/4 | +1.112 | -0.127 |
| Approximately 1/8 | -1.706 | -2.945 |
| Approximately 1/16 | -5.750 | -6.989 |

The effect is threshold-like and appears only under aggressive pruning. Mixed is about 1.25% worse in PPL at full deployment and 5.59% better relative to Dense at the tightest deployment. It is not a smooth or monotone benefit.

### 1.2 Boundary cells

Eleven of the twelve length×corpus mean interactions are negative, and every one of the six seeds agrees within each of those cells. The exception is 24k FineWeb:

| Length | Corpus | Mean C | Six seed-specific signs |
|---:|---|---:|---|
| 24,576 | FineWeb | **+6.9777** | +6.113, +6.835, +7.974, +4.411, +6.005, +10.528 |

This is a regime change, not noise. At 24k FineWeb, Dense full/tight NLL is 3.308663/2.990858 and Mixed full/tight is 3.216517/2.968490. Both models improve when full attention is pruned, and Dense improves more. The interaction therefore ceases to represent ordinary degradation from a healthy full-attention baseline.

The same issue is stronger in the single-seed scale runs:

| Scale | Eval length | Mean Mixed-Dense C over arXiv/FineWeb/PG19 |
|---|---:|---:|
| 1.2B | 8k | -6.120 |
| 1.2B | 16k | -4.704 |
| 1.2B | 30k | **+23.863** |
| 3B | 8k | -12.324 |
| 3B | 16k | -5.634 |
| 3B | 30k | **+31.280** |

The 1.2B values come from the checkpoint-50462 rows under eval/results/FINAL_ENDPOINT_REFRESH_1P2B_20260726/, eval/results/L1_2B_REMAINING/, and eval/results/FINAL_FIXED_1P2B_20260726/. The 3B values come from eval/results/SCALE3B_20260802/{3b_dense,3b_mixed}/ppl/. These are directional one-seed observations. They support an 8k/16k replication direction and a clear approximately 3.75×-context failure boundary, not a statistical scaling claim.

### 1.3 What the existing controls do and do not establish

**Temperature.** The calibration artifact analysis/R2_CALIBRATION_PROBE_summary.json gives C = -6.889 at tau=1 and -4.327 after per-condition oracle temperature selection. Two disjoint fixed-temperature held-out blocks reproduce the partial explanation:

| Held-out block | Baseline C | Fixed-temperature C | Magnitude removed |
|---|---:|---:|---:|
| offset 24, 24 windows/corpus | -7.212 | -4.664 | 35.3% |
| offset 48, 24 windows/corpus | -7.137 | -4.381 | 38.6% |

The raw paths are analysis/R2_HELDOUT_FIXEDTAU_20260819/shard_{0..3}.tsv and analysis/R2_HELDOUT_FIXEDTAU_EXPANDED_20260820/shard_0.tsv. Every fixed-temperature seed effect remains negative. Attention sharpness is a substantial partial mechanism, not an explanation-away.

**Ordinary attention dropout.** The complete 60/60 manifest is eval/results/MATCHED365M_DROPOUT_P28_20260819/manifest.json. Recomputing all four lengths and three corpora for seeds 42–46 gives:

| Contrast | Mean C | Seed means |
|---|---:|---|
| Mixed - Dense | -7.086 | -7.018, -7.098, -6.383, -6.366, -8.564 |
| Dropout p=0.28 - Dense | +2.355 | +3.237, +3.435, -0.759, +4.239, +1.623 |
| Mixed - Dropout | -9.441 | -10.255, -10.533, -5.624, -10.605, -10.187 |

This rules out one ordinary post-softmax dropout rate. It does not rule out structured topology-matched corruption.

**RoPE scalar control.** All 60 TSVs are present across eval/results/MATCHED365M_ROPECTL_A1P0_SEED42_20260821/ through seed46, although only seed46 has a consistent manifest/summary. Recomputed seed means are:

| Contrast | Mean C | Seed means |
|---|---:|---|
| RoPE scalar control - Dense | -0.382 | +0.196, +0.427, -0.838, +0.040, -1.736 |
| Mixed - RoPE scalar control | -6.703 | -7.214, -7.525, -5.545, -6.406, -6.828 |

This is evidence against a single mean-position-distance explanation. It does not match graph topology, per-query distance distributions, or connectivity variance.

**Fixed and resampled structured masks.** This is the decisive unresolved comparison. At 1.2B, one training seed and the 8k/16k, three-corpus top-k grids give:

| Arm relative to Dense | Mean C | Full-budget NLL gap | Mean gap across all five budgets |
|---|---:|---:|---:|
| Mixed budgets | -5.412 | +0.00944 | -0.00587 |
| Static fixed 50% | -13.738 | +0.10466 | +0.03091 |
| Resampled fixed 50% | -11.037 | +0.08098 | +0.02526 |

The large fixed/resampled C values are not evidence that those arms are better: they pay 0.081–0.105 nats at full deployment, versus 0.009 nats for Mixed. Mixed is the best apparent integrated frontier and is lower than both controls at full and tight deployment in this one seed. But one seed cannot establish that Pareto ordering. These values were reconstructed from the checkpoint-50462 TSVs in:

- eval/results/FINAL_ENDPOINT_REFRESH_1P2B_20260726/L1_2B_REMAINING/
- eval/results/FINAL_FIXED_1P2B_20260726/L1_2B_REMAINING/
- eval/results/L1_2B_REMAINING/

The current evidence supports **structured sparse exposure** as a family. It does not yet support **variation over budgets** as the causal ingredient.

### 1.4 Task and systems evidence

The five-seed full-attention downstream table, eval/results/MULTISEED_365M_DOWNSTREAM_20260725/evals.tsv, is broadly a preservation result: for example Dense/Mixed means are 0.2633/0.2611 on ARC-Challenge 0-shot, 0.3291/0.3282 on HellaSwag 0-shot, 0.2329/0.2330 on MMLU 0-shot, and 32.986/33.786 WikiText word PPL. It does not measure the deployment-budget interaction.

The recent matched RULER campaign, eval/results/R2_FIXEDTAU_RULER_8K_20260820/, has a 105-job manifest covering five seeds, three tasks, five depths, and 50 examples/depth. Pooled exact match at tight deployment is 0.0008 for Dense and 0.0067 for Mixed at tau=1; fixed temperature does not rescue it. Tight retrieval is effectively at floor. A PPL robustness result cannot currently be sold as useful retrieval robustness.

The strongest content-selected timing artifact is eval/results/THROUGHPUT_AUDIT_20260726/moba_30k_r100.tsv: at 1.2B/30k, teacher-forced throughput is 38,214 tokens/s for dense, 40,137 for k=120, 50,815 for k=60, and 60,856 for k=30, up to 1.59×, while peak memory remains approximately 11.853 GB. The 3B files in eval/results/SCALE3B_20260802/*/efficiency/ use random structured masks, not the content selector. At 30k, for example, allocated peak memory rises from 15.519 GB dense to 19.818 GB at k=15 even as throughput improves. The current work is not a memory-saving or decoding-systems paper.

### 1.5 Correctness and provenance state

The repository is not currently archival-ready:

- HEAD is 5637886f0cc760009989b14e68c6ae06d4827418, while eval/moba_eval.py, eval/ruler_eval.py, sparseatt/attention.py, sparseatt/config.py, and train.py are modified.
- The latest primary grids have no immutable manifest with code diff/hash, environment, checkpoint hash, dataset/window hashes, command, hardware, and completion accounting.
- eval/results/evaluation-provenance-ledger-20260726.md verifies older campaigns but predates the August primary, temperature, dropout, and RoPE results.
- eval/moba_eval.py compiles the MoBA model. There is no numerical integration test that full MoBA equals the original dense SDPA path, or that eager/compiled paths implement the same masks. eval/test_selector_eval.py checks builder invariants and model installation but not end-to-end numerical equivalence.
- The committed resume path used by the M2D experiments briefly restored the configured peak LR instead of the scheduled LR. The current uncommitted train.py changes this behavior. M2D should not be a headline until resume equivalence is tested and the continuations are rerun.
- The nominal fraction is not realized density. The recent RULER TSVs report realized density about 0.0923 at 8k/k=4, rather than the nominal 0.0625.
- eval/efficiency_eval.py explicitly loads the pattern=random path; it is not a content-selected MoBA benchmark.

A new partial directory, eval/results/MATCHED365M_SEED48_20260821/, contains 12 complete-looking Mixed TSVs but no Dense TSVs, logs, or manifest. The corresponding Mixed checkpoint reached step 44,000 while the inspected Dense run had reached only step 39,000. Seed 48 is therefore excluded from every paired statistic in this memo.

## 2. The right paper claim

### 2.1 As-is

The first audit's narrow direction is close, but its causal noun is too strong. The current best claim is:

> Training with stochastic random block masks over several connectivity levels makes a 365M decoder-only LM relatively less sensitive in next-token loss to aggressive pruning by a separately defined content-selected block selector. The gain is seed-consistent but comes with a small full-attention cost, is partly calibration, and has clear positional-extrapolation boundaries.

This framing has four virtues:

1. It says exactly what was trained and exactly what transferred.
2. It does not imply that the deployment selector is the method contribution.
3. It does not attribute the result to budget variation before fixed-budget controls are replicated.
4. It makes the full-quality/tight-quality frontier, rather than C alone, the scientific object.

The interaction C should remain a central estimand, but not the sole objective. A very negative C can be manufactured by a model with terrible full-attention quality. The paper should jointly report:

- full-budget arm gap;
- tight-budget arm gap;
- C;
- five-budget integrated excess NLL relative to Dense;
- realized density and measured latency at each deployment point.

### 2.2 If the structured controls succeed

The stronger direction is a text-LM analogue of an elastic or slimmable network:

> One set of LM weights serves a range of deployment attention budgets. Training over a distribution of structured budgets yields a better loss-versus-budget frontier than dense training or training at one static/resampled mean budget, and this advantage transfers to an unseen content router.

That is more practically meaningful and more novel than “Mixed has a negative difference-in-differences.” It also gives the fixed/resampled controls a positive role: they establish why a budget distribution is useful, rather than merely serving as nuisance baselines.

## 3. Exact prioritized experiment matrix

### P0 — mandatory before any archival submission; no new training

| Item | Exact work | Inference enabled |
|---|---|---|
| Evaluator equivalence | On a small frozen Qwen-like model and representative real checkpoints, compare original dense SDPA with MoBA at full k for fp32 and bf16, lengths 1k/8k/16k, eager and compiled where supported. Require max/logit and summed-NLL tolerances to be predeclared. Verify tight differs from full. | Establishes that the x-axis is real and full is a valid anchor. |
| Mask semantics | Unit/integration tests for causal exclusion, mandatory local block, exact selected-block total, mask divergence, realized edge density, and selector determinism under fixed seeds. | Makes “budget” measurable rather than nominal. |
| Frozen rerun | Commit exact code/environment; hash checkpoints and data windows. Rerun seeds 42–47 on the 8k and 16k primary strata, three corpora, five budgets; keep 12k/24k as secondary boundary strata. | Removes mixed-code provenance as an alternative explanation. |
| Locked analysis | Before new training, register primary strata, five-budget integrated risk, full/tight gaps, C, seed as unit, inclusion rules, and no optional stopping. | Converts later experiments from exploratory to confirmatory. |

P0 is a true submission blocker. No venue probability below assumes the evaluator remains unverified.

### P1 — decisive causal/Pareto cohort at 365M

Run **24 training runs**: six paired seeds 60–65 and four arms.

| Field | Exact specification |
|---|---|
| Architecture | Existing 365M Qwen-like configuration: hidden 768, intermediate 3072, 28 layers, 6 query heads, 2 KV heads, head dim 128 |
| Training context/data | 8,192 tokens, FineWeb tokenized training corpus, from scratch |
| Token/optimizer budget | 44,000 steps × 20 sequences/step × 8,192 = 7.21B tokens; bf16; LR 5e-4 cosine; 750 warmup; weight decay 0.01; global grad norm 1.0 |
| Arm D | Dense causal attention |
| Arm S | Static structured control: block 128, one fixed mask, nrb=35 |
| Arm R | Resampled fixed-budget control: block 128, pool 10,000, nrb=35 |
| Arm M | Mixed budgets: block 128, pool 10,000, uniform nrb in {63,47,31,21,11} |
| Pairing | Same seed fixes initialization, data order, and all arm-independent randomness; use separate explicitly logged mask RNG streams |

nrb=35 is the rounded mean of the Mixed configured levels (34.6). Before launch, use the frozen mask generator to confirm that R's mean realized causal edge density is within 1% relative of M's average; if not, choose the nearest integer nrb by this outcome-free simulation and lock it. Log realized density per layer/step sample and actual tokens, steps, FLOPs proxy, and wall-clock.

Evaluate every checkpoint on:

- PPL at 8,192 and 16,384 as the primary strata; arXiv, FineWeb, PG19; five ladders 64/31/16/8/4 and 128/64/32/16/8; 393,168 target tokens/cell.
- PPL at 12,288 and 24,576 as secondary/boundary strata; ladders 96/48/24/12/6 and 192/96/48/24/12.
- Main unseen selector: content-selected MoBA.
- Transfer selectors, secondary only: Quest and random structured deployment at matched realized densities. Do not pool selectors.

The predeclared primary comparisons should be:

1. M versus D: does the existing severe-budget robustness replicate?
2. R versus S: does topology resampling help at fixed budget?
3. M versus R: does varying the budget improve the five-budget integrated frontier at matched expected training density?
4. M versus all arms: is its full-budget NLL within 0.02 nats of Dense and its tight-budget NLL lower?

Define “budget augmentation holds” concretely as all of the following on the new cohort:

- M-D mean C is at most -4.0 in 100×NLL units on the primary 8k/16k strata, at least 5/6 seed signs are negative, and the paired 95% interval excludes zero.
- M has lower five-budget integrated NLL than R in at least 5/6 seeds, with a paired 95% interval below zero.
- M's mean full-budget penalty relative to D is no more than 0.02 nats.
- M is no worse than R at the tight endpoint and is better at either full or tight by at least 0.01 nats.
- The conclusion is unchanged when FineWeb, arXiv, or PG19 is left out, without selecting lengths post hoc.

This cohort answers the central causal question. **Do not run additional Dense/Mixed-only 365M seeds.** Completing a valid seed-48 pair is useful bookkeeping, but the marginal scientific value of an eighth or ninth two-arm pair is much lower than adding S and R. New Dense/Mixed evidence should be embedded in this four-arm locked cohort.

### P1b — high-ROI optional recovery arm

After P1 completes, continue each M seed 60–65 with dense attention for the final 20% of training: resume at step 35,200 and finish at 44,000 with exact optimizer/scheduler/RNG restoration. This is six short continuation runs.

Success means:

- full-budget NLL within 0.005 nats of D;
- at least 50% of the M-D C magnitude retained;
- both properties hold in at least 5/6 pairs.

This would support a practical recovery recipe, but it is secondary because MoBA already studies a 90%-sparse/10%-full hybrid schedule and because the existing M2D artifacts carry the resume-LR confound.

### P2 — scale replication, conditional on P1

Prefer 1.2B over more 3B compute.

| Field | Recommended 1.2B matrix |
|---|---|
| Arms/seeds | Dense and Mixed, five paired seeds 70–74: 10 runs |
| Architecture | Existing 1.2B Qwen-like setup: hidden 1536, intermediate 6144, 28 layers, 12 query heads, 4 KV heads |
| Training | From scratch, FineWeb, 8k context, block 128, the same Mixed level set {63,47,31,21,11} |
| Token budget | 24B tokens/arm, approximately 20 tokens/parameter; global batch fixed and identical across arms; cosine schedule fixed before launch |
| Primary eval | 8k and 16k, three corpora, five MoBA budgets, same balanced-token design |
| Boundary eval | 24k/30k reported separately; never pooled into the primary scale estimate |
| Task eval | The locked non-floor retrieval suite below, at full, 1/4, 1/8, and 1/16 budgets |

Five paired 1.2B seeds turn “direction appears at scale” into real scale evidence. If resources cannot support five, three pairs are acceptable as an explicit directional replication, but they should not receive standalone significance claims.

Do **not** start new 3B runs before P1 and the first three 1.2B pairs are positive. If both gates pass and a top-tier submission is still the goal, add only two new 3B Dense/Mixed pairs, seeds 43–44, using the existing 8k/49.15B-token/100k-step recipe. Combined with the existing seed-42 pair, this gives three scale pairs. Its purpose is qualitative scale continuity, not precise inference.

Stop 3B expansion if 1.2B mean C is closer to zero than -2.0, if more than two of five pairs reverse, or if the full-quality penalty exceeds 0.03 nats. More 3B compute cannot rescue a scale-dependent 365M phenomenon.

### P3 — capability-relevant evaluation; evaluation is high value, task-specific training is not initially required

The present tight RULER exact match is at floor. Replace it with a locked, capability-calibrated suite rather than adding more examples to the same floor.

| Component | Exact design |
|---|---|
| Pilot calibration | Use only old seeds 42–43 to choose task difficulty such that Dense-full exact match lies between 0.30 and 0.80. Freeze templates and difficulty before scoring new seeds. |
| Synthetic retrieval | One-key passkey, four-key NIAH, two-value NIAH, and 4-hop variable tracking; 200 examples × 5 depths; held-out values/templates |
| Context/budgets | 8k and 16k; full, 1/4, 1/8, 1/16 MoBA budgets |
| Naturalistic retrieval | A held-out story/passage retrieval set with answer likelihood and exact match; at least 500 examples; no overlap with training data |
| Units/statistics | Training seed is the unit. Report arm gap at full, degradation curve, and area under accuracy-versus-realized-density; do not treat examples as training replicates. |

Run this first on the P1 365M cohort and then on P2 1.2B. “Task transfer holds” means:

- both arms have non-floor full and tight scores by the calibration rule;
- M loses at least 20% less of the full-to-tight accuracy margin than D on at least two task families;
- the paired seed interval for the pooled predeclared task-family effect excludes zero;
- the result is present on the naturalistic set, not only synthetic passkey.

Retrieval-oriented **training** should be a conditional branch, not mandatory broadening. If all base-model tasks remain at floor even after capability calibration, continue each 1.2B D/M checkpoint for 0.5B tokens at LR 1e-5 on an identical 50/50 mixture of natural LM text and held-out-template synthetic retrieval, keeping each arm's attention intervention unchanged. Use all five P2 seed pairs. This asks whether the pretrained robustness survives task learning. It should not replace the base-model result, and it should be excluded if it merely memorizes templates or improves only synthetic tasks.

### P4 — longer-context training, conditional and lower priority than P1/P2

The existing 30k-training campaigns are single-seed and answer a different question. A cleaner test of whether the 24k/30k reversals are positional extrapolation is:

| Field | Exact matrix |
|---|---|
| Model/arms/seeds | 365M Dense and Mixed; five paired seeds 80–84: 10 runs |
| Training | Native 16,384 context, FineWeb, same 7.21B-token budget; 10 sequences/step so tokens/step remains 163,840; 44,000 steps |
| Mixed levels | Block 128; uniform {127,95,63,43,23}, the 16k analogue of the 8k ratios |
| Evaluation | 16k primary in-span; 24k and 32k extension; three corpora; full/1/2/1/4/1/8/1/16 MoBA ladders |

This is more informative per FLOP than another 30k single seed. It establishes whether budget robustness exists when 16k is trained rather than extrapolated. It is high-value for a paper using “long-context” in the title, but it is not required for a narrow 8k-trained robustness study.

Do not launch native-30k multiseed training unless the 16k cohort is positive and a specific reviewer/venue requires the 30k regime. Existing paths such as eval/results/NATIVE30K_CORE_SELECTORS_20260725/ and eval/results/NATIVE30_CONTEXT_EXTENSION_20260726/ are useful pilots, not substitutes for replication.

### P5 — systems audit; useful only after the learning claim is secure

The systems contribution should remain modest. A defensible prefill audit is:

- frozen content-selected MoBA operator only;
- 1.2B and 3B checkpoints;
- H100 primary, A100 portability secondary;
- sequence lengths 8k/16k/32k/64k where feasible;
- batch sizes 1 and 4;
- full, 1/4, 1/8, 1/16 budgets;
- 10 warmups, 50 timed iterations, five fresh isolated processes per cell;
- p50/p95 latency, throughput, max allocated and reserved memory, selector time, compile time, realized density, and estimated attention FLOPs;
- identical inputs and checkpoint across budgets.

The current sparse path does not establish KV-cache-aware generation/decode savings. Do not build a decode systems paper unless sparse cached decoding is implemented and benchmarked end to end. Systems benchmarks are low-value compute relative to P1 and P2; a null speedup does not invalidate the learning result, it only removes deployment-efficiency claims.

## 4. Venue assessment with the current evidence

The percentages below are judgment ranges, not calibrated base rates. They assume an honest, well-written submission but distinguish evidence limitations from presentation.

### Workshop

**Outlook:** 70–90% at a well-matched efficient-ML, long-context, or language-modeling workshop; lower at a method-heavy systems workshop.

**Likely objections:** simple/expected intervention; no identified budget-distribution effect; one small-scale multiseed tier; no non-floor task benefit; evaluator provenance.

**Minimum:** complete P0, use the narrow structured-mask robustness claim, show all six seed effects and the 24k/30k boundary, and avoid systems/retrieval claims. A workshop is most useful if it is explicitly non-archival, preserving later TMLR eligibility. TMLR permits overlap with workshops only when the workshop publicly declares itself non-archival ([TMLR editorial policy](https://jmlr.org/tmlr/editorial-policies.html)).

As of August 21, NeurIPS 2026 lists August 29 as its suggested workshop-contribution date, but each workshop controls its own deadline and archival status ([official NeurIPS 2026 dates](https://neurips.cc/Conferences/2026/Dates)).

### TMLR

**Outlook:** 40–60% eventual acceptance with the current evidence after P0 and a tightly reduced claim; about 25–40% if submitted literally now with the frozen-provenance and evaluator-test gaps unresolved.

TMLR is a natural home for a careful empirical behavior study. Its stated test is whether the claims are supported by accurate, convincing evidence and whether some audience would be interested; significance or SOTA performance should not be used as a rejection criterion ([TMLR acceptance criteria](https://jmlr.org/tmlr/acceptance-criteria.html)). It is rolling and aims, without guarantee, for a decision around nine weeks ([TMLR FAQ](https://jmlr.org/tmlr/faq.html)).

**Likely objections:** “budget variation” is not identified; small n and sequential sixth seed; no selector numerical equivalence; task usefulness absent; one architecture/training corpus; result may be generic corruption robustness.

**Minimum:** P0 plus one of two choices:

1. submit the narrow “random structured mask training” empirical study and make fixed-budget causality an explicit open question; or
2. preferably complete P1 and submit the stronger Pareto/budget-distribution result.

TMLR is the only destination here where P2 scale-up and positive retrieval are valuable but not mandatory if the claim stays narrow.

### COLM

**Timing fact:** COLM 2026 is closed; its full-paper deadline was March 31, 2026 ([official COLM 2026 call](https://colmweb.org/cfp.html)). Assessment therefore refers to the next available COLM main track, whose dates were not posted at the time of this memo.

**Outlook as-is:** 20–35%.

**Likely objections:** effect is shown mainly in PPL on a 365M model; the practical LM capability result is absent; 1.2B/3B are single seed; concept is close to native sparse training and elastic-model training; the full-attention cost and long-context reversals weaken a simple claim.

**Minimum:** P0 + P1, and at least one of P2 or a convincing multiseed non-floor task ladder. A competitive COLM version should have both.

### ARR and eventual ACL-family venue

ARR is a review service, not an acceptance venue. It produces reviews and a meta-review; authors then revise/resubmit or commit the reviewed paper to a participating conference, whose program committee makes the acceptance decision ([ARR process](https://aclrollingreview.org/cfp)). The August 3 cycle is closed. The next listed deadline is October 12, 2026, with a December 20 cycle end; that cycle can feed NAACL 2027/COLING 2027 according to the current table ([ARR dates and venues](https://aclrollingreview.org/dates)).

**Outlook as-is:** 30–45% chance of broadly favorable/actionable ARR reviews; 15–30% eventual main-conference acceptance; 35–55% Findings-style outcome, where offered. These are separate judgments.

**Likely objections:** weak contribution to language processing beyond PPL; no downstream language task under the budget ladder; models are base LMs rather than instruction-capable systems; systems implementation is not an NLP result; novelty relative to sparse-attention training.

**Minimum:** P0, an 8-page sharply scoped paper, and a non-floor language task across budgets. P1 is strongly recommended. P2 makes a main-conference commitment much more credible. ARR explicitly includes Efficient Methods for NLP and Language Modeling, so it is in scope, but scope is not the same as competitiveness.

### Top-tier/main-track ML conference

For a current concrete target, ICLR 2027 has an abstract deadline of September 18 and paper deadline of September 25, 2026 ([official ICLR 2027 call](https://www.iclr.cc/Conferences/2027/CallForPapers)).

**Outlook as-is:** 8–15% at ICLR/NeurIPS/ICML-style main track.

**Likely objections:** expected idea; causal baseline missing; only one multiseed small model; weak task relevance; no architecture/data replication; exploratory significance; modest/negative systems story; 24k/30k reversals; provenance debt.

**Minimum:** P0 + P1 + P2 and a non-floor task ladder. Stronger mechanism measurement or P4 would help. Submitting the current evidence to ICLR 2027 would use reviewer attention as an experiment and leave insufficient time for a careful locked cohort, contrary to the conference's own request to keep working when correctness or completeness is uncertain.

## 5. Outlook if the proposed results hold

“Results hold” means the quantitative P1 criteria above are met, not merely that some p-value is below 0.05. For the broadened-paper forecasts below, additionally assume:

- at least 4/5 new 1.2B pairs have negative M-D C, mean C is at most -3.0 on 8k/16k, and full NLL penalty is at most 0.02 nats;
- the P1 Mixed arm has a statistically supported lower integrated five-budget NLL than both fixed-budget controls;
- at least one naturalistic and one synthetic retrieval family are non-floor and show smaller degradation for Mixed;
- all results come from the frozen evaluator with complete manifests;
- 24k/30k remain clearly labeled boundary strata, whether positive or negative;
- systems claims do not exceed the measured operator.

Under those concrete conditions:

| Destination | Broadened outlook | What could still sink it |
|---|---|---|
| Workshop | 90–98% | Poor fit or archival-policy mismatch |
| TMLR | 75–90% eventual | Correctness/provenance failure; overclaiming novelty |
| COLM main | 40–60% | Reviewers view budget sampling as obvious; task effect too synthetic/small |
| ARR reviews | 60–80% favorable | Weak NLP framing or base-model capability |
| Eventual ACL-family main | 35–55% | Significance/novelty; limited natural-task gain |
| Eventual Findings-style | 65–85% | Artifact or scope problems |
| ICLR/NeurIPS/ICML-style main | 25–40% | No architecture diversity, no strong mechanism, or effect small at 1.2B |

These numbers rise only modestly with extra 3B seeds. A clean four-arm causal result plus a five-pair 1.2B replication is more valuable than a second or third expensive 3B anecdote.

## 6. Route and timing

### Recommended route

1. **Now through early September:** P0 and the locked P1 protocol. If a suitable non-archival workshop is still open, submit a short version for feedback, explicitly labeling seeds 42–47 exploratory and not claiming budget variation.
2. **Next compute block:** complete all 24 P1 runs without optional stopping.
3. **Decision point:** if P1 identifies a Mixed Pareto advantage, start P2 and the locked task evaluations. If not, stop scale spending and prepare a narrower TMLR paper.
4. **Archival target:** TMLR after P1 is the best risk-adjusted route. If P1 + P2 + task transfer all hold, wait for COLM 2027 or the next suitable main-track ML deadline rather than compressing the work into ICLR 2027.
5. **ARR alternative:** October 12 is technically reachable for P0 plus a narrow task evaluation, but P1 completion and an 8-page rewrite make that aggressive. ARR is attractive only if the paper is framed around efficient language modeling and includes a real language-task degradation curve.

### Stop/go tree

**Gate 0: evaluator correctness**

- If full MoBA does not numerically match dense SDPA within the locked tolerance, or compiled/eager mask semantics differ: **stop** all publication work, fix, and rerun canonical evaluation. Existing PPL interactions are not admissible until reconciled.
- If it passes: proceed to P1.

**Gate 1: four-arm 365M cohort**

- If M-D fails to replicate: **stop** the method paper. Write an internal negative result or, if scientifically interesting, a workshop/TMLR reproducibility note about sequential-sample fragility.
- If M-D replicates but M is indistinguishable from R in integrated NLL: **pivot** to “structured stochastic topology exposure,” not budget augmentation. Do not spend on 3B. TMLR/workshop is the appropriate ceiling unless another mechanism emerges.
- If M is worse than R: **drop the budget-distribution claim**. A fixed-budget resampled method may be the practical recipe; this is a different paper and should be compared directly with MoBA/native sparse training.
- If M Pareto-dominates S/R under the predeclared criteria: proceed to P2.

**Gate 2: 1.2B**

- If mean C remains at most -3.0, at least 4/5 signs are negative, and full cost stays within 0.02 nats: **go** for strong-venue broadening.
- If effect shrinks to between 0 and -3 or has two or more reversals: **stop 3B**, frame scale dependence, and target TMLR.
- If it reverses: **stop** all scale compute; the result is a small-model phenomenon.

**Gate 3: tasks**

- If non-floor retrieval degradation improves on synthetic and naturalistic tasks: include it as practical corroboration.
- If PPL holds but tasks are null: keep a TMLR/ML-behavior paper and say the utility transfer is absent. COLM/ARR/main-track odds fall.
- If tasks remain at floor: do not count them. Only run the matched 0.5B-token retrieval continuation if task relevance is strategically essential.

**Gate 4: longer context and systems**

- If native-16k training holds: broaden the context claim.
- If it fails: explicitly state training-context dependence and omit “long-context robustness” from the title.
- If content-selected timing is a null or memory increases: keep the learning result and remove systems claims. Do not optimize the benchmark until the scientific claim is settled.

## 7. Novelty and literature-positioning risks

The conceptual novelty risk is high if the paper says only “train under the perturbation used at deployment.”

- **MoBA** already trains block-sparse language models, compares full and MoBA scaling, and studies a 1.5B two-stage recipe using MoBA for 90% of tokens then full attention for 10%. It also emphasizes switching between full and sparse modes ([NeurIPS 2025 MoBA paper](https://papers.nips.cc/paper_files/paper/2025/file/19eae75beed66321d62272e794a9c2ac-Paper-Conference.pdf)). This directly weakens novelty claims around native sparse training and M2D.
- **Native Sparse Attention** explicitly presents end-to-end trainable sparse attention with quality and hardware gains ([NSA paper](https://arxiv.org/abs/2502.11089)). The present work cannot claim native sparse training as new.
- **Sparsity Forcing** uses multiple token-budget rollouts during post-training and optimizes efficiency/accuracy jointly, albeit for multimodal LMs and RL rather than text next-token pretraining ([ICLR 2026 paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fc034d186280f55370b6aca7a3285a65-Abstract-Conference.html)). This makes any global “first to train over budgets” claim unsafe.
- **Universally Slimmable Networks** established the broader principle of sampling runtime widths to train one network across an accuracy–compute spectrum ([ICCV 2019 paper](https://openaccess.thecvf.com/content_ICCV_2019/html/Yu_Universally_Slimmable_Networks_and_Improved_Training_Techniques_ICCV_2019_paper.html)). The elastic-model analogy should be cited, not presented as a new principle.
- **The Sparse Frontier** already performs a broad training-free sparse-attention trade-off study across three model families, 4B–72B scales, 16k–128k contexts, and nine tasks, and explicitly identifies train–inference mismatch as future work ([ACL Findings 2026 paper](https://aclanthology.org/2026.findings-acl.1926/)). A much smaller paper needs the training-side causal result, not breadth claims.
- **RTPurbo / Full Attention Strikes Back** argues that dense LMs can be adapted to strong sparse inference in only hundreds of steps and reports substantial prefill/decode speedups ([2026 paper](https://arxiv.org/abs/2605.16928)). This raises the bar for claims that full pretraining under sparse masks is necessary.
- **Elastic Attention** adapts sparsity ratios at test time with a learned router ([2026 paper](https://arxiv.org/abs/2601.17367)). The distinction between training one robust backbone and learning an input-dependent routing policy must be explicit.

The defensible novelty is the conjunction of:

1. training on **random structured masks**, not the deployment router;
2. transfer to an **unseen content-selected** block-pruning operator;
3. a **paired multiseed loss-versus-budget frontier** rather than one chosen sparsity;
4. a causal comparison of **static fixed budget, resampled fixed budget, and varying budget**;
5. calibration and positional-extrapolation boundary analysis.

Do not claim “first” without a dedicated search current through the submission date. The literature moved materially in 2026, after several references in the original draft.

## 8. Bottom line

There is a publishable result here, but two different papers are being conflated:

- the paper already supported is a careful, narrow empirical study of relative next-token-loss robustness after structured attention corruption;
- the stronger paper worth additional compute is an elastic deployment-frontier result showing that varying training budgets beats fixed-budget sparse exposure and survives scale/task replication.

The extra compute is worth spending **only** in that order. Six more Dense/Mixed-only seeds, a second 3B anecdote, native-30k single seeds, or wider timing tables do not resolve the central reviewer objection. The four-arm 365M cohort does. If it succeeds, a five-pair 1.2B replication and non-floor task ladder can plausibly move the work from TMLR/workshop territory into serious COLM/ARR/main-track contention. If it fails, the disciplined outcome is a narrower TMLR paper, not an attempt to bury the causal ambiguity under more benchmarks.
