# Independent paper-positioning audit: training over attention budgets

**Audit date:** 2026-08-21  
**Repository snapshot inspected:** `/mloscratch/homes/navasard/sparse/SparseAtt` at Git commit `5637886f0cc760009989b14e68c6ae06d4827418`, plus the uncommitted working-tree state and result artifacts present on the audit date  
**Primary result corpus:** `eval/results/`  
**Scope:** independent assessment of the strongest paper supported by the current evidence, not a reconstruction of a pre-existing narrative

## Executive decision

The strongest defensible paper is a **paired empirical study of robustness to a train–deploy attention-budget shift**:

> Training a decoder-only LM over a distribution of random structured block-attention budgets makes its next-token loss substantially less sensitive to aggressive deployment-time content-selected block pruning. At 365M parameters, this relative robustness is consistent across six paired training seeds and most corpus/length cells; it is only partly explained by attention-temperature calibration and is not reproduced by ordinary attention dropout or a scalar positional-distance control.

This should be positioned as **attention-budget augmentation / robustness**, not as a new sparse-attention selector, a generic quality improvement, a retrieval breakthrough, a memory-efficiency result, or a claim that sparse training universally improves long-context extrapolation.

The cleanest current result is the latest 365M Dense–Mixed paired PPL grid. Across seeds 42–47, three corpora, four evaluation lengths, and the full-to-tightest nominal deployment contrast, the mean paired crossover is

\[
C=-6.989\quad\text{100×log-PPL-ratio points},
\]

with all six seed-pair means negative. This is equivalent to a `6.75%` reduction in the Mixed/Dense perplexity ratio from full to tight deployment (`exp(-0.069889)-1`). An exact paired sign-flip test gives one-sided `p=0.015625` and two-sided `p=0.03125`; a descriptive paired-*t* 95% interval is `[-7.865, -6.113]` log-ratio points. The two-sided result is statistically fragile: with the original five seeds it was `p=0.0625`, and seed 47 was added later, without a preregistered stopping rule.

The result is broad but not universal. Eleven of the twelve length×corpus cell means have the predicted negative crossover, and every seed agrees within each of those cells. The exception is 24k FineWeb, where **all six seeds have the opposite interaction** (`C=+6.978`). At 24k, both Dense and Mixed can improve when attention is pruned; this is a warning that full attention is itself pathological under large positional extrapolation. The single-seed 1.2B and 3B campaigns likewise support the effect at 8k and 16k but reverse strongly at 30k. These are important boundary conditions, not artifacts to hide in an appendix.

My publication-readiness judgment is therefore:

- **Promising serious-conference paper, but not yet a secure submission.** The paired 365M effect is unusually seed-stable and the controls make the phenomenon interesting.
- **The current evidence is underpowered for a definitive causal or scaling claim.** There are only six independent paired training units at 365M, one effectively paired unit at 1.2B, and one at 3B. The inferential threshold was crossed only after adding the sixth seed.
- **The largest missing comparison is not another generic downstream benchmark.** It is a multiseed, matched family of fixed-budget structured sparse controls that separates “seeing sparse attention” from “training over a distribution of budgets.”
- **Correctness and provenance hardening are mandatory before submission.** The latest primary grids lack manifests/code hashes, post-August results are outside the provenance ledger, recent evaluation code is uncommitted, and there are specific compile-path and resume-LR risks described below.

## 1. What was audited and how evidence was admitted

The result tree contained 90 top-level result directories, 15,698 files, and approximately 354 GiB at the time of inspection. I inspected the contents—not only the names—of the material PPL, calibration, dropout, RoPE, adaptation, retrieval, downstream, scale-up, position, selector, and efficiency families; their manifests/status files where present; the provenance ledger; representative raw TSV/JSON outputs and logs; checkpoint configs; and the training/evaluation implementation used to interpret the measurements.

Evidence was treated as claim-bearing only when the checkpoint identity, model arm, evaluation condition, and completion status could be resolved from the artifact itself or a trustworthy manifest. I used raw TSV/JSON values rather than trusting precomputed narrative summaries when reconstructing the core claims. The following were excluded from quantitative claims:

- anything under `eval/results/MAINTRACK_20260722_INVALID_DENSE_20260722_0052/`;
- the quarantined `eval/invalid_results/HELDOUT_DENSE_CKPT46000_20260726/` campaign, whose nominal Dense checkpoint was actually the sparse/resampled `run_20260527_053212/checkpoint-46000`;
- aggregate selector tables contaminated by that invalid campaign, notably rows in `eval/results/SELECTOR_TRADEOFF_ANALYSIS_20260725/paired_dense_vs_mixed_effects.tsv` and related matched tables;
- failed, pending, partial, smoke, repair, recovery, floor-diagnostic, contended-backup, and “no-needle” jobs as evidence of a model effect;
- duplicates and repeated evaluations as additional experimental units;
- per-window/token pseudo-replication. The training seed pair is the experimental unit for the main claim.

The 2026-07-26 provenance ledger (`eval/results/evaluation-provenance-ledger-20260726.md`, with TSV/JSON companions) covers 18 manifests, 1,722 evaluation jobs, and 1,773 checkpoint/job rows. It reports 1,598 verified and 175 excluded rows overall; among 1,454 completed artifact rows, 1,279 were completed-and-verified, with no completed mismatches or unresolved mappings. This is useful for older campaigns but **does not cover the August primary, dropout, temperature, or RoPE results**.

## 2. Recommended paper claim and framing

### 2.1 The claim the data support

A good title family would be:

> **Training Across Attention Budgets Improves Robustness to Deployment-Time Block Sparsity**

The central framing should be distributional robustness to a change in the computation graph. The Dense and Mixed models are trained from scratch with otherwise matched 365M Qwen-like configurations at 8k context. Dense uses dense causal attention. Mixed samples training masks from a pool spanning structured random-block levels `[63, 47, 31, 21, 11]` with block size 128. At deployment, both arms are evaluated through the same content-aware block selector over a ladder from full to progressively tighter top-*k* budgets.

That distinction is scientifically valuable: the Mixed arm is not trained with the deployment selector. The result is evidence that exposure to a distribution of random structured connectivity patterns can transfer to robustness under content-selected sparsification.

The contribution stack should be:

1. **An estimand for compute-budget robustness.** Compare how the between-training-arm log-PPL gap changes as the same deployment operator is tightened.
2. **A matched multiseed result.** Six Dense–Mixed training-seed pairs, balanced evaluation tokens, FineWeb plus arXiv/PG19, and lengths from 8k to 24k.
3. **Mechanistic stress tests.** Held-out fixed-temperature calibration explains only 35–39% of the effect; ordinary attention dropout and a scalar RoPE distance proxy do not reproduce it.
4. **Honest limits.** The effect becomes clear only at aggressive budgets, fails in one 24k cell, does not presently establish retrieval robustness, and reverses at 30k in the single-seed scale-up runs.
5. **A possible quality/robustness recovery recipe.** A brief late dense phase at 365M recovers full-budget quality while retaining roughly half of the robustness, but this is secondary until the resume-LR confound is removed.

### 2.2 Claims that should not be made

The existing evidence does **not** support any of the following:

- “Mixed training improves language-model quality” without qualification. On average over the latest 365M grid, Mixed is `+1.239` log-ratio points worse at full deployment and `-5.750` points better at the tightest deployment.
- “The benefit grows monotonically as attention is reduced.” The average interaction is slightly positive at the nominal half budget and becomes material only around one eighth and one sixteenth.
- “The result holds at long contexts” in general. The 24k FineWeb interaction is opposite, and the 30k 1.2B/3B interactions reverse strongly.
- “Sparse training improves retrieval.” Tight-budget RULER is near floor; several attractive passkey/RULER results are single-seed, selector-dependent, and often use random-mask deployment rather than the main MoBA-style selector.
- “The method saves memory.” The audited measurements show flat or larger peak memory.
- “The speedup tracks the nominal sparsity.” It does not; the end-to-end forward speedups are much smaller than nominal attention-budget reductions.
- “The distribution over budgets is the causal ingredient.” Fixed/resampled structured controls are not yet replicated at 365M, and the older 1.2B factorial is single-seed and confounded by very different full-budget quality.
- “Calibration is irrelevant.” Fixed-temperature controls reduce the magnitude substantially, by 35–39%; they simply do not eliminate it.
- any “first” or novelty claim without a dedicated, current literature audit.

## 3. Primary 365M evidence

### 3.1 Canonical artifacts and evaluation balance

The latest canonical raw files are:

- seeds 42–46: `eval/results/MATCHED365M_STANDALONE_20260818/{dense,mixed}/ppl/ppl_{8192,12288,16384,24576}_topk_365m_{dense,mixed}_seed{42..46}_{arxiv,fineweb,pg19}.tsv`
- seed 47: `eval/results/MATCHED365M_SEED47_20260820/{dense,mixed}/ppl/ppl_{8192,12288,16384,24576}_topk_365m_{dense,mixed}_seed47_{arxiv,fineweb,pg19}.tsv`

All use checkpoint step 44,000. Each length/corpus/model cell evaluates approximately 393,168 next-token targets, balanced by changing the number of windows: 48 at 8,192; 32 at 12,288; 24 at 16,384; and 16 at 24,576. The deployment ladders are:

| Length | Full | ~1/2 | ~1/4 | ~1/8 | ~1/16 (“tight”) |
|---:|---:|---:|---:|---:|---:|
| 8,192 | 64 | 31 | 16 | 8 | 4 |
| 12,288 | 96 | 48 | 24 | 12 | 6 |
| 16,384 | 128 | 64 | 32 | 16 | 8 |
| 24,576 | 192 | 96 | 48 | 24 | 12 |

These are nominal selected-block counts/fractions. Because attention is causal and the diagonal/local block is always retained, they are **not equal to realized edge density, FLOP fraction, or memory fraction**.

### 3.2 Estimand

For seed pair `s`, corpus `c`, length `l`, and deployment budget `b`, define the between-arm log-PPL gap

\[
g_{sclb}=\operatorname{NLL}_{\text{Mixed},sclb}-\operatorname{NLL}_{\text{Dense},sclb}.
\]

The full-to-tight crossover is

\[
C_{scl}=100\left(g_{scl,\text{tight}}-g_{scl,\text{full}}\right).
\]

Negative values mean Mixed becomes relatively better than Dense as the deployment budget tightens. The reported global statistic first averages the 12 length×corpus cells within each seed pair, then summarizes the six seed-pair values. This protects the inference from treating 72 cells or millions of tokens as independent training replicates.

The factor 100 makes the number easy to read, but `C` is **not literally a percentage-point difference**. A value `C=-6.989` means that the Mixed/Dense PPL ratio is multiplied by `exp(-0.06989)=0.9325`, a 6.75% relative reduction.

### 3.3 Seed-level result

| Paired seed | Mean `C` over 4 lengths × 3 corpora |
|---:|---:|
| 42 | -7.018 |
| 43 | -7.098 |
| 44 | -6.383 |
| 45 | -6.366 |
| 46 | -8.564 |
| 47 | -6.505 |
| **Mean** | **-6.989** |

The sample SD across seed-pair means is `0.834`, SE `0.341`. All six signs agree. Under independent, exchangeable seed pairs and sign symmetry, the exact sign-flip probabilities are one-sided `1/64=0.015625` and two-sided `2/64=0.03125`. The descriptive paired-*t* 95% interval is `[-7.865, -6.113]`.

This is compelling consistency but weak asymptotics. It should be reported as an exact small-*n* paired analysis with the assumptions stated, not as a high-powered estimate. In particular, the pre-seed-47 five-pair mean was `-7.086`, for which the minimum attainable two-sided exact *p* was `0.0625`. The decision to add seed 47 and the history of extensive prior sweeps make the final `p<0.05` exploratory rather than confirmatory.

### 3.4 Cell-level results and the main contradiction

The following are six-seed mean NLLs and crossover values reconstructed from the raw TSVs.

| Length | Corpus | Dense full | Dense tight | Mixed full | Mixed tight | `C` |
|---:|---|---:|---:|---:|---:|---:|
| 8k | arXiv | 3.118845 | 3.413642 | 3.152582 | 3.337336 | -11.004 |
| 8k | FineWeb | 2.920775 | 2.993418 | 2.938840 | 2.971172 | -4.031 |
| 8k | PG19 | 3.834667 | 3.981835 | 3.858626 | 3.943002 | -6.279 |
| 12k | arXiv | 3.125154 | 3.358893 | 3.167622 | 3.261513 | -13.985 |
| 12k | FineWeb | 2.957014 | 3.006408 | 2.977950 | 2.969852 | -5.749 |
| 12k | PG19 | 3.849646 | 3.963069 | 3.882362 | 3.911056 | -8.473 |
| 16k | arXiv | 3.208559 | 3.335196 | 3.248273 | 3.227045 | -14.787 |
| 16k | FineWeb | 3.032907 | 3.004517 | 3.031687 | 2.963137 | -4.016 |
| 16k | PG19 | 3.924344 | 3.955215 | 3.947341 | 3.895049 | -8.316 |
| 24k | arXiv | 3.422771 | 3.283101 | 3.450581 | 3.195684 | -11.523 |
| 24k | FineWeb | 3.308663 | 2.990858 | 3.216517 | 2.968490 | **+6.978** |
| 24k | PG19 | 4.116976 | 3.930479 | 4.096637 | 3.883328 | -2.681 |

For the eleven negative cells, all six seed-specific `C` values are negative. For 24k FineWeb, all six are positive: `[+6.113, +6.835, +7.974, +4.411, +6.005, +10.528]`. This is not seed noise. It is a genuine regime change in the interaction.

The interpretation matters. At 24k FineWeb, Mixed has lower NLL than Dense at both full and tight deployment; however, Dense benefits more from pruning, so Mixed's relative advantage shrinks. More broadly, at 24k the mean full-deployment Mixed–Dense gap is already `-2.823` log-ratio points, unlike the positive full gap at shorter lengths. This is consistent with full attention becoming harmful during 3× positional extrapolation, so the crossover no longer isolates ordinary pruning robustness.

Mean `C` by length is:

| Length | Mean `C` over corpora |
|---:|---:|
| 8k | -7.105 |
| 12k | -9.402 |
| 16k | -9.040 |
| 24k | -2.409 |

For a future locked analysis, 8k should be the in-training-length stratum, 12–16k the moderate-extension stratum, and 24k/30k an explicitly separate extrapolation stress test. For the current paper, both the all-four-length aggregate and the separate strata should be reported; silently dropping 24k after seeing it would be post-hoc cherry-picking.

### 3.5 The full deployment curve is threshold-like, not smoothly monotone

After averaging logs over all six seed pairs and 12 cells:

| Nominal deployment budget | Mixed–Dense gap | Change from full (`C`) |
|---|---:|---:|
| Full | +1.239 | 0.000 |
| ~1/2 | +1.427 | +0.188 |
| ~1/4 | +1.112 | -0.127 |
| ~1/8 | -1.706 | -2.945 |
| ~1/16 | -5.750 | -6.989 |

Thus the strongest empirical statement is about **aggressive pruning**. At full deployment, the geometric-mean Mixed/Dense PPL ratio is about `exp(0.012391)=1.0125` (Mixed 1.25% worse). At the tightest deployment it is `exp(-0.057497)=0.9441` (Mixed 5.59% better). Half-budget deployment is slightly worse in relative terms, and quarter budget is approximately neutral relative to full.

This curve should be a main-paper figure. Reporting only the full and tight endpoints invites an incorrect monotonic interpretation.

## 4. Mechanistic and causal controls

### 4.1 Fixed-temperature calibration: a substantial partial explanation

The relevant implementation and artifacts are:

- `analysis/r2_calibration_probe.py`
- `analysis/r2_heldout_calibration.py`
- `analysis/R2_CALIBRATION_PROBE_summary.json`
- `analysis/R2_HELDOUT_FIXEDTAU_20260819/shard_{0..3}.tsv`
- `analysis/R2_HELDOUT_FIXEDTAU_EXPANDED_20260820/shard_0.tsv`

Temperature is altered at evaluation by scaling query normalization by `1/tau`; this changes softmax sharpness without changing selector rankings. Fixed values selected on the initial calibration block were Dense `(tau_full=1.00, tau_tight=1.10)` and Mixed `(tau_full=0.95, tau_tight=1.05)`.

At 8k over seeds 42–46 and three corpora:

| Data block | Windows/corpus | Baseline `C` | Fixed-temperature `C` | Magnitude explained |
|---|---:|---:|---:|---:|
| Calibration block | 24 | -6.889 | -4.327 (oracle) | 37.2% |
| Held-out block 1, offset 24 | 24 | -7.212 | -4.664 | 35.3% |
| Held-out block 2, offset 48 | 24 | -7.137 | -4.381 | 38.6% |

The fixed-temperature held-out seed effects are all negative. Block 1 gives `[-4.220, -3.983, -4.117, -4.481, -6.519]`; block 2 gives `[-4.248, -3.694, -3.889, -4.286, -5.788]`. With five pairs the exact tests are one-sided `p=0.03125` and two-sided `p=0.0625`.

The right conclusion is: **calibration/attention sharpness explains a meaningful 35–39% of the crossover, but a seed-stable residual remains on two disjoint held-out blocks.** Calling temperature either the entire mechanism or irrelevant would contradict the data. This is strong enough for a main-paper mechanism section, provided the calibration-selection protocol and five-seed limitation are explicit.

### 4.2 Ordinary attention dropout does not reproduce the effect

`eval/results/MATCHED365M_DROPOUT_P28_20260819/manifest.json` and `summary.json` document a complete 60/60 evaluation grid for five from-scratch Dense-style models with ordinary post-softmax attention dropout `p=0.28` (seeds 42–46). Recomputing the same four-length, three-corpus statistic gives:

| Contrast | Mean `C` | Seed-pair values | Exact one-sided *p* in negative direction | Two-sided *p* |
|---|---:|---|---:|---:|
| Mixed − Dense | -7.086 | all 5 negative | 0.03125 | 0.0625 |
| Dropout − Dense | +2.355 | `+3.237,+3.435,-0.759,+4.239,+1.623` | 0.96875 | 0.125 |
| Mixed − Dropout | -9.441 | all 5 negative | 0.03125 | 0.0625 |

Dropout–Dense `C` by length is `-0.427, -0.103, +2.099, +7.852` for 8k, 12k, 16k, and 24k. This is evidence against a generic regularization explanation. It is **not** evidence that structured sparse exposure or budget variation is necessary: only one dropout rate was tested, and elementwise attention-weight dropout is not a topology-matched block-dropout control.

### 4.3 Scalar RoPE distance matching also does not reproduce the effect

The RoPE control trains Dense models with sampled scalar position scales `[1.0, 0.9896339488, 0.9692159692, 0.9420289855, 0.8730158730]`, designed as a proxy for the mean attended key-distance ratios of the Mixed mask levels. Artifacts are split across:

- `eval/results/MATCHED365M_ROPECTL_A1P0_SEED42_20260821/`
- `eval/results/MATCHED365M_ROPECTL_A1P0_SEED43_20260821/`
- `eval/results/MATCHED365M_ROPECTL_A1P0_SEED44_20260821/`
- `eval/results/MATCHED365M_ROPECTL_A1P0_SEED45_20260821/`
- `eval/results/MATCHED365M_ROPECTL_A1P0_SEED46_20260820/`
- builder: `analysis/mk_ropectl_cfg.py`

All 60 expected PPL TSVs are present and readable, but there is no single comprehensive manifest; per-seed metadata are inconsistent, and the supporting RoPE code is uncommitted.

Across seeds 42–46 and the four-length, three-corpus grid:

| Contrast | Mean `C` | Seed-pair values | Exact two-sided *p* |
|---|---:|---|---:|
| RoPE control − Dense | -0.382 | `+0.196,+0.427,-0.838,+0.040,-1.736` | 0.50 |
| Mixed − RoPE control | -6.703 | all 5 negative | 0.0625 |

The RoPE-control `C` by length is `+0.044, +0.202, +0.193, -1.967`. This argues against a **single scalar mean-distance explanation**. It does not match the higher-order connectivity, per-query variability, graph topology, or full distribution of attended distances, so it is not a definitive structural control.

### 4.4 Fixed and resampled structured masks: suggestive, but currently the missing causal centerpiece

The older 1.2B factorial includes Dense, a static fixed-50% model, a resampled fixed-50% model, and Mixed. The relevant endpoint artifacts are distributed across `eval/results/FINAL_ENDPOINT_REFRESH_1P2B_20260726/`, `eval/results/FINAL_FIXED_1P2B_20260726/`, and `eval/results/L1_2B_REMAINING/`; checkpoint configs identify fixed level 31 with pool size 1 versus resampled level 31 with pool size 10,000.

At 8k/16k across three corpora, using the single available training seed:

| Training arm vs Dense | Mean `C` | Mean full-budget gap |
|---|---:|---:|
| Fixed 50% | -13.738 | +10.466 |
| Resampled 50% | -11.037 | +8.098 |
| Mixed budgets | -5.412 | +0.944 |

Fixed and resampled training can produce even larger crossovers, but at an enormous full-budget quality cost. Mixed is the better apparent Pareto point, not necessarily the uniquely robust intervention. At 30k the fixed/resampled full-attention evaluations become catastrophic, making their very large crossover statistics uninterpretable as ordinary pruning robustness.

This single-seed factorial is a useful hypothesis generator. A replicated 365M version, with training compute and mask statistics matched, is the highest-value missing experiment because it can distinguish:

- exposure to any sparse topology;
- resampling topology at a fixed budget;
- varying the budget itself;
- and ordinary regularization.

### 4.5 Late densification may recover the Pareto tradeoff, with a resume confound

`eval/results/M2D_365M_MULTISEED_20260731/` contains five-seed Mixed-to-Dense experiments. M2D20 resumes Mixed at step 35k and trains dense through step 44k (approximately the final 20% of training). Using the exact 8k/16k top-*k* endpoint files:

| Arm vs Dense | Mean `C`, 8k/16k × 3 corpora | Seed values | Full-budget gap |
|---|---:|---|---:|
| Mixed | -8.058 | `-8.111,-7.633,-7.265,-7.280,-10.004` | +2.058 |
| M2D20 | -4.576 | `-4.294,-4.155,-3.971,-4.216,-6.244` | -0.312 |

Thus M2D20 removes the average full-budget deficit and retains about 57% of the Mixed crossover magnitude. A three-seed M2D10 result gives `C=-5.818` and a full gap of `+0.653`.

This is potentially an excellent secondary contribution, but the committed resume implementation reset the optimizer learning rate to the configured peak before the scheduler restored the scheduled value after a step. The step-35k source optimizer state has LR approximately `5.15e-5` versus configured peak `5e-4`, implying a roughly 10× one-step jump for these resumed runs. The current uncommitted `train.py` fixes that behavior. Until M2D is rerun with the fixed resume path, it should be labeled a promising, slightly confounded result rather than the main method.

## 5. Scale-up evidence and extrapolation boundary

### 5.1 1.2B

The most comparable endpoints are Dense checkpoint 50,462 under `eval/results/FINAL_ENDPOINT_REFRESH_1P2B_20260726/` / `L1_2B_REMAINING/` and Mixed checkpoint 50,462 under `eval/results/L1_2B_REMAINING/`. There is one nominally matched Dense42–Mixed42 comparison. `eval/results/MIXED_SEED43_CORE_20260731/` adds Mixed seed43 at 8k/16k but reuses Dense42, so it is not a second independent pair.

For Mixed42 − Dense42:

| Length | arXiv `C` | FineWeb `C` | PG19 `C` | Mean |
|---:|---:|---:|---:|---:|
| 8k | -7.867 | -3.794 | -6.700 | -6.120 |
| 16k | -8.612 | -1.918 | -3.582 | -4.704 |
| 30k | +22.401 | +28.605 | +20.585 | **+23.863** |

Mixed43 compared with the same Dense42 has mean `C=-8.019` at 8k and `-5.344` at 16k. This supports reproducibility of the direction across two Mixed trainings but cannot estimate a paired-seed variance.

At 30k, Dense full attention is already highly pathological and pruning often greatly improves absolute NLL. For example, FineWeb Dense goes from NLL `3.483` at full to `2.597` at tight, while Mixed goes from `3.222` to `2.621`; the relative interaction consequently reverses. The 30k result should be presented as a positional-extrapolation regime change.

### 5.2 3B

`eval/results/SCALE3B_20260802/{3b_dense,3b_mixed,3b_m2d20}/` contains one training seed per arm. The final 8k top-*k* repair status is complete (`jobs_topk_fix.status.json`, 6/6); 16k/30k top-*k* files are readable and overlapping 30k selector rows agree numerically, but they do not have an equally clean standalone completion manifest. Several earlier 3B waves failed or remained pending and must not be pooled into the final cells.

For Mixed − Dense:

| Length | arXiv `C` | FineWeb `C` | PG19 `C` | Mean |
|---:|---:|---:|---:|---:|
| 8k | -22.283 | -5.356 | -9.334 | -12.324 |
| 16k | -12.203 | -1.944 | -2.755 | -5.634 |
| 30k | +17.898 | +33.760 | +42.183 | **+31.280** |

M2D20 remains negative at 8k/16k (`-8.010` mean over six cells) and has mixed 30k interactions (`+6.543, -11.638, +23.176`; mean `+6.027`). These are descriptive single-seed observations, not statistical scaling evidence.

The scale-up campaigns therefore support a careful statement—“the 8k/16k direction appears at 1.2B and 3B”—but not “the effect scales.” They also sharpen the boundary: around 30k, roughly 3.75× the training context, the relative interaction changes sign.

## 6. Downstream, retrieval, and efficiency evidence

### 6.1 Ordinary downstream quality is approximately preserved, not improved

`eval/results/MULTISEED_365M_DOWNSTREAM_20260725/evals.tsv` contains 1,330 successful rows for five seeds per arm, including repeated MMLU subtask rows. At full attention, Dense and Mixed are broadly similar without a consistent winner:

| Task/setting | Dense mean | Mixed mean |
|---|---:|---:|
| ARC-Challenge 0-shot | 0.2633 | 0.2611 |
| ARC-Challenge 25-shot | 0.2643 | 0.2683 |
| ARC-Easy 0-shot | 0.4724 | 0.4763 |
| ARC-Easy 25-shot | 0.5118 | 0.5136 |
| HellaSwag 0-shot | 0.3291 | 0.3282 |
| HellaSwag 10-shot | 0.3351 | 0.3261 |
| LAMBADA accuracy | 0.2545 | 0.2604 |
| MMLU 0-shot | 0.2329 | 0.2330 |
| MMLU 5-shot | 0.2554 | 0.2603 |
| PIQA | 0.6263 | 0.6253 |
| WikiText word PPL | 32.986 | 33.786 |

This can support “no broad downstream collapse at full deployment,” after paired uncertainty is calculated at the top-level task level. It cannot support benchmark superiority; the many MMLU subtasks must not be treated as independent confirmation or mined for wins.

The matched 1.2B seven-task LongBench endpoints under `eval/results/FINAL_ENDPOINT_REFRESH_1P2B_20260726/MAINTRACK_20260722/longbench/` have almost identical unweighted macro scores: Dense `4.950`, Mixed `4.931`. Per-task Dense/Mixed scores are 2WikiMQA `7.729/8.539`, HotpotQA `3.401/3.370`, MultiFieldQA `11.960/11.036`, MuSiQue `1.621/2.284`, NarrativeQA `0.792/0.736`, PassageRetrieval `4.573/3.624`, and Qasper `4.570/4.930`. These are single-checkpoint, low-score, full-attention results and belong in the appendix.

### 6.2 Tight-budget retrieval is not established

The cleanest recent test is `eval/results/R2_FIXEDTAU_RULER_8K_20260820/manifest.json`: 105 TSVs covering five seeds, three RULER tasks (multi-key, multi-value, variable tracking), five depths, and 50 examples/depth. Pooled across tasks/depths:

| Arm/condition | Exact match | Token score |
|---|---:|---:|
| Dense full, tau 1 | 0.0448 | 0.6106 |
| Dense tight, tau 1 | 0.0008 | 0.4452 |
| Dense tight, fixed tau | 0.0008 | 0.4533 |
| Mixed full, tau 1 | 0.0803 | 0.6600 |
| Mixed full, fixed tau | 0.0947 | 0.7143 |
| Mixed tight, tau 1 | 0.0067 | 0.4672 |
| Mixed tight, fixed tau | 0.0061 | 0.4661 |

Tight exact match is essentially at floor, and temperature does not rescue it. Mixed is better than Dense in several rows, but the scientifically honest conclusion is that PPL crossover does not currently imply usable long-range retrieval under the tightest MoBA budget.

Older passkey/RULER campaigns contain intriguing but non-general evidence:

- In `PASSKEY_N100`, single-seed 1.2B Dense full/tight exact match is `0.032/0.034`, while fixed50 is `0.850/0.038` and resampled50 `0.954/0.040`; full results differ dramatically but tight results collapse.
- In 1.2B extended selector runs, Mixed with Quest at 8k reaches exact match around `0.316–0.328` across several budgets versus Dense `0.004–0.208`; at 16k Mixed is `0.104–0.164` versus Dense `0.004–0.108`. Sliding-window outcomes differ again.
- In single-seed 3B random-mask passkey, Mixed full is `0.982` versus Dense `0.390` at 8k and `0.400` versus `0.038` at 16k, while tight scores mostly collapse. Random-mask RULER multi-key also favors Mixed at several budgets, but 30k is near floor.

Those results depend on model size, task construction, selector, and budget. Random-mask deployment is closer to the training corruption than the paper's content-selected deployment and should not be conflated with the main result. Use them as exploratory appendix evidence and motivation for a better retrieval study.

### 6.3 Efficiency is a modest implementation result, not the paper's novelty

The strongest content-selected throughput artifact is `eval/results/THROUGHPUT_AUDIT_20260726/moba_30k_r100.tsv`, a teacher-forced 1.2B 30k forward-pass audit with 100 repetitions:

| Deployment | Throughput (tokens/s) | Relative to dense | Peak memory |
|---|---:|---:|---:|
| Dense | 38,214 | 1.00× | 11.853 GB |
| MoBA k=120 | 40,137 | 1.05× | ~11.853 GB |
| MoBA k=60 | 50,815 | 1.33× | ~11.853 GB |
| MoBA k=30 | 60,856 | 1.59× | ~11.853 GB |

The 3B efficiency files under `eval/results/SCALE3B_20260802/*/efficiency/` use a random sparse mask, batch size 1, three warmups, and ten timed repeats in a single serial campaign. For 3B Mixed at 30k, dense is `34,837` tokens/s and k=15 is `54,215` tokens/s (`+55.6%`), but peak memory rises from `15.519` to `19.818` GB. At 8k and 16k the speedups are about 14.9% and 29.6%, also with higher memory.

These measurements show that the implementation can realize moderate teacher-forced speedups. They do not establish training savings, generation/decode speed, KV-cache savings, memory savings, or hardware-portable systems performance. Hardware metadata, run-to-run variance, batch-size sweeps, realized density, and end-to-end prefill/decode are missing. A small honest table is enough; a systems headline is not defensible.

## 7. Statistical limitations and likely reviewer objections

### 7.1 Experimental unit and dependence

The independent unit is a paired training run, not a corpus, length, window, token, checkpoint, task subcategory, or rerun. Evaluation windows are fixed across arms and seeds, and length conditions likely reuse or nest underlying text streams. Treating the 72 primary seed×cell values, or millions of tokens, as independent would severely understate uncertainty.

Pairing by seed is sensible because it aligns initialization/data-order choices as far as the implementation permits, but it is not a perfect randomized block: arm-specific stochastic mask sampling can alter RNG consumption and later training trajectories. The exact sign-flip test additionally assumes independent paired effects and symmetry under the null. These assumptions should be stated.

### 7.2 Small *n*, sequential analysis, and multiplicity

Six pairs are enough for the observed all-negative pattern to attain two-sided exact `p=0.03125`, but one flipped sign would materially change the conclusion. The sixth pair was produced after the five-pair result, and many earlier sweeps, lengths, selectors, checkpoints, and datasets exist in the repository. There is no evidence of a preregistered primary contrast or stopping rule. Reviewers can reasonably view the *p*-value as selected after exploration.

The appropriate remedy is a locked confirmatory cohort, not a more elaborate asymptotic test on the same six pairs. The paper should expose the full seed-level table, report the historical five-seed analysis, avoid cell-level significance stars, and distinguish confirmatory from exploratory analyses.

### 7.3 The crossover is relative

A negative `C` can arise because Mixed degrades less, because Dense degrades more, because Mixed improves, or because full attention is pathological. The raw endpoint NLLs must accompany the interaction. The 24k and 30k examples demonstrate why an interaction alone can be misleading.

### 7.4 Budget is nominal, not compute matched

Top-*k*/number-of-blocks is labeled as a budget fraction, but causal masking and mandatory local blocks alter realized density. A sampled random-mask diagnostic at 8k/k4 produced realized density around `0.0923`, not the nominal 6.25%. Selection overhead also changes throughput. Any “16× sparsity,” FLOP, or compute claim requires measured realized edges/FLOPs and end-to-end timing.

### 7.5 Missing causal baselines

Ordinary dropout and scalar RoPE controls rule out two simple explanations, but neither is topology matched. A skeptical reviewer can still say the result comes from generic fixed sparse exposure, resampling, mean connectivity, or another regularizer rather than budget variation. The single-seed 1.2B factorial strengthens that objection because fixed/resampled models also have large crossovers.

### 7.6 Architecture/data breadth

The only multiseed primary evidence uses one Qwen-like 365M architecture, one 8k-from-scratch training recipe, consecutive seeds 42–47, and one training corpus. arXiv and PG19 add evaluation-distribution breadth but not training/architecture replication. The scale runs are effectively single-seed. Claims of architecture-, data-, or scale-generality should wait.

### 7.7 Task relevance

Perplexity is a sensitive continuous measure, but reviewers will ask whether a 6.75% change in the relative PPL ratio translates to useful performance. Current tight-budget retrieval is often at floor, and downstream benchmarks are predominantly full-attention. The paper needs at least one multiseed, non-floor downstream task evaluated across the same budget ladder.

## 8. Implementation, provenance, and artifact risks

These issues should be fixed or explicitly disclosed before publication.

### 8.1 Main evaluation operator needs equivalence tests

`eval/moba_eval.py` installs the content-selected sparse attention implementation from `sparseatt/moba_attention.py` and returns a compiled model. The “full” top-*k* setting is intended to include every causal block and match dense causal SDPA. There is no dedicated integration test showing numerical equivalence between full MoBA and the original dense path across sequence lengths/dtypes, nor a test that tight and full actually diverge.

This matters because `analysis/r2_calibration_probe.py` exposed a concrete trap: eager `flex_attention` could ignore the intended block mask and produce identical full/tight results, while the compiled path worked. The primary script compiles, so this does not by itself invalidate the primary data, but it makes compiled/eager path tests non-negotiable. The existing `tests/` coverage does not contain a MoBA full-vs-SDPA integration test.

### 8.2 Training-mask semantics and reported budget need clearer documentation

`sparseatt/sparse_attention.py` samples a mask-pool entry per forward/layer. Random candidate blocks include non-diagonal future blocks before the causal mask removes them; the diagonal/local block is retained. Consequently the configured levels do not directly equal realized causal attention density. The paper should diagram the sampling process and report empirical per-layer/query retained-edge distributions.

### 8.3 Latest results lack frozen provenance

The repository HEAD predates the latest results. At audit time the working tree had modifications to:

- `eval/moba_eval.py`
- `eval/ruler_eval.py`
- `sparseatt/attention.py`
- `sparseatt/config.py`
- `train.py`

and untracked temperature/RoPE/pinned-evaluation scripts and result directories. The latest 365M primary directories contain raw PPL TSVs/logs but no manifest recording code commit/diff, command, environment, GPU, checkpoint hash, dataset hash, or completion summary. The RoPE control is even less consistently manifested.

Until 2026-08-19, `eval/moba_eval.py` prepended an external fork at `/mloscratch/homes/navasard/sparse/SparseAtt-baselines` to `sys.path`. Seeds 42–46 in the August 18 grid likely ran through that import path; seed 47 ran after the uncommitted removal and likely used the local tree. The audited fork was clean at commit `534e60f…`, and the core `sparseatt/model.py` and `sparseatt/moba_attention.py` contents matched the main tree, reducing the likelihood of a numerical difference. It remains mixed provenance and should be eliminated by a frozen rerun.

### 8.4 Resume-LR bug affects adaptation interpretation

As described above, the committed resume code temporarily restored the configured peak LR rather than preserving the scheduler's current LR. The M2D source checkpoint shows an approximately 10× discrepancy. All adaptation/recovery experiments and any interrupted control run that resumed through this code path should be audited; affected headline runs should be rerun after the current fix is committed and tested.

### 8.5 Duplicate and stale artifacts can silently change the sample

`eval/results/SEED365M_8K_20260806/`, `SEED365M_16K_20260806/`, and `SEED365M_EXTRAP_20260807/` substantially duplicate the later pinned grids. Comparing overlapping rows found 24/150 tiny NLL differences, maximum absolute difference about `2.21e-4` and mean about `8e-6`, consistent with minor evaluation nondeterminism rather than new training units. The later pinned grids should be canonical; older rows should not be pooled.

Directory labels in M2D include confusing constructs such as duplicated seed names, and the 3B tree contains `_contended_efficiency_backup` plus many status files from failed superseded waves. A paper artifact should provide one immutable inclusion manifest rather than asking readers to infer “latest valid” from timestamps.

### 8.6 Known invalid aggregates

The invalid Dense campaign is not merely isolated in a clearly named directory: its rows were consumed by at least one selector tradeoff aggregate. Any inherited summary/figure must be regenerated from an explicit allowlist. The 2026-07-26 ledger correctly reports no completed provenance mismatches after exclusions, but its cutoff means it cannot certify the experiments most central to this paper.

## 9. What belongs in the main paper versus appendix

### Main paper

1. **Method and estimand.** Dense versus Mixed training, random training masks versus content-selected deployment, exact block/budget definitions, and `C` in log-PPL-ratio units.
2. **Six-pair 365M result.** Per-seed `C`, full five-point budget curves, raw full/tight NLL or PPL, and the exact sign-flip analysis.
3. **Cell heatmap with all 12 cells.** The 24k FineWeb positive interaction must be visible, accompanied by separate 8k / moderate extension / 24k discussion.
4. **Temperature calibration.** Calibration block plus both held-out blocks, showing the 35–39% explained fraction and residual.
5. **Matched controls.** Ordinary dropout and RoPE proxy, with a precise statement of what each does and does not control.
6. **Boundary/negative-result panel.** 1.2B and 3B 8k/16k directional replication versus 30k reversal; tight RULER floor. These prevent overgeneralization.
7. **Small efficiency table.** Measured content-selected throughput and unchanged memory, clearly separated from the learning claim.
8. **Limitations.** Six pairs, sequential analysis, missing multiseed structured baseline, nominal budget, no strong tight-budget downstream win, and provenance/correctness status.

If M2D is rerun without the resume issue, it can become a main-paper Pareto result. In its current form it should be a shaded secondary result or appendix item.

### Appendix / artifact

- every per-seed, per-length, per-corpus, per-budget row and exact analysis code;
- the historical five-seed versus final six-seed inference;
- complete dropout and RoPE tables;
- 1.2B fixed/resampled factorial and all M2D schedules;
- single-seed 1.2B/3B PPL, passkey, RULER, selector, position-bin, and native-30k campaigns;
- full-attention 365M downstream and 1.2B LongBench;
- alternative selector and random-mask results, labeled separately from MoBA;
- throughput methodology, raw repetitions, and contended-run exclusions;
- a machine-readable inclusion/exclusion manifest, provenance ledger, checkpoint hashes, data hashes, environment lock, and known-issue log;
- smoke/recovery/floor diagnostics only where they document correctness, never as independent evidence.

### Exclude entirely from scientific aggregates

- `MAINTRACK_20260722_INVALID_DENSE_20260722_0052`;
- `eval/invalid_results/HELDOUT_DENSE_CKPT46000_20260726`;
- selector aggregate rows derived from either invalid source;
- failed/incomplete 3B waves and contended efficiency backups;
- repeated copies of the same checkpoint/evaluation as extra samples;
- token/window-level tests that ignore the training-run hierarchy.

## 10. Prioritized experiments and engineering work

### P0 — required before a defensible submission

1. **Freeze and verify the evaluation stack.** Commit the exact training/evaluation code; remove the external-fork import; record environment, compiler, device, checkpoint SHA256, dataset/window hashes, and command lines. Add integration tests for (a) full MoBA versus dense SDPA, (b) compiled versus eager behavior or an explicit hard failure for unsupported eager mode, (c) full versus tight mask divergence, (d) selector top-*k* and causal/local invariants, and (e) measured realized density. Regenerate the canonical primary grid from the frozen stack.

2. **Run a locked confirmatory 365M cohort.** Before launching, write an immutable analysis plan specifying new paired seeds, the primary length/corpus strata, endpoints, inclusion rules, and one-/two-sided tests. Ten or more genuinely new seed pairs would materially stabilize the estimate; do not stop when a significance threshold is crossed. Keep the existing seeds as discovery data and report confirmation separately.

3. **Run replicated topology-matched structured controls.** At minimum, five or more paired seeds for: fixed static 50%, resampled fixed 50%, Mixed budgets, and Dense, all at 365M with matched tokens/optimizer/compute. Add a structured block-dropout/DropAttention control if feasible and a fixed-budget arm matched to Mixed's mean realized density. This is the experiment that identifies whether budget variation matters.

4. **Fix and rerun the M2D schedule if it is a contribution.** Preserve optimizer/scheduler state exactly, test resume equivalence against uninterrupted training, and rerun the five paired M2D20 seeds. Report both full-quality recovery and retained tight-budget robustness.

### P1 — high value for main-track confidence

5. **Replicate scale-up at 1.2B and/or 3B.** Use at least five paired seeds at 8k and 16k, with 24k/30k preregistered as a separate extrapolation boundary. One well-replicated larger scale is more useful than many single-seed task batteries.

6. **Add non-floor downstream evaluation across the same deployment ladder.** Choose tasks calibrated to the capability of each model, or use a stronger/fine-tuned scale. Evaluate full, 1/4, 1/8, and 1/16 with multiple seeds. Retrieval tasks should have enough headroom at full and tight deployment to measure degradation rather than floor effects.

7. **Deepen mechanism measurement.** On held-out data, measure per-layer/head attention entropy, selected-block margins, logit variance, link-distance distributions, and sensitivity to temperature. Compare a broader predeclared temperature family and topology controls that match more than mean RoPE distance. Separate calibration from connectivity robustness quantitatively.

### P2 — useful but not central

8. **Do a real systems audit.** Benchmark the same content-selected operator used in the main result for prefill and autoregressive decode, multiple batch sizes and sequence lengths, repeated isolated H100/A100 runs, allocated and reserved peak memory, KV cache, selector overhead, realized edges/FLOPs, and training cost. Report CIs and break-even lengths.

9. **Improve data documentation.** Publish evaluation text/window construction, overlap/nesting across lengths, contamination checks, hashes, and the exact FineWeb/arXiv/PG19 sampling rules. This is necessary to interpret length and OOD effects.

10. **Architecture/data replication.** After the causal story is secured, repeat on another decoder family or training corpus. This is lower priority than proper structured controls and confirmatory seeds.

## 11. Verification map

| Evidence family | Primary verification paths | Status for claims |
|---|---|---|
| Latest 365M paired PPL | `eval/results/MATCHED365M_STANDALONE_20260818/`; `eval/results/MATCHED365M_SEED47_20260820/` | Primary; raw complete-looking TSVs, but no frozen manifest |
| Older duplicate 365M PPL | `eval/results/SEED365M_8K_20260806/`; `SEED365M_16K_20260806/`; `SEED365M_EXTRAP_20260807/` | Do not pool; use only for consistency checks |
| Temperature calibration | `analysis/R2_CALIBRATION_PROBE_summary.json`; `analysis/R2_HELDOUT_FIXEDTAU_20260819/`; `analysis/R2_HELDOUT_FIXEDTAU_EXPANDED_20260820/` | Main mechanistic control, five seeds |
| Temperature RULER | `eval/results/R2_FIXEDTAU_RULER_8K_20260820/manifest.json` and TSVs | Main negative/boundary result |
| Ordinary dropout | `eval/results/MATCHED365M_DROPOUT_P28_20260819/manifest.json`, `summary.json`, arm PPL TSVs | Main control, 60/60 complete |
| RoPE control | `eval/results/MATCHED365M_ROPECTL_A1P0_SEED{42..45}_20260821/`; seed46 `_20260820/`; `analysis/mk_ropectl_cfg.py` | Useful control; weak provenance/uncommitted code |
| 365M M2D | `eval/results/M2D_365M_MULTISEED_20260731/` | Secondary; five seeds but resume-LR confound |
| 1.2B endpoints | `eval/results/FINAL_ENDPOINT_REFRESH_1P2B_20260726/`; `L1_2B_REMAINING/`; `MIXED_SEED43_CORE_20260731/` | Descriptive scale evidence |
| 3B campaign | `eval/results/SCALE3B_20260802/` and `jobs*.status.json` | Descriptive single-seed evidence; use allowlist |
| 365M downstream | `eval/results/MULTISEED_365M_DOWNSTREAM_20260725/evals.tsv` | Appendix/preservation claim |
| 1.2B LongBench | `eval/results/FINAL_ENDPOINT_REFRESH_1P2B_20260726/MAINTRACK_20260722/longbench/` | Appendix; single checkpoint |
| Passkey/RULER/selectors | `eval/results/PASSKEY*`; `RULER/`; `EXTENDED_RULER_1P2B_20260726/`; `RANDOM_RULER_1P2B_20260726/`; `SCALE3B_20260802/*/{passkey,ruler}/` | Exploratory/boundary only |
| Efficiency | `eval/results/THROUGHPUT_AUDIT_20260726/`; `eval/results/SCALE3B_20260802/*/efficiency/`; `eval/efficiency_eval.py` | Small descriptive table only |
| Provenance | `eval/results/evaluation-provenance-ledger-20260726.{md,tsv,json}` | Trustworthy only through ledger cutoff |
| Invalid Dense | `eval/results/MAINTRACK_20260722_INVALID_DENSE_20260722_0052/`; `eval/invalid_results/HELDOUT_DENSE_CKPT46000_20260726/` | Exclude |
| Contaminated aggregate | `eval/results/SELECTOR_TRADEOFF_ANALYSIS_20260725/paired_dense_vs_mixed_effects.tsv` | Regenerate from allowlist before use |
| Core implementation | `sparseatt/sparse_attention.py`; `sparseatt/moba_attention.py`; `eval/moba_eval.py`; `train.py` | Needs frozen commit and integration tests |

## 12. Suggested abstract-level wording

A defensible abstract can say, in substance:

> Sparse-attention deployment changes a language model's computation graph, and models trained only with dense attention may be brittle to that shift. We train matched 365M decoder-only LMs either with dense attention or with stochastic block masks drawn across attention budgets, then deploy both with the same content-selected block-attention operator. Across six paired seeds, three corpora, and four sequence lengths, budget-distribution training reduces the Mixed/Dense perplexity ratio by 6.75% from full to the tightest nominal budget; all six paired effects agree. The advantage emerges under aggressive budgets rather than monotonically across the full range. Held-out attention-temperature calibration explains 35–39% of the crossover but leaves a consistent residual, while ordinary attention dropout and a scalar positional-distance control do not reproduce it. Single-seed scale-ups show the same direction at 8–16k but reverse at 30k, and tight-budget retrieval remains weak, delimiting the claim. These results motivate attention-budget augmentation as a route to deployment robustness while identifying the structured controls and scale replication still needed for causal generality.

Do not put the exact `p=0.03125` in the abstract without also making clear that the sixth seed was added after an exploratory five-seed analysis. The ratio translation (`6.75%`) is preferable to calling `C=-6.989` a “6.99% improvement.”

## Bottom line

There is a real, coherent paper in the repository: **models trained across structured attention budgets are more robust in next-token loss when a content-selected deployment budget becomes very tight**. The six-pair 365M effect is strikingly consistent, survives two simple matched controls, and remains partly unexplained after held-out calibration. The paper becomes stronger—not weaker—when it treats 24k FineWeb, 30k scale reversals, and retrieval floors as evidence about the boundary of the phenomenon.

The current corpus does not yet prove that varying the budget is the causal ingredient, that the result scales statistically, or that it yields broadly useful downstream sparse deployment. The fastest route to a defensible serious-conference submission is therefore: freeze and test the evaluation path, run a locked confirmatory seed cohort, replicate fixed/resampled structured controls, and only then spend substantial compute on broader benchmarks or systems optimization.
