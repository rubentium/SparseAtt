# SparseAtt evaluation and results guide

Updated: 2026-08-25

This note is an index and provenance guide for the large `SparseAtt/eval/results/` tree. It is intended to prevent mixing the 365M control cohort with the older 1.2B/3B suites.

## Current status

- **365M matched core:** complete. The six-pair matched cohort is in `MATCHED365M_STANDALONE_20260818` plus `MATCHED365M_SEED47_20260820` and the later matched seed48 material.
- **365M P1 controls:** complete. `P1_CONTROL_MATCHED_20260822` contains 144 matched jobs (288 log/TSV files), with static seeds 42--47 and resampled seeds 42--47. These are controls, not 1.2B experiments.
- **1.2B Mixed seed70:** trained artifact exists at `checkpoints/l8k1p2b_mixed_seed70/.../checkpoint-48962`. A clearly provenance-linked matched evaluation of this exact current checkpoint is not established by the filenames in the result tree.
- **1.2B Dense seed70 and seed71:** current matched training runs are still in progress/resuming; do not treat older 1.2B result folders as automatically evaluating these current checkpoints.
- **3B:** older scale evidence exists in `SCALE3B_20260802`, generally one/few runs rather than a full multiseed replication.

## How to read the main result families

### 365M matched claim

- `MATCHED365M_STANDALONE_20260818`: initial standalone matched Dense/Mixed PPL grid.
- `MATCHED365M_SEED47_20260820`, `MATCHED365M_SEED48_20260821`: additional matched seeds.
- `MATCHED365M_ROPECTL_A1P0_SEED42_20260820` through seed46 and related folders: scalar/distance RoPE control, not the main Mixed model.
- `MATCHED365M_DROPOUT_P28_20260819`: dropout control.
- `P0_FROZEN_MATCHED_20260821`: frozen evaluation-stack/control reruns.

The strongest audited 365M summary is a six-pair mean log-ratio change of about **-6.99 points**, with 11/12 length-by-corpus cells negative and an exact paired two-sided sign-flip p-value of 0.03125. The 24k FineWeb cell is an important positive/reversal boundary.

### P1 controls

`P1_CONTROL_MATCHED_20260822/` has these exact variants:

- `static42` ... `static47`
- `resampled42` ... `resampled47`

Each variant has PPL TSV/log pairs for 8192, 12288, 16384, and 24576 tokens on FineWeb, ArXiv, and PG19. The aggregate is summarized in `analysis/P1_COMPLETE_CONTROL_AGGREGATE_20260823.md`.

Interpretation: the controls do not fully reproduce the Mixed robustness pattern, but they reduce the margin and show that the effect is not uniform at the longest extrapolated length. This is supporting/mechanistic evidence, not a replacement for the main matched claim.

### 1.2B suites

The folders with `1P2B`/`1p2b` in their names are older 1.2B evaluation batteries, including:

- `MATCHED_8K_RANDOM_1P2B_20260726`
- `CONTROLS_1P2B_HELDOUT_20260725`
- `HELDOUT_SELECTORS_1P2B_20260725`
- `POSITION_HELDOUT_1P2B_20260725`
- `RESAMPLED_FINAL_1P2B_HELDOUT_20260726`
- `FINAL_ENDPOINT_REFRESH_1P2B_20260726`
- `FINAL_FIXED_1P2B_20260726`
- `EXTENDED_RULER_1P2B_20260726`
- `RANDOM_RULER_1P2B_20260726` and `FINAL_RANDOM_RULER_30K_1P2B_20260727`

These contain PPL, RULER/passkey, LongBench, fixed/resampled controls, and 30K endpoint tests. They should be cited only with the checkpoint/config provenance recorded in their logs or manifests. Do not assume they evaluate the current seed70/seed71 training runs merely from the directory name.

### 3B and other scale results

- `SCALE3B_20260802`: 3B scale check; useful as directional evidence, not a multiseed statistical replication.
- `G2_365M_30K`, `NATIVE30K_M2D_CORE_20260731`, and `SEED365M_EXTRAP_20260807`: long-context/30K boundary and extrapolation experiments.
- `R2_FIXEDTAU_RULER_8K_20260820`: fixed-temperature/RULER calibration and retrieval stress tests.

## Recommended provenance workflow

For every claim, join results by **checkpoint path, model scale, seed, training context, attention variant, deployment top-k, evaluation corpus, and evaluation length**. Prefer TSV files for numbers and their neighboring `.log` for command/config details. Treat a result as “matched” only when Dense and Mixed use the same training data, token budget, evaluation windows, and checkpoint criterion.

## Paper-level interpretation

The defensible framing is narrow: attention-budget augmentation can improve relative next-token-loss robustness under deployment-time block-budget shift in the ordinary length range, with mechanistic controls and an explicit long-context boundary. The evidence does not establish a generic retrieval, quality, memory, or efficiency claim. The 1.2B/3B material is scale-directional until current checkpoint provenance and matched evaluations are frozen.

## Known hazards

- Directory names encode campaigns, not always exact checkpoint identity.
- Some resumed runs have checkpoint-step mismatches; record the actual saved checkpoint.
- Long-context 24k/30k reversals are real boundaries, not missing data to silently average away.
- Retrieval suites can be near floor; do not infer retrieval superiority from PPL robustness.
- Keep logs, TSVs, manifests, and command/config files together when publishing a table.
