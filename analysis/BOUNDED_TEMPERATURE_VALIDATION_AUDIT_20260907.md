# Bounded temperature validation audit (2026-09-07)

This is the provenance and analysis contract for the bounded validation round. It
supersedes any conclusion based on pooling unequal sets of temperature-evaluation rows.
All comparisons below are paired by model size, context length, corpus, window, and
evaluation protocol.

## Decision scope

The round tests whether the default-temperature context-extension advantage of Mixed
pretraining survives (a) fair scalar-temperature calibration and (b) independently
generated retrieval answers. It adds no training and pauses further random/top-k
expansion.

## Canonical checkpoints

| tier / arm | checkpoint | endpoint | model.pt bytes |
|---|---|---:|---:|
| 1.2B Dense, seed 71 | `checkpoints/l8k1p2b_dense_seed71/run_20260823_140253/checkpoint-50462` | 50,462 | 2,404,819,483 |
| 1.2B Mixed, seed 71 | `checkpoints/l8k1p2b_mixed_seed71/run_20260826_175205/checkpoint-50462` | 50,462 | 2,404,819,483 |
| 3B Dense, seed 42 | `checkpoints/l8k3b_dense_60b/run_20260720_074219/checkpoint-100000` | 100,000 | 6,009,048,131 |
| 3B Mixed, seed 42 | `checkpoints/l8k3b_mixed_60b/run_20260722_084223/checkpoint-100000` | 100,000 | 6,009,048,131 |

The 1.2B checkpoints have 28 layers and hidden size 1536. The 3B checkpoints have 36
layers and hidden size 2304. Dense checkpoints have no active mixed-NRB set; Mixed
checkpoints do. All validation in this round uses **dense deployment** and changes only
the scalar attention temperature.

## Training exposure audit

| tier | optimizer steps | global batch | tokens / optimizer step | tokens / arm |
|---|---:|---:|---:|---:|
| 1.2B seed-71 pair | 50,462 | 60 sequences | 491,520 | 24,803,082,240 |
| 3B seed-42 pair | 100,000 | 60 sequences | 491,520 | 49,152,000,000 |

For the 1.2B runs, per-device batch 1 and gradient accumulation were adjusted with
world size (4 GPUs: 15, 5 GPUs: 12, 6 GPUs: 10), preserving global batch 60. For the
3B campaign, all inspected training headers report global batch 60 and 491,520 tokens
per optimizer step. The `60b` directory label is historical and incorrect: the actual
3B exposure is 49.152B tokens.

Some old 1.2B resume configs have misleading filenames or output-path labels. They are
not evidence for checkpoint identity; the canonical paths and final matched configs
above are the comparison contract.

## Evaluation protocol

### Calibration and held-out PPL

- Identical grid for each arm: `0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95,
  1.00, 1.10, 1.25, 1.50, 2.00`.
- Lengths: native 8,192 and extended 30,720.
- Corpora: FineWeb, arXiv, and PG19.
- Temperature is selected only on calibration windows. Reported PPL is computed on
  disjoint held-out windows.
- Paired aggregation uses the intersection of identical corpus/window rows and computes
  geometric-mean PPL via mean NLL. Unequal row sets must never be pooled.

### Retrieval

- Tasks: passkey, multikey, multivalue, and variable tracking.
- 30k cross-temperature test: every model at `tau=0.80`, `0.85`, and `1.00`, regardless
  of which arm selected which value.
- Native 8k control: every model at `tau=1.00` and its PPL-selected temperature.
- 100 examples per depth with fixed example and sampling seeds; identical depth grid,
  prompts, answer placement, scoring, batch size, and decoding-independent
  teacher-forced likelihood code across arms.

### Generated-answer validation

- Tasks: passkey and multikey at 30k.
- Fixed 25-example sample per model/task/temperature (five examples at each of five
  depths).
- Gold answer tokens are removed from the prompt; the model greedily generates the
  answer (`do_sample=false`). Exact match and token accuracy are written per example.
- Each row is flushed to a partial TSV immediately, so preemption does not erase
  completed examples.

Evaluator source hashes (SHA-256 at launch):

- `passkey_temperature_eval_20260906.py`: `a1f95fed...fc08`
- `ruler_eval.py`: `7037857f...092f`
- `temperature_protocol_eval_20260906.py`: `6accbfe7...b436`
- `temperature_generation_eval_20260907.py`: `1bde2842...024c`

## Corrected exploratory paired PPL (seed 42)

These values replace the invalid unequal-row pooled table. They remain exploratory;
the claim-bearing replication is seed 71 at 1.2B plus the 3B pair.

Each cell is `selected tau; PPL at tau=1 -> held-out PPL at selected tau`.

| size | length | Dense | Mixed |
|---|---:|---|---|
| 365M | 8k | 1.00; 32.835 -> 32.835 | 0.95; 33.088 -> 32.850 |
| 365M | 16k | 0.90; 36.048 -> 33.579 | 0.90; 36.267 -> 33.102 |
| 365M | 24k | 0.85; 42.362 -> 32.298 | 0.85; 40.524 -> 31.457 |
| 365M | 30k | 0.85; 55.940 -> 35.311 | 0.80; 52.543 -> 34.751 |
| 1.2B | 8k | 1.00; 22.038 -> 22.038 | 0.95; 22.441 -> 22.380 |
| 1.2B | 16k | 0.90; 24.248 -> 22.549 | 0.90; 24.395 -> 22.539 |
| 1.2B | 24k | 0.90; 31.411 -> 21.662 | 0.85; 28.787 -> 21.405 |
| 1.2B | 30k | 0.85; 47.806 -> 23.994 | 0.80; 41.270 -> 23.952 |
| 3B | 8k | 1.00; 18.640 -> 18.640 | 0.95; 18.436 -> 18.382 |
| 3B | 16k | 0.90; 20.250 -> 18.983 | 0.90; 19.338 -> 18.359 |
| 3B | 24k | 0.85; 27.452 -> 18.109 | 0.85; 22.297 -> 17.573 |
| 3B | 30k | 0.85; 47.213 -> 20.203 | 0.80; 32.666 -> 20.260 |

Interpretation before the replication finishes: Mixed has a large default-temperature
long-context advantage, while one globally tuned scalar explains almost all 30k PPL
separation in the exploratory 1.2B and 3B pairs. The remaining scientific question is
whether retrieval and generated answers retain a Mixed advantage under the paired
cross-temperature protocol.

## Execution manifest

The dispatcher contains 100 atomic jobs:

- 4 seed-71 calibration jobs;
- 48 teacher-forced 30k cross-temperature retrieval jobs;
- 32 native-8k retrieval/control jobs;
- 16 generated-answer jobs.

Jobs use atomic claim files and distinct result paths. A failed job is recorded and the
worker continues; completed outputs are not overwritten on relaunch. The two dispatcher
shards contain 48 and 52 jobs and currently occupy ten A100-40GB GPUs.

## Framing decision rule

- If retrieval and generated-answer differences survive paired calibration and the
  cross-temperature swap, retain the stronger retrieval contribution.
- If they disappear, frame the result narrowly: Mixed pretraining improves untuned
  context extension, and scalar attention calibration explains most of the PPL gain.
- Do not use the discarded pooled percentages, seed-42-only findings, or teacher-forced
  correctness alone as evidence of independent answer generation.
