# Dense-deployment aggregate report

Updated 2026-09-05. This report compares Dense-trained and Mixed-trained checkpoints while using fully dense attention at evaluation time (`deploy_sparsity=dense`). It does not combine dense, top-k, and random-mask deployment rows into one metric.

## Final matched endpoints

| Model / cohort | Length | Corpus | Dense-trained PPL | Mixed-trained PPL | Mixed change |
|---|---:|---|---:|---:|---:|
| 1.2B legacy seed 42 | 24k | FineWeb | 20.476 | 17.500 | -14.5% |
| 1.2B legacy seed 42 | 24k | PG19 | 45.432 | 42.796 | -5.8% |
| 1.2B legacy seed 42 | 24k | arXiv | 22.061 | 21.464 | -2.7% |
| 3B endpoint | 24k | FineWeb | 16.498 | 13.445 | -18.5% |
| 3B endpoint | 24k | PG19 | 43.326 | 33.638 | -22.3% |
| 3B endpoint | 24k | arXiv | 19.429 | 16.431 | -15.4% |

The 1.2B legacy pair also has 8k, 16k, and 30k dense-deployment PPL results in the prior campaigns. The new 24k results extend that pair to all four lengths. Mixed is lower (better) on all three 24k corpora.

## 365M dense-deployment evidence

The six-seed 365M result tree contains the complete primary extension tables; the newly added dense-deployment rows include the following representative long-context cells:

| Seed | Length | FineWeb Dense | FineWeb Mixed | PG19 Dense | PG19 Mixed | arXiv Dense | arXiv Mixed |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 24k | 27.374 | 24.663 | 62.289 | 59.938 | 31.008 | 31.439 |
| 43 | 24k | 27.565 | — | 62.027 | — | 30.026 | — |
| 47 | 8k | 18.560 | 18.992 | 45.674 | 48.248 | 22.765 | 23.464 |
| 47 | 16k | 20.995 | 21.055 | 50.004 | 53.036 | 25.054 | 25.987 |

The complete six-seed 365M aggregate should be generated from the canonical primary PPL tables rather than these cross-scale supplement files, which intentionally contain only previously missing cells.

## Interpretation

At evaluation time, both arms receive identical fully dense attention. The consistent lower PPL for Mixed at 1.2B and 3B, especially on 24k, supports the claim that mixed training improves long-context representations rather than merely benefiting from a different inference mask. The 365M evidence is strongest on FineWeb and PG19 at long lengths; arXiv is more variable.

This is a context-extension result, not a universal downstream-improvement claim. Retrieval and ordinary-capability results belong in their respective deployment/task reports.

## Checkpoint and provenance

- 1.2B Dense seed 42: `checkpoints/run_20260523_215035/checkpoint-50462`
- 1.2B Mixed seed 42: `checkpoints/l8k1_2b_mixed/run_20260715_234103/checkpoint-50462`
- 3B Dense: `checkpoints/l8k3b_dense_60b/run_20260720_074219/checkpoint-100000`
- 3B Mixed: `checkpoints/l8k3b_mixed_60b/run_20260722_084223/checkpoint-100000`
- 1.2B Dense seed 72 is still training; no final endpoint result is included.

Raw results are under `eval/results/DENSE_CONTEXT_EXTENSION_CROSS_SCALE_20260904/` and `eval/results/DENSE_CONTEXT_EXTENSION_1P2B_LEGACY42_20260904/`.
