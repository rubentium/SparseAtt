# SparseAtt

Training and evaluation code for [**Attention Temperature Confounds Zero-Shot Context Extension**](https://arxiv.org/abs/2611.31113) by Ruben Navasardyan.

## Main takeaway

A comparison at the default attention temperature can make a training change look better at longer contexts when the dense baseline's attention logits are poorly calibrated. In one of three 365M pairs trained with FP32 master weights and BF16 compute, the block-sparse-trained model appeared to have about 7% lower perplexity at 30k tokens. The gap disappeared after calibrating each model's attention temperature on separate calibration windows and scoring on held-out windows. Tuning at the target length is a diagnostic, not a zero-shot extension method.

## Results and reproducibility

- **Start with [the paper (v2)](https://arxiv.org/html/2611.31113v2):** §4.4 and Table 4 show the standard-precision comparison; §3.2 describes how the temperature is selected, and Appendix C has the detailed result tables.
- **Result files:** Appendix E describes the reproducibility archive, including per-window results, analysis scripts, and table and figure checks. The archive is available from the author; see the correspondence address in the paper.
- **Checkpoints:** The paper's trained checkpoints are not released. This repository provides the code, not a standalone rerun of the published results.

## Code map

| Path | What's there |
| --- | --- |
| [`train.py`](train.py) and [`configs/`](configs/) | Training entry point and experiment configurations |
| [`sparseatt/`](sparseatt/) | Qwen3-style model and attention implementation |
| [`eval/`](eval/) | Evaluation code |
| [`requirements.txt`](requirements.txt) | Python dependencies |
| [Sparse sampling notes](docs/SPARSE_SAMPLING_ALGORITHM.md) | Implementation notes; see Appendix A of the paper for the reported training setup |

[`run_locked_tau.py`](run_locked_tau.py) is a separate RULER retrieval sweep driver with cluster-specific paths. It does not reproduce the paper's perplexity tables.

The earlier TokenPrune quick start is in the README's Git history. Its commands refer to files that are no longer at the repository root and are not a recipe for the paper.
