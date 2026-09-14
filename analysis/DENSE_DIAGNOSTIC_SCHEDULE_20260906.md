# True-dense diagnostic schedule (2026-09-06)

## Purpose

Test whether the dense-deployment context-extension result is explained by
attention-logit temperature, positional/RoPE sensitivity, late-position loss,
ordinary dropout, or fixed/resampled sparse-topology exposure. All inference in
this campaign uses the actual dense SDPA path (`deploy_sparsity=dense`), not the
full-budget MoBA path.

## Primary checkpoints

- 365M Dense/Mixed seeds 42--47.
- 1.2B legacy Dense/Mixed seed 42; Dense seeds 70--71; Mixed seeds 71--72.
- 3B Dense/Mixed endpoint pair.

Excluded from claim-bearing evaluation:

- 1.2B Dense seed 72: repaired training is unfinished.
- 1.2B Mixed seed 70: checkpoint 48,962 has the known DDP resume-step defect.

## Existing control checkpoints

- 365M Dense + attention dropout p=.28, seeds 42--46.
- 365M scalar RoPE-training control, seeds 42--46.
- 365M static-nrb35 and resampled-nrb35, seeds 42--47.
- Native-30k 1.2B Dense/Mixed/Fixed/Resampled factorial (control/appendix only).

## Evaluation grid

- Lengths: 8,192; 16,384; 24,576; 30,720.
- Corpora: FineWeb, PG19, arXiv.
- True-dense temperature sweep: tau = 0.90, 0.95, 1.00, 1.05, 1.10, 1.20.
- Equal RoPE position-scale sensitivity: 1.00, .95, .90, .875, and linear
  position interpolation `8192/eval_len` where distinct.
- Baseline position-binned NLL: eight bins per corpus/length.
- Controls receive the baseline and linear-PI dense evaluations; they are not
  given the full temperature sweep.

The RoPE sweep is a controlled linear-position-scaling sensitivity test. It is
not YaRN or dynamic-NTK: this repository exposes `rope_scaling` in configuration
but does not implement it in the attention path.

## Placement and durability

- Two 5xA100-40GB pods: all 365M work and 1.2B at 8k/16k.
- One 4xA100-80GB pod: 1.2B at 24k/30k and all 3B work.
- First phase: 120 checkpoint-length jobs.
- Queued structured-control phase expands the schedule to 184 total jobs.
- Every completed condition is appended and fsynced immediately to its TSV.
- Atomic claim directories prevent duplicate work across pods.
- Failed jobs are retried once; partial valid rows survive preemption.

Results: `eval/results/DENSE_DIAGNOSTICS_20260906/`.

Launchers:

- `eval/dense_diagnostic_eval_20260906.py`
- `eval/dense_diagnostic_dispatcher_20260906.py`
