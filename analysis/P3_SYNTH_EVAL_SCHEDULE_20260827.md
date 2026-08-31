# Locked synthetic P3 evaluation schedule

Naturalistic retrieval is deferred. This schedule contains only the three
synthetic configurations that satisfied the predeclared 30--80% Dense-full
exact-match calibration range on both old Dense seeds 42 and 43.

## Frozen configurations

| ID | Capability | Context | Evidence copies | MoBA top-k budgets | Examples |
|---|---|---:|---:|---|---:|
| `onekey_8k_r1` | one-key retrieval | 8,192 | 1 | 64, 16, 8, 4 | 200 (40 x 5 depths) |
| `twokey_8k_r1` | two-key distractor retrieval | 8,192 | 1 | 64, 16, 8, 4 | 200 (40 x 5 depths) |
| `onekey_16k_r3` | one-key retrieval | 16,384 | 3 | 128, 32, 16, 8 | 200 (40 x 5 depths) |

All answers use one-token values. Depths are 0.1, 0.3, 0.5, 0.7, and
0.9. Templates, example seed, scoring, and budgets are frozen before scoring
claim-bearing checkpoints.

## Phase A: immediately runnable 365M cohort

- Models: Dense and Mixed, paired seeds 42--47.
- Endpoint: checkpoint 44,000 for all 12 models.
- Work: 12 checkpoints x 3 configurations = **36 GPU jobs**.
- Each job sweeps four budgets, yielding 144 task/context/budget cells.
- Four-GPU placement: nine jobs per A100.

## Phase B: gated 1.2B cohort

- Models: Dense and Mixed, paired seeds 70--73.
- Work when complete: 8 checkpoints x 3 configurations = **24 GPU jobs**.
- Each job sweeps four budgets, yielding 96 task/context/budget cells.
- Launch a seed pair only after both endpoint checkpoints are available.

Current readiness at schedule creation:

- Seed 70 Mixed: endpoint 48,962 exists; wait for Dense 70 endpoint.
- Seed 70 Dense: training.
- Seed 71 Dense: endpoint 50,462 exists; wait for Mixed 71 endpoint.
- Seed 71 Mixed: training.
- Seeds 72--73: incomplete or not started.

## Total

- **60 GPU jobs** across 20 checkpoints.
- **240 evaluation cells** after four-budget expansion.
- The TSV manifest is authoritative for checkpoint paths, readiness gates, and
  four-GPU slot assignment.

Calibration outputs are not part of the claim-bearing result set. Two-value
and four-hop configurations remain excluded because their Dense-full exact
match stayed below the calibration range.
