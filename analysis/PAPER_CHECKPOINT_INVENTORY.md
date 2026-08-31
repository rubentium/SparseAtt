# Paper checkpoint inventory

Canonical final-checkpoint evacuation set. Only complete, paper-relevant endpoints are listed; intermediate, failed, NaN, interrupted, duplicate, and exploratory runs are excluded.

## Groups
- primary_365m: six Dense-Mixed seed pairs (42-47), checkpoint 44000; primary claim-bearing grid.
- control_dropout_365m: five ordinary attention-dropout controls (p=.28), seeds 42-46.
- control_rope_365m: five scalar RoPE-distance controls (a=1.0), seeds 42-46.
- scale_1p2b_factorial: older Dense/Mixed/Fixed/Resampled 1.2B factorial endpoints; descriptive/appendix evidence.
- scale_1p2b_current: current 1.2B seed-70 Mixed and seed-71 Dense endpoints.
- scale_3b_boundary: 3B Dense/Mixed endpoints used for scale/boundary analysis.

## Evaluation coverage
Primary 365M endpoints: matched PPL ladder across FineWeb, ArXiv, PG19 at 8k/12k/16k/24k. Dropout and RoPE: matched control grids. Older 1.2B factorial: FINAL_ENDPOINT_REFRESH, FINAL_FIXED, and L1_2B_REMAINING batteries (PPL, selector, passkey/RULER/LongBench where present). 3B: 8k/16k direction and 30k reversal/boundary analysis. See PAPER_POSITIONING_AUDIT_20260821.md for caveats and exact result manifests.

## Status
Current seed-70 Mixed was restarted from checkpoint-48750; inventory points to existing complete checkpoint-48962 until the restarted run reaches its terminal checkpoint. Current seed-70 Dense is unfinished and excluded.

See PAPER_CHECKPOINT_INVENTORY.tsv for machine-readable paths.
