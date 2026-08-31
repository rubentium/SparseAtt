# Held-out fixed-temperature calibration result

## Design

The original R2 temperature sweep selected temperatures on packed windows 1--24.
This follow-up does **not** refit or reselect temperature. It applies the selected
values to the disjoint packed windows 25--48 (`window_offset=24`, 24 windows):

| arm | k = 64 | k = 4 |
|---|---:|---:|
| Dense | 1.00 | 1.10 |
| Mixed | 0.95 | 1.05 |

All runs use the pinned paired 365M `checkpoint-44000` inventory, five seeds and
three corpora. Raw outputs are `shard_0.tsv` through `shard_3.tsv` in this folder.

## Result

| quantity | mean C |
|---|---:|
| held-out, tau = 1 baseline | **-7.212 %** |
| held-out, fixed temperatures | **-4.664 %** |
| fraction explained on held-out windows | **35.3 %** |

For comparison, the original same-window oracle probe moved C from -6.889% to
-4.327%, or 37.2%. The held-out estimate is therefore 1.9 percentage points lower
than the oracle ceiling, while retaining the same qualitative conclusion.

Per-seed held-out C, baseline -> fixed temperature:

| seed | tau = 1 | fixed tau |
|---|---:|---:|
| 42 | -7.812% | -4.220% |
| 43 | -6.221% | -3.983% |
| 44 | -5.751% | -4.117% |
| 45 | -7.032% | -4.481% |
| 46 | -9.247% | -6.519% |

All five fixed-temperature seed means remain negative. The paired exact sign-flip
test remains one-sided p=0.03125 and two-sided p=0.0625.
