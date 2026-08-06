# CORRECTION — errata E2 and E3 of PAPER_CONTEXT.txt are WRONG. Retract the retraction.

Verified 2026-08-06 directly against the raw per-run TSVs on the cluster at
`/mloscratch/homes/navasard/sparse/SparseAtt/eval/results/SCALE3B_20260802/*/ruler/*.tsv`.

## Root cause: the digest compiled the FLOOR control into the real-data section

`PAPER_CONTEXT.txt` SECTION 4 lists `niah_*` rows with exact match 0.000 and token
accuracy ~0.41-0.44. Those numbers are **the needle-removed floor control**, not the
real measurement. Column-by-column proof for 16k / niah_multikey / budget 16:

| depth | digest Dense | floor TSV Dense | digest Mixed | floor TSV Mixed | digest M2D20 | floor TSV M2D20 |
|---|---|---|---|---|---|---|
| 0.1 | 0.000/0.418 | 0.0/0.418 | 0.000/0.418 | 0.0/0.418 | 0.000/0.422 | 0.0/0.422 |
| 0.3 | 0.000/0.416 | 0.0/0.416 | 0.000/0.436 | 0.0/0.436 | 0.000/0.434 | 0.0/0.434 |
| 0.5 | 0.000/0.418 | 0.0/0.418 | 0.000/0.406 | 0.0/0.406 | 0.000/0.420 | 0.0/0.420 |
| 0.7 | 0.000/0.414 | 0.0/0.414 | 0.000/0.430 | 0.0/0.430 | 0.000/0.434 | 0.0/0.434 |
| 0.9 | 0.000/0.406 | 0.0/0.406 | 0.000/0.420 | 0.0/0.420 | 0.000/0.426 | 0.0/0.426 |

Exact match on every cell. The REAL 16k Mixed budget-16 rows are
EM 0.08 / 0.14 / 0.14 / 0.12 / 0.14 with token accuracy 0.554-0.656.

This also explains erratum **E1** ("SECTION 8, the floor control, is empty"): the floor
rows were written into SECTION 4 instead of SECTION 8. One bug produced both symptoms.

## Consequences

**E2 is false.** "All RULER niah_* and vt are exact_match 0.000 in every cell ... a clean
null" describes the floor control, not the measurement. It is true for `niah_multivalue`
and (almost) for `vt`, and **false for `niah_multikey`**.

**E3 is false.** The triple "8k NIAH multikey EM Dense 0.10 / Mixed 0.27 / M2D20 0.28"
was labelled fabricated because grep found no match. It found no match because the 8k
`niah_multikey` rows **were never compiled into the digest at all** (grep for
`^8k  niah_multikey` in PAPER_CONTEXT.txt returns nothing). The real values are
**Dense 0.100 / Mixed 0.268 / M2D20 0.280** at 8k, budget 32. The triple is REAL.
(The separate "multivalue 0.503 / 0.76" claim remains unsupported — multivalue is a
genuine null.)

**The token-accuracy argument is also corrupted.** "Raw token accuracy 0.35-0.46 sits at
or below the 0.41-0.48 format floor" compared the floor against itself. Real token
accuracy is far above floor: 8k budget 32 Mixed is **0.842 against a 0.429 floor**.

## The corrected result: niah_multikey is a second retrieval result

Mean over 5 needle depths, n = 50 per depth. Floor = needle-removed control.

| ctx | budget | arm | EM | EM floor | token acc | token floor |
|---|---|---|---:|---:|---:|---:|
| 8k | 8 | Dense | 0.008 | 0.000 | 0.436 | 0.384 |
| 8k | 8 | Mixed | 0.100 | 0.000 | 0.626 | 0.428 |
| 8k | 8 | M2D20 | 0.108 | 0.000 | 0.620 | 0.432 |
| 8k | 16 | Dense | 0.056 | 0.000 | 0.519 | 0.392 |
| 8k | 16 | Mixed | 0.200 | 0.000 | 0.768 | 0.428 |
| 8k | 16 | M2D20 | 0.208 | 0.000 | 0.760 | 0.434 |
| 8k | 32 | Dense | 0.100 | 0.000 | 0.681 | 0.419 |
| 8k | 32 | Mixed | 0.268 | 0.000 | 0.842 | 0.429 |
| 8k | 32 | M2D20 | 0.280 | 0.000 | 0.839 | 0.432 |
| 16k | 16 | Dense | 0.008 | 0.000 | 0.439 | 0.414 |
| 16k | 16 | Mixed | 0.124 | 0.000 | 0.620 | 0.422 |
| 16k | 16 | M2D20 | 0.076 | 0.000 | 0.582 | 0.427 |
| 16k | 32 | Dense | 0.024 | 0.000 | 0.489 | 0.430 |
| 16k | 32 | Mixed | 0.192 | 0.000 | 0.730 | 0.426 |
| 16k | 32 | M2D20 | 0.168 | 0.000 | 0.698 | 0.429 |
| 16k | 64 | Dense | 0.064 | 0.000 | 0.617 | 0.428 |
| 16k | 64 | Mixed | 0.228 | 0.000 | 0.779 | 0.427 |
| 16k | 64 | M2D20 | 0.248 | 0.000 | 0.779 | 0.432 |
| 30k | 30 | Dense | 0.008 | 0.000 | 0.435 | 0.414 |
| 30k | 30 | Mixed | 0.032 | 0.000 | 0.534 | 0.427 |
| 30k | 30 | M2D20 | 0.024 | 0.000 | 0.510 | 0.427 |
| 30k | 60 | Dense | 0.000 | 0.000 | 0.424 | 0.378 |
| 30k | 60 | Mixed | 0.032 | 0.000 | 0.599 | 0.421 |
| 30k | 60 | M2D20 | 0.016 | 0.000 | 0.574 | 0.429 |
| 30k | 120 | Dense | 0.000 | 0.000 | 0.170 | 0.110 |
| 30k | 120 | Mixed | 0.008 | 0.000 | 0.532 | 0.308 |
| 30k | 120 | M2D20 | 0.008 | 0.000 | 0.596 | 0.391 |

### Findings
1. **The floor is 0.000 exact match in all 27 cells.** The metric is valid; any nonzero
   score is genuine retrieval.
2. **Mixed beats Dense in 9 of 9 (context x budget) cells.** Independent of passkey and
   in the same direction.
3. **Exact match rises as the budget loosens at 8k and 16k** (all 3 arms, both contexts),
   but **the trend REVERSES at 30k** in all 3 arms: Dense 0.008/0.000/0.000,
   Mixed 0.032/0.032/0.008, M2D20 0.024/0.016/0.008 at budgets 30/60/120.
   Do NOT claim a monotonic budget trend within every context - the cell table governs.
   (Caught by the GPT agent against an earlier, wrong version of this finding.)
   Across context, retrieval degrades sharply by 30k. At the matched quarter-context
   fraction (8k/32, 16k/64, 30k/120) it falls monotonically for every arm, but at the
   tightest matched fraction (8k/8, 16k/16, 30k/30) Dense is flat (0.008 throughout) and
   Mixed rises 0.100 -> 0.124 before collapsing to 0.032. Describe this as a pronounced
   30k degradation, not a strict monotone law in every cell.
4. **Token accuracy is far above floor for the sparse arms** and only slightly above it
   for Dense - so the arm gap is real retrieval, not format compliance.
5. n = 1 training seed at 3B; descriptive only, no p-value.

### What remains a genuine null
`niah_multivalue`: exact match 0.000 in every real cell at 8k (budgets 8/16/32), floor
0.000. `vt`: 0.000 everywhere except a single cell (M2D20, 8k, budget 8) at 0.008.
Report these two as nulls; do NOT extend the null to `niah_multikey`.

## Required actions in the paper
- Delete the retraction claiming the 0.10/0.27/0.28 triple is fabricated. It is real.
  Replace it with a retraction of **E2/E3 themselves**, explaining the floor/real mix-up.
- Stop asserting "all niah_*/vt are a uniform 0.000 null". Scope the null to multivalue
  and vt.
- Remove the claim that raw token accuracy sits at or below the format floor.
- Add niah_multikey as a second, independent retrieval result corroborating passkey.
- `fig6_ruler_floor` and `fig6b_ruler_context` already read the real and floor TSVs
  separately and plot this correctly. They need no change; fig6 is what exposed the error.
