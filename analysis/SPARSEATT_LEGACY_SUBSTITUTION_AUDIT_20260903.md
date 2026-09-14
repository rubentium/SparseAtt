# Legacy-artifact substitution audit for the SparseAtt completion matrix

**Snapshot:** 2026-09-03  
**Parent audit:** `analysis/SPARSEATT_EVAL_COMPLETION_AUDIT_20260903.md`  
**Constraint:** Dense seed 72 is the final permitted training run. This document proposes evaluations only.

## Decision rule

A legacy artifact substitutes for a target only if all of the following agree: checkpoint path (therefore model size, arm and training seed), task construction, context length, deployment operator (`moba_eval` content-selected top-k versus random resampled masks), mask semantics/forced sparse layers, budget and depth grids, example count, and a compatible result schema. A same-size result from another seed is evidence about that seed, not a substitute. A result from the same checkpoint under another deployment operator is a useful control, not a filled cell.

## Corrected totals

The strict re-audit does **not reduce the 79 genuinely missing common-core jobs**. Every plausible legacy candidate fails at least one identity criterion. It does correct two bookkeeping hazards:

1. `P4_MATCHED_GAPS_20260901/niah_multivalue_1p2b_mixed_24576.tsv` already has all 30 unique seed-70 cells. Its current rerun is caused by a stale `.inprogress` marker and must **not** be counted as missing or as useful new replication.
2. The four 3B Mixed 24k TSVs currently contain 35 rows but only 25 unique cells. Ten rows are duplicates from append-resume; these jobs remain partial until the five `k=12` depth rows are present. File row count alone overstates progress.

Thus the common-core accounting remains:

| State | Jobs |
|---|---:|
| Complete, exact protocol | 297 |
| Running/partial (3B Mixed 24k retrieval) | 4 |
| Genuinely missing and unscheduled | 79 |

## Re-audit of every common-core gap

Grouped rows below enumerate the complete Cartesian sets represented by the original 79-job count.

| Target matrix/cell | Candidate legacy artifact(s) | Exact-match status | Is reevaluation scientifically necessary? | Recommended paper labeling |
|---|---|---|---|---|
| 365M seed42 Dense, 24k random-resampled retrieval: passkey, multi-key, multi-value, VT; budgets `dense,192,96,48,24,12`; depths .1/.3/.5/.7/.9; n=100 | `M2D_365M_MULTISEED_20260731/.../365m_dense_seed42/...`: passkey and RULER at 8k/16k under random/Quest/sliding; `FIVESEED_365M_HELDOUT_20260725`: passkey/multi-key at 30k under dense/H2O/sink-local; P3 locked files at 8k/16k | **No substitute.** Same checkpoint appears in some candidates, but context, operator, task set, grids and/or schema differ. No 24k four-task file exists. | **Yes, 4 jobs.** | Until run: “24k random retrieval covers seeds 43--47; seed42 absent.” Do not report six-seed retrieval means. |
| 365M seed42 Mixed, same four 24k random-resampled tasks | Same candidate families for `365m_mixed_seed42`; all are 8k/16k or 30k and/or use a different selector/grid | **No substitute.** | **Yes, 4 jobs.** | Same caveat as Dense seed42. |
| 1.2B seed70 Dense, content-selected top-k PPL at 8k x FineWeb/PG19/arXiv; target budgets `64,31,16,8,4` | Same checkpoint in P4 random PPL at 16k/30k; no exact 8k top-k PPL. Other 1.2B 8k top-k files evaluate legacy checkpoint-46000/50462 models. | **No substitute.** Wrong context/operator or wrong checkpoint. | **Yes, 3 jobs.** | P4 files may be labeled “random-mask robustness”; they do not support top-k selector transfer. |
| 1.2B seed70 Dense, top-k PPL at 16k x three corpora; target content top-k grid `128,64,32,16,8` | `P4_MATCHED_GAPS_20260901/ppl_1p2b_dense_seed70_16384_*` uses the exact checkpoint but `sparse_eval`, random-resampled masks, and `dense,192,96,48,24,12` | **Partial evidence only.** Exact checkpoint/context/corpus, wrong operator and grid/schema. | **Yes, 3 jobs** if top-k transfer is retained. | Keep existing rows as a separately named random-mask control; never merge with top-k curves. |
| 1.2B seed70 Dense, top-k PPL at 30k x three corpora; target `240,120,60,30,15` | Exact-checkpoint P4 random-resampled 30k files use `dense,192,96,48,24,12`; legacy 1.2B top-k 30k files use different checkpoints | **Partial evidence only.** | **Yes, 3 jobs.** | Label current result “random-mask 30k”; do not use as the top-k boundary row. |
| 1.2B seed70 Mixed, top-k PPL at 8k/16k/30k x three corpora | `SEED70_MIXED_48962_BATTERY` has exact-checkpoint random/fixed-mask 8k and partial 30k corpus coverage; P4 has exact-checkpoint random-resampled 16k/30k; legacy top-k files use older Mixed checkpoints | **Partial evidence only.** Exact checkpoint is available, but all candidates mismatch operator; battery 30k also omits FineWeb. | **Yes, 9 jobs.** | Existing files are random-mask/fixed-mask robustness controls, not top-k selector-transfer replication. |
| 1.2B seed71 Dense, top-k PPL at 8k/16k/30k x three corpora | `SEED71_DENSE_50462_QUICK` has exact-checkpoint random/fixed-mask 8k; its intended 30k PPL files are absent/zero-log; P4 has exact-checkpoint random-resampled 16k/30k. Legacy top-k results use other checkpoints. | **Partial evidence only.** Wrong deployment operator/grid; some battery targets never ran. | **Yes, 9 jobs.** | Random-mask evidence may be reported separately; no current seed71 Dense top-k 8k/16k/30k curve exists. |
| 1.2B seed71 Mixed, top-k PPL at 8k/16k x three corpora | `SEED71_MIXED_50462_BATTERY` exact-checkpoint random/fixed-mask 8k; P4 exact-checkpoint random-resampled 16k. `SCALE_MATCHED_24K30K_20260831` supplies exact top-k 24k and 30k, which were already counted complete. | **Partial for 8k/16k only.** 24k/30k are exact and not gaps. | **Yes, 6 jobs.** | Report 24k/30k top-k now; label 8k/16k evidence as random-mask until rerun. |
| 1.2B seed72 Mixed, top-k PPL at 8k/16k/24k/30k x three corpora | No result file anywhere references `/l8k1p2b_mixed_seed72/.../checkpoint-50462`. Seeds70/71 and legacy 1.2B files are protocol examples only. | **No candidate from the target checkpoint.** | **Yes, 12 jobs.** | Seed72 cannot enter any PPL seed aggregate until these run. |
| 1.2B seed72 Mixed, locked P3 one-key 8k r1, two-key 8k r1, one-key 16k r3 | `P3_SCALE1P2B_LOCKED_20260827` contains exact protocol for seeds70/71; calibration files use old legacy checkpoints; no seed72 target file exists. | **No substitute.** Same protocol on another seed is not replication of seed72. | **Yes, 3 jobs.** | Current 1.2B locked result is n=2 pairs (70/71), not n=3. |
| 1.2B seed72 Mixed, 24k random-resampled passkey/multi-key/multi-value/VT | P4 supplies exact protocol for seeds70/71; no seed72 artifact exists. | **No substitute.** | **Yes, 4 jobs.** | Exclude seed72 from the 24k retrieval aggregate until run. |
| 1.2B seed72 Dense, the same 12 top-k PPL + 3 P3 + 4 random-retrieval cells | No result can exist at the final endpoint because training is still running. Dense seeds70/71 are protocol templates only. | **Gated, no substitute.** | **Yes, 19 jobs after the final checkpoint exists.** | State “Dense seed72 evaluation pending”; do not pair an intermediate checkpoint against final Mixed72. |

The grouped rows sum to **79 necessary reevaluations**: 8 at 365M, 33 for 1.2B seeds70/71, 19 for Mixed72, and 19 for Dense72.

## Running cells and legacy candidates

| Target matrix/cell | Candidate legacy artifact(s) | Exact-match status | Is reevaluation scientifically necessary? | Recommended paper labeling |
|---|---|---|---|---|
| 3B Mixed 24k random-resampled passkey | `SCALE3B_20260802/3b_mixed/passkey` has 8k/16k/30k; P3 has top-k retrieval at 8k/16k | Different context and/or deployment operator. Current P4 file is 25/30 unique cells. | Let the current job finish; no fresh full rerun if `k=12` appends successfully. | “In progress”; deduplicate before reporting. |
| 3B Mixed 24k random-resampled multi-key, multi-value, VT | `SCALE3B_20260802/3b_mixed/ruler` has random tasks at 8k/16k/30k, with several floor variants; P3 is top-k and uses calibrated task variants | Different context/task construction/grid. Current P4 files are each 25/30 unique cells. | Let current jobs finish. | “In progress”; do not substitute floor-control or other-length rows. |
| 1.2B seed70 Mixed 24k multi-value rerun | Existing P4 TSV itself has all 30 unique cells | **Exact result already complete; current process is a duplicate rerun.** | **No.** Preserve/deduplicate existing cells. | Count once; stale-marker retry is not an independent replicate. |

## Optional broadening matrices: legacy substitution re-audit

These were not included in the 79 common-core gaps.

| Target matrix/cell | Candidate legacy artifact(s) | Exact-match status | Is reevaluation scientifically necessary? | Recommended paper labeling |
|---|---|---|---|---|
| LongBench seven-task suite, 365M Dense/Mixed seeds42--46 | `M2D_365M_MULTISEED_20260731/.../longbench/365m_{dense,mixed}_seed{42..46}` | **Exact checkpoint/task coverage appears complete** for all seven tasks. Nested directory names are misleading but the training checkpoint identities are the primary seeds. | No. | Valid five-pair 365M LongBench cohort, subject to one final manifest/hash check. |
| LongBench, 365M Dense/Mixed seed47 | Same suite exists only for seeds42--46 | Wrong training seed. | Yes, 14 task jobs **only if** claiming six-seed LongBench preservation. | Otherwise label LongBench as seeds42--46 only. |
| LongBench, current 1.2B Dense/Mixed seeds70--72 | `FINAL_ENDPOINT_REFRESH_1P2B_20260726` and `MAINTRACK_20260722` contain seven-task legacy Dense/Mixed; `MIXED_SEED43_CORE` adds a second legacy Mixed | Wrong checkpoints/training cohort. | Yes, 42 jobs **only for a current three-pair LongBench claim**. | Existing result is “legacy representative 1.2B,” not seeds70--72. |
| LongBench, 3B Dense/Mixed missing HotpotQA, MuSiQue, PassageRetrieval-en | `SCALE3B_20260802` has 2WikiMQA, MultiFieldQA-en, NarrativeQA and Qasper only; legacy 1.2B has missing tasks but wrong size/checkpoint | No substitute. | Yes, 6 jobs if claiming a matched seven-task 3B suite. | Otherwise call it a four-task 3B subset. |
| Generic harness, 365M seeds42--46 | `MULTISEED_365M_DOWNSTREAM_20260725/evals.tsv` exactly covers ARC 0/25, MMLU 0/5, HellaSwag 0/10 and WikiText for all ten checkpoints; no 365M GSM8K artifact was found. | Exact for seven settings; GSM8K missing. | Only 10 GSM8K jobs if adopting the eight-setting cross-scale union. | Existing seven-setting suite is complete and should not be rerun. |
| Generic harness, 365M seed47 | No exact-checkpoint harness result; seed42--46 are wrong seeds. | No substitute. | 16 jobs only for six-seed downstream preservation. | Otherwise label generic suite n=5 pairs. |
| Generic harness, current 1.2B seeds70--72 | `L1_2B_DOWNSTREAM/evals.tsv` covers legacy Dense/Mixed/Fixed/Resampled/MoBA checkpoints, not current seeds70--72. No current-checkpoint harness row found. | No substitute. | 48 jobs only for a replicated current-1.2B capability claim. | Existing evidence is legacy/single-run by arm. |
| Generic harness, 3B Dense/Mixed missing HellaSwag 0/10 and WikiText | `SCALE3B_20260802/.../downstream/evals.tsv` exactly covers ARC 0/25, MMLU 0/5 and GSM8K 5; no exact 3B HellaSwag/WikiText artifact found. | Existing five settings exact; three settings absent. | 6 jobs only for the eight-setting union. | Current paper may accurately call this a five-setting 3B suite. |
| 365M Static/Resampled 30k top-k PPL extension | P1 exact checkpoints have complete 8k/12k/16k/24k top-k PPL; various 30k legacy files evaluate different old Fixed/Resampled checkpoints/protocols. | No exact substitute for P1 seeds42--47 at 30k. | 36 jobs only if making a four-arm 30k boundary claim. | Frozen P1 causal result remains 8k--24k. |
| 365M Static/Resampled 24k four-task random retrieval extension | P3 gives exact checkpoints at calibrated 8k/16k content top-k; old batteries use other contexts/tasks. | No exact 24k random four-task substitute. | 48 jobs only if claiming four-arm retrieval ordering at 24k. | Do not imply P1 controls cover the P4 battery. |
| Position-binned cross-scale matrix | Legacy 1.2B: PG19 at 8k/16k/30k under several selectors; 3B: 8k on three corpora plus 30k FineWeb; 365M fragments use other arms | Protocol is not frozen or common, so no exact target exists to fill. | Do not queue until a target protocol is declared. | Use present position plots as representative diagnostics, not seed-complete evidence. |
| Selector-family cross-scale matrix | 3B has broad Quest/sliding/H2O/sink-local/MoBA coverage at 8k/16k/30k; legacy 1.2B and scattered 365M files use different grids/checkpoints | Partial, nonuniform evidence. | One representative pair per size is sufficient if retained; all-seed repetition is not scientifically required. | “Representative selector-transfer analysis,” with exact size/context scope. |
| Efficiency cross-scale matrix | 3B uncontended files exist at 8k/16k/30k; 24k absent; current 1.2B/primary 365M matched files absent | Partial by length and scale. | Evaluate representative pairs only; seed-wide repetition would be redundant. | Hardware/operator measurement, not training-seed inference. |

## Revised scheduling implication

The next core queue should still contain 79 jobs, but it must be generated from a manifest that encodes `checkpoint`, `evaluator`, `operator`, `context`, `corpus/task`, `budget_grid`, `depth_grid`, and `n`. File existence alone is unsafe. Before launching:

- canonicalize the completed seed70 Mixed multi-value TSV and clear its stale marker;
- allow the four 3B Mixed jobs to finish, then verify 30 unique cells rather than 30 lines;
- never use the P4 random-mask PPL files to skip a content-selected top-k PPL target;
- never count a legacy same-size/different-seed artifact as a current-seed result;
- never compare final Mixed72 to an intermediate Dense72 checkpoint.

This preserves the no-more-training constraint and prevents both wasted reruns and false completion.
