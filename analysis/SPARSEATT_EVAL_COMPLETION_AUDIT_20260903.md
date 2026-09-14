# SparseAtt evaluation-completion audit

**Snapshot:** 2026-09-03 (America/Toronto)  
**Repository audited:** `/mloscratch/homes/navasard/sparse/SparseAtt`  
**Hard constraint:** after the 1.2B Dense seed-72 endpoint is produced, **no more training is permitted**. Everything below is evaluation-only. Seed 73 and any absent Fixed/Resampled/3B checkpoints are therefore not future requirements.

## Executive result

The result tree is not yet a uniform matrix. The main reason is that two deployment protocols have been mixed in previous summaries:

- `moba_eval.py` / `deploy_topk`: content-selected block top-k (the protocol underlying the principal 365M and scale PPL tables and the locked P3 retrieval suite).
- `sparse_eval.py`, `passkey_eval.py`, or `ruler_eval.py` with `mask_mode=resampled`: random resampled deployment masks (the recent P4 suite).

These are scientifically different interventions and must not be substituted for one another. A completed random-mask cell does not fill a missing top-k cell.

For the claim-bearing Dense/Mixed cohorts, the proposed common core has **380 evaluation jobs**. At this snapshot, **297 are complete, 4 are running/partial, and 79 are genuinely missing and unscheduled**. The 79 missing jobs are all evaluations; no further training is needed beyond finishing Dense seed 72.

| Common-core family | Expected | Complete | Running/partial | Genuinely missing |
|---|---:|---:|---:|---:|
| Content-selected top-k PPL: 4 lengths x 3 corpora | 240 | 183 | 0 | 57 |
| Locked calibrated P3 retrieval: 3 configurations | 60 | 54 | 0 | 6 |
| Random-mask 24k retrieval: 4 tasks | 80 | 60 | 4 | 16 |
| **Total** | **380** | **297** | **4** | **79** |

The four running jobs are the 3B Mixed 24k random-mask retrieval tasks. They are partial, not complete: each currently has 25/30 unique `(deployment, depth)` cells and is missing the tightest deployment (`k=12`). Their append-resume files also contain duplicated Dense and `k=192` rows; deduplicate by `(checkpoint, task, deployment, depth)` before aggregation.

## Canonical checkpoint cohorts

### Claim-bearing Dense/Mixed cohort

- **365M:** paired seeds 42--47, Dense and Mixed, checkpoint 44,000 (12 checkpoints).
- **1.2B:** paired seeds 70--72, Dense and Mixed (6 checkpoints). Dense/Mixed 70 and 71 exist; Mixed 72 exists at checkpoint 50,462; Dense 72 is currently training and all of its evaluations are gated on its final endpoint.
- **3B:** one Dense and one Mixed endpoint at checkpoint 100,000 (2 checkpoints; directional, not a multiseed tier).

The checked-in `analysis/PAPER_CHECKPOINT_INVENTORY.tsv` is stale: it omits Dense 70, Mixed 71, and both seed-72 entries and still describes Mixed 70 as merely checkpoint 48,962. Do not use it alone to construct the next queue.

### Mechanistic/control cohort

- **365M Static and Resampled:** seeds 42--47, checkpoint 44,000. Their intended P1 top-k PPL matrix (8k/12k/16k/24k x three corpora) and locked P3 retrieval matrix are complete.
- **365M dropout p=.28 and scalar-RoPE controls:** seeds 42--46. Their intended matched top-k PPL matrices (8k/12k/16k/24k x three corpora) are complete. No seed 47 control checkpoint exists; creating one would violate the no-more-training rule and is not required.
- **Legacy 1.2B Dense/Mixed/Fixed/Resampled/MoBA:** useful descriptive controls, but they are not a current seed-matched factorial. Do not combine them with seeds 70--72 as replications.
- **3B M->D20:** useful directional ablation. The 3B Resampled run stops around step 19,250 and has no admissible final endpoint; it cannot become a paper endpoint without more training, so exclude it.

## Exact common-core work left

### 365M

Content-selected top-k PPL at 8k/16k/24k/30k and locked P3 retrieval are complete for Dense/Mixed seeds 42--47.

The only common-core gap is the 24k random-mask four-task battery for seed 42:

| Seed | Arm | Context | Selector/mask | Missing tasks | Jobs |
|---:|---|---:|---|---|---:|
| 42 | Dense | 24,576 | random, resampled; deploy `dense,192,96,48,24,12` | passkey, NIAH multi-key, NIAH multi-value, variable tracking | 4 |
| 42 | Mixed | 24,576 | same | same four tasks | 4 |

Seeds 43--47 are complete for this battery. (The seed-43 files in `P4_MATCHED_GAPS_20260901` omit the seed in their filenames but the launcher hard-codes the seed-43 checkpoints.)

### 1.2B

| Seed | Arm | Content-selected top-k PPL still missing | Locked P3 retrieval still missing | 24k random-mask retrieval still missing | Jobs |
|---:|---|---|---|---|---:|
| 70 | Dense | 8k, 16k, 30k x FineWeb/PG19/arXiv | none | none | 9 |
| 70 | Mixed | 8k, 16k, 30k x FineWeb/PG19/arXiv | none | none | 9 |
| 71 | Dense | 8k, 16k, 30k x FineWeb/PG19/arXiv | none | none | 9 |
| 71 | Mixed | 8k, 16k x FineWeb/PG19/arXiv | none | none | 6 |
| 72 | Mixed | 8k, 16k, 24k, 30k x FineWeb/PG19/arXiv | one-key 8k r1; two-key 8k r1; one-key 16k r3 | passkey, NIAH multi-key, NIAH multi-value, variable tracking at 24k | 19 |
| 72 | Dense | same 12 PPL jobs, gated on final endpoint | same three locked tasks, gated | same four 24k tasks, gated | 19 |
| **Total** | | | | | **71** |

Seeds 70 and 71 already have random-mask PPL files at 16k/30k in P4, and 8k random/fixed-mask files in their battery folders. Those do **not** fill the missing content-selected top-k PPL cells above. The only current-seed top-k PPL rows are 24k for all four seed-70/71 checkpoints plus 30k for Mixed 71.

The seed-70 24k random retrieval battery has 30 unique cells per task and is scientifically complete. One Mixed multi-value evaluator is nevertheless rerunning because a stale `.inprogress` marker survived; preserve one canonical row per key and remove/ignore duplicates during aggregation.

### 3B

- Content-selected top-k PPL is complete for Dense and Mixed at 8k, 16k, 24k, and 30k on FineWeb/PG19/arXiv.
- The three locked P3 retrieval configurations are complete for Dense and Mixed.
- Dense 24k random-mask retrieval is complete.
- Mixed 24k random-mask retrieval is **running/partial** for passkey, NIAH multi-key, NIAH multi-value, and variable tracking. Each file currently has 25/30 unique cells and lacks `k=12`.

## Broader batteries: required only if the corresponding broad claim is retained

### LongBench preservation claim

Freeze the seven-task suite already used by the legacy 1.2B campaign: 2WikiMQA, HotpotQA, MultiFieldQA-en, MuSiQue, NarrativeQA, PassageRetrieval-en, and Qasper.

| Model/cohort | Complete | Missing evaluations |
|---|---|---|
| 365M Dense/Mixed seeds 42--46 | all seven per checkpoint | none |
| 365M Dense/Mixed seed 47 | none | 2 checkpoints x 7 tasks = **14** |
| Current 1.2B Dense/Mixed seeds 70--72 | none | 6 checkpoints x 7 tasks = **42** (Dense 72 gated) |
| 3B Dense/Mixed | four tasks per checkpoint | HotpotQA, MuSiQue, PassageRetrieval-en on both arms = **6** |

Total to make this claim seed- and scale-complete: **62 evaluation jobs**. Until then, phrase LongBench as a legacy 1.2B representative-pair result, not a result over the current replicated cohort.

### Ordinary downstream-capability claim

The union of existing comparable harness settings is: ARC-Challenge 0-shot and 25-shot; MMLU 0-shot and 5-shot; HellaSwag 0-shot and 10-shot; WikiText 0-shot; GSM8K 5-shot.

- 365M seeds 42--46 Dense/Mixed have all except GSM8K: **10 missing** checkpoint-task jobs.
- 365M seed 47 Dense/Mixed has none of the union: **16 missing**.
- Current 1.2B seeds 70--72 Dense/Mixed have none: **48 missing** (Dense 72 gated).
- 3B Dense/Mixed lacks HellaSwag 0/10 and WikiText: **6 missing**.

Total for a literal all-seed/all-scale union: **80 jobs**. This is not needed to claim “no obvious regression” from a representative 3B pair; it is needed only to claim replicated ordinary-capability preservation across scales.

### Position, selector-family, and efficiency claims

These do not currently have a single frozen cross-scale protocol, so launching a supposed “missing matrix” now would manufacture a post-hoc target.

- **Position-binned loss:** freeze one diagnostic first (recommended: PG19, top-k deployment, 8k/16k/30k, fixed bins). Current seed-70--72 endpoints and primary 365M endpoints do not have a uniform version. Existing 3B files use 8k on three corpora plus 30k FineWeb, while legacy 1.2B files use PG19 at 8k/16k/30k.
- **Selector transfer:** 3B has the broadest Quest/sliding/H2O/sink-local/MoBA coverage at 8k/16k/30k, but 24k and current 1.2B/365M seed-wide grids are absent. One frozen representative Dense/Mixed pair per size is sufficient; this is not a seed-level estimand.
- **Efficiency:** do not repeat throughput by training seed. Run one uncontended Dense/Mixed pair per size at selected lengths/budgets. Present 3B measurements cover 8k/16k/30k but not 24k; matched 365M and current-1.2B measurements are absent.

### Fixed/Resampled control extensions

The claim-bearing 365M causal control is complete over its frozen P1/P3 protocol. If the paper adds a **30k control-boundary** claim, add Static and Resampled seeds 42--47 x three corpora = **36 top-k PPL jobs**. If it asserts that the four-arm causal ordering also holds on the newer 24k four-task battery, add Static and Resampled seeds 42--47 x four tasks = **48 retrieval jobs**. These are optional claim extensions, not holes in the existing P1 conclusion.

Do not create matched 1.2B or 3B Fixed/Resampled seed cohorts: those checkpoints do not exist and new training is prohibited. Existing legacy checkpoints may be evaluated for appendix curves, but must remain labelled single-run, seed-confounded, descriptive evidence.

## Execution order

1. Let the four running 3B Mixed 24k retrieval jobs finish, then deduplicate their append-resume TSVs and verify all 30 unique cells.
2. Run the **8 missing 365M seed-42 24k retrieval jobs**.
3. Run the **33 missing top-k PPL jobs for 1.2B seeds 70--71**.
4. Evaluate Mixed seed 72: **19 jobs**.
5. When Dense seed 72 reaches its final endpoint, run the identical **19 jobs**.
6. Only then decide whether to spend on the 62 LongBench and/or 80 generic-harness jobs.

No existing queue currently schedules these 79 missing common-core jobs. The active P4 launchers cover only a duplicate seed-70 Mixed multi-value run and the four partial 3B Mixed retrieval jobs.

## Defensible broadened claim after common-core completion

If the current directions survive the missing seed-72 and top-k evaluations, the defensible claim is:

> Mixed structured-mask training improves the long-context quality--attention-budget frontier under both content-selected and random structured deployment. The advantage is seed-consistent in 365M extension PPL, emerges strongly for calibrated single-key retrieval at 1.2B/3B, is approximately neutral on harder multi-key retrieval, and does not establish universal downstream improvement.

The current evidence supports the 365M multiseed PPL result and directional 1.2B/3B retrieval broadening. It does **not** yet support saying that all 1.2B seeds were run through the same top-k PPL suite, that seed 72 replicates retrieval, or that LongBench/general capability preservation is multiseed across sizes.

## Source-of-truth paths used

- `analysis/PAPER_CHECKPOINT_INVENTORY.{md,tsv}` (useful but stale)
- `analysis/missing_evals_matrix_20260901.md`
- `analysis/P3_SYNTH_EVAL_SCHEDULE_20260827.md`
- `analysis/PAPER_CLAIMS_UPDATE_20260831.md`
- `analysis/VENUE_AND_BROADENING_STRATEGY_20260821.md`
- `analysis/EVAL_RESULTS_GUIDE.md`
- `eval/results/MATCHED365M_STANDALONE_20260818`
- `eval/results/MATCHED365M_SEED47_20260820`
- `eval/results/P1_CONTROL_MATCHED_20260822`
- `eval/results/P3_SYNTH_LOCKED_20260827`
- `eval/results/P3_SCALE1P2B_LOCKED_20260827`
- `eval/results/P3_SCALE3B_LOCKED_20260827`
- `eval/results/SCALE_MATCHED_24K30K_20260831`
- `eval/results/P4_MATCHED_GAPS_20260901`
- `eval/results/P4_EXTRA_SEEDS_20260901`
- `eval/results/SEED70_MIXED_48962_BATTERY`
- `eval/results/SEED71_DENSE_50462_QUICK`
- `eval/results/SEED71_MIXED_50462_BATTERY`
- `eval/results/MULTISEED_365M_DOWNSTREAM_20260725`
- `eval/results/L1_2B_DOWNSTREAM`
- `eval/results/SCALE3B_20260802`
