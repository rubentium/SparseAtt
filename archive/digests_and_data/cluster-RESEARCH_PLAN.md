# SparseAtt — Research Directions & Publication Plan

> Stochastic block-sparse attention for **decoder-only / next-token-prediction**
> LMs (Qwen3-0.6B). Seq len 8192, block size 128 → **64 blocks**. Sparsity is
> controlled by `sparse_num_random_blocks` (see `docs/SPARSE_SAMPLING_ALGORITHM.md`).

This document captures the strategic framing, the chosen pivot, and the concrete
experiment plan for turning the current results into a major-venue submission.

---

## 1. Where we are

### Current results (PPL, 8192 train length)

| Model | Dense eval | Sparse eval @40k | Continued @42k (40k/20k/10k anneal) |
|---|---|---|---|
| Dense baseline | 12.31 | **14.93** | 12.29 |
| Sparse 50% (resampled) | 12.48 | **12.65** | 12.34 / 12.25 / **12.21** |
| Sparse 50% (fixed) | 12.58 | **14.03** | 12.50 |

### Throughput (steps/s)

| Type | steps/s | vs vanilla | vs flash |
|---|---|---|---|
| Vanilla (dense, explicit mask) | 0.19 | — | — |
| Flash (is_causal) | 0.24 | +26% | — |
| 50% sparse | 0.32 | +68% | **+33%** |
| 64% sparse | 0.33 | +74% | **+38%** |

### Downstream (Table 1)
MMLU / HellaSwag / ARC-easy / ARC-challenge / PIQA, **all dense eval**, all at
parity vs the dense baseline (only MMLU 5-shot shows a small significant
regression). These are short (~200-token) sequences = **~2 blocks**, so the
attention is effectively dense regardless of training — this table is a
*no-dense-deploy-regression sanity check*, **not** evidence for any sparse-deploy
claim.

---

## 2. The strategic problem (why the original framing is DOA at a main track)

The **original thesis** was *sparse-train → dense-deploy, no quality loss*
(Table 1, dense eval). It dies at a main track because:

- If you deploy **dense**, the fixed BigBird-like mask **also recovers**
  (12.50 continued / 12.58 dense-eval ≈ dense 12.31). So in the dense-deploy
  regime, resampling buys only ~2% over fixed → a reviewer says *"the resampling
  is unnecessary, just train fixed-sparse and eval dense."*
- Framed as "faster model at parity," it reads as **BigBird + annealing** — a
  one-sentence reject. (NB: we are a **decoder/NTP** model, so BigBird/Longformer,
  which are encoders/MLM, are already weak comparisons; the nearest real prior art
  is **Child et al. 2019 Sparse Transformers**, **GPT-3 sparse layers**,
  **Native Sparse Attention (DeepSeek 2025)**, and the inference-time KV-sparsity
  line: **StreamingLLM, H2O, Quest, MInference**.)

---

## 3. The pivot that rescues it: **deploy-sparsity elasticity**

Treat the dense-eval table and the sparse-eval PPL ladder not as two results but
as the **two endpoints of one deploy-sparsity axis**. Only resampling wins at
*both* ends:

| Deploy regime | Dense model | Fixed sparse | **Resampled (ours)** |
|---|---|---|---|
| Dense end (eval @0% sparsity) | 12.31 (gold) | 12.50 | **12.21–12.29 (matches gold)** |
| Sparse end (eval @50%, 8k) | 14.93 (**+21%**, collapses) | 14.03 (+14%) | **12.65 (+3%, holds)** |

- **Dense model:** great dense, catastrophic sparse. Not elastic.
- **Fixed sparse:** okay dense, bad sparse. Not elastic.
- **Resampled:** matches gold at the dense end **and** holds at the sparse end —
  the *only* elastic point.

**Thesis:** *Resampling the block-sparse attention mask every training step
produces a single decoder LM that is **deploy-sparsity-elastic** — Pareto-dominant
across the whole sparsity spectrum — whereas dense and fixed-mask models are each
good at only one end.* In a decoder this maps directly onto **elastic KV-cache /
context-sparsity budgets**, the dominant cost of long-context autoregressive
inference.

This thesis is one BigBird/Child/dense cannot absorb, and it **reuses the data we
already have** as the two endpoints.

### The knife-edge (must hold or we are DOA again)
The whole argument rests on **"you must deploy sparse."** If a reviewer can say
*"just deploy dense — it's only ~2% and simpler,"* the gap collapses. So:
1. The **efficiency case must be non-optional** — show dense is too slow / does
   not fit at the target context (long-context + KV-cache memory numbers).
2. **3% PPL is a real loss, not "free"** (FlashAttention won by being *exact*).
   So the **resampling necessity + mechanism** must carry the main-track bar, not
   the 3% itself.

---

## 4. Direction menu (overlap & cost)

| Dir | Claim | BigBird overlap | New compute | Role |
|---|---|---|---|---|
| **A. Mechanism** | resampling = regularizer (implicit ensembling over masks) → better optimum than fixed, matches dense | **Low** | ~0 (probe only) | **Spine** |
| **D. Elastic deploy** | one model, any deploy sparsity / KV budget; Pareto-dominant | **Low** | inference sweeps + ≤1 train run | **Payoff** |
| B. Scaling law | characterize fixed-penalty & resampled-matches-dense frontier across size×len×sparsity | Low | High (multi-size) | Stretch |
| C. Long-context | train long cheaply, match dense | **High** ⚠️ | High | Avoid as headline (max collision) |

**Chosen: A (spine) + D (payoff)**, with long-context used only as the *measurement
regime* (not the headline). B is the high-ceiling stretch if compute appears.

---

## 5. Decisive experiments

### E1 — Deploy-sparsity elasticity sweep (**the money figure**)
For each trained model, evaluate at deploy sparsity ∈ {dense/0%, 25%, 50%, 65%, 80%}
at 8k context (vary `sparse_num_random_blocks` at eval time). Models:
- Resampled-50% (have it)
- Fixed-50% (have it)
- Dense baseline (have it)
- Resampled-65% (have it) — answers "only works near training sparsity?"
- **Mixed-sparsity resampled (1 NEW run)** — sparsity level resampled per step;
  the true "train-once, deploy-anywhere" model.

**Pass condition:** resampled curves stay ~flat (near dense gold) while fixed and
dense fall off cliffs at higher deploy sparsity. Inference-only except the one
mixed-sparsity training run.

### E2 — Long-context evidence (sparsity must actually bite)
Short MCQ (~200 tok / 2 blocks) cannot exercise sparsity. Run, at 8k+ context:
- **Long-form / position-binned perplexity** — PG19, proof-pile/arXiv, long code,
  wikitext at full 8k context (ppl vs. position).
- **Long-context tasks** — RULER, LongBench, needle-in-a-haystack, LAMBADA.
Compare resampled vs fixed vs dense-sparsified under matched deploy sparsity.

### E3 — Mechanism probe for A (cheap, no sweep)
Explain *why* resampling reaches the better sparse optimum:
- Loss-landscape sharpness / curvature at the fixed vs resampled optima.
- Mask-ensemble variance (treat resampling as ensembling over masks).
- Why **shorter annealing is better** (12.21 @10k < 12.34 @40k) — a mechanism clue.

### E4 — Mandatory baseline: training-free KV-sparsity
Reviewers will ask *"why train sparse if H2O/StreamingLLM sparsify for free?"*
Answer = training-free degrades quality; resampled is natively robust. **Two
training-free baselines are implemented** in `eval/sparse_eval.py`:
`--deploy-pattern h2o` (token-level Heavy-Hitter Oracle — the *expected* baseline,
content-aware) and `--deploy-pattern streaming` (StreamingLLM sink+local). Show
resampled holding quality at a budget where these fall off. (Our dense-sparsified
14.93 already hints at this.) Quest (query-aware page selection) is **not**
implemented — it needs a runtime selector, not a mask.

### Train-sparsity × deploy-sparsity matrix (priority order)
1. Resampled-50% across deploy grid + fixed-50% + dense (existing ckpts).
2. Add resampled-65% across deploy grid (existing ckpt).
3. **One new run:** mixed-sparsity resampled, across deploy grid.

---

## 6. 1.2B deploy-elasticity battery — results (2026-07-18)

The full original battery completed for the 8k and native-30k dense, fixed, and
resampled arms: passkey, PPL (FineWeb/PG19/arXiv), RULER, H2O, and StreamingLLM.
The repaired dense RULER runs and matched 8k MoBA passkey baseline also completed.
Results are in `eval/results/L1_2B_BATTERY/`.

### Passkey retrieval — mean exact match over five needle depths

| arm | dense/full | ~50% | ~25% | ~13% | lowest tested |
|---|---:|---:|---:|---:|---:|
| 8k dense | 0.028 | 0.060 | 0.000 | 0.016 | 0.030 |
| 8k fixed-50%* | 0.850 | **0.680** | 0.324 | 0.072 | 0.000 |
| **8k resampled-50%** | **0.952** | 0.630 | **0.414** | **0.242** | **0.144** |
| 8k resampled-65% | 0.712 | 0.466 | 0.212 | 0.048 | 0.036 |
| matched 8k MoBA | 0.368 | 0.224 | 0.042 | 0.000 | 0.000 |
| 30k dense | **0.980** | 0.366 | 0.058 | 0.004 | 0.000 |
| 30k fixed* | 0.556 | 0.362 | 0.174 | 0.052 | 0.020 |
| **30k resampled** | 0.876 | **0.640** | **0.314** | **0.092** | **0.024** |

`*` The fixed passkey rows are **fixed-trained → resampled-mask deploy**. They
measure OOD selector robustness, not native fixed-mask quality. The native fixed
controls were queued but lost when the A100 pod disappeared.

**Read:** resampled training is the clear aggressive-sparsity retrieval winner.
At the matched ~50% point, 30k resampled reaches 0.640 versus 0.366 dense and
0.362 fixed-OOD. The matched MoBA retrieval baseline is also substantially below
resampled (0.224 versus 0.630 at ~50%).

### PG19 perplexity — resampled deploy masks

| arm | dense | ~50% | ~25% | ~13% | lowest tested |
|---|---:|---:|---:|---:|---:|
| 8k dense | **31.01** | 35.39 | 42.17 | 51.42 | 60.95 |
| 8k fixed-50% | 31.88 | 32.54 | 35.46 | 41.12 | 49.08 |
| 8k resampled-50% | 31.78 | **32.27** | 34.20 | 37.70 | 42.46 |
| **8k resampled-65%** | 32.77 | 32.55 | **33.81** | **36.43** | **40.28** |
| 30k dense | **16.90** | 19.22 | 22.71 | 27.26 | 32.98 |
| 30k fixed | 17.33 | 17.34 | 18.57 | 20.95 | 24.66 |
| **30k resampled** | 17.27 | **17.27** | **18.32** | **20.17** | **22.84** |

FineWeb shows the same elasticity ordering: at the lowest 8k budget, PPL is
22.97 dense, 19.45 fixed, 17.19 resampled-50%, and **16.04 resampled-65%**.
Resampled-65% pays a small dense-end cost but gives the flattest deploy curve.

### RULER and training-free KV baselines

- **RULER multikey supports the same trend.** At 8k/~50%, exact match is 0.270
  resampled-50%, 0.222 resampled-65%, 0.170 fixed, and 0.004 dense.
- **RULER multivalue is zero for every arm and deploy point.** Do not use it as
  evidence until the task/scoring path is audited.
- VT is mixed rather than uniformly favorable; long-task evidence is therefore
  promising but not yet broad enough to carry the paper alone.
- H2O and StreamingLLM completed, but the current runs differ in attention
  budget semantics and sometimes evaluation length. They are useful baselines,
  but require a matched-compute/matched-context table before claiming a win.

### Honest assessment

**This is good evidence for Direction D, but not yet a submission-complete
story.** The central elasticity result landed: dense is best at its native end,
then collapses under random sparse deploy; resampled models degrade much more
gracefully and dominate retrieval/PPL at aggressive sparsity. The result holds
at both 8k and native 30k, and matched MoBA is weak on passkey retrieval.

The remaining paper risks are:

1. **Mixed-sparsity eval is missing.** Training completed at checkpoint 50462,
   but its battery did not start before the A100 pod was removed. This is the
   planned "one artifact, any budget" centerpiece and remains highest priority.
2. **Native fixed passkey controls are missing.** Keep fixed→resampled results
   clearly labeled OOD until fixed→fixed is rerun.
3. **Mechanism E3 is still absent.** Without a mechanism, reviewers can reduce
   the result to a useful empirical recipe.
4. **Training-free baseline matching needs tightening.** Re-run H2O/StreamingLLM
   at matched context, realized density/FLOPs, and datasets.
5. **Task breadth is uneven.** Passkey and multikey are strong; multivalue is
   floored and VT is mixed. Add/audit LongBench or another long-context suite.
6. **Native 30k MoBA is in progress** (step ~10.4k/37,465 on 2026-07-18). Its
   completion will provide the apples-to-apples learned-routing baseline.
7. **4B scaling is paused** at checkpoint 13,000 after its pod was removed.

**Venue read:** currently a strong empirical result and credible TMLR/workshop
paper. It becomes a realistic main-track attempt if mixed-sparsity reproduces
the curve, native 30k MoBA does not erase the advantage, efficiency is matched
carefully, and at least one mechanism probe explains the effect.

### Evaluation coverage matrix (2026-07-26)

The detailed artifact-verified matrix is maintained at
`eval/results/evaluation-coverage-matrix-20260725.md`. It separates every
selector and metric into its own row and excludes the archived invalid Dense
suite.

| Artifact suite | Complete |
|---|---:|
| Main-track selector/position/efficiency/RULER/LongBench | 175/175 |
| Native-30k five-selector PPL/RULER/passkey | 120/120 |
| Five-seed 365M held-out selectors | 108/108 |
| Five-seed 365M downstream | 70/70 |
| 1.2B Fixed/Resampled held-out controls | 54/54 |
| MoBA held-out controls | 51/51 |
| Five-seed Quest/sliding PPL | 48/48 |
| Corrected Dense checkpoint-50,462 held-out rerun | 27/27 |
| Corrected Resampled checkpoint-50,462 held-out rerun | 27/27 |
| 1.2B position diagnostics | 27/27 |
| Native-30k 30k→60k context-extension smoke | active; Resampled running, MoBA queued |
| Native-30k 90k context-extension smoke | 36/90; 54 queued |
| Missing 365M content-top-k row combinations | 0/15 scheduled after context extension |
| Broad four-corpus H2O/sink-local PPL | 312/312 |
| Dense/Resampled checkpoint-50,462 endpoint refresh | 42/77 stalled; 35 remaining |
| Provenance ledger — valid job/checkpoint rows | 1,598/1,598 verified |
| Provenance ledger — checkpoints mapped to W&B run IDs | 81/81; 71 readable indexed configs |

The broad grid completed all 312 jobs with no unresolved failures, and the
native-30k Fixed/Resampled/MoBA context-extension handoff is now active. The
corrected 77-job Dense/Resampled endpoint refresh completed 42 jobs before H100
preemption; 35 remain stalled while the replacement six-H100 pod runs 3B Dense.
Fixed is excluded until its exact three-rank continuation reaches step 50,462,
after which its endpoint and broad-OOD rows must be refreshed separately. The completed
native-30k `dense_mode=true` checkpoint is a valid full-SDPA baseline. The
corrected Dense/Resampled held-out reruns covered only dense, H2O, and
sink-local selectors—not Quest or sliding. Fixed/Resampled/MoBA add 162
context-extension controls queued behind the broad A100 grid. The generated
evaluation provenance ledger found zero mismatches or unresolved mappings
across all non-invalid manifest rows; 175 archived invalid-Dense rows remain
explicitly excluded.

This is a **targeted paper matrix**, not a plan to cross every diagnostic with
every checkpoint. The core comparison that should be filled is PPL + RULER +
passkey + held-out selectors for Dense/Mixed at 365M, 1.2B, and eventually 3B.
LongBench, downstream, position diagnostics, and efficiency need not be
duplicated across every Fixed/Resampled/MoBA/native-30k control. The remaining
freeze blockers are the active four-corpus broad grid, the final-checkpoint
endpoint refreshes, and matched 3B results after both 3B runs reach a common
target.

### Interpretation protocol after the held-out result

1. Treat native-30k Dense/Mixed comparisons at the same budgets as decisive
   for separating genuine selector robustness from 8k→30k extrapolation
   regularization.
2. Plot **absolute PPL against retrieval accuracy at matched realized density**.
   Do not collapse quality and retrieval into an arbitrary composite score.
3. Report three regimes separately: in-distribution length, moderate sparsity
   under extrapolation, and aggressive sparsity under extrapolation.
4. Use position-binned loss to test whether sparsity removes harmful distant
   attention while sacrificing long-range retrieval.
5. Report paired bootstrap confidence intervals and paired effect sizes across
   the five 365M seeds; cell win counts are descriptive only.
6. Keep Fixed-trained controls in the central comparison. The scheduled
   follow-ups include 365M Fixed/Resampled controls, matched 1.2B
   Fixed/Resampled H2O/sink-local controls, and native-30k
   Fixed/Resampled controls.
7. Keep MoBA as the matched-selector specialist baseline. Compare its weights
   under H2O/sink-local as well as Quest/sliding before claiming that Mixed is
   the best moderate-density model.

---

## 7. Required infra change
The eval runner currently **exports checkpoints in dense mode only**
(`eval/README.md`). E1/E2/E4 need a **sparse-eval mode**: run a checkpoint with
stochastic/fixed sparse attention at a **configurable deploy `num_random_blocks`**,
on long-context tasks. **Status: implemented** as `eval/sparse_eval.py` (deploy
grid, resampled/fixed mask modes, StreamingLLM + token-level H2O training-free
baselines, realized density reporting); see the expanded eval matrix in
`eval/README.md`. The sparse path requires CUDA (flex-attention/Triton); the H2O
baseline is dense O(T²) and memory-heavy (use a smaller eval-len).

---

## 8. Venue strategy
- **Primary:** attempt a main track (NeurIPS/ICML/ICLR) **only** with A+D fully
  executed (elasticity curve + mechanism + KV-sparsity baseline). Resubmission is
  cheap; the randomness lives at the borderline, so get out of the borderline zone.
- **Floor (guaranteed archival):** **TMLR** — judges *correct + of interest*, not
  novelty/significance; neutralizes the BigBird-novelty worry and rewards our rigor.
- **Natural workshop homes:** ENLSP (NeurIPS), SNN (Sparsity in NNs), ES-FoMo
  (ICML), HAET.

## 9. Honest risk assessment
- A+D on limited compute = **strong-but-borderline** main track, not a sure accept.
- Lives or dies on: (a) sparse-deploy being non-optional, (b) long-context tasks
  holding near the 3% PPL gap, (c) a real mechanism for A, (d) beating a
  training-free KV-sparsity baseline.
- If (a)–(d) don't all land: clean TMLR / efficiency-workshop paper.


---

## ⏸️ PAUSED — 365M work moved off H100 (2026-07-08)

**Why:** The H100 pool is only ~72–80 GPUs and heavily contended; our multi-GPU
requests kept getting preempted. To free H100 quota for the priority **1.2B (+ 4B)**
runs, the 365M ablation and the 365M/30k eval battery were **paused** and will be
moved to the **A100 pool** (372 GPUs; 248× A100-80GB). May resume later — 365M is
not critical right now.

### 365M mask-diversity ablation (8k, block128/nrb31) — PAUSED at step 8000
Resume from these checkpoint folders (force_new_run=false auto-resumes in-place):
- **pool10**  → `checkpoints/l8k365m_pool10/run_20260708_204822/checkpoint-8000`
- **pool100** → `checkpoints/l8k365m_pool100/run_20260708_204822/checkpoint-8000`
- Endpoints already trained to 44k: `l8k365m_fixed_s1` / `l8k365m_fixed_s2` (pool=1),
  `l8k365m_resampled` (pool=10000).
- Configs: `configs/ladder8k/pool10.json`, `configs/ladder8k/pool100.json`
  (2-GPU DDP, `gradient_accumulation_steps=5` → eff-batch 20; target `max_steps=44000`).
- **Relaunch command** (A100 or H100), per run:
  `TORCHDYNAMO_DISABLE=1 HF_HOME=/mloscratch/homes/navasard/hf_cache \
   <conda>/torchrun --nproc_per_node=N --master-port=<port> train.py \
   --config configs/ladder8k/pool10.json`
  (TORCHDYNAMO_DISABLE=1 = eager, avoids the recompile hang on resume.)
- ⚠️ This is the mask-**diversity** (pool-size) ablation, NOT Fable's resampling-
  **frequency** ablation. The frequency version needs a "resample-every-N-steps"
  code change and is OPTIONAL/deferred (run only with spare compute, else drop).

### 365M/30k eval battery — PAUSED
- Orchestrator `eval/run_365m_30k_battery.py` (claim-queue; **skips completed jobs**,
  so it's resumable). **10 job-TSVs already saved** in `eval/results/L365M_30K/`.
- Relaunch on any pod(s): `python3 eval/run_365m_30k_battery.py --gpus 0,1,2 --n 100`
  (multiple pods can run it concurrently — they coordinate via `.claims/`).
- Note: `--batch-size` for retrieval is 2 (safe on H100; verify on A100).

### Priorities (unchanged): 1.2B/30k (dense+resampled) and 4B come first.
1.2B dense paused at `l30k1_2b_dense/run_20260708_065119/checkpoint-4800`;
1.2B resampled at `l30k1_2b_resampled/run_20260708_112209/checkpoint-4200`.


---

## 30k length-extrapolation results (2026-07-12) — see `RESULTS_30k_moba_vs_random.md`

New experiments on the 8k-trained 365M arms (resampled/fixed/moba) evaluated at 30720 (3.75x train length),
content-top-k deploy for all arms (weights loaded into the MoBA forward; pretraining is the only difference):

- **Top-k crossover at 30k:** MoBA wins from full density down to ~12.5%; random (resamp/fixed) overtakes
  **only at <=6.25%**. Crossover moved DEEPER vs 16k (~6.25% vs ~12.5%) -> the "random beats MoBA under
  length-extrapolation" claim is **WEAKER at 30k**, decisive only on arxiv at the sparsest budgets. Scope the
  claim to "wins at each model's own sparsest viable budget," not "beats MoBA."
- **Selection-robustness (ANALYSIS, not a use case):** MoBA weights + a fixed random mask **COLLAPSE**
  (+28-79% PPL), selection penalty ~3-4x the random arms'. Learned routing is selection-BRITTLE like dense;
  random-mask training is selection-ROBUST. Supports the "flexible artifact" clause of Direction D, NOT a
  headline capability (nobody trains MoBA then deploys random).
- **Training speed:** resampled **~15% faster/step** than MoBA (315 vs 370 ms, matched 365M/8k/~50% density) —
  modest, NOT 2x. MoBA overhead = per-forward gating (mean-pool Q/K + nb×nb gate + top-k) + content-dependent
  create_block_mask; random picks from a precomputed pool. Heavy block-sparse kernel is shared.
- **Net framing:** random-mask training is NOT a PPL win over MoBA. Surviving pitch = MoBA-competitive quality
  when deployed with content top-k, at ~15% lower train cost, no router to train, flexible artifact.
