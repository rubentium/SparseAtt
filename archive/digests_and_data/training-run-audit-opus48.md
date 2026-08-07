# Forensic Audit — Sparse-Attention Training Runs (SparseAtt / "stochastic_sparsity")

**Auditor:** independent agent (opus48). **Date of audit:** 2026-07-26 (~05:15–05:35 UTC).
**Scope:** every scientifically relevant 365M / 1.2B / 3B training run at 8k and native‑30k
context across **Dense, Fixed, Resampled, Mixed, MoBA** (plus in‑scope ablations/baselines and
out‑of‑scope 4B for context). This audit was performed with **no coordination with any other
agent** and reads no other agent's audit files. It writes only this file.

---

## 1. Methodology

### 1.1 Evidence access
- **Cluster:** namespace `runai-mlo-navasard`. Entry pod `a100-40gb-train-4-gpu-0-2` (Running, 12h).
  The shared filesystem `/mloscratch` is **not** mounted on the Linux host, so all filesystem
  evidence was read through `kubectl exec` into the pod. Kubeconfig `/mnt/c/Users/t-rubenn/.kube/config`
  (context `rcp-caas-prod`). **No stale `*.lock` file was present** adjacent to the kubeconfig, so
  nothing was removed.
- **Roots examined:** `/mloscratch/homes/navasard/sparse/checkpoints` (124 top-level dirs),
  `.../sparse/SparseAtt` and `.../sparse/SparseAtt-baselines` (code, `configs/`, `wandb/`, `eval/`,
  `RESEARCH_PLAN.md`), `.../sparse/wandb`, `.../sparse/logs`, `.../sparse/train_logs`.
- **Live processes** were enumerated on the entry pod and on sibling training pods
  `a100-train-4-gpu-0-4`, `a100-train-4-gpu-2-0-19`, and (via W&B metadata) `h100-train-6-gpu-2-0-3`.

### 1.2 How training method was *verified* (never trusting directory names)
The decisive discovery is that **the checkpoint `config.json` cannot by itself distinguish Dense
from Fixed‑seed‑0.** Evidence chain:

1. `sparseatt/config.py` defines `Qwen3Config`. It has `attention_type`, `sparse_num_random_blocks`,
   `sparse_mask_pool_size`, `sparse_mask_seed`, `sparse_mixed_nrb_set`, `moba_*` — **but no
   `dense_mode` field.** (`/mloscratch/homes/navasard/sparse/SparseAtt-baselines/sparseatt/config.py`).
2. `train.py` saves the checkpoint config as `json.dump(vars(model_to_save.config), …)`
   (`train.py:843‑844`). Because `dense_mode` is not a model‑config field, **it is never written to
   `config.json`.**
3. `dense_mode` lives only in the **training** config (`train.py:103`), is populated from the launch
   JSON `attention.dense_mode` (`train.py:206`), and at runtime calls `model.enable_dense_mode()` so
   sparse layers "use standard causal SDPA" (`train.py:1012‑1015`). It also *requires*
   `attention_type=='sparse_stochastic'` (`train.py:881‑883`).
4. Therefore a **Dense** run and a **Fixed‑mask‑seed‑0** run produce **byte‑identical**
   `config.json` (`attention_type=sparse_stochastic, pool_size=1, mask_seed=0, cache=null`). The only
   authoritative discriminators are the **launch JSON**, the **W&B/stdout "Running config:" dump**
   (`train.py:934` prints `json.dumps(asdict(config))`, which *does* include `dense_mode`,
   `sparse_mask_seed`, `sparse_mixed_nrb_set`), and the startup line
   `"dense_mode=True: sparse attention layers will use standard causal SDPA."` (`train.py:1015`).

**Verification protocol applied to every run:** (a) parse the checkpoint `config.json`
(`attention_type, nrb, pool_size, mask_seed, mixed_nrb_set, cache_dir, max_seq_length, hidden_size,
num_hidden_layers`); (b) parse **every** "Running config:" block in the run's `train_logs/*.run.log`
(or W&B `output.log`) — every resume segment, not just the last — for `dense_mode`, seeds, pool,
`mixed_nrb_set`, `per_device_batch_size`, `gradient_accumulation_steps`, `max_steps`, `wandb_name`,
`train_path`, `resume_from_checkpoint`; (c) read the launch JSON in `configs/`; (d) cross‑check
world size (`"World size (GPUs): N"` printed per run) and live progress (`Step N/Target`).

### 1.3 Method-decoding key (verified against code + launch configs)
| Verified method | `attention_type` | `dense_mode` | `pool_size` | `mask_seed` | `mixed_nrb_set` | cache_dir |
|---|---|---|---|---|---|---|
| **Dense** (elastic build) | sparse_stochastic | **True** | 1 | 0 | – | null |
| **Dense (pure/native)** | **dense** | False | 1 | (n/a) | – | null |
| **Fixed sN** | sparse_stochastic | False | 1 | **N (1/2)** | – | set |
| **Resampled** | sparse_stochastic | False | **1e4 @8k / 1e3 @30k** | 0 | – | set |
| **Mixed** | sparse_stochastic | False | 1e4/1e3 | **42** | **[63,47,31,21,11] @8k** | set |
| **MoBA** | **moba** | – | – | – | – | – |

Budget `nrb` (random blocks out of seq/128 total): **8k → 64 blocks, nrb=31 (~50%)**;
**native‑30k(30720) → 240 blocks, nrb=120 (~50%)**. Data: **8k → `data/fineweb_large/tokenized`**,
**native‑30k → `data/longctx30k/tokenized`**. Sources cited inline: `configs/ladder8k/*.json`,
`configs/ladder30k/*.json`, `configs/multiseed/*.json`, `configs/ladder8k/{dense,mixed}_3b_60b.json`,
`configs/1p2b_pure_dense_30k_5gpu_seed42.json`.

### 1.4 Checkpoint‑integrity rule
A `checkpoint-N` is "complete" iff it contains `config.json` + `model.pt` (>1 MB) +
`training_state.pt` (+ `rng_state_rank0.pt`, `loader_gen_state_rank0.pt`). "Latest folder" (max N)
was compared to "latest **complete** checkpoint". For **running** jobs the *live* step is ahead of
the last saved checkpoint (`save_steps=1000`), so "last recorded step" (log) ≠ "latest complete
checkpoint" (disk) by design.

---

## 2. Canonical inventory table

Legend — Status: ✅complete · 🟡running · ⏸paused/handoff · ⛔stalled · 🆕just‑launched ·
🗂archived‑lineage. Global batch **GB = per_device_batch × grad_accum × world_size**.
W&B project for all runs = `stochastic_sparsity`. Folder = dir under
`/mloscratch/homes/navasard/sparse/checkpoints/`.

### 2.1 — 365M (hidden=768, 28 layers, 6/2 heads)

| Intended run | Verified method | Ctx | Budget nrb | Pool / mask‑seed | Train seed | Folder / run subdir | W&B id | Target | Last step | Latest complete ckpt | GB (pdbs×gas×ws) | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 365m dense 8k | Dense (dense_mode=T) | 8k | 31 | 1 / 0 | 42 | `l8k365m_dense/run_20260707_034553` | qlqhc3gy | 44000 | 44000 | 44000 | 2×10×1=20 | ✅ |
| 365m dense 8k s43 | Dense | 8k | 31 | 1 / 0 | 43 | `l8k365m_dense_seed43/run_20260722_221755` | q6csmqjn | 44000 | 44000 | 44000 | 20 | ✅ |
| 365m dense 8k s44 | Dense | 8k | 31 | 1 / 0 | 44 | `l8k365m_dense_seed44/run_20260722_223953` | mhsyi4d4 | 44000 | 44000 | 44000 | 20 | ✅ (2 NaN restarts) |
| 365m dense 8k s45 | Dense | 8k | 31 | 1 / 0 | 45 | `l8k365m_dense_seed45/run_20260722_221755` | gy7fi4kh | 44000 | 44000 | 44000 | 20 | ✅ |
| 365m dense 8k s46 | Dense | 8k | 31 | 1 / 0 | 46 | `l8k365m_dense_seed46/run_20260722_223953` | opqy5ri2 | 44000 | 44000 | 44000 | 20 | ✅ (GPU1 NaN restart) |
| 365m fixed s1 8k | Fixed s1 | 8k | 31 | 1 / **1** | 42 | `l8k365m_fixed_s1/run_20260707_034557` | dbtl6d2o | 44000 | 44000 | 44000 | 20 | ✅ |
| 365m fixed s2 8k | Fixed s2 | 8k | 31 | 1 / **2** | 42 | `l8k365m_fixed_s2/run_20260707_034600` | lgjoqt2r | 44000 | 44000 | 44000 | 20 | ✅ |
| 365m resampled 8k | Resampled | 8k | 31 | 1e4 / 0 | 42 | `l8k365m_resampled/run_20260707_034554` | 304r0ilz | 44000 | 44000 | 44000 | 20 | ✅ |
| 365m mixed 8k s42 | Mixed | 8k | 31 (set) | 1e4 / 42 | 42 | `l8k365m_mixed_seed42/run_20260719_234149` | v0lgovij | 44000 | 44000 | 44000 | 20 | ✅ |
| 365m mixed 8k s43 | Mixed | 8k | 31 (set) | 1e4 / 42 | 43 | `l8k365m_mixed_seed43/run_20260719_234149` | dj2axq84 | 44000 | 44000 | 44000 | 20 | ✅ |
| 365m mixed 8k s44 | Mixed | 8k | 31 (set) | 1e4 / 42 | 44 | `l8k365m_mixed_seed44/run_20260722_221755` | byg24lmq | 44000 | 44000 | 44000 | 20 | ✅ |
| 365m mixed 8k s45 | Mixed | 8k | 31 (set) | 1e4 / 42 | 45 | `l8k365m_mixed_seed45/run_20260722_223953` | c7mizugn | 44000 | 44000 | 44000 | 20 | ✅ |
| 365m mixed 8k s46 | Mixed | 8k | 31 (set) | 1e4 / 42 | 46 | `l8k365m_mixed_seed46/run_20260722_223953` | 66pgf2bm | 44000 | 44000 | 44000 | 20 | ✅ |
| 365m moba 8k | MoBA (blk128,topk32) | 8k | – | – | 42 | `l8k365m_moba/run_20260709_041217` (3 subdirs) | s7x9ai0m | 44000 | 44000 | 44000 | 1×5×4=20 | ✅ |
| 365m pool10 8k | Resampled pool=10 (freq abl.) | 8k | 31 | 10 / 0 | 42 | `l8k365m_pool10/run_20260708_204822` | ti3a1x4c | 44000? | 8000 | 8000 | 2×5×2=20 | ⛔ stopped @8k |
| 365m pool100 8k | Resampled pool=100 (freq abl.) | 8k | 31 | 100 / 0 | 42 | `l8k365m_pool100/run_20260708_204822` | 82re6m3i | 44000? | 8000 | 8000 | 20 | ⛔ stopped @8k |
| 365m asentmax 8k | ASEntmax (learned baseline) | 8k | – | – | 42 | `l8k365m_asentmax/run_20260709_035002` (2 subdirs) | omomq98g | 44000 | 3130 | 3000 | 1×5×4=20 | ⛔ abandoned early |
| 365m dense 30k | Dense (dense_mode=T) | 30k | 120 | 1 / 0 | 42 | `l30k365m_dense/run_20260707_035752` | jmi9928p | 11700 | 11700 | 11700 | 1×20×1=20 | ✅ |
| 365m dense 30k s43 | Dense | 30k | 120 | 1 / 0 | 43 | `l30k365m_dense_seed43/run_20260725_075143` | 99abtblf | 11700 | **3000🟡** | 2000 | 20 | 🟡 running |
| 365m dense 30k s44 | Dense | 30k | 120 | 1 / 0 | 44 | `l30k365m_dense_seed44/run_20260725_075209` | 0awnszxf | 11700 | **3000🟡** | 2000 | 20 | 🟡 running |
| 365m fixed s1 30k | Fixed s1 | 30k | 120 | 1 / **1** | 42 | `l30k365m_fixed_s1/run_20260707_035756` | kxni9nyw | 11700 | 11700 | 11700 | 20 | ✅ |
| 365m fixed s2 30k | Fixed s2 | 30k | 120 | 1 / **2** | 42 | `l30k365m_fixed_s2/run_20260707_035759` | m10lf13v | 11700 | 11700 | 11700 | 20 | ✅ |
| 365m resampled 30k | Resampled | 30k | 120 | 1e3 / 0 | 42 | `l30k365m_resampled/run_20260707_035753` | sh1m3lmh | 11700 | 11700 | 11700 | 20 | ✅ |
| 365m mixed 30k s42 | Mixed | 30k | 120 (set) | 1e3 / 42 | 42 | `l30k365m_mixed_seed42/run_20260720_041840` (2 subdirs) | 2nazoyyg | 11700 | 11700 | 11700 | 1×10×2=20 | ✅ |
| 365m mixed 30k s43 | Mixed | 30k | 120 (set) | 1e3 / 42 | 43 | `l30k365m_mixed_seed43/run_20260725_075512` | mlw4y44e | 11700 | **3170🟡** | 3000 | 1×20×1=20 | 🟡 running |
| 365m mixed 30k s44 | Mixed | 30k | 120 (set) | 1e3 / 42 | 44 | `l30k365m_mixed_seed44/run_20260725_075540` | enijv5ts | 11700 | **3180🟡** | 3000 | 20 | 🟡 running |

### 2.2 — 1.2B (hidden=1536, 28 layers)

| Intended run | Verified method | Ctx | Budget nrb | Pool / mask‑seed | Folder / run subdir | W&B id | Target | Last step | Latest complete ckpt | GB | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.2b dense 30k | **Dense via dense_mode=True (NOT native)** | 30k | 120 | 1 / 0 | `l30k1_2b_dense/run_20260708_065119` | cd66e13p | 37465 | 37465 | 37465 | 1×5×4=20 | ✅ **superseded → pure_dense** |
| **1.2b pure dense 30k** | **Dense (native `type:dense`)** | 30k | 120 | 1 / (n/a) | `l30k1_2b_pure_dense/run_20260726_052029` | tsh05ezb | 37465 | **~110🆕** | none | 1×4×5=20 | 🆕 just launched (h100 pod) |
| 1.2b fixed 30k | Fixed s1 | 30k | 120 | 1 / **1** | `l30k1_2b_fixed/run_20260709_000503` | 9blizq3m | 37465 | 37465 | 37465 | 20 | ✅ |
| 1.2b resampled 30k | Resampled | 30k | 120 | 1e3 / 0 | `l30k1_2b_resampled/run_20260708_112209` | hn868f80 | 37465 | 37465 | 37465 | 20 | ✅ |
| 1.2b mixed 30k | Mixed | 30k | 120 (set) | 1e3 / 42 | `l30k1_2b_mixed/run_20260721_055708` | zh84keb9 | 37465 | 37465 (complete!) | 37465 | 4×… | ✅ (log "Training complete!") |
| 1.2b moba 30k | MoBA | 30k | – | – | `l30k1_2b_moba/run_20260718_031723` (2 subdirs) | 4iqmu0n3 | 37465 | 37465 | 37465 | 20 | ✅ |
| **1.2b dense 8k (eval "dense")** | **Dense (native `type:dense`)** | 8k | 31 | (native) | `run_20260523_215035` (legacy) | xj5iv7ks | 50462 | 50462 | 50462 | *unrecorded* | ✅ canonical dense |
| **1.2b fixed 8k (eval "fixed50")** | Fixed (pool=1; dense_mode not in legacy log) | 8k | 31 | 1 / 0(legacy) | `run_20260618_175928` (legacy) | 33yw8345 | – | 47000 | 47000 | *unrecorded* | ✅ (see §5 caveat) |
| **1.2b resampled50 8k (eval)** | Resampled (nrb31) | 8k | 31 | 1e4 / 0 | `run_20260527_053212` (legacy) | mtk6v14i | 50462 | 50462 | 50462 | *unrecorded* | ✅ |
| **1.2b resampled65 8k (eval)** | Resampled (nrb22 ≈ 65% sparse) | 8k | 22 | 1e4 / 0 | `run_20260609_063834` (legacy) | jh4dfz9a | 50462 | 50462 | 50462 | *unrecorded* | ✅ |
| 1.2b mixed 8k | Mixed | 8k | 31 (set) | 1e4 / 0 | `l8k1_2b_mixed/run_20260715_234103` | 5y9ev3xi | 50462 | 50462 | 50462 | 2×10×3=60 | ✅ |
| 1.2b mixed 8k s43 | Mixed | 8k | 31 (set) | 1e4 / 0 | `l8k1_2b_mixed_seed43/run_20260720_185617` (2 subdirs) | nvcv685c | 50462 | 37660 | 37000 | 1×15×4=60 | ⛔ **stalled since Jul‑24 10:56** |
| 1.2b moba 8k | MoBA | 8k | – | – | `l8k1_2b_moba/run_20260709_223237` | kjawc2lo | 44000 | 44000 | 44000 | – | ✅ |
| 1.2b moba 8k MATCHED | MoBA (step‑matched to mixed 50462) | 8k | – | – | `l8k1_2b_moba_matched/run_20260711_083403` (2 subdirs) | np2dm5av | 50462 | 50462 | 50462 | 2×10×3=60 | ✅ |

### 2.3 — 3B (hidden=2304, 36 layers) and out‑of‑scope 4B

| Intended run | Verified method | Ctx | nrb | Pool/seed | Folder / run subdir | W&B id | Target | Last step | Latest complete ckpt | GB | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3b dense 8k 60b | **Dense (dense_mode=T, all 13 resumes)** | 8k | 31 | 1 / 0 | `l8k3b_dense_60b/run_20260720_074219` | 73fgtu2v | 122070 | 62420 | 62250 | 1×15×**{2,4,6}** = 30/60/90 ⚠ | ⏸ paused/handoff (last active Jul‑25 19:28) |
| 3b mixed 8k 60b | Mixed | 8k | 31 (set) | 1e4 / 0 | `l8k3b_mixed_60b/run_20260722_084223` (2 subdirs) | xtox2rka | 122070 | **16070🟡** | 16000 | 1×15×4=60 | 🟡 running (pod `a100-train-4-gpu-0-4`) |
| 4b resampled 8k (OOS) | Resampled | 8k | 31 | 1e4 / 0 | `l8k4b_resampled/run_20260715_232017` | w2xx8aku | 50462 | 11720 | 13000 | 1×15×4=60 | ⏸ paused @13000 (pod removed) |

*(4B is outside the 365M/1.2B/3B scope but included because it shares the ladder and is
referenced in the plan as "paused at 13,000.")*

---

## 3. Detailed evidence by run family

### 3.1 365M — 8k
- **Dense (5 seeds).** Every dense log (`train_logs/dense8k365m_s4{3,4,5,6}.run.log`,
  `logs/l8k365m_dense*.log`) shows `attention_type=sparse_stochastic, dense_mode=True` in **all**
  "Running config:" blocks → genuinely Dense. **But** each checkpoint `config.json` reads
  `sparse_stochastic / pool=1 / seed=0 / cache=null`, i.e. *indistinguishable from Fixed‑seed‑0*
  (see §4.1 hazard). Base seed‑42 completed only via a chain of resume logs
  (`l8k365m_dense_resume{,2,3}.log`, final `44000/44000 COMPLETE`). Seeds 44/46 required NaN
  recovery — archived dirs `l8k365m_dense_seed44_NAN_20260722T222304Z`,
  `…_REPRO_NAN_20260722T222840Z`, `l8k365m_dense_seed46_GPU1_NAN_20260722T223303Z` (each holds a
  checkpoint‑less `run_*` remnant + its own W&B id).
- **Fixed s1/s2.** `mask_seed=1/2`, `cache=mask_cache_8k_fixed_s1/s2` (config.json confirmed).
- **Resampled.** `pool=10000`, `cache=mask_cache_32`. **pool10/pool100** are the mask‑refresh
  frequency ablations (`pool=10/100`); both stopped at step 8000 (intended a full run but truncated).
- **Mixed (5 seeds).** `sparse_mixed_nrb_set` present in both launch config and checkpoint
  `config.json`; `mask_seed=42`, `cache=mask_cache_8k_mixed`. **Mask‑pool seed is 42 for all mixed
  seeds** — only the *training* seed (42–46) varies, so the mask distribution is held fixed across
  the seed sweep (intentional variance isolation).
- **MoBA / ASEntmax.** `attention_type=moba` / `asentmax` in config.json (self‑describing).
  ASEntmax abandoned at ~3000 steps.

### 3.2 365M — native‑30k
- **Dense (s42/s43/s44).** `dense_mode=True` verified in every block including the 3 resume blocks
  of `dense30k365m_s4{3,4}.run.log`. seed42 complete (11700); seed43/44 **running now** at
  step 3000 (`world=1`, pod `a100-train-4-gpu-2-0-19`, configs `multiseed/dense_365m_30k_seed4{3,4}.json`).
- **Fixed s1/s2, Resampled** — seed42, complete at 11700.
- **Mixed (s42/s43/s44).** `mixed_nrb_set` + `mask_seed=42` + `cache=mask_cache_30k_365m_mixed_seed42`.
  seed42 complete; **s43/s44 running now** at step ~3170. Note s43/s44 reuse the **seed‑42 mask
  cache** (`mask_seed=42`), consistent with the "fix the mask pool, vary the training seed" design.
- **Heavy preemption churn.** Each 30k seed‑43/44 dense & mixed dir carries three archived prior
  attempts: `…_INTERRUPTED_STEP40_20260722T225915Z` (died at step 40),
  `…_PREVIOUS_PARTIAL_20260724T070334Z`, `…_INTERRUPTED_PRECKPT_20260724T173852Z`, plus the current
  chain `run_20260724_173912_preempted_20260725_061728 → run_20260725_061751 → run_20260725_0751xx`.
  Each hop is its own W&B run id (lineage fully preserved in `wandb_run_id.txt`).

### 3.3 1.2B — native‑30k (the "pure dense" episode)
- **`l30k1_2b_dense`** was trained **Dense via `dense_mode=True` over `sparse_stochastic`**
  (`l30k1_2b_dense.log`, `l30k1_2b_dense_h200.log`, `resume_dense30k.log` — all 6 blocks
  `dense_mode=True`, reached 37465). Its checkpoint `config.json` is the ambiguous
  `sparse_stochastic/pool1/seed0` form.
- **`l30k1_2b_pure_dense` (NEW, 2026‑07‑26 05:20)** is a **fresh** run (`resume: null`,
  `init_from_scratch`) using **native `attention_type:"dense"`, `dense_mode:false`**
  (`configs/1p2b_pure_dense_30k_5gpu_seed42.json`; `wandb tsh05ezb`; host `h100-train-6-gpu-2-0-3`,
  `world=5`). It is currently at step ~110 (loss 8.1→7.4, i.e. training from scratch).
  **Interpretation:** the team is re‑deriving the 1.2B‑30k dense baseline as *self‑describing*
  native dense, superseding the `dense_mode` build. This is the single strongest signal that the
  `dense_mode`‑based dense checkpoints were considered risky to rely on for the final result
  (see §4.1). The old `l30k1_2b_dense` remains on disk and should be treated as **superseded**.
- Fixed/Resampled/Mixed/MoBA 30k @1.2B all complete at **37465** (Mixed log explicitly prints
  "Training complete!").

### 3.4 1.2B — 8k (legacy `run_*` dirs feed the eval battery)
The 1.2B‑8k D/F/R arms have **no `l…` named dir**; they are legacy timestamped dirs and are the
checkpoints wired into every 1.2B eval registry:
- **Dense** = `run_20260523_215035` — checkpoint `config.json` `attention_type:"dense"` (native,
  unambiguous), reached 50462.
- **Fixed50** = `run_20260618_175928` — `sparse_stochastic/pool=1` (fixed mask), reached 47000.
- **Resampled50** = `run_20260527_053212` (pool 1e4, nrb31, 50462); **Resampled65** =
  `run_20260609_063834` (pool 1e4, **nrb22**, 50462).
- **Mixed** = `l8k1_2b_mixed` (50462, GB=60); **MoBA‑matched** = `l8k1_2b_moba_matched` (50462).
- `l8k1_2b_mixed_seed43` is a **second‑seed replication that stalled at 37660/50462** (log not
  updated since 2026‑07‑24 10:56; lock stale) — incomplete.

### 3.5 3B — 8k (migration/handoff complexity)
- **Dense (`l8k3b_dense_60b`, `73fgtu2v`).** `dense_mode=True` across **all 13 resume blocks**
  (`dense8k3b_60b.run.log`) → no dense contamination. **However the world size varies across
  segments: `{2, 4, 6}`** → effective **global batch changed (30 / 60 / 90) mid‑run** — a real
  compute/optimization confound. Deliberate pause/handoff episodes recorded:
  `dense8k3b_pause_34250.log` ("checkpoint complete; stopping torchrun; sent TERM"),
  `dense8k3b_pause_57500.log`, `dense8k3b_handoff.log` ("dense launched 2026‑07‑25T19:02:01Z").
  Currently **idle at 62250/122070** (~51%); last log step 62420, no live process on any pod.
- **Mixed (`l8k3b_mixed_60b`, `xtox2rka`).** Running now on pod `a100-train-4-gpu-0-4`
  (`torchrun --nproc_per_node=4 train.py --config configs/ladder8k/mixed_3b_60b.json`), step
  **16070/122070**, 17 s/step, GB=60.

---

## 4. Mismatches, mislabels, and integrity findings

### 4.1 ⚠ HIGH — "Dense" checkpoints are indistinguishable from Fixed‑seed‑0 at the config level
Every elastic‑build **Dense** run (365M 8k all seeds, 365M 30k all seeds, 1.2B‑30k `l30k1_2b_dense`,
3B‑8k dense) stores `config.json = {attention_type:sparse_stochastic, sparse_mask_pool_size:1,
sparse_mask_seed:0, sparse_mask_cache_dir:null}` — **the exact signature of a Fixed‑mask‑seed‑0
run.** Their dense nature exists *only* as `dense_mode:true` in the launch JSON / training logs
(`train.py:843‑844` omits `dense_mode`; `train.py:1012‑1015` applies it at runtime). 
- **Verified outcome:** all such runs *did* train dense (dense_mode=True confirmed in **every**
  resume block — no `dense_mode:false` episode found anywhere in the dense family).
- **Live hazard:** any resume/eval that loads these checkpoints **from `config.json` alone** and does
  not re‑pass `dense_mode:true` (e.g. on resume, `attention_overrides` at `train.py:~955‑985` does
  *not* carry `dense_mode`; it is applied separately) will **silently run the model as Fixed‑seed‑0
  sparse.** This is almost certainly *why* the team launched `l30k1_2b_pure_dense` with native
  `type:"dense"`. Directly matches the flagged concerns *"native‑30k dense directories may be
  fixed‑mask seed 0"* and *"some historical 365M Dense labels may be fixed."* The concern is
  **real at the artifact level** even though **training was correct**.

### 4.2 ⚠ HIGH — 1.2B eval compares Dense/Fixed/Resampled @46000 vs Mixed/MoBA @50462 (budget mismatch)
Confirmed in the eval registries (all under `SparseAtt/eval/`):
- `run_1p2b_battery.py:35‑38`, `run_maintrack_evals.py:44‑50`, `run_downstream_1p2b.py:27‑34`,
  `run_remaining_a100_evals.py:33‑39`, `run_remaining_selector_evals.py:103‑107`,
  `position_arms_1p2b()`, `control_arms_1p2b()` all pin **dense/fixed/resampled →
  `…/checkpoint-46000`** while **mixed → `l8k1_2b_mixed/…/checkpoint-50462`** and
  **moba_matched → `l8k1_2b_moba_matched/…/checkpoint-50462`**.
- This is a **~4,462‑step (~9.7%) training‑budget mismatch** favoring Mixed/MoBA — exactly the
  flagged *"46000 Dense vs 50462 Mixed"* issue.
- **Partial correction in progress:** `run_remaining_selector_evals.py:383‑386` defines suite
  **`1p2b-dense-final`** which pins `1p2b_dense → run_20260523_215035/checkpoint-**50462**`, and this
  is the suite **executing right now** on the entry pod (`selector_eval.py … --checkpoint
  …/run_20260523_215035/checkpoint-50462 --label 1p2b_dense`, PIDs 201635/202103/202526). So the
  Dense arm is being re‑evaluated step‑matched to Mixed, but **fixed/resampled arms are still pinned
  at 46000** in the un‑patched registries. RESEARCH_PLAN §"Interpretation protocol" line 284 confirms
  the intent: *"Treat native‑30k Dense/Mixed comparisons at the same budgets as decisive."*

### 4.3 ⚠ MEDIUM — 3B‑mixed has a **stale resume pin** (rollback risk)
`configs/ladder8k/mixed_3b_60b.json` hard‑pins
`resume_from_checkpoint = …/l8k3b_mixed_60b/run_20260722_084223/checkpoint-**13500**`, but that same
run subdir has already advanced to **checkpoint‑16000** (and live step 16070). A naive
supervisor relaunch from this config would **roll back ~2,500 steps (~0.9B tokens at GB=60×8192).**
Matches the flagged *"3B migrations may have stale resume pins or rollback episodes."* By contrast
`dense_3b_60b.json` pins `checkpoint-62250`, which **equals** the dense run's latest complete
checkpoint (currently consistent, not stale).

### 4.4 ⚠ MEDIUM — 3B‑dense global batch changed mid‑training (world size 2→4→6)
See §3.5. The dense 3B optimization trajectory spans GB ∈ {30, 60, 90}. This complicates any
"matched‑compute" claim for the 3B Dense‑vs‑Mixed comparison (Mixed ran at a steady GB=60).

### 4.5 Directory‑name vs verified‑method reconciliation
- **No dense→fixed mistraining found.** All `*dense*` dirs verified `dense_mode:true` (or native
  `type:dense`). The name "dense" is *behaviorally* correct; the *artifact* ambiguity is §4.1.
- **Legacy `run_*` naming** carries no method in the name at all; method was recovered from
  `config.json` (+ pool/seed). Early `run_2026043x–run_2026051x` dirs are **hidden=1024** models
  (a non‑canonical ~0.5B architecture, `msl` 2048/3840/8192) — **exploratory pre‑registration runs,
  not the canonical 365M (hidden=768)**; treat as superseded.
- **Duplicated 1.2B‑8k Resampled/pool variants:** many 1.2B `run_*` at 50462 (`run_20260527_053212`,
  `run_20260530_194538`, `run_20260605_220251`) and pool‑10 variants (`run_20260529_182827`,
  `run_20260530_024216/032950`, `run_20260601_062617`, `run_20260602_050252`) exist; only
  `run_20260527_053212` (resampled50) and `run_20260609_063834` (resampled65) are wired into the
  eval registries — the rest are superseded duplicates/ablations.

### 4.6 Checkpoint‑integrity anomalies
- `run_20260523_215034` (2 ckpt folders, latest 2000) and `run_20260601_062618` (8 folders, latest
  48000): **no complete checkpoint** (`config.json` missing/unreadable) → corrupt/partial legacy
  dirs. `run_20260601_062617` is the healthy sibling of the latter.
- Several dirs are **checkpoint‑less lineage markers** (only `run_*/wandb_run_id.txt`): all the
  365M‑30k `*_INTERRUPTED_*` / `*_PREVIOUS_PARTIAL_*` archives and the 8k `*_NAN_*` archives.
- For all **running** jobs, latest *folder*==latest *complete* on disk, but the **live step is one
  save‑interval ahead** of the newest complete checkpoint (e.g. dense30k s43 live 3000 vs complete
  ckpt 2000). Expected, not an error.

---

## 5. Unresolved questions
1. **Legacy 1.2B‑8k Fixed arm (`run_20260618_175928`) `dense_mode` is unrecoverable.** Its
   `config.json` is `sparse_stochastic/pool1` and the old W&B `output.log` predates the
   `asdict(config)` dump (no `dense_mode` line found in 391 KB of stdout). It is *designated*
   "fixed50" in every registry and is distinct from the native‑dense arm (`run_20260523_215035`,
   `type:dense`), so it is almost certainly a true Fixed‑mask run — but I could not find a positive
   `dense_mode:false` record. **Recommend** confirming from its W&B cloud config before publishing
   the Fixed baseline.
2. **Global batch of the legacy 1.2B‑8k Dense/Fixed/Resampled arms is not recorded** in the
   checkpoints, and their logs predate the config dump. Mixed@8k ran GB=60; whether the D/F/R arms
   matched GB=60 (i.e. matched token budget at their compared step) is **unverified** — an
   additional potential confound layered on top of §4.2. RESEARCH_PLAN itself flags training‑free
   baselines "differ in attention budget semantics" and calls for a "matched‑compute/matched‑context
   table."
3. **Will the 3B‑mixed stale pin (§4.3) actually fire?** Depends on whether the watchdog
   (`watchdog_*.sh`, `train_logs/*.supervisor.log`) rewrites `resume_from_checkpoint` to "latest" on
   relaunch or replays the static config. Not determinable from artifacts alone.
4. **365M‑30k Mixed s43/s44 mask‑pool provenance.** They point at `mask_cache_30k_365m_mixed_seed42`
   (`mask_seed=42`) — correct by design, but the audit did not diff the cache contents to confirm the
   pool matches seed‑42's realized masks bit‑for‑bit.
5. **`l8k1_2b_mixed_seed43` stall (37660/50462).** Whether it will be resumed or abandoned is
   unknown; if abandoned, the 1.2B‑8k Mixed comparison has only a single seed (seed‑42 / 50462).

---

## 6. Science‑impact assessment

**Overall:** the *training* is largely sound; the *bookkeeping/eval‑pairing* and *artifact
self‑description* are where the science risk concentrates.

- **Elasticity headline (Dense vs Fixed vs Resampled vs Mixed) — moderate risk, actively being
  fixed.** The 1.2B main‑track/downstream numbers were computed with **Dense/Fixed/Resampled@46000
  vs Mixed/MoBA@50462** (§4.2). Any 1.2B claim that Mixed ≳ Dense is **confounded by ~10% extra
  training for Mixed** until the step‑matched suite (`1p2b-dense-final`, now running) is complete
  **for all arms**, not just Dense. The 365M families are unaffected (all complete at the same 44000
  / 11700 targets).
- **Dense‑artifact hazard — high latent risk, low if handled.** Because Dense checkpoints are
  physically identical to Fixed‑seed‑0 (§4.1), *any* downstream re‑use that forgets `dense_mode:true`
  silently evaluates a **different model** (fixed sparse). The move to `l30k1_2b_pure_dense`
  (native dense) removes this hazard for 1.2B‑30k and should be extended to the 365M/3B dense
  artifacts (or every dense checkpoint should be tagged out‑of‑band). Published "dense" results that
  were produced through the correct `dense_mode` runtime path are valid; the risk is future
  reproduction.
- **3B — not yet comparable.** Dense (⏸ 62k/122k, GB drifted 30→90) and Mixed (🟡 16k/122k, GB=60)
  are far from the 60B‑token target, are on different global‑batch schedules, and Mixed carries a
  stale resume pin. **No 3B Dense‑vs‑Mixed conclusion is currently defensible.**
- **Seed coverage.** 365M has a genuine 5‑seed sweep for Dense (42–46) and Mixed (42–46) at 8k, and
  3 seeds (42–44) at 30k for Dense/Mixed → variance claims are supportable at 365M. 1.2B is
  effectively single‑seed per method (the seed‑43 8k‑mixed replication stalled); 1.2B variance
  claims are **not** yet supported.
- **Completeness vs plan.** The RESEARCH_PLAN coverage matrix (365M 8k DFRMB; 365M 30k DFRM; 1.2B 8k
  DFRMB; 1.2B 30k DFRMB; 3B 8k DM) is **fully instantiated in training** except: 3B still training,
  1.2B‑8k mixed second seed stalled, and pool10/100 & asentmax ablations truncated. The plan's own
  "highest priority" gap — running the **Mixed** 8k battery (training done @50462) — is consistent
  with the eval activity observed on the entry pod.

### Current live activity snapshot (2026‑07‑26 ~05:20 UTC)
| Pod | Role | Job | Live step |
|---|---|---|---|
| `a100-40gb-train-4-gpu-0-2` (entry) | **eval** | `selector_eval.py` suite `1p2b-dense-final` on `run_20260523_215035/checkpoint-50462` (label `1p2b_dense`) | RULER/passkey, GPUs 0/2/3 busy |
| `a100-train-4-gpu-0-4` | train | 3B mixed (`mixed_3b_60b.json`, ws=4) | 16070/122070 |
| `a100-train-4-gpu-2-0-19` | train | 365M‑30k dense s43/s44 + mixed s43/s44 (ws=1 each) | ~3000–3180 / 11700 |
| `h100-train-6-gpu-2-0-3` | train | 1.2B‑30k **pure dense** (`1p2b_pure_dense_30k_5gpu_seed42.json`, ws=5) | ~110 / 37465 (fresh) |
| — | idle | 3B dense (paused/handoff) | 62250/122070 |

---

### Appendix A — key source citations (all under `/mloscratch/homes/navasard/sparse/`)
- Method semantics: `SparseAtt-baselines/sparseatt/config.py` (Qwen3Config, no `dense_mode`);
  `SparseAtt-baselines/train.py:103,206,843‑844,881‑883,934,978,1012‑1015`.
- Launch configs: `SparseAtt-baselines/configs/ladder8k/{dense,fixed_s1,fixed_s2,resampled,mixed,moba,pool10,pool100}.json`,
  `configs/ladder30k/{dense,resampled,…}.json`, `configs/multiseed/{dense,mixed}_365m_30k_seed4{3,4}.json`,
  `configs/ladder8k/{dense,mixed}_3b_60b.json`, `configs/1p2b_pure_dense_30k_5gpu_seed42.json`.
- Eval registries (budget mismatch + correction): `SparseAtt/eval/run_1p2b_battery.py:35‑38`,
  `run_maintrack_evals.py:44‑50`, `run_downstream_1p2b.py:27‑34`, `run_remaining_a100_evals.py:33‑39`,
  `run_remaining_selector_evals.py:103‑107` (46000) & `:383‑386` (suite `1p2b-dense-final` → 50462).
- Status/logs: `train_logs/*.run.log` (per‑run "Running config:" + `Step N/Target`),
  `train_logs/dense8k3b_pause_*.log`, `dense8k3b_handoff.log`; W&B `wandb_run_id.txt` per run subdir;
  `SparseAtt-baselines/RESEARCH_PLAN.md` (§1 results, §"Honest assessment" lines 223‑227, coverage
  matrix, interpretation protocol line 284).
- Checkpoint configs: `checkpoints/<dir>/<run_*>/checkpoint-N/config.json` (attention fields) and
  file‑set integrity (`model.pt`, `training_state.pt`).
