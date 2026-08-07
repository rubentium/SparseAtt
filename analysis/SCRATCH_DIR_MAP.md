# `sparse/` — what everything here is

Orientation map for `/mloscratch/homes/navasard/sparse`. Written 2026-08-07.
This directory is a working scratch area, not a curated repo: it accumulated across
~3 months of campaigns. This file exists so you don't have to reverse-engineer it.

**Read this first if you are looking for: the real code, the real results, or free disk.**

---

## 1. The three things that actually matter

| what | where |
|---|---|
| **The live code repo** | **`SparseAtt/`** — this is the one. git, `main`, remote `rubentium/TokenPrune.git` |
| **The paper drafts + analysis** | **`SparseAtt/analysis/`** (`DRAFT_*.md`, evidence `.md`, test scripts) |
| **Raw eval outputs** | **`SparseAtt/eval/results/`** — 354 G, gitignored |

Everything else in `sparse/` is inputs, artefacts, or history.

---

## 2. DANGER: three clones of the same repo

This is the single easiest way to lose work here.

| dir | git remote | status |
|---|---|---|
| **`SparseAtt/`** | `rubentium/TokenPrune.git`, branch `main` | **THE LIVE ONE. Work here.** |
| `SparseAtt-baselines/` | **also** `rubentium/TokenPrune.git`, branch `main` | second working clone, still active |
| `SparseAtt-paper/` | **no remote**, branch `master` | local-only; commits here go nowhere |
| `paper-repo/` | not a git repo at all | stale export, newest file 2026-07-27 (`paper_revised.pdf`) |
| `Qwen3Base/` | `rubentium/Qwen3Base.git` | model config/tokenizer skeleton, untouched since June |

`SparseAtt/` and `SparseAtt-baselines/` are **two clones of the same remote** and both
have recent commits. A commit in the wrong one will not appear where you expect, and
`SparseAtt-paper/` has no remote at all so its commits cannot be pushed.
**Always `pwd` before `git commit`.**

---

## 3. Disk: 28 TB of checkpoints

`checkpoints/` is **28 TB** and dwarfs everything else. If you need space, it is the
only place worth looking.

| family | size |
|---|---|
| `l8k3b_mixed_60b/` | 6.6 T |
| `l8k3b_dense_60b/` | 6.4 T |
| `l8k3b_mixed_to_dense_20pct/` | 1.4 T |
| `l8k3b_resampled_100k/` | 1.3 T |
| 365M families (`l8k365m_*`, `l30k365m_*`) | ~25 G each |

**Naming is `l<trainlen><tier>_<arm>[_seedNN]`**, e.g. `l8k365m_dense_seed43` = 8k
training length, 365M, Dense arm, seed 43.

**The `_60b` suffix is a LIE.** Those 3B runs trained on **49.15B** tokens, not 60B.
The directory name was an early plan that was never renamed, and it was at one point
mistakenly cited in the paper as if it were a measurement. Never take a token count
from a directory name — read the log header.

Inside each family: `run_<TIMESTAMP>/checkpoint-<STEP>/` containing `model.pt`,
`training_state.pt` (the big one, ~1.4 G at 365M), `config.json`, RNG + loader state.

**Suffixed dirs are dead runs kept for forensics** — `*_NAN_*`, `*_INTERRUPTED_*`,
`*_PREVIOUS_PARTIAL_*`, `*_REPRO_NAN_*`. Safe to delete if you need space; nothing
references them.

> **Do not write into a checkpoint family you are resuming from.** `train.py` with
> `resume_from_checkpoint` and *without* `force_new_run` redirects `output_dir` to the
> checkpoint's **parent**, and `find_latest_checkpoint()` then picks the newest
> checkpoint in that dir. This silently contaminated the pristine Dense seed-42
> baseline on 2026-08-07. Always set `force_new_run: true` when forking.

---

## 4. `mask_cache_*/` — 174 G of precomputed attention masks (21 dirs)

Inputs to sparse training, not results. Naming is inconsistent because it evolved:

- `mask_cache_8k_mixed`, `mask_cache_8k_36L` — by train length / layer count
- `mask_cache_30k_b128_nrb120`, `mask_cache_30k_b512_nrb29` — by block size + num random blocks
- `mask_cache_8k_fixed_s1`, `..._fixed_s2` — the **Fixed** arm, seeds 1 and 2
- `mask_cache_10 / 16 / 19 / 23 / 32 / nrb1` — **bare numbers are `nrb` values** (num random blocks)
- `reconstructed_masks/` — rebuilt after a cache-corruption incident

Regenerable from configs, so deletable if space is needed — but rebuilding costs GPU time.

---

## 5. Logs — four directories, and they are not interchangeable

| dir | contents |
|---|---|
| **`train_logs/`** (217 files) | **the authoritative training logs.** Per-run `.run.log` with the config header, effective batch, step times, val losses |
| `logs/` (47) | 3B campaign + launcher logs |
| `log_files/` (37) | older campaign logs |
| `wandb/` (71, 555 M) | wandb run dirs. **66 runs, none are 3B** — do not expect 3B curves here |
| `dropctl_logs/` | 2026-08-07 attention-dropout calibration (R2-1 control) |

`train_logs/` convention: `<arm><len><tier>_s<seed>.run.log` plus `.supervisor.log`,
`.watchdog.log`, `.watch.log` siblings. Suffixed variants (`.INTERRUPTED_*`, `.NAN_*`,
`.PREVIOUS_PARTIAL_*`) are dead attempts.

**Ground truth for any config question is the `.run.log` header**, which prints world
size, effective batch (seqs/step), tokens/step, max steps, and epochs. Two published
token counts were wrong because they came from a directory name or a sibling tier
instead of this header.

---

## 6. Loose scripts in the root (~29 `.sh`, ~27 `.py`)

Undifferentiated by design — these are campaign drivers written as needed. Prefixes:

| prefix | role |
|---|---|
| `launch_*.sh` | start a training run (GPU count / resume step in the filename) |
| `supervise_*.sh` | run a job under a supervisor that restarts on failure |
| `watch_*.sh` | wait for run A to finish, then launch run B (job chaining) |
| `stage_*.py` | build an eval job file for a campaign |
| `compile_*_digest*.py`, `digest.py`, `agg.py` | aggregate raw eval TSVs into digests |
| `audit_*.py`, `list_model_eval_coverage.py` | coverage checks: which checkpoints were evaluated |
| `build_*.py/.sh` | mask-cache and manifest construction |

Filenames encode one-off intent (`launch_mixed_3b_6gpu_h100_resume_79250.sh`), so
**most are not reusable** — they are a record of what was run. `configs_dropctl/` holds
generated configs for the 2026-08-07 control.

## 7. Loose results files in the root

`RESULTS.md`, `RESULTS_1p2b_scaleup.md`, `RESULTS_30k_moba_vs_random.md`,
`RESULTS_365m_16k_passkey.md`, plus `full_eval_digest_current.txt`,
`full_eval_digest_v3_20260802.txt`, `SCALE3B_FULL_DIGEST.txt`.

**These are historical snapshots and some are superseded.** The authoritative analysis
now lives in `SparseAtt/analysis/`. Treat root-level digests as dated artefacts, and
prefer `SparseAtt/analysis/*.md` plus the raw TSVs under `SparseAtt/eval/results/`.

## 8. Small stuff

`pids/` (supervisor PID files), `eval_data/`, `eval/` (2.3 G, mostly `hf_exports`;
distinct from the real `SparseAtt/eval/`), `tmp_selector_smoke/`, `__pycache__/`.

---

## 9. Practical gotchas

- **`SparseAtt/eval/results/` is 354 G.** Never `grep -r` from the repo root.
- **NFS lag**: a freshly written file can 404 for tens of seconds. Wait and retry
  before concluding a job failed.
- **Pod clock is UTC**, roughly 7 h ahead of local; log timestamps are UTC.
- matplotlib needs `PYTHONPATH=/mloscratch/homes/navasard/pylibs/lib/python3.10/site-packages`.
- Campaign scripts use `/mloscratch/homes/navasard/conda/bin/python3.13`.
- Heredocs through `kubectl exec` mangle quotes. Write the script locally, `kubectl cp`
  it, then execute it. Same for git commit messages (use `git commit -F file`).
- **365M and 3B have different effective batch sizes** — 20 vs 60 seqs/step. This is
  real, not a bug. Token totals: 365M **7.21B**, 3B **49.15B**. They are step- and
  context-matched but *not* token-matched.

### What the three clones actually cost us (2026-08-07)

This is not hypothetical. The split between `SparseAtt/` and `SparseAtt-baselines/`
silently broke reproducibility of the entire paper, and it went unnoticed for
months.

The published evaluation numbers were produced by a **hybrid**: eval harnesses
from `SparseAtt/`, model code (`moba_attention.py`, mixed-sparsity training) from
`SparseAtt-baselines/`, joined at runtime by `PYTHONPATH`. Neither clone alone
could regenerate the results, and **neither raised an error**:

- Running the documented eval command from `SparseAtt/` silently ignored the
  deployment top-k budget. `top_k=64` and `top_k=4` returned bit-identical
  `nll = 2.896248`. The whole top-k ladder collapsed to one number.
- A Mixed-arm training config run against `SparseAtt/` would have silently
  trained a **fixed-nrb** model, because `sparse_mixed_nrb_set` did not exist in
  its model or trainer.

Fixed on 2026-08-07 by porting the missing pieces into `SparseAtt/` (commit
"make the repo able to reproduce its own paper"). Verified by exact numerical
reproduction — bit-identical to 15 significant digits at both budgets. See
`SparseAtt/analysis/REPRODUCIBILITY_FIX.md`.

**Rules going forward.**
1. `SparseAtt/` is now the single source of truth. It is self-contained.
2. Never run anything with `PYTHONPATH` pointing at another clone. If an import
   only resolves that way, the code belongs in `SparseAtt/`.
3. `SparseAtt-baselines/` should be treated as archived. Do not edit it.
4. `SparseAtt-paper/` has no git remote — commits made there are unrecoverable.
   Delete it or give it a remote.

## 2b. Where the drafts and figures live

| what | where |
|---|---|
| current drafts | `SparseAtt/analysis/DRAFT_opus_v9.md`, `DRAFT_gpt_v9.md` |
| change list driving the current revision | `SparseAtt/analysis/ADDENDUM_v9_WHAT_CHANGED.md` |
| corrected statistics | `SparseAtt/analysis/PAIRED_INFERENCE_CORRECTION.md` |
| calibration experiment | `SparseAtt/analysis/R2_CALIBRATION_RESULT.md` |
| blind reviews of v8 | `SparseAtt/analysis/REVIEW_v8_A.md`, `REVIEW_v8_B.md` |
| figures the drafts reference | `SparseAtt/paper/figures/` (tracked in git) |
| where the figure generator WRITES | `SparseAtt/eval/results/SCALE3B_20260802/figures/` (gitignored) |

**Figure trap:** `analysis/make_paper_figures.py` writes into the *gitignored*
results tree, not into `paper/figures/`. Regenerating figures does **not** update
what the drafts reference. You must copy them across by hand.
