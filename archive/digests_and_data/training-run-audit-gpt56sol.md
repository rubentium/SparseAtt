# Sparse-attention training-run audit

**Artifact snapshot window:** 2026-07-26T05:24:38Z–05:25:26Z. Active runs continued after this window, so their “latest logged step” below is a frozen audit value.

Exact path shorthands used throughout:

- `C` = `/mloscratch/homes/navasard/sparse/checkpoints`
- `W0` = `/mloscratch/homes/navasard/sparse/wandb`
- `W1` = `/mloscratch/homes/navasard/sparse/SparseAtt/wandb`
- `W2` = `/mloscratch/homes/navasard/sparse/SparseAtt-baselines/wandb`
- `R1` = `/mloscratch/homes/navasard/sparse/SparseAtt`
- `R2` = `/mloscratch/homes/navasard/sparse/SparseAtt-baselines`
- `L` = `/mloscratch/homes/navasard/sparse/train_logs`

## Methodology

1. I enumerated the checkpoint tree on pod `a100-40gb-train-4-gpu-0-2` in namespace `runai-mlo-navasard`, then inspected every directory matching either `C/run_*` or `C/*/run_*`. At the snapshot there were **143 run folders**: 76 had numeric checkpoint directories, 73 had at least one checkpoint containing nonempty `config.json`, `model.pt`, and `training_state.pt`; three contained only rank-local RNG/loader fragments; 67 had no numeric checkpoint.
2. Labels and directory names were treated as untrusted. Attention was classified from, in descending order:
   - saved W&B `config.yaml` or the exact launch JSON named by `wandb-metadata.json`;
   - runtime “Running config” and dense-mode messages in logs;
   - checkpoint `config.json`;
   - never from the folder name alone.
3. A checkpoint was called complete only when `config.json`, `model.pt`, and `training_state.pt` were nonempty and the available `rng_state_rank*.pt` / `loader_gen_state_rank*.pt` sets were internally consistent. I loaded `training_state.pt` with tensors mapped to metadata and verified scalar `step`, `epoch`, `micro_step`, and scheduler `last_epoch`.
4. “Dense” is split into two scientifically distinct implementations:
   - **pure Dense:** checkpoint/config `attention_type="dense"`;
   - **dense-mode SDPA:** `attention_type="sparse_stochastic"` plus launch/runtime `dense_mode=true`, which calls standard causal SDPA through the sparse module. `R1/train.py` and `R2/train.py` apply `enable_dense_mode()`, and `R1/sparseatt/sparse_attention.py` / `R2/sparseatt/sparse_attention.py` dispatch to dense attention when that runtime flag is set.
5. Batch notation is `per-device batch × world size × accumulation = global sequences/optimizer-step`. World size was verified from rank-state files or live `torchrun`; it is not inferred from the physical GPU count reported by W&B.

Architecture shorthands:

- **365M:** hidden 768, FFN 3072, 28 layers, 6 query heads, 2 KV heads, head dim 128.
- **1.2B:** hidden 1536, FFN 6144, 28 layers, 12 query heads, 4 KV heads, head dim 128; the live pure-Dense log reports 1,202,352,640 unique parameters.
- **3B:** hidden 2304, FFN 7936, 36 layers, 24 query heads, 8 KV heads, head dim 128.

## Canonical run inventory

### 365M, 8k context

All rows use `/mloscratch/homes/navasard/data/fineweb_large/tokenized`, block size 128, and batch `2×1×10=20`.

| Intended label / train seed | Verified actual attention and budget | Exact run folder | W&B ID/path and recovered name | Requested / latest logged / latest complete checkpoint | Status and lineage |
|---|---|---|---|---|---|
| Dense s42 | Full dense **via dense-mode SDPA**; checkpoint placeholders R31/P1/mask-seed0 | `C/l8k365m_dense/run_20260707_034553` | `qlqhc3gy`, `W1/run-20260708_060003-qlqhc3gy`, “365m dense 8k” | 44,000 / 44,000 / 44,000 | Complete. Earlier W&B segments at `W1/run-20260707_034612-qlqhc3gy`, `.../run-20260707_170941-qlqhc3gy`, and `.../run-20260708_045920-qlqhc3gy`. |
| Fixed mask 1, train s42 | Fixed stochastic R31, pool 1, mask seed 1 | `C/l8k365m_fixed_s1/run_20260707_034557` | `dbtl6d2o`, `W1/run-20260707_170941-dbtl6d2o`, “365m fixed s1 8k” | 44,000 / 44,000 / 44,000 | Complete; resumed from 14,000. |
| Fixed mask 2, train s42 | Fixed stochastic R31, pool 1, mask seed 2 | `C/l8k365m_fixed_s2/run_20260707_034600` | `lgjoqt2r`, `W1/run-20260707_170941-lgjoqt2r`, “365m fixed s2 8k” | 44,000 / 44,000 / 44,000 | Complete; resumed from 15,000. |
| Resampled s42 | Stochastic R31, pool 10,000, mask seed 0 | `C/l8k365m_resampled/run_20260707_034554` | `304r0ilz`, `W1/run-20260707_171131-304r0ilz`, “365m resampled 8k nrb31” | 44,000 / 44,000 / 44,000 | Complete; resumed from 14,000. |
| Pool-10 ablation s42 | Stochastic R31, pool 10, mask seed 0 | `C/l8k365m_pool10/run_20260708_204822` | `ti3a1x4c`, `W1/run-20260708_205109-ti3a1x4c`; name unavailable | 44,000 / 8,000 / 8,000 | Incomplete, stopped at 8,000. |
| Pool-100 ablation s42 | Stochastic R31, pool 100, mask seed 0 | `C/l8k365m_pool100/run_20260708_204822` | `82re6m3i`, `W1/run-20260708_205109-82re6m3i`; name unavailable | 44,000 / 8,000 / 8,000 | Incomplete, stopped at 8,000. |
| MoBA s42 | MoBA, block 128, top-k 32 | `C/l8k365m_moba/run_20260709_041217` | `s7x9ai0m`, `W2/run-20260709_041234-s7x9ai0m`, “365m moba 8k” | 44,000 / 44,000 / 44,000 | Complete. Two empty predecessors: `C/l8k365m_moba/run_20260709_034536` and `.../run_20260709_034959`. |
| Mixed s42 | R drawn from `[63,47,31,21,11]`, pool 10,000, mask seed 0 | `C/l8k365m_mixed_seed42/run_20260719_234149` | `v0lgovij`, `W2/run-20260719_234428-v0lgovij`, “365m mixed 8k seed42” | 44,000 / 44,000 / 44,000 | Complete; empty predecessor `.../run_20260719_233517`. |
| Mixed s43 | Same mixed set/pool, mask seed 0 | `C/l8k365m_mixed_seed43/run_20260719_234149` | `dj2axq84`, `W2/run-20260719_234428-dj2axq84`, “365m mixed 8k seed43” | 44,000 / 44,000 / 44,000 | Complete; empty predecessor `.../run_20260719_233517`. |
| Mixed s44 | Same mixed set/pool, mask seed 0 | `C/l8k365m_mixed_seed44/run_20260722_221755` | `byg24lmq`, `W2/run-20260722_222120-byg24lmq`, “365m mixed 8k seed44” | 44,000 / 44,000 / 44,000 | Complete. |
| Mixed s45 | Same mixed set/pool, mask seed 0 | `C/l8k365m_mixed_seed45/run_20260722_223953` | `c7mizugn`, `W2/run-20260722_224319-c7mizugn`, “365m mixed 8k seed45” | 44,000 / 44,000 / 44,000 | Complete. |
| Mixed s46 | Same mixed set/pool, mask seed 0 | `C/l8k365m_mixed_seed46/run_20260722_223953` | `66pgf2bm`, `W2/run-20260722_224319-66pgf2bm`, “365m mixed 8k seed46” | 44,000 / 44,000 / 44,000 | Complete. |
| Dense s43 | Full dense via dense-mode SDPA | `C/l8k365m_dense_seed43/run_20260722_221755` | `q6csmqjn`, `W2/run-20260722_221828-q6csmqjn`, “365m dense 8k seed43” | 44,000 / 44,000 / 44,000 | Complete. |
| Dense s44 replacement | Full dense via dense-mode SDPA | `C/l8k365m_dense_seed44/run_20260722_223953` | `mhsyi4d4`, `W2/run-20260722_224031-mhsyi4d4`, “365m dense 8k seed44” | 44,000 / 44,000 / 44,000 | Complete replacement after two NaN attempts. |
| Dense s45 | Full dense via dense-mode SDPA | `C/l8k365m_dense_seed45/run_20260722_221755` | `gy7fi4kh`, `W2/run-20260722_221828-gy7fi4kh`, “365m dense 8k seed45” | 44,000 / 44,000 / 44,000 | Complete. |
| Dense s46 replacement | Full dense via dense-mode SDPA | `C/l8k365m_dense_seed46/run_20260722_223953` | `opqy5ri2`, `W2/run-20260722_224031-opqy5ri2`, “365m dense 8k seed46” | 44,000 / 44,000 / 44,000 | Complete replacement after one NaN attempt. |

Every complete 365M 8k checkpoint above has nonempty core files and one rank’s RNG/loader state. Logs `L/dense8k365m_s{43,44,45,46}.run.log` and `L/mixed8k365m_s{42,43,44,45,46}.run.log` end with `Training complete!`.

### 365M, native 30k context

All rows use `/mloscratch/homes/navasard/data/longctx30k/tokenized`, block size 128, and global batch 20. Single-GPU rows use `1×1×20`; mixed s42 uses `1×2×10`.

| Intended label / train seed | Verified actual attention and budget | Exact run folder | W&B ID/path and recovered name | Requested / latest logged / latest complete checkpoint | Status and lineage |
|---|---|---|---|---|---|
| Dense s42 | Full dense **via dense-mode SDPA**, not a fixed mask; checkpoint placeholders R120/P1/mask-seed0 | `C/l30k365m_dense/run_20260707_035752` | `jmi9928p`, `W1/run-20260707_035828-jmi9928p`, “365m dense 30k” | 11,700 / 11,700 / 11,700 | Complete. |
| Fixed mask 1, train s42 | Fixed stochastic R120, pool 1, mask seed 1 | `C/l30k365m_fixed_s1/run_20260707_035756` | `kxni9nyw`, `W1/run-20260707_035814-kxni9nyw`, “365m fixed s1 30k” | 11,700 / 11,700 / 11,700 | Complete. |
| Fixed mask 2, train s42 | Fixed stochastic R120, pool 1, mask seed 2 | `C/l30k365m_fixed_s2/run_20260707_035759` | `m10lf13v`, `W1/run-20260707_035818-m10lf13v`, “365m fixed s2 30k” | 11,700 / 11,700 / 11,700 | Complete. |
| Resampled s42 | Stochastic R120, pool 1,000, mask seed 0 | `C/l30k365m_resampled/run_20260707_035753` | `sh1m3lmh`, `W1/run-20260707_035835-sh1m3lmh`, “365m resampled 30k nrb120” | 11,700 / 11,700 / 11,700 | Complete. |
| Mixed s42 | R drawn from `[239,179,120,79,39]`, pool 1,000, mask seed 42 | `C/l30k365m_mixed_seed42/run_20260720_041840` | `2nazoyyg`, `W2/run-20260720_042027-2nazoyyg`, “365m mixed 30k 2gpu seed42” | 11,700 / 11,700 / 11,700 | Complete; empty predecessor `.../run_20260719_233517`. |
| Dense s43 replacement | Full dense via dense-mode SDPA | `C/l30k365m_dense_seed43/run_20260725_075143` | `99abtblf`, `W2/run-20260725_075233-99abtblf`, launch name “365m dense 30k seed43” | 11,700 / **2,980** / 2,000 | **Active** on `a100-train-4-gpu-2-0-19`; multiple superseded no-checkpoint attempts below. |
| Dense s44 replacement | Full dense via dense-mode SDPA | `C/l30k365m_dense_seed44/run_20260725_075209` | `0awnszxf`, `W2/run-20260725_075259-0awnszxf`, launch name “365m dense 30k seed44” | 11,700 / **2,980** / 2,000 | **Active** on the same pod. |
| Mixed s43 replacement | Mixed set `[239,179,120,79,39]`, pool 1,000, **mask seed 42**, train seed 43 | `C/l30k365m_mixed_seed43/run_20260725_075512` | `mlw4y44e`, `W2/run-20260725_075618-mlw4y44e`, launch name “365m mixed 30k seed43” | 11,700 / **3,150** / 3,000 | **Active** on the same pod. |
| Mixed s44 replacement | Same mixed set/pool, **mask seed 42**, train seed 44 | `C/l30k365m_mixed_seed44/run_20260725_075540` | `enijv5ts`, `W2/run-20260725_075641-enijv5ts`, launch name “365m mixed 30k seed44” | 11,700 / **3,160** / 3,000 | **Active** on the same pod. |

The latest active checkpoints contain all five required files (`config.json`, `model.pt`, `training_state.pt`, rank-0 RNG and loader state); optimizer state steps are exactly 2,000 or 3,000.

### 1.2B, 8k context

All rows use `/mloscratch/homes/navasard/data/fineweb_large/tokenized`.

| Intended label / train seed | Verified actual attention and budget | Exact run folder | W&B ID/path and recovered name | Requested/final / latest logged / latest complete checkpoint | Batch | Status and lineage |
|---|---|---|---|---|---|---|
| Dense s42 | **Pure Dense**, checkpoint `attention_type="dense"` | `C/run_20260523_215035` | `xj5iv7ks`; final segment `W0/run-20260525_182157-xj5iv7ks`, “dense 1.2b” | null→50,462 / 50,462 / 50,462 | `2×3×10=60` | Complete; same W&B ID resumed through `run-20260523_215053`, `run-20260524_011606`, `run-20260524_011915`, and final segment. |
| Fixed s42 | Fixed stochastic R31, pool 1; one per-layer reconstructed mask; scalar mask seed not serialized | `C/run_20260618_175928` | `33yw8345`, `W0/run-20260618_175952-33yw8345`, “sparse 1mask perlayer-fix” from launch config | null→50,462 / 47,000 / 47,000 | `2×3×10=60` | **Preempted/incomplete**. Checkpoint 46,000 is the matched evaluation anchor; 47,000 is latest complete. |
| Resampled-50 s42 | Stochastic R31, pool 10,000; mask seed absent in older schema | `C/run_20260527_053212` | `mtk6v14i`; final segment `W0/run-20260528_025122-mtk6v14i`, “sparse 1.2b” | null→50,462 / 50,462 / 50,462 | `2×3×10=60` | Complete; resumed from 10,000. |
| Resampled-64% s42 | Stochastic R22, pool 10,000 | `C/run_20260609_063834` | `jh4dfz9a`; final segment `W0/run-20260612_172414-jh4dfz9a`, “sparse 64%” | null→50,462 / 50,462 / 50,462 | `2×3×10=60` | Complete; ablation, not the R31 matched arm. |
| Mixed s42 | R set `[63,47,31,21,11]`, pool 10,000, mask seed 0 | `C/l8k1_2b_mixed/run_20260715_234103` | `5y9ev3xi`, `W2/run-20260715_234330-5y9ev3xi`, “1.2b mixed-sparsity 8k” | null→50,462 / 50,462 / 50,462 | `2×3×10=60` | Complete. |
| Mixed s43 | Same mixed set/pool, mask seed 0 | `C/l8k1_2b_mixed_seed43/run_20260720_185617` | `nvcv685c`; latest segment `W2/run-20260723_063734-nvcv685c`, launch name “1.2b mixed-sparsity 8k seed43” | 50,462 / **37,660** / 37,000 | `1×4×15=60` | **Paused/preempted**; no active process in the four live namespace pods. The sibling `run_20260720_185616` is rank-fragment-only and superseded. |
| MoBA s42, unmatched | MoBA block 128, top-k 32 | `C/l8k1_2b_moba/run_20260709_223237` | `kjawc2lo`; final segment `W2/run-20260710_214112-kjawc2lo`, “1.2b moba 8k” | 44,000 / 44,000 / 44,000 | `1×4×5=20` | Complete but **not batch/step matched** to the 50,462-step Dense/Fixed/Resampled/Mixed arms. |
| MoBA s42, matched | MoBA block 128, top-k 32 | `C/l8k1_2b_moba_matched/run_20260711_083403` | `np2dm5av`; final segment `W2/run-20260713_195645-np2dm5av`, “1.2b moba 8k MATCHED” | null→50,462 / 50,462 / 50,462 | `2×3×10=60` | Complete; empty predecessor `.../run_20260711_083136`. |

The matched Dense, Mixed, and MoBA checkpoints each have nine files: core state plus RNG/loader state for ranks 0–2. The fixed checkpoint at 46,000 has the same complete nine-file layout. Scalar state was verified directly: Dense 46,000 and Fixed 46,000 report `step=scheduler.last_epoch=46000`; Mixed and matched MoBA final states report 50,462.

### 1.2B, native 30k context

All rows use `/mloscratch/homes/navasard/data/longctx30k/tokenized`, block size 128, global batch 20, and one epoch resolving to 37,465 optimizer steps. The older W&B summaries often stop at 37,460; the checkpoint scalar is authoritative.

| Intended label / train seed | Verified actual attention and budget | Exact run folder | W&B ID/path and recovered name | Requested/final / latest logged / latest complete checkpoint | Batch | Status and lineage |
|---|---|---|---|---|---|---|
| “Dense” s42 | Full dense **via dense-mode SDPA**; serialized as stochastic R120/P1/mask-seed0 | `C/l30k1_2b_dense/run_20260708_065119` | `cd66e13p`; final config segment `W1/run-20260711_075132-cd66e13p`, “1.2b dense 30k longctx” | null→37,465 / 37,465 / 37,465 | `1×4×5=20` | Complete, but not the pure-Dense module used by the old 8k Dense run. |
| **Pure-Dense replication** s42 | Configured `attention_type="dense"`, `dense_mode=false` | `C/l30k1_2b_pure_dense/run_20260726_052029` | `tsh05ezb`, `W2/run-20260726_052108-tsh05ezb`, “1.2b pure dense 30k longctx seed42” | null→37,465 / **30** / none | `1×5×4=20` | **Active**, launched 2026-07-26T05:20:06Z on `h100-train-6-gpu-2-0-3`; no checkpoint yet. |
| Fixed s42 | Fixed stochastic R120, pool 1, mask seed 1 | `C/l30k1_2b_fixed/run_20260709_000503` | `9blizq3m`; final config segment `W1/run-20260713_031902-9blizq3m`, “1.2b fixed 30k longctx” | null→37,465 / 37,465 / 37,465 | `1×4×5=20` | Complete. |
| Resampled s42 | Stochastic R120, pool 1,000, mask seed 0 | `C/l30k1_2b_resampled/run_20260708_112209` | `hn868f80`; final config segment `W1/run-20260711_014922-hn868f80`, “1.2b resampled 30k longctx” | null→37,465 / 37,465 / 37,465 | `1×4×5=20` | Complete. |
| MoBA s42 | MoBA block 128, top-k 120 | `C/l30k1_2b_moba/run_20260718_031723` | `4iqmu0n3`; final segment `W2/run-20260721_020057-4iqmu0n3`, “1.2b moba 30k longctx” | null→37,465 / 37,465 / 37,465 | `1×4×5=20` | Complete; empty predecessor `.../run_20260718_015527`. |
| Mixed s42 | R set `[239,179,120,79,39]`, pool 1,000, mask seed 42 | `C/l30k1_2b_mixed/run_20260721_055708` | `zh84keb9`; final segment `W2/run-20260725_172426-zh84keb9`, “1.2b mixed 30k longctx” | null→37,465 / 37,465 / 37,465 | `1×4×5=20` | Complete after repeated resumes from 2,700, 5,100, 29,400, 33,600, and 36,900. |

All five completed native-30k checkpoints have 11 nonempty files: core state plus RNG/loader state for ranks 0–3. The pure-Dense replication has only `wandb_run_id.txt` at the snapshot.

### 3B, 8k context

Both use `/mloscratch/homes/navasard/data/fineweb_large/tokenized`, target 122,070 steps, block size 128, train seed 42, and global batch 60.

| Intended label | Verified actual attention and budget | Exact run folder | W&B ID/path and recovered name | Latest logged / latest complete checkpoint | Batch | Status and lineage |
|---|---|---|---|---|---|---|
| Dense 60B-token run | Full dense **via dense-mode SDPA**; serialized R31/P1/mask-seed0 | `C/l8k3b_dense_60b/run_20260720_074219` | `73fgtu2v`; latest local segment `W2/run-20260725_190440-73fgtu2v`, “3b dense 8k 60b” | **62,420** / 62,250 | Current config `1×4×15=60`; earlier 6-GPU segments used `1×6×10=60` | **Paused/preempted** at snapshot. Explicit planned pauses occurred at checkpoints 34,250 and 57,500. |
| Mixed 60B-token run | R set `[63,47,31,21,11]`, pool 10,000, mask seed 0 | `C/l8k3b_mixed_60b/run_20260722_084223` | `xtox2rka`; latest local segment `W2/run-20260725_170224-xtox2rka`, “3b mixed 8k 60b” | **16,040** / 16,000 | `1×4×15=60` | **Active** on `a100-train-4-gpu-0-4`. Empty first folder `C/l8k3b_mixed_60b/run_20260722_080003` was superseded. |

The Dense checkpoint has core state plus six rank states; the Mixed checkpoint has core state plus four rank states. Loaded scalar states are exactly 62,250 and 16,000. `L/dense8k3b_60b.run.log` and `L/mixed8k3b_60b.run.log` provide the later unsaved logged steps.

## Detailed per-family evidence

### Dense versus fixed-mask evidence

- The July 365M 8k and 30k Dense W&B configs directly record `dense_mode: true`:
  - `W1/run-20260708_060003-qlqhc3gy/files/config.yaml`
  - `W1/run-20260707_035828-jmi9928p/files/config.yaml`
- Their exact launch files are `R1/configs/ladder8k/dense.json` and `R1/configs/ladder30k/dense.json`; both contain `type: sparse_stochastic`, `dense_mode: true`, pool 1, and mask seed 0.
- Native 1.2B Dense uses `R1/configs/train_config_30k_dense_b128.json` / `..._nockpt.json`, also with `dense_mode: true`. Its W&B final config is `W1/run-20260711_075132-cd66e13p/files/config.yaml`.
- Runtime evidence is explicit. For example `L/dense30k365m_s43.run.log` records `"attention_type": "sparse_stochastic"`, `"dense_mode": true`, then `dense_mode=True: sparse attention layers will use standard causal SDPA.`
- Therefore the canonical July/native folders named `dense` are **not fixed-mask training**, despite checkpoint `config.json` looking exactly like R31/R120, pool 1, seed 0. They are full dense compute through the dense-mode path. A checkpoint alone cannot distinguish those runs from fixed mask seed 0 because `dense_mode` is not serialized.
- The newly launched control `R2/configs/1p2b_pure_dense_30k_5gpu_seed42.json` instead has `attention.type="dense"` and `dense_mode=false`. `L/pure_dense30k1p2b_s42.run.log` confirms that runtime config and the 1.2B architecture, but no checkpoint existed at the snapshot. Its later line `Switching attention mode ... sparse_stochastic` is inconsistent with the printed base `attention_type="dense"` and appears to be mode-status logging, not evidence of a sparse model; this remains worth checking after the first saved checkpoint.
- Old 1.2B 8k Dense is unambiguous pure Dense: `C/run_20260523_215035/checkpoint-50462/config.json` has `attention_type="dense"`.

### Fixed and resampled evidence

- July 365M Fixed checkpoints serialize pool 1 and explicit mask seeds 1 or 2. Resampled checkpoints serialize pool 10,000 at 8k and pool 1,000 at 30k, with seed 0.
- The older canonical 1.2B Fixed run is special:
  - launch: `R1/configs/train_config_1mask_perlayerfix.json`;
  - hook trainer: `R1/train_with_maskhook.py`;
  - reconstructed mask artifact: `/mloscratch/homes/navasard/sparse/reconstructed_masks/1mask_perlayerfix_TRAINHOOK.pt`;
  - runtime log: `/mloscratch/homes/navasard/sparse/log_files/1mask_perlayerfix.log`;
  - checkpoint evidence: `C/run_20260618_175928/checkpoint-46000/config.json` reports stochastic R31, pool 1.
  The launch JSON says R1 because the hook replaces the mask; the saved model config says R31. The scalar mask seed is absent, so it must not be reported as seed 0.
- `C/run_20260527_053212/checkpoint-50462/config.json` verifies the matched Resampled arm as R31/pool10,000. `C/run_20260609_063834/checkpoint-50462/config.json` is a distinct R22/pool10,000 ablation.

### Mixed evidence

- 8k mixed checkpoints serialize `[63,47,31,21,11]`, pool 10,000, mask seed 0.
- 30k mixed checkpoints serialize `[239,179,120,79,39]`, pool 1,000, mask seed 42.
- Training seed and mask seed are independent. In particular the active 30k 365M train-seed 43 and 44 runs still use mask seed 42, as shown by:
  - `R2/configs/multiseed/mixed_365m_30k_seed43.json`
  - `R2/configs/multiseed/mixed_365m_30k_seed44.json`
  - their latest checkpoint `config.json` files under `C/l30k365m_mixed_seed{43,44}/.../checkpoint-3000`.

### MoBA evidence

- `C/l8k365m_moba/run_20260709_041217/checkpoint-44000/config.json` and `C/l8k1_2b_moba_matched/run_20260711_083403/checkpoint-50462/config.json` both have `attention_type="moba"`, block 128, top-k 32.
- `C/l30k1_2b_moba/run_20260718_031723/checkpoint-37465/config.json` has top-k 120.
- The first 1.2B MoBA run is complete at 44,000 but uses global batch 20. The matched replacement is complete at 50,462 with global batch 60 and is the correct comparison arm.

### Held-out 1.2B checkpoint mismatch

The hazard is confirmed directly:

- `/home/t-rubenn/.copilot/session-state/700fb026-a5ad-4e02-8098-7a5bdf673518/files/training-configs/run_heldout_selector_evals.py` lines 25–29 select Dense `C/run_20260523_215035/checkpoint-46000` and Mixed `C/l8k1_2b_mixed/run_20260715_234103/checkpoint-50462`.
- The same mismatch appears in `.../training-configs/run_maintrack_evals.py` lines 43–50 and `.../training-configs/run_remaining_selector_evals.py` lines 98–105.
- Both checkpoint directories are complete. Their loaded scalar states are exactly 46,000 and 50,462. Thus these results are not step-matched; Mixed has 4,462 additional optimizer steps (about 9.7% more than 46,000).

### Resume and rollback evidence

- The watchdog at `L/watchdog_mixed_training.sh` computes the newest checkpoint only for completion/logging. It launches `train.py --config "$CFG"` without rewriting `training.resume_from_checkpoint`.
- **1.2B Mixed seed43:** current `R2/configs/1p2b_mixed_8k_seed43_4gpu.json` still points to checkpoint 24,000, while the artifact tree has a complete checkpoint 37,000 and `L/mixed8k1p2b_s43.run.log` reached 37,660. A blind watchdog relaunch would roll back **13,660 logged steps** and could overwrite later checkpoint names.
- **3B Mixed:** current `R2/configs/ladder8k/mixed_3b_60b.json` points to 13,500, while checkpoint 16,000 is complete and the live log reached 16,040. A watchdog relaunch would roll back **2,540 logged steps**.
- **3B Dense:** current `R2/configs/ladder8k/dense_3b_60b.json` points to 62,250. The log reached 62,420, so the immediate unsaved rollback exposure is 170 steps. The same W&B ID `73fgtu2v` was resumed repeatedly across 4-, 5-/6-, and 2-GPU launches while global batch was kept at 60.
- Planned Dense pauses are documented in `L/dense8k3b_pause_34250.log` and `L/dense8k3b_pause_57500.log`. `L/dense8k3b_handoff.log` records a later handoff launch at 2026-07-25T19:02:01Z, but no Dense process was active on the four live namespace pods at the audit snapshot.

## Mislabeled, duplicate, superseded, and noncanonical runs

### Confirmed misleading labels

| Artifact | Misleading label | Verified actual evidence | Disposition |
|---|---|---|---|
| `C/run_20260511_191723` | W&B restart names “dense-resume-18k” in `W0/run-20260513_051915-x63i12u5` and `W0/run-20260513_052440-i0f0xwcq` | Checkpoints are `sparse_stochastic`, R31, pool 10 | Not Dense; legacy small-pool sparse run. |
| `C/run_20260529_182827` | W&B name “dense continued 48k” in `W0/run-20260529_184637-wbfo0o07` | Checkpoint 50,462 is `sparse_stochastic`, R31, pool 10, resumed from `C/run_20260527_053212/checkpoint-48000` | Sparse continuation, superseded. |
| `C/run_20260605_220251` | W&B name “dense continued 10k” in `W0/run-20260606_174407-ns4ua5fr` | Checkpoint 50,462 is `sparse_stochastic`, R31, pool 10,000 | Sparse continuation/hybrid; do not use as a Dense baseline. |
| July folders named `dense` | Checkpoint config resembles fixed seed-0 | W&B/launch/runtime all record `dense_mode=true` and standard causal SDPA | Full dense compute, but label should say **dense-mode**, not pure Dense. |

### 365M 30k replacement lineage

Each train-seed 43/44 arm was restarted from scratch several times. None of the superseded folders below contains a complete checkpoint; most contain only `wandb_run_id.txt`.

| Arm | Superseded attempt folders and W&B IDs | Last logged progress before archival |
|---|---|---|
| Dense s43 | `C/l30k365m_dense_seed43_INTERRUPTED_STEP40_20260722T225915Z/run_20260722_221751` (`g0u38cyr`); `..._PREVIOUS_PARTIAL_20260724T070334Z/run_20260722_225940` (`bx3kukrd`); `..._INTERRUPTED_PRECKPT_20260724T173852Z/run_20260724_070347` (`xqq374kh`); `C/l30k365m_dense_seed43/run_20260724_173912_preempted_20260725_061728` (`bzk76yow`); `.../run_20260725_061751` (`nfby47tl`) | 40; 20; 500; pre-checkpoint; pre-checkpoint. Current replacement is `99abtblf`. |
| Dense s44 | Parallel folders with IDs `8dm0uevk`, `dibokeg7`, `6cblwcem`, `f1x0ahg1`, `0klap25c` | 40; 20; 500; pre-checkpoint; pre-checkpoint. Current replacement is `0awnszxf`. |
| Mixed s43 | Parallel folders with IDs `x6bzdeb3`, `d2twz6w4`, `n1p46447`, `tj8wo0kq`, `udb429as` | 40; 20; 540; pre-checkpoint; pre-checkpoint. Current replacement is `mlw4y44e`. |
| Mixed s44 | Parallel folders with IDs `3id6yvxn`, `0wo851go`, `takjazoo`, `2tndeb6q`, `52yjghly` | 40; 20; 540; pre-checkpoint; pre-checkpoint. Current replacement is `enijv5ts`. |

Archived logs proving those steps are `L/*INTERRUPTED_STEP40*`, `L/*PREVIOUS_PARTIAL*`, and `L/*INTERRUPTED_PRECKPT*`.

### 365M 8k NaN replacements

- Dense s44 attempt `C/l8k365m_dense_seed44_NAN_20260722T222304Z/run_20260722_221755`, W&B `62sdl4ys`: NaN losses through step 50.
- Reproduction `C/l8k365m_dense_seed44_REPRO_NAN_20260722T222840Z/run_20260722_222547`, W&B `yus9oo3t`: NaN through step 30.
- Dense s46 attempt `C/l8k365m_dense_seed46_GPU1_NAN_20260722T223303Z/run_20260722_222917`, W&B `xnsczozs`: NaN through step 30.
- These contain no numeric checkpoint, only W&B IDs. The completed replacements are `mhsyi4d4` and `opqy5ri2`.

### Partial-only checkpoint trees

These must not be treated as checkpoints:

- `C/run_20260523_215034`: checkpoint-1000 and -2000 contain only rank-2 RNG/loader files.
- `C/run_20260601_062618`: checkpoint-41000 through -48000 contain only rank-1/rank-2 RNG/loader files.
- `C/l8k1_2b_mixed_seed43/run_20260720_185616`: checkpoint-1000 through -20000 contain only rank-2 RNG/loader files.

### Other checkpoint-bearing legacy/diagnostic runs

These are real artifacts but not canonical requested-scale arms.

| Run folder | Verified architecture/context and attention | Latest complete state | Disposition |
|---|---|---|---|
| `C/run_20260430_020658` | Legacy hidden-1024, 2k, pure Dense | 9,764/10,001 | Incomplete exploratory. |
| `C/run_20260430_021105` | hidden-1024, 2k, stochastic R7/P1000 | 9,764 | Incomplete exploratory. |
| `C/run_20260430_021312` | hidden-1024, 2k, stochastic R3/P1000 | 9,764 | Incomplete exploratory. |
| `C/run_20260430_022841` | hidden-1024, 2k, stochastic R1/P1000 | 2,500 | Incomplete exploratory. |
| `C/run_20260430_153357` | hidden-1024, 3,840, stochastic R9/P1000 | 4,882 | Incomplete exploratory. |
| `C/run_20260430_154424` | hidden-1024, 3,840, pure Dense | 4,882 | Incomplete exploratory. |
| `C/run_20260505_213703` | hidden-1024, 8k, pure Dense | 4,000 | Superseded. |
| `C/run_20260506_171628` | hidden-1024, 8k, stochastic R20/P1000 | 2,000 | Superseded. |
| `C/run_20260506_193527` | hidden-1024, 8k, stochastic R31/P1000 | 8,000 | Superseded. |
| `C/run_20260509_201713` | hidden-1024, 8k, pure Dense | 20,005 | Complete legacy arm. |
| `C/run_20260511_144655` | hidden-1024, 8k, stochastic R31/P2000 | 2,000 | Failed/short. |
| `C/run_20260511_191723` | hidden-1024, 8k, stochastic R31/P10 | 20,005 | Complete but mislabeled by later W&B restarts. |
| `C/run_20260512_052551` | hidden-1024, 8k, stochastic R31/P10000 | 20,005 | Complete legacy arm. |
| `C/run_20260517_023855` | hidden-1024, 8k, stochastic R18/P2000 | 19,000 | Incomplete. |
| `C/run_20260519_212829` | hidden-1024, 8k, stochastic R31/P10 | 18,000 | Continuation/copy, superseded. |
| `C/run_20260529_182827` | 1.2B, 8k, stochastic R31/P10 | 50,462 | Mislabeled sparse continuation. |
| `C/run_20260529_183242` | 1.2B, 8k, stochastic R31/P10 | 47,000 | Superseded continuation. |
| `C/run_20260530_024216` | 1.2B, 8k, stochastic R31/P10 | 48,000 | Superseded continuation. |
| `C/run_20260530_032950` | 1.2B, 8k, stochastic R31/P10 | 47,000 | Duplicate/superseded. |
| `C/run_20260530_194538` | 1.2B, 8k, stochastic R31/P10000 | 50,462 | Duplicate resampled continuation. |
| `C/run_20260601_062617` | 1.2B, 8k, stochastic R31/P10 | 48,000 | Superseded. |
| `C/run_20260602_050252` | 1.2B, 8k, stochastic R31/P10 | 49,000 | Superseded. |
| `C/run_20260605_220251` | 1.2B, 8k, stochastic R31/P10000 | 50,462 | Mislabeled hybrid/continuation. |
| `C/run_20260613_222732` | 1.2B, 8k, stochastic R9/P10000 | 3,000 | Incomplete 85%-sparsity ablation. |
| `C/run_20260614_005952` | 1.2B, 8k, pure Dense | 2,000 | Short paired control. |
| `C/run_20260614_032718` | 1.2B, 8k, fixed R31/P1 | 44,000 | Superseded fixed run. |
| `C/run_20260615_223806` | 1.2B, 8k, fixed R31/P1 | 42,000 | Superseded continuation. |
| `C/run_20260616_011729` | 1.2B, 8k, fixed R31/P1 | 50,462 | Complete but resumed from Dense checkpoint 40,000; not from-scratch Fixed. |
| `C/run_20260706_035226` | 1.2B, 8k, stochastic R1/P1000 | 1,000 | Diagnostic. |
| `C/run_20260706_040422` | 1.2B, 8k, fixed R1/P1 | 1,000 | Diagnostic. |
| `C/run_20260706_175407` | 1.2B, 30k, fixed R64/P1 | 6 | Memory/smoke test. |
| `C/l8k365m_asentmax/run_20260709_035002` | 365M, 8k, Asentmax | 3,000 | Incomplete, outside requested attention families. |
| `C/l8k4b_resampled/run_20260715_232017` | hidden-2560, 36-layer ~4B, stochastic R31/P10000 | 13,000 | Incomplete and outside requested scales. |

Unambiguous legacy W&B mappings recovered from timestamp/output metadata are:

- `C/run_20260430_020658` → `W0/run-20260430_020702-cxasagq2`; `run_20260430_021105` → `.../run-20260430_021108-ngpqwy44`; `run_20260430_021312` → `.../run-20260430_021315-cqkg8w61`; `run_20260430_022841` → `.../run-20260430_022845-fnhn8tt1`.
- `C/run_20260430_153357` → `W0/run-20260430_153400-3fhhow4v`; `run_20260430_154424` → `.../run-20260430_154427-zytgzzs7`.
- `C/run_20260505_213703` → W&B ID `4i6l0dd0`; `run_20260506_171628` → `nmzybrc7`; `run_20260506_193527` → `z06f2580`; `run_20260509_201713` → `v6634orv`; `run_20260511_144655` → `fii64tue`; `run_20260511_191723` → `jzi5hfrk`; `run_20260512_052551` → `cn25b1jk`; `run_20260517_023855` → repeated ID `hi2z3jh6`; `run_20260519_212829` → `oeak7lgl`.
- `C/run_20260529_182827` → `W0/run-20260529_184637-wbfo0o07`; `run_20260529_183242` → ID `3yae6xjj`; `run_20260530_194538` → `W0/run-20260530_194904-ofounlqj`; `run_20260601_062617` → ID `o2l7qkqb`; `run_20260602_050252` → repeated ID `8igthj1g`; `run_20260605_220251` → repeated ID `ns4ua5fr`; `run_20260613_222732` → `rp96qdel`; `run_20260614_005952` → `dpsvgm7b`; `run_20260614_032718` → repeated ID `aqqleyxv`; `run_20260615_223806` → `7jul6zqc`; `run_20260616_011729` → `apvt4901`; `run_20260618_175928` → `33yw8345`.

Where only an ID is shown, the associated `W0/run-<timestamp>-<id>` directory exists but lacks a recoverable final `config.yaml`; no run name was guessed.

### No-checkpoint launch artifacts

The following exact root-level folders have no numeric checkpoint and no saved checkpoint config; their actual attention cannot be established from the folder alone:

`C/run_20260513_035025`, `run_20260513_035553`, `run_20260513_200443`, `run_20260513_200855`, `run_20260513_203208`, `run_20260523_073452`, `run_20260523_074504`, `run_20260523_074802`, `run_20260523_075156`, `run_20260523_075438`, `run_20260523_174720`, `run_20260523_175108`, `run_20260523_175602`, `run_20260523_180639`, `run_20260523_181307`, `run_20260523_181932`, `run_20260523_182703`, `run_20260523_183203`, `run_20260523_184435`, `run_20260523_203757`, `run_20260523_211234`, `run_20260523_211659`, `run_20260523_213032`, `run_20260530_005258`, `run_20260530_020429`, `run_20260530_021500`, `run_20260530_184346`, `run_20260601_054114`, `run_20260602_040647`, `run_20260608_155002`, `run_20260614_032536`, `run_20260706_034323`, `run_20260706_034324`, and `run_20260706_035228`.

Named no-checkpoint folders not already described above are:

`C/l30k1_2b_moba/run_20260718_015527`, `C/l8k1_2b_moba_matched/run_20260711_083136`, `C/l8k365m_asentmax/run_20260709_034539`, `C/l8k365m_mixed_seed42/run_20260719_233517`, `C/l8k365m_mixed_seed43/run_20260719_233517`, `C/l8k365m_moba/run_20260709_034536`, `C/l8k365m_moba/run_20260709_034959`, and `C/l8k3b_mixed_60b/run_20260722_080003`.

The 30k multiseed archived/no-checkpoint folders and active pure-Dense folder are listed separately above.

## Unresolved uncertainties

1. Active W&B segments generally had `wandb-metadata.json` but had not yet materialized `files/config.yaml` or `wandb-summary.json`. Their IDs and command arguments are exact, while run names/config values are taken from the exact launch JSON named in metadata.
2. The canonical older 1.2B Fixed mask has no serialized scalar mask seed. Its per-layer mask artifact is identifiable, but assigning seed 0 would be unsupported.
3. The exact scheduler/process termination cause for paused 1.2B Mixed seed43 and 3B Dense is not preserved in a terminal error at the end of their logs. Process absence, pod turnover, and unchanged logs establish paused/preempted status, but not the infrastructure cause.
4. The pure-Dense replication had no checkpoint at the snapshot. Its launch and runtime config say pure Dense, but the first checkpoint should be checked before using it in science because the generic mode-status log prints “sparse_stochastic.”
5. Empty/fragment-only run folders cannot be scientifically classified without guessing; they are explicitly retained as unresolved launch artifacts rather than assigned from names.

## Science-critical corrections

1. **Call July/native/3B Dense runs “dense-mode SDPA,” not pure Dense.** They are full-attention runs, not fixed masks, but their implementation differs from old `attention_type="dense"` checkpoints. Cite `R1/configs/ladder30k/dense.json`, `R1/configs/train_config_30k_dense_b128.json`, and `L/dense30k365m_s43.run.log`.
2. **Do not classify a Dense run from checkpoint pool 1 / mask seed 0.** Dense-mode is not serialized; the same checkpoint fields can mean fixed seed-0 or full dense-mode. Use W&B/launch/runtime evidence.
3. **Held-out 1.2B Dense-versus-Mixed results are step-unmatched:** Dense checkpoint 46,000 versus Mixed 50,462 in `run_heldout_selector_evals.py`, `run_maintrack_evals.py`, and `run_remaining_selector_evals.py`.
4. **The canonical 1.2B Fixed arm is not complete:** latest checkpoint 47,000; science scripts intentionally use matched checkpoint 46,000. Its mask seed is unknown, and the hook-generated R31 checkpoint overrides the launch JSON’s nominal R1.
5. **Use matched MoBA (`C/l8k1_2b_moba_matched/.../checkpoint-50462`) for 1.2B comparisons, not the unmatched 44,000-step/global-batch-20 run.**
6. **Fix stale resume pointers before any relaunch:** 1.2B Mixed seed43 points to 24,000 despite checkpoint 37,000/log 37,660; 3B Mixed points to 13,500 despite checkpoint 16,000/log 16,040. Current watchdog behavior can roll back and overwrite later artifacts.
7. **Treat 365M 30k train-seed 43/44 results as active replacements only.** All earlier W&B IDs and archived folders are interrupted/preempted attempts without complete checkpoints.
8. **Use `training_state.pt`, not W&B’s last logged multiple of ten, for final step.** Canonical one-epoch finals are 50,462 and 37,465, not 50,460 and 37,460.
9. **Do not use pool-10/pool-100 or Asentmax/4B artifacts as completed canonical runs.** They stop at 8,000, 3,000, and 13,000 respectively.
10. **The pure-Dense native-30k audit replication (`tsh05ezb`) was active with no checkpoint at the snapshot.** It must not replace the completed dense-mode checkpoint in reported tables until it finishes and its first/final checkpoints are verified.
