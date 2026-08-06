# Eval Notes — sparse-deploy evaluator (read me first)

Handoff for the deploy-sparsity evals (E1/E2/E4). Full strategy is in
[RESEARCH_PLAN.md](RESEARCH_PLAN.md); full run docs are in
[eval/README.md](eval/README.md). This file is the quick "what happened + how to
run" summary.

## What I built (this session)

| File | What |
|------|------|
| `eval/sparse_eval.py` | **New.** Standalone deploy-sparsity perplexity evaluator. lm-eval's HF backend can't run sparse mode (it needs fixed-length, unpadded, KV-cache-free seqs), so this is a separate runner. Loads a checkpoint at a configurable **deploy sparsity**, packs a long-context corpus into fixed windows, reports NTP perplexity + measured density. |
| `eval/h2o.py` | **New.** Token-level **H2O** training-free baseline (heavy hitters by accumulated attention + recent window), applied in our teacher-forced eval. |
| `sparseatt/sparse_attention.py` | **+2 eval-only methods** (`set_deploy_masks`, `realized_block_density`). Additive — the training path is untouched. |
| `tests/test_sparse_eval.py` | **New.** CPU-runnable tests (packing, dense-deploy ppl, density math, streaming + H2O). Sparse-kernel tests auto-skip without CUDA. |
| `eval/README.md`, `RESEARCH_PLAN.md` | Updated with the eval matrix, run commands, and status. |

> Note: `git status` shows many other files as "modified" — that's **CRLF/line-ending
> noise from the OneDrive/Windows mount**, not me. My real changes are the rows above.

## What each experiment is
- **E1 — elasticity sweep (the money figure):** one checkpoint, swept across deploy
  sparsities. Resampled should stay flat near dense; fixed/dense-sparsified fall off.
- **E2 — long-context:** same, but on 8k+ corpora (PG19/proof-pile) where sparsity
  actually bites. (Short MCQ tasks are ~2 blocks = effectively dense; useless here.)
- **E4 — training-free baselines:** H2O (expected) + StreamingLLM, to show your
  trained-sparse model beats "sparsify for free."

## How to run (need a CUDA box; `pip install -r requirements.txt`)

**E1 — elasticity sweep:**
```bash
python3 -m eval.sparse_eval \
  --checkpoints <resampled50> <fixed50> <dense> <resampled65> \
  --tokenizer-path <qwen3_06b_base> \
  --deploy-sparsity dense 1 2 4 8 --eval-len 8192 --block-size 128 \
  --mask-mode resampled --dataset wikitext --dataset-config wikitext-103-raw-v1 --split test \
  --tsv-output eval/results/e1.tsv
```
- `--deploy-sparsity` ints = deploy `num_random_blocks` (NOT a %); the printed
  `realized_block_density` is the true measured sparsity.
- Add `--mask-mode fixed` for the fixed-deploy variant.
- Deploy a **dense-trained** model sparse (the +21% point): add `--force-sparse-layers all`.

**E2 — long-context ppl:** same command, `--dataset pg19 --dataset-config default --split test`.

**E4 — H2O (expected baseline):**
```bash
python3 -m eval.sparse_eval \
  --checkpoints <dense_checkpoint> --tokenizer-path <qwen3_06b_base> \
  --deploy-pattern h2o --deploy-sparsity dense 64 128 256 512 --h2o-recent 32 \
  --eval-len 4096 --batch-size 1 --tsv-output eval/results/e4_h2o.tsv
```
- For `h2o`, `--deploy-sparsity` ints = **per-query KV token budget** (heavy hitters
  + recent window), not block counts.

**E4 — StreamingLLM (weaker baseline):**
```bash
python3 -m eval.sparse_eval \
  --checkpoints <dense_checkpoint> --tokenizer-path <qwen3_06b_base> \
  --deploy-pattern streaming --force-sparse-layers all \
  --deploy-sparsity 1 2 4 --eval-len 8192 --mask-mode fixed --tsv-output eval/results/e4_stream.tsv
```

**Run the tests** (on the cluster): `pytest tests/test_sparse_eval.py`

## Caveats to remember (and to put in the paper)
1. **Sparse path needs CUDA** (flex-attention/Triton). Only `dense` deploy runs on CPU.
   I verified syntax + logic here but could NOT execute (no GPU; Python 3.14 has no torch wheels). Run the tests on the cluster first.
2. **H2O is memory-heavy** — it materialises O(T²) attention per head (loops over heads
   to cap peak). Use `--eval-len 2048-4096` and `--batch-size 1`.
3. **H2O regime mismatch:** it's natively decode-time KV-eviction; we apply its
   *selection policy* in a teacher-forced pass. Frame as "H2O's policy in our setting."
4. **Deploy-sparsity values are budgets, not percentages.** Read `realized_block_density`
   for the actual %.

## What's NOT done (next steps)
- **Quest** baseline (query-aware page selection) — needs a runtime selector, not a mask.
- **Mixed-sparsity training run** (sparsity level resampled per step) — the "train-once,
  deploy-anywhere" hero model; needs one new training run (see RESEARCH_PLAN §5).
- **Position-binned ppl-vs-context-length** analysis mode (offered, not yet added).
- **RULER / LongBench** task-level long-context evals (separate harnesses).


---

# Results — deploy-sparsity study (run 2026-06-18)

1.2B Qwen3, **44k** checkpoints (last common step; fixed-50 ends at 44k). NTP perplexity on packed 8192-tok windows. Native per-model deploy masks: resampled→resampled (distinct/layer); fixed→single shared mask (matches train.py, 14.12 vs gt 14.17). Datasets: fineweb-val (seed-42 held-out, in-dist), PG19 (books OOD), arXiv (technical OOD). Raw: `eval/results/SCHEDULE/consolidated_results.tsv`.

Checkpoints: dense=run_20260523_215035, resampled50=run_20260527_053212, fixed50(1mask)=run_20260614_032718, resampled65=run_20260609_063834.

## E1/E2 — Elasticity (PPL by deploy budget; realized density in parens), eval-len 8192


**fineweb-val (in-dist)**

| model | nrb=dense | nrb=48 | nrb=31 | nrb=16 | nrb=8 | nrb=4 |
|---|---|---|---|---|---|---|
| dense_baseline | 12.48 (1.00) | 12.96 (0.77) | 14.14 (0.51) | 16.77 (0.28) | 19.68 (0.15) | 22.30 (0.09) |
| resampled50 | 12.66 (1.00) | 12.70 (0.77) | 12.94 (0.51) | 13.90 (0.28) | 15.60 (0.15) | 17.90 (0.09) |
| fixed50 | 12.76 (1.00) | 13.27 (0.77) | 14.12 (0.50) | 15.62 (0.28) | 16.77 (0.15) | 17.47 (0.09) |
| resampled65 | 12.87 (1.00) | 12.84 (0.77) | 12.95 (0.51) | 13.66 (0.28) | 14.95 (0.15) | 16.82 (0.09) |

**PG19 (OOD books)**

| model | nrb=dense | nrb=48 | nrb=31 | nrb=16 | nrb=8 | nrb=4 |
|---|---|---|---|---|---|---|
| dense_baseline | 32.11 (1.00) | 33.56 (0.77) | 36.78 (0.51) | 44.07 (0.28) | 53.72 (0.15) | 63.68 (0.09) |
| resampled50 | 32.84 (1.00) | 32.91 (0.77) | 33.57 (0.51) | 36.11 (0.28) | 40.34 (0.15) | 45.96 (0.09) |
| fixed50 | 33.43 (1.00) | 34.40 (0.77) | 36.52 (0.50) | 40.46 (0.28) | 44.97 (0.15) | 49.36 (0.09) |
| resampled65 | 33.91 (1.00) | 33.69 (0.77) | 33.93 (0.51) | 35.76 (0.28) | 39.19 (0.15) | 43.98 (0.09) |

**arXiv (OOD technical)**

| model | nrb=dense | nrb=48 | nrb=31 | nrb=16 | nrb=8 | nrb=4 |
|---|---|---|---|---|---|---|
| dense_baseline | 14.97 (1.00) | 16.11 (0.77) | 18.97 (0.51) | 25.25 (0.28) | 34.71 (0.15) | 46.99 (0.09) |
| resampled50 | 15.23 (1.00) | 15.39 (0.77) | 16.11 (0.51) | 18.59 (0.28) | 23.27 (0.15) | 30.44 (0.09) |
| fixed50 | 16.58 (1.00) | 17.74 (0.77) | 20.24 (0.50) | 25.82 (0.28) | 32.73 (0.15) | 39.94 (0.09) |
| resampled65 | 15.77 (1.00) | 15.73 (0.77) | 16.20 (0.51) | 18.21 (0.28) | 22.07 (0.15) | 28.37 (0.09) |

## E4 — StreamingLLM (training-free sink+local), fineweb, eval-len 8192

| model | sink=1 | sink=2 | sink=4 | sink=8 |
|---|---|---|---|---|
| dense_baseline | 24.89 (0.06) | 26.54 (0.09) | 26.08 (0.15) | 23.71 (0.26) |
| resampled50 | 25.19 (0.06) | 26.43 (0.09) | 26.22 (0.15) | 24.09 (0.26) |
| fixed50 | 18.30 (0.06) | 18.07 (0.09) | 17.71 (0.15) | 17.14 (0.26) |
| resampled65 | 21.37 (0.06) | 21.20 (0.09) | 20.67 (0.15) | 19.58 (0.26) |

## E4 — Matched-context (eval-len 4096, fineweb): trained block-sparse vs training-free H2O

PPL at matched realized density. Resampled+native block-sparse beats every training-free option.

- **dense_baseline** — block-sparse(density:ppl): 0.54:13.85  0.30:16.49  0.18:19.74
  - H2O(density:ppl): 0.23:15.09  0.44:13.78  0.61:13.15  0.75:12.77
- **resampled50** — block-sparse(density:ppl): 0.54:12.72  0.30:13.74  0.18:15.49
  - H2O(density:ppl): 0.23:14.07  0.44:13.30  0.61:12.97  0.75:12.77

## Takeaways

- **Resampled models are elastic**: stay ~12.7–12.95 at 50% sparsity vs dense/fixed ~14.1; gap widens with sparsity; holds on fineweb + PG19 + arXiv.
- **Dense baseline collapses** worst under deploy sparsity (e.g. fineweb 12.48→22.30 at 9% density).
- **Fixed-50 ≈ dense** under sparsity (mask-specific, not elastic).
- **Training-free loses**: at matched context+density, resampled+native block-sparse (~12.7 @0.54) beats dense H2O (~13.4) and StreamingLLM (17–24). H2O ≥ naive block-sparse only on the *dense* model.
- Caveat: 44k (not converged); converged (50k) resampled ≈ 0.3 lower.

