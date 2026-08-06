# SparseAtt Evaluation

This folder contains the downstream evaluation runner for SparseAtt trainer checkpoints.

The runner now uses the EleutherAI LM Evaluation Harness programmatic Python API via `lm_eval.simple_evaluate`.
SparseAtt trainer checkpoints are still accepted directly:

- `checkpoint-*/model.pt`
- `checkpoint-*/config.json`

Before each evaluation run, the script materializes a lightweight Hugging Face-compatible bundle for the requested checkpoint under `--hf-export-dir`, preserving your existing checkpoint path and tokenizer/base-model path inputs.

## Default tasks

**Local / commonsense (original set):**

- `mmlu`
- `hellaswag`
- `arc_easy`
- `arc_challenge`
- `piqa`

**Tier 1 — long-range / sensitive probes:**

- `lambada_openai`, `lambada_standard` — final-word prediction that requires the
  whole passage (not local context); the canonical long-range-dependency probe.
  Reports both accuracy and perplexity.
- `wikitext` — corpus-level perplexity (word/byte). A sensitive instrument that
  multiple-choice accuracy cannot match. NOTE: this is *aggregate* perplexity; the
  position-binned long-context perplexity **sweep** (ppl vs. context length) that
  best exposes a long-range deficit is a separate custom analysis and is **not** an
  lm-eval task — run it outside this harness.

**Tier 2 — long-range / binding accuracy within a ~1B model's reach:**

- `winogrande` — coreference / pronoun binding
- `race` — passage-based reading comprehension (longer contexts)
- `boolq` — passage + yes/no; requires integrating a full passage
- `openbookqa` — multi-fact composition

These long-range tasks were added to probe where stochastic block-sparse attention
is most likely to hurt (precise long-distance dependencies), complementing the
original local/commonsense set. Run every checkpoint in dense eval so all configs
(baseline, sparse-only, annealed) land in the same comparison table.

> **Scope note (important).** Everything in this "Default tasks" section is the
> **dense-deploy** eval suite. The short MCQ tasks here run at ~200-token
> sequences = ~2 blocks (block size 128), so the attention is effectively dense
> regardless of how the model was trained. This suite is therefore a
> **no-dense-deploy-regression sanity check only** — it cannot demonstrate any
> sparse-deployment claim. The sparse-deployment evidence lives in the
> **Sparse-deploy elasticity matrix** below.

## Sparse-deploy elasticity matrix (E1/E2/E4 — the core evidence)

See [../RESEARCH_PLAN.md](../RESEARCH_PLAN.md) for the full thesis. The downstream
table above is the **dense endpoint**; the experiments here fill the rest of the
deploy-sparsity axis, where sparsity actually bites.

### Axes
- **Train sparsity** (how the checkpoint was trained): `dense`, `resampled-50`,
  `fixed-50`, `resampled-65`, and the new `mixed-sparsity` (sparsity level
  resampled per step).
- **Deploy sparsity** (sparsity applied *at eval time* via
  `sparse_num_random_blocks`): `{dense/0%, 25%, 50%, 65%, 80%}`.

The money figure is **quality vs. deploy sparsity**, one curve per train config:
resampled curves should stay ~flat near the dense gold, while `dense` and
`fixed` fall off cliffs at higher deploy sparsity.

### Sparse-eval runner: `eval/sparse_eval.py`
The lm-eval downstream runner exports every checkpoint in **dense** mode (the
sparse kernel needs fixed-length, unpadded, KV-cache-free sequences that lm-eval
cannot provide). The dedicated **`eval/sparse_eval.py`** runner fills the rest of
the deploy-sparsity axis: it reconfigures a checkpoint to run sparse attention at
a **configurable deploy `num_random_blocks`** and reports next-token-prediction
perplexity (+ realized block density) over packed long-context windows. It
mirrors the trainer's sparse `evaluate()` (a fresh mask per window for
`--mask-mode resampled`, one fixed mask for `--mask-mode fixed`).

**What you need to run these evals:**

1. **Install deps + get a GPU.** `pip install -r ../requirements.txt`. The sparse
   path uses flex-attention (Triton) and **requires CUDA**; only the `dense`
   deploy point runs on CPU.
2. **Point at your checkpoints + tokenizer.** Each checkpoint dir needs
   `model.pt` + `config.json`. `--tokenizer-path` is your base-model dir.
3. **Pick the corpus** (E2). Default is wikitext-103; for long-context use e.g.
   `--dataset pg19` or a pre-tokenized dir via `--pretokenized-dir`. `--eval-len`
   must be divisible by `--block-size` (8192 / 128 = 64 blocks).
4. **Mask budget = deploy sparsity.** `--deploy-sparsity dense 1 2 4 8` sweeps the
   `dense` endpoint plus deploy `num_random_blocks` budgets. The printed
   `realized_block_density` is the honest measured sparsity for each setting.

#### E1 — deploy-sparsity sweep (the money figure)
Run each checkpoint across the deploy grid; resampled should stay flat while
`dense`/`fixed` fall off:

```bash
python3 -m eval.sparse_eval \
  --checkpoints \
    /path/checkpoints/resampled_50/checkpoint-XXXX \
    /path/checkpoints/fixed_50/checkpoint-XXXX \
    /path/checkpoints/dense/checkpoint-XXXX \
    /path/checkpoints/resampled_65/checkpoint-XXXX \
  --tokenizer-path /path/qwen3_06b_base \
  --deploy-sparsity dense 1 2 4 8 \
  --eval-len 8192 --block-size 128 \
  --mask-mode resampled \
  --dataset wikitext --dataset-config wikitext-103-raw-v1 --split test \
  --tsv-output eval/results/e1_elasticity.tsv \
  --output eval/results/e1_elasticity.json
```
Add `--mask-mode fixed` for the fixed-deploy variant. To deploy a **dense-trained**
model sparsely (the naive +21% baseline), pass `--force-sparse-layers all`.

#### E2 — long-context perplexity
Same command with a long-context corpus, e.g.:
```bash
python3 -m eval.sparse_eval ... --dataset pg19 --dataset-config default \
  --split test --eval-len 8192 --max-windows 64
```
(RULER / LongBench task-level evals are separate harnesses — add them alongside.)

#### E4 — training-free KV-sparsity baselines
Two training-free baselines are built in, to answer *"why train sparse if
H2O/StreamingLLM sparsify for free?"* Run them on the **dense** checkpoint with
`--force-sparse-layers all` and compare against your resampled model at matched
budgets.

**H2O (the expected baseline — token-level Heavy-Hitter Oracle):**
```bash
python3 -m eval.sparse_eval \
  --checkpoints /path/checkpoints/dense/checkpoint-XXXX \
  --tokenizer-path /path/qwen3_06b_base \
  --deploy-pattern h2o \
  --deploy-sparsity dense 64 128 256 512 \
  --h2o-recent 32 \
  --eval-len 4096 --batch-size 1 \
  --tsv-output eval/results/e4_h2o.tsv
```
For `--deploy-pattern h2o`, each `--deploy-sparsity` value is the **per-query KV
token budget** (heavy hitters + `--h2o-recent` recent tokens), *not* a block
count. `dense` is the full-attention reference.

**StreamingLLM (positional sink+local, the weaker baseline):**
```bash
python3 -m eval.sparse_eval \
  --checkpoints /path/checkpoints/dense/checkpoint-XXXX \
  --tokenizer-path /path/qwen3_06b_base \
  --deploy-pattern streaming --force-sparse-layers all \
  --deploy-sparsity 1 2 4 --eval-len 8192 --mask-mode fixed \
  --tsv-output eval/results/e4_streaming.tsv
```

**Caveats (put these in the paper):**
- H2O is natively a *decode-time KV-eviction* method; here its **selection policy**
  is applied in a single teacher-forced pass (recent window + top heavy hitters by
  accumulated attention). Frame it as "H2O's policy in our eval setting," not "we
  ran H2O decode."
- The H2O path materialises the full O(T²) attention matrix per head (it loops over
  heads to cap memory), so use a smaller `--eval-len` (2048-4096) and `--batch-size 1`.
- **H2O / Quest do dynamic, content-aware eviction; StreamingLLM is positional.**
  Quest (query-aware page selection) is not implemented — it needs a runtime
  page-relevance selector, separate from this masking path.

### Reporting
For every (train config × deploy sparsity) cell, report quality **and**
efficiency (throughput / KV-cache memory / latency), not just perplexity, so the
quality–efficiency Pareto frontier is explicit. `sparse_eval.py` emits
`perplexity`, `avg_nll`, and `realized_block_density` per cell to JSON + TSV.

By default, the runner now expands these tasks using the hardcoded `TASK_FEWSHOT_CONFIG` matrix in [run_benchmarks.py](run_benchmarks.py):

```python
TASK_FEWSHOT_CONFIG = {
  # Local / commonsense
  "mmlu": [0, 5],
  "hellaswag": [0, 10],
  "arc_easy": [0, 25],
  "arc_challenge": [0, 25],
  "piqa": [0],
  # Tier 1: long-range / sensitive
  "lambada_openai": [0],
  "lambada_standard": [0],
  "wikitext": [0],
  # Tier 2: long-range / binding
  "winogrande": [0, 5],
  "race": [0],
  "boolq": [0],
  "openbookqa": [0],
}
```

Because these are the defaults, every listed task runs unless you narrow the set
with `--tasks` (for example `--tasks lambada_openai wikitext winogrande race` to run
only the long-range probes). You can still override the task list with any lm-eval
task names available in your installed harness version, and you can force a single
fewshot value for every selected task with `--fewshot`.

The TSV summary now also records `perplexity` and `word_perplexity` columns so the
perplexity-based tasks (LAMBADA, wikitext) are captured, not just accuracy tasks.

## 1. Install dependencies

```bash
cd /mloscratch/homes/navasard/sparse/SparseAtt
python3 -m pip install -r requirements.txt
```

`lm-eval` downloads benchmark datasets through Hugging Face as needed. The runner points `HF_HOME`, `HF_DATASETS_CACHE`, and `TRANSFORMERS_CACHE` at `--data-dir` so downloads stay under one cache root.

## 2. Evaluate one or more checkpoints

```bash
cd /mloscratch/homes/navasard/sparse/SparseAtt
python3 -m eval.run_benchmarks \
  --checkpoints \
    /mloscratch/homes/navasard/sparse/checkpoints/run_20260527_053212/checkpoint-50462 \
    /mloscratch/homes/navasard/sparse/checkpoints/run_20260517_023855/checkpoint-19000 \
  --label sparse_eval \
  --tokenizer-path /mloscratch/homes/navasard/qwen3_06b_base \
  --data-dir /mloscratch/homes/navasard/data/downstream_eval_cache \
  --tasks mmlu hellaswag arc_easy arc_challenge piqa \
  --device cuda \
  --dtype bf16 \
  --batch-size auto \
  --hf-export-dir /mloscratch/homes/navasard/sparse/SparseAtt/eval/results/hf_exports \
  --output /mloscratch/homes/navasard/sparse/SparseAtt/eval/results/latest.json
```

## 3. Create a historical batch-style output folder automatically

```bash
cd /mloscratch/homes/navasard/sparse/SparseAtt
python3 -m eval.run_benchmarks \
  --checkpoints /mloscratch/homes/navasard/sparse/checkpoints/run_20260527_053212/checkpoint-50000 \
  --label sparse_only \
  --tasks mmlu hellaswag arc_easy arc_challenge piqa \
  --fewshot 0 \
  --batch-root /mloscratch/homes/navasard/sparse/SparseAtt/eval/results
```

This creates a new folder like:

```text
eval/results/batch_YYYYMMDD_HHMMSS/
  evals.tsv
  raw_json/
    sparse_only_mmlu_0shot.json
    sparse_only_hellaswag_0shot.json
    ...
  hf_exports/
    sparse_only_mmlu_0shot/
    sparse_only_hellaswag_0shot/
    ...
  offload/
    sparse_only_mmlu_0shot/
    sparse_only_hellaswag_0shot/
    ...
```

## Notes

- The runner imports the harness as `import lm_eval` and evaluates through `lm_eval.simple_evaluate` with `model="hf"`.
- `model_args` is built as a string containing the exported checkpoint bundle path, the tokenizer/base-model path, and the requested dtype.
- Checkpoints are exported in dense mode for stable benchmark evaluation.
  **This is exactly why this lm-eval suite is dense-deploy only.** The
  sparse-deploy elasticity matrix (E1/E2/E4 above) is run with the separate
  **`eval/sparse_eval.py`** runner, which reconfigures a checkpoint to a
  configurable deploy `num_random_blocks` and reports perplexity over packed
  long-context windows.
- `--fewshot` defaults to `5` and `--batch-size` defaults to `auto`.
- `--limit` is useful for smoke tests before a full run.
- `--output` writes the full lm-eval results dictionary as pretty-printed JSON for reporting.
- If `--fewshot` is omitted, the runner expands one evaluation per configured task/fewshot pair from `TASK_FEWSHOT_CONFIG`.
- `--tsv-output` writes a batch-style summary table with columns `label`, `checkpoint`, `task`, `fewshot`, `status`, `acc`, `acc_norm`, and `json_path`.
- If `--output` points into a `raw_json/` directory, the TSV defaults to `../evals.tsv` so repeated single-run invocations can build the same layout as the historical batch result folders.
- `--batch-root` creates a new `batch_<timestamp>` directory automatically and writes one JSON file per `(checkpoint, task, fewshot)` entry under `raw_json/`, matching the historical batch layout more closely.