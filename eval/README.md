# SparseAtt Evaluation

This folder contains the downstream evaluation runner for SparseAtt trainer checkpoints.

The runner now uses the EleutherAI LM Evaluation Harness programmatic Python API via `lm_eval.simple_evaluate`.
SparseAtt trainer checkpoints are still accepted directly:

- `checkpoint-*/model.pt`
- `checkpoint-*/config.json`

Before each evaluation run, the script materializes a lightweight Hugging Face-compatible bundle for the requested checkpoint under `--hf-export-dir`, preserving your existing checkpoint path and tokenizer/base-model path inputs.

## Default tasks

- `mmlu`
- `hellaswag`
- `arc_easy`
- `arc_challenge`
- `piqa`

By default, the runner now expands these tasks using the hardcoded `TASK_FEWSHOT_CONFIG` matrix in [run_benchmarks.py](run_benchmarks.py):

```python
TASK_FEWSHOT_CONFIG = {
  "mmlu": [0, 5],
  "hellaswag": [0, 25],
  "arc_easy": [0, 10],
  "arc_challenge": [0, 10],
  "piqa": [0],
}
```

You can still override the task list with any lm-eval task names available in your installed harness version, and you can force a single fewshot value for every selected task with `--fewshot`.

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
- `--fewshot` defaults to `5` and `--batch-size` defaults to `auto`.
- `--limit` is useful for smoke tests before a full run.
- `--output` writes the full lm-eval results dictionary as pretty-printed JSON for reporting.
- If `--fewshot` is omitted, the runner expands one evaluation per configured task/fewshot pair from `TASK_FEWSHOT_CONFIG`.
- `--tsv-output` writes a batch-style summary table with columns `label`, `checkpoint`, `task`, `fewshot`, `status`, `acc`, `acc_norm`, and `json_path`.
- If `--output` points into a `raw_json/` directory, the TSV defaults to `../evals.tsv` so repeated single-run invocations can build the same layout as the historical batch result folders.
- `--batch-root` creates a new `batch_<timestamp>` directory automatically and writes one JSON file per `(checkpoint, task, fewshot)` entry under `raw_json/`, matching the historical batch layout more closely.