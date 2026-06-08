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

You can still override the task list with any lm-eval task names available in your installed harness version.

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
  --tokenizer-path /mloscratch/homes/navasard/qwen3_06b_base \
  --data-dir /mloscratch/homes/navasard/data/downstream_eval_cache \
  --tasks mmlu hellaswag arc_easy arc_challenge piqa \
  --device cuda \
  --dtype bf16 \
  --fewshot 5 \
  --batch-size auto \
  --hf-export-dir /mloscratch/homes/navasard/sparse/SparseAtt/eval/results/hf_exports \
  --output /mloscratch/homes/navasard/sparse/SparseAtt/eval/results/latest.json
```

## Notes

- The runner imports the harness as `import lm_eval` and evaluates through `lm_eval.simple_evaluate` with `model="hf"`.
- `model_args` is built as a string containing the exported checkpoint bundle path, the tokenizer/base-model path, and the requested dtype.
- Checkpoints are exported in dense mode for stable benchmark evaluation.
- `--fewshot` defaults to `5` and `--batch-size` defaults to `auto`.
- `--limit` is useful for smoke tests before a full run.
- `--output` writes the full lm-eval results dictionary as pretty-printed JSON for reporting.