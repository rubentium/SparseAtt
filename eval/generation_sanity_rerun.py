#!/usr/bin/env python3
"""Rerun the selected-temperature generation checks after fixing KV-cache masking."""
from __future__ import annotations

import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path("/mloscratch/homes/navasard/sparse/SparseAtt")
PY = "/mloscratch/homes/navasard/conda/bin/python3.13"
TOK = "/mloscratch/homes/navasard/qwen3_06b_base"
OUT = REPO / "eval/results/BOUNDED_TEMPERATURE_VALIDATION_20260907/generation_cachefixed"

MODELS = {
    "1p2b_dense_s71": ("/mloscratch/homes/navasard/sparse/checkpoints/l8k1p2b_dense_seed71/run_20260823_140253/checkpoint-50462", 0.85),
    "1p2b_mixed_s71": ("/mloscratch/homes/navasard/sparse/checkpoints/l8k1p2b_mixed_seed71/run_20260826_175205/checkpoint-50462", 0.80),
    "3b_dense": ("/mloscratch/homes/navasard/sparse/checkpoints/l8k3b_dense_60b/run_20260720_074219/checkpoint-100000", 0.85),
    "3b_mixed": ("/mloscratch/homes/navasard/sparse/checkpoints/l8k3b_mixed_60b/run_20260722_084223/checkpoint-100000", 0.80),
}


def job(label: str, checkpoint: str, tau: float, task: str, gpu: int) -> tuple[str, int]:
    out = OUT / label / f"L30720_{task}_selected.tsv"
    log = OUT / "logs" / f"{label}_{task}.log"
    out.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [PY, "eval/temperature_generation_eval_20260907.py", "--checkpoint", checkpoint,
               "--label", f"cachefixed_{label}_{task}", "--task", task,
               "--tokenizer-path", TOK, "--eval-len", "30720",
               "--attention-temperature", str(tau), "--depths", "0.1", "0.3", "0.5", "0.7", "0.9",
               "--n-per-depth", "5", "--example-seed", "0", "--device", "cuda",
               "--tsv-output", str(out)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(REPO),
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    with log.open("w") as handle:
        done = subprocess.run(command, cwd=REPO, env=env, stdout=handle, stderr=subprocess.STDOUT)
    return f"{label}/{task}", done.returncode


def main() -> None:
    jobs = [(label, ckpt, tau, task) for label, (ckpt, tau) in MODELS.items()
            for task in ("passkey", "niah_multikey")]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(job, *item, i % 4) for i, item in enumerate(jobs)]
        for future in futures:
            name, code = future.result()
            print(f"DONE {name} rc={code}", flush=True)


if __name__ == "__main__":
    main()
