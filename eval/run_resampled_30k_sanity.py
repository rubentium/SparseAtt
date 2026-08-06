#!/usr/bin/env python3
"""Rerun suspicious 8k-trained Resampled-to-30k top-k evaluations."""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path


BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
PYTHON = "/mloscratch/homes/navasard/conda/bin/python3.13"
TOKENIZER = "/mloscratch/homes/navasard/qwen3_06b_base"
OUTPUT = REPO / "eval/results/RESAMPLED_30K_SANITY_20260722"
LOGS = OUTPUT / "logs"
CHECKPOINTS = {
    "dense": BASE / "checkpoints/run_20260523_215035/checkpoint-46000",
    "resampled": BASE / "checkpoints/run_20260527_053212/checkpoint-46000",
    "mixed": BASE
    / "checkpoints/l8k1_2b_mixed/run_20260715_234103/checkpoint-50462",
}
DATASETS = {
    "fineweb": "/mloscratch/homes/navasard/data/fineweb_val_seed42",
    "pg19": "/mloscratch/homes/navasard/data/pg19_ood_windows",
    "arxiv": "/mloscratch/homes/navasard/data/arxiv_ood_windows",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="0,1,2,3")
    args = parser.parse_args()
    gpus = [int(value) for value in args.gpus.split(",")]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    jobs = []
    for arm, checkpoint in CHECKPOINTS.items():
        if not checkpoint.is_dir():
            raise SystemExit(f"Missing checkpoint: {checkpoint}")
        for dataset, data_path in DATASETS.items():
            output = OUTPUT / f"ppl_30k_topk_{arm}_{dataset}.tsv"
            jobs.append(
                {
                    "name": f"ppl_30k_topk_{arm}_{dataset}",
                    "output": output,
                    "command": [
                        PYTHON,
                        "eval/moba_eval.py",
                        "--mode",
                        "ppl",
                        "--checkpoint",
                        str(checkpoint),
                        "--tokenizer-path",
                        TOKENIZER,
                        "--label",
                        f"30k_sanity_{arm}",
                        "--top-k",
                        "240",
                        "120",
                        "60",
                        "--eval-len",
                        "30720",
                        "--block-size",
                        "128",
                        "--batch-size",
                        "1",
                        "--pretokenized-dir",
                        data_path,
                        "--max-windows",
                        "12",
                        "--tsv-output",
                        str(output),
                    ],
                }
            )

    pending = [
        job
        for job in jobs
        if not job["output"].is_file() or job["output"].stat().st_size == 0
    ]
    running = {}
    environment = dict(
        os.environ,
        PYTHONUSERBASE="/mloscratch/homes/navasard/pylibs",
        HF_HOME="/mloscratch/homes/navasard/hf_cache",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )

    while pending or running:
        for gpu in list(running):
            job, process, handle = running[gpu]
            if process.poll() is None:
                continue
            handle.close()
            complete = job["output"].is_file() and job["output"].stat().st_size > 0
            print(
                f"DONE gpu{gpu} {job['name']} rc={process.returncode} "
                f"output={complete}",
                flush=True,
            )
            if not complete:
                raise SystemExit(f"Evaluation failed: {job['name']}")
            del running[gpu]

        for gpu in gpus:
            if gpu in running or not pending:
                continue
            job = pending.pop(0)
            handle = open(LOGS / f"{job['name']}.log", "w")
            process = subprocess.Popen(
                job["command"],
                cwd=REPO,
                env=dict(environment, CUDA_VISIBLE_DEVICES=str(gpu)),
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
            running[gpu] = (job, process, handle)
            print(f"START gpu{gpu} {job['name']}", flush=True)
        time.sleep(5)

    print(f"COMPLETE jobs={len(jobs)} failed=[]", flush=True)


if __name__ == "__main__":
    main()
