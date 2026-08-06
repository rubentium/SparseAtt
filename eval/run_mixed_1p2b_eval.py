#!/usr/bin/env python3
"""Run the full 8k evaluation battery for the final 1.2B mixed checkpoint."""

from __future__ import annotations

import argparse
import os
import queue
import subprocess
import threading
import time
from pathlib import Path


BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
PYTHON = "/mloscratch/homes/navasard/conda/bin/python3.13"
CHECKPOINT = (
    BASE
    / "checkpoints/l8k1_2b_mixed/run_20260715_234103/checkpoint-50462"
)
TOKENIZER = "/mloscratch/homes/navasard/qwen3_06b_base"
OUTPUT = REPO / "eval/results/L1_2B_BATTERY"
LOGS = OUTPUT / "logs"
DEPLOY = ["dense", "31", "16", "8", "4"]
DEPTHS = ["0.1", "0.3", "0.5", "0.7", "0.9"]
DATASETS = {
    "fineweb": "/mloscratch/homes/navasard/data/fineweb_val_seed42",
    "pg19": "/mloscratch/homes/navasard/data/pg19_ood_windows",
    "arxiv": "/mloscratch/homes/navasard/data/arxiv_ood_windows",
}


def build_jobs(sample_count: str):
    jobs = []

    def add(name: str, command: list[str], output: Path):
        jobs.append((name, command, output))

    passkey_output = OUTPUT / "passkey_8k_mixed.tsv"
    add(
        "passkey_8k_mixed",
        [
            PYTHON,
            "eval/passkey_eval.py",
            "--checkpoint",
            str(CHECKPOINT),
            "--label",
            "8k_mixed",
            "--tokenizer-path",
            TOKENIZER,
            "--deploy-sparsity",
            *DEPLOY,
            "--depths",
            *DEPTHS,
            "--n-per-depth",
            sample_count,
            "--batch-size",
            "8",
            "--eval-len",
            "8192",
            "--block-size",
            "128",
            "--mask-mode",
            "resampled",
            "--device",
            "cuda",
            "--tsv-output",
            str(passkey_output),
        ],
        passkey_output,
    )

    for mask_mode in ("resampled", "fixed"):
        for dataset, data_path in DATASETS.items():
            output = OUTPUT / f"ppl_8k_mixed_{mask_mode}_{dataset}.tsv"
            add(
                f"ppl_8k_mixed_{mask_mode}_{dataset}",
                [
                    PYTHON,
                    "-m",
                    "eval.sparse_eval",
                    "--checkpoints",
                    str(CHECKPOINT),
                    "--tokenizer-path",
                    TOKENIZER,
                    "--deploy-sparsity",
                    *DEPLOY,
                    "--eval-len",
                    "8192",
                    "--block-size",
                    "128",
                    "--mask-mode",
                    mask_mode,
                    "--pretokenized-dir",
                    data_path,
                    "--max-windows",
                    "48",
                    "--mask-seed",
                    "1234",
                    "--batch-size",
                    "4",
                    "--tsv-output",
                    str(output),
                ],
                output,
            )

    for task in ("niah_multikey", "niah_multivalue", "vt"):
        output = OUTPUT / f"ruler_8k_{task}_mixed.tsv"
        add(
            f"ruler_8k_{task}_mixed",
            [
                PYTHON,
                "eval/ruler_eval.py",
                "--checkpoint",
                str(CHECKPOINT),
                "--label",
                "8k_mixed",
                "--task",
                task,
                "--tokenizer-path",
                TOKENIZER,
                "--deploy-sparsity",
                *DEPLOY,
                "--depths",
                *DEPTHS,
                "--n-per-depth",
                sample_count,
                "--batch-size",
                "8",
                "--eval-len",
                "8192",
                "--block-size",
                "128",
                "--mask-mode",
                "resampled",
                "--device",
                "cuda",
                "--tsv-output",
                str(output),
            ],
            output,
        )

    h2o_output = OUTPUT / "kv_h2o_8k_mixed.tsv"
    add(
        "kv_h2o_8k_mixed",
        [
            PYTHON,
            "-m",
            "eval.sparse_eval",
            "--checkpoints",
            str(CHECKPOINT),
            "--tokenizer-path",
            TOKENIZER,
            "--deploy-pattern",
            "h2o",
            "--deploy-sparsity",
            "2048",
            "1024",
            "512",
            "256",
            "--eval-len",
            "4096",
            "--block-size",
            "128",
            "--force-sparse-layers",
            "all",
            "--pretokenized-dir",
            DATASETS["fineweb"],
            "--max-windows",
            "32",
            "--batch-size",
            "1",
            "--tsv-output",
            str(h2o_output),
        ],
        h2o_output,
    )

    stream_output = OUTPUT / "kv_stream_8k_mixed.tsv"
    add(
        "kv_stream_8k_mixed",
        [
            PYTHON,
            "-m",
            "eval.sparse_eval",
            "--checkpoints",
            str(CHECKPOINT),
            "--tokenizer-path",
            TOKENIZER,
            "--deploy-pattern",
            "streaming",
            "--deploy-sparsity",
            "31",
            "16",
            "8",
            "4",
            "--eval-len",
            "8192",
            "--block-size",
            "128",
            "--force-sparse-layers",
            "all",
            "--pretokenized-dir",
            DATASETS["fineweb"],
            "--max-windows",
            "32",
            "--tsv-output",
            str(stream_output),
        ],
        stream_output,
    )
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--n", default="100")
    args = parser.parse_args()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    pending = queue.Queue()
    jobs = build_jobs(args.n)
    for job in jobs:
        if not job[2].is_file() or job[2].stat().st_size == 0:
            pending.put(job)

    lock = threading.Lock()

    def write(message: str):
        with lock:
            print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)

    def worker(gpu: str):
        while True:
            try:
                name, command, output = pending.get_nowait()
            except queue.Empty:
                return
            log_path = LOGS / f"{name}.log"
            success = False
            for attempt in range(1, 4):
                write(f"START gpu{gpu} {name} try{attempt}")
                environment = os.environ.copy()
                environment["CUDA_VISIBLE_DEVICES"] = gpu
                with log_path.open("w") as log:
                    result = subprocess.run(
                        command,
                        cwd=REPO,
                        env=environment,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                success = (
                    result.returncode == 0
                    and output.is_file()
                    and output.stat().st_size > 0
                )
                write(
                    f"DONE gpu{gpu} {name} rc={result.returncode} "
                    f"{'ok' if success else 'NO-TSV'}"
                )
                if success:
                    break
            pending.task_done()

    threads = [
        threading.Thread(target=worker, args=(gpu.strip(),), daemon=False)
        for gpu in args.gpus.split(",")
    ]
    write(f"jobs={len(jobs)} pending={pending.qsize()} gpus={args.gpus}")
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    write("MIXED 1.2B EVAL BATTERY COMPLETE")


if __name__ == "__main__":
    main()
