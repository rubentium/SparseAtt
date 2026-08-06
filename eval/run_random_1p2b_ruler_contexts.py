#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path


REPO = Path("/mloscratch/homes/navasard/sparse/SparseAtt")
PYTHON = Path("/mloscratch/homes/navasard/conda/bin/python3.13")
TOKENIZER = Path("/mloscratch/homes/navasard/qwen3_06b_base")
OUTPUT = REPO / "eval/results/RANDOM_RULER_1P2B_20260726"
CONFIGURATIONS = (
    (
        "8ktrained_dense",
        Path(
            "/mloscratch/homes/navasard/sparse/checkpoints/"
            "run_20260523_215035/checkpoint-46000"
        ),
        (8192, 16384, 30720),
    ),
    (
        "8ktrained_mixed",
        Path(
            "/mloscratch/homes/navasard/sparse/checkpoints/"
            "l8k1_2b_mixed/run_20260715_234103/checkpoint-50462"
        ),
        (8192, 16384, 30720),
    ),
    (
        "native30k_dense",
        Path(
            "/mloscratch/homes/navasard/sparse/checkpoints/"
            "l30k1_2b_dense/run_20260708_065119/checkpoint-37465"
        ),
        (30720,),
    ),
    (
        "native30k_mixed",
        Path(
            "/mloscratch/homes/navasard/sparse/checkpoints/"
            "l30k1_2b_mixed/run_20260721_055708/checkpoint-37465"
        ),
        (30720,),
    ),
)
LENGTH_SETTINGS = {
    8192: {"budgets": (32, 16, 8), "batch_size": 4},
    16384: {"budgets": (64, 32, 16), "batch_size": 2},
    30720: {"budgets": (120, 60, 30), "batch_size": 1},
}
DEPTHS = ("0.1", "0.3", "0.5", "0.7", "0.9")


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_jobs() -> list[dict[str, object]]:
    jobs = []
    for label, checkpoint, lengths in CONFIGURATIONS:
        for length in lengths:
            settings = LENGTH_SETTINGS[length]
            name = f"ruler_1p2b_{label}_random_niah_multikey_{length // 1024}k"
            output = OUTPUT / "ruler" / f"{name}.tsv"
            command = [
                str(PYTHON),
                "eval/ruler_eval.py",
                "--checkpoint",
                str(checkpoint),
                "--label",
                f"1p2b_{label}",
                "--task",
                "niah_multikey",
                "--tokenizer-path",
                str(TOKENIZER),
                "--deploy-sparsity",
                *map(str, settings["budgets"]),
                "--depths",
                *DEPTHS,
                "--n-per-depth",
                "50",
                "--eval-len",
                str(length),
                "--block-size",
                "128",
                "--mask-mode",
                "resampled",
                "--mask-pool-size",
                "128",
                "--mask-seed",
                "1234",
                "--example-seed",
                "42",
                "--sampling-seed",
                "42",
                "--batch-size",
                str(settings["batch_size"]),
                "--device",
                "cuda",
                "--dtype",
                "bf16",
                "--tsv-output",
                str(output),
            ]
            jobs.append(
                {
                    "name": name,
                    "label": label,
                    "eval_length": length,
                    "budgets": settings["budgets"],
                    "output": str(output),
                    "log": str(OUTPUT / "logs" / f"{name}.log"),
                    "command": command,
                    "status": "pending",
                }
            )
    return jobs


def output_complete(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip()) == 16


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="2,3")
    args = parser.parse_args()
    gpus = [value.strip() for value in args.gpus.split(",") if value.strip()]
    if not gpus:
        raise ValueError("At least one GPU is required")

    (OUTPUT / "ruler").mkdir(parents=True, exist_ok=True)
    (OUTPUT / "logs").mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT / "manifest.json"
    jobs = build_jobs()
    work: queue.Queue[dict[str, object]] = queue.Queue()
    lock = threading.Lock()

    for job in jobs:
        if output_complete(Path(str(job["output"]))):
            job["status"] = "complete"
        else:
            work.put(job)

    def save_manifest() -> None:
        with lock:
            manifest_path.write_text(
                json.dumps(
                    {
                        "suite": OUTPUT.name,
                        "updated_at": timestamp(),
                        "gpus": gpus,
                        "jobs": jobs,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

    def worker(gpu: str) -> None:
        while True:
            try:
                job = work.get_nowait()
            except queue.Empty:
                return
            job["status"] = "running"
            job["gpu"] = gpu
            job["started_at"] = timestamp()
            save_manifest()
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu
            with Path(str(job["log"])).open("w", encoding="utf-8") as log:
                result = subprocess.run(
                    list(job["command"]),
                    cwd=REPO,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            job["returncode"] = result.returncode
            job["finished_at"] = timestamp()
            if result.returncode == 0 and output_complete(Path(str(job["output"]))):
                job["status"] = "complete"
            else:
                job["status"] = "failed"
            save_manifest()
            work.task_done()

    save_manifest()
    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    failed = [job["name"] for job in jobs if job["status"] != "complete"]
    if failed:
        raise SystemExit(f"Incomplete jobs: {', '.join(map(str, failed))}")


if __name__ == "__main__":
    main()
