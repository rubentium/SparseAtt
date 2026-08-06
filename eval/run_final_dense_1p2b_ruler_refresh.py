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
CHECKPOINT = Path(
    "/mloscratch/homes/navasard/sparse/checkpoints/"
    "run_20260523_215035/checkpoint-50462"
)
OUTPUT = REPO / "eval/results/FINAL_DENSE_RULER_1P2B_20260727"
DEPTHS = ("0.1", "0.3", "0.5", "0.7", "0.9")


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def selector_job(selector: str, length: int, budgets: tuple[int, ...]) -> dict:
    name = f"ruler_1p2b_dense_{selector}_niah_multikey_{length // 1024}k"
    output = OUTPUT / "ruler" / f"{name}.tsv"
    return {
        "name": name,
        "output": str(output),
        "log": str(OUTPUT / "logs" / f"{name}.log"),
        "command": [
            str(PYTHON),
            "eval/selector_eval.py",
            "--mode",
            "ruler",
            "--selector",
            selector,
            "--checkpoint",
            str(CHECKPOINT),
            "--tokenizer-path",
            str(TOKENIZER),
            "--label",
            "1p2b_dense",
            "--top-k",
            *map(str, budgets),
            "--eval-len",
            str(length),
            "--block-size",
            "128",
            "--batch-size",
            "1",
            "--device",
            "cuda",
            "--dtype",
            "bf16",
            "--compile",
            "--tsv-output",
            str(output),
            "--task",
            "niah_multikey",
            "--depths",
            *DEPTHS,
            "--n-per-depth",
            "50",
            "--example-seed",
            "42",
        ],
    }


def random_job(length: int, budgets: tuple[int, ...], batch_size: int) -> dict:
    name = f"ruler_1p2b_dense_random_niah_multikey_{length // 1024}k"
    output = OUTPUT / "ruler" / f"{name}.tsv"
    return {
        "name": name,
        "output": str(output),
        "log": str(OUTPUT / "logs" / f"{name}.log"),
        "command": [
            str(PYTHON),
            "eval/ruler_eval.py",
            "--checkpoint",
            str(CHECKPOINT),
            "--label",
            "1p2b_dense",
            "--task",
            "niah_multikey",
            "--tokenizer-path",
            str(TOKENIZER),
            "--deploy-sparsity",
            *map(str, budgets),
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
            str(batch_size),
            "--device",
            "cuda",
            "--dtype",
            "bf16",
            "--tsv-output",
            str(output),
        ],
    }


def build_jobs() -> list[dict]:
    jobs = []
    for length, budgets in ((8192, (32, 16, 8)), (16384, (64, 32, 16))):
        for selector in ("quest", "sliding"):
            jobs.append(selector_job(selector, length, budgets))
    for length, budgets, batch_size in (
        (8192, (32, 16, 8), 4),
        (16384, (64, 32, 16), 2),
        (30720, (120, 60, 30), 1),
    ):
        jobs.append(random_job(length, budgets, batch_size))
    return jobs


def output_complete(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip()) == 16


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="0,1,2,3")
    args = parser.parse_args()
    gpus = [value.strip() for value in args.gpus.split(",") if value.strip()]
    if not gpus:
        raise ValueError("At least one GPU is required")

    (OUTPUT / "ruler").mkdir(parents=True, exist_ok=True)
    (OUTPUT / "logs").mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT / "manifest.json"
    jobs = build_jobs()
    work: queue.Queue[dict] = queue.Queue()
    lock = threading.Lock()

    for job in jobs:
        if output_complete(Path(job["output"])):
            job["status"] = "complete"
        else:
            job["status"] = "pending"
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
            with Path(job["log"]).open("w", encoding="utf-8") as log:
                result = subprocess.run(
                    job["command"],
                    cwd=REPO,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            job["returncode"] = result.returncode
            job["finished_at"] = timestamp()
            job["status"] = (
                "complete"
                if result.returncode == 0 and output_complete(Path(job["output"]))
                else "failed"
            )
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
        raise SystemExit(f"Incomplete jobs: {', '.join(failed)}")


if __name__ == "__main__":
    main()
