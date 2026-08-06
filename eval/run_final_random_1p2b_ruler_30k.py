#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path


REPO = Path("/mloscratch/homes/navasard/sparse/SparseAtt")
PYTHON = Path("/mloscratch/homes/navasard/conda/bin/python3.13")
TOKENIZER = Path("/mloscratch/homes/navasard/qwen3_06b_base")
OUTPUT = REPO / "eval/results/FINAL_RANDOM_RULER_30K_1P2B_20260727"
DEPTHS = ("0.1", "0.3", "0.5", "0.7", "0.9")
CHECKPOINTS = {
    "8ktrained_dense": Path(
        "/mloscratch/homes/navasard/sparse/checkpoints/"
        "run_20260523_215035/checkpoint-50462"
    ),
    "8ktrained_mixed": Path(
        "/mloscratch/homes/navasard/sparse/checkpoints/"
        "l8k1_2b_mixed/run_20260715_234103/checkpoint-50462"
    ),
    "native30k_dense": Path(
        "/mloscratch/homes/navasard/sparse/checkpoints/"
        "l30k1_2b_dense/run_20260708_065119/checkpoint-37465"
    ),
    "native30k_mixed": Path(
        "/mloscratch/homes/navasard/sparse/checkpoints/"
        "l30k1_2b_mixed/run_20260721_055708/checkpoint-37465"
    ),
}


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_job(label: str, checkpoint: Path) -> dict:
    name = f"ruler_1p2b_{label}_random_niah_multikey_30k"
    output = OUTPUT / "ruler" / f"{name}.tsv"
    return {
        "name": name,
        "output": str(output),
        "log": str(OUTPUT / "logs" / f"{name}.log"),
        "command": [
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
            "120",
            "60",
            "30",
            "--depths",
            *DEPTHS,
            "--n-per-depth",
            "50",
            "--eval-len",
            "30720",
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
            "1",
            "--device",
            "cuda",
            "--dtype",
            "bf16",
            "--tsv-output",
            str(output),
        ],
    }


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
    jobs = [build_job(label, checkpoint) for label, checkpoint in CHECKPOINTS.items()]
    if len(gpus) < len(jobs):
        raise ValueError("One GPU per 30k job is required")

    (OUTPUT / "ruler").mkdir(parents=True, exist_ok=True)
    (OUTPUT / "logs").mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT / "manifest.json"
    lock = threading.Lock()

    for job, gpu in zip(jobs, gpus):
        job["gpu"] = gpu
        job["status"] = (
            "complete" if output_complete(Path(job["output"])) else "pending"
        )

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

    def worker(job: dict) -> None:
        if job["status"] == "complete":
            return
        job["status"] = "running"
        job["started_at"] = timestamp()
        save_manifest()
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = job["gpu"]
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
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

    save_manifest()
    threads = [threading.Thread(target=worker, args=(job,)) for job in jobs]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    failed = [job["name"] for job in jobs if job["status"] != "complete"]
    if failed:
        raise SystemExit(f"Incomplete jobs: {', '.join(failed)}")


if __name__ == "__main__":
    main()
