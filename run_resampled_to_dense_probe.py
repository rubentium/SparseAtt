#!/usr/bin/env python3
"""Run a compact probe of Resampled-to-Dense continuation checkpoints."""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path


BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
OUTPUT = REPO / "eval/results/RESAMPLED_TO_DENSE_PROBE_20260730"
PYTHON = "/mloscratch/homes/navasard/conda/bin/python3.13"
TOKENIZER = "/mloscratch/homes/navasard/qwen3_06b_base"
PG19 = "/mloscratch/homes/navasard/data/pg19_ood_windows"
MODELS = {
    "r2d_40k": BASE / "checkpoints/run_20260601_062617/checkpoint-48000",
    "r2d_46k": BASE / "checkpoints/run_20260530_032950/checkpoint-47000",
}


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_jobs() -> list[dict]:
    jobs = []
    for label, checkpoint in MODELS.items():
        random_ppl = OUTPUT / f"ppl_16k_random_{label}_pg19.tsv"
        command = [
            PYTHON,
            "-m",
            "eval.sparse_eval",
            "--checkpoints",
            str(checkpoint),
            "--tokenizer-path",
            TOKENIZER,
            "--deploy-pattern",
            "random",
            "--deploy-sparsity",
            "dense",
            "64",
            "32",
            "16",
            "8",
            "--eval-len",
            "16384",
            "--batch-size",
            "2",
            "--pretokenized-dir",
            PG19,
            "--max-windows",
            "24",
            "--mask-mode",
            "resampled",
            "--mask-pool-size",
            "128",
            "--tsv-output",
            str(random_ppl),
        ]
        jobs.append(
            {
                "name": f"ppl_16k_random_{label}",
                "output": str(random_ppl),
                "command": command,
            }
        )

        for selector in ("quest", "sliding"):
            selector_ppl = OUTPUT / f"ppl_30k_{selector}_{label}_pg19.tsv"
            jobs.append(
                {
                    "name": f"ppl_30k_{selector}_{label}",
                    "output": str(selector_ppl),
                    "command": [
                        PYTHON,
                        "eval/selector_eval.py",
                        "--mode",
                        "ppl",
                        "--selector",
                        selector,
                        "--checkpoint",
                        str(checkpoint),
                        "--tokenizer-path",
                        TOKENIZER,
                        "--label",
                        label,
                        "--top-k",
                        "240",
                        "120",
                        "60",
                        "30",
                        "--eval-len",
                        "30720",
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
                        str(selector_ppl),
                        "--pretokenized-dir",
                        PG19,
                        "--max-windows",
                        "12",
                    ],
                }
            )

        ruler = OUTPUT / f"ruler_8k_random_{label}_multikey.tsv"
        jobs.append(
            {
                "name": f"ruler_8k_random_{label}",
                "output": str(ruler),
                "command": [
                    PYTHON,
                    "eval/ruler_eval.py",
                    "--checkpoint",
                    str(checkpoint),
                    "--label",
                    label,
                    "--task",
                    "niah_multikey",
                    "--tokenizer-path",
                    TOKENIZER,
                    "--deploy-sparsity",
                    "32",
                    "16",
                    "8",
                    "--depths",
                    "0.1",
                    "0.3",
                    "0.5",
                    "0.7",
                    "0.9",
                    "--n-per-depth",
                    "10",
                    "--eval-len",
                    "8192",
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
                    str(ruler),
                ],
            }
        )
    return jobs


def complete(job: dict) -> bool:
    path = Path(job["output"])
    return path.is_file() and path.stat().st_size > 20


def main() -> None:
    for label, checkpoint in MODELS.items():
        if not checkpoint.is_dir():
            raise SystemExit(f"Missing {label} checkpoint: {checkpoint}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "logs").mkdir(exist_ok=True)
    jobs = build_jobs()
    work: queue.Queue[dict] = queue.Queue()
    lock = threading.Lock()
    manifest = OUTPUT / "manifest.json"
    environment = dict(
        os.environ,
        PYTHONUSERBASE="/mloscratch/homes/navasard/pylibs",
        HF_HOME="/mloscratch/homes/navasard/hf_cache",
        TOKENIZERS_PARALLELISM="false",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )

    for job in jobs:
        job["status"] = "complete" if complete(job) else "pending"
        if job["status"] == "pending":
            work.put(job)

    def save() -> None:
        with lock:
            manifest.write_text(
                json.dumps(
                    {
                        "updated_at": timestamp(),
                        "models": {k: str(v) for k, v in MODELS.items()},
                        "jobs": jobs,
                    },
                    indent=2,
                )
                + "\n"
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
            save()
            log_path = OUTPUT / "logs" / f"{job['name']}.log"
            print(f"START gpu{gpu} {job['name']}", flush=True)
            with log_path.open("a") as log:
                result = subprocess.run(
                    job["command"],
                    cwd=REPO,
                    env=dict(environment, CUDA_VISIBLE_DEVICES=gpu),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            job["returncode"] = result.returncode
            job["finished_at"] = timestamp()
            job["status"] = (
                "complete"
                if result.returncode == 0 and complete(job)
                else "failed"
            )
            save()
            print(f"DONE gpu{gpu} {job['name']} {job['status']}", flush=True)
            work.task_done()

    save()
    threads = [
        threading.Thread(target=worker, args=(str(gpu),))
        for gpu in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    failed = [job["name"] for job in jobs if job["status"] != "complete"]
    print(f"finished complete={len(jobs) - len(failed)}/{len(jobs)}")
    if failed:
        raise SystemExit("Failed jobs: " + ", ".join(failed))


if __name__ == "__main__":
    main()
