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
OUTPUT = REPO / "eval/results/NATIVE30K_RANDOM_COMPLETION_20260728"
DEPTHS = ("0.1", "0.3", "0.5", "0.7", "0.9")
MODELS = {
    "365m_native_dense": {
        "checkpoint": Path(
            "/mloscratch/homes/navasard/sparse/checkpoints/"
            "l30k365m_dense/run_20260707_035752/checkpoint-11700"
        ),
        "force_sparse_layers": "all",
        "ruler": True,
    },
    "365m_native_mixed": {
        "checkpoint": Path(
            "/mloscratch/homes/navasard/sparse/checkpoints/"
            "l30k365m_mixed_seed42/run_20260720_041840/checkpoint-11700"
        ),
        "force_sparse_layers": "checkpoint",
        "ruler": True,
    },
    "1p2b_native_mixed": {
        "checkpoint": Path(
            "/mloscratch/homes/navasard/sparse/checkpoints/"
            "l30k1_2b_mixed/run_20260721_055708/checkpoint-37465"
        ),
        "force_sparse_layers": "checkpoint",
        "ruler": False,
    },
}
DATASETS = {
    "fineweb": Path("/mloscratch/homes/navasard/data/fineweb_val_seed42"),
    "pg19": Path("/mloscratch/homes/navasard/data/pg19_ood_windows"),
    "arxiv": Path("/mloscratch/homes/navasard/data/arxiv_ood_windows"),
}


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def ppl_job(label: str, model: dict, dataset: str, data_path: Path) -> dict:
    name = f"ppl_{label}_random_30k_{dataset}"
    output = OUTPUT / "ppl" / f"{name}.tsv"
    return {
        "name": name,
        "kind": "ppl",
        "output": str(output),
        "log": str(OUTPUT / "logs" / f"{name}.log"),
        "command": [
            str(PYTHON),
            "eval/sparse_eval.py",
            "--checkpoints",
            str(model["checkpoint"]),
            "--tokenizer-path",
            str(TOKENIZER),
            "--deploy-sparsity",
            "dense",
            "120",
            "60",
            "30",
            "--eval-len",
            "30720",
            "--block-size",
            "128",
            "--mask-mode",
            "resampled",
            "--deploy-pattern",
            "random",
            "--force-sparse-layers",
            str(model["force_sparse_layers"]),
            "--mask-pool-size",
            "128",
            "--mask-seed",
            "1234",
            "--sampling-seed",
            "42",
            "--pretokenized-dir",
            str(data_path),
            "--max-windows",
            "12",
            "--device",
            "cuda",
            "--dtype",
            "bf16",
            "--batch-size",
            "1",
            "--tsv-output",
            str(output),
        ],
    }


def ruler_job(label: str, model: dict) -> dict:
    name = f"ruler_{label}_random_niah_multikey_30k"
    output = OUTPUT / "ruler" / f"{name}.tsv"
    return {
        "name": name,
        "kind": "ruler",
        "output": str(output),
        "log": str(OUTPUT / "logs" / f"{name}.log"),
        "command": [
            str(PYTHON),
            "eval/ruler_eval.py",
            "--checkpoint",
            str(model["checkpoint"]),
            "--label",
            label,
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


def build_jobs() -> list[dict]:
    jobs = []
    for label, model in MODELS.items():
        for dataset, data_path in DATASETS.items():
            jobs.append(ppl_job(label, model, dataset, data_path))
        if model["ruler"]:
            jobs.append(ruler_job(label, model))
    return jobs


def output_complete(job: dict) -> bool:
    path = Path(job["output"])
    if not path.is_file() or path.stat().st_size == 0:
        return False
    expected_lines = 16 if job["kind"] == "ruler" else 5
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip()) == expected_lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="0,1,2,3")
    args = parser.parse_args()
    gpus = [value.strip() for value in args.gpus.split(",") if value.strip()]
    if not gpus:
        raise ValueError("At least one GPU is required")

    for directory in ("ppl", "ruler", "logs"):
        (OUTPUT / directory).mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT / "manifest.json"
    jobs = build_jobs()
    work: queue.Queue[dict] = queue.Queue()
    lock = threading.Lock()
    for job in jobs:
        job["status"] = "complete" if output_complete(job) else "pending"
        if job["status"] != "complete":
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
                if result.returncode == 0 and output_complete(job)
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
