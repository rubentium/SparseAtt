#!/usr/bin/env python3
"""Complete missing 365M 8k-trained content-top-k PPL cells."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path


BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
CHECKPOINTS = {
    "dense": BASE
    / "checkpoints/l8k365m_dense/run_20260707_034553/checkpoint-44000",
    "fixed": BASE
    / "checkpoints/l8k365m_fixed_s1/run_20260707_034557/checkpoint-44000",
    "resampled": BASE
    / "checkpoints/l8k365m_resampled/run_20260707_034554/checkpoint-44000",
    "moba": BASE
    / "checkpoints/l8k365m_moba/run_20260709_041217/checkpoint-44000",
}
DATASETS = {
    "fineweb": Path("/mloscratch/homes/navasard/data/fineweb_val_seed42"),
    "pg19": Path("/mloscratch/homes/navasard/data/pg19_ood_windows"),
    "arxiv": Path("/mloscratch/homes/navasard/data/arxiv_ood_windows"),
}
TOKENIZER = Path("/mloscratch/homes/navasard/qwen3_06b_base")
PYTHON = Path("/mloscratch/homes/navasard/conda/bin/python3.13")
OUTPUT = REPO / "eval/results/COMPLETE_365M_TOPK_ROW_20260726"
SETTINGS = {
    16_384: {"budgets": (128, 64, 32, 16, 8), "windows": 24, "batch": 2},
    30_720: {"budgets": (240, 120, 60, 30, 15), "windows": 12, "batch": 1},
}


def required_cells() -> list[tuple[str, int, str]]:
    cells = [
        ("dense", length, dataset)
        for length in SETTINGS
        for dataset in DATASETS
    ]
    for arm in ("fixed", "resampled", "moba"):
        cells.extend(
            [
                (arm, 16_384, "fineweb"),
                (arm, 30_720, "fineweb"),
                (arm, 30_720, "pg19"),
            ]
        )
    return cells


def build_jobs() -> list[dict]:
    jobs = []
    for arm, length, dataset in required_cells():
        length_label = f"{length // 1024}k"
        name = f"ppl_365m_8k_{arm}_moba_{length_label}_{dataset}"
        output = OUTPUT / "ppl" / f"{name}.tsv"
        settings = SETTINGS[length]
        command = [
            str(PYTHON),
            "eval/moba_eval.py",
            "--mode",
            "ppl",
            "--checkpoint",
            str(CHECKPOINTS[arm]),
            "--tokenizer-path",
            str(TOKENIZER),
            "--label",
            f"365m_8k_{arm}_at{length_label}",
            "--top-k",
            *map(str, settings["budgets"]),
            "--eval-len",
            str(length),
            "--block-size",
            "128",
            "--batch-size",
            str(settings["batch"]),
            "--pretokenized-dir",
            str(DATASETS[dataset]),
            "--max-windows",
            str(settings["windows"]),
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
                "arm": arm,
                "length": length,
                "dataset": dataset,
                "checkpoint": str(CHECKPOINTS[arm]),
                "command": command,
                "output": str(output),
                "log": str(OUTPUT / "logs" / f"{name}.log"),
            }
        )
    return jobs


def complete(job: dict) -> bool:
    output = Path(job["output"])
    return output.is_file() and output.stat().st_size > 20


def gpu_free(gpu: int, threshold_mib: int) -> bool:
    try:
        used = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                "-i",
                str(gpu),
            ],
            text=True,
        ).strip()
        return int(used) < threshold_mib
    except (OSError, subprocess.CalledProcessError, ValueError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--mem-free-mib", type=int, default=3000)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    jobs = build_jobs()
    gpus = [int(value) for value in args.gpus.split(",")]
    logs = OUTPUT / "logs"
    claims = OUTPUT / ".claims"
    for directory in (OUTPUT, logs, claims):
        directory.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "manifest.json").write_text(
        json.dumps({"jobs": jobs}, indent=2) + "\n"
    )

    required = [REPO, TOKENIZER, *CHECKPOINTS.values(), *DATASETS.values()]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise SystemExit(f"Required paths are missing: {missing}")

    if args.dry_run:
        print(f"staged jobs={len(jobs)} complete={sum(map(complete, jobs))}")
        return

    environment = dict(
        os.environ,
        HF_HOME="/mloscratch/homes/navasard/hf_cache",
        PYTHONUSERBASE="/mloscratch/homes/navasard/pylibs",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    attempts: dict[str, int] = {}
    running: dict[int, tuple[dict, subprocess.Popen, object]] = {}

    def log(message: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)

    def claim_next() -> dict | None:
        for job in jobs:
            if complete(job) or attempts.get(job["name"], 0) >= args.max_attempts:
                continue
            claim = claims / job["name"]
            try:
                claim.mkdir()
            except FileExistsError:
                continue
            return job
        return None

    log(f"staged jobs={len(jobs)} gpus={gpus}")
    while True:
        for gpu in list(running):
            job, process, handle = running[gpu]
            if process.poll() is None:
                continue
            handle.close()
            succeeded = complete(job)
            log(
                f"DONE gpu{gpu} {job['name']} "
                f"rc={process.returncode} output={succeeded}"
            )
            if not succeeded:
                try:
                    (claims / job["name"]).rmdir()
                except OSError:
                    pass
            del running[gpu]

        for gpu in (gpu for gpu in gpus if gpu not in running):
            if not gpu_free(gpu, args.mem_free_mib):
                continue
            job = claim_next()
            if job is None:
                continue
            attempts[job["name"]] = attempts.get(job["name"], 0) + 1
            handle = Path(job["log"]).open("w")
            process = subprocess.Popen(
                job["command"],
                cwd=REPO,
                env=dict(environment, CUDA_VISIBLE_DEVICES=str(gpu)),
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
            running[gpu] = (job, process, handle)
            log(f"START gpu{gpu} {job['name']}")

        remaining = [
            job
            for job in jobs
            if not complete(job)
            and attempts.get(job["name"], 0) < args.max_attempts
        ]
        if not running and not remaining:
            break
        time.sleep(5)

    failed = [job["name"] for job in jobs if not complete(job)]
    log(f"COMPLETE done={len(jobs) - len(failed)}/{len(jobs)} failed={failed}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
