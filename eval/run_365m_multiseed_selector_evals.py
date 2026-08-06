#!/usr/bin/env python3
"""Resumable four-GPU selector evaluation for completed 365M seeds."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path


BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
CHECKPOINTS = BASE / "checkpoints"
TOKENIZER = Path("/mloscratch/homes/navasard/qwen3_06b_base")
PYTHON = Path("/mloscratch/homes/navasard/conda/bin/python3.13")
OUTPUT = REPO / "eval/results/MULTISEED_365M_SELECTORS_20260725"
LOGS = OUTPUT / "logs"
CLAIMS = OUTPUT / ".claims"
MANIFEST = OUTPUT / "manifest.json"
DATASETS = {
    "fineweb": Path("/mloscratch/homes/navasard/data/fineweb_val_seed42"),
    "pg19": Path("/mloscratch/homes/navasard/data/pg19_ood_windows"),
    "arxiv": Path("/mloscratch/homes/navasard/data/arxiv_ood_windows"),
}


def checkpoint(arm: str, seed: int) -> Path:
    matches = sorted(
        (CHECKPOINTS / f"l8k365m_{arm}_seed{seed}").glob(
            "run_*/checkpoint-44000"
        )
    )
    if not matches:
        return CHECKPOINTS / f"missing-{arm}-seed{seed}"
    return matches[-1]


def build_jobs() -> list[dict[str, object]]:
    jobs = []
    for arm in ("dense", "mixed"):
        for seed in range(43, 47):
            saved = checkpoint(arm, seed)
            for selector in ("quest", "sliding"):
                for dataset_name, dataset in DATASETS.items():
                    name = (
                        f"ppl_365m_{arm}_s{seed}_{selector}_30k_{dataset_name}"
                    )
                    output = OUTPUT / "ppl" / f"{name}.tsv"
                    command = [
                        str(PYTHON),
                        "eval/selector_eval.py",
                        "--mode",
                        "ppl",
                        "--selector",
                        selector,
                        "--checkpoint",
                        str(saved),
                        "--tokenizer-path",
                        str(TOKENIZER),
                        "--label",
                        f"365m_{arm}_s{seed}",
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
                        "--pretokenized-dir",
                        str(dataset),
                        "--max-windows",
                        "12",
                        "--device",
                        "cuda",
                        "--dtype",
                        "bf16",
                        "--compile",
                        "--tsv-output",
                        str(output),
                    ]
                    jobs.append(
                        {
                            "name": name,
                            "command": command,
                            "output": str(output),
                            "log": str(LOGS / f"{name}.log"),
                        }
                    )
    return jobs


def gpu_free(gpu: int, threshold_mib: int) -> bool:
    try:
        value = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                "-i",
                str(gpu),
            ],
            text=True,
        ).strip()
        return int(value) < threshold_mib
    except (OSError, subprocess.CalledProcessError, ValueError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--mem-free-mib", type=int, default=3000)
    parser.add_argument("--stale-min", type=int, default=180)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    gpus = [int(value) for value in args.gpus.split(",")]
    for directory in (OUTPUT, LOGS, CLAIMS):
        directory.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs()
    required = [
        REPO,
        TOKENIZER,
        *DATASETS.values(),
        *(Path(item["command"][7]) for item in jobs),
    ]
    missing = sorted({str(path) for path in required if not path.exists()})
    MANIFEST.write_text(
        json.dumps(
            {
                "generated_at": time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                ),
                "job_count": len(jobs),
                "gpus": gpus,
                "missing_paths": missing,
                "jobs": jobs,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"staged jobs={len(jobs)} missing_paths={len(missing)}", flush=True)
    if args.dry_run:
        return
    if missing:
        raise SystemExit("Required paths are missing; inspect manifest.json")

    stale_seconds = args.stale_min * 60
    attempts: dict[str, int] = {}
    running = {}
    environment = dict(
        os.environ,
        PYTHONUSERBASE="/mloscratch/homes/navasard/pylibs",
        HF_HOME="/mloscratch/homes/navasard/hf_cache",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        TOKENIZERS_PARALLELISM="false",
    )

    def complete(item: dict[str, object]) -> bool:
        path = Path(item["output"])
        return path.is_file() and path.stat().st_size > 0

    def cleanup_stale_claims(active_names=()) -> None:
        active_names = set(active_names)
        now = time.time()
        for claim in CLAIMS.iterdir():
            if (
                claim.is_dir()
                and claim.name not in active_names
                and now - claim.stat().st_mtime > stale_seconds
            ):
                shutil.rmtree(claim)

    def actionable() -> list[dict[str, object]]:
        return [
            item
            for item in jobs
            if not complete(item)
            and attempts.get(item["name"], 0) < args.max_attempts
        ]

    cleanup_stale_claims()
    while True:
        cleanup_stale_claims(
            item["name"] for item, _, _ in running.values()
        )
        for gpu in list(running):
            item, process, handle = running[gpu]
            if process.poll() is None:
                continue
            handle.close()
            succeeded = process.returncode == 0 and complete(item)
            print(
                f"[{time.strftime('%H:%M:%S')}] DONE gpu{gpu} "
                f"{item['name']} rc={process.returncode} output={succeeded}",
                flush=True,
            )
            if not succeeded:
                shutil.rmtree(CLAIMS / item["name"], ignore_errors=True)
            del running[gpu]

        for gpu in [value for value in gpus if value not in running]:
            if not gpu_free(gpu, args.mem_free_mib):
                continue
            item = next(
                (
                    candidate
                    for candidate in actionable()
                    if not (CLAIMS / candidate["name"]).exists()
                ),
                None,
            )
            if item is None:
                continue
            (CLAIMS / item["name"]).mkdir()
            attempts[item["name"]] = attempts.get(item["name"], 0) + 1
            Path(item["output"]).parent.mkdir(parents=True, exist_ok=True)
            handle = open(item["log"], "a", encoding="utf-8")
            process = subprocess.Popen(
                item["command"],
                cwd=REPO,
                env=dict(environment, CUDA_VISIBLE_DEVICES=str(gpu)),
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
            running[gpu] = (item, process, handle)
            print(
                f"[{time.strftime('%H:%M:%S')}] START gpu{gpu} "
                f"{item['name']} attempt={attempts[item['name']]}",
                flush=True,
            )

        remaining = actionable()
        if not running and not remaining:
            break
        time.sleep(5)

    failed = [item["name"] for item in jobs if not complete(item)]
    print(
        f"finished complete={len(jobs) - len(failed)}/{len(jobs)} "
        f"failed={len(failed)}",
        flush=True,
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
