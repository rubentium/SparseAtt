#!/usr/bin/env python3
"""Resumable multi-GPU dispatcher for the main-track selector evaluations."""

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
LONG_BENCH = BASE / "eval_data/longbench"
PYTHON = Path("/mloscratch/homes/navasard/conda/bin/python3.13")
OUTPUT = REPO / "eval/results/MAINTRACK_20260722"
LOGS = OUTPUT / "logs"
CLAIMS = OUTPUT / ".claims"
MANIFEST = OUTPUT / "manifest.json"

DATASETS = {
    "fineweb": Path("/mloscratch/homes/navasard/data/fineweb_val_seed42"),
    "pg19": Path("/mloscratch/homes/navasard/data/pg19_ood_windows"),
    "arxiv": Path("/mloscratch/homes/navasard/data/arxiv_ood_windows"),
}
ARMS_365M = {
    "dense": CHECKPOINTS
    / "l8k365m_dense/run_20260707_034553/checkpoint-44000",
    "fixed": CHECKPOINTS
    / "l8k365m_fixed_s1/run_20260707_034557/checkpoint-44000",
    "resampled": CHECKPOINTS
    / "l8k365m_resampled/run_20260707_034554/checkpoint-44000",
    "mixed": CHECKPOINTS
    / "l8k365m_mixed_seed42/run_20260719_234149/checkpoint-44000",
    "moba": CHECKPOINTS
    / "l8k365m_moba/run_20260709_041217/checkpoint-44000",
}
ARMS_1P2B = {
    "dense": CHECKPOINTS / "run_20260523_215035/checkpoint-46000",
    "fixed": CHECKPOINTS / "run_20260618_175928/checkpoint-46000",
    "resampled": CHECKPOINTS / "run_20260527_053212/checkpoint-46000",
    "mixed": CHECKPOINTS
    / "l8k1_2b_mixed/run_20260715_234103/checkpoint-50462",
    "moba": CHECKPOINTS
    / "l8k1_2b_moba_matched/run_20260711_083403/checkpoint-50462",
}
LENGTHS = {
    8192: {"budgets": [64, 31, 16, 8], "windows": 48},
    16384: {"budgets": [128, 64, 32, 16], "windows": 24},
    30720: {"budgets": [240, 120, 60, 30], "windows": 12},
}
LONG_BENCH_TASKS = [
    "narrativeqa",
    "qasper",
    "multifieldqa_en",
    "hotpotqa",
    "2wikimqa",
    "musique",
    "passage_retrieval_en",
]
RULER_TASKS = ["niah_multikey", "niah_multivalue", "vt"]
DEPTHS = ["0.1", "0.3", "0.5", "0.7", "0.9"]


def job(name, phase, command, output):
    return {
        "name": name,
        "phase": phase,
        "command": [str(value) for value in command],
        "output": str(output),
        "log": str(LOGS / f"{name}.log"),
    }


def selector_command(
    *,
    mode,
    selector,
    checkpoint,
    label,
    budgets,
    length,
    output,
    dataset=None,
    windows=None,
):
    command = [
        PYTHON,
        "eval/selector_eval.py",
        "--mode",
        mode,
        "--selector",
        selector,
        "--checkpoint",
        checkpoint,
        "--tokenizer-path",
        TOKENIZER,
        "--label",
        label,
        "--top-k",
        *budgets,
        "--eval-len",
        length,
        "--block-size",
        128,
        "--batch-size",
        1,
        "--device",
        "cuda",
        "--dtype",
        "bf16",
        "--compile",
        "--tsv-output",
        output,
    ]
    if dataset is not None:
        command.extend(["--pretokenized-dir", dataset])
    if windows is not None:
        command.extend(["--max-windows", windows])
    return command


def add_ppl_jobs(jobs, scale, arms, lengths, datasets):
    for arm, checkpoint in arms.items():
        for length in lengths:
            settings = LENGTHS[length]
            for dataset_name in datasets:
                data_path = DATASETS[dataset_name]
                for selector in ("quest", "sliding"):
                    name = (
                        f"ppl_{scale}_{arm}_{selector}_{length // 1024}k_"
                        f"{dataset_name}"
                    )
                    output = OUTPUT / "ppl" / f"{name}.tsv"
                    jobs.append(
                        job(
                            name,
                            "selector",
                            selector_command(
                                mode="ppl",
                                selector=selector,
                                checkpoint=checkpoint,
                                label=f"{scale}_{arm}",
                                budgets=settings["budgets"],
                                length=length,
                                output=output,
                                dataset=data_path,
                                windows=settings["windows"],
                            ),
                            output,
                        )
                    )


def build_selector_jobs(jobs):
    add_ppl_jobs(
        jobs,
        "365m",
        ARMS_365M,
        lengths=[30720],
        datasets=DATASETS,
    )
    add_ppl_jobs(
        jobs,
        "365m",
        {"mixed": ARMS_365M["mixed"]},
        lengths=[8192, 16384],
        datasets=DATASETS,
    )
    add_ppl_jobs(
        jobs,
        "1p2b",
        ARMS_1P2B,
        lengths=[30720],
        datasets=["pg19"],
    )
    add_ppl_jobs(
        jobs,
        "1p2b",
        {"mixed": ARMS_1P2B["mixed"]},
        lengths=[8192, 16384],
        datasets=DATASETS,
    )
    add_ppl_jobs(
        jobs,
        "1p2b",
        {"mixed": ARMS_1P2B["mixed"]},
        lengths=[30720],
        datasets=["fineweb", "arxiv"],
    )


def build_position_jobs(jobs):
    for scale, checkpoint in (
        ("365m", ARMS_365M["mixed"]),
        ("1p2b", ARMS_1P2B["mixed"]),
    ):
        for length, settings in LENGTHS.items():
            for selector in ("dense", "quest", "sliding"):
                budget = (
                    [length // 128]
                    if selector == "dense"
                    else [settings["budgets"][1]]
                )
                name = f"position_{scale}_mixed_{selector}_{length // 1024}k_pg19"
                output = OUTPUT / "position" / f"{name}.tsv"
                jobs.append(
                    job(
                        name,
                        "position",
                        selector_command(
                            mode="position_ppl",
                            selector=selector,
                            checkpoint=checkpoint,
                            label=f"{scale}_mixed",
                            budgets=budget,
                            length=length,
                            output=output,
                            dataset=DATASETS["pg19"],
                            windows=max(4, settings["windows"] // 4),
                        )
                        + ["--position-bins", "8"],
                        output,
                    )
                )


def build_efficiency_jobs(jobs):
    for scale, checkpoint in (
        ("365m", ARMS_365M["mixed"]),
        ("1p2b", ARMS_1P2B["mixed"]),
    ):
        for length, settings in LENGTHS.items():
            for selector in ("dense", "moba", "quest", "sliding"):
                budgets = (
                    [length // 128]
                    if selector == "dense"
                    else settings["budgets"][1:]
                )
                name = f"efficiency_{scale}_mixed_{selector}_{length // 1024}k"
                output = OUTPUT / "efficiency" / f"{name}.tsv"
                jobs.append(
                    job(
                        name,
                        "efficiency",
                        selector_command(
                            mode="efficiency",
                            selector=selector,
                            checkpoint=checkpoint,
                            label=f"{scale}_mixed",
                            budgets=budgets,
                            length=length,
                            output=output,
                            dataset=DATASETS["fineweb"],
                            windows=1,
                        )
                        + ["--warmup", "3", "--repeats", "10"],
                        output,
                    )
                )


def build_ruler_jobs(jobs):
    configurations = [
        ("365m", {"mixed": ARMS_365M["mixed"], "moba": ARMS_365M["moba"]}, 25),
        (
            "1p2b",
            {
                "dense": ARMS_1P2B["dense"],
                "mixed": ARMS_1P2B["mixed"],
                "moba": ARMS_1P2B["moba"],
            },
            50,
        ),
    ]
    for scale, arms, sample_count in configurations:
        for arm, checkpoint in arms.items():
            for selector in ("quest", "sliding"):
                for task in RULER_TASKS:
                    name = f"ruler_{scale}_{arm}_{selector}_{task}_30k"
                    output = OUTPUT / "ruler" / f"{name}.tsv"
                    command = selector_command(
                        mode="ruler",
                        selector=selector,
                        checkpoint=checkpoint,
                        label=f"{scale}_{arm}",
                        budgets=[120, 60, 30],
                        length=30720,
                        output=output,
                    )
                    command.extend(
                        [
                            "--task",
                            task,
                            "--depths",
                            *DEPTHS,
                            "--n-per-depth",
                            sample_count,
                            "--example-seed",
                            42,
                        ]
                    )
                    jobs.append(job(name, "ruler", command, output))


def build_longbench_jobs(jobs):
    for arm, checkpoint in ARMS_1P2B.items():
        for task in LONG_BENCH_TASKS:
            name = f"longbench_1p2b_{arm}_{task}"
            task_output = OUTPUT / "longbench" / arm
            output = task_output / f"1p2b_{arm}_summary.tsv"
            command = [
                PYTHON,
                "eval/longbench_eval.py",
                "--checkpoint",
                checkpoint,
                "--tokenizer-path",
                TOKENIZER,
                "--label",
                f"1p2b_{arm}",
                "--data-root",
                LONG_BENCH,
                "--tasks",
                task,
                "--max-context",
                30720,
                "--device",
                "cuda",
                "--dtype",
                "bf16",
                "--hf-export-dir",
                OUTPUT / "longbench/hf_exports" / arm,
                "--output-dir",
                task_output,
            ]
            task_marker = task_output / f"1p2b_{arm}_{task}.done"
            command.extend(["--completion-marker", task_marker])
            jobs.append(job(name, "longbench", command, task_marker))


def build_jobs(phases):
    jobs = []
    if "selector" in phases:
        build_selector_jobs(jobs)
    if "position" in phases:
        build_position_jobs(jobs)
    if "efficiency" in phases:
        build_efficiency_jobs(jobs)
    if "ruler" in phases:
        build_ruler_jobs(jobs)
    if "longbench" in phases:
        build_longbench_jobs(jobs)
    names = [item["name"] for item in jobs]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate job names in main-track manifest")
    return jobs


def gpu_free(gpu, threshold_mib):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument(
        "--phases",
        nargs="+",
        choices=["selector", "position", "efficiency", "ruler", "longbench"],
        default=["selector", "position", "efficiency", "ruler", "longbench"],
    )
    parser.add_argument("--mem-free-mib", type=int, default=3000)
    parser.add_argument("--stale-min", type=int, default=180)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    gpus = [int(value) for value in args.gpus.split(",")]
    for directory in (OUTPUT, LOGS, CLAIMS):
        directory.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs(set(args.phases))
    required_paths = [
        REPO,
        TOKENIZER,
        LONG_BENCH,
        *DATASETS.values(),
        *ARMS_365M.values(),
        *ARMS_1P2B.values(),
    ]
    missing = [str(path) for path in required_paths if not path.exists()]
    MANIFEST.write_text(
        json.dumps(
            {
                "generated_at": time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                ),
                "job_count": len(jobs),
                "phases": args.phases,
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

    def cleanup_stale_claims(active_names=()):
        active_names = set(active_names)
        now = time.time()
        for claim in CLAIMS.iterdir():
            if (
                claim.is_dir()
                and claim.name not in active_names
                and now - claim.stat().st_mtime > stale_seconds
            ):
                shutil.rmtree(claim)

    cleanup_stale_claims()

    attempts = {}
    running = {}
    environment = dict(
        os.environ,
        PYTHONUSERBASE="/mloscratch/homes/navasard/pylibs",
        HF_HOME="/mloscratch/homes/navasard/hf_cache",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        TOKENIZERS_PARALLELISM="false",
    )

    def complete(item):
        path = Path(item["output"])
        return path.is_file() and path.stat().st_size > 0

    def actionable():
        return [
            item
            for item in jobs
            if not complete(item)
            and attempts.get(item["name"], 0) < args.max_attempts
        ]

    def claim_next():
        for item in actionable():
            claim = CLAIMS / item["name"]
            try:
                claim.mkdir()
            except FileExistsError:
                continue
            return item
        return None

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
            item = claim_next()
            if item is None:
                continue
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
        print("failed jobs: " + ", ".join(failed), flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
