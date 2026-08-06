#!/usr/bin/env python3
"""Resumable held-out selector evaluation on matched 1.2B checkpoints."""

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
PG19 = Path("/mloscratch/homes/navasard/data/pg19_ood_windows")
OUTPUT = REPO / "eval/results/HELDOUT_SELECTORS_1P2B_20260725"
LOGS = OUTPUT / "logs"
CLAIMS = OUTPUT / ".claims"
MANIFEST = OUTPUT / "manifest.json"
ARMS = {
    "dense": CHECKPOINTS / "run_20260523_215035/checkpoint-46000",
    "mixed": CHECKPOINTS
    / "l8k1_2b_mixed/run_20260715_234103/checkpoint-50462",
}
LENGTHS = {
    8192: {"budgets": [8, 16, 32], "windows": 48},
    16384: {"budgets": [16, 32, 64], "windows": 24},
    30720: {"budgets": [30, 60, 120], "windows": 12},
}
SELECTORS = ("h2o", "sink_local")
DEPTHS = ("0.1", "0.3", "0.5", "0.7", "0.9")


def job(name: str, command: list[object], output: Path):
    return {
        "name": name,
        "command": [str(value) for value in command],
        "output": str(output),
        "log": str(LOGS / f"{name}.log"),
    }


def selector_command(
    *,
    mode: str,
    selector: str,
    checkpoint: Path,
    label: str,
    budgets: list[int],
    length: int,
    output: Path,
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
    return command


def build_jobs():
    jobs = []
    for arm, checkpoint in ARMS.items():
        for length, settings in LENGTHS.items():
            block_count = length // 128
            configurations = [
                ("dense", [block_count]),
                *((selector, settings["budgets"]) for selector in SELECTORS),
            ]
            for selector, budgets in configurations:
                prefix = f"1p2b_{arm}_{selector}_{length // 1024}k"

                ppl_output = OUTPUT / "ppl" / f"{prefix}_pg19.tsv"
                ppl_command = selector_command(
                    mode="ppl",
                    selector=selector,
                    checkpoint=checkpoint,
                    label=f"1p2b_{arm}",
                    budgets=budgets,
                    length=length,
                    output=ppl_output,
                )
                ppl_command.extend(
                    [
                        "--pretokenized-dir",
                        PG19,
                        "--max-windows",
                        settings["windows"],
                    ]
                )
                jobs.append(job(f"ppl_{prefix}_pg19", ppl_command, ppl_output))

                ruler_output = OUTPUT / "ruler" / f"{prefix}_multikey.tsv"
                ruler_command = selector_command(
                    mode="ruler",
                    selector=selector,
                    checkpoint=checkpoint,
                    label=f"1p2b_{arm}",
                    budgets=budgets,
                    length=length,
                    output=ruler_output,
                )
                ruler_command.extend(
                    [
                        "--task",
                        "niah_multikey",
                        "--depths",
                        *DEPTHS,
                        "--n-per-depth",
                        20,
                        "--example-seed",
                        42,
                    ]
                )
                jobs.append(
                    job(f"ruler_{prefix}_multikey", ruler_command, ruler_output)
                )

                passkey_output = OUTPUT / "passkey" / f"{prefix}.tsv"
                passkey_command = selector_command(
                    mode="passkey",
                    selector=selector,
                    checkpoint=checkpoint,
                    label=f"1p2b_{arm}",
                    budgets=budgets,
                    length=length,
                    output=passkey_output,
                )
                passkey_command.extend(
                    [
                        "--depths",
                        *DEPTHS,
                        "--n-per-depth",
                        20,
                        "--example-seed",
                        42,
                    ]
                )
                jobs.append(job(f"passkey_{prefix}", passkey_command, passkey_output))
    return jobs


def gpu_free(gpu: int, threshold_mib: int):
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
    parser.add_argument("--mem-free-mib", type=int, default=3000)
    parser.add_argument("--stale-min", type=int, default=180)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    gpus = [int(value) for value in args.gpus.split(",")]
    for directory in (OUTPUT, LOGS, CLAIMS):
        directory.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs()
    required = [REPO, TOKENIZER, PG19, *ARMS.values()]
    missing = [str(path) for path in required if not path.exists()]
    MANIFEST.write_text(
        json.dumps(
            {
                "generated_at": time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                ),
                "job_count": len(jobs),
                "selectors": list(SELECTORS),
                "h2o_recent_fraction": 0.5,
                "sink_blocks": 1,
                "budget_fractions": [0.125, 0.25, 0.5],
                "primary_metrics": [
                    "mean_relative_degradation",
                    "worst_case_relative_degradation",
                    "budget_curve_area",
                    "selector_to_selector_variance",
                ],
                "relative_degradation": {
                    "perplexity": "(sparse_ppl - dense_ppl) / abs(dense_ppl)",
                    "accuracy": "(dense_accuracy - sparse_accuracy) / abs(dense_accuracy)",
                },
                "success_criterion": (
                    "Mixed has lower mean and worst-case degradation than Dense "
                    "across both held-out selector families, budgets, and lengths."
                ),
                "lengths": LENGTHS,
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

    attempts = {}
    running = {}
    stale_seconds = args.stale_min * 60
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
