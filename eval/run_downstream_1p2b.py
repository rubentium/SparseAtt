#!/usr/bin/env python3
"""Resumable dense-deploy downstream suite for completed 1.2B checkpoints."""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import time
from pathlib import Path


BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
CHECKPOINTS = BASE / "checkpoints"
TOKENIZER = Path("/mloscratch/homes/navasard/qwen3_06b_base")
PYTHON = Path("/mloscratch/homes/navasard/conda/bin/python3.13")
OUT = REPO / "eval/results/L1_2B_DOWNSTREAM"
LOGS = OUT / "logs"
CLAIMS = OUT / ".claims"
MANIFEST = OUT / "manifest.json"
TSV = OUT / "evals.tsv"

ARMS = {
    "dense": CHECKPOINTS / "run_20260523_215035/checkpoint-46000",
    "fixed50": CHECKPOINTS / "run_20260618_175928/checkpoint-46000",
    "resampled50": CHECKPOINTS / "run_20260527_053212/checkpoint-46000",
    "resampled65": CHECKPOINTS / "run_20260609_063834/checkpoint-46000",
    "mixed": CHECKPOINTS
    / "l8k1_2b_mixed/run_20260715_234103/checkpoint-50462",
    "moba_matched": CHECKPOINTS
    / "l8k1_2b_moba_matched/run_20260711_083403/checkpoint-50462",
}
TASKS = [
    "mmlu",
    "hellaswag",
    "arc_easy",
    "arc_challenge",
    "piqa",
    "lambada_openai",
    "wikitext",
]


def build_jobs():
    jobs = []
    for arm, checkpoint in ARMS.items():
        for task in TASKS:
            output = OUT / "raw_json" / f"{arm}_{task}.json"
            jobs.append(
                {
                    "name": f"{arm}_{task}",
                    "arm": arm,
                    "task": task,
                    "checkpoint": str(checkpoint),
                    "output": str(output),
                    "log": str(LOGS / f"{arm}_{task}.log"),
                    "command": [
                        str(PYTHON),
                        "-m",
                        "eval.run_benchmarks",
                        "--batch-root",
                        "",
                        "--checkpoints",
                        str(checkpoint),
                        "--label",
                        arm,
                        "--tokenizer-path",
                        str(TOKENIZER),
                        "--data-dir",
                        str(BASE / "eval_data"),
                        "--tasks",
                        task,
                        "--device",
                        "cuda",
                        "--dtype",
                        "bf16",
                        "--batch-size",
                        "auto",
                        "--output",
                        str(output),
                        "--tsv-output",
                        str(TSV),
                        "--hf-export-dir",
                        str(OUT / "hf_exports" / arm),
                    ],
                }
            )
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
    parser.add_argument("--mem-free-mib", type=int, default=3000)
    parser.add_argument("--stale-min", type=int, default=180)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    CLAIMS.mkdir(parents=True, exist_ok=True)
    (OUT / "raw_json").mkdir(parents=True, exist_ok=True)
    jobs = build_jobs()
    missing = [
        str(path) for path in [*ARMS.values(), TOKENIZER] if not path.exists()
    ]
    MANIFEST.write_text(
        json.dumps(
            {
                "generated_at": time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                ),
                "job_count": len(jobs),
                "tasks": TASKS,
                "arms": {key: str(value) for key, value in ARMS.items()},
                "missing_paths": missing,
                "jobs": jobs,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"staged downstream jobs={len(jobs)} missing_paths={len(missing)}")
    if args.dry_run:
        return
    if missing:
        raise SystemExit("Required paths are missing; inspect manifest.json")

    by_name = {item["name"]: item for item in jobs}
    now = time.time()
    for claim_path in glob.glob(str(CLAIMS / "*")):
        item = by_name.get(Path(claim_path).name)
        if item and Path(item["output"]).exists():
            continue
        if now - Path(claim_path).stat().st_mtime > args.stale_min * 60:
            try:
                Path(claim_path).rmdir()
            except OSError:
                pass

    pending = [
        item
        for item in jobs
        if not Path(item["output"]).is_file()
        or Path(item["output"]).stat().st_size == 0
    ]
    attempts = {}
    running = {}
    gpus = [int(value) for value in args.gpus.split(",") if value]
    environment = dict(
        os.environ,
        PYTHONUSERBASE="/mloscratch/homes/navasard/pylibs",
        HF_HOME="/mloscratch/homes/navasard/hf_cache",
    )

    while pending or running:
        for gpu in list(running):
            item, process, handle = running[gpu]
            if process.poll() is None:
                continue
            handle.close()
            ok = Path(item["output"]).is_file() and Path(item["output"]).stat().st_size > 0
            print(
                f"DONE gpu{gpu} {item['name']} rc={process.returncode} "
                f"{'ok' if ok else 'NO-OUTPUT'}",
                flush=True,
            )
            if not ok and attempts[item["name"]] < 3:
                try:
                    (CLAIMS / item["name"]).rmdir()
                except OSError:
                    pass
                pending.append(item)
            del running[gpu]

        for gpu in gpus:
            if gpu in running or not gpu_free(gpu, args.mem_free_mib):
                continue
            selected = None
            while pending:
                candidate = pending.pop(0)
                try:
                    (CLAIMS / candidate["name"]).mkdir()
                except FileExistsError:
                    continue
                selected = candidate
                break
            if selected is None:
                continue
            attempts[selected["name"]] = attempts.get(selected["name"], 0) + 1
            log_handle = open(selected["log"], "w")
            process = subprocess.Popen(
                selected["command"],
                cwd=REPO,
                env=dict(environment, CUDA_VISIBLE_DEVICES=str(gpu)),
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
            running[gpu] = (selected, process, log_handle)
            print(
                f"START gpu{gpu} {selected['name']} "
                f"try={attempts[selected['name']]}",
                flush=True,
            )
        time.sleep(5)

    failed = [
        item["name"]
        for item in jobs
        if not Path(item["output"]).is_file()
        or Path(item["output"]).stat().st_size == 0
    ]
    print(f"COMPLETE downstream_jobs={len(jobs)} failed={failed}", flush=True)


if __name__ == "__main__":
    main()
