#!/usr/bin/env python3
"""Rerun Dense/Resampled checkpoint-46k evaluations at final endpoints."""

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
RESULTS = REPO / "eval/results"
OUTPUT = RESULTS / "FINAL_ENDPOINT_REFRESH_1P2B_20260726"

CHECKPOINT_REPLACEMENTS = {
    "/mloscratch/homes/navasard/sparse/checkpoints/run_20260523_215035/checkpoint-46000":
        "/mloscratch/homes/navasard/sparse/checkpoints/run_20260523_215035/checkpoint-50462",
    "/mloscratch/homes/navasard/sparse/checkpoints/run_20260527_053212/checkpoint-46000":
        "/mloscratch/homes/navasard/sparse/checkpoints/run_20260527_053212/checkpoint-50462",
}

SOURCES = (
    ("MAINTRACK_20260722", "manifest.json"),
    ("L1_2B_REMAINING", "manifest.json"),
    ("L1_2B_DOWNSTREAM", "manifest.json"),
    ("POSITION_HELDOUT_1P2B_20260725", "manifest.json"),
    ("CONTROLS_1P2B_HELDOUT_20260725", "manifest.json"),
)


def selected(source: str, name: str) -> bool:
    if source == "MAINTRACK_20260722":
        return (
            name.startswith(
                (
                    "ppl_1p2b_dense_",
                    "ppl_1p2b_resampled_",
                    "ruler_1p2b_dense_",
                    "longbench_1p2b_dense_",
                    "longbench_1p2b_resampled_",
                )
            )
        )
    if source == "L1_2B_REMAINING":
        return (
            name.startswith(
                (
                    "ppl_8k_topk_dense_",
                    "ppl_8k_topk_resampled_",
                    "ppl_16k_topk_dense_",
                    "ppl_16k_topk_resampled_",
                    "ppl_30k_topk_8ktrained_dense_",
                    "ppl_30k_topk_8ktrained_resampled_",
                    "ppl_16k_random_dense_",
                    "ppl_16k_random_resampled_",
                    "ppl_30k_random_8ktrained_dense_",
                    "ppl_30k_random_8ktrained_resampled_",
                )
            )
        )
    if source == "L1_2B_DOWNSTREAM":
        return name.startswith(("dense_", "resampled50_"))
    if source == "POSITION_HELDOUT_1P2B_20260725":
        return name.startswith("position_1p2b_dense_")
    if source == "CONTROLS_1P2B_HELDOUT_20260725":
        return False
    return False


def transform_value(value: str, old_root: Path, new_root: Path) -> str:
    transformed = value
    for old, new in CHECKPOINT_REPLACEMENTS.items():
        transformed = transformed.replace(old, new)
    transformed = transformed.replace(str(old_root), str(new_root))
    return transformed


def build_jobs() -> list[dict]:
    jobs = []
    for source, manifest_name in SOURCES:
        old_root = RESULTS / source
        manifest = json.loads((old_root / manifest_name).read_text())
        new_root = OUTPUT / source
        for original in manifest["jobs"]:
            if not selected(source, original["name"]):
                continue
            command = [
                transform_value(str(value), old_root, new_root)
                for value in original["command"]
            ]
            output = Path(
                transform_value(
                    str(original["output"]), old_root, new_root
                )
            )
            name = f"{source}__{original['name']}"
            jobs.append(
                {
                    "name": name,
                    "source": source,
                    "output": str(output),
                    "log": str(OUTPUT / "logs" / f"{name}.log"),
                    "command": command,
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
    parser.add_argument("--gpus", default="0,1,2,3,4,5")
    parser.add_argument("--mem-free-mib", type=int, default=3000)
    parser.add_argument("--stale-min", type=int, default=180)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    jobs = build_jobs()
    gpus = [int(value) for value in args.gpus.split(",")]
    logs = OUTPUT / "logs"
    claims = OUTPUT / ".claims"
    for directory in (OUTPUT, logs, claims):
        directory.mkdir(parents=True, exist_ok=True)

    required = [REPO, *(Path(value) for value in CHECKPOINT_REPLACEMENTS.values())]
    missing = sorted({str(path) for path in required if not path.exists()})
    (OUTPUT / "manifest.json").write_text(
        json.dumps(
            {
                "generated_at": time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                ),
                "job_count": len(jobs),
                "checkpoint_replacements": CHECKPOINT_REPLACEMENTS,
                "missing_paths": missing,
                "jobs": jobs,
            },
            indent=2,
        )
        + "\n"
    )
    counts = {}
    for item in jobs:
        counts[item["source"]] = counts.get(item["source"], 0) + 1
    print(
        f"staged jobs={len(jobs)} counts={counts} "
        f"missing_paths={len(missing)}",
        flush=True,
    )
    if args.dry_run:
        return
    if missing:
        raise SystemExit("Required paths are missing; inspect manifest")

    attempts: dict[str, int] = {}
    running = {}
    stale_seconds = args.stale_min * 60
    environment = dict(
        os.environ,
        PYTHONUSERBASE="/mloscratch/homes/navasard/pylibs",
        HF_HOME="/mloscratch/homes/navasard/hf_cache",
        TOKENIZERS_PARALLELISM="false",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )

    def complete(item: dict) -> bool:
        output = Path(item["output"])
        return output.is_file() and output.stat().st_size > 0

    def actionable() -> list[dict]:
        return [
            item
            for item in jobs
            if not complete(item)
            and attempts.get(item["name"], 0) < args.max_attempts
        ]

    def cleanup_stale_claims(active_names=()) -> None:
        active_names = set(active_names)
        now = time.time()
        for claim in claims.iterdir():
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
                shutil.rmtree(claims / item["name"], ignore_errors=True)
            del running[gpu]

        for gpu in [value for value in gpus if value not in running]:
            if not gpu_free(gpu, args.mem_free_mib):
                continue
            item = next(
                (
                    candidate
                    for candidate in actionable()
                    if not (claims / candidate["name"]).exists()
                ),
                None,
            )
            if item is None:
                continue
            (claims / item["name"]).mkdir()
            attempts[item["name"]] = attempts.get(item["name"], 0) + 1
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
        raise SystemExit("Failed jobs: " + ", ".join(failed))


if __name__ == "__main__":
    main()
