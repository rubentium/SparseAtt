#!/usr/bin/env python3
"""Rerun every valid Fixed 1.2B evaluation at checkpoint 50,462."""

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
OLD_CHECKPOINT = (
    BASE / "checkpoints/run_20260618_175928/checkpoint-46000"
)
NEW_CHECKPOINT = (
    BASE / "checkpoints/run_20260618_175928/checkpoint-50462"
)
OUTPUT = RESULTS / "FINAL_FIXED_1P2B_20260726"
SOURCES = (
    ("MAINTRACK_20260722", "manifest.json"),
    ("L1_2B_REMAINING", "manifest.json"),
    ("L1_2B_DOWNSTREAM", "manifest.json"),
    ("POSITION_HELDOUT_1P2B_20260725", "manifest.json"),
    ("CONTROLS_1P2B_HELDOUT_20260725", "manifest.json"),
    ("BROAD_OOD_HELDOUT_20260726", "manifest_1p2b.json"),
)


def transform(value: str, source_root: Path, destination_root: Path) -> str:
    return (
        value.replace(str(OLD_CHECKPOINT), str(NEW_CHECKPOINT))
        .replace(str(source_root), str(destination_root))
    )


def build_jobs() -> list[dict]:
    jobs = []
    for source, manifest_name in SOURCES:
        source_root = RESULTS / source
        destination_root = OUTPUT / source
        manifest = json.loads((source_root / manifest_name).read_text())
        for original in manifest["jobs"]:
            command_text = " ".join(map(str, original.get("command", [])))
            if str(OLD_CHECKPOINT) not in command_text:
                continue
            name = f"{source}__{original['name']}"
            command = [
                transform(str(value), source_root, destination_root)
                for value in original["command"]
            ]
            if any(value.endswith("passkey_eval.py") for value in command):
                batch_size = command.index("--batch-size") + 1
                command[batch_size] = "2"
            jobs.append(
                {
                    "name": name,
                    "source": source,
                    "output": transform(
                        str(original["output"]),
                        source_root,
                        destination_root,
                    ),
                    "log": str(OUTPUT / "logs" / f"{name}.log"),
                    "command": command,
                }
            )
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="0,1,2,3")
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
    missing = [
        str(path)
        for path in (REPO, NEW_CHECKPOINT)
        if not path.exists()
    ]
    (OUTPUT / "manifest.json").write_text(
        json.dumps(
            {
                "generated_at": time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                ),
                "job_count": len(jobs),
                "old_checkpoint": str(OLD_CHECKPOINT),
                "new_checkpoint": str(NEW_CHECKPOINT),
                "missing_paths": missing,
                "jobs": jobs,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"staged jobs={len(jobs)} missing_paths={len(missing)}",
        flush=True,
    )
    if args.dry_run:
        return
    if missing:
        raise SystemExit("Required paths are missing; inspect manifest")

    environment = dict(
        os.environ,
        PYTHONUSERBASE="/mloscratch/homes/navasard/pylibs",
        HF_HOME="/mloscratch/homes/navasard/hf_cache",
        TOKENIZERS_PARALLELISM="false",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    attempts: dict[str, int] = {}
    running = {}
    stale_seconds = args.stale_min * 60

    def complete(item: dict) -> bool:
        output = Path(item["output"])
        return output.is_file() and output.stat().st_size > 20

    def actionable() -> list[dict]:
        return [
            item
            for item in jobs
            if not complete(item)
            and attempts.get(item["name"], 0) < args.max_attempts
        ]

    def gpu_free(gpu: int) -> bool:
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
            return int(used) < args.mem_free_mib
        except (OSError, subprocess.CalledProcessError, ValueError):
            return False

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

        for gpu in (value for value in gpus if value not in running):
            if not gpu_free(gpu):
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
            handle = Path(item["log"]).open("a", encoding="utf-8")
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
