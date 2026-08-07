#!/usr/bin/env python3
"""Run the full 1.2B evaluation inventory for the 10% Dense-to-Mixed model."""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path


BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
RESULTS = REPO / "eval/results"
CHECKPOINT = (
    BASE
    / "checkpoints/l8k1_2b_dense_to_mixed_10pct"
    / "run_20260727_214510/checkpoint-50462"
)
OUTPUT = RESULTS / "DENSE_TO_MIXED_10PCT_FULL_20260728"
MODEL_LABEL = "1p2b_adapt10"
MODEL_TOKEN = "adapt10"
INCLUDE_80GB_JOBS = False
REDIRECT_ALL_OUTPUTS = False

DENSE_CHECKPOINTS = (
    BASE / "checkpoints/run_20260523_215035/checkpoint-46000",
    BASE / "checkpoints/run_20260523_215035/checkpoint-50462",
)
MIXED_CHECKPOINT = (
    BASE / "checkpoints/l8k1_2b_mixed/run_20260715_234103/checkpoint-50462"
)
TEMPLATE_CHECKPOINTS = (*DENSE_CHECKPOINTS, MIXED_CHECKPOINT)

SOURCES = (
    ("FINAL_DENSE_RULER_1P2B_20260727", "manifest.json"),
    ("HELDOUT_SELECTORS_1P2B_20260725", "manifest.json"),
    ("BROAD_OOD_HELDOUT_20260726", "manifest_1p2b.json"),
    ("FINAL_ENDPOINT_REFRESH_1P2B_20260726", "manifest.json"),
    ("MAINTRACK_20260722", "manifest.json"),
    ("L1_2B_REMAINING", "manifest.json"),
    ("L1_2B_DOWNSTREAM", "manifest.json"),
    ("POSITION_HELDOUT_1P2B_20260725", "manifest.json"),
)
OUTPUT_FLAGS = {
    "--completion-marker",
    "--hf-export-dir",
    "--tsv-output",
    "--json-output",
    "--output",
    "--output-dir",
    "--output-path",
    "--output-file",
}


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def model_job(command: list[str]) -> bool:
    text = " ".join(command)
    return any(str(checkpoint) in text for checkpoint in TEMPLATE_CHECKPOINTS)


def replace_model_tokens(value: str) -> str:
    return (
        value.replace("1p2b_dense", MODEL_LABEL)
        .replace("1p2b_mixed", MODEL_LABEL)
        .replace("8ktrained_dense", f"8ktrained_{MODEL_TOKEN}")
        .replace("8ktrained_mixed", f"8ktrained_{MODEL_TOKEN}")
        .replace("_dense_", f"_{MODEL_TOKEN}_")
        .replace("_mixed_", f"_{MODEL_TOKEN}_")
        .replace("dense_", f"{MODEL_TOKEN}_")
        .replace("mixed_", f"{MODEL_TOKEN}_")
        .replace("_dense.", f"_{MODEL_TOKEN}.")
        .replace("_mixed.", f"_{MODEL_TOKEN}.")
        .replace("/dense", f"/{MODEL_TOKEN}")
        .replace("/mixed", f"/{MODEL_TOKEN}")
    )


def transform_command(
    command: list[str], source_root: Path, destination_root: Path
) -> list[str]:
    transformed = []
    previous = ""
    for raw_value in command:
        value = str(raw_value)
        for template_checkpoint in TEMPLATE_CHECKPOINTS:
            value = value.replace(str(template_checkpoint), str(CHECKPOINT))
        if (
            REDIRECT_ALL_OUTPUTS
            and previous in OUTPUT_FLAGS
            and value.startswith(str(RESULTS))
        ):
            value = str(OUTPUT / Path(value).relative_to(RESULTS))
            value = replace_model_tokens(value)
        elif value.startswith(str(source_root)):
            value = value.replace(
                str(source_root), str(destination_root), 1
            )
            value = replace_model_tokens(value)
        if previous == "--label":
            value = MODEL_LABEL
        transformed.append(value)
        previous = str(raw_value)
    return transformed


def signature(command: list[str]) -> tuple[str, ...]:
    normalized = []
    skip_value = False
    for index, value in enumerate(command):
        if skip_value:
            skip_value = False
            continue
        if value in OUTPUT_FLAGS:
            normalized.append(value)
            normalized.append("<OUTPUT>")
            skip_value = True
            continue
        if value in {"--checkpoint", "--label"}:
            normalized.append(value)
            normalized.append(f"<{value[2:].upper()}>")
            skip_value = True
            continue
        normalized.append(value)
    return tuple(normalized)


def build_jobs() -> tuple[list[dict], list[dict]]:
    jobs = []
    excluded = []
    seen: set[tuple[str, ...]] = set()
    seen_outputs: set[str] = set()
    for source, manifest_name in SOURCES:
        source_root = RESULTS / source
        destination_root = OUTPUT / source
        manifest = json.loads((source_root / manifest_name).read_text())
        for original in manifest["jobs"]:
            original_command = list(map(str, original.get("command", [])))
            if not model_job(original_command):
                continue
            if any("checkpoint-5000" in value for value in original_command):
                continue

            command = transform_command(
                original_command, source_root, destination_root
            )
            key = signature(command)
            if key in seen:
                continue
            seen.add(key)

            original_name = str(original["name"])
            name = f"{source}__{replace_model_tokens(original_name)}"
            output = str(original["output"])
            if REDIRECT_ALL_OUTPUTS and output.startswith(str(RESULTS)):
                output = str(OUTPUT / Path(output).relative_to(RESULTS))
            else:
                output = output.replace(
                    str(source_root), str(destination_root), 1
                )
            output = replace_model_tokens(output)
            if output in seen_outputs:
                output_path = Path(output)
                suffix = (
                    "_alllayers"
                    if "--force-sparse-layers" in command
                    else "_duplicate"
                )
                unique_output = str(
                    output_path.with_name(
                        f"{output_path.stem}{suffix}{output_path.suffix}"
                    )
                )
                command = [
                    unique_output if value == output else value
                    for value in command
                ]
                output = unique_output
            seen_outputs.add(output)
            item = {
                "name": name,
                "source": source,
                "output": output,
                "log": str(OUTPUT / "logs" / f"{name}.log"),
                "command": command,
                "status": "pending",
            }
            if not INCLUDE_80GB_JOBS and (
                "random_niah_multikey_30k" in original_name
                or "random_niah_multikey_30k" in output
            ):
                item["status"] = "excluded"
                item["reason"] = (
                    "Known to exceed A100 40GB memory; requires an 80GB GPU"
                )
                excluded.append(item)
                continue
            jobs.append(item)
    return jobs, excluded


def output_complete(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 20


def main() -> None:
    global CHECKPOINT, OUTPUT, MODEL_LABEL, MODEL_TOKEN
    global INCLUDE_80GB_JOBS, REDIRECT_ALL_OUTPUTS

    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--model-label", default=MODEL_LABEL)
    parser.add_argument("--model-token", default=MODEL_TOKEN)
    parser.add_argument("--include-80gb-jobs", action="store_true")
    parser.add_argument("--redirect-all-outputs", action="store_true")
    args = parser.parse_args()
    CHECKPOINT = args.checkpoint
    OUTPUT = args.output
    MODEL_LABEL = args.model_label
    MODEL_TOKEN = args.model_token
    INCLUDE_80GB_JOBS = args.include_80gb_jobs
    REDIRECT_ALL_OUTPUTS = args.redirect_all_outputs
    gpus = [value.strip() for value in args.gpus.split(",") if value.strip()]
    if not gpus:
        raise ValueError("At least one GPU is required")

    jobs, excluded = build_jobs()
    (OUTPUT / "logs").mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT / "manifest.json"
    work: queue.Queue[dict] = queue.Queue()
    lock = threading.Lock()
    attempts: dict[str, int] = {}

    for job in jobs:
        if output_complete(Path(job["output"])):
            job["status"] = "complete"
        else:
            work.put(job)

    def save_manifest() -> None:
        with lock:
            manifest_path.write_text(
                json.dumps(
                    {
                        "suite": OUTPUT.name,
                        "updated_at": timestamp(),
                        "checkpoint": str(CHECKPOINT),
                        "gpus": gpus,
                        "job_count": len(jobs),
                        "excluded_count": len(excluded),
                        "jobs": jobs,
                        "excluded": excluded,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

    save_manifest()
    print(
        f"staged jobs={len(jobs)} excluded={len(excluded)} "
        f"checkpoint_exists={CHECKPOINT.exists()}",
        flush=True,
    )
    if args.dry_run:
        return
    if not CHECKPOINT.exists():
        raise SystemExit(f"Missing checkpoint: {CHECKPOINT}")

    environment = dict(
        os.environ,
        PYTHONUSERBASE="/mloscratch/homes/navasard/pylibs",
        HF_HOME="/mloscratch/homes/navasard/hf_cache",
        TOKENIZERS_PARALLELISM="false",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )

    def worker(gpu: str) -> None:
        while True:
            try:
                job = work.get_nowait()
            except queue.Empty:
                return
            attempts[job["name"]] = attempts.get(job["name"], 0) + 1
            job["status"] = "running"
            job["gpu"] = gpu
            job["attempt"] = attempts[job["name"]]
            job["started_at"] = timestamp()
            save_manifest()
            print(
                f"[{timestamp()}] START gpu{gpu} {job['name']} "
                f"attempt={job['attempt']}",
                flush=True,
            )
            Path(job["output"]).parent.mkdir(parents=True, exist_ok=True)
            with Path(job["log"]).open("a", encoding="utf-8") as log:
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
            if result.returncode == 0 and output_complete(Path(job["output"])):
                job["status"] = "complete"
            elif attempts[job["name"]] < args.max_attempts:
                job["status"] = "retrying"
                work.put(job)
            else:
                job["status"] = "failed"
            save_manifest()
            print(
                f"[{timestamp()}] DONE gpu{gpu} {job['name']} "
                f"status={job['status']} rc={result.returncode}",
                flush=True,
            )
            work.task_done()

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    failed = [job["name"] for job in jobs if job["status"] != "complete"]
    print(
        f"finished complete={len(jobs) - len(failed)}/{len(jobs)} "
        f"failed={len(failed)} excluded={len(excluded)}",
        flush=True,
    )
    if failed:
        raise SystemExit("Failed jobs: " + ", ".join(failed))


if __name__ == "__main__":
    main()
