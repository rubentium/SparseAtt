#!/usr/bin/env python3
"""Run an explicit evaluation job list across local GPUs."""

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


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def complete(job: dict) -> bool:
    output = Path(job["output"])
    return output.is_file() and output.stat().st_size > 20


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("jobfile", type=Path)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--max-attempts", type=int, default=2)
    args = parser.parse_args()

    jobs = json.loads(args.jobfile.read_text())["jobs"]
    gpus = [value.strip() for value in args.gpus.split(",") if value.strip()]
    work: queue.Queue[dict] = queue.Queue()
    lock = threading.Lock()
    attempts: dict[str, int] = {}
    status_path = args.jobfile.with_suffix(".status.json")

    for job in jobs:
        job["status"] = "complete" if complete(job) else "pending"
        if job["status"] == "pending":
            work.put(job)

    def save() -> None:
        with lock:
            status_path.write_text(
                json.dumps(
                    {
                        "updated_at": timestamp(),
                        "jobfile": str(args.jobfile),
                        "gpus": gpus,
                        "jobs": jobs,
                    },
                    indent=2,
                )
                + "\n"
            )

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
            save()
            print(f"START gpu{gpu} {job['name']}", flush=True)
            Path(job["output"]).parent.mkdir(parents=True, exist_ok=True)
            Path(job["log"]).parent.mkdir(parents=True, exist_ok=True)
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
            if result.returncode == 0 and complete(job):
                job["status"] = "complete"
            elif attempts[job["name"]] < args.max_attempts:
                job["status"] = "retrying"
                work.put(job)
            else:
                job["status"] = "failed"
            save()
            print(
                f"DONE gpu{gpu} {job['name']} status={job['status']}",
                flush=True,
            )
            work.task_done()

    save()
    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    failed = [job["name"] for job in jobs if job["status"] != "complete"]
    print(
        f"finished complete={len(jobs) - len(failed)}/{len(jobs)} "
        f"failed={len(failed)}",
        flush=True,
    )
    if failed:
        raise SystemExit("Failed jobs: " + ", ".join(failed))


if __name__ == "__main__":
    main()
