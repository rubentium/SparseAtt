#!/usr/bin/env python3
import json
import os
from pathlib import Path


RESULTS = Path(
    "/mloscratch/homes/navasard/sparse/SparseAtt/eval/results/"
    "M2D_365M_MULTISEED_20260731"
)


def incomplete(job):
    output = Path(job["output"])
    return not (output.is_file() and output.stat().st_size > 20)


def main():
    annealed = json.loads((RESULTS / "jobs.json").read_text())["jobs"]
    baselines = json.loads((RESULTS / "jobs.baselines.json").read_text())["jobs"]

    annealed_memory = [
        job
        for job in annealed
        if incomplete(job)
        and (
            "passkey" in job["name"].lower()
            or "ruler" in job["name"].lower()
        )
    ]
    baseline_memory = [
        job
        for job in baselines
        if incomplete(job) and "passkey" in job["name"].lower()
    ]

    jobs = annealed_memory + baseline_memory
    for job in jobs:
        job["status"] = "pending"

    destination = RESULTS / "jobs.memory80.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({"jobs": jobs}, indent=2) + "\n")
    os.replace(temporary, destination)

    print(f"annealed_memory={len(annealed_memory)}")
    print(f"baseline_memory={len(baseline_memory)}")
    print(f"total={len(jobs)}")
    print(destination)


if __name__ == "__main__":
    main()
