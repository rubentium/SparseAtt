#!/usr/bin/env python3
import json
import os
from pathlib import Path


RESULTS = Path(
    "/mloscratch/homes/navasard/sparse/SparseAtt/eval/results/"
    "M2D_365M_MULTISEED_20260731"
)


def main():
    jobs = json.loads((RESULTS / "jobs.baselines.json").read_text())["jobs"]
    compatible = []
    for job in jobs:
        output = Path(job["output"])
        complete = output.is_file() and output.stat().st_size > 20
        if not complete and "passkey" not in job["name"].lower():
            job["status"] = "pending"
            compatible.append(job)

    compatible.sort(key=lambda job: job["name"])
    partitions = {
        "a": compatible[::2],
        "b": compatible[1::2],
    }
    for name, partition in partitions.items():
        destination = RESULTS / f"jobs.baseline40{name}.json"
        temporary = destination.with_suffix(".json.tmp")
        temporary.write_text(json.dumps({"jobs": partition}, indent=2) + "\n")
        os.replace(temporary, destination)
        print(f"baseline40{name}={len(partition)}")
        print(destination)


if __name__ == "__main__":
    main()
