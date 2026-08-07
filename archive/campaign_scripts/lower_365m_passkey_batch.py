#!/usr/bin/env python3
import json
import os
from pathlib import Path


RESULTS = Path(
    "/mloscratch/homes/navasard/sparse/SparseAtt/eval/results/"
    "M2D_365M_MULTISEED_20260731"
)


def update(path):
    payload = json.loads(path.read_text())
    changed = 0
    for job in payload["jobs"]:
        if "passkey" not in job["name"].lower():
            continue
        command = job["command"]
        for index, argument in enumerate(command[:-1]):
            if argument == "--batch-size" and command[index + 1] != "2":
                command[index + 1] = "2"
                changed += 1
                break
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, path)
    print(path.name, changed)


def main():
    update(RESULTS / "jobs.json")
    update(RESULTS / "jobs.baselines.json")


if __name__ == "__main__":
    main()
