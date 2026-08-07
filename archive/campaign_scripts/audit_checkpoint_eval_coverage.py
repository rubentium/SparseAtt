#!/usr/bin/env python3
import json
import os
from collections import defaultdict
from pathlib import Path


RESULTS = Path("/mloscratch/homes/navasard/sparse/SparseAtt/eval/results")


def main():
    stats = defaultdict(lambda: [0, 0, set()])
    for jobfile in RESULTS.rglob("jobs.json"):
        if "INVALID_DENSE" in str(jobfile):
            continue
        try:
            jobs = json.loads(jobfile.read_text())["jobs"]
        except (KeyError, OSError, json.JSONDecodeError):
            continue
        for job in jobs:
            checkpoints = {
                value
                for value in job.get("command", [])
                if isinstance(value, str)
                and "/checkpoints/" in value
                and ("checkpoint-" in value or value.endswith(".pt"))
            }
            for checkpoint in checkpoints:
                stats[checkpoint][0] += 1
                output = job.get("output", "")
                if (
                    output
                    and os.path.isfile(output)
                    and os.path.getsize(output) > 20
                ):
                    stats[checkpoint][1] += 1
                stats[checkpoint][2].add(str(jobfile.parent.relative_to(RESULTS)))

    for checkpoint, (scheduled, complete, manifests) in sorted(stats.items()):
        if any(
            marker in checkpoint
            for marker in (
                "365m",
                "1_2b",
                "3b",
                "run_20260523_215035",
                "run_20260527_053212",
            )
        ):
            print(
                f"{complete}\t{scheduled}\t{checkpoint}\t"
                f"{','.join(sorted(manifests))}"
            )


if __name__ == "__main__":
    main()
