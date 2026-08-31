#!/usr/bin/env python3
"""Run a fixed, non-overlapping slot subset of the R2 RULER job manifest."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
MANIFEST = REPO / "eval/results/R2_FIXEDTAU_RULER_8K_20260820/manifest.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--stop", type=int, required=True)
    args = ap.parse_args()
    jobs = json.loads(MANIFEST.read_text())["jobs"]
    selected = jobs[args.start:args.stop]
    if len(selected) != args.stop - args.start:
        raise ValueError("requested allocation exceeds manifest")
    for ordinal, job in enumerate(selected, args.start + 1):
        output = Path(job["output"])
        if output.is_file() and output.stat().st_size > 0:
            print(f"[{args.name} {ordinal}/{len(jobs)}] SKIP {job['name']}", flush=True)
            continue
        print(f"[{args.name} {ordinal}/{len(jobs)}] START {job['name']}", flush=True)
        with Path(job["log"]).open("a") as handle:
            result = subprocess.run(job["command"], cwd=REPO, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode != 0 or not output.is_file() or output.stat().st_size == 0:
            raise SystemExit(f"FAILED {job['name']}; see {job['log']}")
        print(f"[{args.name} {ordinal}/{len(jobs)}] DONE {job['name']}", flush=True)


if __name__ == "__main__":
    main()
