#!/usr/bin/env python3
"""Start the downstream suite after the primary evaluation dispatchers exit."""

from __future__ import annotations

import os
import time
from pathlib import Path


PYTHON = "/mloscratch/homes/navasard/conda/bin/python3.13"
REPO = Path("/mloscratch/homes/navasard/sparse/SparseAtt")


def primary_dispatchers() -> list[int]:
    matches = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode()
            process_name = (entry / "comm").read_text().strip()
        except (FileNotFoundError, PermissionError, UnicodeDecodeError):
            continue
        if process_name.startswith("python") and "eval/run_remaining_a100_evals.py" in command:
            matches.append(int(entry.name))
    return matches


def main():
    clear_checks = 0
    while clear_checks < 3:
        active = primary_dispatchers()
        if active:
            clear_checks = 0
            print(f"primary dispatchers active: {active}", flush=True)
        else:
            clear_checks += 1
            print(f"primary queue clear check {clear_checks}/3", flush=True)
        time.sleep(30)
    os.chdir(REPO)
    os.execv(
        PYTHON,
        [
            PYTHON,
            "eval/run_downstream_1p2b.py",
            "--gpus",
            "0,1,2,3",
        ],
    )


if __name__ == "__main__":
    main()
