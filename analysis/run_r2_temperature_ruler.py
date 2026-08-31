#!/usr/bin/env python3
"""Evaluate whether fixed PPL temperatures transfer to 8k RULER retrieval.

The temperatures were selected before this test on PPL windows.  This runner
compares tau=1 to those frozen values on the paired five-seed 365M inventory,
at MoBA k=64 and k=4.  It is resumable: an existing nonempty TSV is skipped.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
PYTHON = Path("/mloscratch/homes/navasard/conda/bin/python3.13")
TOKENIZER = Path("/mloscratch/homes/navasard/qwen3_06b_base")
OUT = REPO / "eval/results/R2_FIXEDTAU_RULER_8K_20260820"
TASKS = ("niah_multikey", "niah_multivalue", "vt")
SEEDS = (42, 43, 44, 45, 46)
FIXED_TAU = {
    ("dense", 64): 1.00,
    ("dense", 4): 1.10,
    ("mixed", 64): 0.95,
    ("mixed", 4): 1.05,
}


def checkpoint(arm: str, seed: int) -> Path:
    directory = "l8k365m_dense" if arm == "dense" and seed == 42 else f"l8k365m_{arm}_seed{seed}"
    matches = sorted((BASE / "checkpoints" / directory).glob("run_*/checkpoint-44000"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one checkpoint for {arm} seed {seed}, got {matches}")
    return matches[0]


def main() -> None:
    logs = OUT / "logs"
    raw = OUT / "raw"
    logs.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    jobs = []
    for arm in ("dense", "mixed"):
        for seed in SEEDS:
            for budget in (64, 4):
                for role, tau in (("tau1", 1.0), ("fixed", FIXED_TAU[arm, budget])):
                    if role == "fixed" and tau == 1.0:
                        continue
                    for task in TASKS:
                        name = f"{arm}_s{seed}_k{budget}_{role}_{task}"
                        jobs.append({
                            "name": name,
                            "output": raw / f"{name}.tsv",
                            "log": logs / f"{name}.log",
                            "command": [
                                str(PYTHON), "eval/ruler_eval.py",
                                "--checkpoint", str(checkpoint(arm, seed)),
                                "--label", f"{arm}_s{seed}_k{budget}_{role}",
                                "--task", task,
                                "--tokenizer-path", str(TOKENIZER),
                                "--deploy-sparsity", str(budget),
                                "--depths", "0.1", "0.3", "0.5", "0.7", "0.9",
                                "--n-per-depth", "50",
                                "--eval-len", "8192",
                                "--block-size", "128",
                                "--mask-mode", "resampled",
                                "--mask-pool-size", "128",
                                "--mask-seed", "1234",
                                "--example-seed", "42",
                                "--sampling-seed", "0",
                                "--batch-size", "2",
                                "--device", "cuda",
                                "--dtype", "bf16",
                                "--attention-temperature", str(tau),
                                "--tsv-output", str(raw / f"{name}.tsv"),
                            ],
                        })
    (OUT / "manifest.json").write_text(json.dumps({"job_count": len(jobs), "jobs": jobs}, default=str, indent=2) + "\n")
    for index, job in enumerate(jobs, 1):
        if job["output"].is_file() and job["output"].stat().st_size > 0:
            print(f"[{index}/{len(jobs)}] SKIP {job['name']}", flush=True)
            continue
        print(f"[{index}/{len(jobs)}] START {job['name']}", flush=True)
        with job["log"].open("a") as handle:
            result = subprocess.run(job["command"], cwd=REPO, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode != 0 or not job["output"].is_file() or job["output"].stat().st_size == 0:
            raise SystemExit(f"FAILED {job['name']}; see {job['log']}")
        print(f"[{index}/{len(jobs)}] DONE {job['name']}", flush=True)


if __name__ == "__main__":
    main()
