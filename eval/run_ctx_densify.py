#!/usr/bin/env python3
"""Densify the moba top-k PPL ladder at 16k and 30k for the 3B tier.

The cost-quality frontier currently rests on an 8k-only 5-point ladder.
16k/30k have only full/0.25/0.125, which is why 16k is the weakest stratum
in the analysis. This fills the ladder at the longer contexts.

Resumable: any job whose TSV already exists and is non-trivial is skipped.
Runs one job per GPU across all visible GPUs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
PY = "/mloscratch/homes/navasard/conda/bin/python3.13"
TOK = "/mloscratch/homes/navasard/qwen3_06b_base"
DATA = Path("/mloscratch/homes/navasard/data")
OUT = REPO / "eval/results/SCALE3B_20260802"
LOGS = OUT / "logs_ctx"

CORPORA = {
    "arxiv": DATA / "arxiv_ood_windows",
    "fineweb": DATA / "fineweb_val_seed42",
    "pg19": DATA / "pg19_ood_windows",
}

MODELS = {
    "3b_dense": BASE / "checkpoints/l8k3b_dense_60b/run_20260720_074219/checkpoint-100000",
    "3b_mixed": BASE / "checkpoints/l8k3b_mixed_60b/run_20260722_084223/checkpoint-100000",
    "3b_m2d20": BASE / "checkpoints/l8k3b_mixed_to_dense_20pct/run_20260805_041834/checkpoint-100000",
}

# eval_len -> (top-k ladder, batch size, windows)
# Ladder mirrors the 8k design: full, ~0.48, 0.25, 0.125, 0.0625 of blocks.
LENGTHS = {
    16384: (["128", "62", "32", "16", "8"], "1", "24"),
    30720: (["240", "120", "60", "30", "15"], "1", "12"),
}
TAG = {16384: "16k", 30720: "30k"}


def build_jobs():
    jobs = []
    # 16k first: it is the weakest stratum and the highest-value fill.
    for elen in (16384, 30720):
        ladder, bs, win = LENGTHS[elen]
        for label, ckpt in MODELS.items():
            for ds, path in CORPORA.items():
                tsv = OUT / label / "ppl" / f"ppl_{TAG[elen]}_topk_{label}_{ds}.tsv"
                jobs.append({
                    "name": f"{label}__ppl_{TAG[elen]}_topk_{ds}",
                    "tsv": str(tsv),
                    "cmd": [
                        PY, "eval/moba_eval.py", "--mode", "ppl",
                        "--checkpoint", str(ckpt), "--tokenizer-path", TOK,
                        "--label", label, "--top-k", *ladder,
                        "--eval-len", str(elen), "--block-size", "128",
                        "--batch-size", bs, "--pretokenized-dir", str(path),
                        "--max-windows", win, "--tsv-output", str(tsv),
                    ],
                })
    return jobs


def done(tsv: str) -> bool:
    p = Path(tsv)
    if not p.exists():
        return False
    # header + at least 5 ladder rows
    return len([l for l in p.read_text().splitlines() if l.strip()]) >= 6


def main():
    deadline = float(os.environ.get("DEADLINE_TS", 0)) or (time.time() + 6 * 3600)
    ngpu = int(os.environ.get("NGPU", "4"))
    LOGS.mkdir(parents=True, exist_ok=True)

    jobs = [j for j in build_jobs() if not done(j["tsv"])]
    print(f"[dispatch] {len(jobs)} jobs pending, {ngpu} GPUs, "
          f"{(deadline - time.time())/3600:.1f}h budget", flush=True)

    running = {}  # gpu -> (proc, job, start)
    queue = list(jobs)
    completed, failed, skipped = [], [], []

    while queue or running:
        for gpu in range(ngpu):
            if gpu in running or not queue:
                continue
            if time.time() > deadline:
                break
            job = queue.pop(0)
            Path(job["tsv"]).parent.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            log = open(LOGS / f"{job['name']}.log", "w")
            proc = subprocess.Popen(job["cmd"], cwd=REPO, env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
            running[gpu] = (proc, job, time.time(), log)
            print(f"[start] gpu{gpu} {job['name']}", flush=True)

        time.sleep(15)

        for gpu, (proc, job, start, log) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            log.close()
            del running[gpu]
            dur = (time.time() - start) / 60
            if rc == 0 and done(job["tsv"]):
                completed.append(job["name"])
                print(f"[ok] gpu{gpu} {job['name']} ({dur:.1f}m)", flush=True)
            else:
                failed.append(job["name"])
                print(f"[FAIL rc={rc}] gpu{gpu} {job['name']} ({dur:.1f}m)", flush=True)

        if time.time() > deadline and not running:
            skipped = [j["name"] for j in queue]
            print(f"[deadline] stopping, {len(skipped)} not started", flush=True)
            break

    print(json.dumps({"completed": completed, "failed": failed,
                      "skipped": skipped}, indent=2), flush=True)


if __name__ == "__main__":
    main()
