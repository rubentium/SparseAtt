#!/usr/bin/env python3
"""Seeded 8k IN-SPAN moba top-k ladder for the 365M tier (3 arms x 5 seeds x 3 corpora).

Motivation: the densified 3B 16k ladder revealed a bracketed interior optimum
(a genuine U-curve) in every arm and corpus. The existing 365M 16k ladder shows
the same shape, but only for a single run, so the U-curve currently has no error
bars anywhere. 365M is the one tier with real training seeds (42-46 in all three
arms), so running the ladder across them converts the U-curve from an observation
into an n=5 result.

Ladder uses top-k 64 (not 62) at the 0.5 point to match the *existing* 365M
ladder exactly, so the seed42/base run doubles as a reproduction check against
already-published numbers.

Resumable: any job whose TSV already has the full ladder is skipped.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
PY = "/mloscratch/homes/navasard/conda/bin/python3.13"
TOK = "/mloscratch/homes/navasard/qwen3_06b_base"
DATA = Path("/mloscratch/homes/navasard/data")
CKPT = BASE / "checkpoints"
OUT = REPO / "eval/results/SEED365M_8K_20260806"
LOGS = OUT / "logs"

CORPORA = {
    "arxiv": DATA / "arxiv_ood_windows",
    "fineweb": DATA / "fineweb_val_seed42",
    "pg19": DATA / "pg19_ood_windows",
}

SEEDS = [42, 43, 44, 45, 46]

# arm -> seed -> checkpoint dir name. seed42 for dense is the unsuffixed base run,
# which is the run that produced the existing published 365M ladder.
ARM_DIRS = {
    "dense": {42: "l8k365m_dense", 43: "l8k365m_dense_seed43",
              44: "l8k365m_dense_seed44", 45: "l8k365m_dense_seed45",
              46: "l8k365m_dense_seed46"},
    "mixed": {s: f"l8k365m_mixed_seed{s}" for s in SEEDS},
    "m2d20": {s: f"l8k365m_mixed_to_dense_20pct_seed{s}" for s in SEEDS},
}

LADDER = ["64", "31", "16", "8", "4"]  # matches the published 8k grid exactly
EVAL_LEN = 8192
BLOCK_SIZE = 128
MAX_WINDOWS = "48"
BATCH_SIZE = "1"


def resolve(dirname: str) -> str | None:
    """Pick the highest checkpoint under the newest matching run dir."""
    root = CKPT / dirname
    cands = sorted(root.glob("run_*/checkpoint-*"),
                   key=lambda p: int(p.name.split("-")[1]))
    return str(cands[-1]) if cands else None


def build_jobs():
    jobs, missing = [], []
    for arm, seedmap in ARM_DIRS.items():
        for seed in SEEDS:
            ckpt = resolve(seedmap[seed])
            if ckpt is None:
                missing.append(seedmap[seed])
                continue
            label = f"365m_{arm}_seed{seed}"
            for ds, path in CORPORA.items():
                tsv = OUT / arm / "ppl" / f"ppl_8k_topk_{label}_{ds}.tsv"
                jobs.append({
                    "name": f"{label}__{ds}",
                    "tsv": str(tsv),
                    "cmd": [
                        PY, "eval/moba_eval.py", "--mode", "ppl",
                        "--checkpoint", ckpt, "--tokenizer-path", TOK,
                        "--label", label, "--top-k", *LADDER,
                        "--eval-len", str(EVAL_LEN), "--block-size", str(BLOCK_SIZE),
                        "--batch-size", BATCH_SIZE, "--pretokenized-dir", str(path),
                        "--max-windows", MAX_WINDOWS, "--tsv-output", str(tsv),
                    ],
                })
    if missing:
        print(f"[warn] unresolved checkpoints: {missing}", flush=True)
    return jobs


def done(tsv: str) -> bool:
    p = Path(tsv)
    if not p.exists():
        return False
    return len([l for l in p.read_text().splitlines() if l.strip()]) >= 6


def main():
    deadline = float(os.environ.get("DEADLINE_TS", 0)) or (time.time() + 4 * 3600)
    ngpu = int(os.environ.get("NGPU", "4"))
    LOGS.mkdir(parents=True, exist_ok=True)

    jobs = [j for j in build_jobs() if not done(j["tsv"])]
    print(f"[dispatch] {len(jobs)} jobs pending, {ngpu} GPUs, "
          f"{(deadline - time.time())/3600:.1f}h budget", flush=True)

    running = {}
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

        time.sleep(10)

        for gpu, (proc, job, start, log) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            log.close()
            del running[gpu]
            dur = (time.time() - start) / 60
            if rc == 0 and done(job["tsv"]):
                completed.append(job["name"])
                print(f"[ok] gpu{gpu} {job['name']} ({dur:.1f}m) "
                      f"[{len(completed)}/{len(jobs)}]", flush=True)
            else:
                failed.append(job["name"])
                print(f"[FAIL rc={rc}] gpu{gpu} {job['name']} ({dur:.1f}m)", flush=True)

        if time.time() > deadline and not running:
            skipped = [j["name"] for j in queue]
            print(f"[deadline] stopping, {len(skipped)} not started", flush=True)
            break

    print(json.dumps({"completed": len(completed), "failed": failed,
                      "skipped": skipped}, indent=2), flush=True)


if __name__ == "__main__":
    main()
