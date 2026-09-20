#!/usr/bin/env python3
"""Resumable seed-72 cross-temperature retrieval closure; no model training."""
from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path


ap = argparse.ArgumentParser()
ap.add_argument("--gpus", required=True)
ap.add_argument("--shard", type=int, required=True)
ap.add_argument("--shards", type=int, required=True)
args = ap.parse_args()

BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
OUT = REPO / "eval/results/GAP_CLOSURE_20260915/retrieval_cross"
LOGS, CLAIMS = OUT.parent / "logs", OUT.parent / ".claims"
for p in (OUT, LOGS, CLAIMS):
    p.mkdir(parents=True, exist_ok=True)
PY = "/mloscratch/homes/navasard/conda/bin/python3.13"
TOK = "/mloscratch/homes/navasard/qwen3_06b_base"
DEPTHS = ["0.1", "0.3", "0.5", "0.7", "0.9"]
MODELS = {
    "1p2b_dense_s72": BASE / "checkpoints/l8k1p2b_dense_seed72_repaired/run_20260906_repair_from9250/checkpoint-50462",
    "1p2b_mixed_s72": BASE / "checkpoints/l8k1p2b_mixed_seed72/run_20260827_071551/checkpoint-50462",
}


def valid(path: Path) -> bool:
    try:
        return sum(1 for _ in path.open()) >= 6  # header plus five depth rows
    except OSError:
        return False


jobs = []
for label, checkpoint in MODELS.items():
    for tau in (0.8, 0.85, 1.0):
        for task in ("passkey", "niah_multikey", "niah_multivalue", "vt"):
            out = OUT / label / f"L30720_{task}_tau{tau:g}.tsv"
            name = f"retr30_{label}_{task}_tau{tau:g}"
            common = ["--checkpoint", str(checkpoint), "--label", name,
                      "--tokenizer-path", TOK, "--deploy-sparsity", "dense",
                      "--depths", *DEPTHS, "--n-per-depth", "100", "--batch-size", "1",
                      "--eval-len", "30720", "--block-size", "128", "--mask-mode", "resampled",
                      "--example-seed", "0", "--sampling-seed", "0", "--device", "cuda",
                      "--attention-temperature", str(tau), "--tsv-output", str(out)]
            cmd = ([PY, "eval/passkey_temperature_eval_20260906.py", *common]
                   if task == "passkey" else [PY, "eval/ruler_eval.py", *common, "--task", task])
            if sum(map(ord, name)) % args.shards == args.shard:
                jobs.append((name, out, cmd))

gpus = [int(x) for x in args.gpus.split(",")]
env0 = dict(os.environ, PYTHONPATH=str(REPO), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
running, attempts = {}, {}
print(f"SHARD={args.shard}/{args.shards} JOBS={len(jobs)} DONE={sum(valid(j[1]) for j in jobs)}", flush=True)
while True:
    for gpu, (job, proc, handle) in list(running.items()):
        if proc.poll() is None:
            continue
        handle.close()
        ok = proc.returncode == 0 and valid(job[1])
        print("DONE", gpu, job[0], proc.returncode, ok, flush=True)
        (CLAIMS / job[0]).unlink(missing_ok=True)
        attempts[job[0]] = attempts.get(job[0], 0) + (0 if ok else 1)
        del running[gpu]
    for gpu in gpus:
        if gpu in running:
            continue
        job = next((j for j in jobs if not valid(j[1]) and attempts.get(j[0], 0) < 2
                    and not (CLAIMS / j[0]).exists()), None)
        if job is None:
            continue
        try:
            (CLAIMS / job[0]).touch(exist_ok=False)
        except FileExistsError:
            continue
        handle = (LOGS / f"{job[0]}.log").open("a")
        env = dict(env0, CUDA_VISIBLE_DEVICES=str(gpu))
        proc = subprocess.Popen(job[2], cwd=REPO, env=env, stdout=handle, stderr=subprocess.STDOUT)
        running[gpu] = (job, proc, handle)
        print("START", gpu, job[0], flush=True)
    unfinished = any(not valid(j[1]) and attempts.get(j[0], 0) < 2
                     and not (CLAIMS / j[0]).exists() for j in jobs)
    if not running and not unfinished:
        break
    time.sleep(5)
print(f"COMPLETE {sum(valid(j[1]) for j in jobs)}/{len(jobs)}", flush=True)
