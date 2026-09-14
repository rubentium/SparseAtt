#!/usr/bin/env python3
"""Quick matched dense-deployment passkey retrieval for current 1.2B pairs."""
import os
import subprocess
import time
from pathlib import Path

BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
OUT = REPO / "eval/results/DENSE_CONTEXT_EXTENSION_1P2B_20260904/quick_passkey"
PY = "/mloscratch/homes/navasard/conda/bin/python3.13"
TOK = "/mloscratch/homes/navasard/qwen3_06b_base"
CK = {
    "dense_s70": BASE / "checkpoints/l8k1p2b_dense_seed70/run_20260823_043810/checkpoint-50462",
    "mixed_s70": BASE / "checkpoints/l8k1p2b_mixed_seed70/run_20260822_210107/checkpoint-48962",
    "dense_s71": BASE / "checkpoints/l8k1p2b_dense_seed71/run_20260823_140253/checkpoint-50462",
    "mixed_s71": BASE / "checkpoints/l8k1p2b_mixed_seed71/run_20260826_175205/checkpoint-50462",
}


def valid(path: Path) -> bool:
    try:
        return path.is_file() and sum(1 for _ in path.open()) >= 6 and not Path(str(path) + ".inprogress").exists()
    except OSError:
        return False


jobs = []
for label, checkpoint in CK.items():
    for length in (8192, 16384, 24576):
        out = OUT / label / f"passkey_{length}.tsv"
        cmd = [
            PY, "eval/passkey_eval.py", "--checkpoint", str(checkpoint),
            "--label", f"{label}_{length}", "--tokenizer-path", TOK,
            "--deploy-sparsity", "dense", "--depths", "0.1", "0.3", "0.5", "0.7", "0.9",
            "--n-per-depth", "20", "--eval-len", str(length), "--block-size", "128",
            "--mask-mode", "resampled", "--example-seed", "0", "--sampling-seed", "0",
            "--batch-size", "1", "--device", "cuda", "--tsv-output", str(out),
        ]
        jobs.append((f"{label}_{length}", out, cmd))

pending = [job for job in jobs if not valid(job[1])]
gpus = [0, 1, 2, 3, 4]
running = {}
attempts = {}
print(f"jobs={len(jobs)} pending={len(pending)}", flush=True)
while pending or running:
    for gpu, (job, process, handle) in list(running.items()):
        if process.poll() is None:
            continue
        handle.close()
        ok = process.returncode == 0 and valid(job[1])
        print("DONE", gpu, job[0], process.returncode, ok, flush=True)
        del running[gpu]
        if not ok and attempts[job[0]] < 2:
            pending.append(job)
    for gpu in gpus:
        if gpu in running or not pending:
            continue
        job = pending.pop(0)
        attempts[job[0]] = attempts.get(job[0], 0) + 1
        job[1].parent.mkdir(parents=True, exist_ok=True)
        log = OUT / "logs" / f"{job[0]}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        handle = log.open("a")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(REPO), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        process = subprocess.Popen(job[2], cwd=REPO, env=env, stdout=handle, stderr=subprocess.STDOUT)
        running[gpu] = (job, process, handle)
        print("START", gpu, job[0], flush=True)
    time.sleep(5)
failed = [name for name, out, _ in jobs if not valid(out)]
print(f"COMPLETE={len(jobs)-len(failed)}/{len(jobs)} failed={failed}", flush=True)
