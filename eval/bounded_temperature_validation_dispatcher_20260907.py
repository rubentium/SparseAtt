#!/usr/bin/env python3
"""Resumable dispatcher for the bounded calibration/retrieval/generation checks."""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--gpus", required=True)
ap.add_argument("--shard", type=int, choices=(0, 1), required=True)
args = ap.parse_args()

BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
OUT = REPO / "eval/results/BOUNDED_TEMPERATURE_VALIDATION_20260907"
LOGS, CLAIMS = OUT / "logs", OUT / ".claims"
for path in (OUT, LOGS, CLAIMS):
    path.mkdir(parents=True, exist_ok=True)
PY = "/mloscratch/homes/navasard/conda/bin/python3.13"
TOK = "/mloscratch/homes/navasard/qwen3_06b_base"
DEPTHS = ["0.1", "0.3", "0.5", "0.7", "0.9"]

MODELS = {
    "1p2b_dense_s71": BASE / "checkpoints/l8k1p2b_dense_seed71/run_20260823_140253/checkpoint-50462",
    "1p2b_mixed_s71": BASE / "checkpoints/l8k1p2b_mixed_seed71/run_20260826_175205/checkpoint-50462",
    "3b_dense": BASE / "checkpoints/l8k3b_dense_60b/run_20260720_074219/checkpoint-100000",
    "3b_mixed": BASE / "checkpoints/l8k3b_mixed_60b/run_20260722_084223/checkpoint-100000",
}
CAL = {
    ("1p2b_dense_s71", 8192): OUT / "calibration/1p2b_dense_s71/L8192_dense.tsv",
    ("1p2b_dense_s71", 30720): OUT / "calibration/1p2b_dense_s71/L30720_dense.tsv",
    ("1p2b_mixed_s71", 8192): OUT / "calibration/1p2b_mixed_s71/L8192_dense.tsv",
    ("1p2b_mixed_s71", 30720): OUT / "calibration/1p2b_mixed_s71/L30720_dense.tsv",
    ("3b_dense", 8192): REPO / "eval/results/TEMPERATURE_PROTOCOL_20260906/3b_dense/L8192_dense.tsv",
    ("3b_dense", 30720): REPO / "eval/results/TEMPERATURE_PROTOCOL_20260906/3b_dense/L30720_dense.tsv",
    ("3b_mixed", 8192): REPO / "eval/results/TEMPERATURE_PROTOCOL_20260906/3b_mixed/L8192_dense.tsv",
    ("3b_mixed", 30720): REPO / "eval/results/TEMPERATURE_PROTOCOL_20260906/3b_mixed/L30720_dense.tsv",
}


def selected_tau(path: Path) -> float | None:
    try:
        with path.open(newline="") as handle:
            rows = [r for r in csv.DictReader(handle, delimiter="\t") if r["split"] == "cal"]
        values = {}
        for row in rows:
            values.setdefault(float(row["tau"]), []).append(float(row["avg_nll"]))
        complete = [(sum(v) / len(v), tau) for tau, v in values.items() if len(v) == 3]
        return min(complete)[1] if complete else None
    except (OSError, ValueError, KeyError):
        return None


def file_rows(path: Path) -> int:
    try:
        return max(0, sum(1 for _ in path.open()) - 1)
    except OSError:
        return 0


jobs = []
def add(name, out, cmd_factory, need, dependency=None):
    jobs.append(dict(name=name, out=out, cmd_factory=cmd_factory,
                     need=need, dependency=dependency))

# Confirmatory seed-71 calibration: selection windows and held-out PPL are disjoint.
for label in ("1p2b_dense_s71", "1p2b_mixed_s71"):
    for length, windows in ((8192, 8), (30720, 2)):
        out = CAL[(label, length)]
        name = f"cal_{label}_L{length}"
        add(name, out, lambda label=label, length=length, windows=windows, out=out: [
            PY, "eval/temperature_protocol_eval_20260906.py",
            "--checkpoint", str(MODELS[label]), "--label", label,
            "--eval-len", str(length), "--protocol", "dense",
            "--windows", str(windows), "--out", str(out),
        ], 42)

# Teacher-forced cross-temperature battery at 30k. Every arm gets .80, .85, and 1.
for label, checkpoint in MODELS.items():
    for tau in (0.8, 0.85, 1.0):
        for task in ("passkey", "niah_multikey", "niah_multivalue", "vt"):
            out = OUT / "retrieval_cross" / label / f"L30720_{task}_tau{tau:g}.tsv"
            name = f"retr30_{label}_{task}_tau{tau:g}"
            if task == "passkey":
                factory = lambda label=label, checkpoint=checkpoint, tau=tau, task=task, out=out, name=name: [
                    PY, "eval/passkey_temperature_eval_20260906.py",
                    "--checkpoint", str(checkpoint), "--label", name,
                    "--tokenizer-path", TOK, "--deploy-sparsity", "dense",
                    "--depths", *DEPTHS, "--n-per-depth", "100", "--batch-size", "1",
                    "--eval-len", "30720", "--block-size", "128", "--mask-mode", "resampled",
                    "--example-seed", "0", "--sampling-seed", "0", "--device", "cuda",
                    "--attention-temperature", str(tau), "--tsv-output", str(out),
                ]
            else:
                factory = lambda label=label, checkpoint=checkpoint, tau=tau, task=task, out=out, name=name: [
                    PY, "eval/ruler_eval.py", "--checkpoint", str(checkpoint),
                    "--label", name, "--task", task, "--tokenizer-path", TOK,
                    "--deploy-sparsity", "dense", "--depths", *DEPTHS,
                    "--n-per-depth", "100", "--batch-size", "1", "--eval-len", "30720",
                    "--block-size", "128", "--mask-mode", "resampled", "--device", "cuda",
                    "--attention-temperature", str(tau), "--tsv-output", str(out),
                ]
            add(name, out, factory, 5)

# Native-length retrieval at tau=1 and the independently PPL-selected tau.
for label, checkpoint in MODELS.items():
    cal_path = CAL[(label, 8192)]
    for task in ("passkey", "niah_multikey", "niah_multivalue", "vt"):
        for mode in ("tau1", "selected"):
            out = OUT / "retrieval_native" / label / f"L8192_{task}_{mode}.tsv"
            name = f"retr8_{label}_{task}_{mode}"
            def factory(label=label, checkpoint=checkpoint, task=task, mode=mode,
                        out=out, cal_path=cal_path, name=name):
                tau = 1.0 if mode == "tau1" else selected_tau(cal_path)
                if tau is None:
                    raise RuntimeError("calibration not ready")
                common = ["--checkpoint", str(checkpoint), "--label", name,
                          "--tokenizer-path", TOK, "--deploy-sparsity", "dense",
                          "--depths", *DEPTHS, "--n-per-depth", "100", "--batch-size", "1",
                          "--eval-len", "8192", "--block-size", "128", "--mask-mode", "resampled",
                          "--device", "cuda", "--attention-temperature", str(tau),
                          "--tsv-output", str(out)]
                return ([PY, "eval/passkey_temperature_eval_20260906.py", *common,
                         "--example-seed", "0", "--sampling-seed", "0"] if task == "passkey"
                        else [PY, "eval/ruler_eval.py", *common, "--task", task,
                              "--example-seed", "0", "--sampling-seed", "0"])
            add(name, out, factory, 5, cal_path if mode == "selected" else None)

# Greedy generation on fixed examples at tau=1 and the selected 30k temperature.
for label, checkpoint in MODELS.items():
    cal_path = CAL[(label, 30720)]
    for task in ("passkey", "niah_multikey"):
        for mode in ("tau1", "selected"):
            out = OUT / "generation" / label / f"L30720_{task}_{mode}.tsv"
            name = f"gen30_{label}_{task}_{mode}"
            def factory(label=label, checkpoint=checkpoint, task=task, mode=mode,
                        out=out, cal_path=cal_path, name=name):
                tau = 1.0 if mode == "tau1" else selected_tau(cal_path)
                if tau is None:
                    raise RuntimeError("calibration not ready")
                return [PY, "eval/temperature_generation_eval_20260907.py",
                        "--checkpoint", str(checkpoint), "--label", name,
                        "--task", task, "--tokenizer-path", TOK, "--eval-len", "30720",
                        "--attention-temperature", str(tau), "--depths", *DEPTHS,
                        "--n-per-depth", "5", "--example-seed", "0", "--device", "cuda",
                        "--tsv-output", str(out)]
            add(name, out, factory, 25, cal_path if mode == "selected" else None)


def valid(job):
    return file_rows(job["out"]) >= job["need"]


def ready(job):
    return job["dependency"] is None or selected_tau(job["dependency"]) is not None


def assigned(job):
    return sum(map(ord, job["name"])) % 2 == args.shard


jobs = [job for job in jobs if assigned(job)]
gpus = [int(x) for x in args.gpus.split(",")]
running, attempts = {}, {}
env0 = dict(os.environ, PYTHONPATH=str(REPO),
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
print(f"SHARD={args.shard} JOBS={len(jobs)} DONE={sum(valid(j) for j in jobs)}", flush=True)
while True:
    for gpu, (job, proc, handle) in list(running.items()):
        if proc.poll() is None:
            continue
        handle.close()
        ok = proc.returncode == 0 and valid(job)
        print("DONE", gpu, job["name"], proc.returncode, ok, flush=True)
        if not ok:
            (CLAIMS / job["name"]).unlink(missing_ok=True)
            attempts[job["name"]] = attempts.get(job["name"], 0) + 1
        del running[gpu]
    for gpu in gpus:
        if gpu in running:
            continue
        job = next((j for j in jobs if ready(j) and not valid(j)
                    and attempts.get(j["name"], 0) < 2
                    and not (CLAIMS / j["name"]).exists()), None)
        if job is None:
            continue
        if not MODELS.get(job["name"].split("_")[1], Path("/")).exists() and job["name"].startswith("never"):
            attempts[job["name"]] = 2
            continue
        try:
            (CLAIMS / job["name"]).touch(exist_ok=False)
            cmd = job["cmd_factory"]()
        except (FileExistsError, RuntimeError):
            continue
        job["out"].parent.mkdir(parents=True, exist_ok=True)
        handle = (LOGS / f"{job['name']}.log").open("a")
        proc = subprocess.Popen(cmd, cwd=REPO,
                                env=dict(env0, CUDA_VISIBLE_DEVICES=str(gpu)),
                                stdout=handle, stderr=subprocess.STDOUT)
        running[gpu] = (job, proc, handle)
        print("START", gpu, job["name"], flush=True)
    unfinished = [j for j in jobs if not valid(j)]
    runnable = [j for j in unfinished if ready(j) and attempts.get(j["name"], 0) < 2
                and not (CLAIMS / j["name"]).exists()]
    waiting = [j for j in unfinished if not ready(j)]
    if not running and not runnable and not waiting:
        break
    time.sleep(5)
print(f"COMPLETE={sum(valid(j) for j in jobs)}/{len(jobs)}", flush=True)
