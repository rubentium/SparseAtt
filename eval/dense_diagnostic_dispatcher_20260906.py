#!/usr/bin/env python3
"""Resumable multi-pod dispatcher for true-dense mechanism diagnostics."""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--gpus", default="0,1,2,3")
ap.add_argument("--profile", choices=("a10040", "a10080"), required=True)
args = ap.parse_args()

BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
OUT = REPO / "eval/results/DENSE_DIAGNOSTICS_20260906"
LOGS, CLAIMS = OUT / "logs", OUT / ".claims"
for path in (OUT, LOGS, CLAIMS):
    path.mkdir(parents=True, exist_ok=True)
PY = "/mloscratch/homes/navasard/conda/bin/python3.13"

checkpoints = []
def add(label, size, family, path):
    checkpoints.append((label, size, family, Path(path)))

# Primary 365M pairs.
for seed in range(42, 48):
    dense_family = "l8k365m_dense" if seed == 42 else f"l8k365m_dense_seed{seed}"
    dense_run = "run_20260707_034553" if seed == 42 else ("run_20260722_221755" if seed in (43,45) else ("run_20260722_223953" if seed in (44,46) else "run_20260820_031247"))
    mixed_run = "run_20260719_234149" if seed in (42,43) else ("run_20260722_221755" if seed == 44 else ("run_20260722_223953" if seed in (45,46) else "run_20260820_031812"))
    add(f"365m_dense_s{seed}", "365m", "primary", BASE/f"checkpoints/{dense_family}/{dense_run}/checkpoint-44000")
    add(f"365m_mixed_s{seed}", "365m", "primary", BASE/f"checkpoints/l8k365m_mixed_seed{seed}/{mixed_run}/checkpoint-44000")

# Existing from-scratch causal controls: no retraining needed.
for seed in range(42, 47):
    add(f"365m_dropout_p28_s{seed}", "365m", "dropout_control", BASE/f"checkpoints/l8k365m_dense_dropout_p28_seed{seed}/run_20260819_050018/checkpoint-44000")
    rope_run = "run_20260819_153858" if seed == 44 else "run_20260819_153735"
    add(f"365m_ropectl_s{seed}", "365m", "rope_control", BASE/f"checkpoints/l8k365m_dense_ropectl_a1p0_seed{seed}/{rope_run}/checkpoint-44000")

# Replicated structured controls: fixed topology versus resampled topology at
# one matched intermediate budget. These are important for separating budget
# variation from exposure to any sparse graph.
static_runs = {
    42: "run_20260821_164416", 43: "run_20260821_164417",
    44: "run_20260821_180828", 45: "run_20260822_043537",
    46: "run_20260822_043537", 47: "run_20260822_043538",
}
resampled_runs = {
    42: "run_20260821_164416", 43: "run_20260821_164416",
    44: "run_20260821_180828", 45: "run_20260822_143256",
    46: "run_20260822_115035", 47: "run_20260822_133133",
}
for seed in range(42, 48):
    add(f"365m_static_nrb35_s{seed}", "365m", "structured_control",
        BASE/f"checkpoints/l8k365m_static_nrb35_seed{seed}/{static_runs[seed]}/checkpoint-44000")
    add(f"365m_resampled_nrb35_s{seed}", "365m", "structured_control",
        BASE/f"checkpoints/l8k365m_resampled_nrb35_seed{seed}/{resampled_runs[seed]}/checkpoint-44000")

# Valid 1.2B endpoints. Mixed seed70 is deliberately excluded: its 48,962 endpoint
# has the same DDP resume bookkeeping defect as the dense72 run under repair.
add("1p2b_legacy_dense_s42", "1p2b", "primary", BASE/"checkpoints/run_20260523_215035/checkpoint-50462")
add("1p2b_legacy_mixed_s42", "1p2b", "primary", BASE/"checkpoints/l8k1_2b_mixed/run_20260715_234103/checkpoint-50462")
add("1p2b_dense_s70", "1p2b", "primary", BASE/"checkpoints/l8k1p2b_dense_seed70/run_20260823_043810/checkpoint-50462")
add("1p2b_dense_s71", "1p2b", "primary", BASE/"checkpoints/l8k1p2b_dense_seed71/run_20260823_140253/checkpoint-50462")
add("1p2b_mixed_s71", "1p2b", "primary", BASE/"checkpoints/l8k1p2b_mixed_seed71/run_20260826_175205/checkpoint-50462")
add("1p2b_mixed_s72", "1p2b", "primary", BASE/"checkpoints/l8k1p2b_mixed_seed72/run_20260827_071551/checkpoint-50462")

add("3b_dense", "3b", "primary", BASE/"checkpoints/l8k3b_dense_60b/run_20260720_074219/checkpoint-100000")
add("3b_mixed", "3b", "primary", BASE/"checkpoints/l8k3b_mixed_60b/run_20260722_084223/checkpoint-100000")

# Native-30k 1.2B factorial. These are not 8k->long-context extension models,
# so they remain controls/appendix evidence rather than primary scale points.
add("1p2b_native30_dense", "1p2b", "structured_control", BASE/"checkpoints/l30k1_2b_dense/run_20260708_065119/checkpoint-37465")
add("1p2b_native30_mixed", "1p2b", "structured_control", BASE/"checkpoints/l30k1_2b_mixed/run_20260721_055708/checkpoint-37465")
add("1p2b_native30_fixed", "1p2b", "structured_control", BASE/"checkpoints/l30k1_2b_fixed/run_20260709_000503/checkpoint-37465")
add("1p2b_native30_resampled", "1p2b", "structured_control", BASE/"checkpoints/l30k1_2b_resampled/run_20260708_112209/checkpoint-37465")

length_windows = {8192: 24, 16384: 12, 24576: 8, 30720: 8}
jobs = []
for label, size, family, checkpoint in checkpoints:
    for length, windows in length_windows.items():
        # 40GB: all 365M plus short-context 1.2B. 80GB: long 1.2B and all 3B.
        on40 = size == "365m" or (size == "1p2b" and length <= 16384)
        selected = on40 if args.profile == "a10040" else not on40
        if not selected:
            continue
        name = f"{label}_{length}"
        result = OUT / "sweeps" / label / f"dense_diag_{length}.tsv"
        position = OUT / "position" / label / f"dense_position_{length}.tsv"
        cmd = [PY, "eval/dense_diagnostic_eval_20260906.py", "--checkpoint", str(checkpoint),
               "--label", label, "--eval-len", str(length), "--max-windows", str(windows),
               "--out", str(result), "--position-out", str(position)]
        # Controls answer dense PPL/position behavior; they do not need another
        # temperature/RoPE sensitivity sweep on top of their trained intervention.
        if family != "primary":
            cmd += ["--taus", "1.0", "--position-scales", "1.0"]
        jobs.append({"name": name, "result": result, "position": position,
                     "cmd": cmd, "family": family, "checkpoint": checkpoint,
                     "length": length})

def valid(job):
    if not job["result"].is_file() or not job["position"].is_file():
        return False
    try:
        with job["result"].open(newline="") as h:
            rows = list(csv.DictReader(h, delimiter="\t"))
        with job["position"].open(newline="") as h:
            pos = list(csv.DictReader(h, delimiter="\t"))
        settings = 9 if job["length"] == 8192 else 10
        control_settings = 1 if job["length"] == 8192 else 2
        expected = 3 * control_settings if job["family"] != "primary" else 3 * settings
        return len(rows) >= expected and len(pos) >= 3 * 8
    except Exception:
        return False

def claim(job):
    try:
        (CLAIMS/job["name"]).mkdir()
        return True
    except FileExistsError:
        return False

gpus = [int(x) for x in args.gpus.split(",")]
running, attempts = {}, {}
env0 = dict(os.environ, PYTHONPATH=str(REPO), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
print(f"PROFILE={args.profile} JOBS={len(jobs)} ALREADY={sum(valid(j) for j in jobs)}", flush=True)
while True:
    for gpu, (job, proc, handle) in list(running.items()):
        if proc.poll() is None:
            continue
        handle.close()
        ok = proc.returncode == 0 and valid(job)
        print("DONE", gpu, job["name"], proc.returncode, ok, flush=True)
        if not ok:
            try: (CLAIMS/job["name"]).rmdir()
            except OSError: pass
        del running[gpu]
    for gpu in gpus:
        if gpu in running:
            continue
        job = next((j for j in jobs if not valid(j) and attempts.get(j["name"], 0) < 2 and not (CLAIMS/j["name"]).exists()), None)
        if job is None:
            continue
        if not job["checkpoint"].is_dir() or not claim(job):
            attempts[job["name"]] = 2
            continue
        attempts[job["name"]] = attempts.get(job["name"], 0) + 1
        job["result"].parent.mkdir(parents=True, exist_ok=True)
        handle = (LOGS/f"{job['name']}.log").open("a")
        env = dict(env0, CUDA_VISIBLE_DEVICES=str(gpu))
        proc = subprocess.Popen(job["cmd"], cwd=REPO, env=env, stdout=handle, stderr=subprocess.STDOUT)
        running[gpu] = (job, proc, handle)
        print("START", gpu, job["name"], flush=True)
    pending = [j for j in jobs if not valid(j) and attempts.get(j["name"], 0) < 2 and not (CLAIMS/j["name"]).exists()]
    if not running and not pending:
        break
    time.sleep(5)
failed = [j["name"] for j in jobs if not valid(j)]
print(f"COMPLETE={len(jobs)-len(failed)}/{len(jobs)} FAILED={failed}", flush=True)
