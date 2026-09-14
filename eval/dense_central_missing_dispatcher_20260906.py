#!/usr/bin/env python3
"""Fill genuinely missing 1.2B dense-deployment PPL/retrieval cells.

Run concurrently on multiple pods. Atomic claim directories prevent duplicates.
Profiles: short = <=24k work; long = 30k work.
"""
import argparse, os, subprocess, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--gpus", default="0,1,2,3")
ap.add_argument("--profile", choices=("short", "long", "all"), default="all")
args = ap.parse_args()

BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
OUT = REPO / "eval/results/DENSE_CENTRAL_MISSING_20260906"
LOGS = OUT / "logs"
CLAIMS = OUT / ".claims"
for p in (OUT, LOGS, CLAIMS): p.mkdir(parents=True, exist_ok=True)
PY = "/mloscratch/homes/navasard/conda/bin/python3.13"
TOK = "/mloscratch/homes/navasard/qwen3_06b_base"
DATA = {
    "fineweb": "/mloscratch/homes/navasard/data/fineweb_val_seed42",
    "pg19": "/mloscratch/homes/navasard/data/pg19_ood_windows",
    "arxiv": "/mloscratch/homes/navasard/data/arxiv_ood_windows",
}
CK = {
    "dense_s70": BASE / "checkpoints/l8k1p2b_dense_seed70/run_20260823_043810/checkpoint-50462",
    "dense_s71": BASE / "checkpoints/l8k1p2b_dense_seed71/run_20260823_140253/checkpoint-50462",
    "mixed_s71": BASE / "checkpoints/l8k1p2b_mixed_seed71/run_20260826_175205/checkpoint-50462",
    "mixed_s72": BASE / "checkpoints/l8k1p2b_mixed_seed72/run_20260827_071551/checkpoint-50462",
}
DEPTHS = ["0.1", "0.3", "0.5", "0.7", "0.9"]
JOBS = []

def add(name, length, out, cmd):
    JOBS.append(dict(name=name, length=length, out=out, cmd=cmd))

# Mixed seed 72 has no dense-deployment PPL matrix: fill 8/16/24/30k x 3 corpora.
for length, windows in ((8192,48), (16384,24), (24576,16), (30720,16)):
    for corpus, data in DATA.items():
        name = f"ppl_mixed_s72_{length}_{corpus}"
        out = OUT / "ppl" / "mixed_s72" / f"{length}_{corpus}.tsv"
        cmd = [PY, "-m", "eval.sparse_eval", "--checkpoints", str(CK["mixed_s72"]),
               "--tokenizer-path", TOK, "--deploy-sparsity", "dense", "--eval-len", str(length),
               "--block-size", "128", "--mask-mode", "resampled", "--pretokenized-dir", data,
               "--max-windows", str(windows), "--batch-size", "1", "--tsv-output", str(out)]
        add(name, length, out, cmd)

# Canonical dense retrieval battery = passkey + 3 RULER tasks at 8k and 30k, n=100/depth.
# Existing exact cells: mixed71 all; dense71 passkey8; mixed70 results are invalid/gated on repair.
missing = {
    "dense_s70": {8192: ("passkey","niah_multikey","niah_multivalue","vt"),
                  30720: ("passkey","niah_multikey","niah_multivalue","vt")},
    "dense_s71": {8192: ("niah_multikey","niah_multivalue","vt"),
                  30720: ("passkey","niah_multikey","niah_multivalue","vt")},
    "mixed_s72": {8192: ("passkey","niah_multikey","niah_multivalue","vt"),
                  30720: ("passkey","niah_multikey","niah_multivalue","vt")},
}
for arm, bylen in missing.items():
    for length, tasks in bylen.items():
        for task in tasks:
            name = f"retr_{arm}_{length}_{task}"
            out = OUT / "retrieval" / arm / f"{length}_{task}.tsv"
            if task == "passkey":
                cmd = [PY, "eval/passkey_eval.py", "--checkpoint", str(CK[arm]), "--label", name,
                       "--tokenizer-path", TOK, "--deploy-sparsity", "dense", "--depths", *DEPTHS,
                       "--n-per-depth", "100", "--batch-size", "1", "--eval-len", str(length),
                       "--block-size", "128", "--mask-mode", "resampled", "--example-seed", "0",
                       "--sampling-seed", "0", "--device", "cuda", "--tsv-output", str(out)]
            else:
                cmd = [PY, "eval/ruler_eval.py", "--checkpoint", str(CK[arm]), "--label", name,
                       "--task", task, "--tokenizer-path", TOK, "--deploy-sparsity", "dense",
                       "--depths", *DEPTHS, "--n-per-depth", "100", "--batch-size", "1",
                       "--eval-len", str(length), "--block-size", "128", "--mask-mode", "resampled",
                       "--device", "cuda",
                       "--tsv-output", str(out)]
            add(name, length, out, cmd)

def valid(j):
    try:
        need = 2 if j["name"].startswith("ppl_") else 6
        return j["out"].is_file() and sum(1 for _ in j["out"].open()) >= need
    except OSError: return False

def selected(j):
    return args.profile == "all" or (args.profile == "short" and j["length"] < 30720) or (args.profile == "long" and j["length"] == 30720)

jobs = [j for j in JOBS if selected(j)]
gpus = [int(x) for x in args.gpus.split(",")]
running = {}
attempts = {}
env0 = dict(os.environ, PYTHONPATH=str(REPO), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")

def claim(j):
    try: (CLAIMS / j["name"]).mkdir(); return True
    except FileExistsError: return False

def next_job():
    for j in jobs:
        if valid(j) or attempts.get(j["name"], 0) >= 2: continue
        if claim(j): return j
    return None

print(f"PROFILE={args.profile} JOBS={len(jobs)} ALREADY={sum(valid(j) for j in jobs)}", flush=True)
while True:
    for gpu, (j,p,h) in list(running.items()):
        if p.poll() is None: continue
        h.close(); ok = p.returncode == 0 and valid(j)
        print("DONE", gpu, j["name"], p.returncode, ok, flush=True)
        if not ok:
            try: (CLAIMS / j["name"]).rmdir()
            except OSError: pass
        del running[gpu]
    for gpu in gpus:
        if gpu in running: continue
        j = next_job()
        if j is None: break
        attempts[j["name"]] = attempts.get(j["name"], 0) + 1
        j["out"].parent.mkdir(parents=True, exist_ok=True)
        h = (LOGS / f'{j["name"]}.log').open("a")
        env = dict(env0, CUDA_VISIBLE_DEVICES=str(gpu))
        p = subprocess.Popen(j["cmd"], cwd=REPO, env=env, stdout=h, stderr=subprocess.STDOUT)
        running[gpu] = (j,p,h)
        print("START", gpu, j["name"], flush=True)
    pending = [j for j in jobs if not valid(j) and attempts.get(j["name"],0) < 2 and not (CLAIMS/j["name"]).exists()]
    if not running and not pending: break
    time.sleep(5)
failed = [j["name"] for j in jobs if not valid(j)]
print(f"COMPLETE={len(jobs)-len(failed)}/{len(jobs)} FAILED={failed}", flush=True)
