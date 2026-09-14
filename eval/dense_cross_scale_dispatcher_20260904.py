#!/usr/bin/env python3
"""Complete the paper's dense-deployment context-extension PPL matrix."""
import argparse
import csv
import os
import subprocess
import time
from pathlib import Path

BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
OUT = REPO / "eval/results/DENSE_CONTEXT_EXTENSION_CROSS_SCALE_20260904"
PY = "/mloscratch/homes/navasard/conda/bin/python3.13"
TOK = "/mloscratch/homes/navasard/qwen3_06b_base"
DATA = {
    "fineweb": BASE.parent / "data/fineweb_val_seed42",
    "pg19": BASE.parent / "data/pg19_ood_windows",
    "arxiv": BASE.parent / "data/arxiv_ood_windows",
}
WINDOWS = {8192: 48, 16384: 24, 24576: 16, 30720: 12}
CK = {
    "365m_dense_s42": BASE / "checkpoints/l8k365m_dense/run_20260707_034553/checkpoint-44000",
    "365m_mixed_s42": BASE / "checkpoints/l8k365m_mixed_seed42/run_20260719_234149/checkpoint-44000",
    "365m_dense_s43": BASE / "checkpoints/l8k365m_dense_seed43/run_20260722_221755/checkpoint-44000",
    "365m_mixed_s43": BASE / "checkpoints/l8k365m_mixed_seed43/run_20260719_234149/checkpoint-44000",
    "365m_dense_s44": BASE / "checkpoints/l8k365m_dense_seed44/run_20260722_223953/checkpoint-44000",
    "365m_mixed_s44": BASE / "checkpoints/l8k365m_mixed_seed44/run_20260722_221755/checkpoint-44000",
    "365m_dense_s45": BASE / "checkpoints/l8k365m_dense_seed45/run_20260722_221755/checkpoint-44000",
    "365m_mixed_s45": BASE / "checkpoints/l8k365m_mixed_seed45/run_20260722_223953/checkpoint-44000",
    "365m_dense_s46": BASE / "checkpoints/l8k365m_dense_seed46/run_20260722_223953/checkpoint-44000",
    "365m_mixed_s46": BASE / "checkpoints/l8k365m_mixed_seed46/run_20260722_223953/checkpoint-44000",
    "365m_dense_s47": BASE / "checkpoints/l8k365m_dense_seed47/run_20260820_031247/checkpoint-44000",
    "365m_mixed_s47": BASE / "checkpoints/l8k365m_mixed_seed47/run_20260820_031812/checkpoint-44000",
    "3b_dense": BASE / "checkpoints/l8k3b_dense_60b/run_20260720_074219/checkpoint-100000",
    "3b_mixed": BASE / "checkpoints/l8k3b_mixed_60b/run_20260722_084223/checkpoint-100000",
}


def valid(path: Path) -> bool:
    if not path.is_file() or not path.stat().st_size:
        return False
    try:
        rows = list(csv.DictReader(path.open(), delimiter="\t"))
        return len(rows) == 1 and rows[0].get("deploy_sparsity") == "dense" and rows[0].get("perplexity") not in {None, ""}
    except (OSError, csv.Error):
        return False


def add(jobs, label, length, corpus):
    checkpoint = CK[label]
    output = OUT / label / f"{length}_{corpus}.tsv"
    command = [
        PY, "-m", "eval.sparse_eval", "--checkpoints", str(checkpoint),
        "--tokenizer-path", TOK, "--deploy-sparsity", "dense",
        "--eval-len", str(length), "--block-size", "128", "--mask-mode", "resampled",
        "--pretokenized-dir", str(DATA[corpus]), "--max-windows", str(WINDOWS[length]),
        "--batch-size", "1", "--tsv-output", str(output),
    ]
    jobs.append((f"{label}_{length}_{corpus}", output, command))


def build():
    jobs_365 = []
    # Highest-value hole: 30k. Existing exact rows are Mixed 42/43 (all corpora)
    # and Dense 43 (PG19/arXiv).
    for seed in range(42, 48):
        for arm in ("dense", "mixed"):
            label = f"365m_{arm}_s{seed}"
            for corpus in DATA:
                already = (arm == "mixed" and seed in {42, 43}) or (arm == "dense" and seed == 43 and corpus in {"pg19", "arxiv"})
                if not already:
                    add(jobs_365, label, 30720, corpus)
    # 24k exists for seeds 44--47; fill seeds 42--43.
    for seed in (42, 43):
        for arm in ("dense", "mixed"):
            for corpus in DATA:
                add(jobs_365, f"365m_{arm}_s{seed}", 24576, corpus)
    # Seed 47 is the only 8k/16k hole.
    for length in (8192, 16384):
        for arm in ("dense", "mixed"):
            for corpus in DATA:
                add(jobs_365, f"365m_{arm}_s47", length, corpus)

    jobs_3b = []
    for arm in ("dense", "mixed"):
        for corpus in DATA:
            add(jobs_3b, f"3b_{arm}", 24576, corpus)
    return jobs_365, jobs_3b


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=("365a", "365b", "3b"), required=True)
    parser.add_argument("--gpus", default="0,1,2,3,4")
    args = parser.parse_args()
    jobs_365, jobs_3b = build()
    # Alternating assignment balances expensive lengths and arms across two pods.
    jobs = jobs_3b if args.group == "3b" else jobs_365[0::2] if args.group == "365a" else jobs_365[1::2]
    missing_paths = [str(CK[name]) for name in CK if not CK[name].is_dir()]
    missing_paths += [str(path) for path in DATA.values() if not path.is_dir()]
    print(f"group={args.group} jobs={len(jobs)} pending={sum(not valid(x[1]) for x in jobs)}", flush=True)
    if missing_paths:
        print("MISSING\n" + "\n".join(missing_paths), flush=True)
        raise SystemExit(2)
    pending = [job for job in jobs if not valid(job[1])]
    gpus = [int(value) for value in args.gpus.split(",")]
    running = {}
    attempts = {}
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
    failed = [job[0] for job in jobs if not valid(job[1])]
    print(f"COMPLETE={len(jobs)-len(failed)}/{len(jobs)} failed={failed}", flush=True)


if __name__ == "__main__":
    main()
