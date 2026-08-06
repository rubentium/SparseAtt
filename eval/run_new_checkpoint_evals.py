#!/usr/bin/env python3
"""Evaluate the newly completed MoBA and Mixed confirmation checkpoints."""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import time
from pathlib import Path


BASE = Path("/mloscratch/homes/navasard/sparse")
ROOT = BASE / "SparseAtt"
CHECKPOINTS = BASE / "checkpoints"
TOKENIZER = BASE.parent / "qwen3_06b_base"
OUTPUT = ROOT / "eval/results/NEW_CONFIRMATIONS_20260721"
LOGS = OUTPUT / "logs"
CLAIMS = OUTPUT / ".claims"
PYTHON = "/mloscratch/homes/navasard/conda/bin/python3.13"
DATASETS = {
    "fineweb": "/mloscratch/homes/navasard/data/fineweb_val_seed42",
    "pg19": "/mloscratch/homes/navasard/data/pg19_ood_windows",
    "arxiv": "/mloscratch/homes/navasard/data/arxiv_ood_windows",
}
DEPTHS = ["0.1", "0.3", "0.5", "0.7", "0.9"]


def final_checkpoint(directory: str, step: int) -> str | None:
    matches = sorted(
        glob.glob(str(CHECKPOINTS / directory / "run_*" / f"checkpoint-{step}"))
    )
    return matches[-1] if matches else None


def add_job(jobs, name, checkpoint, command, output):
    jobs.append(
        {
            "name": name,
            "checkpoint": checkpoint,
            "command": command,
            "output": str(output),
            "log": str(LOGS / f"{name}.log"),
        }
    )


def topk_ppl(jobs, tag, checkpoint, eval_len, budgets, max_windows):
    for dataset, data_path in DATASETS.items():
        output = OUTPUT / f"ppl_{tag}_topk_{dataset}.tsv"
        add_job(
            jobs,
            f"ppl_{tag}_topk_{dataset}",
            checkpoint,
            [
                PYTHON,
                "eval/moba_eval.py",
                "--mode",
                "ppl",
                "--checkpoint",
                "__CHECKPOINT__",
                "--tokenizer-path",
                str(TOKENIZER),
                "--label",
                tag,
                "--top-k",
                *map(str, budgets),
                "--eval-len",
                str(eval_len),
                "--batch-size",
                "1" if eval_len >= 30720 else "2",
                "--pretokenized-dir",
                data_path,
                "--max-windows",
                str(max_windows),
                "--tsv-output",
                str(output),
            ],
            output,
        )


def random_ppl(jobs, tag, checkpoint, eval_len, budgets, max_windows):
    for dataset, data_path in DATASETS.items():
        output = OUTPUT / f"ppl_{tag}_random_{dataset}.tsv"
        add_job(
            jobs,
            f"ppl_{tag}_random_{dataset}",
            checkpoint,
            [
                PYTHON,
                "-m",
                "eval.sparse_eval",
                "--checkpoints",
                "__CHECKPOINT__",
                "--tokenizer-path",
                str(TOKENIZER),
                "--deploy-pattern",
                "random",
                "--deploy-sparsity",
                *map(str, budgets),
                "--eval-len",
                str(eval_len),
                "--batch-size",
                "1" if eval_len >= 30720 else "2",
                "--pretokenized-dir",
                data_path,
                "--max-windows",
                str(max_windows),
                "--mask-mode",
                "resampled",
                "--mask-pool-size",
                "128",
                "--tsv-output",
                str(output),
            ],
            output,
        )


def build_jobs(sample_count):
    jobs = []
    moba_30k = lambda: final_checkpoint("l30k1_2b_moba", 37465)
    mixed_8k_s42 = lambda: final_checkpoint("l8k365m_mixed_seed42", 44000)
    mixed_8k_s43 = lambda: final_checkpoint("l8k365m_mixed_seed43", 44000)
    mixed_30k_s42 = lambda: final_checkpoint("l30k365m_mixed_seed42", 11700)

    topk_ppl(jobs, "1p2b_native30k_moba", moba_30k, 30720, [240, 120, 60, 30, 15], 12)
    for task in ("niah_multikey", "niah_multivalue", "vt"):
        output = OUTPUT / f"ruler_1p2b_native30k_moba_{task}.tsv"
        add_job(
            jobs,
            f"ruler_1p2b_native30k_moba_{task}",
            moba_30k,
            [
                PYTHON,
                "eval/moba_eval.py",
                "--mode",
                "ruler",
                "--checkpoint",
                "__CHECKPOINT__",
                "--tokenizer-path",
                str(TOKENIZER),
                "--label",
                "1p2b_native30k_moba",
                "--top-k",
                "240",
                "120",
                "60",
                "30",
                "15",
                "--task",
                task,
                "--depths",
                *DEPTHS,
                "--n-per-depth",
                str(sample_count),
                "--batch-size",
                "1",
                "--eval-len",
                "30720",
                "--tsv-output",
                str(output),
            ],
            output,
        )

    for seed, checkpoint in (("s42", mixed_8k_s42), ("s43", mixed_8k_s43)):
        for length, topk, random, windows in (
            (8192, [64, 31, 16, 8, 4], ["dense", 31, 16, 8, 4], 48),
            (16384, [128, 64, 32, 16, 8], ["dense", 64, 32, 16, 8], 24),
            (30720, [240, 120, 60, 30, 15], ["dense", 120, 60, 30, 15], 12),
        ):
            tag = f"365m_mixed8k_{seed}_at{length // 1024}k"
            topk_ppl(jobs, tag, checkpoint, length, topk, windows)
            random_ppl(jobs, tag, checkpoint, length, random, windows)

    topk_ppl(
        jobs,
        "365m_native30k_mixed_s42",
        mixed_30k_s42,
        30720,
        [240, 120, 60, 30, 15],
        12,
    )
    random_ppl(
        jobs,
        "365m_native30k_mixed_s42",
        mixed_30k_s42,
        30720,
        ["dense", 120, 60, 30, 15],
        12,
    )
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--mem-free-mib", type=int, default=3000)
    args = parser.parse_args()
    gpus = [int(value) for value in args.gpus.split(",")]

    for directory in (OUTPUT, LOGS, CLAIMS):
        directory.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs(args.n)
    by_name = {job["name"]: job for job in jobs}
    attempts = {}
    running = {}
    environment = dict(
        os.environ,
        PYTHONUSERBASE="/mloscratch/homes/navasard/pylibs",
        HF_HOME="/mloscratch/homes/navasard/hf_cache",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )

    def log(message):
        print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)

    def gpu_free(gpu):
        try:
            used = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                    "-i",
                    str(gpu),
                ],
                text=True,
            ).strip()
            return int(used) < args.mem_free_mib
        except Exception:
            return False

    def actionable():
        return [
            job
            for job in jobs
            if not Path(job["output"]).exists()
            and attempts.get(job["name"], 0) < 3
        ]

    def claim_next():
        for job in actionable():
            checkpoint = job["checkpoint"]()
            if checkpoint is None:
                continue
            claim = CLAIMS / job["name"]
            try:
                claim.mkdir()
            except FileExistsError:
                continue
            command = [
                checkpoint if value == "__CHECKPOINT__" else value
                for value in job["command"]
            ]
            return job, command, checkpoint
        return None

    log(f"staged jobs={len(jobs)} gpus={gpus}")
    last_wait = 0.0
    while True:
        for gpu in list(running):
            name, process, handle, job = running[gpu]
            if process.poll() is None:
                continue
            handle.close()
            complete = Path(job["output"]).exists()
            log(f"DONE gpu{gpu} {name} rc={process.returncode} output={complete}")
            if not complete:
                try:
                    (CLAIMS / name).rmdir()
                except OSError:
                    pass
            del running[gpu]

        for gpu in [gpu for gpu in gpus if gpu not in running]:
            if not gpu_free(gpu):
                continue
            claimed = claim_next()
            if claimed is None:
                continue
            job, command, checkpoint = claimed
            attempts[job["name"]] = attempts.get(job["name"], 0) + 1
            handle = open(job["log"], "w")
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=dict(environment, CUDA_VISIBLE_DEVICES=str(gpu)),
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
            running[gpu] = (job["name"], process, handle, job)
            log(f"START gpu{gpu} {job['name']} checkpoint={checkpoint}")

        remaining = actionable()
        if not running and not remaining:
            break
        if not running and time.time() - last_wait > 120:
            blocked = sum(1 for job in remaining if job["checkpoint"]() is None)
            log(f"waiting: remaining={len(remaining)} blocked_on_checkpoint={blocked}")
            last_wait = time.time()
        time.sleep(5)

    failed = [job["name"] for job in jobs if not Path(job["output"]).exists()]
    log(f"COMPLETE done={len(jobs) - len(failed)}/{len(jobs)} failed={failed}")


if __name__ == "__main__":
    main()
