#!/usr/bin/env python3
"""Pinned, standalone matched 365M Dense-vs-Mixed MoBA PPL evaluation.

The primary comparison uses exactly checkpoint-44000 from matching training seeds
42--46.  It intentionally does not choose each run's latest checkpoint and does
not import SparseAtt-baselines.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
PYTHON = "/mloscratch/homes/navasard/conda/bin/python3.13"
TOKENIZER = "/mloscratch/homes/navasard/qwen3_06b_base"
CHECKPOINTS = BASE / "checkpoints"
DATA = BASE.parent / "data"
SEEDS = (42, 43, 44, 45, 46)
CORPORA = {
    "arxiv": DATA / "arxiv_ood_windows",
    "fineweb": DATA / "fineweb_val_seed42",
    "pg19": DATA / "pg19_ood_windows",
}
SPANS = {
    8192: ((64, 31, 16, 8, 4), 48),
    12288: ((96, 48, 24, 12, 6), 32),
    16384: ((128, 64, 32, 16, 8), 24),
    24576: ((192, 96, 48, 24, 12), 16),
}


def checkpoint(arm: str, seed: int) -> Path:
    if arm == "dense":
        family = "l8k365m_dense" if seed == 42 else f"l8k365m_dense_seed{seed}"
    elif arm == "mixed":
        family = f"l8k365m_mixed_seed{seed}"
    else:
        raise ValueError(arm)
    matches = list((CHECKPOINTS / family).glob("run_*/checkpoint-44000"))
    if len(matches) != 1:
        raise RuntimeError(f"expected one checkpoint-44000 for {arm} seed {seed}; found {matches}")
    return matches[0]


def complete(tsv: Path, expected_rows: int) -> bool:
    if not tsv.exists():
        return False
    return len([line for line in tsv.read_text().splitlines() if line.strip()]) == expected_rows + 1


def build_jobs(output: Path, smoke: bool) -> list[tuple[str, Path, list[str]]]:
    if smoke:
        arms, seeds, spans, corpora = ("dense",), (42,), {8192: ((64, 4), 48)}, {"fineweb": CORPORA["fineweb"]}
    else:
        arms, seeds, spans, corpora = ("dense", "mixed"), SEEDS, SPANS, CORPORA
    jobs = []
    for eval_len, (ladder, windows) in spans.items():
        for arm in arms:
            for seed in seeds:
                ckpt = checkpoint(arm, seed)
                for corpus, corpus_path in corpora.items():
                    tsv = output / arm / "ppl" / f"ppl_{eval_len}_topk_365m_{arm}_seed{seed}_{corpus}.tsv"
                    command = [
                        PYTHON, "eval/moba_eval.py", "--mode", "ppl",
                        "--checkpoint", str(ckpt), "--tokenizer-path", TOKENIZER,
                        "--label", f"365m_{arm}_seed{seed}", "--top-k", *map(str, ladder),
                        "--eval-len", str(eval_len), "--block-size", "128", "--batch-size", "1",
                        "--pretokenized-dir", str(corpus_path), "--max-windows", str(windows),
                        "--tsv-output", str(tsv),
                    ]
                    jobs.append((f"{eval_len}_{arm}_seed{seed}_{corpus}", tsv, command))
    return jobs


def run_job(job: tuple[str, Path, list[str]], gpu: int) -> None:
    name, tsv, command = job
    tsv.parent.mkdir(parents=True, exist_ok=True)
    log = tsv.with_suffix(".log")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(REPO))
    with log.open("w") as handle:
        result = subprocess.run(command, cwd=REPO, env=env, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode or not complete(tsv, len(command[command.index("--top-k") + 1 : command.index("--eval-len")])):
        raise RuntimeError(f"{name} failed; see {log}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true", help="Dense seed-42 FineWeb, k=64 and k=4 only")
    parser.add_argument("--gpus", type=int, default=1)
    args = parser.parse_args()
    jobs = build_jobs(args.output, args.smoke)
    pending = [job for job in jobs if not complete(job[1], len(job[2][job[2].index("--top-k") + 1 : job[2].index("--eval-len")]))]
    print(f"{len(pending)} jobs pending ({len(jobs)} total)", flush=True)
    with ThreadPoolExecutor(max_workers=args.gpus) as pool:
        futures = [pool.submit(run_job, job, index % args.gpus) for index, job in enumerate(pending)]
        for future in futures:
            future.result()
    return 0


if __name__ == "__main__":
    sys.exit(main())
