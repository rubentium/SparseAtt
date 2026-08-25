#!/usr/bin/env python3
"""Pinned matched MoBA PPL evaluation for the five 365M dropout-p28 controls.

This is the dropout-only counterpart of run_pinned_365m_matched.py.  It uses
the same corpora, context lengths, token-matched window counts, block size and
top-k ladders, while pinning every seed to its completed checkpoint-44000.
"""

from __future__ import annotations

import argparse
import json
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
REQUIRED_CHECKPOINT_FILES = (
    "model.pt",
    "training_state.pt",
    "config.json",
)


def checkpoint(seed: int) -> Path:
    family = CHECKPOINTS / f"l8k365m_dense_dropout_p28_seed{seed}"
    matches = sorted(family.glob("run_*/checkpoint-44000"))
    complete = [
        candidate
        for candidate in matches
        if all(
            (candidate / filename).is_file()
            and (candidate / filename).stat().st_size > 0
            for filename in REQUIRED_CHECKPOINT_FILES
        )
    ]
    if len(complete) != 1:
        raise RuntimeError(
            f"expected one complete checkpoint-44000 for dropout-p28 seed {seed}; "
            f"found {complete}"
        )
    return complete[0]


def complete(tsv: Path, expected_rows: int) -> bool:
    if not tsv.exists():
        return False
    return len([line for line in tsv.read_text().splitlines() if line.strip()]) == expected_rows + 1


def build_jobs(output: Path) -> list[dict[str, object]]:
    jobs: list[dict[str, object]] = []
    for eval_len, (ladder, windows) in SPANS.items():
        for seed in SEEDS:
            saved = checkpoint(seed)
            for corpus, corpus_path in CORPORA.items():
                name = f"{eval_len}_dropout_p28_seed{seed}_{corpus}"
                tsv = (
                    output
                    / "dropout_p28"
                    / "ppl"
                    / f"ppl_{eval_len}_topk_365m_dropout_p28_seed{seed}_{corpus}.tsv"
                )
                command = [
                    PYTHON,
                    "eval/moba_eval.py",
                    "--mode",
                    "ppl",
                    "--checkpoint",
                    str(saved),
                    "--tokenizer-path",
                    TOKENIZER,
                    "--label",
                    f"365m_dropout_p28_seed{seed}",
                    "--top-k",
                    *map(str, ladder),
                    "--eval-len",
                    str(eval_len),
                    "--block-size",
                    "128",
                    "--batch-size",
                    "1",
                    "--pretokenized-dir",
                    str(corpus_path),
                    "--max-windows",
                    str(windows),
                    "--tsv-output",
                    str(tsv),
                ]
                jobs.append(
                    {
                        "name": name,
                        "tsv": tsv,
                        "rows": len(ladder),
                        "command": command,
                        "checkpoint": str(saved),
                    }
                )
    return jobs


def run_worker(gpu: int, jobs: list[dict[str, object]]) -> list[str]:
    failures: list[str] = []
    environment = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(gpu),
        PYTHONPATH=str(REPO),
        PYTHONUSERBASE="/mloscratch/homes/navasard/pylibs",
        HF_HOME="/mloscratch/homes/navasard/hf_cache",
        TOKENIZERS_PARALLELISM="false",
    )
    for index, job in enumerate(jobs, start=1):
        name = str(job["name"])
        tsv = Path(job["tsv"])
        expected_rows = int(job["rows"])
        if complete(tsv, expected_rows):
            print(f"[skip] gpu{gpu} {name}", flush=True)
            continue
        tsv.parent.mkdir(parents=True, exist_ok=True)
        log = tsv.with_suffix(".log")
        started = time.time()
        print(f"[start] gpu{gpu} {name} ({index}/{len(jobs)})", flush=True)
        with log.open("w") as handle:
            result = subprocess.run(
                list(job["command"]),
                cwd=REPO,
                env=environment,
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
        duration = (time.time() - started) / 60
        if result.returncode == 0 and complete(tsv, expected_rows):
            print(f"[ok] gpu{gpu} {name} ({duration:.1f}m)", flush=True)
        else:
            failures.append(name)
            print(f"[FAIL] gpu{gpu} {name} rc={result.returncode}; see {log}", flush=True)
    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gpus", type=int, default=5)
    args = parser.parse_args()
    if args.gpus < 1 or args.gpus > 5:
        raise SystemExit("--gpus must be between 1 and 5")

    jobs = build_jobs(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "design": "dropout-p28 arm of pinned matched 365M MoBA PPL grid",
        "job_count": len(jobs),
        "gpus": args.gpus,
        "corpora": {name: str(path) for name, path in CORPORA.items()},
        "spans": {
            str(length): {"top_k": list(ladder), "windows": windows}
            for length, (ladder, windows) in SPANS.items()
        },
        "checkpoints": {str(seed): str(checkpoint(seed)) for seed in SEEDS},
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    queues = [jobs[gpu :: args.gpus] for gpu in range(args.gpus)]
    print(
        f"[dispatch] {len(jobs)} jobs across {args.gpus} GPUs; "
        f"queue sizes={[len(queue) for queue in queues]}",
        flush=True,
    )
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=args.gpus) as pool:
        futures = [pool.submit(run_worker, gpu, queues[gpu]) for gpu in range(args.gpus)]
        for future in futures:
            failures.extend(future.result())

    completed = sum(complete(Path(job["tsv"]), int(job["rows"])) for job in jobs)
    summary = {"completed": completed, "total": len(jobs), "failures": failures}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    return 1 if failures or completed != len(jobs) else 0


if __name__ == "__main__":
    sys.exit(main())
