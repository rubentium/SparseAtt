#!/usr/bin/env python3
"""Fill the missing multi-corpus H2O and sink-local PPL matrix."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path


BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
CHECKPOINT_ROOT = BASE / "checkpoints"
TOKENIZER = Path("/mloscratch/homes/navasard/qwen3_06b_base")
PYTHON = Path("/mloscratch/homes/navasard/conda/bin/python3.13")
OUTPUT = REPO / "eval/results/BROAD_OOD_HELDOUT_20260726"
DATASETS = {
    "fineweb": Path("/mloscratch/homes/navasard/data/fineweb_val_seed42"),
    "arxiv": Path("/mloscratch/homes/navasard/data/arxiv_ood_windows"),
    "gutenberg": Path("/mloscratch/homes/navasard/data/gutenberg_ood_windows"),
    "pubmed": Path("/mloscratch/homes/navasard/data/pubmed_ood_windows"),
}
LENGTHS = {
    8192: {"budgets": (8, 16, 32), "windows": 48},
    16384: {"budgets": (16, 32, 64), "windows": 24},
    30720: {"budgets": (30, 60, 120), "windows": 12},
}


def completed_checkpoint(directory: str, step: int) -> Path:
    matches = sorted(
        (CHECKPOINT_ROOT / directory).glob(f"run_*/checkpoint-{step}")
    )
    if not matches:
        return CHECKPOINT_ROOT / f"missing-{directory}-{step}"
    return matches[-1]


def groups(phase: str):
    selected = []
    if phase in {"1p2b", "all"}:
        selected.extend(
            [
                (
                    "1p2b_8k",
                    {
                        "dense": CHECKPOINT_ROOT
                        / "run_20260523_215035/checkpoint-50462",
                        "fixed": CHECKPOINT_ROOT
                        / "run_20260618_175928/checkpoint-46000",
                        "resampled": CHECKPOINT_ROOT
                        / "run_20260527_053212/checkpoint-50462",
                        "mixed": completed_checkpoint(
                            "l8k1_2b_mixed", 50462
                        ),
                        "moba": completed_checkpoint(
                            "l8k1_2b_moba_matched", 50462
                        ),
                    },
                    (8192, 16384, 30720),
                ),
                (
                    "1p2b_native30k",
                    {
                        "dense": completed_checkpoint(
                            "l30k1_2b_dense", 37465
                        ),
                        "fixed": completed_checkpoint(
                            "l30k1_2b_fixed", 37465
                        ),
                        "resampled": completed_checkpoint(
                            "l30k1_2b_resampled", 37465
                        ),
                        "mixed": completed_checkpoint(
                            "l30k1_2b_mixed", 37465
                        ),
                        "moba": completed_checkpoint(
                            "l30k1_2b_moba", 37465
                        ),
                    },
                    (30720,),
                ),
            ]
        )
    if phase in {"365m", "all"}:
        selected.extend(
            [
                (
                    "365m_8k",
                    {
                        "dense": completed_checkpoint(
                            "l8k365m_dense", 44000
                        ),
                        "fixed": completed_checkpoint(
                            "l8k365m_fixed_s1", 44000
                        ),
                        "resampled": completed_checkpoint(
                            "l8k365m_resampled", 44000
                        ),
                        "mixed": completed_checkpoint(
                            "l8k365m_mixed_seed42", 44000
                        ),
                        "moba": completed_checkpoint(
                            "l8k365m_moba", 44000
                        ),
                    },
                    (8192, 16384, 30720),
                ),
                (
                    "365m_native30k",
                    {
                        "dense": completed_checkpoint(
                            "l30k365m_dense", 11700
                        ),
                        "fixed": completed_checkpoint(
                            "l30k365m_fixed_s1", 11700
                        ),
                        "resampled": completed_checkpoint(
                            "l30k365m_resampled", 11700
                        ),
                        "mixed": completed_checkpoint(
                            "l30k365m_mixed_seed42", 11700
                        ),
                    },
                    (30720,),
                ),
            ]
        )
    return selected


def build_jobs(phase: str) -> list[dict]:
    jobs = []
    for family, arms, lengths in groups(phase):
        for arm, checkpoint in arms.items():
            label = f"{family}_{arm}"
            for length in lengths:
                settings = LENGTHS[length]
                length_label = f"{length // 1024}k"
                for selector in ("h2o", "sink_local"):
                    for dataset, data_path in DATASETS.items():
                        name = (
                            f"ppl_{label}_{selector}_{length_label}_{dataset}"
                        )
                        output = (
                            OUTPUT
                            / phase
                            / "ppl"
                            / f"{name}.tsv"
                        )
                        jobs.append(
                            {
                                "name": name,
                                "output": str(output),
                                "log": str(
                                    OUTPUT / "logs" / f"{name}.log"
                                ),
                                "command": [
                                    str(PYTHON),
                                    "eval/selector_eval.py",
                                    "--mode",
                                    "ppl",
                                    "--selector",
                                    selector,
                                    "--checkpoint",
                                    str(checkpoint),
                                    "--tokenizer-path",
                                    str(TOKENIZER),
                                    "--label",
                                    label,
                                    "--top-k",
                                    *(
                                        str(value)
                                        for value in settings["budgets"]
                                    ),
                                    "--eval-len",
                                    str(length),
                                    "--block-size",
                                    "128",
                                    "--batch-size",
                                    "1",
                                    "--pretokenized-dir",
                                    str(data_path),
                                    "--max-windows",
                                    str(settings["windows"]),
                                    "--device",
                                    "cuda",
                                    "--dtype",
                                    "bf16",
                                    "--compile",
                                    "--tsv-output",
                                    str(output),
                                ],
                            }
                        )
    return jobs


def gpu_free(gpu: int, threshold_mib: int) -> bool:
    try:
        value = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                "-i",
                str(gpu),
            ],
            text=True,
        ).strip()
        return int(value) < threshold_mib
    except (OSError, subprocess.CalledProcessError, ValueError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase", choices=["1p2b", "365m", "all"], required=True
    )
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--mem-free-mib", type=int, default=3000)
    parser.add_argument("--stale-min", type=int, default=180)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    jobs = build_jobs(args.phase)
    gpus = [int(value) for value in args.gpus.split(",")]
    logs = OUTPUT / "logs"
    claims = OUTPUT / ".claims" / args.phase
    for directory in (OUTPUT, logs, claims):
        directory.mkdir(parents=True, exist_ok=True)

    required = [REPO, TOKENIZER, *DATASETS.values()]
    required.extend(
        checkpoint
        for _, arms, _ in groups(args.phase)
        for checkpoint in arms.values()
    )
    missing = sorted({str(path) for path in required if not path.exists()})
    manifest = OUTPUT / f"manifest_{args.phase}.json"
    manifest.write_text(
        json.dumps(
            {
                "generated_at": time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                ),
                "phase": args.phase,
                "job_count": len(jobs),
                "datasets": {
                    key: str(value) for key, value in DATASETS.items()
                },
                "groups": [
                    {
                        "family": family,
                        "arms": {
                            key: str(value) for key, value in arms.items()
                        },
                        "lengths": list(lengths),
                    }
                    for family, arms, lengths in groups(args.phase)
                ],
                "missing_paths": missing,
                "jobs": jobs,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"staged phase={args.phase} jobs={len(jobs)} "
        f"missing_paths={len(missing)}",
        flush=True,
    )
    if args.dry_run:
        return
    if missing:
        raise SystemExit("Required paths are missing; inspect manifest")

    attempts: dict[str, int] = {}
    running = {}
    stale_seconds = args.stale_min * 60
    environment = dict(
        os.environ,
        PYTHONUSERBASE="/mloscratch/homes/navasard/pylibs",
        HF_HOME="/mloscratch/homes/navasard/hf_cache",
        TOKENIZERS_PARALLELISM="false",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )

    def complete(item: dict) -> bool:
        output = Path(item["output"])
        return output.is_file() and output.stat().st_size > 20

    def actionable() -> list[dict]:
        return [
            item
            for item in jobs
            if not complete(item)
            and attempts.get(item["name"], 0) < args.max_attempts
        ]

    def cleanup_stale_claims(active_names=()) -> None:
        active_names = set(active_names)
        now = time.time()
        for claim in claims.iterdir():
            if (
                claim.is_dir()
                and claim.name not in active_names
                and now - claim.stat().st_mtime > stale_seconds
            ):
                shutil.rmtree(claim)

    cleanup_stale_claims()
    while True:
        cleanup_stale_claims(
            item["name"] for item, _, _ in running.values()
        )
        for gpu in list(running):
            item, process, handle = running[gpu]
            if process.poll() is None:
                continue
            handle.close()
            succeeded = process.returncode == 0 and complete(item)
            print(
                f"[{time.strftime('%H:%M:%S')}] DONE gpu{gpu} "
                f"{item['name']} rc={process.returncode} output={succeeded}",
                flush=True,
            )
            if not succeeded:
                shutil.rmtree(claims / item["name"], ignore_errors=True)
            del running[gpu]

        for gpu in [value for value in gpus if value not in running]:
            if not gpu_free(gpu, args.mem_free_mib):
                continue
            item = next(
                (
                    candidate
                    for candidate in actionable()
                    if not (claims / candidate["name"]).exists()
                ),
                None,
            )
            if item is None:
                continue
            (claims / item["name"]).mkdir()
            attempts[item["name"]] = attempts.get(item["name"], 0) + 1
            handle = open(item["log"], "a", encoding="utf-8")
            process = subprocess.Popen(
                item["command"],
                cwd=REPO,
                env=dict(environment, CUDA_VISIBLE_DEVICES=str(gpu)),
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
            running[gpu] = (item, process, handle)
            print(
                f"[{time.strftime('%H:%M:%S')}] START gpu{gpu} "
                f"{item['name']} attempt={attempts[item['name']]}",
                flush=True,
            )

        remaining = actionable()
        if not running and not remaining:
            break
        time.sleep(5)

    failed = [item["name"] for item in jobs if not complete(item)]
    print(
        f"finished phase={args.phase} complete={len(jobs) - len(failed)}/"
        f"{len(jobs)} failed={len(failed)}",
        flush=True,
    )
    if failed:
        raise SystemExit("Failed jobs: " + ", ".join(failed))


if __name__ == "__main__":
    main()
