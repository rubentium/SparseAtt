#!/usr/bin/env python3
"""Run native-30k Dense/Mixed context-extension evaluations on H100s."""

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
CHECKPOINTS = {
    "dense": BASE
    / "checkpoints/l30k1_2b_dense/run_20260708_065119/checkpoint-37465",
    "fixed": BASE
    / "checkpoints/l30k1_2b_fixed/run_20260709_000503/checkpoint-37465",
    "resampled": BASE
    / "checkpoints/l30k1_2b_resampled/run_20260708_112209/checkpoint-37465",
    "mixed": BASE
    / "checkpoints/l30k1_2b_mixed/run_20260721_055708/checkpoint-37465",
    "moba": BASE
    / "checkpoints/l30k1_2b_moba/run_20260718_031723/checkpoint-37465",
}
TOKENIZER = Path("/mloscratch/homes/navasard/qwen3_06b_base")
DATA_ROOT = Path("/mloscratch/homes/navasard/data/context_extension_30k_90k")
PYTHON = Path("/mloscratch/homes/navasard/conda/bin/python3.13")
OUTPUT = REPO / "eval/results/NATIVE30_CONTEXT_EXTENSION_20260726"
DEPTHS = ("0.1", "0.3", "0.5", "0.7", "0.9")
CORPORA = ("pg19", "gutenberg")


def selector_budgets(selector: str, length: int) -> tuple[int, ...]:
    blocks = length // 128
    if selector == "dense":
        return (blocks,)
    return (blocks // 8, blocks // 2)


def job(name: str, command: list[object], output: Path, phase: str) -> dict:
    return {
        "name": name,
        "command": [str(value) for value in command],
        "output": str(output),
        "log": str(OUTPUT / "logs" / f"{name}.log"),
        "phase": phase,
    }


def base_command(
    *,
    mode: str,
    selector: str,
    checkpoint: Path,
    label: str,
    length: int,
    output: Path,
) -> list[object]:
    return [
        PYTHON,
        "eval/selector_eval.py",
        "--mode",
        mode,
        "--selector",
        selector,
        "--checkpoint",
        checkpoint,
        "--tokenizer-path",
        TOKENIZER,
        "--label",
        label,
        "--top-k",
        *selector_budgets(selector, length),
        "--eval-len",
        length,
        "--block-size",
        128,
        "--batch-size",
        1,
        "--device",
        "cuda",
        "--dtype",
        "bf16",
        "--compile",
        "--tsv-output",
        output,
    ]


def build_jobs(phase: str) -> list[dict]:
    if phase == "smoke60":
        lengths = (30_720, 61_440)
        corpus_windows = 1
        retrieval_samples = 1
    elif phase == "smoke90":
        lengths = (92_160,)
        corpus_windows = 1
        retrieval_samples = 1
    elif phase == "full":
        lengths = (30_720, 61_440, 92_160)
        corpus_windows = 4
        retrieval_samples = 10
    else:
        raise ValueError(phase)

    jobs = []
    for arm, checkpoint in CHECKPOINTS.items():
        label = f"1p2b_native30k_{arm}"
        for length in lengths:
            length_label = f"{length // 1024}k"
            for selector in ("dense", "h2o", "sink_local"):
                for corpus in CORPORA:
                    dataset = DATA_ROOT / corpus / str(length)
                    for mode in ("ppl", "position_ppl"):
                        name = (
                            f"{phase}_{mode}_{label}_{selector}_"
                            f"{length_label}_{corpus}"
                        )
                        output = (
                            OUTPUT / phase / mode / f"{name}.tsv"
                        )
                        command = base_command(
                            mode=mode,
                            selector=selector,
                            checkpoint=checkpoint,
                            label=label,
                            length=length,
                            output=output,
                        )
                        command.extend(
                            [
                                "--pretokenized-dir",
                                dataset,
                                "--max-windows",
                                corpus_windows,
                            ]
                        )
                        if mode == "position_ppl":
                            command.extend(["--position-bins", 8])
                        jobs.append(job(name, command, output, phase))

                for mode in ("ruler", "passkey"):
                    name = (
                        f"{phase}_{mode}_{label}_{selector}_{length_label}"
                    )
                    output = OUTPUT / phase / mode / f"{name}.tsv"
                    command = base_command(
                        mode=mode,
                        selector=selector,
                        checkpoint=checkpoint,
                        label=label,
                        length=length,
                        output=output,
                    )
                    command.extend(
                        [
                            "--depths",
                            *DEPTHS,
                            "--n-per-depth",
                            retrieval_samples,
                            "--example-seed",
                            42,
                        ]
                    )
                    if mode == "ruler":
                        command.extend(["--task", "niah_multikey"])
                    jobs.append(job(name, command, output, phase))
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
        "--phase", choices=["smoke60", "smoke90", "full"], required=True
    )
    parser.add_argument("--gpus", default="0,1,2,3,4,5")
    parser.add_argument("--mem-free-mib", type=int, default=3000)
    parser.add_argument("--stale-min", type=int, default=180)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    jobs = build_jobs(args.phase)
    gpus = [int(value) for value in args.gpus.split(",")]
    logs = OUTPUT / "logs"
    claims = OUTPUT / ".claims" / args.phase
    for directory in (OUTPUT, logs, claims):
        directory.mkdir(parents=True, exist_ok=True)

    required = [
        REPO,
        TOKENIZER,
        *CHECKPOINTS.values(),
        *(
            DATA_ROOT / corpus / str(length)
            for corpus in CORPORA
            for length in (
                (30_720, 61_440)
                if args.phase == "smoke60"
                else ((92_160,) if args.phase == "smoke90" else (30_720, 61_440, 92_160))
            )
        ),
    ]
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
                "checkpoints": {
                    key: str(value) for key, value in CHECKPOINTS.items()
                },
                "corpora": list(CORPORA),
                "rope_scaling": "unchanged",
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
