#!/usr/bin/env python3
"""Run the remaining five-seed and native-30k selector evaluations."""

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
CHECKPOINTS = BASE / "checkpoints"
TOKENIZER = Path("/mloscratch/homes/navasard/qwen3_06b_base")
PYTHON = Path("/mloscratch/homes/navasard/conda/bin/python3.13")
PG19 = Path("/mloscratch/homes/navasard/data/pg19_ood_windows")
DEPTHS = ("0.1", "0.3", "0.5", "0.7", "0.9")
LENGTHS = {
    8192: {"budgets": (8, 16, 32), "windows": 48},
    16384: {"budgets": (16, 32, 64), "windows": 24},
    30720: {"budgets": (30, 60, 120), "windows": 12},
}


def completed_checkpoint(directory: str, step: int) -> Path:
    matches = sorted(
        (CHECKPOINTS / directory).glob(f"run_*/checkpoint-{step}")
    )
    return matches[-1] if matches else CHECKPOINTS / f"missing-{directory}-{step}"


def five_seed_arms() -> dict[str, Path]:
    arms = {}
    for arm in ("dense", "mixed"):
        for seed in range(42, 47):
            if seed == 42:
                directory = (
                    "l8k365m_dense"
                    if arm == "dense"
                    else "l8k365m_mixed_seed42"
                )
            else:
                directory = f"l8k365m_{arm}_seed{seed}"
            arms[f"365m_{arm}_s{seed}"] = completed_checkpoint(
                directory, 44000
            )
    arms["365m_fixed_s42"] = completed_checkpoint(
        "l8k365m_fixed_s1", 44000
    )
    arms["365m_resampled_s42"] = completed_checkpoint(
        "l8k365m_resampled", 44000
    )
    return arms


def native_arms() -> dict[str, Path]:
    return {
        "365m_native30k_dense": completed_checkpoint(
            "l30k365m_dense", 11700
        ),
        "365m_native30k_mixed": completed_checkpoint(
            "l30k365m_mixed_seed42", 11700
        ),
        "365m_native30k_fixed": completed_checkpoint(
            "l30k365m_fixed_s1", 11700
        ),
        "365m_native30k_resampled": completed_checkpoint(
            "l30k365m_resampled", 11700
        ),
        "1p2b_native30k_dense": completed_checkpoint(
            "l30k1_2b_dense", 37465
        ),
        "1p2b_native30k_mixed": completed_checkpoint(
            "l30k1_2b_mixed", 37465
        ),
        "1p2b_native30k_fixed": completed_checkpoint(
            "l30k1_2b_fixed", 37465
        ),
        "1p2b_native30k_resampled": completed_checkpoint(
            "l30k1_2b_resampled", 37465
        ),
    }


def control_arms_1p2b() -> dict[str, Path]:
    return {
        "1p2b_fixed": CHECKPOINTS
        / "run_20260618_175928/checkpoint-46000",
        "1p2b_resampled": CHECKPOINTS
        / "run_20260527_053212/checkpoint-46000",
    }


def position_arms_1p2b() -> dict[str, Path]:
    return {
        "1p2b_dense": CHECKPOINTS
        / "run_20260523_215035/checkpoint-46000",
        "1p2b_fixed": CHECKPOINTS
        / "run_20260618_175928/checkpoint-46000",
        "1p2b_mixed": completed_checkpoint("l8k1_2b_mixed", 50462),
    }


def moba_control_groups():
    return (
        (
            {
                "365m_moba": completed_checkpoint("l8k365m_moba", 44000),
            },
            ("dense", "h2o", "sink_local"),
            (30720,),
        ),
        (
            {
                "1p2b_moba": completed_checkpoint(
                    "l8k1_2b_moba_matched", 50462
                ),
            },
            ("dense", "h2o", "sink_local"),
            (8192, 16384, 30720),
        ),
        (
            {
                "1p2b_native30k_moba": completed_checkpoint(
                    "l30k1_2b_moba", 37465
                ),
            },
            ("dense", "quest", "sliding", "h2o", "sink_local"),
            (30720,),
        ),
    )


def job(name: str, command: list[object], output: Path, logs: Path):
    return {
        "name": name,
        "command": [str(value) for value in command],
        "output": str(output),
        "log": str(logs / f"{name}.log"),
    }


def selector_command(
    *,
    mode: str,
    selector: str,
    checkpoint: Path,
    label: str,
    length: int,
    budgets: tuple[int, ...],
    output: Path,
):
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
        *budgets,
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


def build_jobs(
    arms: dict[str, Path],
    selectors: tuple[str, ...],
    lengths: tuple[int, ...],
    output: Path,
    logs: Path,
):
    jobs = []
    for label, checkpoint in arms.items():
        for length in lengths:
            settings = LENGTHS[length]
            length_label = f"{length // 1024}k"
            for selector in selectors:
                budgets = (
                    (length // 128,)
                    if selector == "dense"
                    else settings["budgets"]
                )
                prefix = f"{label}_{selector}_{length_label}"

                ppl_output = output / "ppl" / f"{prefix}_pg19.tsv"
                ppl_command = selector_command(
                    mode="ppl",
                    selector=selector,
                    checkpoint=checkpoint,
                    label=label,
                    length=length,
                    budgets=budgets,
                    output=ppl_output,
                )
                ppl_command.extend(
                    [
                        "--pretokenized-dir",
                        PG19,
                        "--max-windows",
                        settings["windows"],
                    ]
                )
                jobs.append(
                    job(f"ppl_{prefix}_pg19", ppl_command, ppl_output, logs)
                )

                ruler_output = output / "ruler" / f"{prefix}_multikey.tsv"
                ruler_command = selector_command(
                    mode="ruler",
                    selector=selector,
                    checkpoint=checkpoint,
                    label=label,
                    length=length,
                    budgets=budgets,
                    output=ruler_output,
                )
                ruler_command.extend(
                    [
                        "--task",
                        "niah_multikey",
                        "--depths",
                        *DEPTHS,
                        "--n-per-depth",
                        20,
                        "--example-seed",
                        42,
                    ]
                )
                jobs.append(
                    job(
                        f"ruler_{prefix}_multikey",
                        ruler_command,
                        ruler_output,
                        logs,
                    )
                )

                passkey_output = output / "passkey" / f"{prefix}.tsv"
                passkey_command = selector_command(
                    mode="passkey",
                    selector=selector,
                    checkpoint=checkpoint,
                    label=label,
                    length=length,
                    budgets=budgets,
                    output=passkey_output,
                )
                passkey_command.extend(
                    [
                        "--depths",
                        *DEPTHS,
                        "--n-per-depth",
                        20,
                        "--example-seed",
                        42,
                    ]
                )
                jobs.append(
                    job(
                        f"passkey_{prefix}",
                        passkey_command,
                        passkey_output,
                        logs,
                    )
                )
    return jobs


def build_position_jobs(
    arms: dict[str, Path],
    output: Path,
    logs: Path,
):
    jobs = []
    for label, checkpoint in arms.items():
        for length, settings in LENGTHS.items():
            length_label = f"{length // 1024}k"
            for selector in ("dense", "h2o", "sink_local"):
                budgets = (
                    (length // 128,)
                    if selector == "dense"
                    else settings["budgets"]
                )
                name = f"position_{label}_{selector}_{length_label}_pg19"
                result = output / "position" / f"{name}.tsv"
                command = selector_command(
                    mode="position_ppl",
                    selector=selector,
                    checkpoint=checkpoint,
                    label=label,
                    length=length,
                    budgets=budgets,
                    output=result,
                )
                command.extend(
                    [
                        "--pretokenized-dir",
                        PG19,
                        "--max-windows",
                        max(4, settings["windows"] // 4),
                        "--position-bins",
                        8,
                    ]
                )
                jobs.append(job(name, command, result, logs))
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite",
        choices=[
            "five-seed",
            "1p2b-controls",
            "1p2b-dense-final",
            "1p2b-resampled-final",
            "position",
            "native30",
            "moba-controls",
        ],
        required=True,
    )
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--mem-free-mib", type=int, default=3000)
    parser.add_argument("--stale-min", type=int, default=180)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.suite == "five-seed":
        arms = five_seed_arms()
        selectors = ("dense", "h2o", "sink_local")
        lengths = (30720,)
        output = REPO / "eval/results/FIVESEED_365M_HELDOUT_20260725"
    elif args.suite == "1p2b-controls":
        arms = control_arms_1p2b()
        selectors = ("dense", "h2o", "sink_local")
        lengths = (8192, 16384, 30720)
        output = REPO / "eval/results/CONTROLS_1P2B_HELDOUT_20260725"
    elif args.suite == "1p2b-dense-final":
        arms = {
            "1p2b_dense": CHECKPOINTS
            / "run_20260523_215035/checkpoint-50462"
        }
        selectors = ("dense", "h2o", "sink_local")
        lengths = (8192, 16384, 30720)
        output = REPO / "eval/results/HELDOUT_SELECTORS_1P2B_20260725"
    elif args.suite == "1p2b-resampled-final":
        arms = {
            "1p2b_resampled": CHECKPOINTS
            / "run_20260527_053212/checkpoint-50462"
        }
        selectors = ("dense", "h2o", "sink_local")
        lengths = (8192, 16384, 30720)
        output = REPO / "eval/results/RESAMPLED_FINAL_1P2B_HELDOUT_20260726"
    elif args.suite == "position":
        arms = position_arms_1p2b()
        selectors = ("dense", "h2o", "sink_local")
        lengths = tuple(LENGTHS)
        output = REPO / "eval/results/POSITION_HELDOUT_1P2B_20260725"
    elif args.suite == "moba-controls":
        groups = moba_control_groups()
        arms = {
            label: checkpoint
            for group_arms, _, _ in groups
            for label, checkpoint in group_arms.items()
        }
        selectors = tuple(
            sorted(
                {
                    selector
                    for _, group_selectors, _ in groups
                    for selector in group_selectors
                }
            )
        )
        lengths = tuple(
            sorted(
                {
                    length
                    for _, _, group_lengths in groups
                    for length in group_lengths
                }
            )
        )
        output = REPO / "eval/results/MOBA_HELDOUT_CONTROLS_20260725"
    else:
        arms = native_arms()
        selectors = ("dense", "quest", "sliding", "h2o", "sink_local")
        lengths = (30720,)
        output = REPO / "eval/results/NATIVE30K_CORE_SELECTORS_20260725"

    logs = output / "logs"
    claims = output / ".claims"
    manifest = output / "manifest.json"
    gpus = [int(value) for value in args.gpus.split(",")]
    for directory in (output, logs, claims):
        directory.mkdir(parents=True, exist_ok=True)

    if args.suite == "position":
        jobs = build_position_jobs(arms, output, logs)
    elif args.suite == "moba-controls":
        jobs = [
            item
            for group_arms, group_selectors, group_lengths in groups
            for item in build_jobs(
                group_arms,
                group_selectors,
                group_lengths,
                output,
                logs,
            )
        ]
    else:
        jobs = build_jobs(arms, selectors, lengths, output, logs)
    required = [REPO, TOKENIZER, PG19, *arms.values()]
    missing = sorted({str(path) for path in required if not path.exists()})
    manifest.write_text(
        json.dumps(
            {
                "generated_at": time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                ),
                "suite": args.suite,
                "job_count": len(jobs),
                "arms": {key: str(value) for key, value in arms.items()},
                "selectors": selectors,
                "lengths": {
                    length: {
                        "dense": [length // 128],
                        "sparse": list(LENGTHS[length]["budgets"]),
                    }
                    for length in lengths
                },
                "tasks": (
                    ["pg19_position_ppl"]
                    if args.suite == "position"
                    else ["pg19_ppl", "ruler_multikey", "passkey"]
                ),
                "gpus": gpus,
                "missing_paths": missing,
                "jobs": jobs,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"staged suite={args.suite} jobs={len(jobs)} "
        f"missing_paths={len(missing)}",
        flush=True,
    )
    if args.dry_run:
        return
    if missing:
        raise SystemExit("Required paths are missing; inspect manifest.json")

    stale_seconds = args.stale_min * 60
    attempts = {}
    running = {}
    environment = dict(
        os.environ,
        PYTHONUSERBASE="/mloscratch/homes/navasard/pylibs",
        HF_HOME="/mloscratch/homes/navasard/hf_cache",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        TOKENIZERS_PARALLELISM="false",
    )

    def complete(item):
        path = Path(item["output"])
        return path.is_file() and path.stat().st_size > 0

    def actionable():
        return [
            item
            for item in jobs
            if not complete(item)
            and attempts.get(item["name"], 0) < args.max_attempts
        ]

    def cleanup_stale_claims(active_names=()):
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
            Path(item["output"]).parent.mkdir(parents=True, exist_ok=True)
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
        f"finished complete={len(jobs) - len(failed)}/{len(jobs)} "
        f"failed={len(failed)}",
        flush=True,
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
