#!/usr/bin/env python3
"""Resumable multi-GPU dispatcher for the remaining paper evaluations."""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path


BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
CHECKPOINTS = BASE / "checkpoints"
TOKENIZER = Path("/mloscratch/homes/navasard/qwen3_06b_base")
DATA = {
    "fineweb": Path("/mloscratch/homes/navasard/data/fineweb_val_seed42"),
    "pg19": Path("/mloscratch/homes/navasard/data/pg19_ood_windows"),
    "arxiv": Path("/mloscratch/homes/navasard/data/arxiv_ood_windows"),
}
OUT = REPO / "eval/results/L1_2B_REMAINING"
LOGS = OUT / "logs"
CLAIMS = OUT / ".claims"
MANIFEST = OUT / "manifest.json"
PYTHON = Path("/mloscratch/homes/navasard/conda/bin/python3.13")
DEPTHS = ["0.1", "0.3", "0.5", "0.7", "0.9"]

CKPT = {
    "8k_dense": CHECKPOINTS / "run_20260523_215035/checkpoint-46000",
    "8k_fixed": CHECKPOINTS / "run_20260618_175928/checkpoint-46000",
    "8k_resampled": CHECKPOINTS / "run_20260527_053212/checkpoint-46000",
    "8k_mixed": CHECKPOINTS
    / "l8k1_2b_mixed/run_20260715_234103/checkpoint-50462",
    "8k_moba": CHECKPOINTS
    / "l8k1_2b_moba_matched/run_20260711_083403/checkpoint-50462",
    "30k_dense": CHECKPOINTS
    / "l30k1_2b_dense/run_20260708_065119/checkpoint-37465",
    "30k_fixed": CHECKPOINTS
    / "l30k1_2b_fixed/run_20260709_000503/checkpoint-37465",
    "30k_resampled": CHECKPOINTS
    / "l30k1_2b_resampled/run_20260708_112209/checkpoint-37465",
}


def job(name, tier, command, output, cwd=REPO):
    return {
        "name": name,
        "tier": tier,
        "command": [str(part) for part in command],
        "output": str(output),
        "cwd": str(cwd),
        "log": str(LOGS / f"{name}.log"),
    }


def mixed_jobs(sample_count):
    sys.path.insert(0, str(REPO / "eval"))
    from run_mixed_1p2b_eval import build_jobs

    return [
        job(name, "critical", command, output)
        for name, command, output in build_jobs(str(sample_count))
    ]


def checkpoint_sweep(final_checkpoint, requested_steps):
    run_dir = Path(final_checkpoint).parent
    selected = [
        run_dir / f"checkpoint-{step}"
        for step in requested_steps
        if (run_dir / f"checkpoint-{step}").is_dir()
    ]
    final_checkpoint = Path(final_checkpoint)
    if final_checkpoint not in selected:
        selected.append(final_checkpoint)
    return selected


def build_jobs(sample_count):
    jobs = mixed_jobs(sample_count)

    for length, budget, batch_size in ((8192, 31, 8), (30720, 120, 2)):
        checkpoint = CKPT["8k_fixed" if length == 8192 else "30k_fixed"]
        for seed in (1, 2, 3):
            output = OUT / f"passkey_native_fixed_{length}_seed{seed}.tsv"
            jobs.append(
                job(
                    f"passkey_native_fixed_{length}_seed{seed}",
                    "critical",
                    [
                        PYTHON,
                        "eval/passkey_eval.py",
                        "--checkpoint",
                        checkpoint,
                        "--label",
                        f"native_fixed_{length}_seed{seed}",
                        "--tokenizer-path",
                        TOKENIZER,
                        "--deploy-sparsity",
                        budget,
                        "--depths",
                        *DEPTHS,
                        "--n-per-depth",
                        sample_count,
                        "--batch-size",
                        batch_size,
                        "--eval-len",
                        length,
                        "--block-size",
                        128,
                        "--mask-mode",
                        "fixed",
                        "--mask-pool-size",
                        1,
                        "--mask-seed",
                        seed,
                        "--example-seed",
                        seed,
                        "--sampling-seed",
                        seed,
                        "--share-masks",
                        "--device",
                        "cuda",
                        "--tsv-output",
                        output,
                    ],
                    output,
                )
            )

    for dataset, data_path in DATA.items():
        output = OUT / f"ppl_8k_moba_matched_{dataset}.tsv"
        jobs.append(
            job(
                f"ppl_8k_moba_matched_{dataset}",
                "critical",
                [
                    PYTHON,
                    "eval/moba_eval.py",
                    "--mode",
                    "ppl",
                    "--checkpoint",
                    CKPT["8k_moba"],
                    "--tokenizer-path",
                    TOKENIZER,
                    "--label",
                    "8k_moba_matched",
                    "--top-k",
                    64,
                    31,
                    16,
                    8,
                    4,
                    "--eval-len",
                    8192,
                    "--batch-size",
                    4,
                    "--pretokenized-dir",
                    data_path,
                    "--max-windows",
                    48,
                    "--tsv-output",
                    output,
                ],
                output,
            )
        )

    # Same-selector comparison at the native 8k length: this isolates whether
    # MoBA-specific training helps beyond applying content top-k at deployment.
    topk_8k_arms = (
        ("dense", CKPT["8k_dense"]),
        ("fixed", CKPT["8k_fixed"]),
        ("resampled", CKPT["8k_resampled"]),
        ("mixed", CKPT["8k_mixed"]),
    )
    for arm, checkpoint in topk_8k_arms:
        for dataset, data_path in DATA.items():
            output = OUT / f"ppl_8k_topk_{arm}_{dataset}.tsv"
            jobs.append(
                job(
                    f"ppl_8k_topk_{arm}_{dataset}",
                    "critical",
                    [
                        PYTHON,
                        "eval/moba_eval.py",
                        "--mode",
                        "ppl",
                        "--checkpoint",
                        checkpoint,
                        "--tokenizer-path",
                        TOKENIZER,
                        "--label",
                        f"8k_topk_{arm}",
                        "--top-k",
                        64,
                        31,
                        16,
                        8,
                        4,
                        "--eval-len",
                        8192,
                        "--batch-size",
                        4,
                        "--pretokenized-dir",
                        data_path,
                        "--max-windows",
                        48,
                        "--tsv-output",
                        output,
                    ],
                    output,
                )
            )

    # Matched length extrapolation: apply the same content top-k selector to each
    # 8k-trained checkpoint at 16k, using equal token counts and budget fractions.
    topk_16k_arms = (
        ("dense", CKPT["8k_dense"]),
        ("fixed", CKPT["8k_fixed"]),
        ("resampled", CKPT["8k_resampled"]),
        ("mixed", CKPT["8k_mixed"]),
        ("moba", CKPT["8k_moba"]),
    )
    for arm, checkpoint in topk_16k_arms:
        for dataset, data_path in DATA.items():
            output = OUT / f"ppl_16k_topk_{arm}_{dataset}.tsv"
            jobs.append(
                job(
                    f"ppl_16k_topk_{arm}_{dataset}",
                    "critical",
                    [
                        PYTHON,
                        "eval/moba_eval.py",
                        "--mode",
                        "ppl",
                        "--checkpoint",
                        checkpoint,
                        "--tokenizer-path",
                        TOKENIZER,
                        "--label",
                        f"16k_topk_{arm}",
                        "--top-k",
                        128,
                        64,
                        32,
                        16,
                        8,
                        "--eval-len",
                        16384,
                        "--batch-size",
                        2,
                        "--pretokenized-dir",
                        data_path,
                        "--max-windows",
                        24,
                        "--tsv-output",
                        output,
                    ],
                    output,
                )
            )

    # Native random-mask deployment at 16k complements the selector-matched
    # comparison above and measures extrapolation under the training-time family.
    random_16k_arms = (
        ("dense", CKPT["8k_dense"], ["--force-sparse-layers", "all"]),
        ("fixed", CKPT["8k_fixed"], []),
        ("resampled", CKPT["8k_resampled"], []),
        ("mixed", CKPT["8k_mixed"], []),
    )
    for arm, checkpoint, extra in random_16k_arms:
        for dataset, data_path in DATA.items():
            output = OUT / f"ppl_16k_random_{arm}_{dataset}.tsv"
            jobs.append(
                job(
                    f"ppl_16k_random_{arm}_{dataset}",
                    "critical",
                    [
                        PYTHON,
                        "-m",
                        "eval.sparse_eval",
                        "--checkpoints",
                        checkpoint,
                        "--tokenizer-path",
                        TOKENIZER,
                        "--deploy-pattern",
                        "random",
                        "--deploy-sparsity",
                        "dense",
                        64,
                        32,
                        16,
                        8,
                        "--eval-len",
                        16384,
                        "--batch-size",
                        2,
                        "--pretokenized-dir",
                        data_path,
                        "--max-windows",
                        24,
                        "--mask-mode",
                        "resampled",
                        "--mask-pool-size",
                        128,
                        "--tsv-output",
                        output,
                        *extra,
                    ],
                    output,
                )
            )

    # Full 8k -> 30k extrapolation at the same five nominal budget fractions.
    for arm, checkpoint in topk_16k_arms:
        for dataset, data_path in DATA.items():
            output = OUT / f"ppl_30k_topk_8ktrained_{arm}_{dataset}.tsv"
            jobs.append(
                job(
                    f"ppl_30k_topk_8ktrained_{arm}_{dataset}",
                    "critical",
                    [
                        PYTHON,
                        "eval/moba_eval.py",
                        "--mode",
                        "ppl",
                        "--checkpoint",
                        checkpoint,
                        "--tokenizer-path",
                        TOKENIZER,
                        "--label",
                        f"30k_topk_8ktrained_{arm}",
                        "--top-k",
                        240,
                        120,
                        60,
                        30,
                        15,
                        "--eval-len",
                        30720,
                        "--batch-size",
                        1,
                        "--pretokenized-dir",
                        data_path,
                        "--max-windows",
                        12,
                        "--tsv-output",
                        output,
                    ],
                    output,
                )
            )

    for arm, checkpoint, extra in random_16k_arms:
        for dataset, data_path in DATA.items():
            output = OUT / f"ppl_30k_random_8ktrained_{arm}_{dataset}.tsv"
            jobs.append(
                job(
                    f"ppl_30k_random_8ktrained_{arm}_{dataset}",
                    "critical",
                    [
                        PYTHON,
                        "-m",
                        "eval.sparse_eval",
                        "--checkpoints",
                        checkpoint,
                        "--tokenizer-path",
                        TOKENIZER,
                        "--deploy-pattern",
                        "random",
                        "--deploy-sparsity",
                        "dense",
                        120,
                        60,
                        30,
                        15,
                        "--eval-len",
                        30720,
                        "--batch-size",
                        1,
                        "--pretokenized-dir",
                        data_path,
                        "--max-windows",
                        12,
                        "--mask-mode",
                        "resampled",
                        "--mask-pool-size",
                        128,
                        "--tsv-output",
                        output,
                        *extra,
                    ],
                    output,
                )
            )

    for task in ("niah_multikey", "niah_multivalue", "vt"):
        output = OUT / f"ruler_8k_moba_matched_{task}.tsv"
        jobs.append(
            job(
                f"ruler_8k_moba_matched_{task}",
                "critical",
                [
                    PYTHON,
                    "eval/moba_eval.py",
                    "--mode",
                    "ruler",
                    "--checkpoint",
                    CKPT["8k_moba"],
                    "--tokenizer-path",
                    TOKENIZER,
                    "--label",
                    "8k_moba_matched",
                    "--top-k",
                    64,
                    31,
                    16,
                    8,
                    4,
                    "--task",
                    task,
                    "--depths",
                    *DEPTHS,
                    "--n-per-depth",
                    sample_count,
                    "--eval-len",
                    8192,
                    "--batch-size",
                    4,
                    "--tsv-output",
                    output,
                ],
                output,
            )
        )

    suffix_arms = (
        ("dense", CKPT["30k_dense"], "resampled", []),
        ("fixed", CKPT["30k_fixed"], "fixed", ["--share-masks"]),
        ("resampled", CKPT["30k_resampled"], "resampled", []),
    )
    for arm, checkpoint, mask_mode, extra in suffix_arms:
        for dataset in ("pg19", "arxiv"):
            output = OUT / f"fixed_suffix_30k_{arm}_{dataset}.tsv"
            command = [
                PYTHON,
                "eval/fixed_suffix_eval.py",
                "--checkpoint",
                checkpoint,
                "--tokenizer-path",
                TOKENIZER,
                "--label",
                f"30k_{arm}",
                "--pretokenized-dir",
                DATA[dataset],
                "--context-lengths",
                8192,
                16384,
                24576,
                30720,
                "--deploy-fractions",
                "dense",
                "0.5",
                "0.25",
                "--target-tokens",
                1024,
                "--max-windows",
                32,
                "--mask-mode",
                mask_mode,
                "--tsv-output",
                output,
                *extra,
            ]
            if arm == "dense":
                command.extend(["--force-sparse-layers", "all"])
            jobs.append(
                job(f"fixed_suffix_30k_{arm}_{dataset}", "extended", command, output)
            )

    calibrated_arms = (
        ("dense", CKPT["8k_dense"]),
        ("resampled", CKPT["8k_resampled"]),
        ("mixed", CKPT["8k_mixed"]),
    )
    for arm, checkpoint in calibrated_arms:
        for task, difficulty in (("niah_multivalue", ("--n-values", 2)), ("vt", ("--hops", 2))):
            output = OUT / f"ruler_calibrated_8k_{task}_{arm}.tsv"
            jobs.append(
                job(
                    f"ruler_calibrated_8k_{task}_{arm}",
                    "extended",
                    [
                        PYTHON,
                        "eval/ruler_eval.py",
                        "--checkpoint",
                        checkpoint,
                        "--label",
                        f"8k_{arm}_calibrated",
                        "--task",
                        task,
                        "--tokenizer-path",
                        TOKENIZER,
                        "--deploy-sparsity",
                        "dense",
                        31,
                        16,
                        8,
                        4,
                        "--depths",
                        *DEPTHS,
                        "--n-per-depth",
                        sample_count,
                        "--batch-size",
                        8,
                        "--eval-len",
                        8192,
                        difficulty[0],
                        difficulty[1],
                        "--tsv-output",
                        output,
                    ],
                    output,
                )
            )
        for task, difficulty in (("niah_multivalue", ("--n-values", 2)), ("vt", ("--hops", 2))):
            output = OUT / f"ruler_calibrated_8k_{task}_moba.tsv"
            if any(existing["name"] == f"ruler_calibrated_8k_{task}_moba" for existing in jobs):
                continue
            jobs.append(
                job(
                    f"ruler_calibrated_8k_{task}_moba",
                    "extended",
                    [
                        PYTHON,
                        "eval/moba_eval.py",
                        "--mode",
                        "ruler",
                        "--checkpoint",
                        CKPT["8k_moba"],
                        "--tokenizer-path",
                        TOKENIZER,
                        "--label",
                        "8k_moba_calibrated",
                        "--top-k",
                        64,
                        31,
                        16,
                        8,
                        4,
                        "--task",
                        task,
                        "--depths",
                        *DEPTHS,
                        "--n-per-depth",
                        sample_count,
                        "--batch-size",
                        4,
                        "--eval-len",
                        8192,
                        difficulty[0],
                        difficulty[1],
                        "--tsv-output",
                        output,
                    ],
                    output,
                )
            )

    for label, checkpoint in (("8k_dense", CKPT["8k_dense"]), ("30k_dense", CKPT["30k_dense"])):
        output = OUT / f"standard_harness_{label}.json"
        jobs.append(
            job(
                f"standard_harness_{label}",
                "extended",
                [
                    PYTHON,
                    "-m",
                    "eval.run_benchmarks",
                    "--checkpoints",
                    checkpoint,
                    "--label",
                    label,
                    "--tokenizer-path",
                    TOKENIZER,
                    "--data-dir",
                    BASE / "eval_data",
                    "--tasks",
                    "wikitext",
                    "lambada_openai",
                    "--fewshot",
                    0,
                    "--device",
                    "cuda",
                    "--dtype",
                    "bf16",
                    "--batch-size",
                    "auto",
                    "--output",
                    output,
                    "--tsv-output",
                    OUT / f"standard_harness_{label}.tsv",
                    "--hf-export-dir",
                    OUT / "hf_exports",
                ],
                output,
            )
        )

    efficiency_arms = (
        ("8k_dense", CKPT["8k_dense"], ["--force-sparse-layers", "all"]),
        ("8k_fixed", CKPT["8k_fixed"], ["--mask-mode", "fixed", "--share-masks"]),
        ("8k_resampled", CKPT["8k_resampled"], []),
        ("8k_mixed", CKPT["8k_mixed"], []),
    )
    for label, checkpoint, extra in efficiency_arms:
        output = OUT / f"efficiency_{label}.tsv"
        jobs.append(
            job(
                f"efficiency_{label}",
                "profiling",
                [
                    PYTHON,
                    "eval/efficiency_eval.py",
                    "--checkpoint",
                    checkpoint,
                    "--tokenizer-path",
                    TOKENIZER,
                    "--label",
                    label,
                    "--pretokenized-dir",
                    DATA["fineweb"],
                    "--deploy-sparsity",
                    "dense",
                    31,
                    16,
                    8,
                    4,
                    "--eval-len",
                    8192,
                    "--batch-size",
                    1,
                    "--warmup",
                    3,
                    "--repeats",
                    10,
                    "--tsv-output",
                    output,
                    *extra,
                ],
                output,
            )
        )
    output = OUT / "efficiency_8k_moba.tsv"
    jobs.append(
        job(
            "efficiency_8k_moba",
            "profiling",
            [
                PYTHON,
                "eval/moba_eval.py",
                "--mode",
                "efficiency",
                "--checkpoint",
                CKPT["8k_moba"],
                "--tokenizer-path",
                TOKENIZER,
                "--label",
                "8k_moba_matched",
                "--top-k",
                64,
                31,
                16,
                8,
                4,
                "--eval-len",
                8192,
                "--batch-size",
                1,
                "--pretokenized-dir",
                DATA["fineweb"],
                "--max-windows",
                1,
                "--warmup",
                3,
                "--repeats",
                10,
                "--tsv-output",
                output,
            ],
            output,
        )
    )
    for label, checkpoint, extra in (
        ("30k_dense", CKPT["30k_dense"], ["--force-sparse-layers", "all"]),
        ("30k_fixed", CKPT["30k_fixed"], ["--mask-mode", "fixed", "--share-masks"]),
        ("30k_resampled", CKPT["30k_resampled"], []),
    ):
        output = OUT / f"efficiency_{label}.tsv"
        jobs.append(
            job(
                f"efficiency_{label}",
                "profiling",
                [
                    PYTHON,
                    "eval/efficiency_eval.py",
                    "--checkpoint",
                    checkpoint,
                    "--tokenizer-path",
                    TOKENIZER,
                    "--label",
                    label,
                    "--pretokenized-dir",
                    DATA["pg19"],
                    "--deploy-sparsity",
                    "dense",
                    120,
                    60,
                    31,
                    16,
                    "--eval-len",
                    30720,
                    "--batch-size",
                    1,
                    "--warmup",
                    2,
                    "--repeats",
                    5,
                    "--tsv-output",
                    output,
                    *extra,
                ],
                output,
            )
        )

    matched_kv = (
        (
            "matched_4k_h2o_dense",
            [
                PYTHON,
                "-m",
                "eval.sparse_eval",
                "--checkpoints",
                CKPT["8k_dense"],
                "--tokenizer-path",
                TOKENIZER,
                "--deploy-pattern",
                "h2o",
                "--deploy-sparsity",
                2048,
                1024,
                512,
                256,
                "--eval-len",
                4096,
                "--batch-size",
                1,
                "--pretokenized-dir",
                DATA["fineweb"],
                "--max-windows",
                32,
            ],
        ),
        (
            "matched_4k_random_resampled",
            [
                PYTHON,
                "-m",
                "eval.sparse_eval",
                "--checkpoints",
                CKPT["8k_resampled"],
                "--tokenizer-path",
                TOKENIZER,
                "--deploy-pattern",
                "random",
                "--deploy-sparsity",
                16,
                8,
                4,
                2,
                "--eval-len",
                4096,
                "--batch-size",
                4,
                "--pretokenized-dir",
                DATA["fineweb"],
                "--max-windows",
                32,
            ],
        ),
        (
            "matched_4k_streaming_dense",
            [
                PYTHON,
                "-m",
                "eval.sparse_eval",
                "--checkpoints",
                CKPT["8k_dense"],
                "--tokenizer-path",
                TOKENIZER,
                "--deploy-pattern",
                "streaming",
                "--force-sparse-layers",
                "all",
                "--deploy-sparsity",
                16,
                8,
                4,
                2,
                "--eval-len",
                4096,
                "--batch-size",
                4,
                "--pretokenized-dir",
                DATA["fineweb"],
                "--max-windows",
                32,
            ],
        ),
    )
    for name, command in matched_kv:
        output = OUT / f"{name}.tsv"
        jobs.append(
            job(name, "profiling", [*command, "--tsv-output", output], output)
        )

    for label, checkpoint, length, deploy, batch_size in (
        ("8k_resampled", CKPT["8k_resampled"], 8192, (31, 16, 8, 4), 8),
        ("8k_mixed", CKPT["8k_mixed"], 8192, (31, 16, 8, 4), 8),
        ("30k_resampled", CKPT["30k_resampled"], 30720, (120, 60, 31, 16), 2),
    ):
        for seed in (1, 2, 3):
            output = OUT / f"passkey_repeat_{label}_seed{seed}.tsv"
            jobs.append(
                job(
                    f"passkey_repeat_{label}_seed{seed}",
                    "profiling",
                    [
                        PYTHON,
                        "eval/passkey_eval.py",
                        "--checkpoint",
                        checkpoint,
                        "--label",
                        f"{label}_seed{seed}",
                        "--tokenizer-path",
                        TOKENIZER,
                        "--deploy-sparsity",
                        *deploy,
                        "--depths",
                        *DEPTHS,
                        "--n-per-depth",
                        sample_count,
                        "--batch-size",
                        batch_size,
                        "--eval-len",
                        length,
                        "--example-seed",
                        seed,
                        "--sampling-seed",
                        seed,
                        "--mask-seed",
                        seed,
                        "--tsv-output",
                        output,
                    ],
                    output,
                )
            )

    for label, checkpoint, length, deploy, batch_size in (
        ("8k_fixed_resampled", CKPT["8k_fixed"], 8192, ("dense", 31, 16, 8, 4), 8),
        (
            "30k_fixed_resampled",
            CKPT["30k_fixed"],
            30720,
            ("dense", 120, 60, 31, 16),
            2,
        ),
    ):
        for seed in (1, 2, 3):
            output = OUT / f"passkey_repeat_{label}_seed{seed}.tsv"
            jobs.append(
                job(
                    f"passkey_repeat_{label}_seed{seed}",
                    "critical",
                    [
                        PYTHON,
                        "eval/passkey_eval.py",
                        "--checkpoint",
                        checkpoint,
                        "--label",
                        f"{label}_seed{seed}",
                        "--tokenizer-path",
                        TOKENIZER,
                        "--deploy-sparsity",
                        *deploy,
                        "--depths",
                        *DEPTHS,
                        "--n-per-depth",
                        sample_count,
                        "--batch-size",
                        batch_size,
                        "--eval-len",
                        length,
                        "--mask-mode",
                        "resampled",
                        "--mask-pool-size",
                        128,
                        "--example-seed",
                        seed,
                        "--sampling-seed",
                        seed,
                        "--mask-seed",
                        seed,
                        "--tsv-output",
                        output,
                    ],
                    output,
                )
            )

    eval_curve_8k = (
        ("dense", CKPT["8k_dense"]),
        ("fixed", CKPT["8k_fixed"]),
        ("resampled", CKPT["8k_resampled"]),
        ("mixed", CKPT["8k_mixed"]),
    )
    for arm, final_checkpoint in eval_curve_8k:
        checkpoints = checkpoint_sweep(
            final_checkpoint,
            range(5000, 50000, 5000),
        )
        output = OUT / f"eval_curve_8k_{arm}_fineweb.tsv"
        jobs.append(
            job(
                f"eval_curve_8k_{arm}_fineweb",
                "extended",
                [
                    PYTHON,
                    "-m",
                    "eval.sparse_eval",
                    "--checkpoints",
                    *checkpoints,
                    "--tokenizer-path",
                    TOKENIZER,
                    "--deploy-pattern",
                    "random",
                    "--deploy-sparsity",
                    "dense",
                    "--eval-len",
                    8192,
                    "--batch-size",
                    4,
                    "--pretokenized-dir",
                    DATA["fineweb"],
                    "--max-windows",
                    8,
                    "--tsv-output",
                    output,
                ],
                output,
            )
        )

    for arm, final_checkpoint in (
        ("dense", CKPT["30k_dense"]),
        ("fixed", CKPT["30k_fixed"]),
        ("resampled", CKPT["30k_resampled"]),
    ):
        checkpoints = checkpoint_sweep(
            final_checkpoint,
            (300, 7500, 15000, 22500, 30000),
        )
        output = OUT / f"eval_curve_30k_{arm}_pg19.tsv"
        jobs.append(
            job(
                f"eval_curve_30k_{arm}_pg19",
                "extended",
                [
                    PYTHON,
                    "-m",
                    "eval.sparse_eval",
                    "--checkpoints",
                    *checkpoints,
                    "--tokenizer-path",
                    TOKENIZER,
                    "--deploy-pattern",
                    "random",
                    "--deploy-sparsity",
                    "dense",
                    "--eval-len",
                    30720,
                    "--batch-size",
                    1,
                    "--pretokenized-dir",
                    DATA["pg19"],
                    "--max-windows",
                    4,
                    "--tsv-output",
                    output,
                ],
                output,
            )
        )
    return jobs


def gpu_free(gpu, threshold_mib):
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
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument(
        "--tiers", default="critical,extended,profiling",
        help="Comma-separated subset of critical,extended,profiling.",
    )
    parser.add_argument("--mem-free-mib", type=int, default=3000)
    parser.add_argument("--stale-min", type=int, default=180)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    CLAIMS.mkdir(parents=True, exist_ok=True)
    selected_tiers = set(args.tiers.split(","))
    jobs = [item for item in build_jobs(args.n) if item["tier"] in selected_tiers]
    missing = sorted(
        {
            str(path)
            for path in [*CKPT.values(), TOKENIZER, *DATA.values()]
            if not path.exists()
        }
    )
    blocked = {
        "quest_or_minference": "No implementation is present; baseline and budget semantics must be selected.",
        "longbench": "No compatible long-context generation harness is installed; task subset must be selected.",
        "native_30k_moba": "Final checkpoint does not exist until training completes.",
        "4b_final": "Training is incomplete at checkpoint 13000.",
    }
    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tiers": sorted(selected_tiers),
        "job_count": len(jobs),
        "missing_paths": missing,
        "blocked": blocked,
        "jobs": jobs,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"staged jobs={len(jobs)} tiers={','.join(sorted(selected_tiers))} "
        f"missing_paths={len(missing)} manifest={MANIFEST}",
        flush=True,
    )
    if args.dry_run:
        counts = {}
        for item in jobs:
            counts[item["tier"]] = counts.get(item["tier"], 0) + 1
        print(json.dumps(counts, sort_keys=True))
        return
    if missing:
        raise SystemExit("Required paths are missing; inspect manifest.json")

    now = time.time()
    for claim in glob.glob(str(CLAIMS / "*")):
        output = next(
            (item["output"] for item in jobs if item["name"] == Path(claim).name),
            None,
        )
        if output and Path(output).exists():
            continue
        if now - Path(claim).stat().st_mtime > args.stale_min * 60:
            try:
                Path(claim).rmdir()
            except OSError:
                pass

    pending = [
        item
        for item in jobs
        if not Path(item["output"]).is_file()
        or Path(item["output"]).stat().st_size == 0
    ]
    gpus = [int(value) for value in args.gpus.split(",") if value]
    attempts = {}
    running = {}
    environment = dict(
        os.environ,
        PYTHONUSERBASE="/mloscratch/homes/navasard/pylibs",
        HF_HOME="/mloscratch/homes/navasard/hf_cache",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )

    while pending or running:
        for gpu in list(running):
            item, process, handle = running[gpu]
            if process.poll() is None:
                continue
            handle.close()
            output_ok = Path(item["output"]).is_file() and Path(item["output"]).stat().st_size > 0
            print(
                f"DONE gpu{gpu} {item['name']} rc={process.returncode} "
                f"{'ok' if output_ok else 'NO-OUTPUT'}",
                flush=True,
            )
            if not output_ok and attempts[item["name"]] < 3:
                try:
                    (CLAIMS / item["name"]).rmdir()
                except OSError:
                    pass
                pending.append(item)
            del running[gpu]

        for gpu in gpus:
            if gpu in running or not gpu_free(gpu, args.mem_free_mib):
                continue
            selected = None
            while pending:
                candidate = pending.pop(0)
                claim = CLAIMS / candidate["name"]
                try:
                    claim.mkdir()
                except FileExistsError:
                    continue
                selected = candidate
                break
            if selected is None:
                continue
            attempts[selected["name"]] = attempts.get(selected["name"], 0) + 1
            log_handle = open(selected["log"], "w")
            process = subprocess.Popen(
                selected["command"],
                cwd=selected["cwd"],
                env=dict(environment, CUDA_VISIBLE_DEVICES=str(gpu)),
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
            running[gpu] = (selected, process, log_handle)
            print(
                f"START gpu{gpu} {selected['name']} tier={selected['tier']} "
                f"try={attempts[selected['name']]}",
                flush=True,
            )
        time.sleep(5)

    failed = [
        item["name"]
        for item in jobs
        if not Path(item["output"]).is_file()
        or Path(item["output"]).stat().st_size == 0
    ]
    print(f"COMPLETE jobs={len(jobs)} failed={failed}", flush=True)


if __name__ == "__main__":
    main()
