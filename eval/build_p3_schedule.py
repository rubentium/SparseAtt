#!/usr/bin/env python3
"""Build the locked synthetic P3 evaluation schedule."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path("/mloscratch/homes/navasard/sparse")
REPO = ROOT / "SparseAtt"
INVENTORY = REPO / "analysis/PAPER_CHECKPOINT_INVENTORY.tsv"
OUT = REPO / "eval/results/P3_SYNTH_LOCKED_20260827"

TASKS = (
    {
        "task_config": "onekey_8k_r1",
        "task": "niah_multikey",
        "eval_len": 8192,
        "evidence_repeats": 1,
        "n_keys": 1,
        "top_k": "64,16,8,4",
    },
    {
        "task_config": "twokey_8k_r1",
        "task": "niah_multikey",
        "eval_len": 8192,
        "evidence_repeats": 1,
        "n_keys": 2,
        "top_k": "64,16,8,4",
    },
    {
        "task_config": "onekey_16k_r3",
        "task": "niah_multikey",
        "eval_len": 16384,
        "evidence_repeats": 3,
        "n_keys": 1,
        "top_k": "128,32,16,8",
    },
)

FIELDS = (
    "job_id", "phase", "slot", "status", "model_size", "arm", "seed",
    "checkpoint", "task_config", "task", "eval_len", "evidence_repeats",
    "n_keys", "value_width", "depths", "n_per_depth", "examples", "top_k",
)


def primary_365m() -> list[dict[str, object]]:
    checkpoints: list[dict[str, object]] = []
    with INVENTORY.open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["group"] != "primary_365m":
                continue
            family = row["family"]
            arm = "mixed" if "mixed" in family else "dense"
            if arm == "dense" and family == "l8k365m_dense":
                seed = 42
            else:
                seed = int(family.rsplit("seed", 1)[1])
            checkpoints.append(
                {
                    "model_size": "365m",
                    "arm": arm,
                    "seed": seed,
                    "checkpoint": row["absolute_path"],
                    "status": "ready",
                }
            )
    return sorted(checkpoints, key=lambda x: (int(x["seed"]), str(x["arm"])))


def scale_1p2b() -> list[dict[str, object]]:
    known = {
        (70, "mixed"): (
            ROOT / "checkpoints/l8k1p2b_mixed_seed70/run_20260822_210107/checkpoint-48962",
            "gated_waiting_for_pair_endpoint48962",
        ),
        (70, "dense"): (
            ROOT / "checkpoints/l8k1p2b_dense_seed70/run_20260823_043810/checkpoint-50462",
            "gated_training",
        ),
        (71, "dense"): (
            ROOT / "checkpoints/l8k1p2b_dense_seed71/run_20260823_140253/checkpoint-50462",
            "gated_waiting_for_pair",
        ),
        (71, "mixed"): (
            ROOT / "checkpoints/l8k1p2b_mixed_seed71/run_20260826_175205/checkpoint-50462",
            "gated_training",
        ),
    }
    rows: list[dict[str, object]] = []
    for seed in range(70, 74):
        for arm in ("dense", "mixed"):
            checkpoint, status = known.get(
                (seed, arm),
                (
                    ROOT / f"checkpoints/l8k1p2b_{arm}_seed{seed}/AUTO_RESOLVE_checkpoint-50462",
                    "gated_not_started",
                ),
            )
            rows.append(
                {
                    "model_size": "1p2b",
                    "arm": arm,
                    "seed": seed,
                    "checkpoint": str(checkpoint),
                    "status": status,
                }
            )
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs: list[dict[str, object]] = []
    for phase, checkpoints in (("A", primary_365m()), ("B", scale_1p2b())):
        for checkpoint in checkpoints:
            for task in TASKS:
                index = len(jobs)
                jobs.append(
                    {
                        "job_id": (
                            f"p3_{checkpoint['model_size']}_{checkpoint['arm']}_s"
                            f"{checkpoint['seed']}_{task['task_config']}"
                        ),
                        "phase": phase,
                        "slot": index % 4,
                        **checkpoint,
                        **task,
                        "value_width": 1,
                        "depths": "0.1,0.3,0.5,0.7,0.9",
                        "n_per_depth": 40,
                        "examples": 200,
                    }
                )

    with (OUT / "schedule.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(jobs)

    for slot in range(4):
        with (OUT / f"slot{slot}.txt").open("w") as handle:
            for row in jobs:
                if row["slot"] == slot:
                    handle.write(str(row["job_id"]) + "\n")

    print(f"wrote {len(jobs)} jobs to {OUT / 'schedule.tsv'}")
    print("phase A ready:", sum(j["phase"] == "A" for j in jobs))
    print("phase B gated:", sum(j["phase"] == "B" for j in jobs))


if __name__ == "__main__":
    main()
