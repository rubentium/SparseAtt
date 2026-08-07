#!/usr/bin/env python3
import copy
import json
from pathlib import Path


JOBFILE = Path(
    "/mloscratch/homes/navasard/sparse/SparseAtt/eval/results/"
    "M2D_365M_MULTISEED_20260731/jobs.trimmed.json"
)
SOURCE_CHECKPOINT = (
    "/mloscratch/homes/navasard/sparse/checkpoints/"
    "l8k365m_mixed_to_dense_20pct_seed43/run_20260731_001031/"
    "checkpoint-44000"
)
BASELINES = (
    ("dense_seed43", "/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_dense_seed43/run_20260722_221755/checkpoint-44000"),
    ("dense_seed44", "/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_dense_seed44/run_20260722_223953/checkpoint-44000"),
    ("dense_seed45", "/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_dense_seed45/run_20260722_221755/checkpoint-44000"),
    ("dense_seed46", "/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_dense_seed46/run_20260722_223953/checkpoint-44000"),
    ("mixed_seed43", "/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_mixed_seed43/run_20260719_234149/checkpoint-44000"),
    ("mixed_seed44", "/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_mixed_seed44/run_20260722_221755/checkpoint-44000"),
    ("mixed_seed45", "/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_mixed_seed45/run_20260722_223953/checkpoint-44000"),
    ("mixed_seed46", "/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_mixed_seed46/run_20260722_223953/checkpoint-44000"),
)


def replace_all(value, replacements):
    if isinstance(value, str):
        for old, new in replacements:
            value = value.replace(old, new)
        return value
    if isinstance(value, list):
        return [replace_all(item, replacements) for item in value]
    if isinstance(value, dict):
        return {key: replace_all(item, replacements) for key, item in value.items()}
    return value


def main():
    jobs = json.loads(JOBFILE.read_text())["jobs"]
    if len(jobs) != 481:
        raise RuntimeError(f"Expected 481 trimmed jobs, found {len(jobs)}")
    core = jobs[166:211]
    if len(core) != 45:
        raise RuntimeError(f"Expected 45 core templates, found {len(core)}")

    appended = []
    for label, checkpoint in BASELINES:
        if not Path(checkpoint, "model.pt").is_file():
            raise FileNotFoundError(checkpoint)
        appended.extend(
            replace_all(
                copy.deepcopy(core),
                (
                    (SOURCE_CHECKPOINT, checkpoint),
                    ("365m_m2d20_seed43", f"365m_{label}"),
                ),
            )
        )

    JOBFILE.write_text(json.dumps({"jobs": jobs + appended}, indent=2) + "\n")
    print(f"original={len(jobs)} appended={len(appended)} total={len(jobs) + len(appended)}")


if __name__ == "__main__":
    main()
