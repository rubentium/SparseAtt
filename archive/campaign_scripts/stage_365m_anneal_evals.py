#!/usr/bin/env python3
import copy
import json
import os
from pathlib import Path


SOURCE = Path(
    "/mloscratch/homes/navasard/sparse/SparseAtt/eval/results/"
    "ALL_ADAPT_EVAL_RECOVERY_20260731/jobs.json"
)
OUTPUT = Path(
    "/mloscratch/homes/navasard/sparse/SparseAtt/eval/results/"
    "M2D_365M_MULTISEED_20260731/jobs.json"
)

CHECKPOINTS = (
    ("m2d20_seed42", "/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_mixed_to_dense_20pct_seed42/run_20260731_001031/checkpoint-44000"),
    ("m2d20_seed43", "/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_mixed_to_dense_20pct_seed43/run_20260731_001031/checkpoint-44000"),
    ("m2d20_seed44", "/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_mixed_to_dense_20pct_seed44/run_20260731_001031/checkpoint-44000"),
    ("m2d20_seed45", "/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_mixed_to_dense_20pct_seed45/run_20260731_001031/checkpoint-44000"),
    ("m2d10_seed42", "/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_mixed_to_dense_10pct_seed42/run_20260731_094221/checkpoint-44000"),
    ("m2d10_seed43", "/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_mixed_to_dense_10pct_seed43/run_20260731_094058/checkpoint-44000"),
    ("m2d10_seed44", "/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_mixed_to_dense_10pct_seed44/run_20260731_094255/checkpoint-44000"),
    # This endpoint is still training. Its jobs are deliberately last in the queue.
    ("m2d20_seed46", "/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_mixed_to_dense_20pct_seed46/run_20260731_093823/checkpoint-44000"),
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
    source_jobs = json.loads(SOURCE.read_text())["jobs"]
    templates = [job for job in source_jobs if job["name"].startswith("m2d20__")]
    if len(templates) != 166:
        raise RuntimeError(f"Expected 166 templates, found {len(templates)}")
    old_checkpoints = {
        value
        for job in templates
        for value in job["command"]
        if isinstance(value, str) and "/checkpoint-50462" in value
    }
    if len(old_checkpoints) != 1:
        raise RuntimeError(f"Expected one template checkpoint, found {old_checkpoints}")
    old_checkpoint = old_checkpoints.pop()

    jobs = []
    for index, (label, checkpoint) in enumerate(CHECKPOINTS):
        if index < len(CHECKPOINTS) - 1 and not Path(checkpoint, "model.pt").is_file():
            raise FileNotFoundError(checkpoint)
        jobs.extend(
            replace_all(
                copy.deepcopy(templates),
                (
                    (old_checkpoint, checkpoint),
                    (
                        "MIXED_TO_DENSE_20PCT_FULL_20260730",
                        f"M2D_365M_MULTISEED_20260731/{label}",
                    ),
                    ("m2d20__", f"365m_{label}__"),
                    ("m2d20", f"365m_{label}"),
                    ("1p2b", "365m"),
                ),
            )
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(".tmp")
    temporary.write_text(json.dumps({"jobs": jobs}, indent=2) + "\n")
    os.replace(temporary, OUTPUT)
    print(f"staged={len(jobs)} checkpoints={len(CHECKPOINTS)}")


if __name__ == "__main__":
    main()
