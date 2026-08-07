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
    "SEED43_NATIVE30K_RECOVERY_20260731/jobs.json"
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


def checkpoint_for(jobs):
    checkpoints = {
        value
        for job in jobs
        for value in job["command"]
        if isinstance(value, str) and "/checkpoint-50462" in value
    }
    if len(checkpoints) != 1:
        raise RuntimeError(f"Expected one checkpoint, found {checkpoints}")
    return checkpoints.pop()


def main():
    source_jobs = json.loads(SOURCE.read_text())["jobs"]
    staged = []

    configs = (
        (
            "m2d20__",
            "m2d20s43__",
            "m2d20",
            "m2d20s43",
            "MIXED_TO_DENSE_20PCT_FULL_20260730",
            "MIXED_TO_DENSE_20PCT_SEED43_20260731",
            "/mloscratch/homes/navasard/sparse/checkpoints/"
            "l8k1_2b_mixed_to_dense_20pct_seed43/run_20260731_073150/"
            "checkpoint-50462",
        ),
        (
            "m2d10__",
            "m2d10s43__",
            "m2d10",
            "m2d10s43",
            "MIXED_TO_DENSE_10PCT_FULL_20260730",
            "MIXED_TO_DENSE_10PCT_SEED43_20260731",
            "/mloscratch/homes/navasard/sparse/checkpoints/"
            "l8k1_2b_mixed_to_dense_10pct_seed43/run_20260731_161000/"
            "checkpoint-50462",
        ),
    )

    m2d20_source = None
    m2d20_checkpoint = None
    for prefix, new_prefix, label, new_label, root, new_root, checkpoint in configs:
        selected = [job for job in source_jobs if job["name"].startswith(prefix)]
        if len(selected) != 166:
            raise RuntimeError(f"{prefix}: expected 166 jobs, found {len(selected)}")
        if not Path(checkpoint, "model.pt").is_file():
            raise FileNotFoundError(checkpoint)
        old_checkpoint = checkpoint_for(selected)
        replacements = (
            (old_checkpoint, checkpoint),
            (root, new_root),
            (prefix, new_prefix),
            (label, new_label),
        )
        staged.extend(replace_all(copy.deepcopy(selected), replacements))
        if prefix == "m2d20__":
            m2d20_source = selected
            m2d20_checkpoint = old_checkpoint

    native_checkpoint = (
        "/mloscratch/homes/navasard/sparse/checkpoints/"
        "l30k1_2b_mixed_to_dense_20pct/run_20260730_180750/checkpoint-37465"
    )
    if not Path(native_checkpoint, "model.pt").is_file():
        raise FileNotFoundError(native_checkpoint)
    native_source = [
        job
        for job in m2d20_source
        if "ppl_30k_topk_8ktrained_m2d20_" in job["name"]
    ]
    if len(native_source) != 3:
        raise RuntimeError(f"Expected 3 native templates, found {len(native_source)}")
    native = replace_all(
        copy.deepcopy(native_source),
        (
            (m2d20_checkpoint, native_checkpoint),
            ("MIXED_TO_DENSE_20PCT_FULL_20260730", "NATIVE30K_M2D20_20260731"),
            ("m2d20__", "native30km2d20__"),
            ("m2d20", "native30km2d20"),
            ("8ktrained_", "native_"),
        ),
    )

    jobs = native + staged
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(".tmp")
    temporary.write_text(json.dumps({"jobs": jobs}, indent=2) + "\n")
    os.replace(temporary, OUTPUT)
    print(f"staged={len(jobs)} native={len(native)} seed43={len(staged)}")


if __name__ == "__main__":
    main()
