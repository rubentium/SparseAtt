#!/usr/bin/env python3
import copy
import json
from pathlib import Path


RESULTS = Path("/mloscratch/homes/navasard/sparse/SparseAtt/eval/results")
SOURCE = RESULTS / "SEED43_NATIVE30K_RECOVERY_20260731/jobs.json"
OUTPUT = RESULTS / "SEED43_BASELINE_NATIVE_FOLLOWUP_20260731/jobs.json"
M2D20_CHECKPOINT = (
    "/mloscratch/homes/navasard/sparse/checkpoints/"
    "l8k1_2b_mixed_to_dense_20pct_seed43/run_20260731_073150/"
    "checkpoint-50462"
)
MIXED_CHECKPOINT = (
    "/mloscratch/homes/navasard/sparse/checkpoints/"
    "l8k1_2b_mixed_seed43/run_20260720_185617/checkpoint-50462"
)
NATIVE_CHECKPOINT = (
    "/mloscratch/homes/navasard/sparse/checkpoints/"
    "l30k1_2b_mixed_to_dense_20pct/run_20260730_180750/checkpoint-37465"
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


def keep_core(job):
    name = job["name"].lower()
    if "final_dense_ruler_1p2b_20260727" in name:
        return "30k" not in name
    if "__longbench_" in name or "__standard_harness_8k_dense" in name:
        return True
    if "__passkey_" in name:
        if "heldout_selectors" in name:
            return (
                "h2o" not in name
                and "sink_local" not in name
                and "30k" not in name
            )
        return "passkey_8k_mixed" in name or "seed1" in name
    if "__ppl_" not in name:
        return False
    if "topk" in name:
        return "30k" not in name
    if "maintrack_20260722" in name and (
        "_quest_" in name or "_sliding_" in name
    ):
        return "30k" not in name
    if "l1_2b_remaining" in name:
        if "_ppl_8k_" in name and (
            "_resampled_" in name or "_fixed_" in name
        ):
            return True
        if "_ppl_16k_random_" in name:
            return "final_endpoint_refresh" not in name
    return False


def keep_native_extra(job):
    name = job["name"].lower()
    if "__longbench_" in name or "__standard_harness_8k_dense" in name:
        return True
    if "final_dense_ruler_1p2b_20260727" in name:
        return "30k" in name
    if "__passkey_" in name and "heldout_selectors" in name:
        return (
            "30k" in name
            and "h2o" not in name
            and "sink_local" not in name
        )
    if "__ppl_" not in name:
        return False
    if "final_endpoint_refresh" in name and "_ppl_30k_random_" in name:
        return True
    if "maintrack_20260722" in name and "30k" in name:
        return "_quest_" in name or "_sliding_" in name
    return False


def main():
    jobs = json.loads(SOURCE.read_text())["jobs"]
    m2d20 = [job for job in jobs if "m2d20s43" in job["name"]]
    if len(m2d20) != 166:
        raise RuntimeError(f"Expected 166 M2D20 jobs, found {len(m2d20)}")

    core = [job for job in m2d20 if keep_core(job)]
    if len(core) != 45:
        raise RuntimeError(f"Expected 45 core jobs, found {len(core)}")
    mixed = replace_all(
        copy.deepcopy(core),
        (
            (M2D20_CHECKPOINT, MIXED_CHECKPOINT),
            ("MIXED_TO_DENSE_20PCT_SEED43_20260731", "MIXED_SEED43_CORE_20260731"),
            ("m2d20s43", "mixeds43"),
        ),
    )

    native_templates = [job for job in m2d20 if keep_native_extra(job)]
    native = replace_all(
        copy.deepcopy(native_templates),
        (
            (M2D20_CHECKPOINT, NATIVE_CHECKPOINT),
            ("MIXED_TO_DENSE_20PCT_SEED43_20260731", "NATIVE30K_M2D20_CORE_20260731"),
            ("m2d20s43", "native30km2d20"),
            ("8ktrained_", "native_"),
        ),
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({"jobs": mixed + native}, indent=2) + "\n")
    print(f"mixed={len(mixed)} native_extra={len(native)} total={len(mixed) + len(native)}")


if __name__ == "__main__":
    main()
