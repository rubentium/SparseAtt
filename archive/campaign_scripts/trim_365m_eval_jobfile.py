#!/usr/bin/env python3
import json
from pathlib import Path


BASE = Path(
    "/mloscratch/homes/navasard/sparse/SparseAtt/eval/results/"
    "M2D_365M_MULTISEED_20260731"
)
SOURCE = BASE / "jobs.json"
OUTPUT = BASE / "jobs.trimmed.json"
JOBS_PER_CHECKPOINT = 166


def keep_core(job):
    name = job["name"].lower()

    if "final_dense_ruler_1p2b_20260727" in name:
        return "30k" not in name
    if "__longbench_" in name:
        return True
    if "__standard_harness_8k_dense" in name:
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


def main():
    jobs = json.loads(SOURCE.read_text())["jobs"]
    if len(jobs) != 8 * JOBS_PER_CHECKPOINT:
        raise RuntimeError(f"Expected 1328 jobs, found {len(jobs)}")

    retained = jobs[:JOBS_PER_CHECKPOINT]
    counts = [JOBS_PER_CHECKPOINT]
    for start in range(JOBS_PER_CHECKPOINT, len(jobs), JOBS_PER_CHECKPOINT):
        chunk = jobs[start : start + JOBS_PER_CHECKPOINT]
        core = [job for job in chunk if keep_core(job)]
        if len(core) != 45:
            raise RuntimeError(
                f"Chunk {start // JOBS_PER_CHECKPOINT}: expected 45, found {len(core)}"
            )
        retained.extend(core)
        counts.append(len(core))

    OUTPUT.write_text(json.dumps({"jobs": retained}, indent=2) + "\n")
    print(f"retained={len(retained)} counts={counts}")


if __name__ == "__main__":
    main()
