#!/usr/bin/env python3
import csv
import json
import os
from collections import defaultdict
from pathlib import Path


RESULTS = Path("/mloscratch/homes/navasard/sparse/SparseAtt/eval/results")
JOBFILES = (
    RESULTS / "ALL_ADAPT_EVAL_RECOVERY_20260731/jobs.json",
    RESULTS / "SEED43_NATIVE30K_RECOVERY_20260731/jobs.json",
    RESULTS / "SEED43_BASELINE_NATIVE_FOLLOWUP_20260731/jobs.json",
)
TARGETS = {
    "m2d20_s42": "l8k1_2b_mixed_to_dense_20pct/run_20260730_071548/checkpoint-50462",
    "m2d10_s42": "l8k1_2b_mixed_to_dense_10pct/run_20260730_130654/checkpoint-50462",
    "m2d20_s43": "l8k1_2b_mixed_to_dense_20pct_seed43/run_20260731_073150/checkpoint-50462",
    "m2d10_s43": "l8k1_2b_mixed_to_dense_10pct_seed43/run_20260731_161000/checkpoint-50462",
    "mixed_s43": "l8k1_2b_mixed_seed43/run_20260720_185617/checkpoint-50462",
    "native_m2d20": "l30k1_2b_mixed_to_dense_20pct/run_20260730_180750/checkpoint-37465",
}


def read_tsv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def main():
    jobs = []
    for jobfile in JOBFILES:
        jobs.extend(json.loads(jobfile.read_text())["jobs"])

    selected = defaultdict(list)
    for job in jobs:
        command = " ".join(str(value) for value in job.get("command", []))
        for label, checkpoint in TARGETS.items():
            if checkpoint in command and os.path.isfile(job["output"]):
                selected[label].append(job)

    for label, model_jobs in selected.items():
        print("MODEL", label, "outputs", len(model_jobs))

        scores = []
        for job in model_jobs:
            if "longbench" not in job["name"].lower():
                continue
            done = json.loads(Path(job["output"]).read_text())
            summary = Path(done["summary"])
            if summary.is_file():
                scores.extend(float(row["score"]) for row in read_tsv(summary))
        if scores:
            print(" LONGBENCH", sum(scores) / len(scores), len(scores))

        for context in ("8k", "16k"):
            values = defaultdict(list)
            for job in model_jobs:
                name = job["name"].lower()
                if f"ppl_{context}_topk" not in name:
                    continue
                for row in read_tsv(Path(job["output"])):
                    values[float(row["budget_fraction"])].append(
                        float(row["perplexity"])
                    )
            if values:
                print(
                    " TOPK",
                    context,
                    {
                        budget: sum(items) / len(items)
                        for budget, items in sorted(values.items(), reverse=True)
                    },
                )

        values = defaultdict(list)
        for job in model_jobs:
            name = job["name"].lower()
            if (
                "final_endpoint_refresh" not in name
                or "ppl_16k_random" not in name
            ):
                continue
            for row in read_tsv(Path(job["output"])):
                values[row["deploy_sparsity"]].append(float(row["perplexity"]))
        if values:
            print(
                " RANDOM16",
                {
                    budget: sum(items) / len(items)
                    for budget, items in values.items()
                },
            )

        ruler = defaultdict(list)
        for job in model_jobs:
            name = job["name"].lower()
            if "final_dense_ruler" not in name:
                continue
            rows = read_tsv(Path(job["output"]))
            if not rows:
                continue
            context = "16k" if "_16k" in name else "8k" if "_8k" in name else "30k"
            selector = rows[0].get("selector", "unknown")
            ruler[(context, selector)].extend(float(row["token_acc"]) for row in rows)
        if ruler:
            print(
                " RULER",
                {
                    f"{context}_{selector}": sum(items) / len(items)
                    for (context, selector), items in ruler.items()
                },
            )

        native = defaultdict(list)
        for job in model_jobs:
            if "ppl_30k_topk_native" not in job["name"].lower():
                continue
            for row in read_tsv(Path(job["output"])):
                native[float(row["budget_fraction"])].append(
                    float(row["perplexity"])
                )
        if native:
            print(
                " NATIVE_TOPK30",
                {
                    budget: sum(items) / len(items)
                    for budget, items in sorted(native.items(), reverse=True)
                },
            )


if __name__ == "__main__":
    main()
