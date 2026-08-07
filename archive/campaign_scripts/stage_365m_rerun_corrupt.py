#!/usr/bin/env python3
"""Stage a priority-ordered re-run queue for the 92 corrupt 365M evaluations.

Corrupt == any perplexity cell that is inf / nan / <= 0. Those jobs crashed on
`math.exp(average_nll)` overflow and silently recorded the failure. The old
supervisor treated them as complete because it only checked file size, so the
corrupt outputs are deleted here to force a genuine re-run.
"""
import csv
import glob
import json
import os

BASE = (
    "/mloscratch/homes/navasard/sparse/SparseAtt/eval/results/"
    "M2D_365M_MULTISEED_20260731/"
)
OUT = BASE + "jobs.rerun_corrupt.json"

# Lower sorts first. Random-mask backs the headline elasticity result; M->D10
# has the fewest usable seeds (n=1-3), so it gains the most per job.
METRIC_PRIORITY = [("random", 0), ("topk", 1), ("position", 3)]
ARM_PRIORITY = [("m2d10", 0), ("m2d20", 1), ("mixed", 2), ("dense", 3)]


def is_corrupt(path):
    try:
        rows = list(csv.DictReader(open(path), delimiter="\t"))
    except Exception:
        return False
    if not rows or "perplexity" not in rows[0]:
        return False
    for r in rows:
        v = (r.get("perplexity") or "").strip().lower()
        if v in ("inf", "-inf", "nan", "0.0", ""):
            return True
        try:
            if float(v) <= 0.0:
                return True
        except ValueError:
            return True
    return False


def rank(job):
    name = os.path.basename(job["output"]).lower()
    metric = next((w for k, w in METRIC_PRIORITY if k in name), 2)
    arm = next((w for k, w in ARM_PRIORITY if k in name), 2)
    return (metric, arm, name)


def main():
    corrupt = {
        os.path.realpath(f)
        for f in glob.glob(BASE + "**/*.tsv", recursive=True)
        if is_corrupt(f)
    }

    jobs = []
    for jf in ("jobs.json", "jobs.baselines.json"):
        d = json.load(open(BASE + jf))
        jobs += d if isinstance(d, list) else d.get("jobs", [])

    seen = set()
    selected = []
    for j in jobs:
        p = os.path.realpath(j["output"])
        if p in corrupt and p not in seen:
            seen.add(p)
            selected.append(j)

    selected.sort(key=rank)
    for j in selected:
        j["status"] = "pending"

    removed = 0
    for j in selected:
        try:
            os.remove(j["output"])
            removed += 1
        except FileNotFoundError:
            pass

    json.dump({"jobs": selected}, open(OUT, "w"), indent=1)

    print(f"corrupt outputs found : {len(corrupt)}")
    print(f"matched to job defs   : {len(selected)}")
    print(f"stale outputs deleted : {removed}")
    print(f"jobfile               : {OUT}\n")
    print("execution order (first 12):")
    for j in selected[:12]:
        print("  ", os.path.basename(j["output"]))


if __name__ == "__main__":
    main()
