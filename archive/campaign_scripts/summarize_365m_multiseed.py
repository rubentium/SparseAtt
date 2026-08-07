#!/usr/bin/env python3
"""Aggregate 365M multiseed Dense / Mixed / M->D20 / M->D10 results."""
import csv
import math
import os
import re
import statistics
from collections import defaultdict
from pathlib import Path

RESULTS = Path(
    "/mloscratch/homes/navasard/sparse/SparseAtt/eval/results/"
    "M2D_365M_MULTISEED_20260731"
)

ARM_PATTERNS = [
    (re.compile(r"l8k365m_mixed_to_dense_20pct_seed(\d+)"), "M->D20"),
    (re.compile(r"l8k365m_mixed_to_dense_10pct_seed(\d+)"), "M->D10"),
    (re.compile(r"l8k365m_mixed_seed(\d+)"), "Mixed"),
    (re.compile(r"l8k365m_dense_seed(\d+)"), "Dense"),
    (re.compile(r"l8k365m_dense/"), "Dense"),
    (re.compile(r"l8k365m_mixed/"), "Mixed"),
]

ARM_ORDER = ["Dense", "Mixed", "M->D20", "M->D10"]


def classify(checkpoint):
    for pattern, arm in ARM_PATTERNS:
        match = pattern.search(checkpoint)
        if match:
            seed = int(match.group(1)) if match.groups() else 42
            return arm, seed
    return None, None


def read_rows(path):
    with open(path, newline="") as handle:
        yield from csv.DictReader(handle, delimiter="\t")


def to_float(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(result) or math.isinf(result) else result


def collect():
    topk = defaultdict(dict)
    random_mask = defaultdict(dict)
    selector = defaultdict(dict)
    longbench = defaultdict(lambda: defaultdict(list))
    ruler = defaultdict(lambda: defaultdict(list))

    for path in RESULTS.rglob("*.tsv"):
        name = path.name
        try:
            rows = list(read_rows(path))
        except Exception:
            continue
        if not rows:
            continue

        checkpoint = rows[0].get("checkpoint", "")
        arm, seed = classify(checkpoint)
        if arm is None:
            continue
        key = (arm, seed)

        corpus_match = re.search(r"_(fineweb|pg19|arxiv)\.tsv$", name)
        corpus = corpus_match.group(1) if corpus_match else None
        length = "16k" if "16k" in name else "8k"

        if "topk" in name and corpus:
            for row in rows:
                frac = to_float(row.get("budget_fraction"))
                ppl = to_float(row.get("perplexity"))
                if frac is None or ppl is None:
                    continue
                topk[key][(length, corpus, round(frac, 4))] = ppl

        elif "random" in name and "ppl" in name and corpus:
            for row in rows:
                frac = to_float(row.get("budget_fraction"))
                if frac is None:
                    frac = to_float(row.get("density"))
                ppl = to_float(row.get("perplexity"))
                if frac is None or ppl is None:
                    continue
                random_mask[key][(length, corpus, round(frac, 4))] = ppl

        elif name.startswith("ppl_") and ("quest" in name or "sliding" in name) and corpus:
            sel = "quest" if "quest" in name else "sliding"
            for row in rows:
                topk_val = row.get("deploy_topk") or row.get("top_k")
                ppl = to_float(row.get("perplexity"))
                if topk_val is None or ppl is None:
                    continue
                selector[key][(sel, length, corpus, str(topk_val))] = ppl

        elif "longbench" in str(path) and name.endswith("_summary.tsv"):
            task = name.replace("_summary.tsv", "").split("_")[-1]
            for row in rows:
                score = to_float(row.get("score")) or to_float(row.get("mean_score"))
                if score is None:
                    for field in ("f1", "rouge_l", "accuracy"):
                        score = to_float(row.get(field))
                        if score is not None:
                            break
                if score is not None:
                    longbench[key][name].append(score)

        elif "ruler" in name:
            for row in rows:
                acc = to_float(row.get("tokacc")) or to_float(row.get("token_accuracy"))
                if acc is None:
                    acc = to_float(row.get("exact"))
                if acc is None:
                    continue
                budget = row.get("deploy_topk") or row.get("deploy_sparsity") or "na"
                ruler[key][(length, str(budget))].append(acc)

    return topk, random_mask, selector, longbench, ruler


def summarize(label, table, cell_filter=None):
    print(f"\n===== {label} =====")
    cells = set()
    for key, data in table.items():
        for cell in data:
            if cell_filter is None or cell_filter(cell):
                cells.add(cell)

    by_arm = defaultdict(list)
    for (arm, seed), data in table.items():
        by_arm[arm].append(seed)

    print("seeds per arm:", {a: sorted(s) for a, s in sorted(by_arm.items())})

    for cell in sorted(cells, key=str):
        line = [f"{str(cell):46s}"]
        for arm in ARM_ORDER:
            values = [
                table[(arm, seed)][cell]
                for seed in sorted(by_arm.get(arm, []))
                if cell in table[(arm, seed)]
            ]
            if not values:
                line.append(f"{arm}: --        ")
                continue
            mean = statistics.mean(values)
            sd = statistics.stdev(values) if len(values) > 1 else 0.0
            line.append(f"{arm}: {mean:8.3f}±{sd:5.3f}(n={len(values)})")
        print("  ".join(line))


def main():
    topk, random_mask, selector, longbench, ruler = collect()

    summarize("TOP-K PPL 8k (fineweb)", topk,
              lambda c: c[0] == "8k" and c[1] == "fineweb")
    summarize("TOP-K PPL 16k (fineweb)", topk,
              lambda c: c[0] == "16k" and c[1] == "fineweb")
    summarize("RANDOM-MASK PPL 16k (pg19)", random_mask,
              lambda c: c[0] == "16k" and c[1] == "pg19")
    summarize("RANDOM-MASK PPL 8k (pg19)", random_mask,
              lambda c: c[0] == "8k" and c[1] == "pg19")
    summarize("SELECTOR PPL 8k fineweb", selector,
              lambda c: c[1] == "8k" and c[2] == "fineweb")

    print("\n===== LONGBENCH (per-arm aggregate) =====")
    agg = defaultdict(list)
    for (arm, seed), tasks in longbench.items():
        scores = [statistics.mean(v) for v in tasks.values() if v]
        if scores:
            agg[arm].append((seed, statistics.mean(scores), len(scores)))
    for arm in ARM_ORDER:
        entries = sorted(agg.get(arm, []))
        if not entries:
            continue
        means = [m for _, m, _ in entries]
        detail = ", ".join(f"s{s}:{m:.3f}(n={n})" for s, m, n in entries)
        sd = statistics.stdev(means) if len(means) > 1 else 0.0
        print(f"{arm:8s} mean={statistics.mean(means):.4f} ± {sd:.4f}  [{detail}]")

    print("\n===== RULER (per-arm aggregate token acc) =====")
    ragg = defaultdict(lambda: defaultdict(list))
    for (arm, seed), cells in ruler.items():
        for cell, values in cells.items():
            ragg[arm][cell].append(statistics.mean(values))
    allcells = sorted({c for a in ragg.values() for c in a}, key=str)
    for cell in allcells:
        parts = []
        for arm in ARM_ORDER:
            vals = ragg[arm].get(cell, [])
            if vals:
                sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
                parts.append(f"{arm}: {statistics.mean(vals):.4f}±{sd:.4f}(n={len(vals)})")
        if parts:
            print(f"{str(cell):24s} " + "  ".join(parts))


if __name__ == "__main__":
    main()
