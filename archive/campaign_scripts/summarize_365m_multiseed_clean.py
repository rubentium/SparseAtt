#!/usr/bin/env python3
"""Aggregate 365M multiseed results, excluding corrupt (inf/nan) evaluations."""
import csv
import glob
import math
import re
import statistics
from collections import defaultdict

BASE = (
    "/mloscratch/homes/navasard/sparse/SparseAtt/eval/results/"
    "M2D_365M_MULTISEED_20260731/"
)

ARMS = ["Dense", "Mixed", "M->D20", "M->D10"]

CKPT_PATTERNS = [
    (re.compile(r"l8k365m_mixed_to_dense_20pct_seed(\d+)"), "M->D20"),
    (re.compile(r"l8k365m_mixed_to_dense_10pct_seed(\d+)"), "M->D10"),
    (re.compile(r"l8k365m_mixed_seed(\d+)"), "Mixed"),
    (re.compile(r"l8k365m_dense_seed(\d+)"), "Dense"),
]
LABEL_PATTERNS = [
    (re.compile(r"m2d20_seed(\d+)"), "M->D20"),
    (re.compile(r"m2d10_seed(\d+)"), "M->D10"),
    (re.compile(r"mixed_seed(\d+)"), "Mixed"),
    (re.compile(r"dense_seed(\d+)"), "Dense"),
]


def classify(row):
    ckpt = row.get("checkpoint") or ""
    for pattern, arm in CKPT_PATTERNS:
        m = pattern.search(ckpt)
        if m:
            return arm, int(m.group(1))
    label = row.get("label") or ""
    for pattern, arm in LABEL_PATTERNS:
        m = pattern.search(label)
        if m:
            return arm, int(m.group(1))
    return None, None


def num(value):
    if value is None:
        return None
    try:
        f = float(value)
    except ValueError:
        return None
    if math.isnan(f) or math.isinf(f) or f <= 0.0:
        return None
    return f


def load(pattern):
    for path in glob.glob(BASE + pattern, recursive=True):
        try:
            rows = list(csv.DictReader(open(path), delimiter="\t"))
        except Exception:
            continue
        if rows:
            yield path, rows


def clean_ppl_rows(rows):
    """Reject the whole file if any perplexity cell is corrupt."""
    out = []
    for r in rows:
        p = num(r.get("perplexity"))
        if p is None:
            return None
        out.append((r, p))
    return out


def stat(values):
    if not values:
        return None
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, sd, len(values)


def show(title, table, order=None):
    print(f"\n===== {title} =====")
    cells = order or sorted({c for d in table.values() for c in d}, key=str)
    for cell in cells:
        parts = []
        for arm in ARMS:
            vals = [v for (a, s), d in table.items() if a == arm and cell in d
                    for v in [d[cell]]]
            st = stat(vals)
            parts.append(f"{arm}:{st[0]:8.3f}±{st[1]:5.3f}(n={st[2]})" if st
                         else f"{arm}:     --        ")
        print(f"  {str(cell):28s} " + " ".join(parts))


def main():
    random16 = defaultdict(dict)
    topk = defaultdict(dict)
    longbench = defaultdict(dict)
    ruler = defaultdict(lambda: defaultdict(list))
    corrupt = defaultdict(int)

    # ---- random-mask PPL (16k) ----
    for path, rows in load("**/ppl_16k_random_*.tsv"):
        corpus = re.search(r"_(fineweb|pg19|arxiv)\.tsv$", path)
        if not corpus:
            continue
        arm, seed = classify(rows[0])
        if arm is None:
            continue
        cleaned = clean_ppl_rows(rows)
        if cleaned is None:
            corrupt["random16"] += 1
            continue
        for r, p in cleaned:
            random16[(arm, seed)][(corpus.group(1), r["deploy_sparsity"])] = p

    # ---- top-k PPL ----
    for path, rows in load("**/ppl_*k_topk_*.tsv"):
        corpus = re.search(r"_(fineweb|pg19|arxiv)\.tsv$", path)
        if not corpus or "30k" in path.split("/")[-1]:
            continue
        arm, seed = classify(rows[0])
        if arm is None:
            continue
        cleaned = clean_ppl_rows(rows)
        if cleaned is None:
            corrupt["topk"] += 1
            continue
        length = "16k" if "16k" in path.split("/")[-1] else "8k"
        for r, p in cleaned:
            frac = num(r.get("budget_fraction"))
            if frac:
                topk[(arm, seed)][(length, corpus.group(1), round(frac, 3))] = p

    # ---- LongBench ----
    for path, rows in load("**/longbench/**/*_summary.tsv"):
        arm, seed = classify(rows[0])
        if arm is None:
            continue
        for r in rows:
            score = num(r.get("score"))
            task = r.get("task")
            if score is not None and task:
                longbench[(arm, seed)][task] = score

    # ---- RULER ----
    for path, rows in load("**/ruler*.tsv"):
        arm, seed = classify(rows[0])
        if arm is None:
            continue
        length = "16k" if "16k" in path.split("/")[-1] else "8k"
        sel = rows[0].get("selector") or (
            "random" if "random" in path.split("/")[-1] else "?")
        for r in rows:
            acc = num(r.get("token_acc"))
            if acc is not None:
                budget = r.get("budget_fraction") or r.get("density") or "?"
                try:
                    budget = f"{float(budget):.2f}"
                except (TypeError, ValueError):
                    budget = str(budget)
                ruler[(arm, seed)][(length, sel, budget)].append(acc)

    print("corrupt files skipped:", dict(corrupt))

    print("\n########## RANDOM-MASK PPL @16k (deployment-shift stress) ##########")
    for corpus in ("pg19", "fineweb", "arxiv"):
        sub = defaultdict(dict)
        for k, d in random16.items():
            for (c, budget), v in d.items():
                if c == corpus:
                    sub[k][budget] = v
        if sub:
            show(f"random-mask 16k {corpus}", sub,
                 order=["dense", "64", "32", "16", "8"])
            print(f"  --- degradation dense -> 8 ({corpus}) ---")
            for arm in ARMS:
                deg = []
                for (a, s), d in sub.items():
                    if a == arm and "dense" in d and "8" in d:
                        deg.append(100 * (d["8"] / d["dense"] - 1))
                st = stat(deg)
                if st:
                    print(f"    {arm:8s} +{st[0]:6.1f}% ± {st[1]:5.1f} (n={st[2]})")

    print("\n########## TOP-K PPL ##########")
    for length in ("8k", "16k"):
        for corpus in ("fineweb",):
            sub = defaultdict(dict)
            for k, d in topk.items():
                for (ln, c, frac), v in d.items():
                    if ln == length and c == corpus:
                        sub[k][frac] = v
            if sub:
                show(f"top-k {length} {corpus}", sub)

    print("\n########## LONGBENCH ##########")
    for arm in ARMS:
        entries = sorted((s, statistics.mean(d.values()), len(d))
                         for (a, s), d in longbench.items() if a == arm and d)
        if entries:
            means = [m for _, m, _ in entries]
            st = stat(means)
            detail = ", ".join(f"s{s}:{m:.3f}" for s, m, _ in entries)
            print(f"  {arm:8s} {st[0]:.4f} ± {st[1]:.4f} (n={st[2]})  [{detail}]")

    print("\n########## RULER token-acc ##########")
    agg = defaultdict(lambda: defaultdict(list))
    for (arm, seed), cells in ruler.items():
        for cell, vals in cells.items():
            agg[arm][cell].append(statistics.mean(vals))
    for cell in sorted({c for a in agg.values() for c in a}, key=str):
        parts = []
        for arm in ARMS:
            st = stat(agg[arm].get(cell, []))
            if st:
                parts.append(f"{arm}:{st[0]:.4f}±{st[1]:.4f}(n={st[2]})")
        if parts:
            print(f"  {str(cell):26s} " + " ".join(parts))


if __name__ == "__main__":
    main()
