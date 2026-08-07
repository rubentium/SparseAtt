#!/usr/bin/env python3
"""Compile a complete cross-suite digest of every sparse-attention evaluation.

Attribution is keyed on the `checkpoint`/`ckpt` column rather than the file
label, because labels are inconsistent across suites while the checkpoint path
unambiguously identifies (training length, scale, arm, seed).
"""
import csv
import glob
import math
import re
import statistics
from collections import defaultdict

R = "/mloscratch/homes/navasard/sparse/SparseAtt/eval/results/"

ARM_RE = [
    (r"mixed_to_dense_20pct", "M->D20"),
    (r"mixed_to_dense_10pct", "M->D10"),
    (r"dense_to_mixed_20pct", "D->M20"),
    (r"dense_to_mixed_10pct", "D->M10"),
    (r"moba_matched", "MoBA-m"),
    (r"moba", "MoBA"),
    (r"resampled", "Resampled"),
    (r"fixed", "Fixed"),
    (r"mixed", "Mixed"),
    (r"dense", "Dense"),
]


def parse_ckpt(v):
    m = re.search(r"/checkpoints/([^/]+)/", v or "")
    if not m:
        return None
    run = m.group(1)
    if run.startswith("run_"):
        return None
    ctx = "30k" if run.startswith("l30k") else "8k"
    scale = "3B" if "3b" in run else ("1.2B" if "1_2b" in run else "365M")
    arm = next((a for p, a in ARM_RE if re.search(p, run)), None)
    if arm is None:
        return None
    sm = re.search(r"seed(\d+)", run)
    seed = int(sm.group(1)) if sm else 42
    return ctx, scale, arm, seed


def num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(f) or math.isinf(f) or f <= 0) else f


def agg(vals):
    if not vals:
        return None
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s, len(vals)


def fmt(st):
    return f"{st[0]:8.3f}±{st[1]:5.3f}(n={st[2]})" if st else "      --       "


def main():
    ppl = defaultdict(lambda: defaultdict(list))
    ruler = defaultdict(lambda: defaultdict(list))
    eff = defaultdict(lambda: defaultdict(list))
    down = defaultdict(lambda: defaultdict(list))

    for f in glob.glob(R + "**/*.tsv", recursive=True):
        if "INVALID" in f or "SMOKE" in f.upper():
            continue
        try:
            rows = list(csv.DictReader(open(f), delimiter="\t"))
        except Exception:
            continue
        if not rows:
            continue
        h = rows[0]
        for r in rows:
            key = parse_ckpt(r.get("checkpoint") or r.get("ckpt") or "")
            if not key:
                continue
            ctx, scale, arm, seed = key
            ident = (scale, ctx, arm, seed)

            if "perplexity" in h and "deploy_sparsity" in h:
                p = num(r.get("perplexity"))
                if p:
                    cell = (r.get("eval_len", "?"), r.get("dataset", "?"),
                            r.get("deploy_pattern") or "random",
                            r.get("deploy_sparsity"))
                    ppl[ident][cell].append(p)
            elif "perplexity" in h and "budget_fraction" in h:
                p = num(r.get("perplexity"))
                if p:
                    cell = (r.get("selector", "topk"), r.get("budget_fraction"))
                    ppl[ident][cell].append(p)
            if "token_acc" in h:
                a = num(r.get("token_acc"))
                if a:
                    cell = (r.get("selector", "?"),
                            r.get("budget_fraction") or r.get("density", "?"),
                            r.get("task", "?"))
                    ruler[ident][cell].append(a)
            if "tokens_per_second" in h:
                t = num(r.get("tokens_per_second"))
                if t:
                    cell = (r.get("selector", "?"),
                            r.get("budget_fraction") or r.get("realized_density"))
                    eff[ident][cell].append(t)
            if "score" in h and "task" in h:
                s = num(r.get("score"))
                if s:
                    down[ident][r.get("task")].append(s)

    print("=" * 100)
    print("ARM / SEED INVENTORY  (train_ctx, scale, arm -> seeds with results)")
    print("=" * 100)
    inv = defaultdict(set)
    for (scale, ctx, arm, seed) in set(list(ppl) + list(ruler) + list(eff) + list(down)):
        inv[(ctx, scale, arm)].add(seed)
    for k in sorted(inv):
        print(f"  {k[0]:4s} {k[1]:6s} {k[2]:10s} seeds={sorted(inv[k])}")

    def table(title, store, cellfilter, order=None):
        print("\n" + "=" * 100)
        print(title)
        print("=" * 100)
        groups = defaultdict(lambda: defaultdict(list))
        for (scale, ctx, arm, seed), cells in store.items():
            for cell, vals in cells.items():
                if not cellfilter(cell):
                    continue
                groups[(scale, ctx, cell)][arm].append(statistics.mean(vals))
        for gk in sorted(groups, key=lambda x: (x[0], x[1], str(x[2]))):
            scale, ctx, cell = gk
            arms = groups[gk]
            parts = [f"{a}:{fmt(agg(v))}" for a, v in sorted(arms.items())]
            print(f"  [{scale:6s} train{ctx:4s}] {str(cell):42s}")
            for p in parts:
                print(f"        {p}")

    table("RANDOM / UNSTRUCTURED MASK PPL  (deployment-shift stress)",
          ppl, lambda c: len(c) == 4 and c[2] in ("random", "resampled"))
    table("STRUCTURED SELECTOR PPL (top-k / quest / sliding / moba)",
          ppl, lambda c: len(c) == 2)
    table("RULER token accuracy", ruler, lambda c: True)
    table("EFFICIENCY tokens/sec", eff, lambda c: True)
    table("DOWNSTREAM / LONGBENCH", down, lambda c: True)


if __name__ == "__main__":
    main()
