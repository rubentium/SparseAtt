#!/usr/bin/env python3
"""Emit a model x evaluation-family coverage table using v3 attribution."""
import csv
import glob
import os
import re
import sys
from collections import defaultdict, Counter

sys.path.insert(0, "/mloscratch/homes/navasard/sparse")
import compile_full_eval_digest_v3 as V

R = V.R


def family(h, name):
    fams = []
    if "perplexity" in h and "deploy_sparsity" in h:
        fams.append("PPL/deploy-sparsity")
    if "perplexity" in h and "budget_fraction" in h:
        fams.append("PPL/selector-budget")
    if "token_acc" in h:
        fams.append("RULER")
    if "exact_match" in h and "token_acc" not in h:
        fams.append("Passkey")
    if "tokens_per_second" in h:
        fams.append("Efficiency")
    if "score" in h and "task" in h:
        fams.append("Downstream/LongBench")
    if not fams:
        fams.append("other:" + ",".join(sorted(h)[:4]))
    return fams


cov = defaultdict(Counter)
for f in glob.glob(R + "**/*.tsv", recursive=True):
    rel = os.path.relpath(f, R)
    if "INVALID" in f or "SMOKE" in f.upper():
        continue
    if any(p in V.DERIVED_DIRS for p in rel.split(os.sep)):
        continue
    if V.META_FILE_RE.search(os.path.basename(f)):
        continue
    try:
        rows = list(csv.DictReader(open(f), delimiter="\t"))
    except Exception:
        continue
    if not rows:
        continue
    h = rows[0]
    fams = family(h, rel)
    for r in rows:
        ck = (r.get("checkpoint") or r.get("ckpt") or "").strip()
        key = V.attribute(V._run_token(ck)) if ck else None
        if key is None and "label" in h:
            key = V.attribute_label(rel, r.get("label", ""))
        if key is None:
            key = V.attribute_path(rel)
        if key is None:
            continue
        ctx, scale, arm, seed = key
        for fam in fams:
            cov[(scale, ctx, arm, seed)][fam] += 1

FAMS = ["PPL/deploy-sparsity", "PPL/selector-budget", "RULER", "Passkey",
        "Efficiency", "Downstream/LongBench"]

order = {"365M": 0, "1.2B": 1, "3B": 2, "4B": 3}
cord = {"8k": 0, "16k": 1, "30k": 2, "60k": 3, "90k": 4}


def skey(k):
    s, c, a, sd = k
    return (order.get(s, 9), cord.get(c, 9), a, sd)


print(f"{'scale':6s} {'train_ctx':9s} {'arm':13s} {'seed':>5s}  " +
      "  ".join(f"{f[:11]:>11s}" for f in FAMS) + "   TOTAL")
print("-" * 132)
cur = None
for k in sorted(cov, key=skey):
    s, c, a, sd = k
    if (s, c) != cur:
        print()
        cur = (s, c)
    cells = "  ".join(
        f"{cov[k][f]:>11d}" if cov[k][f] else f"{'-':>11s}" for f in FAMS)
    print(f"{s:6s} {c:9s} {a:13s} {sd:>5d}  {cells}   "
          f"{sum(cov[k].values()):6d}")

print("\n\nTOTALS BY EVAL FAMILY")
tot = Counter()
for k, c in cov.items():
    tot.update(c)
for f, n in tot.most_common():
    print(f"  {n:8d}  {f}")
print(f"\n  distinct (scale, train_ctx, arm, seed) identities: {len(cov)}")
