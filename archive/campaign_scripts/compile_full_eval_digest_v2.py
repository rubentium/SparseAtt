#!/usr/bin/env python3
"""Compile a complete cross-suite digest of every sparse-attention evaluation.

v2 fixes three silent-data-loss defects in v1:

1. v1 did `if run.startswith("run_"): return None`, which discarded every
   legacy-era checkpoint (``checkpoints/run_<timestamp>/``) without warning.
   That erased the entire 1.2B/8k Dense, Fixed and Resampled arms and made
   them appear never to have been trained. Legacy runs are now resolved via
   LEGACY_RUNS, and anything still unattributed is reported loudly.
2. v1's num() returned None for ``f <= 0``, deleting every true-zero accuracy
   or downstream score. Zeros are now kept for bounded metrics; only
   perplexity and throughput require strict positivity.
3. v1 swallowed unreadable files and unmatched rows silently. Every drop is
   now counted and reported, and the digest is marked UNUSABLE if any
   checkpoint path fails to attribute.
"""
import csv
import glob
import math
import os
import re
import statistics
import sys
from collections import defaultdict, Counter

R = "/mloscratch/homes/navasard/sparse/SparseAtt/eval/results/"
CKPT_ROOTS = [
    "/mloscratch/homes/navasard/sparse/checkpoints",
    "/mloscratch/homes/navasard/sparse/SparseAtt/checkpoints",
]

ARM_RE = [
    (r"mixed_to_dense_20pct", "M->D20"),
    (r"mixed_to_dense_10pct", "M->D10"),
    (r"dense_to_mixed_20pct", "D->M20"),
    (r"dense_to_mixed_10pct", "D->M10"),
    (r"resampled_to_dense", "R->D"),
    (r"moba_matched", "MoBA-m"),
    (r"moba", "MoBA"),
    (r"asentmax", "ASentMax"),
    (r"pool100", "Pool100"),
    (r"pool10", "Pool10"),
    (r"resampled", "Resampled"),
    (r"fixed", "Fixed"),
    (r"mixed", "Mixed"),
    (r"dense", "Dense"),
]

# Legacy-era runs: bare timestamp directories carry no arm information in the
# path, so they must be mapped explicitly. Arms below were resolved by reading
# each checkpoint's config.json, never by guessing from the directory name.
# Derived from each run's saved config.json (attention_type,
# sparse_num_random_blocks, sparse_mask_pool_size), not from path names.
# Replicates of the same arm get distinct pseudo-seeds so that independent
# runs are never silently pooled into a single value.
LEGACY_RUNS = {
    # 1.2B / 8k, attention_type=dense
    "run_20260523_215035": ("8k", "1.2B", "Dense", 42),
    # 1.2B / 8k, sparse_stochastic nrb=31 pool=10000 -> Resampled
    "run_20260527_053212": ("8k", "1.2B", "Resampled", 42),
    "run_20260530_194538": ("8k", "1.2B", "Resampled", 9002),
    "run_20260605_220251": ("8k", "1.2B", "Resampled", 9003),
    # 1.2B / 8k, sparse_stochastic nrb=22 pool=10000 -> different budget
    "run_20260609_063834": ("8k", "1.2B", "Resampled-22", 42),
    # 1.2B / 8k, sparse_stochastic nrb=31 pool=1 -> Fixed
    "run_20260616_011729": ("8k", "1.2B", "Fixed", 42),
    "run_20260618_175928": ("8k", "1.2B", "Fixed", 9002),
    # 1.2B / 8k, sparse_stochastic nrb=31 pool=10 -> small-pool ablation
    "run_20260529_182827": ("8k", "1.2B", "Pool10", 42),
    "run_20260529_183242": ("8k", "1.2B", "Pool10", 9002),
    "run_20260530_024216": ("8k", "1.2B", "Pool10", 9003),
    "run_20260530_032950": ("8k", "1.2B", "Pool10", 9004),
    "run_20260601_062617": ("8k", "1.2B", "Pool10", 9005),
    "run_20260601_062618": ("8k", "1.2B", "Pool10", 9006),
    "run_20260602_050252": ("8k", "1.2B", "Pool10", 9007),
}

UNRESOLVED = Counter()


def _run_token(raw):
    """Extract the run-identifying directory from any checkpoint path form.

    Handles all observed shapes:
      /.../checkpoints/<run>/checkpoint-N
      checkpoints/<run>/checkpoint-N
      <run>/checkpoint-N
      <run>
      checkpoint-N            (leaf only - not identifying, returns None)
    """
    s = (raw or "").strip().strip("/")
    if not s:
        return None
    parts = [p for p in s.split("/") if p]
    # Everything before the `checkpoints` component is filesystem prefix.
    if "checkpoints" in parts:
        parts = parts[parts.index("checkpoints") + 1:]
    elif len(parts) > 1:
        # No explicit `checkpoints` component: keep only the tail, since
        # leading components are prefix, not run identity.
        parts = parts[-2:]
    # Drop a trailing checkpoint-N leaf.
    parts = [p for p in parts if not re.fullmatch(r"checkpoint-\d+", p)]
    if not parts:
        return None
    # Prefer a descriptive parent dir over a bare timestamp sub-run.
    for p in parts:
        if not p.startswith("run_"):
            return p
    return parts[0]


def attribute(run):
    """Map a run-directory token to (ctx, scale, arm, seed), or None."""
    if run is None:
        return None
    if run in LEGACY_RUNS:
        return LEGACY_RUNS[run]
    if run.startswith("run_"):
        return None

    ctx = "30k" if re.search(r"(l30k|native30k|l30720)", run) else "8k"
    if re.search(r"1_2b|1p2b", run):
        scale = "1.2B"
    elif "3b" in run:
        scale = "3B"
    elif "4b" in run:
        scale = "4B"
    elif "365m" in run:
        scale = "365M"
    else:
        return None

    arm = next((a for p, a in ARM_RE if re.search(p, run)), None)
    if arm is None:
        return None

    sm = re.search(r"seed(\d+)", run)
    seed = int(sm.group(1)) if sm else 42
    return ctx, scale, arm, seed


def parse_ckpt(v, fallback=""):
    """Attribute a row, preferring the checkpoint column, then the file path.

    Anything that cannot be attributed is recorded in UNRESOLVED, never
    dropped silently.
    """
    key = attribute(_run_token(v))
    if key:
        return key
    key = attribute(_run_token(fallback))
    if key:
        return key
    label = (v or "").strip() or f"<empty ckpt> {fallback}"
    UNRESOLVED[label] += 1
    return None


def _f(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(f) or math.isinf(f)) else f


def num_pos(v):
    """For perplexity / throughput: must be strictly positive."""
    f = _f(v)
    return None if (f is None or f <= 0) else f


def num_nonneg(v):
    """For accuracy / score: zero is a legitimate measurement, keep it."""
    f = _f(v)
    return None if (f is None or f < 0) else f


def agg(vals):
    if not vals:
        return None
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s, len(vals)


def fmt(st):
    return f"{st[0]:8.3f}±{st[1]:5.3f}(n={st[2]})" if st else "      --       "


def known_checkpoint_dirs():
    dirs = set()
    for root in CKPT_ROOTS:
        if os.path.isdir(root):
            dirs.update(
                d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))
            )
    return dirs


def main():
    ppl = defaultdict(lambda: defaultdict(list))
    ruler = defaultdict(lambda: defaultdict(list))
    eff = defaultdict(lambda: defaultdict(list))
    down = defaultdict(lambda: defaultdict(list))

    stats = Counter()
    unreadable = []

    for f in glob.glob(R + "**/*.tsv", recursive=True):
        if "INVALID" in f or "SMOKE" in f.upper():
            stats["files_excluded_by_name"] += 1
            continue
        stats["files_seen"] += 1
        try:
            rows = list(csv.DictReader(open(f), delimiter="\t"))
        except Exception as exc:
            unreadable.append((f, repr(exc)))
            continue
        if not rows:
            stats["files_empty"] += 1
            continue
        h = rows[0]
        for r in rows:
            stats["rows_seen"] += 1
            key = parse_ckpt(r.get("checkpoint") or r.get("ckpt") or "", fallback=f)
            if not key:
                stats["rows_unattributed"] += 1
                continue
            stats["rows_attributed"] += 1
            ctx, scale, arm, seed = key
            ident = (scale, ctx, arm, seed)

            if "perplexity" in h and "deploy_sparsity" in h:
                p = num_pos(r.get("perplexity"))
                if p is not None:
                    cell = (r.get("eval_len", "?"), r.get("dataset", "?"),
                            r.get("deploy_pattern") or "random",
                            r.get("deploy_sparsity"))
                    ppl[ident][cell].append(p)
                else:
                    stats["ppl_invalid"] += 1
            elif "perplexity" in h and "budget_fraction" in h:
                p = num_pos(r.get("perplexity"))
                if p is not None:
                    cell = (r.get("selector", "topk"), r.get("budget_fraction"))
                    ppl[ident][cell].append(p)
                else:
                    stats["ppl_invalid"] += 1
            if "token_acc" in h:
                a = num_nonneg(r.get("token_acc"))
                if a is not None:
                    cell = (r.get("selector", "?"),
                            r.get("budget_fraction") or r.get("density", "?"),
                            r.get("task", "?"))
                    ruler[ident][cell].append(a)
                else:
                    stats["acc_invalid"] += 1
            if "tokens_per_second" in h:
                t = num_pos(r.get("tokens_per_second"))
                if t is not None:
                    cell = (r.get("selector", "?"),
                            r.get("budget_fraction") or r.get("realized_density"))
                    eff[ident][cell].append(t)
                else:
                    stats["eff_invalid"] += 1
            if "score" in h and "task" in h:
                s = num_nonneg(r.get("score"))
                if s is not None:
                    down[ident][r.get("task")].append(s)
                else:
                    stats["score_invalid"] += 1

    idents = set(list(ppl) + list(ruler) + list(eff) + list(down))

    print("=" * 100)
    print("COVERAGE ACCOUNTING  (read this before trusting anything below)")
    print("=" * 100)
    for k in ("files_seen", "files_excluded_by_name", "files_empty",
              "rows_seen", "rows_attributed", "rows_unattributed",
              "ppl_invalid", "acc_invalid", "eff_invalid", "score_invalid"):
        print(f"  {k:26s} {stats[k]}")
    print(f"  {'files_unreadable':26s} {len(unreadable)}")

    if unreadable:
        print("\n  UNREADABLE FILES:")
        for f, exc in unreadable[:40]:
            print(f"    {f}  {exc}")

    usable = True
    if UNRESOLVED:
        usable = False
        print("\n" + "!" * 100)
        print(f"UNATTRIBUTED CHECKPOINT PATHS: {len(UNRESOLVED)} distinct, "
              f"{sum(UNRESOLVED.values())} rows. DIGEST IS NOT USABLE.")
        print("Add each to LEGACY_RUNS or fix ARM_RE before citing any number.")
        print("!" * 100)
        for path, n in UNRESOLVED.most_common():
            print(f"  {n:6d} rows  {path}")

    # Reconcile against the checkpoint tree: every trained run should appear.
    dirs = known_checkpoint_dirs()
    if dirs:
        attributed_runs = set()
        for d in dirs:
            k = attribute(d)
            if k:
                attributed_runs.add(d)
        missing = sorted(dirs - attributed_runs)
        if missing:
            usable = False
            print("\n" + "!" * 100)
            print(f"CHECKPOINT DIRS THAT DO NOT MAP TO AN ARM: {len(missing)}")
            print("!" * 100)
            for d in missing:
                print(f"  {d}")
        arms_with_results = {(c, s, a) for (s, c, a, _) in idents}
        no_results = []
        for d in sorted(attributed_runs):
            k = attribute(d)
            if k and (k[0], k[1], k[2]) not in arms_with_results:
                no_results.append((d, k))
        if no_results:
            print("\n  TRAINED RUNS WITH ZERO EVAL ROWS:")
            for d, k in no_results:
                print(f"    {d:60s} -> {k}")

    print("\n" + "=" * 100)
    print("ARM / SEED INVENTORY  (train_ctx, scale, arm -> seeds with results)")
    print("=" * 100)
    inv = defaultdict(set)
    for (scale, ctx, arm, seed) in idents:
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
                print(f"      {p}")

    table("RANDOM / UNSTRUCTURED MASK PPL  (deployment-shift stress)",
          ppl, lambda c: len(c) == 4)
    table("STRUCTURED SELECTOR PPL", ppl, lambda c: len(c) == 2)
    table("RULER / RETRIEVAL token accuracy", ruler, lambda c: True)
    table("EFFICIENCY tokens/sec", eff, lambda c: True)
    table("DOWNSTREAM (LongBench) per-task score", down, lambda c: True)

    if not usable:
        print("\nDIGEST INCOMPLETE - see UNATTRIBUTED / UNMAPPED sections above.")
        sys.exit(2)


if __name__ == "__main__":
    main()
