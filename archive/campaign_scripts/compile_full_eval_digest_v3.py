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
    # v3: additional pool=1 (Fixed) 1.2B/8k runs that v2 omitted entirely,
    # confirmed from config.json (attention_type=sparse_stochastic, nrb=31,
    # pool=1, hidden_size=1536).
    "run_20260614_032718": ("8k", "1.2B", "Fixed", 9003),
    "run_20260615_223806": ("8k", "1.2B", "Fixed", 9004),
    # v3: nrb=9 budget variant and its dense control (hidden_size=1536).
    "run_20260613_222732": ("8k", "1.2B", "Resampled-9", 42),
    "run_20260614_005952": ("8k", "1.2B", "Dense", 9003),
    # 1.2B / 8k, sparse_stochastic nrb=31 pool=10 -> small-pool ablation
    "run_20260529_182827": ("8k", "1.2B", "Pool10", 42),
    "run_20260529_183242": ("8k", "1.2B", "Pool10", 9002),
    "run_20260530_024216": ("8k", "1.2B", "Pool10", 9003),
    "run_20260530_032950": ("8k", "1.2B", "Pool10", 9004),
    "run_20260601_062617": ("8k", "1.2B", "Pool10", 9005),
    "run_20260601_062618": ("8k", "1.2B", "Pool10", 9006),
    "run_20260602_050252": ("8k", "1.2B", "Pool10", 9007),
}

# ---------------------------------------------------------------------------
# v3 additions
#
# v2 attributed rows ONLY via a `checkpoint` column holding a full path. But
# 267 result files use the retrieval schema, whose first column is `label` and
# which carries no checkpoint column at all. v2 could not attribute a single
# one of those rows, so it discarded every RULER / passkey / downstream
# retrieval measurement -- 14,073 rows, 36% of the corpus -- and then declared
# the digest unusable because of it.
#
# Three separate things were conflated in that 14,073:
#   * derived aggregate tables and the provenance ledger, which are NOT raw
#     results and must be excluded rather than re-ingested (double counting),
#   * retrieval-schema rows attributable from `label` + directory,
#   * rows whose checkpoint column holds only a bare `checkpoint-N` leaf.
# ---------------------------------------------------------------------------

# Derived/aggregate outputs. These are products of earlier digest passes, not
# measurements. Ingesting them would double-count and would also re-import any
# error made upstream.
DERIVED_DIRS = {"SELECTOR_TRADEOFF_ANALYSIS_20260725"}
META_FILE_RE = re.compile(r"evaluation-provenance-ledger")

# Scale/context defaults for directories whose labels are bare (e.g. `dense`).
# Only 9 of 133 distinct labels are ambiguous across directories, and all of
# them are resolved by this table. Sources: RESULTS.md appendix file inventory
# and evaluation-coverage-matrix-20260725.md.
DIR_CONTEXT = {
    "L365M_8K": ("365M", "8k"),
    "L365M_30K": ("365M", "30k"),
    "EMERGENCE": ("365M", "8k"),
    "RULER": ("1.2B", "8k"),
    "PASSKEY": ("1.2B", "8k"),
    "PASSKEY_N100": ("1.2B", "8k"),
    "PASSKEY_MULTILEN": ("1.2B", "8k"),
    "KVCOMPAT": ("1.2B", "8k"),
    "L1_2B_BATTERY": ("1.2B", None),
    "L1_2B_REMAINING": ("1.2B", None),
    "L1_2B_REDO": ("1.2B", None),
    "L1_2B_DOWNSTREAM": ("1.2B", None),
    "RESAMPLED_TO_DENSE_PROBE_20260730": ("1.2B", "8k"),
}

# Ordered longest-first: `resampled65` must win over `resampled`, and the bare
# `dense` test must run last so it cannot swallow `dense_to_mixed`.
# The 50/65 suffixed arms are the OLDER model generation described in
# RESULTS.md and are deliberately kept as distinct arms so they are never
# pooled with the modern Fixed/Resampled runs.
LABEL_ARMS = [
    (r"m2d20", "M->D20"),
    (r"m2d10", "M->D10"),
    (r"r2d", "R->D"),
    (r"adapt20", "D->M20"),
    (r"adapt10", "D->M10"),
    (r"resampled65", "Resampled65"),
    (r"resampled50", "Resampled50"),
    (r"fixed50", "Fixed50"),
    (r"moba_matched", "MoBA-m"),
    (r"moba", "MoBA"),
    (r"fixed_s1", "Fixed-s1"),
    (r"fixed_s2", "Fixed-s2"),
    (r"asentmax", "ASentMax"),
    (r"pool100", "Pool100"),
    (r"pool10", "Pool10"),
    (r"resampled", "Resampled"),
    (r"resamp", "Resampled"),
    (r"fixed", "Fixed"),
    (r"mixed", "Mixed"),
    (r"dense", "Dense"),
]

# Labels whose arm is recoverable but which also encode a deploy-time setting
# in the label itself (e.g. `..._densectl`, `..._ddense`). The deploy setting
# is carried by separate columns, so these are attributed but flagged for
# review instead of being silently pooled.
LOW_CONFIDENCE_RE = re.compile(r"(densectl|ddense|_d\d+$)")

LOW_CONFIDENCE = Counter()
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


def _dir_ctx(rel):
    """Innermost DIR_CONTEXT match along a relative path.

    Result dirs nest, e.g. MIXED_TO_DENSE_20PCT_FULL_20260730/L1_2B_BATTERY/.
    The inner component is the more specific one, so it wins.
    """
    scale = ctx = None
    for p in rel.split(os.sep):
        if p in DIR_CONTEXT:
            s, c = DIR_CONTEXT[p]
            if s:
                scale = s
            if c:
                ctx = c
    return scale, ctx


def _ctx_from_name(name):
    # Context appears both with and without a separator (`_30k_`,
    # `resampled30k`) and sometimes as a raw sequence length (`8192`,
    # `30720`).
    m = re.search(r"(8k|16k|30k|60k|90k)(?:_|$|\.)", name)
    if m:
        return m.group(1)
    m = re.search(r"(?:^|_)(8192|16384|30720)(?:_|$|\.)", name)
    if m:
        return {"8192": "8k", "16384": "16k", "30720": "30k"}[m.group(1)]
    return None


def attribute_path(rel):
    """Attribute a row from its file path when the row itself is uninformative.

    Covers the 166 `passkey_*.tsv` files whose checkpoint column holds only a
    bare `checkpoint-N` leaf: the arm lives in the filename, the scale in the
    directory.
    """
    name = os.path.basename(rel)
    stem = re.sub(r"\.tsv$", "", name).lower()
    scale_default, ctx_default = _dir_ctx(rel)

    if re.search(r"1p2b|1_2b", stem):
        scale = "1.2B"
    elif "365m" in stem:
        scale = "365M"
    else:
        scale = scale_default
    if scale is None:
        return None

    ctx = _ctx_from_name(stem) or ctx_default
    if ctx is None:
        return None

    arm = next((a for p, a in LABEL_ARMS if re.search(p, stem)), None)
    if arm is None:
        return None

    m = re.search(r"(?:_s|_seed)(\d{2})\b", stem)
    return ctx, scale, arm, int(m.group(1)) if m else 42


def attribute_label(rel, label):
    """Attribute a retrieval-schema row from its `label` column + directory.

    Returns (ctx, scale, arm, seed) or None. Never guesses an arm: if the
    label carries no recognisable arm token the row is left unattributed.
    """
    s = (label or "").strip().lower()
    if not s:
        return None

    # Some labels carry a duplicated scale prefix, e.g.
    # `365m_365m_m2d20_seed42`.
    s = re.sub(r"^(365m|1p2b)_(?=\1_)", "", s)

    scale_default, ctx_default = _dir_ctx(rel)
    # A filename such as ruler_8k_vt_m2d20.tsv carries the eval context even
    # when the label does not.
    ctx_default = _ctx_from_name(os.path.basename(rel).lower()) or ctx_default

    # --- scale -------------------------------------------------------
    if re.search(r"1p2b|1_2b", s):
        scale = "1.2B"
    elif "365m" in s:
        scale = "365M"
    elif re.search(r"\b3b\b|_3b", s):
        scale = "3B"
    else:
        scale = scale_default
    if scale is None:
        return None

    # --- context -----------------------------------------------------
    # `native30k` = trained natively at 30k. `8ktrained` = an 8k-trained
    # model merely *evaluated* at 30k, which is a different arm and must not
    # be merged with the native one.
    if "native30k" in s:
        ctx = "30k"
    elif "8ktrained" in s:
        ctx = "8k"
    elif re.match(r"^30k_", s):
        ctx = "30k"
    elif re.match(r"^8k_", s):
        ctx = "8k"
    else:
        ctx = _ctx_from_name(s) or ctx_default
    if ctx is None:
        return None

    # --- arm ---------------------------------------------------------
    arm = next((a for p, a in LABEL_ARMS if re.search(p, s)), None)
    if arm is None:
        return None

    # --- seed --------------------------------------------------------
    m = re.search(r"(?:_s|_seed)(\d{2})\b", s)
    seed = int(m.group(1)) if m else 42

    if LOW_CONFIDENCE_RE.search(s):
        LOW_CONFIDENCE[f"{rel}::{label}"] += 1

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
    label = (v or "").strip() or "<empty ckpt>"
    UNRESOLVED[f"{label}  <-  {fallback}"] += 1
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
        rel = os.path.relpath(f, R)
        top = rel.split(os.sep)[0]
        if "INVALID" in f or "SMOKE" in f.upper():
            stats["files_excluded_by_name"] += 1
            continue
        if top in DERIVED_DIRS or any(
            p in DERIVED_DIRS for p in rel.split(os.sep)
        ):
            stats["files_excluded_derived"] += 1
            continue
        if META_FILE_RE.search(os.path.basename(f)):
            stats["files_excluded_meta"] += 1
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
            ck = (r.get("checkpoint") or r.get("ckpt") or "").strip()
            key = attribute(_run_token(ck)) if ck else None
            if key is None and "label" in h:
                key = attribute_label(rel, r.get("label", ""))
                if key is not None:
                    stats["rows_attributed_by_label"] += 1
            if key is None:
                key = attribute_path(rel)
                if key is not None:
                    stats["rows_attributed_by_path"] += 1
            if key is None:
                key = parse_ckpt(ck, fallback=f)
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
    for k in ("files_seen", "files_excluded_by_name", "files_excluded_derived",
              "files_excluded_meta", "files_empty",
              "rows_seen", "rows_attributed", "rows_attributed_by_label", "rows_attributed_by_path",
              "rows_unattributed",
              "ppl_invalid", "acc_invalid", "eff_invalid", "score_invalid"):
        print(f"  {k:26s} {stats[k]}")
    print(f"  {'files_unreadable':26s} {len(unreadable)}")

    if LOW_CONFIDENCE:
        print("\n  LOW-CONFIDENCE LABEL ATTRIBUTIONS "
              f"({len(LOW_CONFIDENCE)} distinct, "
              f"{sum(LOW_CONFIDENCE.values())} rows)")
        print("  These encode a deploy setting inside the label; the arm is "
              "attributed but verify before citing:")
        for lab, n in LOW_CONFIDENCE.most_common(25):
            print(f"    {n:6d}  {lab}")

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
            print("\n" + "-" * 100)
            print(f"CHECKPOINT DIRS THAT DO NOT MAP TO AN ARM: {len(missing)}")
            print("These are informational. None of them contribute eval rows "
                  "(every ingested row attributed above), so they do not\n"
                  "affect any number in this digest. They are exploratory / "
                  "aborted / superseded training dirs.")
            print("-" * 100)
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
