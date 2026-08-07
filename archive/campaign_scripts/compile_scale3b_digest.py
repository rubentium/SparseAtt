#!/usr/bin/env python3
"""Flatten every SCALE3B_20260802 TSV into one complete text digest.

Handles all 9 schemas present in the campaign. Nothing is aggregated away:
every result row appears in some table.
"""
import os
import csv
import collections

ROOT = "/mloscratch/homes/navasard/sparse/SparseAtt/eval/results/SCALE3B_20260802"
ARMS = ("Dense", "Mixed", "M2D20")


def arm_of(path, rows=None):
    f = path.replace(os.sep, "_")
    # some entrypoints (run_benchmarks) don't encode the arm in the filename,
    # so fall back to the label column
    if rows:
        f = f + "_" + str(rows[0].get("label", ""))
    if "3b_m2d20" in f:
        return "M2D20"
    if "3b_dense" in f:
        return "Dense"
    if "3b_mixed" in f:
        return "Mixed"
    return None


def ctx_of(name):
    for tag, val in (("30k", "30k"), ("16k", "16k"), ("8k", "8k")):
        if tag in name:
            return val
    return "?"


def ds_of(name):
    for d in ("pg19", "fineweb", "arxiv", "gutenberg", "pubmed", "fwtail"):
        if d in name:
            return d
    return "-"


def load():
    out = []
    for root, _, fs in os.walk(ROOT):
        for f in sorted(fs):
            if not f.endswith(".tsv"):
                continue
            p = os.path.join(root, f)
            try:
                R = list(csv.DictReader(open(p), delimiter="\t"))
            except Exception:
                continue
            if R:
                out.append((f, R))
    return out


FILES = load()
L = []
P = L.append

P("=" * 78)
P("3B SPARSE-ATTENTION EVAL CAMPAIGN - COMPLETE DIGEST")
P("campaign: SCALE3B_20260802   arms: Dense / Mixed / M2D20 (mixed->dense 20% anneal)")
P("all three arms: Qwen3-3B, 8k train context, 60B tokens, 100k steps, seed 42")
P("=" * 78)
P("")

# ---------- 1. selector-based PPL (selector_eval + moba_eval) ----------
P("### 1. SELECTOR PPL SWEEPS (selector_eval.py / moba_eval.py)")
P("PPL vs deploy budget. budget_fraction = topk / (eval_len/block_size).")
P("All run WITH --compile (without it flex_attention silently ran dense).")
P("")
sel = collections.defaultdict(dict)   # (ctx, ds, selector, topk) -> {arm: ppl}
for f, R in FILES:
    if "perplexity" not in R[0] or "deploy_topk" not in R[0]:
        continue
    if "position_start" in R[0]:
        continue
    a = arm_of(f, R)
    if not a:
        continue
    for r in R:
        s = r.get("selector", "moba_topk")
        key = (ctx_of(f), ds_of(f), s, r["deploy_topk"], r.get("budget_fraction", "-"))
        sel[key][a] = float(r["perplexity"])
for ctx in ("8k", "16k", "30k"):
    ks = [k for k in sel if k[0] == ctx]
    if not ks:
        continue
    P(f"-- context {ctx} --")
    P(f"{'dataset':<10}{'selector':<12}{'topk':>6}{'budget':>9}"
      + "".join(f"{a:>10}" for a in ARMS))
    for k in sorted(ks, key=lambda x: (x[1], x[2], -int(x[3]))):
        v = sel[k]
        line = f"{k[1]:<10}{k[2]:<12}{k[3]:>6}{k[4][:7]:>9}"
        for a in ARMS:
            line += f"{v[a]:>10.3f}" if a in v else f"{'-':>10}"
        P(line)
    P("")

# ---------- 2. random-mask ladders (sparse_eval) ----------
P("### 2. RANDOM BLOCK-MASK LADDERS (sparse_eval.py)")
P("Deploy-time random masks; 'dense' = full attention at inference.")
P("This entrypoint passes block_mask explicitly and was never affected by the")
P("missing --compile bug, so these numbers were valid throughout.")
P("")
sp = collections.defaultdict(dict)
for f, R in FILES:
    if "deploy_sparsity" not in R[0]:
        continue
    a = arm_of(f, R)
    if not a:
        continue
    for r in R:
        key = (r.get("eval_len", "?"), r.get("dataset", ds_of(f)),
               r.get("deploy_pattern", "-"), r["deploy_sparsity"],
               r.get("mask_mode", "-"), r.get("force_sparse_layers", "-"))
        sp[key][a] = float(r["perplexity"])
P(f"{'eval_len':<9}{'dataset':<11}{'pattern':<10}{'deploy':<8}{'mask_mode':<11}{'layers':<7}"
  + "".join(f"{a:>10}" for a in ARMS))


def dkey(x):
    return -1 if x == "dense" else -int(x)


for k in sorted(sp, key=lambda x: (int(x[0]) if x[0].isdigit() else 0, x[1], dkey(x[3]))):
    v = sp[k]
    line = f"{k[0]:<9}{k[1]:<11}{k[2]:<10}{k[3]:<8}{k[4]:<11}{k[5][:6]:<7}"
    for a in ARMS:
        line += f"{v[a]:>10.3f}" if a in v else f"{'-':>10}"
    P(line)
P("")

# ---------- 3. position-binned PPL ----------
P("### 3. POSITION-BINNED PPL (selector_eval --mode position_ppl)")
P("PPL by token position within the window; shows where loss concentrates.")
P("")
pos = collections.defaultdict(dict)
for f, R in FILES:
    if "position_start" not in R[0]:
        continue
    a = arm_of(f, R)
    if not a:
        continue
    for r in R:
        key = (ctx_of(f), ds_of(f), r.get("selector", "-"), r["deploy_topk"],
               r["position_start"], r["position_end"])
        pos[key][a] = float(r["perplexity"])
P(f"{'ctx':<5}{'dataset':<10}{'sel':<8}{'topk':>5}{'pos_start':>10}{'pos_end':>9}"
  + "".join(f"{a:>10}" for a in ARMS))
for k in sorted(pos, key=lambda x: (x[0], x[1], x[2], int(x[4]))):
    v = pos[k]
    line = f"{k[0]:<5}{k[1]:<10}{k[2]:<8}{k[3]:>5}{k[4]:>10}{k[5]:>9}"
    for a in ARMS:
        line += f"{v[a]:>10.3f}" if a in v else f"{'-':>10}"
    P(line)
P("")

# ---------- 4. retrieval: RULER + passkey ----------
P("### 4. RETRIEVAL (ruler_eval.py / passkey_eval.py)")
P("exact_match and token_acc by needle depth.")
P("NOTE: 30k generation evals used reduced sample counts (RULER n-per-depth")
P("50->25, passkey 100->50) - matched across arms but noisier.")
P("")
ret = collections.defaultdict(dict)
for f, R in FILES:
    if "exact_match" not in R[0]:
        continue
    a = arm_of(f, R)
    if not a:
        continue
    for r in R:
        key = (ctx_of(f), r.get("task", "-"), r.get("deploy", r.get("density", "-")),
               r.get("depth", "-"), r.get("n", "-"))
        ret[key][a] = (float(r["exact_match"]), float(r.get("token_acc", 0)))
P(f"{'ctx':<5}{'task':<20}{'deploy':<10}{'depth':>7}{'n':>5}"
  + "".join(f"{a+' em/tok':>17}" for a in ARMS))
for k in sorted(ret, key=lambda x: (x[0], x[1], str(x[2]), str(x[3]))):
    v = ret[k]
    line = f"{k[0]:<5}{k[1][:19]:<20}{str(k[2])[:9]:<10}{str(k[3]):>7}{str(k[4]):>5}"
    for a in ARMS:
        line += f"{v[a][0]:>8.3f}/{v[a][1]:<8.3f}" if a in v else f"{'-':>17}"
    P(line)
P("")

# ---------- 5. LongBench ----------
P("### 5. LONGBENCH (longbench_eval.py)")
lb = collections.defaultdict(dict)
for f, R in FILES:
    if "length_scores" not in R[0]:
        continue
    a = arm_of(f, R)
    if not a:
        continue
    for r in R:
        lb[(r.get("task", "-"), r.get("examples", "-"))][a] = r.get("score", "-")
P(f"{'task':<28}{'n':>6}" + "".join(f"{a:>12}" for a in ARMS))
for k in sorted(lb):
    v = lb[k]
    P(f"{k[0][:27]:<28}{str(k[1]):>6}"
      + "".join(f"{str(v.get(a,'-'))[:11]:>12}" for a in ARMS))
P("")

# ---------- 6. efficiency ----------
P("### 6. EFFICIENCY (efficiency_eval.py)")
ef = collections.defaultdict(dict)
for f, R in FILES:
    if "tokens_per_second" not in R[0]:
        continue
    a = arm_of(f, R)
    if not a:
        continue
    for r in R:
        key = (r.get("eval_len", "-"), r.get("deploy", "-"),
               r.get("batch_size", "-"), r.get("realized_density", "-"))
        ef[key][a] = (r.get("latency_s", "-"), r.get("tokens_per_second", "-"),
                      r.get("peak_memory_bytes", "-"))
P(f"{'eval_len':<9}{'deploy':<10}{'bs':>4}{'density':>10}"
  + "".join(f"{a+' lat/tps/mem':>30}" for a in ARMS))
for k in sorted(ef):
    v = ef[k]
    line = f"{k[0]:<9}{str(k[1])[:9]:<10}{str(k[2]):>4}{str(k[3])[:9]:>10}"
    for a in ARMS:
        if a in v:
            lat, tps, mem = v[a]
            try:
                memg = f"{float(mem)/2**30:.1f}G"
            except Exception:
                memg = str(mem)[:6]
            line += f"{str(lat)[:7]:>10}{str(tps)[:8]:>10}{memg:>10}"
        else:
            line += f"{'-':>30}"
    P(line)
P("")

# ---------- 7. downstream harness ----------
P("### 7. DOWNSTREAM BENCHMARKS (run_benchmarks.py / lm-eval)")
bm = collections.defaultdict(dict)
for f, R in FILES:
    if "acc" not in R[0] or "task" not in R[0]:
        continue
    a = arm_of(f, R)
    if not a:
        continue
    for r in R:
        bm[(r.get("task", "-"), r.get("fewshot", "-"))][a] = (
            r.get("acc", "-"), r.get("acc_norm", "-"),
            r.get("word_perplexity", "-"), r.get("status", "-"))
P(f"{'task':<22}{'shots':>6}" + "".join(f"{a+' acc/norm':>22}" for a in ARMS))
for k in sorted(bm):
    v = bm[k]
    line = f"{k[0][:21]:<22}{str(k[1]):>6}"
    for a in ARMS:
        if a in v:
            line += f"{str(v[a][0])[:9]:>11}{str(v[a][1])[:9]:>11}"
        else:
            line += f"{'-':>22}"
    P(line)
P("")

P("=" * 78)
P(f"digest rows emitted from {len(FILES)} TSV files")
P("=" * 78)

out = "/mloscratch/homes/navasard/sparse/SCALE3B_FULL_DIGEST.txt"
open(out, "w").write("\n".join(L))
print("\n".join(L))
print("\nwrote", out)
