#!/usr/bin/env python3
"""Stage the COMPLETE 3B evaluation suite for both arms (Dense + Mixed).

Supersedes stage_3b_evals_full.py (34 jobs/model), which itself superseded
stage_3b_evals.py (14 jobs/model).

Rationale: the 365M/1.2B flagships were characterised with 8 distinct eval
entrypoints, accumulated over five campaigns:

    eval/selector_eval.py     106 jobs
    eval.sparse_eval           22
    eval/moba_eval.py           9
    eval/ruler_eval.py          8
    eval.run_benchmarks         8
    eval/longbench_eval.py      7
    eval/passkey_eval.py        4
    eval/efficiency_eval.py     2

The 34-job matrix used only four of those. This stages all eight, for
3b_dense and 3b_mixed symmetrically, so the 3B point can sit beside the
1.2B point in a table without an asterisk.

Everything is a superset of what already exists on disk, so completed
outputs are skipped by run_eval_jobfile.py (>20 bytes == complete).

Traps encoded here:
  - `--compile` silently SIGKILLs the 3B model (no traceback, log just ends)
    in the non-selector entrypoints. Asserted absent there.
    EXCEPTION: selector_eval/moba_eval REQUIRE `--compile` -- without it
    flex_attention falls back to eager quadratic math attention that ignores
    block sparsity, silently yielding dense-equivalent PPL that is invariant
    across --top-k, plus n^2 memory that masquerades as an OOM above 8k.
  - Batch sizes are cut vs the 365M templates. 3B at 8k/batch2 peaks ~33GB;
    moba selector jobs peak ~29.5GB. 16k/30k run at batch 1.
  - TIER controls which slice is emitted, so the fragile HF-export-dependent
    jobs (longbench, run_benchmarks) can be staged separately from the core
    tensor evals and cannot block them.
"""
import json
import os

BASE = "/mloscratch/homes/navasard/sparse"
PY = "/mloscratch/homes/navasard/conda/bin/python3.13"
TOK = "/mloscratch/homes/navasard/qwen3_06b_base"
CAMPAIGN = "SCALE3B_20260802"
ROOT = f"{BASE}/SparseAtt/eval/results/{CAMPAIGN}"
DATA = "/mloscratch/homes/navasard/data"

# Core three corpora, used everywhere.
CORE = {
    "fineweb": f"{DATA}/fineweb_val_seed42",
    "pg19": f"{DATA}/pg19_ood_windows",
    "arxiv": f"{DATA}/arxiv_ood_windows",
}
# Extra held-out corpora the 365M/1.2B models were also scored on.
EXTRA = {
    "gutenberg": f"{DATA}/gutenberg_ood_windows",
    "pubmed": f"{DATA}/pubmed_ood_windows",
    "fwtail": f"{DATA}/fineweb_heldout_tail",
}
ALL_DS = {**CORE, **EXTRA}

MODELS = [
    ("3b_dense", f"{BASE}/checkpoints/l8k3b_dense_60b/run_20260720_074219/checkpoint-100000"),
    ("3b_mixed", os.environ.get(
        "MIXED_CKPT",
        f"{BASE}/checkpoints/l8k3b_mixed_60b/run_20260722_084223/checkpoint-100000")),
]
if os.environ.get("INCLUDE_M2D20"):
    MODELS.append(("3b_m2d20", os.environ["INCLUDE_M2D20"]))

TIER = os.environ.get("TIER", "core")  # core | ext30k | downstream | all

jobs = []


def add(name, sub, out, cmd):
    jobs.append({
        "name": name,
        "source": CAMPAIGN,
        "output": out,
        "log": f"{ROOT}/{sub}/logs/{name}.log",
        "command": cmd,
    })


# eval-len -> (random-mask ladder, batch size, max windows)
LENGTHS = {
    8192:  (["dense", "31", "16", "8", "4"],    "2", "48"),
    16384: (["dense", "64", "32", "16", "8"],   "1", "24"),
    30720: (["dense", "120", "60", "30", "15"], "1", "12"),
}
TAG = {8192: "8k", 16384: "16k", 30720: "30k"}
SELECTORS = ("quest", "sink_local", "moba", "sliding", "h2o")


def core_jobs(label, ckpt, d):
    # 1. random block-mask PPL ladder.
    #    8k over all six corpora; 16k/30k over the core three only.
    for elen, (ladder, bs, win) in LENGTHS.items():
        tag = TAG[elen]
        dss = ALL_DS if elen == 8192 else CORE
        for ds, path in dss.items():
            out = f"{d}/ppl/ppl_{tag}_random_{label}_{ds}.tsv"
            add(f"{label}__ppl_{tag}_random_{ds}", label, out, [
                PY, "-m", "eval.sparse_eval",
                "--checkpoints", ckpt, "--tokenizer-path", TOK,
                "--deploy-pattern", "random", "--deploy-sparsity", *ladder,
                "--eval-len", str(elen), "--batch-size", bs,
                "--pretokenized-dir", path, "--max-windows", win,
                "--mask-mode", "resampled", "--mask-pool-size", "128",
                "--tsv-output", out, "--force-sparse-layers", "all",
            ])

    # 2. structured selectors at 8k (three corpora) and 16k (fineweb only:
    #    extrapolation behaviour, not a corpus sweep).
    for sel in SELECTORS:
        for ds, path in CORE.items():
            out = f"{d}/ppl/ppl_8k_{sel}_{label}_{ds}.tsv"
            add(f"{label}__ppl_8k_{sel}_{ds}", label, out, [
                PY, "eval/selector_eval.py", "--mode", "ppl", "--selector", sel,
                "--checkpoint", ckpt, "--tokenizer-path", TOK, "--label", label,
                "--top-k", "64", "16", "8", "--eval-len", "8192",
                "--block-size", "128", "--batch-size", "1",
                "--device", "cuda", "--dtype", "bf16",
                "--tsv-output", out, "--pretokenized-dir", path,
                "--max-windows", "48",
            ])
        out = f"{d}/ppl/ppl_16k_{sel}_{label}_fineweb.tsv"
        add(f"{label}__ppl_16k_{sel}_fineweb", label, out, [
            PY, "eval/selector_eval.py", "--mode", "ppl", "--selector", sel,
            "--checkpoint", ckpt, "--tokenizer-path", TOK, "--label", label,
            "--top-k", "128", "32", "16", "--eval-len", "16384",
            "--block-size", "128", "--batch-size", "1",
            "--device", "cuda", "--dtype", "bf16",
            "--tsv-output", out, "--pretokenized-dir", CORE["fineweb"],
            "--max-windows", "24",
        ])

    # 3. dense-deploy reference, 8k over core corpora + 16k fineweb.
    for ds, path in CORE.items():
        out = f"{d}/ppl/ppl_8k_dense_{label}_{ds}.tsv"
        add(f"{label}__ppl_8k_dense_{ds}", label, out, [
            PY, "eval/selector_eval.py", "--mode", "ppl", "--selector", "dense",
            "--checkpoint", ckpt, "--tokenizer-path", TOK, "--label", label,
            "--top-k", "64", "--eval-len", "8192", "--block-size", "128",
            "--batch-size", "1", "--device", "cuda", "--dtype", "bf16",
            "--tsv-output", out, "--pretokenized-dir", path,
            "--max-windows", "48",
        ])
    out = f"{d}/ppl/ppl_16k_dense_{label}_fineweb.tsv"
    add(f"{label}__ppl_16k_dense_fineweb", label, out, [
        PY, "eval/selector_eval.py", "--mode", "ppl", "--selector", "dense",
        "--checkpoint", ckpt, "--tokenizer-path", TOK, "--label", label,
        "--top-k", "128", "--eval-len", "16384", "--block-size", "128",
        "--batch-size", "1", "--device", "cuda", "--dtype", "bf16",
        "--tsv-output", out, "--pretokenized-dir", CORE["fineweb"],
        "--max-windows", "24",
    ])

    # 4. dedicated MoBA top-k PPL sweep (eval/moba_eval.py, distinct from the
    #    moba selector in selector_eval.py -- the 365M runs carried both).
    for ds, path in CORE.items():
        out = f"{d}/ppl/ppl_8k_topk_{label}_{ds}.tsv"
        add(f"{label}__ppl_8k_topk_{ds}", label, out, [
            PY, "eval/moba_eval.py", "--mode", "ppl",
            "--checkpoint", ckpt, "--tokenizer-path", TOK, "--label", label,
            "--top-k", "64", "31", "16", "8", "4",
            "--eval-len", "8192", "--batch-size", "2",
            "--pretokenized-dir", path, "--max-windows", "48",
            "--tsv-output", out,
        ])

    # 5. position-resolved PPL, core corpora.
    for ds, path in CORE.items():
        out = f"{d}/position/position_8k_{label}_{ds}.tsv"
        add(f"{label}__position_8k_{ds}", label, out, [
            PY, "eval/selector_eval.py", "--mode", "position_ppl",
            "--selector", "dense",
            "--checkpoint", ckpt, "--tokenizer-path", TOK, "--label", label,
            "--top-k", "64", "--eval-len", "8192", "--block-size", "128",
            "--batch-size", "1", "--device", "cuda", "--dtype", "bf16",
            "--tsv-output", out, "--pretokenized-dir", path,
            "--max-windows", "12", "--position-bins", "8",
        ])

    # 6. RULER: all three tasks under random masks at 8k, plus quest/sliding
    #    on niah_multikey, plus a 16k extrapolation point.
    for task in ("niah_multikey", "niah_multivalue", "vt"):
        out = f"{d}/ruler/ruler_{label}_random_{task}_8k.tsv"
        add(f"{label}__ruler_random_{task}_8k", label, out, [
            PY, "eval/ruler_eval.py", "--checkpoint", ckpt, "--label", label,
            "--tokenizer-path", TOK, "--task", task,
            "--deploy-sparsity", "32", "16", "8",
            "--depths", "0.1", "0.3", "0.5", "0.7", "0.9",
            "--n-per-depth", "50", "--eval-len", "8192", "--block-size", "128",
            "--mask-mode", "resampled", "--mask-pool-size", "128",
            "--mask-seed", "1234", "--example-seed", "42",
            "--sampling-seed", "42", "--batch-size", "4",
            "--device", "cuda", "--dtype", "bf16", "--tsv-output", out,
        ])
    out = f"{d}/ruler/ruler_{label}_random_niah_multikey_16k.tsv"
    add(f"{label}__ruler_random_niah_multikey_16k", label, out, [
        PY, "eval/ruler_eval.py", "--checkpoint", ckpt, "--label", label,
        "--tokenizer-path", TOK, "--task", "niah_multikey",
        "--deploy-sparsity", "64", "32", "16",
        "--depths", "0.1", "0.3", "0.5", "0.7", "0.9",
        "--n-per-depth", "50", "--eval-len", "16384", "--block-size", "128",
        "--mask-mode", "resampled", "--mask-pool-size", "128",
        "--mask-seed", "1234", "--example-seed", "42",
        "--sampling-seed", "42", "--batch-size", "2",
        "--device", "cuda", "--dtype", "bf16", "--tsv-output", out,
    ])

    # 7. passkey at 8k and 16k.
    for elen, bs, tag in ((8192, "8", "8k"), (16384, "4", "16k")):
        ladder = (["dense", "31", "16", "8", "4"] if elen == 8192
                  else ["dense", "64", "32", "16", "8"])
        out = f"{d}/passkey/passkey_{tag}_{label}.tsv"
        add(f"{label}__passkey_{tag}_random", label, out, [
            PY, "eval/passkey_eval.py", "--checkpoint", ckpt, "--label", label,
            "--tokenizer-path", TOK, "--deploy-sparsity", *ladder,
            "--depths", "0.1", "0.3", "0.5", "0.7", "0.9",
            "--n-per-depth", "100", "--batch-size", bs,
            "--eval-len", str(elen), "--block-size", "128",
            "--mask-mode", "resampled", "--device", "cuda",
            "--tsv-output", out,
        ])

    # 8. efficiency / throughput at 8k and 16k.
    for elen, tag in ((8192, "8k"), (16384, "16k")):
        ladder = (["dense", "31", "16", "8", "4"] if elen == 8192
                  else ["dense", "64", "32", "16", "8"])
        out = f"{d}/efficiency/efficiency_{tag}_{label}.tsv"
        add(f"{label}__efficiency_{tag}", label, out, [
            PY, "eval/efficiency_eval.py", "--checkpoint", ckpt,
            "--tokenizer-path", TOK, "--label", label,
            "--pretokenized-dir", CORE["fineweb"],
            "--deploy-sparsity", *ladder, "--eval-len", str(elen),
            "--batch-size", "1", "--warmup", "3", "--repeats", "10",
            "--tsv-output", out, "--force-sparse-layers", "all",
        ])


def ext30k_jobs(label, ckpt, d):
    """30k context-extension tier.

    The core tier only reaches 30k via the random-mask ladder (3 jobs), which
    is far thinner than the 365M/1.2B treatment -- those carried selector
    budgets and RULER at 30k too (1.2B/30k Dense: 34 deploy-sparsity rows,
    37 selector rows, 250 RULER rows).

    All 3B models are trained at 8k, so every job here is extrapolation to
    3.75x the training context -- which is exactly where Mixed is supposed to
    hold up better than Dense, so the arms must stay matched cell for cell.

    Corpora match what the 365M/1.2B 30k runs actually used (pg19, fineweb,
    arxiv, pubmed, gutenberg) -- NOT the arxiv30k/longctx30k dirs, which were
    never used at this eval length.
    """
    ladder30 = ["dense", "120", "60", "30", "15"]

    # random-mask ladder over the two held-out corpora the core tier skips
    for ds in ("pubmed", "gutenberg"):
        out = f"{d}/ppl/ppl_30k_random_{label}_{ds}.tsv"
        add(f"{label}__ppl_30k_random_{ds}", label, out, [
            PY, "-m", "eval.sparse_eval",
            "--checkpoints", ckpt, "--tokenizer-path", TOK,
            "--deploy-pattern", "random", "--deploy-sparsity", *ladder30,
            "--eval-len", "30720", "--batch-size", "1",
            "--pretokenized-dir", EXTRA[ds], "--max-windows", "12",
            "--mask-mode", "resampled", "--mask-pool-size", "128",
            "--tsv-output", out, "--force-sparse-layers", "all",
        ])

    # structured selectors at 30k, core three corpora
    for sel in SELECTORS:
        for ds, path in CORE.items():
            out = f"{d}/ppl/ppl_30k_{sel}_{label}_{ds}.tsv"
            add(f"{label}__ppl_30k_{sel}_{ds}", label, out, [
                PY, "eval/selector_eval.py", "--mode", "ppl", "--selector", sel,
                "--checkpoint", ckpt, "--tokenizer-path", TOK, "--label", label,
                "--top-k", "240", "60", "30", "--eval-len", "30720",
                "--block-size", "128", "--batch-size", "1",
                "--device", "cuda", "--dtype", "bf16",
                "--tsv-output", out, "--pretokenized-dir", path,
                "--max-windows", "12",
            ])

    # dense-deploy reference at 30k
    for ds, path in CORE.items():
        out = f"{d}/ppl/ppl_30k_dense_{label}_{ds}.tsv"
        add(f"{label}__ppl_30k_dense_{ds}", label, out, [
            PY, "eval/selector_eval.py", "--mode", "ppl", "--selector", "dense",
            "--checkpoint", ckpt, "--tokenizer-path", TOK, "--label", label,
            "--top-k", "240", "--eval-len", "30720", "--block-size", "128",
            "--batch-size", "1", "--device", "cuda", "--dtype", "bf16",
            "--tsv-output", out, "--pretokenized-dir", path,
            "--max-windows", "12",
        ])

    # position-resolved PPL at 30k -- where extrapolation decay shows up
    out = f"{d}/position/position_30k_{label}_fineweb.tsv"
    add(f"{label}__position_30k_fineweb", label, out, [
        PY, "eval/selector_eval.py", "--mode", "position_ppl",
        "--selector", "dense",
        "--checkpoint", ckpt, "--tokenizer-path", TOK, "--label", label,
        "--top-k", "240", "--eval-len", "30720", "--block-size", "128",
        "--batch-size", "1", "--device", "cuda", "--dtype", "bf16",
        "--tsv-output", out, "--pretokenized-dir", CORE["fineweb"],
        "--max-windows", "12", "--position-bins", "8",
    ])

    # RULER + passkey + efficiency at 30k
    out = f"{d}/ruler/ruler_{label}_random_niah_multikey_30k.tsv"
    add(f"{label}__ruler_random_niah_multikey_30k", label, out, [
        PY, "eval/ruler_eval.py", "--checkpoint", ckpt, "--label", label,
        "--tokenizer-path", TOK, "--task", "niah_multikey",
        "--deploy-sparsity", "120", "60", "30",
        "--depths", "0.1", "0.3", "0.5", "0.7", "0.9",
        "--n-per-depth", "25", "--eval-len", "30720", "--block-size", "128",
        "--mask-mode", "resampled", "--mask-pool-size", "128",
        "--mask-seed", "1234", "--example-seed", "42",
        "--sampling-seed", "42", "--batch-size", "1",
        "--device", "cuda", "--dtype", "bf16", "--tsv-output", out,
    ])

    out = f"{d}/passkey/passkey_30k_{label}.tsv"
    add(f"{label}__passkey_30k_random", label, out, [
        PY, "eval/passkey_eval.py", "--checkpoint", ckpt, "--label", label,
        "--tokenizer-path", TOK, "--deploy-sparsity", *ladder30,
        "--depths", "0.1", "0.3", "0.5", "0.7", "0.9",
        "--n-per-depth", "50", "--batch-size", "1",
        "--eval-len", "30720", "--block-size", "128",
        "--mask-mode", "resampled", "--device", "cuda",
        "--tsv-output", out,
    ])

    out = f"{d}/efficiency/efficiency_30k_{label}.tsv"
    add(f"{label}__efficiency_30k", label, out, [
        PY, "eval/efficiency_eval.py", "--checkpoint", ckpt,
        "--tokenizer-path", TOK, "--label", label,
        "--pretokenized-dir", CORE["fineweb"],
        "--deploy-sparsity", *ladder30, "--eval-len", "30720",
        "--batch-size", "1", "--warmup", "2", "--repeats", "5",
        "--tsv-output", out, "--force-sparse-layers", "all",
    ])


def downstream_jobs(label, ckpt, d):
    """HF-export-dependent evals. Staged separately: these convert the
    checkpoint to HF format first, which is the least-tested path at 3B."""
    hf = f"{d}/hf_exports/{label}"

    for task in ("narrativeqa", "qasper", "multifieldqa_en", "2wikimqa"):
        outdir = f"{d}/longbench/{label}"
        out = f"{outdir}/{label}_{task}.done"
        add(f"{label}__longbench_{task}", label, out, [
            PY, "eval/longbench_eval.py", "--checkpoint", ckpt,
            "--tokenizer-path", TOK, "--label", label,
            "--data-root", f"{BASE}/eval_data/longbench",
            "--tasks", task, "--max-context", "30720",
            "--device", "cuda", "--dtype", "bf16",
            "--hf-export-dir", hf, "--output-dir", outdir,
            "--completion-marker", out,
        ])

    for task in ("mmlu", "arc_challenge", "gsm8k"):
        out = f"{d}/downstream/raw_json/{label}_{task}.json"
        add(f"{label}__harness_{task}", label, out, [
            PY, "-m", "eval.run_benchmarks", "--checkpoints", ckpt,
            "--label", label, "--tokenizer-path", TOK,
            "--data-dir", f"{BASE}/eval_data", "--tasks", task,
            "--device", "cuda", "--dtype", "bf16", "--batch-size", "auto",
            "--output", out,
            "--tsv-output", f"{d}/downstream/evals.tsv",
            "--hf-export-dir", hf,
        ])


for label, ckpt in MODELS:
    d = f"{ROOT}/{label}"
    if TIER in ("core", "all"):
        core_jobs(label, ckpt, d)
    if TIER in ("ext30k", "all"):
        ext30k_jobs(label, ckpt, d)
    if TIER in ("downstream", "all"):
        downstream_jobs(label, ckpt, d)

# selector_eval/moba_eval REQUIRE --compile: without it flex_attention graph-breaks
# to eager quadratic math attention, which ignores block sparsity. That silently
# returns dense-equivalent PPL (invariant across --top-k) and allocates n^2, which
# looks like an OOM above 8k. Verified 2026-08-04: with --compile, quest at 8k gives
# 11.661/11.737/11.960 across budgets 1.0/0.25/0.125; without it, all three are equal.
# The SIGKILL hazard noted above applies to whole-model compile in the other
# entrypoints, so keep banning --compile there.
for j in jobs:
    cmd = " ".join(j["command"])
    is_selector = "selector_eval" in cmd
    if is_selector:
        if "--compile" not in j["command"]:
            j["command"].append("--compile")
    else:
        # moba_eval.py has no --compile flag; it always torch.compile()s the
        # model internally (moba_eval.py:147), so it never hit the eager
        # fallback bug. Passing --compile there is an argparse error.
        assert "--compile" not in j["command"], \
            f"--compile silently SIGKILLs the 3B model: {j['name']}"

os.makedirs(ROOT, exist_ok=True)
path = f"{ROOT}/{os.environ.get('JOBFILE', 'jobs_all.json')}"
with open(path, "w") as f:
    json.dump({"campaign": CAMPAIGN, "jobs": jobs}, f, indent=2)

pending = [j for j in jobs
           if not (os.path.exists(j["output"]) and os.path.getsize(j["output"]) > 20)]
print("wrote", path)
print("tier:", TIER, "| models:", [m[0] for m in MODELS])
print("jobs:", len(jobs), f"({len(jobs) // max(len(MODELS), 1)} per model)")
print("pending:", len(pending), "| already complete:", len(jobs) - len(pending))
