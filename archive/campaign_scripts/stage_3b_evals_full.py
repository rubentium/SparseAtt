#!/usr/bin/env python3
"""Stage the FULL 3B scale-point evaluation campaign.

Supersedes stage_3b_evals.py, which staged only 14 jobs/model (random ladder,
quest, sink_local, dense, 1 RULER task, passkey). That was the minimal
Dense-vs-Mixed core; it is NOT enough to characterise the 3B point the way the
365M models are characterised (45 jobs/model routine, 166 for seed42).

Adds, per model:
  - moba / sliding / h2o selectors at 8k x 3 corpora        (9)
  - random block-mask ladder at 16k and 30k x 3 corpora     (6)
  - RULER niah_multivalue and vt                            (2)
  - position_ppl x 3 corpora                                (3)
                                                          = 20 new

Superset of the original 14, so already-written outputs are skipped by
run_eval_jobfile.py (>20 bytes == complete).

NB: --compile silently SIGKILLs the 3B model (no traceback). It is deliberately
absent everywhere below, including position_ppl, where the 365M template has it.

Sparsity ladders track sequence length to hold density ~0.5 at the top rung:
8k=64 blocks -> 31; 16k=128 -> 64; 30k=240 -> 120.
Batch sizes are reduced vs the 365M templates: 3B at 8k/batch2 already uses
~33GB, so 16k and 30k run at batch 1.
"""
import json, os

BASE = "/mloscratch/homes/navasard/sparse"
PY = "/mloscratch/homes/navasard/conda/bin/python3.13"
TOK = "/mloscratch/homes/navasard/qwen3_06b_base"
CAMPAIGN = "SCALE3B_20260802"
ROOT = f"{BASE}/SparseAtt/eval/results/{CAMPAIGN}"

DATASETS = {
    "fineweb": "/mloscratch/homes/navasard/data/fineweb_val_seed42",
    "pg19": "/mloscratch/homes/navasard/data/pg19_ood_windows",
    "arxiv": "/mloscratch/homes/navasard/data/arxiv_ood_windows",
}

# (label, checkpoint) -- arm identity per arm_manifest.json, NOT config.json.
MODELS = [
    ("3b_dense", f"{BASE}/checkpoints/l8k3b_dense_60b/run_20260720_074219/checkpoint-100000"),
]
if os.environ.get("INCLUDE_MIXED"):
    MODELS.append(("3b_mixed", os.environ["INCLUDE_MIXED"]))
if os.environ.get("INCLUDE_M2D20"):
    MODELS.append(("3b_m2d20", os.environ["INCLUDE_M2D20"]))

jobs = []


def add(name, sub, out, cmd):
    jobs.append({
        "name": name,
        "source": CAMPAIGN,
        "output": out,
        "log": f"{ROOT}/{sub}/logs/{name}.log",
        "command": cmd,
    })


# length -> (deploy sparsity ladder, batch size, max windows)
LENGTHS = {
    8192:  (["dense", "31", "16", "8", "4"],      "2", "48"),
    16384: (["dense", "64", "32", "16", "8"],     "1", "24"),
    30720: (["dense", "120", "60", "30", "15"],   "1", "12"),
}

for label, ckpt in MODELS:
    d = f"{ROOT}/{label}"

    # 1. random block-mask PPL ladder at 8k / 16k / 30k, three corpora
    for elen, (ladder, bs, win) in LENGTHS.items():
        tag = "8k" if elen == 8192 else ("16k" if elen == 16384 else "30k")
        for ds, path in DATASETS.items():
            out = f"{d}/ppl/ppl_{tag}_random_{label}_{ds}.tsv"
            add(f"{label}__ppl_{tag}_random_{ds}", label, out, [
                PY, "-m", "eval.sparse_eval",
                "--checkpoints", ckpt,
                "--tokenizer-path", TOK,
                "--deploy-pattern", "random",
                "--deploy-sparsity", *ladder,
                "--eval-len", str(elen),
                "--batch-size", bs,
                "--pretokenized-dir", path,
                "--max-windows", win,
                "--mask-mode", "resampled",
                "--mask-pool-size", "128",
                "--tsv-output", out,
                "--force-sparse-layers", "all",
            ])

    # 2. structured selectors, 8k, three corpora (full set the harness supports)
    for sel in ("quest", "sink_local", "moba", "sliding", "h2o"):
        for ds, path in DATASETS.items():
            out = f"{d}/ppl/ppl_8k_{sel}_{label}_{ds}.tsv"
            add(f"{label}__ppl_8k_{sel}_{ds}", label, out, [
                PY, "eval/selector_eval.py",
                "--mode", "ppl",
                "--selector", sel,
                "--checkpoint", ckpt,
                "--tokenizer-path", TOK,
                "--label", label,
                "--top-k", "64", "16", "8",
                "--eval-len", "8192",
                "--block-size", "128",
                "--batch-size", "1",
                "--device", "cuda",
                "--dtype", "bf16",
                "--tsv-output", out,
                "--pretokenized-dir", path,
                "--max-windows", "48",
            ])

    # 3. dense-deploy reference point per corpus
    for ds, path in DATASETS.items():
        out = f"{d}/ppl/ppl_8k_dense_{label}_{ds}.tsv"
        add(f"{label}__ppl_8k_dense_{ds}", label, out, [
            PY, "eval/selector_eval.py",
            "--mode", "ppl", "--selector", "dense",
            "--checkpoint", ckpt, "--tokenizer-path", TOK,
            "--label", label,
            "--top-k", "64", "--eval-len", "8192", "--block-size", "128",
            "--batch-size", "1", "--device", "cuda", "--dtype", "bf16",
            "--tsv-output", out,
            "--pretokenized-dir", path, "--max-windows", "48",
        ])

    # 4. position-resolved PPL (dense deploy), three corpora
    for ds, path in DATASETS.items():
        out = f"{d}/position/position_8k_{label}_{ds}.tsv"
        add(f"{label}__position_8k_{ds}", label, out, [
            PY, "eval/selector_eval.py",
            "--mode", "position_ppl", "--selector", "dense",
            "--checkpoint", ckpt, "--tokenizer-path", TOK,
            "--label", label,
            "--top-k", "64", "--eval-len", "8192", "--block-size", "128",
            "--batch-size", "1", "--device", "cuda", "--dtype", "bf16",
            "--tsv-output", out,
            "--pretokenized-dir", path, "--max-windows", "12",
            "--position-bins", "8",
        ])

    # 5. RULER, random masks -- all three tasks
    for task in ("niah_multikey", "niah_multivalue", "vt"):
        out = f"{d}/ruler/ruler_{label}_random_{task}_8k.tsv"
        add(f"{label}__ruler_random_{task}_8k", label, out, [
            PY, "eval/ruler_eval.py",
            "--checkpoint", ckpt, "--label", label,
            "--tokenizer-path", TOK,
            "--task", task,
            "--deploy-sparsity", "32", "16", "8",
            "--depths", "0.1", "0.3", "0.5", "0.7", "0.9",
            "--n-per-depth", "50",
            "--eval-len", "8192", "--block-size", "128",
            "--mask-mode", "resampled", "--mask-pool-size", "128",
            "--mask-seed", "1234", "--example-seed", "42", "--sampling-seed", "42",
            "--batch-size", "4", "--device", "cuda", "--dtype", "bf16",
            "--tsv-output", out,
        ])

    # 6. passkey, random masks -- the 365M<->1.2B sign-flip cell
    out = f"{d}/passkey/passkey_8k_{label}.tsv"
    add(f"{label}__passkey_8k_random", label, out, [
        PY, "eval/passkey_eval.py",
        "--checkpoint", ckpt, "--label", label,
        "--tokenizer-path", TOK,
        "--deploy-sparsity", "dense", "31", "16", "8", "4",
        "--depths", "0.1", "0.3", "0.5", "0.7", "0.9",
        "--n-per-depth", "100",
        "--batch-size", "8", "--eval-len", "8192", "--block-size", "128",
        "--mask-mode", "resampled", "--device", "cuda",
        "--tsv-output", out,
    ])

assert not any("--compile" in j["command"] for j in jobs), "--compile kills the 3B model"

os.makedirs(ROOT, exist_ok=True)
path = f"{ROOT}/{os.environ.get('JOBFILE', 'jobs.json')}"
with open(path, "w") as f:
    json.dump({"campaign": CAMPAIGN, "jobs": jobs}, f, indent=2)
print("wrote", path)
print("models:", [m[0] for m in MODELS])
print("jobs:", len(jobs), f"({len(jobs)//max(len(MODELS),1)} per model)")
