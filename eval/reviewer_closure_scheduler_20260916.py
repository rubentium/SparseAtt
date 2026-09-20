#!/usr/bin/env python3
"""Resumable priority queue for the 2026-09-16 reviewer closure suite.

Run the same script in each GPU pod with a role (h100, a10080, or a10040).
Atomic claim files make the shared queue safe across pods.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
PY = "/mloscratch/homes/navasard/conda/bin/python3.13"
TOK = "/mloscratch/homes/navasard/qwen3_06b_base"
ROOT = REPO / "eval/results/REVIEWER_CLOSURES_20260916"
LOGS, CLAIMS = ROOT / "logs", ROOT / ".claims"
for p in (ROOT, LOGS, CLAIMS):
    p.mkdir(parents=True, exist_ok=True)

DEPTHS = ("0.1", "0.3", "0.5", "0.7", "0.9")
TASKS = ("passkey", "niah_multikey", "niah_multivalue", "vt")

MODELS: dict[str, tuple[str, Path, str]] = {}
for seed in range(42, 48):
    dense_run = {43: "run_20260722_221755", 44: "run_20260722_223953",
                 45: "run_20260722_221755", 46: "run_20260722_223953"}.get(seed)
    d = BASE / ("checkpoints/l8k365m_dense/run_20260707_034553/checkpoint-44000"
                if seed == 42 else f"checkpoints/l8k365m_dense_seed{seed}/{dense_run}/checkpoint-44000")
    mixed_run = {43: "run_20260719_234149", 44: "run_20260722_221755",
                 45: "run_20260722_223953", 46: "run_20260722_223953"}.get(seed)
    m = BASE / ("checkpoints/l8k365m_mixed_seed42/run_20260719_234149/checkpoint-44000"
                if seed == 42 else f"checkpoints/l8k365m_mixed_seed{seed}/{mixed_run}/checkpoint-44000")
    # Seeds 47 use the later repaired run names.
    if seed == 47:
        d = BASE / "checkpoints/l8k365m_dense_seed47/run_20260820_031247/checkpoint-44000"
        m = BASE / "checkpoints/l8k365m_mixed_seed47/run_20260820_031812/checkpoint-44000"
    MODELS[f"365m_dense_s{seed}"] = ("365m", d, "dense")
    MODELS[f"365m_mixed_s{seed}"] = ("365m", m, "mixed")

for seed in (70, 71, 72):
    if seed == 70:
        d = BASE / "checkpoints/l8k1p2b_dense_seed70/run_20260823_043810/checkpoint-50462"
        m = BASE / "checkpoints/l8k1p2b_mixed_seed70_repaired/run_20260909_054557/checkpoint-50462"
    elif seed == 71:
        d = BASE / "checkpoints/l8k1p2b_dense_seed71/run_20260823_140253/checkpoint-50462"
        m = BASE / "checkpoints/l8k1p2b_mixed_seed71/run_20260826_175205/checkpoint-50462"
    else:
        d = BASE / "checkpoints/l8k1p2b_dense_seed72_repaired/run_20260906_repair_from9250/checkpoint-50462"
        m = BASE / "checkpoints/l8k1p2b_mixed_seed72/run_20260827_071551/checkpoint-50462"
    MODELS[f"1p2b_dense_s{seed}"] = ("1p2b", d, "dense")
    MODELS[f"1p2b_mixed_s{seed}"] = ("1p2b", m, "mixed")

MODELS["3b_dense_s42"] = ("3b", BASE / "checkpoints/l8k3b_dense_60b/run_20260720_074219/checkpoint-100000", "dense")
MODELS["3b_mixed_s42"] = ("3b", BASE / "checkpoints/l8k3b_mixed_60b/run_20260722_084223/checkpoint-100000", "mixed")


def tau_logn(length: int) -> float:
    # Su/Yao log_n multiplies logits by log_{L_train}(L_eval); our evaluator
    # takes tau with logits divided by tau, hence tau=log(L_train)/log(L_eval).
    import math
    return math.log(8192.0) / math.log(float(length))


def sparse_values(length: int) -> tuple[list[int], list[int]]:
    blocks = length // 128
    top = [max(1, round(blocks * f)) for f in (0.5, 0.25, 0.125, 0.0625)]
    return top, top


def write_manifest(tasks: list[dict]) -> None:
    p = ROOT / "manifest.json"
    if not p.exists():
        p.write_text(json.dumps({
            "suite": ROOT.name,
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "assumptions": {
                "data_free_yarn_tau": {"16384": 0.87, "24576": 0.81, "30720": 0.78},
                "data_free_logn_tau": {str(L): tau_logn(L) for L in (16384,24576,30720)},
                "selected_tau": 0.85,
                "note": "YaRN/log-n are inference-only attention-temperature baselines here; positional YaRN/NTK is not implemented and is listed separately.",
            },
            "tasks": tasks,
        }, indent=2) + "\n")


def task(priority: int, name: str, kind: str, model: str, length: int,
         cmd: list[str], out: Path, need: int, role: str = "any") -> dict:
    return {"priority": priority, "name": name, "kind": kind, "model": model,
            "length": length, "command": cmd, "output": str(out),
            "need": need, "role": role}


def build_tasks() -> list[dict]:
    jobs: list[dict] = []
    # P0: data-free attention-temperature baselines on one matched pair per tier.
    reps = ("365m_dense_s42", "365m_mixed_s42", "1p2b_dense_s71",
            "1p2b_mixed_s71", "3b_dense_s42", "3b_mixed_s42")
    yarn = {16384: .87, 24576: .81, 30720: .78}
    rules = [("yarn", yarn), ("logn", {L: tau_logn(L) for L in yarn})]
    for label in reps:
        _, ck, _ = MODELS[label]
        for L in (16384, 24576, 30720):
            for rule, vals in rules:
                tau = vals[L]
                out = ROOT / "p0_datafree_temperature" / label / f"L{L}_{rule}.tsv"
                cmd = [PY, "eval/position_window_temperature_eval_20260915.py",
                       "--checkpoint", str(ck), "--label", f"{label}_{rule}",
                       "--tau", str(tau), "--eval-len", str(L),
                       "--heldout-windows", "2", "--bins", "8",
                       "--window-output", str(out),
                       "--position-output", str(out.with_name(out.stem + "_position.tsv"))]
                jobs.append(task(0, f"p0_{label}_L{L}_{rule}", "ppl_temperature", label, L, cmd, out, 6,
                                 "h100_or_a10080" if MODELS[label][0] == "3b" or L >= 24576 else "any"))

    # P1 was an exploratory full cross-product and is intentionally disabled.
    # The bounded reviewer closure does not launch this 432-cell expansion.
    models = []
    for label in models:
        size, ck, _ = MODELS[label]
        for L in (16384, 24576, 30720):
            topks, randoms = sparse_values(L)
            for deploy, vals in (("topk", topks), ("random", randoms)):
                for tname in TASKS:
                    out = ROOT / "p1_calibrated_sparse" / label / f"L{L}_{deploy}_{tname}.tsv"
                    common = ["--checkpoint", str(ck), "--label", f"{label}_{deploy}_tau085",
                              "--tokenizer-path", TOK, "--depths", *DEPTHS,
                              "--n-per-depth", "100", "--eval-len", str(L),
                              "--block-size", "128", "--attention-temperature", "0.85",
                              "--batch-size", "1", "--device", "cuda", "--dtype", "bf16",
                              "--tsv-output", str(out)]
                    if deploy == "topk" and tname != "passkey":
                        cmd = [PY, "eval/moba_eval.py", "--mode", "ruler", "--checkpoint", str(ck),
                               "--tokenizer-path", TOK, "--label", f"{label}_topk_tau085",
                               "--top-k", *map(str, vals), "--eval-len", str(L), "--block-size", "128",
                               "--task", tname, "--depths", *DEPTHS, "--n-per-depth", "100",
                               "--attention-temperature", "0.85", "--batch-size", "1", "--device", "cuda",
                               "--dtype", "bf16", "--tsv-output", str(out)]
                    elif deploy == "topk":
                        cmd = [PY, "eval/passkey_temperature_eval_20260906.py", "--checkpoint", str(ck),
                               "--label", f"{label}_topk_tau085", "--tokenizer-path", TOK,
                               "--deploy-sparsity", *map(str, vals), "--deploy-mode", "topk",
                               "--depths", *DEPTHS, "--n-per-depth", "100", "--eval-len", str(L),
                               "--block-size", "128", "--attention-temperature", "0.85",
                               "--batch-size", "1", "--device", "cuda", "--dtype", "bf16",
                               "--tsv-output", str(out)]
                    else:
                        script = "eval/passkey_temperature_eval_20260906.py" if tname == "passkey" else "eval/ruler_eval.py"
                        cmd = [PY, script, *common, "--deploy-sparsity", *map(str, vals),
                               "--mask-mode", "resampled", "--mask-pool-size", "128",
                               "--mask-seed", "1234", "--example-seed", "0", "--sampling-seed", "0"]
                        if tname != "passkey":
                            cmd += ["--task", tname]
                    role = "h100_or_a10080" if size == "1p2b" and L >= 24576 else "any"
                    jobs.append(task(1, f"p1_{label}_L{L}_{deploy}_{tname}", "calibrated_sparse", label, L, cmd, out, 20, role))

    # P2: six-seed 365M low-temperature extension below 0.90.
    for label in [x for x in MODELS if x.startswith("365m_")]:
        _, ck, _ = MODELS[label]
        for L in (16384, 24576, 30720):
            for tau in (0.75, 0.80, 0.85):
                out = ROOT / "p2_365m_low_tau" / label / f"L{L}_tau{tau:.2f}.tsv"
                cmd = [PY, "eval/position_window_temperature_eval_20260915.py",
                       "--checkpoint", str(ck), "--label", f"{label}_tau{tau:.2f}",
                       "--tau", str(tau), "--eval-len", str(L), "--heldout-windows", "2",
                       "--bins", "8", "--window-output", str(out),
                       "--position-output", str(out.with_name(out.stem + "_position.tsv"))]
                # six held-out data rows: two windows each for FineWeb, PG-19,
                # and arXiv, plus one header row.
                jobs.append(task(2, f"p2_{label}_L{L}_tau{tau:.2f}", "365m_low_tau", label, L, cmd, out, 6))

    # P3: locked 16k needle at selected tau and .75/.80, dense deployments only.
    models = [x for x in MODELS if x in {
        "1p2b_dense_s70", "1p2b_dense_s71", "1p2b_dense_s72", "3b_dense_s42"
    }]
    for label in models:
        size, ck, _ = MODELS[label]
        for tname in ("passkey", "niah_multikey"):
            out = ROOT / "p3_locked_needle" / label / f"L16384_{tname}_tau085.tsv"
            common = ["--checkpoint", str(ck), "--label", f"{label}_dense_tau085",
                      "--tokenizer-path", TOK, "--deploy-sparsity", "dense",
                      "--depths", *DEPTHS, "--n-per-depth", "100", "--eval-len", "16384",
                      "--block-size", "128", "--attention-temperature", "0.85",
                      "--batch-size", "1", "--device", "cuda", "--dtype", "bf16",
                      "--tsv-output", str(out)]
            script = "eval/passkey_temperature_eval_20260906.py" if tname == "passkey" else "eval/ruler_eval.py"
            cmd = [PY, script, *common]
            if tname != "passkey": cmd += ["--task", tname]
            # five depth rows plus header for the locked-needle evaluators.
            jobs.append(task(3, f"p3_{label}_L16384_{tname}_tau085", "locked_needle", label, 16384, cmd, out, 5))
            for tau in (0.75, 0.80):
                out = ROOT / "p3_locked_needle" / label / f"L16384_{tname}_tau{tau:.2f}.tsv"
                cmd = [PY, script, "--checkpoint", str(ck), "--label", f"{label}_dense_tau{tau:.2f}",
                       "--tokenizer-path", TOK, "--deploy-sparsity", "dense",
                       "--depths", *DEPTHS, "--n-per-depth", "100", "--eval-len", "16384",
                       "--block-size", "128", "--attention-temperature", str(tau),
                       "--batch-size", "1", "--device", "cuda", "--dtype", "bf16",
                       "--tsv-output", str(out)]
                if tname != "passkey": cmd += ["--task", tname]
                jobs.append(task(3, f"p3_{label}_L16384_{tname}_tau{tau:.2f}", "locked_needle_tau_grid", label, 16384, cmd, out, 5))

    # P4 is intentionally not launched: positional NTK/YaRN code is absent,
    # and substituting the scalar temperature baseline would not be valid.
    (ROOT / "P4_NTK_YARN_PENDING.md").write_text(
        "# P4 pending\n\nThe repository has no NTK/dynamic-YaRN positional implementation. "
        "Do not relabel scalar attention-temperature runs as this baseline. "
        "Implement and smoke-test the positional transform before scheduling.\n"
    )
    return jobs


def valid(job: dict) -> bool:
    p = Path(job["output"])
    if not p.exists() or p.stat().st_size == 0:
        return False
    try:
        return sum(1 for line in p.open() if line.strip()) >= job["need"] + 1
    except OSError:
        return False


def eligible(job: dict, role: str) -> bool:
    if job["role"] == "any":
        return True
    return role in ("h100", "a10080")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--role", choices=("h100", "a10080", "a10040"), required=True)
    ap.add_argument("--max-retries", type=int, default=2)
    args = ap.parse_args()
    jobs = build_tasks()
    write_manifest(jobs)
    jobs.sort(key=lambda j: (j["priority"], j["name"]))
    gpus = [x.strip() for x in args.gpus.split(",") if x.strip()]
    env0 = dict(os.environ, PYTHONPATH=str(REPO), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    running: dict[str, tuple[dict, subprocess.Popen, object]] = {}
    attempts: dict[str, int] = {}
    print(f"ROLE={args.role} GPUS={gpus} TASKS={len(jobs)} ELIGIBLE={sum(eligible(j,args.role) for j in jobs)}", flush=True)
    while True:
        for gpu, (job, proc, handle) in list(running.items()):
            if proc.poll() is None:
                continue
            handle.close()
            ok = proc.returncode == 0 and valid(job)
            print("DONE", args.role, gpu, job["name"], proc.returncode, ok, flush=True)
            (CLAIMS / job["name"]).unlink(missing_ok=True)
            attempts[job["name"]] = attempts.get(job["name"], 0) + (0 if ok else 1)
            del running[gpu]
        for gpu in gpus:
            if gpu in running:
                continue
            job = next((j for j in jobs if eligible(j, args.role) and not valid(j)
                        and attempts.get(j["name"], 0) < args.max_retries
                        and not (CLAIMS / j["name"]).exists()), None)
            if job is None:
                continue
            if not Path(job["command"][job["command"].index("--checkpoint") + 1]).exists():
                print("SKIP missing checkpoint", job["name"], flush=True)
                attempts[job["name"]] = args.max_retries
                continue
            try:
                (CLAIMS / job["name"]).touch(exist_ok=False)
            except FileExistsError:
                continue
            log = (LOGS / f"{job['name']}.log").open("a")
            proc = subprocess.Popen(job["command"], cwd=REPO,
                                    env=dict(env0, CUDA_VISIBLE_DEVICES=gpu),
                                    stdout=log, stderr=subprocess.STDOUT)
            running[gpu] = (job, proc, log)
            print("START", args.role, gpu, job["name"], flush=True)
        unfinished = [j for j in jobs if eligible(j,args.role) and not valid(j)]
        if not running and not any(attempts.get(j["name"], 0) < args.max_retries
                                   and not (CLAIMS / j["name"]).exists() for j in unfinished):
            break
        time.sleep(5)
    print("COMPLETE", args.role, sum(valid(j) for j in jobs if eligible(j,args.role)),
          "/", sum(eligible(j,args.role) for j in jobs), flush=True)


if __name__ == "__main__":
    main()
