#!/usr/bin/env python3
"""Matched MoBA PPL grid for the completed RoPE-control seed 46 checkpoint."""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path


BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
PYTHON = "/mloscratch/homes/navasard/conda/bin/python3.13"
TOKENIZER = "/mloscratch/homes/navasard/qwen3_06b_base"
CHECKPOINT = BASE / "checkpoints/l8k365m_dense_ropectl_a1p0_seed46/run_20260819_153735/checkpoint-44000"
OUT = REPO / "eval/results/MATCHED365M_ROPECTL_A1P0_SEED46_20260820"
CORPORA = {
    "arxiv": BASE.parent / "data/arxiv_ood_windows",
    "fineweb": BASE.parent / "data/fineweb_val_seed42",
    "pg19": BASE.parent / "data/pg19_ood_windows",
}
SPANS = {
    8192: ((64, 31, 16, 8, 4), 48),
    12288: ((96, 48, 24, 12, 6), 32),
    16384: ((128, 64, 32, 16, 8), 24),
    24576: ((192, 96, 48, 24, 12), 16),
}


def complete(path: Path, rows: int) -> bool:
    return path.is_file() and len([line for line in path.read_text().splitlines() if line.strip()]) == rows + 1


def main() -> None:
    required = ("model.pt", "training_state.pt", "config.json")
    if not all((CHECKPOINT / name).is_file() and (CHECKPOINT / name).stat().st_size for name in required):
        raise SystemExit(f"Incomplete checkpoint: {CHECKPOINT}")
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for length, (ladder, windows) in SPANS.items():
        for corpus, data in CORPORA.items():
            tsv = OUT / "rope_a1p0" / "ppl" / f"ppl_{length}_topk_365m_rope_a1p0_seed46_{corpus}.tsv"
            jobs.append((f"{length}_rope_seed46_{corpus}", tsv, length, ladder, windows, data))
    (OUT / "manifest.json").write_text(json.dumps({"checkpoint": str(CHECKPOINT), "jobs": len(jobs)}, indent=2) + "\n")
    env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONUSERBASE="/mloscratch/homes/navasard/pylibs", HF_HOME="/mloscratch/homes/navasard/hf_cache", TOKENIZERS_PARALLELISM="false")
    failures = []
    for index, (name, tsv, length, ladder, windows, data) in enumerate(jobs, 1):
        if complete(tsv, len(ladder)):
            print(f"[skip] {name}", flush=True)
            continue
        tsv.parent.mkdir(parents=True, exist_ok=True)
        command = [PYTHON, "eval/moba_eval.py", "--mode", "ppl", "--checkpoint", str(CHECKPOINT), "--tokenizer-path", TOKENIZER, "--label", "365m_rope_a1p0_seed46", "--top-k", *map(str, ladder), "--eval-len", str(length), "--block-size", "128", "--batch-size", "1", "--pretokenized-dir", str(data), "--max-windows", str(windows), "--tsv-output", str(tsv)]
        started = time.time()
        print(f"[start] {name} ({index}/{len(jobs)})", flush=True)
        with tsv.with_suffix(".log").open("w") as handle:
            result = subprocess.run(command, cwd=REPO, env=env, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode == 0 and complete(tsv, len(ladder)):
            print(f"[done] {name} ({(time.time()-started)/60:.1f}m)", flush=True)
        else:
            failures.append(name)
            print(f"[FAIL] {name}", flush=True)
            break
    done = sum(complete(tsv, len(ladder)) for _, tsv, _, ladder, _, _ in jobs)
    (OUT / "summary.json").write_text(json.dumps({"completed": done, "total": len(jobs), "failures": failures}, indent=2) + "\n")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
