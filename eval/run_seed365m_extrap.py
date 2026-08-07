#!/usr/bin/env python3
"""Eval-only extrapolation-ratio sweep on the seeded 365M ladder.

No training. Reuses the same 15 checkpoints (5 seeds x 3 arms) already used by
SEED365M_8K (1.0x) and SEED365M_16K (2.0x), and adds 1.5x (12k) and 3.0x (24k)
so the crossover can be traced as a dose-response in extrapolation ratio rather
than inferred from two points.

Evaluated-token count is held ~constant across lengths (windows x len ~ 393k),
matching the existing campaigns, so cells stay comparable.
"""
import os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
PY = "/mloscratch/homes/navasard/conda/bin/python3.13"
TOK = "/mloscratch/homes/navasard/qwen3_06b_base"
DATA = Path("/mloscratch/homes/navasard/data")
CKPT = BASE / "checkpoints"
OUT = REPO / "eval/results/SEED365M_EXTRAP_20260807"
LOGS = OUT / "logs"

CORPORA = {
    "arxiv": DATA / "arxiv_ood_windows",
    "fineweb": DATA / "fineweb_val_seed42",
    "pg19": DATA / "pg19_ood_windows",
}
SEEDS = [42, 43, 44, 45, 46]
ARM_DIRS = {
    "dense": {42: "l8k365m_dense", 43: "l8k365m_dense_seed43",
              44: "l8k365m_dense_seed44", 45: "l8k365m_dense_seed45",
              46: "l8k365m_dense_seed46"},
    "mixed": {s: f"l8k365m_mixed_seed{s}" for s in SEEDS},
    "m2d20": {s: f"l8k365m_mixed_to_dense_20pct_seed{s}" for s in SEEDS},
}

# eval_len -> (tag, ladder, max_windows). Ladder halves from full-block count,
# mirroring the 8k grid (64,31,16,8,4) and 16k grid (128,64,32,16,8).
BLOCK_SIZE = 128
SPANS = {
    12288: ("12k", ["96", "48", "24", "12", "6"], "32"),
    24576: ("24k", ["192", "96", "48", "24", "12"], "16"),
}


def resolve(dirname):
    root = CKPT / dirname
    cands = sorted(root.glob("run_*/checkpoint-*"),
                   key=lambda p: int(p.name.split("-")[1]))
    return str(cands[-1]) if cands else None


def build_jobs():
    jobs, missing = [], []
    for eval_len, (tag, ladder, wins) in SPANS.items():
        for arm, seedmap in ARM_DIRS.items():
            for seed in SEEDS:
                ckpt = resolve(seedmap[seed])
                if ckpt is None:
                    missing.append(seedmap[seed]); continue
                label = f"365m_{arm}_seed{seed}"
                for ds, path in CORPORA.items():
                    tsv = OUT / arm / "ppl" / f"ppl_{tag}_topk_{label}_{ds}.tsv"
                    jobs.append({
                        "name": f"{tag}__{label}__{ds}",
                        "tsv": str(tsv),
                        "cmd": [
                            PY, "eval/moba_eval.py", "--mode", "ppl",
                            "--checkpoint", ckpt, "--tokenizer-path", TOK,
                            "--label", label, "--top-k", *ladder,
                            "--eval-len", str(eval_len), "--block-size", str(BLOCK_SIZE),
                            "--batch-size", "1", "--pretokenized-dir", str(path),
                            "--max-windows", wins, "--tsv-output", str(tsv),
                        ],
                    })
    if missing:
        print(f"[warn] unresolved: {sorted(set(missing))}", flush=True)
    return jobs


def done(tsv):
    p = Path(tsv)
    return p.exists() and len([l for l in p.read_text().splitlines() if l.strip()]) >= 6


def main():
    ngpu = int(os.environ.get("NGPU", "4"))
    LOGS.mkdir(parents=True, exist_ok=True)
    jobs = [j for j in build_jobs() if not done(j["tsv"])]
    print(f"[dispatch] {len(jobs)} jobs pending on {ngpu} GPUs", flush=True)
    if not jobs:
        print("[done] nothing to do"); return 0

    counter = {"i": 0, "ok": 0, "fail": 0}

    def run(idx_job):
        idx, job = idx_job
        gpu = idx % ngpu
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        Path(job["tsv"]).parent.mkdir(parents=True, exist_ok=True)
        log = LOGS / (job["name"] + ".log")
        t0 = time.time()
        with open(log, "w") as fh:
            rc = subprocess.call(job["cmd"], cwd=str(REPO), env=env,
                                 stdout=fh, stderr=subprocess.STDOUT)
        counter["i"] += 1
        ok = rc == 0 and done(job["tsv"])
        counter["ok" if ok else "fail"] += 1
        print(f"[{counter['i']}/{len(jobs)}] {'OK ' if ok else 'FAIL'} "
              f"{job['name']} ({time.time()-t0:.0f}s)", flush=True)
        return ok

    with ThreadPoolExecutor(max_workers=ngpu) as ex:
        list(ex.map(run, enumerate(jobs)))
    print(f"[done] ok={counter['ok']} fail={counter['fail']}", flush=True)
    return 0 if counter["fail"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
