#!/usr/bin/env python3
"""365M / 30k-ctx eval battery. Density-sharded jobs, shared claim-queue on
/mloscratch so multiple pods coordinate, resumable (skips jobs whose TSV exists).
Order: RULER -> passkey (the spine) -> PPL elasticity -> KV. Run one instance per
pod:  python3 eval/run_365m_30k_battery.py --gpus 0,1,2 --n 100
"""
import os, sys, time, glob, argparse, subprocess

ap = argparse.ArgumentParser()
ap.add_argument("--gpus", default="0,1,2")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--stale-min", type=int, default=90)
args = ap.parse_args()
GPUS = [int(x) for x in args.gpus.split(",") if x != ""]

CK = "/mloscratch/homes/navasard/sparse/checkpoints"
TOK = "/mloscratch/homes/navasard/qwen3_06b_base"
ROOT = "/mloscratch/homes/navasard/sparse/SparseAtt"
OUT = os.path.join(ROOT, "eval/results/L365M_30K")
LOGD = os.path.join(OUT, "logs")
CLAIMS = os.path.join(OUT, ".claims")
for d in (OUT, LOGD, CLAIMS):
    os.makedirs(d, exist_ok=True)

BASEENV = dict(os.environ, PYTHONUSERBASE="/mloscratch/homes/navasard/pylibs",
               HF_HOME="/mloscratch/homes/navasard/hf_cache",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
PY = "python3"
EVLEN = "30720"; BLK = "128"
DEPLOY = ["dense", "120", "60", "31", "16"]          # dense -> ~0.5 (train) -> sparser
DEPTHS = ["0.1", "0.3", "0.5", "0.7", "0.9"]
N = str(args.n)
DATA = {"pg19": "/mloscratch/homes/navasard/data/pg19_ood_windows",
        "arxiv": "/mloscratch/homes/navasard/data/arxiv_ood_windows"}   # 32k-proven (CTXEXT)
FINEWEB8K = "/mloscratch/homes/navasard/data/fineweb_val_seed42"        # for KV (4k/8k)
ARMS = ["resampled", "fixed_s1", "fixed_s2", "dense"]                    # resampled first

def log(m): print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)
def latest(arm):
    h = glob.glob("%s/l30k365m_%s/run_*/checkpoint-11700" % (CK, arm))
    return sorted(h)[-1] if h else None
CKPT = {a: latest(a) for a in ARMS}
for a, c in CKPT.items():
    log("ckpt %s -> %s" % (a, c if c else "MISSING!"))

jobs = []
def add(name, argv, out):
    jobs.append({"name": name, "argv": argv, "out": out,
                 "log": os.path.join(LOGD, name + ".log")})

# PHASE 1 — RULER (sharded by deploy density), the spine
for task in ["niah_multikey", "niah_multivalue", "vt"]:
    for arm in ARMS:
        for dep in DEPLOY:
            out = os.path.join(OUT, "ruler_%s_%s_d%s.tsv" % (task, arm, dep))
            add("RULER_%s_%s_d%s" % (task, arm, dep),
                [PY, "eval/ruler_eval.py", "--checkpoint", CKPT[arm], "--label", arm,
                 "--task", task, "--tokenizer-path", TOK, "--deploy-sparsity", dep,
                 "--depths", *DEPTHS, "--n-per-depth", N, "--batch-size", "2",
                 "--eval-len", EVLEN, "--block-size", BLK, "--mask-mode", "resampled",
                 "--device", "cuda", "--tsv-output", out], out)
# PHASE 2 — PASSKEY (sharded by deploy density)
for arm in ARMS:
    for dep in DEPLOY:
        out = os.path.join(OUT, "passkey_%s_d%s.tsv" % (arm, dep))
        add("PASSKEY_%s_d%s" % (arm, dep),
            [PY, "eval/passkey_eval.py", "--checkpoint", CKPT[arm], "--label", arm,
             "--tokenizer-path", TOK, "--deploy-sparsity", dep, "--depths", *DEPTHS,
             "--n-per-depth", N, "--batch-size", "2", "--eval-len", EVLEN,
             "--block-size", BLK, "--mask-mode", "resampled", "--device", "cuda",
             "--tsv-output", out], out)
# PHASE 3 — PPL elasticity sweep (E1/E2), pg19 + arxiv, both deploy masks
for arm in ARMS:
    for mm in ["resampled", "fixed"]:
        for dn, dp in DATA.items():
            out = os.path.join(OUT, "ppl_%s_%s_%s.tsv" % (arm, mm, dn))
            argv = [PY, "-m", "eval.sparse_eval", "--checkpoints", CKPT[arm],
                    "--tokenizer-path", TOK, "--deploy-sparsity", *DEPLOY,
                    "--eval-len", EVLEN, "--block-size", BLK, "--mask-mode", mm,
                    "--pretokenized-dir", dp, "--max-windows", "32", "--mask-seed",
                    "1234", "--batch-size", "1", "--tsv-output", out]
            if arm == "dense":
                argv += ["--force-sparse-layers", "all"]
            add("PPL_%s_%s_%s" % (arm, mm, dn), argv, out)
# PHASE 4 — KV compatibility (cheap contexts: H2O@4k, StreamingLLM@8k)
for arm in ARMS:
    o1 = os.path.join(OUT, "kv_h2o_%s.tsv" % arm)
    add("KVh2o_%s" % arm,
        [PY, "-m", "eval.sparse_eval", "--checkpoints", CKPT[arm], "--tokenizer-path",
         TOK, "--deploy-pattern", "h2o", "--deploy-sparsity", "2048", "1024", "512",
         "256", "--eval-len", "4096", "--block-size", BLK, "--force-sparse-layers",
         "all", "--pretokenized-dir", FINEWEB8K, "--max-windows", "32", "--batch-size",
         "1", "--tsv-output", o1], o1)
    o2 = os.path.join(OUT, "kv_stream_%s.tsv" % arm)
    add("KVstream_%s" % arm,
        [PY, "-m", "eval.sparse_eval", "--checkpoints", CKPT[arm], "--tokenizer-path",
         TOK, "--deploy-pattern", "streaming", "--deploy-sparsity", "31", "16", "8",
         "4", "--eval-len", "8192", "--block-size", BLK, "--force-sparse-layers", "all",
         "--pretokenized-dir", FINEWEB8K, "--max-windows", "32", "--tsv-output", o2], o2)

BYNAME = {j["name"]: j for j in jobs}

def clear_stale(minutes):
    now = time.time()
    for cdir in glob.glob(os.path.join(CLAIMS, "*")):
        nm = os.path.basename(cdir)
        j = BYNAME.get(nm)
        if j and os.path.exists(j["out"]):
            continue                         # done; harmless claim
        try:
            if now - os.path.getmtime(cdir) > minutes * 60:
                os.rmdir(cdir); log("cleared stale claim %s" % nm)
        except OSError:
            pass

def claim_next():
    for job in jobs:
        if os.path.exists(job["out"]):
            continue                          # done
        cdir = os.path.join(CLAIMS, job["name"])
        try:
            os.mkdir(cdir)                     # atomic claim
        except FileExistsError:
            continue                          # claimed by another worker
        return job
    return None

clear_stale(args.stale_min)
ndone = sum(1 for j in jobs if os.path.exists(j["out"]))
log("total jobs=%d  already-done=%d  gpus=%s  n=%s" % (len(jobs), ndone, GPUS, N))

running = {}   # gpu -> (name, proc, logfile, job)
while True:
    for g in list(running):
        nm, p, lf, job = running[g]
        if p.poll() is not None:
            lf.close()
            ok = os.path.exists(job["out"])
            log("DONE  gpu%d %s rc=%d %s" % (g, nm, p.returncode, "ok" if ok else "NO-TSV"))
            del running[g]
    for g in [x for x in GPUS if x not in running]:
        job = claim_next()
        if job is None:
            break
        env = dict(BASEENV, CUDA_VISIBLE_DEVICES=str(g))
        lf = open(job["log"], "w")
        p = subprocess.Popen(job["argv"], env=env, stdout=lf,
                             stderr=subprocess.STDOUT, cwd=ROOT)
        running[g] = (job["name"], p, lf, job)
        rem = sum(1 for j in jobs if not os.path.exists(j["out"]))
        log("START gpu%d %s  (~%d remaining)" % (g, job["name"], rem))
    if not running:
        break
    time.sleep(4)
log("=== THIS WORKER DONE (no claimable jobs left) ===")
