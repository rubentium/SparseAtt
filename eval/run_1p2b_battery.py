#!/usr/bin/env python3
"""1.2B eval battery (8k arms + 30k trio) — autonomous 4-GPU dispatcher.

Adapted from run_365m_{8k,30k}_battery.py. Features:
  - claim-queue (atomic mkdir) + TSV-skip  -> resumable, multi-worker safe
  - GPU mem-gating: only launches on a GPU that nvidia-smi shows is idle
    (<3 GB used), so it coexists with other jobs already running on the pod.
  - covers PASSKEY, PPL elasticity (E1 in-dist + E2 OOD), RULER, KV (E4/H2O+stream)
Run: python3 eval/run_1p2b_battery.py --gpus 0,1,2,3 --n 100
"""
import os, sys, time, glob, argparse, subprocess

ap = argparse.ArgumentParser()
ap.add_argument("--gpus", default="0,1,2,3")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--stale-min", type=int, default=120)
ap.add_argument("--mem-free-mib", type=int, default=3000)
args = ap.parse_args()
GPUS = [int(x) for x in args.gpus.split(",") if x != ""]

CK = "/mloscratch/homes/navasard/sparse/checkpoints"
TOK = "/mloscratch/homes/navasard/qwen3_06b_base"
ROOT = "/mloscratch/homes/navasard/sparse/SparseAtt"
OUT = os.path.join(ROOT, "eval/results/L1_2B_BATTERY")
LOGD = os.path.join(OUT, "logs"); CLAIMS = os.path.join(OUT, ".claims")
for d in (OUT, LOGD, CLAIMS): os.makedirs(d, exist_ok=True)

BASEENV = dict(os.environ, PYTHONUSERBASE="/mloscratch/homes/navasard/pylibs",
               HF_HOME="/mloscratch/homes/navasard/hf_cache",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
PY = "python3"; N = str(args.n)
DEPTHS = ["0.1", "0.3", "0.5", "0.7", "0.9"]

# checkpoint mapping (final/matched steps, verified)
ARMS8 = {"dense": f"{CK}/run_20260523_215035/checkpoint-46000",
         "fixed50": f"{CK}/run_20260618_175928/checkpoint-46000",
         "resampled50": f"{CK}/run_20260527_053212/checkpoint-46000",
         "resampled65": f"{CK}/run_20260609_063834/checkpoint-46000"}
ARMS30 = {"dense": f"{CK}/l30k1_2b_dense/run_20260708_065119/checkpoint-37465",
          "fixed": f"{CK}/l30k1_2b_fixed/run_20260709_000503/checkpoint-37465",
          "resampled": f"{CK}/l30k1_2b_resampled/run_20260708_112209/checkpoint-37465"}
DATA = {"fineweb": "/mloscratch/homes/navasard/data/fineweb_val_seed42",
        "pg19": "/mloscratch/homes/navasard/data/pg19_ood_windows",
        "arxiv": "/mloscratch/homes/navasard/data/arxiv_ood_windows"}
DEP8 = ["dense", "31", "16", "8", "4"]
DEP30 = ["dense", "120", "60", "31", "16"]

def log(m): print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)
jobs = []
def add(name, argv, out): jobs.append({"name": name, "argv": argv, "out": out,
                                       "log": os.path.join(LOGD, name + ".log")})

def build(tag, arms, evlen, deploy, data, pk_bs, ppl_bs, ruler_bs):
    # PASSKEY (spine): resampled deploy mask; dense arm forced sparse for the grid
    for arm, ck in arms.items():
        out = os.path.join(OUT, "passkey_%s_%s.tsv" % (tag, arm))
        fs = ["--force-sparse-layers", "all"] if arm.startswith("dense") else []
        add("passkey_%s_%s" % (tag, arm),
            [PY, "eval/passkey_eval.py", "--checkpoint", ck, "--label", "%s_%s" % (tag, arm),
             "--tokenizer-path", TOK, "--deploy-sparsity", *deploy, "--depths", *DEPTHS,
             "--n-per-depth", N, "--batch-size", pk_bs, "--eval-len", evlen, "--block-size", "128",
             "--mask-mode", "resampled", "--device", "cuda", "--tsv-output", out] + fs, out)
    # PPL elasticity (E1 in-dist + E2 OOD), both deploy masks
    for arm, ck in arms.items():
        for mm in ["resampled", "fixed"]:
            for dn, dp in data.items():
                out = os.path.join(OUT, "ppl_%s_%s_%s_%s.tsv" % (tag, arm, mm, dn))
                argv = [PY, "-m", "eval.sparse_eval", "--checkpoints", ck, "--tokenizer-path", TOK,
                        "--deploy-sparsity", *deploy, "--eval-len", evlen, "--block-size", "128",
                        "--mask-mode", mm, "--pretokenized-dir", dp, "--max-windows", "48",
                        "--mask-seed", "1234", "--batch-size", ppl_bs, "--tsv-output", out]
                if arm.startswith("dense"): argv += ["--force-sparse-layers", "all"]
                add("ppl_%s_%s_%s_%s" % (tag, arm, mm, dn), argv, out)
    # RULER (long-context tasks)
    for task in ["niah_multikey", "niah_multivalue", "vt"]:
        for arm, ck in arms.items():
            out = os.path.join(OUT, "ruler_%s_%s_%s.tsv" % (tag, task, arm))
            fs = ["--force-sparse-layers", "all"] if arm.startswith("dense") else []
            add("ruler_%s_%s_%s" % (tag, task, arm),
                [PY, "eval/ruler_eval.py", "--checkpoint", ck, "--label", "%s_%s" % (tag, arm),
                 "--task", task, "--tokenizer-path", TOK, "--deploy-sparsity", *deploy,
                 "--depths", *DEPTHS, "--n-per-depth", N, "--batch-size", ruler_bs, "--eval-len", evlen,
                 "--block-size", "128", "--mask-mode", "resampled", "--device", "cuda",
                 "--tsv-output", out] + fs, out)
    # KV baselines (E4): H2O @4k + StreamingLLM @8k (cheap contexts, training-free)
    for arm, ck in arms.items():
        o1 = os.path.join(OUT, "kv_h2o_%s_%s.tsv" % (tag, arm))
        add("kv_h2o_%s_%s" % (tag, arm),
            [PY, "-m", "eval.sparse_eval", "--checkpoints", ck, "--tokenizer-path", TOK,
             "--deploy-pattern", "h2o", "--deploy-sparsity", "2048", "1024", "512", "256",
             "--eval-len", "4096", "--block-size", "128", "--force-sparse-layers", "all",
             "--pretokenized-dir", DATA["fineweb"], "--max-windows", "32", "--batch-size", "1",
             "--tsv-output", o1], o1)
        o2 = os.path.join(OUT, "kv_stream_%s_%s.tsv" % (tag, arm))
        add("kv_stream_%s_%s" % (tag, arm),
            [PY, "-m", "eval.sparse_eval", "--checkpoints", ck, "--tokenizer-path", TOK,
             "--deploy-pattern", "streaming", "--deploy-sparsity", "31", "16", "8", "4",
             "--eval-len", "8192", "--block-size", "128", "--force-sparse-layers", "all",
             "--pretokenized-dir", DATA["fineweb"], "--max-windows", "32", "--tsv-output", o2], o2)

build("8k", ARMS8, "8192", DEP8, DATA, pk_bs="8", ppl_bs="4", ruler_bs="8")
build("30k", ARMS30, "30720", DEP30, {"pg19": DATA["pg19"], "arxiv": DATA["arxiv"]},
      pk_bs="2", ppl_bs="1", ruler_bs="2")

BYNAME = {j["name"]: j for j in jobs}

def gpu_free(g):
    try:
        u = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used",
             "--format=csv,noheader,nounits", "-i", str(g)], text=True).strip()
        return int(u) < args.mem_free_mib
    except Exception:
        return False

def clear_stale(minutes):
    now = time.time()
    for cdir in glob.glob(os.path.join(CLAIMS, "*")):
        j = BYNAME.get(os.path.basename(cdir))
        if j and os.path.exists(j["out"]): continue
        try:
            if now - os.path.getmtime(cdir) > minutes * 60: os.rmdir(cdir)
        except OSError: pass

MAXTRY = 3
attempts = {}
def actionable():
    return [j for j in jobs if not os.path.exists(j["out"]) and attempts.get(j["name"], 0) < MAXTRY]
def claim_next():
    for job in actionable():
        try: os.mkdir(os.path.join(CLAIMS, job["name"]))
        except FileExistsError: continue
        return job
    return None

clear_stale(args.stale_min)
ndone = sum(1 for j in jobs if os.path.exists(j["out"]))
log("total jobs=%d already-done=%d gpus=%s n=%s" % (len(jobs), ndone, GPUS, N))
running = {}
while True:
    # reap finished
    for g in list(running):
        nm, p, lf, job = running[g]
        if p.poll() is not None:
            lf.close()
            ok = os.path.exists(job["out"])
            log("DONE gpu%d %s rc=%d %s" % (g, nm, p.returncode, "ok" if ok else "NO-TSV"))
            if not ok:  # failed -> release claim so it can be retried (up to MAXTRY)
                try: os.rmdir(os.path.join(CLAIMS, nm))
                except OSError: pass
            del running[g]
    # assign to idle+free GPUs
    for g in [x for x in GPUS if x not in running]:
        if not gpu_free(g): continue          # externally busy -> wait for it
        job = claim_next()
        if job is None: break
        attempts[job["name"]] = attempts.get(job["name"], 0) + 1
        env = dict(BASEENV, CUDA_VISIBLE_DEVICES=str(g)); lf = open(job["log"], "w")
        p = subprocess.Popen(job["argv"], env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT)
        running[g] = (job["name"], p, lf, job)
        log("START gpu%d %s try%d (~%d remaining)" % (g, job["name"], attempts[job["name"]], len(actionable())))
    # terminate when nothing left to do and nothing running
    if not running and not actionable():
        break
    time.sleep(5)
nfail = [j["name"] for j in jobs if not os.path.exists(j["out"])]
log("=== 1.2B BATTERY DONE. done=%d/%d failed_or_skipped=%s ===" % (len(jobs)-len(nfail), len(jobs), nfail))
