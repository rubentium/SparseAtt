import os, subprocess, time, glob
from collections import deque

CK="/mloscratch/homes/navasard/sparse/checkpoints"
TOK="/mloscratch/homes/navasard/qwen3_06b_base"
ROOT="/mloscratch/homes/navasard/sparse/SparseAtt"
OUT=os.path.join(ROOT,"eval/results/L365M_8K")
os.makedirs(OUT, exist_ok=True)
GPUS=[1,2,3]
BASEENV=dict(os.environ, PYTHONUSERBASE="/mloscratch/homes/navasard/pylibs",
  HF_HOME="/mloscratch/homes/navasard/hf_cache", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
DATA={"fineweb":"/mloscratch/homes/navasard/data/fineweb_val_seed42",
  "pg19":"/mloscratch/homes/navasard/data/pg19_ood_windows",
  "arxiv":"/mloscratch/homes/navasard/data/arxiv_ood_windows"}
def log(m): print("[%s] %s" % (time.strftime('%H:%M:%S'), m), flush=True)
def latest(arm,step):
    h=glob.glob("%s/%s/run_*/checkpoint-%s"%(CK,arm,step)); return sorted(h)[-1] if h else None

READY={"resampled":latest("l8k365m_resampled",44000),
       "fixed_s1":latest("l8k365m_fixed_s1",44000),
       "fixed_s2":latest("l8k365m_fixed_s2",44000)}
for a,c in READY.items():
    log("ready %s -> %s"%(a, c if c else "MISSING!"))
ARMS=["resampled","fixed_s1","fixed_s2","dense"]
_dense=[None]
def ckpt_of(arm):
    if arm=="dense":
        if _dense[0] is None: _dense[0]=latest("l8k365m_dense",44000)
        return _dense[0]
    return READY[arm]

PY="python3"; jobs=[]
def add(name, argv, arm): jobs.append({"name":name,"argv":argv,"log":os.path.join(OUT,name.replace("/","_")+".log"),"arm":arm})

# PHASE 1 RULER n=100
for task in ["niah_multikey","niah_multivalue","vt"]:
    for arm in ARMS:
        add("RULER_%s_%s"%(task,arm),[PY,"eval/ruler_eval.py","--checkpoint","__CK__","--label",arm,"--task",task,
          "--tokenizer-path",TOK,"--deploy-sparsity","dense","31","16","8","--depths","0.1","0.3","0.5","0.7","0.9",
          "--n-per-depth","100","--batch-size","10","--eval-len","8192","--block-size","128","--mask-mode","resampled",
          "--device","cuda","--tsv-output",os.path.join(OUT,"ruler_%s_%s.tsv"%(task,arm))],arm)
# PHASE 2 PASSKEY n=100
for arm in ARMS:
    add("PASSKEY_%s"%arm,[PY,"eval/passkey_eval.py","--checkpoint","__CK__","--label",arm,"--tokenizer-path",TOK,
      "--deploy-sparsity","dense","31","16","8","4","--depths","0.1","0.3","0.5","0.7","0.9","--n-per-depth","100",
      "--batch-size","10","--eval-len","8192","--block-size","128","--mask-mode","resampled","--device","cuda",
      "--tsv-output",os.path.join(OUT,"passkey_%s.tsv"%arm)],arm)
# PHASE 3 PPL sweep (E1 in-dist + E2 OOD) resampled+fixed
for arm in ARMS:
    for mm in ["resampled","fixed"]:
        for dn,dp in DATA.items():
            argv=[PY,"-m","eval.sparse_eval","--checkpoints","__CK__","--tokenizer-path",TOK,
              "--deploy-sparsity","dense","31","16","8","4","--eval-len","8192","--block-size","128",
              "--mask-mode",mm,"--pretokenized-dir",dp,"--max-windows","64","--mask-seed","1234","--batch-size","4",
              "--tsv-output",os.path.join(OUT,"ppl_%s_%s_%s.tsv"%(arm,mm,dn))]
            if arm=="dense": argv+=["--force-sparse-layers","all"]
            add("PPL_%s_%s_%s"%(arm,mm,dn),argv,arm)
# PHASE 4 KV-compat H2O + StreamingLLM
for arm in ARMS:
    add("KVh2o_%s"%arm,[PY,"-m","eval.sparse_eval","--checkpoints","__CK__","--tokenizer-path",TOK,
      "--deploy-pattern","h2o","--deploy-sparsity","4096","2048","1024","512","--eval-len","8192","--block-size","128",
      "--force-sparse-layers","all","--pretokenized-dir",DATA["fineweb"],"--max-windows","32","--batch-size","1",
      "--tsv-output",os.path.join(OUT,"kv_h2o_%s.tsv"%arm)],arm)
    add("KVstream_%s"%arm,[PY,"-m","eval.sparse_eval","--checkpoints","__CK__","--tokenizer-path",TOK,
      "--deploy-pattern","streaming","--deploy-sparsity","31","16","8","4","--eval-len","8192","--block-size","128",
      "--force-sparse-layers","all","--pretokenized-dir",DATA["fineweb"],"--max-windows","32",
      "--tsv-output",os.path.join(OUT,"kv_stream_%s.tsv"%arm)],arm)

log("total jobs=%d over GPUs %s"%(len(jobs),GPUS))
pending=deque(jobs); running={}; last_wait=0
while pending or running:
    for g in list(running):
        nm,p,lf=running[g]
        if p.poll() is not None:
            lf.close(); log("DONE GPU%d %s rc=%d"%(g,nm,p.returncode)); del running[g]
    for g in [x for x in GPUS if x not in running]:
        picked=None
        for _ in range(len(pending)):
            job=pending.popleft(); ck=ckpt_of(job["arm"])
            if ck is None: pending.append(job); continue
            job["argv"]=[ck if x=="__CK__" else x for x in job["argv"]]; picked=job; break
        if picked is None: break
        env=dict(BASEENV,CUDA_VISIBLE_DEVICES=str(g)); lf=open(picked["log"],"w")
        p=subprocess.Popen(picked["argv"],env=env,stdout=lf,stderr=subprocess.STDOUT,cwd=ROOT)
        running[g]=(picked["name"],p,lf); log("START GPU%d %s (%d queued)"%(g,picked["name"],len(pending)))
    if pending and not running and any(j["arm"]=="dense" for j in pending) and time.time()-last_wait>120:
        log("waiting for dense-8k checkpoint-44000 ..."); last_wait=time.time()
    time.sleep(5)
log("=== 365M 8K BATTERY COMPLETE ===")
