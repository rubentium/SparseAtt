#!/usr/bin/env python3
"""GPU dispatcher for preregistered protocol-specific temperature tests."""
import argparse, csv, os, subprocess, time
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument("--gpus",required=True); p.add_argument("--profile",choices=["40a","40b","80"],required=True); a=p.parse_args()
BASE=Path("/mloscratch/homes/navasard/sparse"); REPO=BASE/"SparseAtt"; OUT=REPO/"eval/results/TEMPERATURE_PROTOCOL_20260906"; LOG=OUT/"logs"; CLAIM=OUT/".claims"; LOG.mkdir(parents=True,exist_ok=True); CLAIM.mkdir(parents=True,exist_ok=True); PY="/mloscratch/homes/navasard/conda/bin/python3.13"
# Seed 42 was chosen a priori for calibration at 365M/1.2B; 3B has one matched pair.
C=[("365m_dense_s42",BASE/"checkpoints/l8k365m_dense/run_20260707_034553/checkpoint-44000","365"),("365m_mixed_s42",BASE/"checkpoints/l8k365m_mixed_seed42/run_20260719_234149/checkpoint-44000","365"),("1p2b_dense_s42",BASE/"checkpoints/run_20260523_215035/checkpoint-50462","1p2"),("1p2b_mixed_s42",BASE/"checkpoints/l8k1_2b_mixed/run_20260715_234103/checkpoint-50462","1p2"),("3b_dense",BASE/"checkpoints/l8k3b_dense_60b/run_20260720_074219/checkpoint-100000","3b"),("3b_mixed",BASE/"checkpoints/l8k3b_mixed_60b/run_20260722_084223/checkpoint-100000","3b")]
W={8192:8,16384:4,24576:2,30720:2}; P=["dense","topk_full","topk_tight","random_full","random_tight"]
jobs=[]
for label,ck,size in C:
 for L,n in W.items():
  for proto in P:
   # Split by complete job key; reserve 80GB for unsafe long/large cases.
   prof="80" if size=="3b" or (size=="1p2" and L>=24576) else ("40a" if (sum(map(ord,label+str(L)+proto))&1)==0 else "40b")
   if prof!=a.profile: continue
   out=OUT/label/f"L{L}_{proto}.tsv"; name=f"{label}_L{L}_{proto}"; cmd=[PY,"eval/temperature_protocol_eval_20260906.py","--checkpoint",str(ck),"--label",label,"--eval-len",str(L),"--protocol",proto,"--windows",str(n),"--out",str(out)]; jobs.append((name,out,ck,cmd))
def valid(o):
 try:
  rows=list(csv.DictReader(o.open(),delimiter="\t")); cal=[r for r in rows if r["split"]=="cal"]; hold=[r for r in rows if r["split"]=="heldout"]
  return len(cal)>=39 and len({r["corpus"] for r in hold if float(r["tau"])==1.0})==3 and len({r["corpus"] for r in hold})==3
 except: return False
g=[int(x) for x in a.gpus.split(",")]; running={}; attempts={}; env=dict(os.environ,PYTHONPATH=str(REPO),PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
print("JOBS",len(jobs),"DONE",sum(valid(x[1]) for x in jobs),flush=True)
while True:
 for gpu,(j,pr,h) in list(running.items()):
  if pr.poll() is None: continue
  h.close(); print("DONE",gpu,j[0],pr.returncode,valid(j[1]),flush=True); (CLAIM/j[0]).unlink(missing_ok=True); attempts[j[0]]=attempts.get(j[0],0)+(0 if valid(j[1]) else 1); del running[gpu]
 for gpu in g:
  if gpu in running: continue
  j=next((x for x in jobs if not valid(x[1]) and attempts.get(x[0],0)<2 and not (CLAIM/x[0]).exists()),None)
  if not j: continue
  if not j[2].is_dir(): attempts[j[0]]=2; continue
  try: (CLAIM/j[0]).touch(exist_ok=False)
  except FileExistsError: continue
  h=(LOG/f"{j[0]}.log").open("a"); e=dict(env,CUDA_VISIBLE_DEVICES=str(gpu)); pr=subprocess.Popen(j[3],cwd=REPO,env=e,stdout=h,stderr=subprocess.STDOUT); running[gpu]=(j,pr,h); print("START",gpu,j[0],flush=True)
 if not running and not any(not valid(x[1]) and attempts.get(x[0],0)<2 and not (CLAIM/x[0]).exists() for x in jobs): break
 time.sleep(5)
print("COMPLETE",sum(valid(x[1]) for x in jobs),"/",len(jobs),flush=True)
