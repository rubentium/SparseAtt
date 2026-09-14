#!/usr/bin/env python3
"""Run frozen-temperature dense retrieval against existing tau=1 baselines."""
import argparse, os, subprocess, time
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument("--gpus",required=True); a=p.parse_args()
BASE=Path("/mloscratch/homes/navasard/sparse"); REPO=BASE/"SparseAtt"; OUT=REPO/"eval/results/TEMPERATURE_DENSE_DOWNSTREAM_20260906"; LOG=OUT/"logs"; CLAIM=OUT/".claims"; [x.mkdir(parents=True,exist_ok=True) for x in (OUT,LOG,CLAIM)]
PY="/mloscratch/homes/navasard/conda/bin/python3.13"; TOK="/mloscratch/homes/navasard/qwen3_06b_base"; DEP=["0.1","0.3","0.5","0.7","0.9"]
# Frozen temperatures are selected solely on the separate PPL calibration split.
C=[("365m_dense_s42",BASE/"checkpoints/l8k365m_dense/run_20260707_034553/checkpoint-44000",8192,1.0),("365m_dense_s42",BASE/"checkpoints/l8k365m_dense/run_20260707_034553/checkpoint-44000",30720,.85),("365m_mixed_s42",BASE/"checkpoints/l8k365m_mixed_seed42/run_20260719_234149/checkpoint-44000",8192,.95),("365m_mixed_s42",BASE/"checkpoints/l8k365m_mixed_seed42/run_20260719_234149/checkpoint-44000",30720,.8),("1p2b_dense_s42",BASE/"checkpoints/run_20260523_215035/checkpoint-50462",8192,1.0),("1p2b_dense_s42",BASE/"checkpoints/run_20260523_215035/checkpoint-50462",30720,.85),("1p2b_mixed_s42",BASE/"checkpoints/l8k1_2b_mixed/run_20260715_234103/checkpoint-50462",8192,.95),("1p2b_mixed_s42",BASE/"checkpoints/l8k1_2b_mixed/run_20260715_234103/checkpoint-50462",30720,.8)]
jobs=[]
for label,ck,L,tau in C:
 if tau==1.0: continue # existing tau=1 battery is the paired baseline
 for task in ("passkey","niah_multikey","niah_multivalue","vt"):
  name=f"{label}_L{L}_{task}_tau{tau:g}"; out=OUT/label/f"L{L}_{task}_tau{tau:g}.tsv"
  common=["--checkpoint",str(ck),"--label",name,"--tokenizer-path",TOK,"--deploy-sparsity","dense","--depths",*DEP,"--n-per-depth","100","--batch-size","1","--eval-len",str(L),"--block-size","128","--mask-mode","resampled","--device","cuda","--attention-temperature",str(tau),"--tsv-output",str(out)]
  cmd=[PY,"eval/passkey_temperature_eval_20260906.py",*common,"--example-seed","0","--sampling-seed","0"] if task=="passkey" else [PY,"eval/ruler_eval.py",*common,"--task",task,"--example-seed","0","--sampling-seed","0"]
  jobs.append((name,out,cmd))
def valid(j):
 try:return j[1].is_file() and sum(1 for _ in j[1].open())>=6
 except:return False
g=[int(x) for x in a.gpus.split(",")]; running={}; attempts={}; env=dict(os.environ,PYTHONPATH=str(REPO),PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
print("JOBS",len(jobs),"DONE",sum(valid(j) for j in jobs),flush=True)
while True:
 for gpu,(j,pr,h) in list(running.items()):
  if pr.poll() is None:continue
  h.close(); ok=pr.returncode==0 and valid(j); print("DONE",gpu,j[0],pr.returncode,ok,flush=True)
  if not ok:(CLAIM/j[0]).unlink(missing_ok=True)
  del running[gpu]
 for gpu in g:
  if gpu in running:continue
  j=next((z for z in jobs if not valid(z) and attempts.get(z[0],0)<2 and not (CLAIM/z[0]).exists()),None)
  if not j:continue
  (CLAIM/j[0]).touch(); attempts[j[0]]=attempts.get(j[0],0)+1; h=(LOG/f"{j[0]}.log").open("a"); pr=subprocess.Popen(j[2],cwd=REPO,env=dict(env,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=h,stderr=subprocess.STDOUT);running[gpu]=(j,pr,h);print("START",gpu,j[0],flush=True)
 if not running and not any(not valid(z) and attempts.get(z[0],0)<2 and not (CLAIM/z[0]).exists() for z in jobs):break
 time.sleep(5)
print("COMPLETE",sum(valid(j) for j in jobs),"/",len(jobs),flush=True)
