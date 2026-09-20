#!/usr/bin/env python3
"""Resumable calibrated-tau position/window diagnostic dispatcher."""
from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--gpus", required=True)
ap.add_argument("--shard", type=int, required=True)
ap.add_argument("--shards", type=int, required=True)
args = ap.parse_args()

BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
OUT = REPO / "eval/results/REVIEWER_CLOSURES_20260915/position_window"
LOGS, CLAIMS = OUT.parent / "logs", OUT.parent / ".claims_position_window"
for path in (OUT, LOGS, CLAIMS): path.mkdir(parents=True, exist_ok=True)
PY = "/mloscratch/homes/navasard/conda/bin/python3.13"
MODELS = {
 "365m_dense_s42": (BASE/"checkpoints/l8k365m_dense/run_20260707_034553/checkpoint-44000", .85),
 "365m_mixed_s42": (BASE/"checkpoints/l8k365m_mixed_seed42/run_20260719_234149/checkpoint-44000", .80),
 "1p2b_dense_s42": (BASE/"checkpoints/run_20260523_215035/checkpoint-50462", .85),
 "1p2b_mixed_s42": (BASE/"checkpoints/l8k1_2b_mixed/run_20260715_234103/checkpoint-50462", .80),
 "1p2b_dense_s70": (BASE/"checkpoints/l8k1p2b_dense_seed70/run_20260823_043810/checkpoint-50462", .85),
 "1p2b_mixed_s70": (BASE/"checkpoints/l8k1p2b_mixed_seed70_repaired/run_20260909_054557/checkpoint-50462", .80),
 "1p2b_dense_s71": (BASE/"checkpoints/l8k1p2b_dense_seed71/run_20260823_140253/checkpoint-50462", .85),
 "1p2b_mixed_s71": (BASE/"checkpoints/l8k1p2b_mixed_seed71/run_20260826_175205/checkpoint-50462", .80),
 "1p2b_dense_s72": (BASE/"checkpoints/l8k1p2b_dense_seed72_repaired/run_20260906_repair_from9250/checkpoint-50462", .85),
 "1p2b_mixed_s72": (BASE/"checkpoints/l8k1p2b_mixed_seed72/run_20260827_071551/checkpoint-50462", .80),
 "3b_dense_s42": (BASE/"checkpoints/l8k3b_dense_60b/run_20260720_074219/checkpoint-100000", .85),
 "3b_mixed_s42": (BASE/"checkpoints/l8k3b_mixed_60b/run_20260722_084223/checkpoint-100000", .80),
}
jobs=[]
for label,(checkpoint,tau) in MODELS.items():
 if sum(map(ord,label)) % args.shards != args.shard: continue
 windows=OUT/label/"L30720_heldout_windows.tsv"; position=OUT/label/"L30720_heldout_position.tsv"
 cmd=[PY,"eval/position_window_temperature_eval_20260915.py","--checkpoint",str(checkpoint),"--label",label,"--tau",str(tau),"--eval-len","30720","--heldout-windows","2","--bins","8","--window-output",str(windows),"--position-output",str(position)]
 jobs.append((label,checkpoint,windows,position,cmd))
def valid(job):
 try:return sum(1 for _ in job[2].open())>=7 and sum(1 for _ in job[3].open())>=49
 except OSError:return False
gpus=[int(x) for x in args.gpus.split(",")]; running={}; attempts={}
env0=dict(os.environ,PYTHONPATH=str(REPO),PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
print(f"SHARD={args.shard}/{args.shards} JOBS={len(jobs)} DONE={sum(valid(j) for j in jobs)}",flush=True)
while True:
 for gpu,(job,proc,handle) in list(running.items()):
  if proc.poll() is None: continue
  handle.close(); ok=proc.returncode==0 and valid(job); print("DONE",gpu,job[0],proc.returncode,ok,flush=True)
  (CLAIMS/job[0]).unlink(missing_ok=True); attempts[job[0]]=attempts.get(job[0],0)+(0 if ok else 1); del running[gpu]
 for gpu in gpus:
  if gpu in running: continue
  job=next((j for j in jobs if not valid(j) and attempts.get(j[0],0)<2 and not (CLAIMS/j[0]).exists()),None)
  if job is None: continue
  try:(CLAIMS/job[0]).touch(exist_ok=False)
  except FileExistsError:continue
  h=(LOGS/f"position_window_{job[0]}.log").open("a")
  proc=subprocess.Popen(job[4],cwd=REPO,env=dict(env0,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=h,stderr=subprocess.STDOUT)
  running[gpu]=(job,proc,h); print("START",gpu,job[0],flush=True)
 pending=any(not valid(j) and attempts.get(j[0],0)<2 and not (CLAIMS/j[0]).exists() for j in jobs)
 if not running and not pending:break
 time.sleep(5)
print(f"COMPLETE {sum(valid(j) for j in jobs)}/{len(jobs)}",flush=True)
