#!/usr/bin/env python3
"""Matched dense-deployment context-extension PPL for current 1.2B seeds."""
import argparse, csv, os, subprocess, time
from pathlib import Path
BASE=Path('/mloscratch/homes/navasard/sparse');REPO=BASE/'SparseAtt';OUT=REPO/'eval/results/DENSE_CONTEXT_EXTENSION_1P2B_20260904';PY='/mloscratch/homes/navasard/conda/bin/python3.13';TOK='/mloscratch/homes/navasard/qwen3_06b_base';DATA=BASE.parent/'data'
CK={
 'dense_s70':BASE/'checkpoints/l8k1p2b_dense_seed70/run_20260823_043810/checkpoint-50462',
 'mixed_s70':BASE/'checkpoints/l8k1p2b_mixed_seed70/run_20260822_210107/checkpoint-48962',
 'dense_s71':BASE/'checkpoints/l8k1p2b_dense_seed71/run_20260823_140253/checkpoint-50462',
 'mixed_s71':BASE/'checkpoints/l8k1p2b_mixed_seed71/run_20260826_175205/checkpoint-50462'}
CORP={'fineweb':DATA/'fineweb_val_seed42','pg19':DATA/'pg19_ood_windows','arxiv':DATA/'arxiv_ood_windows'}
WIN={8192:48,16384:24,24576:16}
def valid(p):
 if not p.is_file() or not p.stat().st_size:return False
 try:return sum(1 for _ in p.open())>=2
 except:return False
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--lengths',default='8192,16384');ap.add_argument('--gpus',default='0,1,2,3,4');a=ap.parse_args();jobs=[]
 for label,ck in CK.items():
  for L in map(int,a.lengths.split(',')):
   for corpus,data in CORP.items():
    out=OUT/label/f'{L}_{corpus}.tsv';cmd=[PY,'-m','eval.sparse_eval','--checkpoints',str(ck),'--tokenizer-path',TOK,'--deploy-sparsity','dense','--eval-len',str(L),'--block-size','128','--mask-mode','resampled','--pretokenized-dir',str(data),'--max-windows',str(WIN[L]),'--batch-size','1','--tsv-output',str(out)];jobs.append((f'{label}_{L}_{corpus}',out,cmd))
 missing=[str(p) for p in [*CK.values(),*CORP.values()] if not p.exists()];print('jobs',len(jobs),'missing',len(missing),flush=True)
 if missing:print('\n'.join(missing),flush=True);raise SystemExit(2)
 pending=[j for j in jobs if not valid(j[1])];gpus=[int(x) for x in a.gpus.split(',')];run={};attempt={}
 while pending or run:
  for g,(j,p,h,t0) in list(run.items()):
   if p.poll() is None and time.time()-t0<10800:continue
   if p.poll() is None:p.kill()
   h.close();ok=p.returncode==0 and valid(j[1]);print('DONE',g,j[0],p.returncode,ok,flush=True);del run[g]
   if not ok and attempt[j[0]]<2:pending.append(j)
  for g in gpus:
   if g in run or not pending:continue
   j=pending.pop(0);attempt[j[0]]=attempt.get(j[0],0)+1;j[1].parent.mkdir(parents=True,exist_ok=True);log=OUT/'logs'/f'{j[0]}.log';log.parent.mkdir(parents=True,exist_ok=True);h=log.open('a');env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g),PYTHONPATH=str(REPO),PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True');p=subprocess.Popen(j[2],cwd=REPO,env=env,stdout=h,stderr=subprocess.STDOUT);run[g]=(j,p,h,time.time());print('START',g,j[0],flush=True)
  time.sleep(5)
 failed=[j[0] for j in jobs if not valid(j[1])];print('COMPLETE',len(jobs)-len(failed),'/',len(jobs),'failed',len(failed),flush=True)
if __name__=='__main__':main()
