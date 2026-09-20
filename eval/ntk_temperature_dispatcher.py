#!/usr/bin/env python3
import argparse,json,os,subprocess,time,csv
from pathlib import Path
BASE=Path('/mloscratch/homes/navasard/sparse');REPO=BASE/'SparseAtt';OUT=REPO/'eval/results/MECHANISM_CONTROLS_20260917/ntk_temperature';PY='/mloscratch/homes/navasard/conda/bin/python3.13'
def checkpoints():
 x=json.load(open(REPO/'analysis/PAPER_EVAL_RESULTS_CANONICAL_MANIFEST_20260914.json'))['canonical'];want={('365M',42):'checkpoint-44000',('1.2B',42):'checkpoint-50462',('3B',42):'checkpoint-100000'};out={}
 for r in x:
  k=(r['size'],int(r['seed']))
  if k in want and r['arm']=='dense' and r['checkpoint'].endswith(want[k]):out.setdefault(k,set()).add(r['checkpoint'])
 return {k:next(iter(v)) for k,v in out.items() if len(v)==1}
def complete(p):
 if not p.exists():return False
 try:return len({(r['split'],r['corpus'],r['tau']) for r in csv.DictReader(p.open(),delimiter='\t') if r['split']=='cal'})==39
 except:return False
def main():
 p=argparse.ArgumentParser();p.add_argument('--gpus',required=True);p.add_argument('--role',choices=['small','large'],required=True);a=p.parse_args();jobs=[]
 for (size,seed),ck in sorted(checkpoints().items()):
  if (a.role=='small')!=(size=='365M'):continue
  label=f'{size.lower().replace(".","p")}_dense_s{seed}'
  for L in (16384,24576,30720):
   n={16384:4,24576:2,30720:2}[L]
   for scaling in ('none','ntk'):
    out=OUT/f'{label}_L{L}_{scaling}.tsv'
    if complete(out):continue
    cmd=[PY,'-m','eval.ntk_temperature_eval','--checkpoint',ck,'--label',label,'--eval-len',str(L),'--protocol','dense','--windows',str(n),'--rope-scaling',scaling,'--out',str(out)]
    jobs.append((f'{label}_L{L}_{scaling}',cmd,out))
 OUT.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True);g=a.gpus.split(',');run={};env=dict(os.environ,PYTHONPATH=str(REPO),PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True');print('JOBS',len(jobs),flush=True)
 while jobs or run:
  for gpu,(j,pr,h) in list(run.items()):
   if pr.poll() is None:continue
   h.close();print('DONE',gpu,j[0],pr.returncode,complete(j[2]),flush=True);del run[gpu]
  for gpu in g:
   if gpu in run or not jobs:continue
   j=jobs.pop(0);h=(OUT/'logs'/f'{j[0]}.log').open('a');pr=subprocess.Popen(j[1],cwd=REPO,env=dict(env,CUDA_VISIBLE_DEVICES=gpu),stdout=h,stderr=subprocess.STDOUT);run[gpu]=(j,pr,h);print('START',gpu,j[0],flush=True)
  time.sleep(3)
if __name__=='__main__':main()
