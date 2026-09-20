#!/usr/bin/env python3
import argparse,json,os,subprocess,time
from pathlib import Path
BASE=Path('/mloscratch/homes/navasard/sparse');REPO=BASE/'SparseAtt';OUT=REPO/'eval/results/MECHANISM_CONTROLS_20260917/attention_entropy';PY='/mloscratch/homes/navasard/conda/bin/python3.13'
TAU={'dense':{8192:1.0,16384:.9,30720:.85},'mixed':{8192:.95,16384:.9,30720:.8}}
def endpoints():
 x=json.load(open(REPO/'analysis/PAPER_EVAL_RESULTS_CANONICAL_MANIFEST_20260914.json'))['canonical'];want={'365M':set(range(42,48)),'1.2B':{42,70,71,72},'3B':{42}};seen={}
 for r in x:
  if r['size'] in want and int(r['seed']) in want[r['size']] and r['arm'] in TAU:
   step={'365M':'checkpoint-44000','1.2B':'checkpoint-50462','3B':'checkpoint-100000'}[r['size']]
   if r['checkpoint'].endswith(step):seen.setdefault((r['size'],int(r['seed']),r['arm']),set()).add(r['checkpoint'])
 out=[]
 for key,ps in sorted(seen.items()):
  if len(ps)!=1:raise RuntimeError((key,ps))
  out.append((*key,next(iter(ps))))
 return out
def main():
 p=argparse.ArgumentParser();p.add_argument('--gpus',required=True);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--shard-count',type=int,default=1);a=p.parse_args();jobs=[]
 selected=[x for i,x in enumerate(endpoints()) if i%a.shard_count==a.shard_index]
 for size,seed,arm,ck in selected:
  label=f'{size.lower().replace(".","p")}_{arm}_s{seed}'
  for L in (8192,16384,30720):
   out=OUT/f'{label}_L{L}.tsv'
   if out.exists() and sum(1 for _ in out.open())>100:continue
   jobs.append((f'{label}_L{L}',[PY,'-m','eval.attention_entropy_eval','--checkpoint',ck,'--label',label,'--eval-len',str(L),'--tau-star',str(TAU[arm][L]),'--out',str(out)],out))
 OUT.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True);g=a.gpus.split(',');run={};env=dict(os.environ,PYTHONPATH=str(REPO),PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True');print('JOBS',len(jobs),flush=True)
 while jobs or run:
  for gpu,(j,pr,h) in list(run.items()):
   if pr.poll() is None:continue
   h.close();print('DONE',gpu,j[0],pr.returncode,j[2].exists(),flush=True);del run[gpu]
  for gpu in g:
   if gpu in run or not jobs:continue
   j=jobs.pop(0);h=(OUT/'logs'/f'{j[0]}.log').open('a');pr=subprocess.Popen(j[1],cwd=REPO,env=dict(env,CUDA_VISIBLE_DEVICES=gpu),stdout=h,stderr=subprocess.STDOUT);run[gpu]=(j,pr,h);print('START',gpu,j[0],flush=True)
  time.sleep(3)
if __name__=='__main__':main()
