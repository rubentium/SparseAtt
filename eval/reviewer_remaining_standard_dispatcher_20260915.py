#!/usr/bin/env python3
"""Resumable reviewer-closure queue using only existing, validated evaluators."""
from __future__ import annotations
import argparse, os, subprocess, time
from pathlib import Path

ap=argparse.ArgumentParser(); ap.add_argument('--gpus',default='0,1,2,3'); a=ap.parse_args()
BASE=Path('/mloscratch/homes/navasard/sparse'); REPO=BASE/'SparseAtt'; OUT=REPO/'eval/results/REVIEWER_CLOSURES_20260915/standard'; LOG=OUT.parent/'logs'; CLAIM=OUT.parent/'.claims_standard'; PY='/mloscratch/homes/navasard/conda/bin/python3.13'; TOK='/mloscratch/homes/navasard/qwen3_06b_base'
for p in (OUT,LOG,CLAIM): p.mkdir(parents=True,exist_ok=True)
def ckpt(name):
    p=BASE/'checkpoints'/name
    hits=list(p.glob('run_*/checkpoint-*'))
    if not hits: raise FileNotFoundError(p)
    def step(x):
        try: return int(x.name.split('-',1)[1])
        except (IndexError,ValueError): return -1
    return str(max(hits, key=step))
models={
 '365m_dense_s42':ckpt('l8k365m_dense'), '365m_mixed_s42':ckpt('l8k365m_mixed_seed42'),
 **{f'365m_{arm}_s{s}':ckpt(f'l8k365m_{arm}_seed{s}') for s in range(43,48) for arm in ('dense','mixed')},
 '1p2b_dense_s42':str(BASE/'checkpoints/run_20260523_215035/checkpoint-50462'), '1p2b_mixed_s42':ckpt('l8k1_2b_mixed'),
 '1p2b_dense_s70':ckpt('l8k1p2b_dense_seed70'), '1p2b_mixed_s70':ckpt('l8k1p2b_mixed_seed70_repaired'),
 '1p2b_dense_s71':ckpt('l8k1p2b_dense_seed71'), '1p2b_mixed_s71':ckpt('l8k1p2b_mixed_seed71'),
 '1p2b_dense_s72':ckpt('l8k1p2b_dense_seed72_repaired'), '1p2b_mixed_s72':ckpt('l8k1p2b_mixed_seed72'),
 '3b_dense_s42':ckpt('l8k3b_dense_60b'), '3b_mixed_s42':ckpt('l8k3b_mixed_60b')}
tau=lambda x: '.85' if '_dense_' in x else '.8'
jobs=[]
def add(name,cmd,rows): jobs.append((name,OUT/(name+'.tsv'),cmd,rows))
# Locked one-key retrieval at calibrated tau: all 1.2B pairs and the 3B pair, 8k/16k.
for label in [x for x in models if x.startswith('1p2b_') or x.startswith('3b_')]:
 for L in (8192,16384):
  name=f'locked_passkey_{label}_{L//1024}k_tau{tau(label)}'
  add(name,[PY,'eval/passkey_temperature_eval_20260906.py','--checkpoint',models[label],'--label',name,'--tokenizer-path',TOK,'--deploy-sparsity','dense','--depths','0.1','0.3','0.5','0.7','0.9','--n-per-depth','100','--batch-size','1','--eval-len',str(L),'--block-size','128','--mask-mode','resampled','--example-seed','0','--sampling-seed','0','--device','cuda','--attention-temperature',tau(label),'--tsv-output','OUTPATH'],6)
# Content-selected top-k PPL frontier: all six matched 365M pairs, at 8k and 16k.
for s in range(42,48):
 for arm in ('dense','mixed'):
  label=f'365m_{arm}_s{s}'
  for L,budgets,windows,batch in ((8192,('32','16','8'),48,4),(16384,('64','32','16'),24,2)):
   name=f'topk_ppl_{label}_{L//1024}k'
   add(name,[PY,'eval/moba_eval.py','--mode','ppl','--checkpoint',models[label],'--tokenizer-path',TOK,'--label',name,'--top-k',*budgets,'--eval-len',str(L),'--block-size','128','--batch-size',str(batch),'--pretokenized-dir','/mloscratch/homes/navasard/data/fineweb_val_seed42','--max-windows',str(windows),'--device','cuda','--dtype','bf16','--tsv-output','OUTPATH'],len(budgets)+1)
# Random-mask deployment PPL frontier for the explicitly missing pairs, all standard extension lengths.
for label in ('365m_dense_s47','365m_mixed_s47','1p2b_dense_s70','1p2b_mixed_s70','1p2b_dense_s72','1p2b_mixed_s72'):
 for L,budgets,windows,batch in ((8192,('32','16','8'),48,4),(16384,('64','32','16'),24,2),(24576,('96','48','24'),16,1),(30720,('120','60','30'),12,1)):
  name=f'random_ppl_{label}_{L//1024}k'
  force='all' if '_dense_' in label else 'checkpoint'
  add(name,[PY,'eval/sparse_eval.py','--checkpoints',models[label],'--tokenizer-path',TOK,'--deploy-sparsity','dense',*budgets,'--eval-len',str(L),'--block-size','128','--mask-mode','resampled','--deploy-pattern','random','--force-sparse-layers',force,'--mask-pool-size','128','--mask-seed','1234','--sampling-seed','42','--pretokenized-dir','/mloscratch/homes/navasard/data/fineweb_val_seed42','--max-windows',str(windows),'--device','cuda','--dtype','bf16','--batch-size',str(batch),'--tsv-output','OUTPATH'],len(budgets)+2)
# 1.2B selector PPL at 30k for the three current matched seeds, both arms, four selectors.
for s in (70,71,72):
 for arm in ('dense','mixed'):
  label=f'1p2b_{arm}_s{s}'
  for selector in ('h2o','quest','sliding','sink_local'):
   name=f'selector_ppl_{label}_{selector}_30k'
   add(name,[PY,'eval/selector_eval.py','--mode','ppl','--selector',selector,'--checkpoint',models[label],'--tokenizer-path',TOK,'--label',name,'--top-k','120','60','30','--eval-len','30720','--block-size','128','--batch-size','1','--pretokenized-dir','/mloscratch/homes/navasard/data/fineweb_val_seed42','--max-windows','12','--device','cuda','--dtype','bf16','--tsv-output','OUTPATH'],4)
# Generated-answer n=100 replication for current bounded-temperature pairs: tau=1 and PPL-selected tau.
for label in ('1p2b_dense_s71','1p2b_mixed_s71','3b_dense_s42','3b_mixed_s42'):
 for t in ('1',tau(label)):
  for task in ('passkey','niah_multikey'):
   name=f'gen100_{label}_{task}_30k_tau{t}'
   add(name,[PY,'eval/temperature_generation_eval_20260907.py','--checkpoint',models[label],'--label',name,'--task',task,'--tokenizer-path',TOK,'--eval-len','30720','--attention-temperature',t,'--depths','0.1','0.3','0.5','0.7','0.9','--n-per-depth','20','--example-seed','0','--device','cuda','--tsv-output','OUTPATH'],6)
def good(j):
 try:return sum(1 for _ in j[1].open())>=j[3]
 except OSError:return False
gpus=[int(x) for x in a.gpus.split(',')]; run={}; tried={}; env=dict(os.environ,PYTHONPATH=str(REPO),PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
print(f'START jobs={len(jobs)} done={sum(good(j) for j in jobs)}',flush=True)
while True:
 for gpu,(j,p,h) in list(run.items()):
  if p.poll() is None: continue
  h.close(); ok=p.returncode==0 and good(j); print('DONE',gpu,j[0],p.returncode,ok,flush=True); (CLAIM/j[0]).unlink(missing_ok=True); tried[j[0]]=tried.get(j[0],0)+(0 if ok else 1); del run[gpu]
 for gpu in gpus:
  if gpu in run: continue
  j=next((x for x in jobs if not good(x) and tried.get(x[0],0)<2 and not (CLAIM/x[0]).exists()),None)
  if not j: continue
  try:(CLAIM/j[0]).touch(exist_ok=False)
  except FileExistsError:continue
  cmd=[str(j[1]) if x=='OUTPATH' else x for x in j[2]]; h=(LOG/(j[0]+'.log')).open('a'); p=subprocess.Popen(cmd,cwd=REPO,env=dict(env,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=h,stderr=subprocess.STDOUT); run[gpu]=(j,p,h); print('START',gpu,j[0],flush=True)
 pending=any(not good(j) and tried.get(j[0],0)<2 and not (CLAIM/j[0]).exists() for j in jobs)
 if not run and not pending: break
 time.sleep(5)
print(f'COMPLETE {sum(good(j) for j in jobs)}/{len(jobs)}',flush=True)
