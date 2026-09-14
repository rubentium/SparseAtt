#!/usr/bin/env python3
"""Run the 60 currently-runnable missing common-core evaluation jobs."""
import argparse, os, subprocess, time
from pathlib import Path
BASE=Path('/mloscratch/homes/navasard/sparse'); REPO=BASE/'SparseAtt'; CK=BASE/'checkpoints'; OUT=REPO/'eval/results/COMMON_CORE_MISSING_20260903'; PY='/mloscratch/homes/navasard/conda/bin/python3.13'; TOK='/mloscratch/homes/navasard/qwen3_06b_base'; DATA=BASE.parent/'data'
CORP={'fineweb':DATA/'fineweb_val_seed42','pg19':DATA/'pg19_ood_windows','arxiv':DATA/'arxiv_ood_windows'}
LENS={8192:([64,31,16,8,4],48),16384:([128,64,32,16,8],24),24576:([192,96,48,24,12],16),30720:([240,120,60,30,15],12)}

def ck(directory,step):
 m=sorted((CK/directory).glob(f'run_*/checkpoint-{step}')); return m[-1] if m else CK/directory/f'MISSING-{step}'
def add_ppl(jobs,label,path,lengths):
 for L in lengths:
  topk,w=LENS[L]
  for corpus,data in CORP.items():
   out=OUT/'topk_ppl'/label/f'{L}_{corpus}.tsv'; cmd=[PY,'-m','eval.moba_eval','--mode','ppl','--checkpoint',str(path),'--tokenizer-path',TOK,'--label',label,'--top-k',*map(str,topk),'--eval-len',str(L),'--block-size','128','--batch-size','1','--pretokenized-dir',str(data),'--max-windows',str(w),'--tsv-output',str(out)];jobs.append((f'ppl_{label}_{L}_{corpus}',out,5,cmd))
def add_random(jobs,label,path):
 for task in ('passkey','niah_multikey','niah_multivalue','vt'):
  out=OUT/'random24'/label/f'{task}.tsv'; script='eval/passkey_eval.py' if task=='passkey' else 'eval/ruler_eval.py';cmd=[PY,script]
  if task!='passkey':cmd += ['--task',task]
  cmd += ['--checkpoint',str(path),'--label',label,'--tokenizer-path',TOK,'--deploy-sparsity','dense','192','96','48','24','12','--depths','0.1','0.3','0.5','0.7','0.9','--n-per-depth','100','--batch-size','1','--eval-len','24576','--block-size','128','--mask-mode','resampled','--device','cuda','--tsv-output',str(out)];jobs.append((f'random_{label}_{task}',out,30,cmd))
def add_p3(jobs,label,path):
 specs=[('onekey_8k_r1',8192,1,1,[64,16,8,4]),('twokey_8k_r1',8192,1,2,[64,16,8,4]),('onekey_16k_r3',16384,3,1,[128,32,16,8])]
 for name,L,repeats,nkeys,topk in specs:
  out=OUT/'p3'/label/f'{name}.tsv';cmd=[PY,'-m','eval.moba_eval','--mode','ruler','--checkpoint',str(path),'--tokenizer-path',TOK,'--label',label,'--top-k',*map(str,topk),'--task','niah_multikey','--depths','0.1','0.3','0.5','0.7','0.9','--n-per-depth','40','--n-keys',str(nkeys),'--value-width','1','--evidence-repeats',str(repeats),'--batch-size','1','--eval-len',str(L),'--tsv-output',str(out)];jobs.append((f'p3_{label}_{name}',out,20,cmd))
def build(suite):
 jobs=[]
 if suite in ('seed42-random','all'):
  add_random(jobs,'365m_dense_s42',ck('l8k365m_dense',44000));add_random(jobs,'365m_mixed_s42',ck('l8k365m_mixed_seed42',44000))
 if suite in ('seed70-71-ppl','all'):
  paths={('dense',70):ck('l8k1p2b_dense_seed70',50462),('mixed',70):ck('l8k1p2b_mixed_seed70',48962),('dense',71):ck('l8k1p2b_dense_seed71',50462),('mixed',71):ck('l8k1p2b_mixed_seed71',50462)}
  for key,path in paths.items(): add_ppl(jobs,f'1p2b_{key[0]}_s{key[1]}',path,[8192,16384,30720] if key!=('mixed',71) else [8192,16384])
 if suite in ('mixed72','mixed72-light','dense72','all'):
  arm='dense' if suite=='dense72' else 'mixed'
  label=f'1p2b_{arm}_s72'
  path=ck(f'l8k1p2b_{arm}_seed72',50462)
  if suite=='mixed72-light':
   add_ppl(jobs,label,path,[8192,16384]);add_p3(jobs,label,path)
  else:
   add_ppl(jobs,label,path,[8192,16384,24576,30720]);add_p3(jobs,label,path);add_random(jobs,label,path)
 if suite=='all':
  path=ck('l8k1p2b_mixed_seed72',50462);add_ppl(jobs,'1p2b_mixed_s72',path,[8192,16384,24576,30720]);add_p3(jobs,'1p2b_mixed_s72',path);add_random(jobs,'1p2b_mixed_s72',path)
 return jobs
def done(j):
 p,rows=j[1],j[2]
 if not p.is_file() or p.stat().st_size==0:return False
 if rows is None:return True
 try:return sum(1 for _ in p.open())-1>=rows
 except:return False
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--suite',choices=['seed42-random','seed70-71-ppl','mixed72','mixed72-light','dense72','all'],required=True);ap.add_argument('--gpus',default='0');a=ap.parse_args();jobs=build(a.suite);missing=[str(j[3][j[3].index('--checkpoint')+1]) for j in jobs if not Path(j[3][j[3].index('--checkpoint')+1]).exists()];print(f'suite={a.suite} jobs={len(jobs)} missing={len(missing)}',flush=True)
 if missing:print('\n'.join(missing),flush=True);raise SystemExit(2)
 pending=[j for j in jobs if not done(j)];gpus=[int(x) for x in a.gpus.split(',')];run={};attempt={}
 while pending or run:
  for g,(j,p,h,t0) in list(run.items()):
   if p.poll() is None and time.time()-t0<14400:continue
   if p.poll() is None:p.kill()
   h.close();ok=p.returncode==0 and done(j);print('DONE',g,j[0],p.returncode,ok,flush=True);del run[g]
   if not ok and attempt[j[0]]<2:pending.append(j)
  for g in gpus:
   if g in run or not pending:continue
   j=pending.pop(0);attempt[j[0]]=attempt.get(j[0],0)+1;j[1].parent.mkdir(parents=True,exist_ok=True);log=OUT/'logs'/f'{j[0]}.log';log.parent.mkdir(parents=True,exist_ok=True);h=log.open('a');env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g),PYTHONPATH=str(REPO),PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True');p=subprocess.Popen(j[3],cwd=REPO,env=env,stdout=h,stderr=subprocess.STDOUT);run[g]=(j,p,h,time.time());print('START',g,j[0],flush=True)
  time.sleep(5)
 failed=[j[0] for j in jobs if not done(j)];print(f'COMPLETE {len(jobs)-len(failed)}/{len(jobs)} failed={len(failed)}',flush=True)
if __name__=='__main__':main()
