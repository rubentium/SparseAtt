#!/usr/bin/env python3
"""Heavy 30k PPL and 24k retrieval controls; resumable and failure-skipping."""
import argparse, os, subprocess, time
from pathlib import Path
BASE=Path('/mloscratch/homes/navasard/sparse'); REPO=BASE/'SparseAtt'; CK=BASE/'checkpoints'; OUT=REPO/'eval/results/OPTIONAL_CONTROLS_20260903'; PY='/mloscratch/homes/navasard/conda/bin/python3.13'; TOK='/mloscratch/homes/navasard/qwen3_06b_base'; DATA=BASE.parent/'data'
CORP={'fineweb':DATA/'fineweb_val_seed42','pg19':DATA/'pg19_ood_windows','arxiv':DATA/'arxiv_ood_windows'}

def checkpoint(arm,seed):
 d=CK/f'l8k365m_{"static" if arm=="static" else "resampled"}_nrb35_seed{seed}'
 m=sorted(d.glob('run_*/checkpoint-44000')); return m[-1] if m else d/'MISSING-checkpoint-44000'

def complete(path,rows=None):
 if not path.is_file() or path.stat().st_size==0:return False
 if rows is None:return True
 try:return sum(1 for _ in path.open())-1>=rows
 except:return False

def build(suite):
 jobs=[]
 for arm in ('static','resampled'):
  for seed in range(42,48):
   ck=checkpoint(arm,seed); label=f'365m_{arm}_s{seed}'
   if suite=='ppl30':
    for corpus,data in CORP.items():
     out=OUT/'ppl30'/label/f'{corpus}.tsv'; cmd=[PY,'eval/moba_eval.py','--mode','ppl','--checkpoint',str(ck),'--tokenizer-path',TOK,'--label',label,'--top-k','240','120','60','30','15','--eval-len','30720','--block-size','128','--batch-size','1','--pretokenized-dir',str(data),'--max-windows','12','--tsv-output',str(out)]; jobs.append((f'ppl30_{label}_{corpus}',out,5,cmd))
   else:
    for task in ('passkey','niah_multikey','niah_multivalue','vt'):
     out=OUT/'retrieval24'/label/f'{task}.tsv'; script='eval/passkey_eval.py' if task=='passkey' else 'eval/ruler_eval.py'; cmd=[PY,script]
     if task!='passkey':cmd += ['--task',task]
     cmd += ['--checkpoint',str(ck),'--label',label,'--tokenizer-path',TOK,'--deploy-sparsity','dense','192','96','48','24','12','--depths','0.1','0.3','0.5','0.7','0.9','--n-per-depth','100','--batch-size','1','--eval-len','24576','--block-size','128','--mask-mode','resampled','--device','cuda','--tsv-output',str(out)]; jobs.append((f'ret24_{label}_{task}',out,30,cmd))
 return jobs

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--suite',choices=['ppl30','retrieval24'],required=True);ap.add_argument('--gpus',default='0,1,2,3');a=ap.parse_args();jobs=build(a.suite); missing=[str(j[3][j[3].index('--checkpoint')+1]) for j in jobs if not Path(j[3][j[3].index('--checkpoint')+1]).exists()];print(f'suite={a.suite} jobs={len(jobs)} missing={len(missing)}',flush=True)
 if missing:print('\n'.join(missing),flush=True);raise SystemExit(2)
 pending=[j for j in jobs if not complete(j[1],j[2])]; gpus=[int(x) for x in a.gpus.split(',')]; running={};attempt={}
 while pending or running:
  for g,(j,p,h,t0) in list(running.items()):
   if p.poll() is None and time.time()-t0<14400:continue
   if p.poll() is None:p.kill()
   h.close();ok=p.returncode==0 and complete(j[1],j[2]);print('DONE',g,j[0],p.returncode,ok,flush=True);del running[g]
   if not ok and attempt[j[0]]<2:pending.append(j)
  for g in gpus:
   if g in running or not pending:continue
   j=pending.pop(0);attempt[j[0]]=attempt.get(j[0],0)+1;j[1].parent.mkdir(parents=True,exist_ok=True);log=OUT/'logs'/f'{j[0]}.log';log.parent.mkdir(parents=True,exist_ok=True);h=log.open('a');env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g),PYTHONPATH=str(REPO),PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True');p=subprocess.Popen(j[3],cwd=REPO,env=env,stdout=h,stderr=subprocess.STDOUT);running[g]=(j,p,h,time.time());print('START',g,j[0],flush=True)
  time.sleep(5)
 failed=[j[0] for j in jobs if not complete(j[1],j[2])];print(f'COMPLETE {len(jobs)-len(failed)}/{len(jobs)} failed={len(failed)}',flush=True)
if __name__=='__main__':main()
