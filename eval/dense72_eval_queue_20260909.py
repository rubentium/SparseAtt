"""Dense72 repaired endpoint: dense paper suite, resumable per job."""
import csv, json, os, subprocess, time, fcntl
from pathlib import Path
R=Path('/mloscratch/homes/navasard/sparse/SparseAtt')
O=Path(os.environ.get('EVAL_OUTPUT_DIR', str(R/'eval/results/DENSE72_REPAIRED_20260909')))
P='/mloscratch/homes/navasard/conda/bin/python3.13'
C=os.environ.get('EVAL_CHECKPOINT','/mloscratch/homes/navasard/sparse/checkpoints/l8k1p2b_dense_seed72_repaired/run_20260906_repair_from9250/checkpoint-50462')
LABEL=os.environ.get('EVAL_LABEL','1p2b_dense_s72_repaired')
T='/mloscratch/homes/navasard/qwen3_06b_base'
DEP=['0.1','0.3','0.5','0.7','0.9']
jobs=[]
def add(name,cmd,need=5,dep=None):
 jobs.append(dict(name=name,cmd=cmd,need=need,dep=dep,out=str(O/(name+'.tsv'))))
def calpath(L): return O/f'cal_{L}.tsv'
for L,w in [(8192,48),(16384,24),(24576,16),(30720,16)]:
 for corpus,folder in [('fineweb','fineweb_val_seed42'),('pg19','pg19_ood_windows'),('arxiv','arxiv_ood_windows')]:
  add(f'ppl_{L}_{corpus}',[P,'-m','eval.sparse_eval','--checkpoints',C,'--tokenizer-path',T,'--deploy-sparsity','dense','--eval-len',str(L),'--block-size','128','--mask-mode','resampled','--pretokenized-dir','/mloscratch/homes/navasard/data/'+folder,'--max-windows',str(w),'--batch-size','1'],1)
for L,w in [(8192,8),(16384,4),(24576,3),(30720,2)]:
 add(f'cal_{L}',[P,'eval/temperature_protocol_eval_20260906.py','--checkpoint',C,'--label',LABEL,'--eval-len',str(L),'--protocol','dense','--windows',str(w)],42)
for L in [8192,16384,24576,30720]:
 modes=[('tau1','1')]+([('tau08','.8'),('tau085','.85')] if L==30720 else [])+([('selected','SELECTED')] if L in (8192,30720) else [])
 for mode,tau in modes:
  for task in ['passkey','niah_multikey','niah_multivalue','vt']:
   name=f'retr_{L}_{task}_{mode}'
   cmd=[P,'eval/passkey_temperature_eval_20260906.py' if task=='passkey' else 'eval/ruler_eval.py','--checkpoint',C,'--label',name,'--tokenizer-path',T,'--deploy-sparsity','dense','--depths',*DEP,'--n-per-depth','100','--batch-size','1','--eval-len',str(L),'--block-size','128','--mask-mode','resampled','--example-seed','0','--sampling-seed','0','--device','cuda','--attention-temperature',tau]
   if task!='passkey': cmd+=['--task',task]
   add(name,cmd,5,str(calpath(L)) if mode=='selected' else None)
for task in ['passkey','niah_multikey']:
 for mode,tau in [('tau1','1'),('selected','SELECTED')]:
  name=f'gen_30720_{task}_{mode}'
  add(name,[P,'eval/temperature_generation_eval_20260907.py','--checkpoint',C,'--label',name,'--task',task,'--tokenizer-path',T,'--eval-len','30720','--attention-temperature',tau,'--depths',*DEP,'--n-per-depth','5','--example-seed','0','--device','cuda'],25,str(calpath(30720)) if mode=='selected' else None)
for L,w in [(8192,24),(16384,12),(24576,8),(30720,8)]:
 add(f'diag_{L}',[P,'eval/dense_diagnostic_eval_20260906.py','--checkpoint',C,'--label',LABEL,'--eval-len',str(L),'--max-windows',str(w),'--position-out',str(O/f'position_{L}.tsv')],27 if L==8192 else 30)
def rows(path):
 try:
  with open(path) as f:return list(csv.DictReader(f,delimiter='\t'))
 except OSError:return []
def valid(j):
 ok=len(rows(j['out']))>=j['need']
 if j['name'].startswith('diag_'):ok=ok and len(rows(O/('position_'+j['name'][5:]+'.tsv')))>=24
 return ok
def tau(path):
 vals={}
 for r in rows(path):
  if r['split']=='cal':vals.setdefault(float(r['tau']),[]).append(float(r['avg_nll']))
 return str(min((sum(v)/3,t) for t,v in vals.items() if len(v)==3)[1])
def main():
 O.mkdir(parents=True,exist_ok=True)
 lock=open(O/'queue.lock','w'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 (O/'manifest.json').write_text(json.dumps(jobs,indent=2))
 running={}; attempted=set()
 print('TOTAL',len(jobs),flush=True)
 while True:
  for gpu,(j,p,h) in list(running.items()):
   if p.poll() is None:continue
   h.close(); print('DONE',j['name'],p.returncode,valid(j),flush=True); del running[gpu]
  for gpu in range(int(os.environ.get('EVAL_GPU_COUNT','4'))):
   if gpu in running:continue
   j=next((j for j in jobs if j['name'] not in attempted and not valid(j) and (not j['dep'] or len(rows(j['dep']))>=42)),None)
   if j is None:continue
   attempted.add(j['name']); cmd=list(j['cmd'])
   if j['dep']:cmd=[tau(j['dep']) if x=='SELECTED' else x for x in cmd]
   cmd+=['--out' if j['name'].startswith(('cal_','diag_')) else '--tsv-output',j['out']]
   h=open(O/(j['name']+'.log'),'a')
   env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),USER='navasard',LOGNAME='navasard',PYTHONPATH=str(R),PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
   running[gpu]=(j,subprocess.Popen(cmd,cwd=R,env=env,stdout=h,stderr=subprocess.STDOUT),h)
   print('START',gpu,j['name'],flush=True)
  if not running:break
  time.sleep(5)
 print('COMPLETE',sum(valid(j) for j in jobs),'/',len(jobs),'INCOMPLETE',[j['name'] for j in jobs if not valid(j)],flush=True)
if __name__=='__main__':main()
