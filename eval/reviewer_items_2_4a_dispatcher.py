#!/usr/bin/env python3
import argparse,csv,hashlib,json,os,subprocess,time
from pathlib import Path
BASE=Path('/mloscratch/homes/navasard/sparse'); REPO=BASE/'SparseAtt'; ROOT=REPO/'eval/results/REVIEWER_CLOSURES_20260916'; PY='/mloscratch/homes/navasard/conda/bin/python3.13'; TOK='/mloscratch/homes/navasard/qwen3_06b_base'
T2={
 '365m_dense_s43':BASE/'checkpoints/l8k365m_dense_seed43/run_20260722_221755/checkpoint-44000','365m_mixed_s43':BASE/'checkpoints/l8k365m_mixed_seed43/run_20260719_234149/checkpoint-44000',
 '365m_dense_s44':BASE/'checkpoints/l8k365m_dense_seed44/run_20260722_223953/checkpoint-44000','365m_mixed_s44':BASE/'checkpoints/l8k365m_mixed_seed44/run_20260722_221755/checkpoint-44000',
 '365m_dense_s45':BASE/'checkpoints/l8k365m_dense_seed45/run_20260722_221755/checkpoint-44000','365m_mixed_s45':BASE/'checkpoints/l8k365m_mixed_seed45/run_20260722_223953/checkpoint-44000',
 '365m_dense_s46':BASE/'checkpoints/l8k365m_dense_seed46/run_20260722_223953/checkpoint-44000','365m_mixed_s46':BASE/'checkpoints/l8k365m_mixed_seed46/run_20260722_223953/checkpoint-44000',
 '365m_dense_s47':BASE/'checkpoints/l8k365m_dense_seed47/run_20260820_031247/checkpoint-44000','365m_mixed_s47':BASE/'checkpoints/l8k365m_mixed_seed47/run_20260820_031812/checkpoint-44000',
 '1p2b_dense_s70':BASE/'checkpoints/l8k1p2b_dense_seed70/run_20260823_043810/checkpoint-50462','1p2b_mixed_s70':BASE/'checkpoints/l8k1p2b_mixed_seed70_repaired/run_20260909_054557/checkpoint-50462',
 '1p2b_dense_s71':BASE/'checkpoints/l8k1p2b_dense_seed71/run_20260823_140253/checkpoint-50462','1p2b_mixed_s71':BASE/'checkpoints/l8k1p2b_mixed_seed71/run_20260826_175205/checkpoint-50462',
 '1p2b_dense_s72':BASE/'checkpoints/l8k1p2b_dense_seed72_repaired/run_20260906_repair_from9250/checkpoint-50462','1p2b_mixed_s72':BASE/'checkpoints/l8k1p2b_mixed_seed72/run_20260827_071551/checkpoint-50462'}
CORE={'1p2b_dense_s70','1p2b_mixed_s70','1p2b_dense_s71','1p2b_mixed_s71','1p2b_dense_s72','1p2b_mixed_s72','3b_dense_s42','3b_mixed_s42'}
T4={**{k:v for k,v in T2.items() if k in CORE or k.startswith('365m_')},'3b_dense_s42':BASE/'checkpoints/l8k3b_dense_60b/run_20260720_074219/checkpoint-100000','3b_mixed_s42':BASE/'checkpoints/l8k3b_mixed_60b/run_20260722_084223/checkpoint-100000'}
def sha_dir(p):
  h=hashlib.sha256(); p=Path(p)
  for f in sorted(x for x in p.rglob('*') if x.is_file()): h.update(str(f.relative_to(p)).encode()); h.update(hashlib.sha256(f.read_bytes()).digest())
  return h.hexdigest()
def tasks(include_optional=False):
  out=[]
  for lab,ck in T2.items():
   for L,n in ((8192,8),(16384,4),(30720,2)):
    proto='topk_tight'; k=max(4,(L//128)//16)
    fn=ROOT/'topk_tight'/f'{lab}_L{L}_cal_heldout.tsv'; cmd=[PY,'eval/temperature_protocol_eval_20260906.py','--checkpoint',str(ck),'--label',lab,'--eval-len',str(L),'--protocol',proto,'--windows',str(n),'--out',str(fn)]
    out.append((f't2_{lab}_L{L}',cmd,fn,'t2'))
  for lab,ck in T4.items():
   if lab.startswith('365m_') and not include_optional: continue
   out.append((f't4_{lab}_onekey16k', [PY,'run_locked_tau.py','--checkpoint',str(ck),'--label',f'p4a_{lab}_onekey_16k_r3','--variant','onekey_16k_r3','--length','16384','--n-keys','1','--repeats','3','--topk','128,32','--taus','1.0,0.90','--out',str(ROOT/'locked_tau'/f'{lab}_onekey_16k_r3.tsv')], ROOT/'locked_tau'/f'{lab}_onekey_16k_r3.tsv','t4'))
   if lab.startswith('365m_') and include_optional:
    for variant,nk,rp in (('onekey_8k_r1',1,1),('twokey_8k_r1',2,1)):
     out.append((f't4_{lab}_{variant}',[PY,'run_locked_tau.py','--checkpoint',str(ck),'--label',f'p4a_{lab}_{variant}','--variant',variant,'--length','8192','--n-keys',str(nk),'--repeats',str(rp),'--topk','64,16','--taus','1.0,0.95','--out',str(ROOT/'locked_tau'/f'{lab}_{variant}.tsv')],ROOT/'locked_tau'/f'{lab}_{variant}.tsv','t4'))
  return out
def complete(job):
  path=job[2]
  if not path.exists() or path.stat().st_size == 0: return False
  try:
   with path.open(newline='') as f: rows=list(csv.DictReader(f,delimiter='\t'))
   if job[3]=='t2':
    cal={(r['corpus'],r['tau']) for r in rows if r.get('split')=='cal'}
    held={(r['corpus'],r['tau']) for r in rows if r.get('split')=='heldout'}
    return len(cal)==39 and all((c,'1.0') in held for c in ('arxiv','fineweb','pg19'))
   return len(rows)==20 and {r.get('tau') for r in rows}=={'1.0','0.9'}
  except Exception: return False
def main():
 p=argparse.ArgumentParser(); p.add_argument('--gpus',required=True); p.add_argument('--role',choices=['h100','a10080','a10040'],required=True); p.add_argument('--optional',action='store_true'); a=p.parse_args(); jobs=tasks(a.optional)
 if a.role=='h100': jobs=[j for j in jobs if ('1p2b_' in j[0] or '3b_' in j[0])]
 elif a.role=='a10080': jobs=[j for j in jobs if j[0].startswith('t2_365m_')]
 else: jobs=[j for j in jobs if j[0].startswith('t4_365m_')]
 jobs=[j for j in jobs if not complete(j)]
 log=ROOT/'closure_queue.log'; ROOT.mkdir(parents=True,exist_ok=True); running={}; g=a.gpus.split(','); env=dict(os.environ,PYTHONPATH=str(REPO));
 print('JOBS',len(jobs),flush=True)
 while jobs or running:
  for gpu,(j,pr,h) in list(running.items()):
   if pr.poll() is None: continue
   h.close(); print('DONE',gpu,j[0],pr.returncode,flush=True); del running[gpu]
  for gpu in g:
   if gpu in running or not jobs: continue
   j=jobs.pop(0); j[2].parent.mkdir(parents=True,exist_ok=True); h=(ROOT/'logs'/f'{j[0]}.log').open('a'); pr=subprocess.Popen(j[1],cwd=REPO,env=dict(env,CUDA_VISIBLE_DEVICES=gpu),stdout=h,stderr=subprocess.STDOUT); running[gpu]=(j,pr,h); print('START',gpu,j[0],flush=True)
  time.sleep(5)
if __name__=='__main__': main()
