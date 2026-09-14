import os, subprocess, time
ROOT='/mloscratch/homes/navasard/sparse/SparseAtt'; PY='/mloscratch/homes/navasard/conda/bin/python3.13'
TOK='/mloscratch/homes/navasard/qwen3_06b_base'; OUT=ROOT+'/eval/results/P4_MATCHED_GAPS_20260901'; os.makedirs(OUT,exist_ok=True)
jobs=[]
def ppl(name,ck,ctx,ds):
 out=f'{OUT}/ppl_{name}_{ctx}_{ds}.tsv'
 if not os.path.exists(out) or os.path.exists(out + '.inprogress'): jobs.append((name,[PY,'-m','eval.sparse_eval','--checkpoints',ck,'--tokenizer-path',TOK,'--deploy-sparsity','dense','192','96','48','24','12','--eval-len',str(ctx),'--block-size','128','--mask-mode','resampled','--pretokenized-dir','/mloscratch/homes/navasard/data/'+ds,'--max-windows','16','--mask-seed','1234','--batch-size','1','--tsv-output',out]))
def ret(name,ck,ctx,kind):
 out=f'{OUT}/{kind}_{name}_{ctx}.tsv'
 if os.path.exists(out) and os.path.getsize(out)>0 and not os.path.exists(out+'.inprogress'): return
 base=[PY,'eval/passkey_eval.py' if kind=='passkey' else 'eval/ruler_eval.py','--checkpoint',ck,'--label',f'{name}_{ctx}','--tokenizer-path',TOK,'--deploy-sparsity','dense','192','96','48','24','12','--depths','0.1','0.3','0.5','0.7','0.9','--n-per-depth','100','--batch-size','1','--eval-len',str(ctx),'--block-size','128','--mask-mode','resampled','--device','cuda','--tsv-output',out]
 if kind!='passkey': base[2:2]=['--task',kind]
 jobs.append((name,base))
d365='/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_dense_seed43/run_20260722_221755/checkpoint-44000'; m365='/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_mixed_seed43/run_20260719_234149/checkpoint-44000'
d12='/mloscratch/homes/navasard/sparse/checkpoints/l8k1p2b_dense_seed70/run_20260823_043810/checkpoint-50462'; m12='/mloscratch/homes/navasard/sparse/checkpoints/l8k1p2b_mixed_seed70/run_20260822_210107/checkpoint-48962'
d3='/mloscratch/homes/navasard/sparse/checkpoints/l8k3b_dense_60b/run_20260720_074219/checkpoint-100000'; m3='/mloscratch/homes/navasard/sparse/checkpoints/l8k3b_mixed_60b/run_20260722_084223/checkpoint-100000'
for arm,ck in [('dense',d12),('mixed',m12)]:
 for ctx in [16384,30720]:
  for ds in ['fineweb_val_seed42','pg19_ood_windows','arxiv_ood_windows']: ppl(f'1p2b_{arm}_seed70',ck,ctx,ds)
for size,(a,b) in {'365m':(d365,m365),'1p2b':(d12,m12),'3b':(d3,m3)}.items():
 for arm,ck in [('dense',a),('mixed',b)]:
  for kind in ['passkey','niah_multikey','niah_multivalue','vt']: ret(f'{size}_{arm}',ck,24576,kind)
jobs=[j for j in jobs if j[0] in ('1p2b_dense','1p2b_mixed')]; print('safe_1p2b_retrieval',len(jobs),flush=True)
sl=os.environ.get('EVAL_SLICE','')
if sl:
 a,b=map(int,sl.split(':')); jobs=jobs[a:b]; print('slice',a,b,'jobs',len(jobs),flush=True)
ix=os.environ.get('EVAL_INDICES','')
if ix:
 alljobs=jobs; jobs=[alljobs[int(i)] for i in ix.split(',') if i]; print('indices',ix,'jobs',len(jobs),flush=True)
gpus=[int(x) for x in os.environ.get('EVAL_GPUS','0').split(',')]
pending=list(jobs); running={}
while pending or running:
 for g in list(running):
  p,lf,nm=running[g]
  if p.poll() is not None: lf.close(); print('DONE',g,nm,p.returncode,flush=True); del running[g]
 for g in gpus:
  if g in running or not pending: continue
  nm,cmd=pending.pop(0); lf=open(f'{OUT}/logs_{nm}_{g}.log','a'); p=subprocess.Popen(cmd,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g)),stdout=lf,stderr=subprocess.STDOUT); running[g]=(p,lf,nm); print('START',g,nm,flush=True)
 time.sleep(5)
print('ALL_DONE',flush=True)
