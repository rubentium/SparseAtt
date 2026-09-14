import os, subprocess, time

ROOT='/mloscratch/homes/navasard/sparse/SparseAtt'; PY='/mloscratch/homes/navasard/conda/bin/python3.13'
TOK='/mloscratch/homes/navasard/qwen3_06b_base'; OUT=ROOT+'/eval/results/P4_A100_SAFE_20260901'
os.makedirs(OUT,exist_ok=True); jobs=[]
def add(name,cmd,out):
    if not os.path.exists(out) or os.path.exists(out + '.inprogress'): jobs.append((name,cmd))
def ppl(tag,ck):
  for ds in ['fineweb_val_seed42','pg19_ood_windows','arxiv_ood_windows']:
    out=f'{OUT}/{tag}_24576_{ds}.tsv'; add(tag+'_'+ds,[PY,'-m','eval.sparse_eval','--checkpoints',ck,'--tokenizer-path',TOK,'--deploy-sparsity','dense','192','96','48','24','12','--eval-len','24576','--block-size','128','--mask-mode','resampled','--pretokenized-dir','/mloscratch/homes/navasard/data/'+ds,'--max-windows','16','--mask-seed','1234','--batch-size','1','--tsv-output',out],out)
ck365={44:('l8k365m_dense_seed44/run_20260722_223953','l8k365m_mixed_seed44/run_20260722_221755'),45:('l8k365m_dense_seed45/run_20260722_221755','l8k365m_mixed_seed45/run_20260722_223953'),46:('l8k365m_dense_seed46/run_20260722_223953','l8k365m_mixed_seed46/run_20260722_223953'),47:('l8k365m_dense_seed47/run_20260820_031247','l8k365m_mixed_seed47/run_20260820_031812')}
for s,(d,m) in ck365.items():
  for arm,rel in [('dense',d),('mixed',m)]: ppl(f'365m_{arm}_seed{s}',f'/mloscratch/homes/navasard/sparse/checkpoints/{rel}/checkpoint-44000')
for s,arms in [(70,('l8k1p2b_dense_seed70/run_20260823_043810/checkpoint-49000','l8k1p2b_mixed_seed70/run_20260822_210107/checkpoint-48962')),(71,('l8k1p2b_dense_seed71/run_20260823_140253/checkpoint-50462','l8k1p2b_mixed_seed71/run_20260826_175205/checkpoint-50462'))]:
  for arm,rel in [('dense',arms[0]),('mixed',arms[1])]:
    for ds in ['fineweb_val_seed42','pg19_ood_windows','arxiv_ood_windows']:
      out=f'{OUT}/1p2b_{arm}_seed{s}_16384_{ds}.tsv'; add(f'1p2b_{arm}_seed{s}_16384_{ds}',[PY,'-m','eval.sparse_eval','--checkpoints','/mloscratch/homes/navasard/sparse/checkpoints/'+rel,'--tokenizer-path',TOK,'--deploy-sparsity','dense','192','96','48','24','12','--eval-len','16384','--block-size','128','--mask-mode','resampled','--pretokenized-dir','/mloscratch/homes/navasard/data/'+ds,'--max-windows','16','--mask-seed','1234','--batch-size','1','--tsv-output',out],out)
print('SAFE_JOBS',len(jobs),flush=True)
gpus=[int(x) for x in os.environ.get('EVAL_GPUS','0,1,2,3,4').split(',')]; running={}
while jobs or running:
  for g,(p,lf,n,started) in list(running.items()):
    if p.poll() is not None: lf.close(); print('DONE',g,n,p.returncode,flush=True); del running[g]
    elif time.time()-started>3600: p.kill(); lf.close(); print('TIMEOUT_SKIP',g,n,flush=True); del running[g]
  for g in gpus:
    if g in running or not jobs: continue
    n,cmd=jobs.pop(0); lf=open(f'{OUT}/log_{n}_{g}.txt','a'); p=subprocess.Popen(cmd,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g)),stdout=lf,stderr=subprocess.STDOUT); running[g]=(p,lf,n,time.time()); print('START',g,n,flush=True)
  time.sleep(5)
print('ALL_DONE',flush=True)
