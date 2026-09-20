#!/usr/bin/env python3
import argparse,csv,os,subprocess,time
from pathlib import Path

BASE=Path('/mloscratch/homes/navasard/sparse')
REPO=BASE/'SparseAtt'
OUT=REPO/'eval/results/MECHANISM_CONTROLS_20260917/temperature_dense'
PY='/mloscratch/homes/navasard/conda/bin/python3.13'

def one(pattern):
    paths=sorted((BASE/'checkpoints').glob(pattern))
    paths=[p for p in paths if p.is_dir()]
    if len(paths)!=1: raise RuntimeError(f'{pattern}: {paths}')
    return paths[0]

models={}
models['dense_s42']=one('l8k365m_dense/run_*/checkpoint-44000')
for seed in range(43,48): models[f'dense_s{seed}']=one(f'l8k365m_dense_seed{seed}/run_*/checkpoint-44000')
for seed in range(42,48):
    models[f'static_s{seed}']=one(f'l8k365m_static_nrb35_seed{seed}/run_*/checkpoint-44000')
    models[f'resampled_s{seed}']=one(f'l8k365m_resampled_nrb35_seed{seed}/run_*/checkpoint-44000')
for seed in range(42,47):
    models[f'dropout_s{seed}']=one(f'l8k365m_dense_dropout_p28_seed{seed}/run_*/checkpoint-44000')
    models[f'ropectl_s{seed}']=one(f'l8k365m_dense_ropectl_a1p0_seed{seed}/run_*/checkpoint-44000')

def complete(path):
    if not path.exists(): return False
    try:
        rr=list(csv.DictReader(path.open(),delimiter='\t'))
        cal={(r['corpus'],r['tau']) for r in rr if r['split']=='cal'}
        held={(r['corpus'],r['tau']) for r in rr if r['split']=='heldout'}
        return len(cal)==39 and all((c,'1.0') in held for c in ('arxiv','fineweb','pg19'))
    except Exception:return False

def main():
    p=argparse.ArgumentParser();p.add_argument('--length',type=int,choices=[8192,30720],required=True);p.add_argument('--gpus',required=True);a=p.parse_args()
    windows=8 if a.length==8192 else 2
    jobs=[]
    for label,ck in models.items():
        out=OUT/f'{label}_L{a.length}.tsv'
        cmd=[PY,'-m','eval.temperature_protocol_eval_20260906','--checkpoint',str(ck),'--label',label,'--eval-len',str(a.length),'--protocol','dense','--windows',str(windows),'--out',str(out)]
        if not complete(out):jobs.append((label,cmd,out))
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
    gpus=a.gpus.split(','); running={}; env=dict(os.environ,PYTHONPATH=str(REPO),PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    print(f'JOBS {len(jobs)} length={a.length}',flush=True)
    while jobs or running:
        for gpu,(job,proc,handle) in list(running.items()):
            if proc.poll() is None:continue
            handle.close();print('DONE',gpu,job[0],proc.returncode,complete(job[2]),flush=True);del running[gpu]
        for gpu in gpus:
            if gpu in running or not jobs:continue
            job=jobs.pop(0);handle=(OUT/'logs'/f'{job[0]}_L{a.length}.log').open('a');proc=subprocess.Popen(job[1],cwd=REPO,env=dict(env,CUDA_VISIBLE_DEVICES=gpu),stdout=handle,stderr=subprocess.STDOUT);running[gpu]=(job,proc,handle);print('START',gpu,job[0],flush=True)
        time.sleep(3)

if __name__=='__main__':main()
