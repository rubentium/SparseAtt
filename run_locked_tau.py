#!/usr/bin/env python3
"""Run one locked-suite checkpoint/variant with all requested tau values."""
import argparse, csv, hashlib, json, os, subprocess, tempfile
from pathlib import Path

def sha256_file(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--label',required=True); p.add_argument('--variant',required=True); p.add_argument('--length',type=int,required=True); p.add_argument('--n-keys',type=int,required=True); p.add_argument('--repeats',type=int,required=True); p.add_argument('--topk',required=True); p.add_argument('--taus',required=True); p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); repo=Path('/mloscratch/homes/navasard/sparse/SparseAtt'); py='/mloscratch/homes/navasard/conda/bin/python3.13'; tok='/mloscratch/homes/navasard/qwen3_06b_base'; rev=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    a.out.parent.mkdir(parents=True,exist_ok=True); rows=[]
    with tempfile.TemporaryDirectory(prefix='locked_tau_') as td:
      tmp=Path(td)/'all_taus.tsv'
      taus=a.taus.split(',')
      cmd=[py,'eval/moba_eval.py','--mode','ruler','--checkpoint',a.checkpoint,'--tokenizer-path',tok,'--label',a.label,'--top-k',*a.topk.split(','),'--task','niah_multikey','--depths','0.1','0.3','0.5','0.7','0.9','--n-per-depth','40','--n-keys',str(a.n_keys),'--value-width','1','--evidence-repeats',str(a.repeats),'--batch-size','1','--eval-len',str(a.length),'--taus',*taus,'--tsv-output',str(tmp)]
      subprocess.run(cmd,cwd=repo,check=True)
      with tmp.open() as f:
        for r in csv.DictReader(f,delimiter='\t'):
          r['git_rev']=rev; r['example_file_sha256']='UNAVAILABLE_SEPARATE_FILE__deterministic_moba_generator'; rows.append(r)
    fields=['label','checkpoint','task','deploy_topk','budget_fraction','depth','exact_match','token_acc','n','tau','git_rev','example_file_sha256']
    with a.out.open('w',newline='') as f:
      w=csv.DictWriter(f,fieldnames=fields,delimiter='\t'); w.writeheader(); w.writerows({k:r.get(k,'') for k in fields} for r in rows)
    meta={'git_rev':rev,'checkpoint':a.checkpoint,'variant':a.variant,'example_file_sha256':'UNAVAILABLE_SEPARATE_FILE__deterministic_moba_generator','example_generator':'eval/moba_eval.py','rows':len(rows)}
    a.out.with_suffix('.metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__': main()
