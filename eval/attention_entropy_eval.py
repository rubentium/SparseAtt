#!/usr/bin/env python3
import argparse,csv,hashlib,json,os
from pathlib import Path
import torch
from eval.checkpoint import parse_dtype,resolve_device
from eval.sparse_eval import build_packed_windows,load_model_for_deploy
from analysis.r2_calibration_probe import apply_temperature
from sparseatt import load_tokenizer

BASE=Path('/mloscratch/homes/navasard/sparse'); TOK='/mloscratch/homes/navasard/qwen3_06b_base'
DATA={'arxiv':BASE.parent/'data/arxiv_ood_windows','fineweb':BASE.parent/'data/fineweb_val_seed42','pg19':BASE.parent/'data/pg19_ood_windows'}
FIELDS=['label','checkpoint','eval_len','corpus','window','tau','layer','query_position','key_count','entropy','normalized_entropy','git_rev','evaluator_sha256']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--label',required=True);p.add_argument('--eval-len',type=int,required=True);p.add_argument('--tau-star',type=float,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--probe-queries',type=int,default=16);a=p.parse_args()
 dev=resolve_device(None);dt=parse_dtype('bf16');tok=load_tokenizer(TOK)
 model=load_model_for_deploy(checkpoint_dir=a.checkpoint,deploy_sparsity='dense',eval_len=a.eval_len,block_size=128,pattern='random',force_sparse_layers='all',mask_pool_size=1,mask_seed=42,h2o_recent=128,device=dev,dtype=dt)
 for layer in model.model.layers:layer.self_attn.entropy_probe_queries=a.probe_queries
 windows=[]
 for corpus,path in DATA.items():
  ww=build_packed_windows(tokenizer=tok,eval_len=a.eval_len,dataset=None,dataset_config=None,split='train',text_column='text',max_windows=4,cache_dir=None,pretokenized_dir=str(path))
  for i,x in enumerate(ww[2:4]):windows.append((corpus,i,x))
 rev=os.popen(f'git -C {BASE/"SparseAtt"} rev-parse HEAD').read().strip();code_sha=sha(__file__);rows=[]
 for tau in dict.fromkeys([1.0,a.tau_star]):
  apply_temperature(model,tau)
  for corpus,wi,x in windows:
   ids=x[None].to(dev)
   with torch.no_grad(),torch.autocast(device_type=dev.type,dtype=dt,enabled=dev.type=='cuda'):
    model.model(input_ids=ids,attention_mask=None)
   for li,layer in enumerate(model.model.layers):
    for pos,nkeys,entropy in layer.self_attn.last_entropy_probe:
     rows.append(dict(label=a.label,checkpoint=a.checkpoint,eval_len=a.eval_len,corpus=corpus,window=wi,tau=tau,layer=li,query_position=pos,key_count=nkeys,entropy=entropy,normalized_entropy=entropy/max(torch.log(torch.tensor(float(nkeys))).item(),1e-12),git_rev=rev,evaluator_sha256=code_sha))
   del ids
 a.out.parent.mkdir(parents=True,exist_ok=True)
 with a.out.open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=FIELDS,delimiter='\t');w.writeheader();w.writerows(rows)
 print(json.dumps({'rows':len(rows),'windows':len(windows),'taus':list(dict.fromkeys([1.0,a.tau_star])),'out':str(a.out)}),flush=True)

if __name__=='__main__':main()
