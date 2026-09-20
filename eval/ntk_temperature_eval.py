#!/usr/bin/env python3
"""Calibrate attention temperature on one split and report on a disjoint split."""
from __future__ import annotations

import argparse, csv, gc, json, math, os, time
from pathlib import Path
import torch

from eval.checkpoint import parse_dtype, resolve_device
from eval.sparse_eval import build_packed_windows, load_model_for_deploy
from analysis.r2_calibration_probe import load_moba_eager, apply_temperature
from sparseatt import load_tokenizer

BASE = Path("/mloscratch/homes/navasard/sparse")
TOK = "/mloscratch/homes/navasard/qwen3_06b_base"
DATA = {"fineweb": BASE/"../data/fineweb_val_seed42", "pg19": BASE/"../data/pg19_ood_windows", "arxiv": BASE/"../data/arxiv_ood_windows"}
FIELDS = ["label","checkpoint","eval_len","protocol","budget","rope_scaling","rope_factor","split","tau","corpus","avg_nll","perplexity","tokens","windows"]

def apply_ntk_scaling(model, eval_len, train_len):
    alpha=max(float(eval_len)/float(train_len),1.0)
    for layer in model.model.layers:
        rope=layer.self_attn.rotary_emb
        dim=rope.dim
        base=float(rope.base)*(alpha ** (dim/(dim-2)))
        inv=1.0/(base ** (torch.arange(0,dim,2,dtype=torch.float32,device=rope.inv_freq.device)/dim))
        rope.base=base; rope.inv_freq.copy_(inv)
    return alpha

def append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True); new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as h:
        w=csv.DictWriter(h,delimiter="\t",fieldnames=FIELDS)
        if new: w.writeheader()
        w.writerow(row); h.flush(); os.fsync(h.fileno())

def seen(path):
    if not path.exists(): return set()
    with path.open(newline="") as h:
        return {(r["split"],r["corpus"],float(r["tau"])) for r in csv.DictReader(h,delimiter="\t")}

@torch.no_grad()
def score(model, windows, device, dtype):
    total=count=calls=0
    forward_seconds=0.0
    for x in windows:
        x=x[None].to(device)
        if device.type == "cuda": torch.cuda.synchronize()
        started=time.perf_counter()
        with torch.autocast(device_type=device.type,dtype=dtype,enabled=device.type=="cuda"):
            logits=model(input_ids=x,attention_mask=None)["logits"][:,:-1]
        if device.type == "cuda": torch.cuda.synchronize()
        forward_seconds += time.perf_counter()-started; calls += 1
        y=x[:,1:]
        for a in range(0,y.shape[1],512):
            b=min(a+512,y.shape[1]); total += float(torch.nn.functional.cross_entropy(logits[:,a:b].float().reshape(-1,logits.shape[-1]),y[:,a:b].reshape(-1),reduction="sum")); count += y[:,a:b].numel()
        del x,y,logits
    return total/count,count,calls,forward_seconds

def main():
    wall_started=time.perf_counter()
    p=argparse.ArgumentParser(); p.add_argument("--checkpoint",required=True); p.add_argument("--label",required=True); p.add_argument("--eval-len",type=int,required=True); p.add_argument("--protocol",choices=["dense","topk_full","topk_tight","random_full","random_tight"],required=True); p.add_argument("--windows",type=int,required=True); p.add_argument("--out",type=Path,required=True); p.add_argument("--taus",nargs="+",type=float,default=[.5,.6,.7,.75,.8,.85,.9,.95,1.,1.1,1.25,1.5,2.]); p.add_argument("--skip-cal",action="store_true"); p.add_argument("--heldout-taus",nargs="+",type=float); p.add_argument('--rope-scaling',choices=['none','ntk'],default='none');p.add_argument('--train-len',type=int,default=8192); a=p.parse_args()
    dev=resolve_device(None); dt=parse_dtype("bf16"); tok=load_tokenizer(TOK); full=a.eval_len//128; tight=max(4,full//16); budget=full if a.protocol.endswith("full") else tight
    load_started=time.perf_counter()
    if a.protocol=="dense":
        budget="dense"; model=load_model_for_deploy(checkpoint_dir=a.checkpoint,deploy_sparsity="dense",eval_len=a.eval_len,block_size=128,pattern="random",force_sparse_layers="all",mask_pool_size=1,mask_seed=42,h2o_recent=128,device=dev,dtype=dt)
    elif a.protocol.startswith("topk"):
        model=load_moba_eager(Path(a.checkpoint),int(budget),128,dev,dt)
    else:
        model=load_model_for_deploy(checkpoint_dir=a.checkpoint,deploy_sparsity=str(budget),eval_len=a.eval_len,block_size=128,pattern="random",force_sparse_layers="all",mask_pool_size=1,mask_seed=42,h2o_recent=128,device=dev,dtype=dt)
    if dev.type == "cuda": torch.cuda.synchronize()
    load_seconds=time.perf_counter()-load_started
    rope_factor=apply_ntk_scaling(model,a.eval_len,a.train_len) if a.rope_scaling=='ntk' else 1.0
    done=seen(a.out); wins={}
    windows_started=time.perf_counter()
    for c,d in DATA.items():
        allw=build_packed_windows(tokenizer=tok,eval_len=a.eval_len,dataset=None,dataset_config=None,split="train",text_column="text",max_windows=2*a.windows,cache_dir=None,pretokenized_dir=str(d)); wins[c]=(allw[:a.windows],allw[a.windows:2*a.windows])
    windows_seconds=time.perf_counter()-windows_started
    cal_calls=heldout_calls=0; cal_forward_seconds=heldout_forward_seconds=0.0
    if not a.skip_cal:
        for tau in a.taus:
            apply_temperature(model,tau); vals=[]
            for c,(cal,_) in wins.items():
                if ("cal",c,tau) in done: continue
                nll,n,calls,secs=score(model,cal,dev,dt); cal_calls += calls; cal_forward_seconds += secs; vals.append(nll); append(a.out,dict(label=a.label,checkpoint=a.checkpoint,eval_len=a.eval_len,protocol=a.protocol,budget=budget,rope_scaling=a.rope_scaling,rope_factor=rope_factor,split="cal",tau=tau,corpus=c,avg_nll=nll,perplexity=math.exp(nll),tokens=n,windows=len(cal))); print("CAL",a.label,a.eval_len,a.protocol,tau,c,math.exp(nll),flush=True)
        # Re-read complete calibration rows so preemption-safe resumes select correctly.
        pool={t:[] for t in a.taus}
        with a.out.open(newline="") as h:
            for r in csv.DictReader(h,delimiter="\t"):
                if r["split"]=="cal": pool[float(r["tau"])].append((float(r["avg_nll"]), int(r.get("tokens",0))))
        chosen=min((sum(n*t for n,t in v)/max(sum(t for _,t in v),1),t) for t,v in pool.items() if len(v)==len(DATA))[1]
        heldout_taus = a.heldout_taus or [1.0, chosen]
    else:
        heldout_taus = a.heldout_taus or [1.0]
    for tau in dict.fromkeys(heldout_taus):
        apply_temperature(model,tau)
        for c,(_,hold) in wins.items():
            if ("heldout",c,tau) in done: continue
            nll,n,calls,secs=score(model,hold,dev,dt); heldout_calls += calls; heldout_forward_seconds += secs; append(a.out,dict(label=a.label,checkpoint=a.checkpoint,eval_len=a.eval_len,protocol=a.protocol,budget=budget,rope_scaling=a.rope_scaling,rope_factor=rope_factor,split="heldout",tau=tau,corpus=c,avg_nll=nll,perplexity=math.exp(nll),tokens=n,windows=len(hold))); print("HELDOUT",a.label,a.eval_len,a.protocol,tau,c,math.exp(nll),flush=True)
    timing={"wall_total_s":time.perf_counter()-wall_started,"model_load_compile_s":load_seconds,"window_load_s":windows_seconds,"cal_forward_calls":cal_calls,"cal_forward_seconds":cal_forward_seconds,"cal_seconds_per_forward":cal_forward_seconds/max(cal_calls,1),"heldout_forward_calls":heldout_calls,"heldout_forward_seconds":heldout_forward_seconds,"total_forward_calls":cal_calls+heldout_calls,"total_forward_seconds":cal_forward_seconds+heldout_forward_seconds,"total_seconds_per_forward":(cal_forward_seconds+heldout_forward_seconds)/max(cal_calls+heldout_calls,1)}
    print("TIMING_JSON",json.dumps(timing,sort_keys=True),flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()

if __name__=="__main__": main()
