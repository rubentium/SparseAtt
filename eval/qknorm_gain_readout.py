#!/usr/bin/env python3
import csv,json,math
from pathlib import Path
import torch

ROOT=Path('/mloscratch/homes/navasard/sparse/SparseAtt')
MAN=ROOT/'analysis/PAPER_EVAL_RESULTS_CANONICAL_MANIFEST_20260914.json'
OUT=ROOT/'eval/results/MECHANISM_CONTROLS_20260917/qknorm_gain_readout'

def endpoints():
    data=json.loads(MAN.read_text())['canonical']; want={'365M':set(range(42,48)),'1.2B':{42,70,71,72},'3B':{42}}
    found={}
    for r in data:
        key=(r['size'],int(r['seed']),r['arm'])
        if r['size'] in want and int(r['seed']) in want[r['size']] and r['arm'] in ('dense','mixed'):
            found.setdefault(key,set()).add(r['checkpoint'])
    out={}
    for size,seeds in want.items():
        for seed in seeds:
            for arm in ('dense','mixed'):
                ps=found.get((size,seed,arm),set())
                # Canonical endpoint paths should collapse to one; prefer final expected step.
                step={'365M':'checkpoint-44000','1.2B':'checkpoint-50462','3B':'checkpoint-100000'}[size]
                ps={p for p in ps if p.endswith(step)}
                if len(ps)!=1:raise RuntimeError(f'{size} {seed} {arm}: {sorted(ps)}')
                out[(size,seed,arm)]=Path(next(iter(ps)))
    return out

def load_gains(ck):
    state=torch.load(ck/'model.pt',map_location='cpu',weights_only=True)
    if isinstance(state,dict) and 'model' in state:state=state['model']
    layers={}
    for k,v in state.items():
        if k.endswith('.self_attn.q_norm.weight'):
            i=int(k.split('.layers.')[1].split('.')[0]);layers.setdefault(i,{})['q']=v.float()
        elif k.endswith('.self_attn.k_norm.weight'):
            i=int(k.split('.layers.')[1].split('.')[0]);layers.setdefault(i,{})['k']=v.float()
    if not layers or any(set(v)!={'q','k'} for v in layers.values()):raise RuntimeError(f'incomplete gains {ck}')
    return layers

def main():
    OUT.mkdir(parents=True,exist_ok=True); eps=endpoints(); rows=[]; cache={}
    for (size,seed,arm),ck in sorted(eps.items()):
        gains=load_gains(ck)
        for layer,g in sorted(gains.items()):
            q,k=g['q'],g['k']; prod=q*k
            rows.append(dict(size=size,seed=seed,arm=arm,checkpoint=str(ck),layer=layer,dim=q.numel(),q_mean=q.mean().item(),k_mean=k.mean().item(),q_rms=q.square().mean().sqrt().item(),k_rms=k.square().mean().sqrt().item(),qk_product_mean=prod.mean().item(),qk_product_rms=prod.square().mean().sqrt().item()))
    fields=list(rows[0]);
    with (OUT/'qknorm_layers.tsv').open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=fields,delimiter='\t');w.writeheader();w.writerows(rows)
    by={(r['size'],r['seed'],r['arm']):[] for r in rows}
    for r in rows:by[(r['size'],r['seed'],r['arm'])].append(r)
    summary=[]
    for size,seed in sorted({(r['size'],r['seed']) for r in rows}):
        d=by[(size,seed,'dense')];m=by[(size,seed,'mixed')]
        dm=sum(r['qk_product_mean'] for r in d)/len(d);mm=sum(r['qk_product_mean'] for r in m)/len(m)
        dr=sum(r['qk_product_rms'] for r in d)/len(d);mr=sum(r['qk_product_rms'] for r in m)/len(m)
        summary.append(dict(size=size,seed=seed,dense_product_mean=dm,mixed_product_mean=mm,mixed_over_dense_mean=mm/dm,dense_product_rms=dr,mixed_product_rms=mr,mixed_over_dense_rms=mr/dr,implied_tau_mean=mm/dm))
    with (OUT/'qknorm_pair_summary.tsv').open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(summary[0]),delimiter='\t');w.writeheader();w.writerows(summary)
    lines=['# QK-normalization gain readout','', 'The effective learned multiplicative logit gain is summarized from the elementwise product `q_norm.weight * k_norm.weight`. These 128-dimensional gains are shared across attention heads, not separate per-head parameters.','', '|Tier|Seed|Mixed/Dense mean product|Mixed/Dense RMS product|Implied τ ratio|','|---|---:|---:|---:|---:|']
    for r in summary:lines.append(f"|{r['size']}|{r['seed']}|{r['mixed_over_dense_mean']:.5f}|{r['mixed_over_dense_rms']:.5f}|{r['implied_tau_mean']:.5f}|")
    (OUT/'QKNORM_GAIN_READOUT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'pairs':len(summary),'layers':len(rows),'out':str(OUT)}))

if __name__=='__main__':main()
