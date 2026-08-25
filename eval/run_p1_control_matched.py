import argparse,os,subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
BASE=Path("/mloscratch/homes/navasard/sparse"); REPO=BASE/"SparseAtt"; PYTHON="/mloscratch/homes/navasard/conda/bin/python3.13"; TOKENIZER="Qwen/Qwen3-0.6B"; DATA=BASE.parent/"data"
CHECKPOINTS={"static42":"l8k365m_static_nrb35_seed42","static45":"l8k365m_static_nrb35_seed45","static43":"l8k365m_static_nrb35_seed43","resampled42":"l8k365m_resampled_nrb35_seed42","resampled45":"l8k365m_resampled_nrb35_seed45","resampled46":"l8k365m_resampled_nrb35_seed46","resampled47":"l8k365m_resampled_nrb35_seed47","resampled43":"l8k365m_resampled_nrb35_seed43","static44":"l8k365m_static_nrb35_seed44","resampled44":"l8k365m_resampled_nrb35_seed44","static46":"l8k365m_static_nrb35_seed46","static47":"l8k365m_static_nrb35_seed47"}
CORPORA={"arxiv":DATA/"arxiv_ood_windows","fineweb":DATA/"fineweb_val_seed42","pg19":DATA/"pg19_ood_windows"}
SPANS={8192:((64,31,16,8,4),48),12288:((96,48,24,12,6),32),16384:((128,64,32,16,8),24),24576:((192,96,48,24,12),16)}
def ckpt(f):
 m=list((BASE/"checkpoints"/f).glob("run_*/checkpoint-44000")); return m[0] if len(m)==1 else None
def complete(p):
 try:
  with p.open() as h:return sum(1 for _ in h)-1==5
 except:return False
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--gpus",default="0,1,2,3,4");ap.add_argument("--output",default="eval/results/P1_CONTROL_MATCHED_20260822");a=ap.parse_args();root=REPO/a.output;root.mkdir(parents=True,exist_ok=True);jobs=[]
 for tag,f in CHECKPOINTS.items():
  c=ckpt(f)
  if c:
   for L,(lad,w) in SPANS.items():
    for co,d in CORPORA.items():
     p=root/tag/f"ppl_{tag}_{L}_{co}.tsv";cmd=[PYTHON,"eval/moba_eval.py","--mode","ppl","--checkpoint",str(c),"--tokenizer-path",str(TOKENIZER),"--label",tag,"--top-k",*map(str,lad),"--eval-len",str(L),"--block-size","128","--batch-size","1","--pretokenized-dir",str(d),"--max-windows",str(w),"--tsv-output",str(p)];jobs.append((tag,L,co,p,cmd))
 pend=[j for j in jobs if not complete(j[3])];print(f"jobs={len(jobs)} pending={len(pend)}",flush=True);g=[int(x) for x in a.gpus.split(",")]
 def run(x):
  i,(tag,L,co,p,cmd)=x;env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g[i%len(g)]),PYTHONPATH=str(REPO));p.parent.mkdir(parents=True,exist_ok=True)
  with p.with_suffix(".log").open("w") as h:rc=subprocess.run(cmd,cwd=REPO,env=env,stdout=h,stderr=subprocess.STDOUT).returncode
  if rc or not complete(p):raise RuntimeError(f"{tag} {L} {co} rc={rc}")
 with ThreadPoolExecutor(max_workers=len(g)) as ex:
  for f in [ex.submit(run,(i,j)) for i,j in enumerate(pend)]:f.result()
 print("all matched control evaluations complete",flush=True)
if __name__=="__main__":main()
