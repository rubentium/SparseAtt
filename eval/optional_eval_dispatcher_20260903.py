#!/usr/bin/env python3
"""Resumable dispatcher for the optional paper-completion evaluations."""
import argparse, json, os, shutil, subprocess, time
from pathlib import Path

BASE = Path("/mloscratch/homes/navasard/sparse")
REPO = BASE / "SparseAtt"
CKROOT = BASE / "checkpoints"
PY = "/mloscratch/homes/navasard/conda/bin/python3.13"
TOK = "/mloscratch/homes/navasard/qwen3_06b_base"
DATA = "/mloscratch/homes/navasard/sparse/eval_data"
OUT = Path(os.environ.get("OPTIONAL_EVAL_OUTPUT_DIR", str(REPO / "eval/results/OPTIONAL_COMPLETE_20260903")))
LB_TASKS = ["2wikimqa", "hotpotqa", "multifieldqa_en", "musique", "narrativeqa", "passage_retrieval_en", "qasper"]
BENCH = [("arc_challenge",0),("arc_challenge",25),("mmlu",0),("mmlu",5),("hellaswag",0),("hellaswag",10),("wikitext",0),("gsm8k",5)]

def ck(directory, step):
    found = sorted((CKROOT/directory).glob(f"run_*/checkpoint-{step}"))
    return found[-1] if found else CKROOT/f"MISSING-{directory}-{step}"

def checkpoints():
    x={}
    for arm in ("dense","mixed"):
        for seed in range(42,48):
            directory = ("l8k365m_dense" if arm=="dense" else "l8k365m_mixed_seed42") if seed==42 else f"l8k365m_{arm}_seed{seed}"
            x[f"365m_{arm}_s{seed}"] = ck(directory,44000)
    for arm in ("dense","mixed"):
        for seed in (70,71,72):
            step = 48962 if (arm,seed)==("mixed",70) else 50462
            x[f"1p2b_{arm}_s{seed}"] = ck(f"l8k1p2b_{arm}_seed{seed}",step)
    x["3b_dense"] = Path("/mloscratch/homes/navasard/sparse/checkpoints/l8k3b_dense_60b/run_20260720_074219/checkpoint-100000")
    x["3b_mixed"] = Path("/mloscratch/homes/navasard/sparse/checkpoints/l8k3b_mixed_60b/run_20260722_084223/checkpoint-100000")
    return x

def final_current_checkpoints():
    """Final paper endpoints; deliberately excludes invalid pre-repair Mixed-70."""
    return {
        "1p2b_dense_s70": CKROOT/"l8k1p2b_dense_seed70"/"run_20260823_043810"/"checkpoint-50462",
        "1p2b_mixed_s70_repaired": CKROOT/"l8k1p2b_mixed_seed70_repaired"/"run_20260909_054557"/"checkpoint-50462",
        "1p2b_dense_s71": CKROOT/"l8k1p2b_dense_seed71"/"run_20260823_140253"/"checkpoint-50462",
        "1p2b_mixed_s71": CKROOT/"l8k1p2b_mixed_seed71"/"run_20260826_175205"/"checkpoint-50462",
        "1p2b_dense_s72_repaired": CKROOT/"l8k1p2b_dense_seed72_repaired"/"run_20260906_repair_from9250"/"checkpoint-50462",
        "1p2b_mixed_s72": CKROOT/"l8k1p2b_mixed_seed72"/"run_20260827_071551"/"checkpoint-50462",
    }

def add_lb(jobs,label,path,tasks):
    for task in tasks:
        d=OUT/"longbench"/label/task; marker=d/"complete.json"
        cmd=[PY,"eval/longbench_eval.py","--checkpoint",str(path),"--tokenizer-path",TOK,"--label",label,"--data-root",str(BASE/"eval_data/longbench"),"--tasks",task,"--max-context","8192","--device","cuda","--dtype","bf16","--hf-export-dir",str(OUT/"hf_exports"/label),"--output-dir",str(d),"--completion-marker",str(marker)]
        jobs.append((f"lb_{label}_{task}",marker,cmd))

def add_bench(jobs,label,path,specs):
    for task,shots in specs:
        d=OUT/"downstream"/label; out=d/f"{task}_{shots}shot.json"
        cmd=[PY,"-m","eval.run_benchmarks","--checkpoints",str(path),"--label",label,"--tokenizer-path",TOK,"--data-dir",DATA,"--tasks",task,"--fewshot",str(shots),"--device","cuda","--dtype","bf16","--batch-size","1","--hf-export-dir",str(OUT/"hf_exports"/label),"--output",str(out),"--tsv-output",str(d/f"{task}_{shots}shot.tsv")]
        jobs.append((f"bench_{label}_{task}_{shots}",out,cmd))

def build(suite):
    c=checkpoints(); jobs=[]
    if suite in ("final-longbench", "final-downstream"):
        current=final_current_checkpoints()
        if suite == "final-longbench":
            for label,path in current.items(): add_lb(jobs,label,path,LB_TASKS)
            for arm in ("dense","mixed"): add_lb(jobs,f"365m_{arm}_s47",c[f"365m_{arm}_s47"],LB_TASKS)
            for label in ("3b_dense","3b_mixed"): add_lb(jobs,label,c[label],["hotpotqa","musique","passage_retrieval_en"])
        else:
            for label,path in current.items(): add_bench(jobs,label,path,BENCH)
            for arm in ("dense","mixed"):
                add_bench(jobs,f"365m_{arm}_s47",c[f"365m_{arm}_s47"],BENCH)
                for seed in range(42,47): add_bench(jobs,f"365m_{arm}_s{seed}",c[f"365m_{arm}_s{seed}"],[('gsm8k',5)])
            for label in ("3b_dense","3b_mixed"): add_bench(jobs,label,c[label],[('hellaswag',0),('hellaswag',10),('wikitext',0)])
    if suite in ("longbench-ready","dense72"):
        if suite=="longbench-ready":
            for label in ("365m_dense_s47","365m_mixed_s47"): add_lb(jobs,label,c[label],LB_TASKS)
            for arm in ("dense","mixed"):
                for seed in (70,71): add_lb(jobs,f"1p2b_{arm}_s{seed}",c[f"1p2b_{arm}_s{seed}"],LB_TASKS)
            add_lb(jobs,"1p2b_mixed_s72",c["1p2b_mixed_s72"],LB_TASKS)
            add_lb(jobs,"3b_dense",c["3b_dense"],["hotpotqa","musique","passage_retrieval_en"])
            add_lb(jobs,"3b_mixed",c["3b_mixed"],["hotpotqa","musique","passage_retrieval_en"])
        else: add_lb(jobs,"1p2b_dense_s72",c["1p2b_dense_s72"],LB_TASKS)
    if suite in ("downstream-ready","dense72"):
        if suite=="downstream-ready":
            for arm in ("dense","mixed"):
                for seed in range(42,47): add_bench(jobs,f"365m_{arm}_s{seed}",c[f"365m_{arm}_s{seed}"],[('gsm8k',5)])
                add_bench(jobs,f"365m_{arm}_s47",c[f"365m_{arm}_s47"],BENCH)
                for seed in (70,71): add_bench(jobs,f"1p2b_{arm}_s{seed}",c[f"1p2b_{arm}_s{seed}"],BENCH)
            add_bench(jobs,"1p2b_mixed_s72",c["1p2b_mixed_s72"],BENCH)
            for label in ("3b_dense","3b_mixed"): add_bench(jobs,label,c[label],[('hellaswag',0),('hellaswag',10),('wikitext',0)])
        else: add_bench(jobs,"1p2b_dense_s72",c["1p2b_dense_s72"],BENCH)
    return jobs

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--suite",choices=["longbench-ready","downstream-ready","dense72","final-longbench","final-downstream"],required=True); ap.add_argument("--gpus",default="0"); ap.add_argument("--include-3b",action="store_true"); ap.add_argument("--exclude-3b",action="store_true"); ap.add_argument("--wait",action="store_true"); a=ap.parse_args()
    jobs=build(a.suite)
    if a.include_3b: jobs=[j for j in jobs if "3b_" in j[0]]
    if a.exclude_3b: jobs=[j for j in jobs if "3b_" not in j[0]]
    if a.wait:
        while any("MISSING" in str(value) for _,_,cmd in jobs for value in cmd):
            time.sleep(300)
            jobs=build(a.suite)
    missing=sorted({cmd[cmd.index("--checkpoint")+1] for _,_,cmd in jobs if "--checkpoint" in cmd and not Path(cmd[cmd.index("--checkpoint")+1]).exists()})
    print(f"suite={a.suite} jobs={len(jobs)} missing_ckpts={len(missing)}",flush=True)
    if missing: print("\n".join(missing),flush=True); raise SystemExit(2)
    gpus=[int(x) for x in a.gpus.split(',')]; pending=[j for j in jobs if not (j[1].is_file() and j[1].stat().st_size>0)]; running={}; attempts={}
    while pending or running:
        for g,(j,p,h,t0) in list(running.items()):
            if p.poll() is None and time.time()-t0<10800: continue
            if p.poll() is None: p.kill()
            h.close(); ok=p.returncode==0 and j[1].is_file() and j[1].stat().st_size>0
            print("DONE",g,j[0],p.returncode,ok,flush=True); del running[g]
            if not ok and attempts[j[0]]<2: pending.append(j)
        for g in gpus:
            if g in running or not pending: continue
            j=pending.pop(0); attempts[j[0]]=attempts.get(j[0],0)+1; j[1].parent.mkdir(parents=True,exist_ok=True); log=OUT/"logs"/f"{j[0]}.log"; log.parent.mkdir(parents=True,exist_ok=True); h=log.open('a'); env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g),PYTHONPATH=str(REPO),HF_HOME=str(BASE/'hf_cache'),TOKENIZERS_PARALLELISM='false'); p=subprocess.Popen(j[2],cwd=REPO,env=env,stdout=h,stderr=subprocess.STDOUT); running[g]=(j,p,h,time.time()); print("START",g,j[0],flush=True)
        time.sleep(5)
    failed=[j[0] for j in jobs if not (j[1].is_file() and j[1].stat().st_size>0)]; print(f"COMPLETE {len(jobs)-len(failed)}/{len(jobs)} failed={len(failed)}",flush=True)

if __name__=='__main__': main()
