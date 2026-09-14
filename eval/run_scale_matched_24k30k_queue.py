#!/usr/bin/env python3
import csv
import os
import subprocess
import time
from pathlib import Path

ROOT = Path('/mloscratch/homes/navasard/sparse/SparseAtt')
BASE = Path('/mloscratch/homes/navasard/sparse')
PYTHON = '/mloscratch/homes/navasard/conda/bin/python'
TOKENIZER = '/mloscratch/homes/navasard/qwen3_06b_base'
INVENTORY = ROOT / 'analysis/PAPER_CHECKPOINT_INVENTORY.tsv'
OUT = ROOT / 'eval/results/SCALE_MATCHED_24K30K_20260831'
LOGS = OUT / 'logs'
DATASETS = {
    'fineweb': '/mloscratch/homes/navasard/data/fineweb_val_seed42',
    'pg19': '/mloscratch/homes/navasard/data/pg19_ood_windows',
    'arxiv': '/mloscratch/homes/navasard/data/arxiv_ood_windows',
}
LEGACY_1P2B = {
    '1p2b_legacy_dense': '/mloscratch/homes/navasard/sparse/checkpoints/run_20260523_215035/checkpoint-46000',
    '1p2b_legacy_mixed_seed42': '/mloscratch/homes/navasard/sparse/checkpoints/l8k1_2b_mixed/run_20260715_234103/checkpoint-50462',
    '1p2b_legacy_mixed_seed43': '/mloscratch/homes/navasard/sparse/checkpoints/l8k1_2b_mixed_seed43/run_20260720_185617/checkpoint-50462',
    '1p2b_legacy_fixed50': '/mloscratch/homes/navasard/sparse/checkpoints/run_20260618_175928/checkpoint-46000',
    '1p2b_legacy_resampled50': '/mloscratch/homes/navasard/sparse/checkpoints/run_20260527_053212/checkpoint-46000',
    '1p2b_legacy_resampled65': '/mloscratch/homes/navasard/sparse/checkpoints/run_20260609_063834/checkpoint-46000',
}

CURRENT_1P2B = {
    '1p2b_dense_seed70': '/mloscratch/homes/navasard/sparse/checkpoints/l8k1p2b_dense_seed70/run_20260823_043810/checkpoint-50462',
    '1p2b_mixed_seed70': '/mloscratch/homes/navasard/sparse/checkpoints/l8k1p2b_mixed_seed70/run_20260822_210107/checkpoint-48962',
    '1p2b_dense_seed71': '/mloscratch/homes/navasard/sparse/checkpoints/l8k1p2b_dense_seed71/run_20260823_140253/checkpoint-50462',
    '1p2b_mixed_seed71': '/mloscratch/homes/navasard/sparse/checkpoints/l8k1p2b_mixed_seed71/run_20260826_175205/checkpoint-50462',
}

THREE_B = {
    '3b_dense': '/mloscratch/homes/navasard/sparse/checkpoints/l8k3b_dense_60b/run_20260720_074219/checkpoint-100000',
    '3b_mixed': '/mloscratch/homes/navasard/sparse/checkpoints/l8k3b_mixed_60b/run_20260722_084223/checkpoint-100000',
}

def primary_365m():
    found = []
    with INVENTORY.open() as f:
        for row in csv.DictReader(f, delimiter='\t'):
            if row['group'] != 'primary_365m':
                continue
            family = row['family']
            if 'dense' not in family and 'mixed' not in family:
                continue
            tag = family.replace('l8k365m_', '365m_')
            if tag == '365m_dense':
                tag = '365m_dense_seed42'
            found.append((tag, row['absolute_path']))
    return sorted(found)

def valid(path):
    try:
        return sum(1 for line in path.open() if line.strip()) >= 6
    except FileNotFoundError:
        return False

def add_phase(jobs, phase, models, eval_len, topk, max_windows):
    for tag, checkpoint in models:
        if not (Path(checkpoint) / 'model.pt').exists():
            raise FileNotFoundError(checkpoint)
        for dataset, data_path in DATASETS.items():
            output = OUT / phase / f'ppl_{eval_len}_topk_{tag}_{dataset}.tsv'
            jobs.append((phase, tag, dataset, checkpoint, output, eval_len, topk, max_windows, data_path))

def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    jobs = []
    add_phase(jobs, 'phase1_365m_30k', primary_365m(), 30720, [240,120,60,30,15], 12)
    add_phase(jobs, 'phase2_1p2b_24k', sorted({**LEGACY_1P2B, **CURRENT_1P2B}.items()), 24576, [192,96,48,24,12], 16)
    add_phase(jobs, 'phase3_mixed71_30k', [('1p2b_mixed_seed71', CURRENT_1P2B['1p2b_mixed_seed71'])], 30720, [240,120,60,30,15], 12)
    add_phase(jobs, 'phase4_3b_24k', sorted(THREE_B.items()), 24576, [192,96,48,24,12], 16)
    pending = [job for job in jobs if not valid(job[4])]
    print(f'QUEUE total={len(jobs)} pending={len(pending)}', flush=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONUSERBASE='/mloscratch/homes/navasard/pylibs', HF_HOME='/mloscratch/homes/navasard/hf_cache', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', TORCHINDUCTOR_CACHE_DIR='/mloscratch/homes/navasard/.cache/torchinductor')
    failures=[]
    for index, job in enumerate(pending, 1):
        phase, tag, dataset, checkpoint, output, eval_len, topk, max_windows, data_path = job
        output.parent.mkdir(parents=True, exist_ok=True)
        name=f'{phase}__{tag}__{dataset}'
        log=LOGS / f'{name}.log'
        cmd=[PYTHON, '-m', 'eval.moba_eval', '--mode', 'ppl', '--checkpoint', checkpoint, '--tokenizer-path', TOKENIZER, '--label', tag, '--top-k', *map(str,topk), '--eval-len', str(eval_len), '--block-size', '128', '--batch-size', '1', '--pretokenized-dir', data_path, '--max-windows', str(max_windows), '--device', 'cuda', '--dtype', 'bf16', '--tsv-output', str(output)]
        print(f'[{index}/{len(pending)}] START {name}', flush=True)
        start=time.time()
        with log.open('w') as handle:
            rc=subprocess.run(cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT).returncode
        ok=rc==0 and valid(output)
        print(f'[{index}/{len(pending)}] {"OK" if ok else "FAIL"} {name} sec={time.time()-start:.1f}', flush=True)
        if not ok: failures.append(name)
    print(f'DONE ok={len(pending)-len(failures)} fail={len(failures)} failures={failures}', flush=True)
    return 1 if failures else 0

if __name__ == '__main__':
    raise SystemExit(main())
