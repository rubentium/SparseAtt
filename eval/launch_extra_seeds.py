import os, subprocess, time

ROOT = '/mloscratch/homes/navasard/sparse/SparseAtt'
PY = '/mloscratch/homes/navasard/conda/bin/python3.13'
TOK = '/mloscratch/homes/navasard/qwen3_06b_base'
OUT = ROOT + '/eval/results/P4_EXTRA_SEEDS_20260901'
os.makedirs(OUT, exist_ok=True)
jobs = []

def add(name, cmd, out):
    if not os.path.exists(out) or os.path.exists(out + '.inprogress'): jobs.append((name, cmd))

def retrieval(size, arm, seed, ck, task):
    out = f'{OUT}/{task}_{size}_{arm}_seed{seed}_24576.tsv'
    script = 'eval/passkey_eval.py' if task == 'passkey' else 'eval/ruler_eval.py'
    cmd = [PY, script]
    if task != 'passkey': cmd += ['--task', task]
    cmd += ['--checkpoint', ck, '--label', f'{size}_{arm}_seed{seed}_24576',
            '--tokenizer-path', TOK, '--deploy-sparsity', 'dense', '192', '96', '48', '24', '12',
            '--depths', '0.1', '0.3', '0.5', '0.7', '0.9', '--n-per-depth', '100',
            '--batch-size', '1', '--eval-len', '24576', '--block-size', '128',
            '--mask-mode', 'resampled', '--device', 'cuda', '--tsv-output', out]
    add(f'{task}_{size}_{arm}_seed{seed}', cmd, out)

def ppl(size, arm, seed, ck, ctx, ds):
    out = f'{OUT}/ppl_{size}_{arm}_seed{seed}_{ctx}_{ds}.tsv'
    cmd = [PY, '-m', 'eval.sparse_eval', '--checkpoints', ck, '--tokenizer-path', TOK,
           '--deploy-sparsity', 'dense', '192', '96', '48', '24', '12', '--eval-len', str(ctx),
           '--block-size', '128', '--mask-mode', 'resampled', '--pretokenized-dir',
           '/mloscratch/homes/navasard/data/' + ds, '--max-windows', '16', '--mask-seed', '1234',
           '--batch-size', '1', '--tsv-output', out]
    add(f'ppl_{size}_{arm}_seed{seed}_{ctx}_{ds}', cmd, out)

ck = {
44: ('/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_dense_seed44/run_20260722_223953/checkpoint-44000', '/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_mixed_seed44/run_20260722_221755/checkpoint-44000'),
45: ('/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_dense_seed45/run_20260722_221755/checkpoint-44000', '/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_mixed_seed45/run_20260722_223953/checkpoint-44000'),
46: ('/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_dense_seed46/run_20260722_223953/checkpoint-44000', '/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_mixed_seed46/run_20260722_223953/checkpoint-44000'),
47: ('/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_dense_seed47/run_20260820_031247/checkpoint-44000', '/mloscratch/homes/navasard/sparse/checkpoints/l8k365m_mixed_seed47/run_20260820_031812/checkpoint-44000')}
for s, (d, m) in ck.items():
    for arm, c in [('dense', d), ('mixed', m)]:
        for task in ['passkey', 'niah_multikey', 'niah_multivalue', 'vt']:
            retrieval('365m', arm, s, c, task)
for arm, c in [('dense', '/mloscratch/homes/navasard/sparse/checkpoints/l8k1p2b_dense_seed71/run_20260823_140253/checkpoint-50462'), ('mixed', '/mloscratch/homes/navasard/sparse/checkpoints/l8k1p2b_mixed_seed71/run_20260826_175205/checkpoint-50462')]:
    for ctx in [16384, 30720]:
        for ds in ['fineweb_val_seed42', 'pg19_ood_windows', 'arxiv_ood_windows']:
            ppl('1p2b', arm, 71, c, ctx, ds)
    for task in ['passkey', 'niah_multikey', 'niah_multivalue', 'vt']:
        retrieval('1p2b', arm, 71, c, task)
print('jobs', len(jobs), flush=True)
if os.environ.get('EVAL_ONLY_365'):
    jobs = [(n,c) for n,c in jobs if n.startswith(('passkey_365m','niah_multikey_365m','niah_multivalue_365m','vt_365m'))]
    print('filtered_365_jobs', len(jobs), flush=True)
if os.environ.get('EVAL_ONLY_1P2B'):
    jobs = [(n,c) for n,c in jobs if n.startswith(('ppl_1p2b','passkey_1p2b','niah_multikey_1p2b','niah_multivalue_1p2b','vt_1p2b'))]
    print('filtered_1p2b_jobs', len(jobs), flush=True)
gpus = [int(x) for x in os.environ.get('EVAL_GPUS', '0').split(',')]
running = {}
while jobs or running:
    for g in list(running):
        p, lf, n = running[g]
        if p.poll() is not None:
            lf.close(); print('DONE', g, n, p.returncode, flush=True); del running[g]
    for g in gpus:
        if g in running or not jobs: continue
        n, cmd = jobs.pop(0); lf = open(f'{OUT}/log_{n}_{g}.txt', 'a')
        p = subprocess.Popen(cmd, cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g)), stdout=lf, stderr=subprocess.STDOUT)
        running[g] = (p, lf, n); print('START', g, n, flush=True)
    time.sleep(5)
print('ALL_DONE', flush=True)
