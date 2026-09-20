"""Conservative, reproducible canonicalization; reads results, never evaluates models."""
import ast, collections, csv, datetime, hashlib, json, math, re
from pathlib import Path

ROOT=Path('/mloscratch/homes/navasard/sparse/SparseAtt')
RES=ROOT/'eval/results'
DEST=ROOT/'analysis'
ARCHIVE=DEST/'PAPER_EVAL_RESULTS_COMPENDIUM_20260914_RESUMED.md'
OUT=DEST/'PAPER_EVAL_RESULTS_COMPENDIUM_20260917_CANONICAL.md'
MAN=DEST/'PAPER_EVAL_RESULTS_CANONICAL_MANIFEST_20260917.json'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
before=sha(ARCHIVE)
# Reuse only the audited endpoint classifier, never run the old report generator.
tree=ast.parse((ROOT/'scripts/build_paper_eval_compendium.py').read_text())
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='cohort')
exec(compile(ast.Module(body=[node],type_ignores=[]),'<cohort>','exec'))
SEEDS={'365M':list(range(42,48)),'1.2B':[42,70,71,72],'3B':[42]}
EXCLUDED=re.compile(r'/l8k1p2b_mixed_seed70/[^/]+/checkpoint-48962/?$')
def dump(x): return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False)
def cell(x): return str(x).replace('|','\\|').replace('\n',' ')
def table(h,rr): return '\n'.join(['|'+'|'.join(map(cell,h))+'|','|'+'|'.join(['---']*len(h))+'|']+['|'+'|'.join(map(cell,r))+'|' for r in rr])+'\n'
def numeric(v):
 try:return math.isfinite(float(v))
 except:return False
def getcp(r): return r.get('checkpoint',r.get('checkpoint_path',r.get('ckpt','')))
BOUNDED_CROSS_CHECKPOINTS={
 '1p2b_dense_s71':'/mloscratch/homes/navasard/sparse/checkpoints/l8k1p2b_dense_seed71/run_20260823_140253/checkpoint-50462',
 '1p2b_mixed_s71':'/mloscratch/homes/navasard/sparse/checkpoints/l8k1p2b_mixed_seed71/run_20260826_175205/checkpoint-50462',
 '3b_dense':'/mloscratch/homes/navasard/sparse/checkpoints/l8k3b_dense_60b/run_20260720_074219/checkpoint-100000',
 '3b_mixed':'/mloscratch/homes/navasard/sparse/checkpoints/l8k3b_mixed_60b/run_20260722_084223/checkpoint-100000',
}
def recover_bounded_cross_row(rel,r):
 """Restore dispatcher-stated metadata for one underspecified, audited campaign."""
 prefix='BOUNDED_TEMPERATURE_VALIDATION_20260907/retrieval_cross/'
 if not rel.startswith(prefix):return r
 parts=rel.split('/')
 if len(parts)!=4 or parts[2] not in BOUNDED_CROSS_CHECKPOINTS:
  raise ValueError('unexpected bounded cross result path: '+rel)
 m=re.fullmatch(r'L30720_(passkey|niah_multikey|niah_multivalue|vt)_tau(0\.8|0\.85|1)\.tsv',parts[3])
 if not m:raise ValueError('unexpected bounded cross filename: '+rel)
 # The result TSV has only a checkpoint basename (or task); the dispatcher
 # supplies this exact endpoint and all protocol settings. Do not generalize
 # this recovery to results outside this named campaign.
 out=dict(r)
 out.update(checkpoint=BOUNDED_CROSS_CHECKPOINTS[parts[2]],task=m.group(1),
            deploy_sparsity='dense',tau=m.group(2),eval_len='30720',
            block_size='128',mask_mode='resampled',n_per_depth='100',
            batch_size='1',example_seed='0',sampling_seed='0',
            checkpoint_provenance='eval/bounded_temperature_validation_dispatcher_20260907.py:MODELS',
            protocol_provenance='eval/bounded_temperature_validation_dispatcher_20260907.py:teacher-forced cross-temperature battery')
 return out
def classify(cp):
 if not cp.startswith('/') or EXCLUDED.search(cp):return None
 return cohort(cp,'')
def deployment(r):
 if r.get('protocol_provenance'):
  return ('true_dense','eval/passkey_temperature_eval_20260906.py' if r.get('task')=='passkey' else 'eval/ruler_eval.py')
 if 'deploy_topk' in r:return ('moba_topk_temperature' if r.get('tau') else 'moba_topk','eval/moba_eval.py')
 if r.get('protocol','').startswith('topk'):
  return ('moba_topk_temperature','eval/temperature_protocol_eval_20260906.py')
 if r.get('selector'):return (r['selector'],'eval/selector_eval.py')
 if 'deploy_sparsity' in r:
  return ('true_dense' if r['deploy_sparsity']=='dense' else 'random_sparse','eval/sparse_eval.py' if 'perplexity' in r else 'eval/passkey_eval.py or eval/ruler_eval.py')
 if 'tau' in r:return ('true_dense_temperature','eval/temperature_protocol_eval_20260906.py')
 return ('unspecified','unspecified')
def length(r,p):
 for k in ('eval_len','eval_length','context_length','seq_len','max_context'):
  if r.get(k):return r[k]
 m=re.search(r'(8192|16384|24576|30720)',p)
 if m:return m[1]
 m=re.search(r'(?:_|/)(8|16|24|30)k',p)
 return str(int(m[1])*1024) if m else 'UNRECORDED'
def dataset(r,p):
 if r.get('dataset',r.get('corpus','')):return r.get('dataset',r.get('corpus'))
 for c,d in [('fineweb','fineweb_val_seed42'),('pg19','pg19_ood_windows'),('arxiv','arxiv_ood_windows')]:
  if c in p.lower():return '/mloscratch/homes/navasard/data/'+d+' [inferred from filename]'
 return 'UNRECORDED'
METRICS={'perplexity','avg_nll','exact_match','token_acc','accuracy','score','realized_block_density','loss','correct','n_correct','stderr','token_accuracy','em','entropy','normalized_entropy'}
IGNORE={'checkpoint','checkpoint_path','ckpt','label','model','model_name','training','train_type','arm','status','elapsed','elapsed_s','seconds','elapsed_sec','wall_time','tokens_per_second','peak_memory_gb','gold','prediction','prompt','answer','response','generated_text'}
sources={}; groups=collections.defaultdict(list); excluded=collections.Counter(); configs={}; parse_errors=[]
MECHANISM_PREFIX='MECHANISM_CONTROLS_20260917/'
qknorm_provenance=[]
for path in sorted(RES.rglob('*.tsv')):
 rel=str(path.relative_to(RES));low=rel.lower()
 if any(v in low for v in ('invalid','smoke','partial','inprogress','/generation/')) or low.startswith('selector_tradeoff'):
  excluded['invalid/smoke/partial/superseded/campaign requiring separate validation']+=1;continue
 try:
  raw=path.read_bytes(); rows=list(csv.DictReader(raw.decode('utf-8-sig').splitlines(),delimiter='\t'))
 except Exception as e:parse_errors.append([rel,str(e)]);continue
 for index,r in enumerate(rows,1):
  if None in r:excluded['malformed row']+=1;continue
  r=recover_bounded_cross_row(rel,{k:v or '' for k,v in r.items()});cp=getcp(r);co=classify(cp)
  # The September mechanism campaign deliberately evaluates fixed-control
  # checkpoints outside the Dense/Mixed headline cohort.  Admit only these
  # explicit, final 365M control endpoints; retain their true arm identity.
  if not co and rel.startswith(MECHANISM_PREFIX+'temperature_dense/'):
   m=re.fullmatch(r'(?:dense|static|resampled|dropout|ropectl)_s(4[2-7])_L(?:8192|30720)\.tsv',Path(rel).name)
   arm=Path(rel).name.split('_s',1)[0]
   if m and cp.endswith('/checkpoint-44000'):
    co=('365M',int(m.group(1)),arm)
  if not co:
   excluded['obsolete Mixed70 row' if EXCLUDED.search(cp) else 'outside explicit final main cohort or missing absolute checkpoint']+=1;continue
  if r.get('status','').lower() not in ('','success','ok','complete','completed'):excluded['failed status row']+=1;continue
  metrics={k:v for k,v in r.items() if k in METRICS and numeric(v)}
  if not metrics:continue
  if any(r.get(k) and not numeric(r[k]) for k in ('perplexity','avg_nll','exact_match','token_acc','score')):excluded['nonfinite primary metric']+=1;continue
  family='PPL' if 'perplexity' in metrics else 'Retrieval' if 'exact_match' in metrics else 'LongBench' if 'score' in metrics else 'Other'
  dep,evaluator=deployment(r)
  if 'generation_cachefixed' in rel:dep='true_dense_temperature';evaluator='eval/temperature_generation_eval_20260907.py (cache fixed)'
  # Preserve all stored nonmetric settings. Campaign and filename are provenance,
  # not proof of matching; underspecified rows receive a protocol suffix.
  meta={k:v for k,v in r.items() if k not in IGNORE|METRICS and not any(t in k.lower() for t in ('elapsed','throughput','memory','walltime','duration'))}
  meta.update(deployment=dep,evaluator=evaluator,length=length(r,rel),dataset_identity=dataset(r,rel) if family=='PPL' else r.get('task','UNRECORDED'),scoring='generated' if 'generation_cachefixed' in rel else 'teacher_forced' if family=='Retrieval' else family)
  if family=='Retrieval':
   variant=next((s for s in ('onekey_8k_r1','twokey_8k_r1','onekey_16k_r3','niah_multikey','niah_multivalue','passkey','vt') if s in rel),'UNRECORDED')
   meta['task_variant']=variant
  if rel.startswith('REVIEWER_CLOSURES_20260916/'):
   meta['source_group']='REVIEWER_CLOSURES_20260916'
  if rel.startswith(MECHANISM_PREFIX):
   meta['source_group']='MECHANISM_CONTROLS_20260917'
  if dep=='unspecified':meta['campaign']=rel.split('/')[0]
  # Unknown source code/example identities are declared, not filled with guesses.
  meta['code_revision']=r.get('code_revision',r.get('git_commit',r.get('git_rev','UNRECORDED')))
  meta['example_identity']=r.get('example_hash',r.get('examples_sha256',r.get('example_file_sha256','UNRECORDED')))
  pkey=dump(meta);pid=hashlib.sha256(pkey.encode()).hexdigest()[:16]
  sources[rel]=hashlib.sha256(raw).hexdigest()
  key=(co[0],co[1],co[2],cp,family,pid)
  groups[key].append(dict(source=rel,row=index,metrics=metrics,metadata=meta,checkpoint=cp,cohort=co))
  if cp not in configs:
   cfg=Path(cp)/'config.json'
   configs[cp]={'cohort':co,'config_sha256':sha(cfg) if cfg.exists() else None,'config':json.loads(cfg.read_text()) if cfg.exists() else {}}
# QK-gain rows are checkpoint-provenance records rather than evaluation cells.
# They are parsed and hashed separately so their evidence is still manifest-bound.
for path in sorted((RES/'MECHANISM_CONTROLS_20260917/qknorm_gain_readout').glob('*.tsv')):
    rel=str(path.relative_to(RES)); raw=path.read_bytes(); sources[rel]=hashlib.sha256(raw).hexdigest()
    try: rows=list(csv.DictReader(raw.decode('utf-8-sig').splitlines(),delimiter='\t'))
    except Exception as e: parse_errors.append([rel,str(e)]); continue
    for index,r in enumerate(rows,1):
        cp=r.get('checkpoint',''); co=classify(cp)
        if not co:
            excluded['qknorm provenance missing final checkpoint']+=1; continue
        cfg=Path(cp)/'config.json'
        if cp not in configs:
            configs[cp]={'cohort':co,'config_sha256':sha(cfg) if cfg.exists() else None,'config':json.loads(cfg.read_text()) if cfg.exists() else {}}
        qknorm_provenance.append(dict(source=rel,row=index,checkpoint=cp,cohort=co,config_sha256=configs[cp]['config_sha256'],values=r))
canonical=[];conflicts=[]
for key,rs in sorted(groups.items()):
 unique={dump(r['metrics']) for r in rs}
 item=dict(size=key[0],seed=key[1],arm=key[2],checkpoint=key[3],family=key[4],protocol_id=key[5],metadata=rs[0]['metadata'])
 if len(unique)>1:
  item['candidates']=[{'source':r['source'],'row':r['row'],'metrics':r['metrics']} for r in rs];conflicts.append(item);continue
 item.update(metrics=rs[0]['metrics'],source=rs[0]['source'],source_row=rs[0]['row'],identical_repeats=[{'source':r['source'],'row':r['row']} for r in rs[1:]])
 canonical.append(item)
print('canonical',len(canonical),'conflicts',len(conflicts),'sources',len(sources),flush=True)

# Independently preserve final harness JSON scores and complete backend configs.
harness=[]
for p in sorted(RES.rglob('*.json')):
 rel=str(p.relative_to(RES))
 if 'invalid' in rel.lower() or '/hf_exports/' in str(p) or p.stat().st_size>25000000:continue
 try:j=json.loads(p.read_text())
 except:continue
 if not isinstance(j,dict) or not isinstance(j.get('results'),list):continue
 for b in j['results']:
  if not isinstance(b,dict):continue
  cp=b.get('checkpoint','');co=classify(cp)
  if not co:continue
  lm=b.get('lm_eval_results',{});rr=lm.get('results',{})
  if not isinstance(rr,dict) or not rr:continue
  metrics={task:{k:v for k,v in vals.items() if isinstance(v,(int,float)) and math.isfinite(v)} for task,vals in rr.items() if isinstance(vals,dict)}
  harness.append(dict(source=rel,checkpoint=cp,cohort=co,metrics=metrics,config=lm.get('config',{}),fewshot=j.get('num_fewshot'),samples=lm.get('n-samples',{})))
  sources[rel]=sha(p)

mechanism_cells=[r for r in canonical if r['metadata'].get('source_group')=='MECHANISM_CONTROLS_20260917']
mechanism_conflicts=[r for r in conflicts if r['metadata'].get('source_group')=='MECHANISM_CONTROLS_20260917']
payload=dict(created=datetime.datetime.now(datetime.timezone.utc).isoformat(),archive_sha256=before,exclusion_rules=['explicit absolute canonical endpoint required',EXCLUDED.pattern,'known invalid/smoke/partial/pre-cachefix generation excluded','conflicting exact metadata repeats quarantined'],canonical=canonical,conflicts=conflicts,sources_sha256=sources,harness=harness,parse_errors=parse_errors,exclusion_counts=dict(excluded),qknorm_provenance=qknorm_provenance,ingestion_summary={'MECHANISM_CONTROLS_20260917':{'accepted_cells':len(mechanism_cells),'quarantined_conflicts':len(mechanism_conflicts),'qknorm_provenance_records':len(qknorm_provenance),'source_files':sum(k.startswith(MECHANISM_PREFIX) for k in sources)}})
MAN.write_text(json.dumps(payload,indent=2,ensure_ascii=False)+'\n')
lines=['# SparseAtt canonical evaluation compendium\n',f'Generated {payload["created"]}. Reproducible generator: `scripts/build_canonical_compendium_20260914.py`. Original evidence archive is preserved: `analysis/{ARCHIVE.name}`, SHA-256 `{before}`. Canonical machine-readable manifest: `analysis/{MAN.name}`, SHA-256 `{sha(MAN)}`. Result source paths below are relative to `eval/results/`.\n',
'## Scope and paper interpretation\n',
'This report corrects endpoint leakage and separates evaluation implementations. Its tables select explicit final checkpoints for Dense/Mixed 365M seeds 42–47, 1.2B seeds 42/70/71/72, and 3B seed 42. Old Mixed70 step 48,962 is excluded by checkpoint content even if a filename looks current. Full-budget MoBA/top-k remains its own deployment implementation. True-dense results may be compared only within identical corpus, token/window exposure, temperature and example settings. The archive remains useful for historical trajectories and controls outside these cohorts.\n',
'The corrected evidence supports describing context-extension behavior by deployment, length and corpus. It does not support a universal superiority claim or a four-seed true-dense claim solely from repaired top-k results. Scalar temperature calibration and selected-temperature generation are distinct evidence. No pooled win rate or across-seed mean from the old candidate tables is carried forward. For each comparison use the listed seeds and exact protocol; training trajectory/exposure and absent example/code metadata remain qualifications.\n',
'## Architecture and exposure\n',
'These are custom decoder-only models initialized from a Qwen3 tokenizer/config skeleton. They are trained from scratch. Dense and Mixed name training arms; deployment is an independent choice. Mixed builds a pool of causal block masks with varying numbers of random blocks.\n',
table(['Tier','Expected seeds','Endpoint step','Global batch','Context','Nominal tokens'],[['365M','42–47',44000,20,8192,44000*20*8192],['1.2B','42,70,71,72',50462,60,8192,50462*60*8192],['3B','42',100000,60,8192,100000*60*8192]]),
'Nominal exposure is step × batch × context, not proof that every historical resume processed identical examples. Serialized optimizer/data trajectories were not reread. Parameter tier names are approximate; parameter counts have not been recomputed here. Config values below are exact stored values.\n']
arch=[]
for cp,v in sorted(configs.items()):
 c=v['config'];co=v['cohort'];arch.append([*co,cp,v['config_sha256'],dump({k:c.get(k,'UNRECORDED') for k in ('hidden_size','num_hidden_layers','num_attention_heads','num_key_value_heads','intermediate_size','vocab_size','rope_theta','tie_word_embeddings')})])
lines.append(table(['Size','Seed','Arm','Checkpoint','Config SHA256','Architecture'],arch))
lines += ['## Selection and matching rules\n',
'Every canonical cell has one selected source row, an exact endpoint, and a protocol ID. Exact-string identical metric repeats retain their aliases in the manifest; differing repeats are quarantined rather than averaged or arbitrarily selected. A protocol includes all stored nonmetric fields, evaluator/deployment, exposure and task variant. Missing code revision and example hashes are explicitly UNRECORDED. Protocol IDs identify recorded settings, not certification of identical examples or code. Thus the following is recorded-metadata coverage; no row is promoted to fully verified statistical replication merely because n is complete.\n']
cov=collections.defaultdict(lambda:collections.defaultdict(set))
for r in canonical:cov[(r['size'],r['family'],r['metadata']['deployment'])][r['seed']].add(r['arm'])
lines.append('## Canonical coverage matrix\n')
lines.append(table(['Size','Family','Deployment','Seeds with Dense','Seeds with Mixed','Seeds represented in both arms (not necessarily same protocol)'],[[*k,','.join(str(s) for s,v in d.items() if 'dense' in v),','.join(str(s) for s,v in d.items() if 'mixed' in v),','.join(str(s) for s,v in d.items() if v=={'dense','mixed'})] for k,d in sorted(cov.items())]))
paired=collections.defaultdict(lambda:collections.defaultdict(dict))
for r in canonical:
 if r['family'] not in ('PPL','Retrieval'):continue
 paired[(r['size'],r['family'],r['protocol_id'])][r['seed']][r['arm']]=r
coverage=collections.Counter()
for (size,family,pid),ss in paired.items():
 n=sum(set(v)=={'dense','mixed'} for v in ss.values());coverage[(size,family,'protocols')]+=1;coverage[(size,family,'any')]+=bool(n);coverage[(size,family,'full')]+=n==len(SEEDS[size])
lines.append(table(['Size','Family','Protocol count','At least one recorded pair','All requested seeds recorded'],[[sz,fa,coverage[(sz,fa,'protocols')],coverage[(sz,fa,'any')],coverage[(sz,fa,'full')]] for sz in SEEDS for fa in ('PPL','Retrieval')]))
lines.append('## PPL by exact deployment and evaluation exposure\n\nPPL is copied at source precision. Source-row indices are one-based data rows. Dense-trained 30k seeds 70 and 71 from P4 are included. Dataset inference is explicitly marked when the TSV omits its path. One-window probes are moved to diagnostics.\n')
ppl=[r for r in canonical if r['family']=='PPL' and r['metadata'].get('windows')!='1' and not r['metadata'].get('split') and 'bin' not in r['metadata']]
for dep in sorted({r['metadata']['deployment'] for r in ppl}):
 lines.append('### '+dep+'\n')
 rr=sorted([r for r in ppl if r['metadata']['deployment']==dep],key=lambda r:(r['metadata'].get('tokens',''),r['metadata'].get('windows',''),r['size'],r['seed'],r['arm'],r['protocol_id']))
 lines.append(table(['Size','Seed','Arm','Protocol','Length','Dataset','Tokens','Windows','Budget','Tau','PPL','Source:row'],[[r['size'],r['seed'],r['arm'],r['protocol_id'],r['metadata']['length'],r['metadata']['dataset_identity'],r['metadata'].get('tokens','?'),r['metadata'].get('windows','?'),r['metadata'].get('deploy_topk',r['metadata'].get('deploy_sparsity',r['metadata'].get('budget_fraction','?'))),r['metadata'].get('tau','UNRECORDED/default inferred'),r['metrics']['perplexity'],r['source']+':'+str(r['source_row'])] for r in rr]))
lines.append('## Per-seed recorded comparisons\n\nEach line is one seed and protocol. Empty arms remain missing. Deltas and aggregate means are omitted because example/code identities are often absent. Full settings and exact values are embedded below.\n')
for size in SEEDS:
 lines.append('### '+size+'\n')
 rr=[]
 for (sz,fa,pid),ss in sorted(paired.items()):
  if sz!=size:continue
  for seed,arms in sorted(ss.items()):
   metric='perplexity' if fa=='PPL' else 'exact_match'
   rr.append([fa,pid,seed,arms.get('dense',{}).get('metrics',{}).get(metric,'MISSING'),arms.get('mixed',{}).get('metrics',{}).get(metric,'MISSING'),int(set(arms)=={'dense','mixed'})])
 lines.append(table(['Family','Protocol','Seed','Dense','Mixed','Recorded pair'],rr))
lines.append('## Selected-temperature generation and calibration\n\nCache-fixed generation validates selected-temperature generation only. The bounded cache-fixed sample has no valid tau=1 generation counterpart in its directory; pre-fix tau=1 outputs are excluded. Teacher-forced retrieval cannot establish autonomous answer generation. Tau is attention-logit temperature implemented via query normalization, not decoding temperature. Calibration rows and held-out rows retain their split below; never select tau using held-out retrieval scores.\n')
gen=[r for r in canonical if 'generation_cachefixed' in r['source']]
lines.append(table(['Source','Checkpoint','Tau','Canonical rows','Scoring'],[[s,next(r['checkpoint'] for r in gen if r['source']==s),','.join(sorted({r['metadata'].get('tau','?') for r in gen if r['source']==s})),sum(r['source']==s for r in gen),'generated; selected temperature'] for s in sorted({r['source'] for r in gen})]))
lines.append('## Full canonical numeric evidence\n\nThis section embeds each protocol and all accepted metric cells, including per-depth retrieval and temperature rows. It is self-contained for the accepted main-cohort evidence; excluded historical/control evidence remains in the immutable archive.\n')
protocols={r['protocol_id']:r['metadata'] for r in canonical if r['family']!='Other'}
for pid,meta in sorted(protocols.items()):
 lines.append('### Protocol '+pid+'\n\n`'+dump(meta)+'`\n')
 rr=[r for r in canonical if r['protocol_id']==pid]
 lines.append(table(['Size','Seed','Arm','Checkpoint','Metrics','Source:row'],[[r['size'],r['seed'],r['arm'],r['checkpoint'],dump(r['metrics']),r['source']+':'+str(r['source_row'])] for r in rr]))
lines.append('## Harness results with backend metadata\n\nHarness results are descriptive individual artifacts. No across-file or across-seed mean is asserted. Model/backend settings and few-shot conditions must match before pooling.\n')
for h in harness:
 lines.append('### '+h['source']+'\n\nCheckpoint: `'+h['checkpoint']+'`; cohort: '+dump(h['cohort'])+'; fewshot: '+str(h['fewshot'])+'; backend: `'+dump(h['config'])+'`; samples: `'+dump(h['samples'])+'`\n')
 lines.append(table(['Task','Metric','Value'],[[task,k,v] for task,d in h['metrics'].items() for k,v in d.items()]))
lines.append('## Conflicting repeated cells: unresolved\n\nThese cells are absent from canonical tables. Resolve evaluator/example provenance before selecting one. Exact values and source rows remain available here and in the manifest.\n')
lines.append(table(['Size','Seed','Arm','Checkpoint','Protocol','Candidates'],[[r['size'],r['seed'],r['arm'],r['checkpoint'],r['protocol_id'],dump(r['candidates'])] for r in conflicts]))
lines.append('## Exclusions and residual gaps\n')
lines.append(table(['Reason','Count (files for campaign filters, rows otherwise)'],sorted(excluded.items())))
lines.append('Additional unresolved gaps: missing exact example hashes/code revisions in historical TSVs; unknown deployment rows; differing evaluation windows; conflict cells; final checkpoints without a matching true-dense protocol even when full-budget top-k exists; default-temperature cache-fixed generation; verification of training exposure history. Artifact completion counts do not resolve these gaps. No new evaluations were run.\n')
lines.append('## Source SHA-256 ledger\n')
lines.append(table(['Source relative to eval/results','SHA256'],sorted(sources.items())))
OUT.write_text('\n'.join(lines))
assert sha(ARCHIVE)==before,'Archive unexpectedly changed'
assert all(not EXCLUDED.search(r['checkpoint']) for r in canonical)
assert len({(r['size'],r['seed'],r['arm'],r['checkpoint'],r['family'],r['protocol_id']) for r in canonical})==len(canonical)
for seed,prefix in [(70,'P4_MATCHED_GAPS_20260901'),(71,'P4_EXTRA_SEEDS_20260901')]:
 found={r['source'] for r in canonical if r['seed']==seed and r['arm']=='dense' and r['metadata']['deployment']=='true_dense' and r['metadata']['length']=='30720' and r['source'].startswith(prefix)}
 # A byte-identical alias can have become canonical from an earlier lexical source.
 found|={a['source'] for r in canonical for a in r['identical_repeats'] if r['seed']==seed and r['arm']=='dense' and r['metadata']['deployment']=='true_dense' and r['metadata']['length']=='30720' and a['source'].startswith(prefix)}
 assert len(found)>=3,(seed,found)
print('VERIFIED',dump({'report':str(OUT),'bytes':OUT.stat().st_size,'sha256':sha(OUT),'manifest':str(MAN),'manifest_sha256':sha(MAN),'archive_unchanged':True,'canonical_cells':len(canonical),'conflicts':len(conflicts),'harness_artifacts':len(harness)}),flush=True)
