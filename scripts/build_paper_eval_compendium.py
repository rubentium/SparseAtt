"""Read existing artifacts only; write a compact, self-contained paper evidence snapshot."""
import os, csv, json, math, re, hashlib, collections, datetime, importlib.util
from pathlib import Path
ROOT=Path('/mloscratch/homes/navasard/sparse/SparseAtt'); RES=ROOT/'eval/results'
OUT=ROOT/'analysis/PAPER_EVAL_RESULTS_COMPENDIUM_20260914_RESUMED.md'
NOW=datetime.datetime.now(datetime.timezone.utc).isoformat()
records=[]; inventory=collections.defaultdict(collections.Counter); errors=[]; paths=[]; sizes={}
for d,ds,fs in os.walk(RES):
 for f in fs:
  p=Path(d)/f; rel=str(p.relative_to(RES)); suite=rel.split('/')[0] if '/' in rel else '(root)'
  paths.append(p)
  try: size=p.stat().st_size; sizes[rel]=size
  except OSError: continue
  inventory[suite]['files']+=1; inventory[suite]['bytes']+=size
  inventory[suite][p.suffix]+=1
  if p.suffix!='.tsv':continue
  try:
   raw=p.read_bytes(); text=raw.decode('utf-8-sig'); reader=csv.DictReader(text.splitlines(),delimiter='\t'); fields=reader.fieldnames or []; rows=list(reader)
   rows=[{k:('' if v is None else v) for k,v in r.items()} for r in rows]
   if any(None in r for r in rows):errors.append((rel,'extra fields'))
   records.append(dict(path=rel,fields=fields,rows=rows,hash=hashlib.sha256(raw).hexdigest(),size=size,suite=suite))
   inventory[suite]['rows']+=len(rows)
  except Exception as e:errors.append((rel,str(e)))
print('read',len(records),'TSV files',flush=True)
def num(v):
 try:return float(v)
 except:return None
def fmt(v):
 if v is None:return '—'
 if isinstance(v,(float,int)):return f'{v:.6g}'
 s=str(v).replace('|','\\|').replace('\n',' ').replace('\r',' ')
 x=num(s)
 if x is not None and math.isfinite(x) and ('.' in s or 'e' in s.lower()):return f'{x:.6g}'
 return s
def table(headers, rows):
 return '\n'.join(['|'+'|'.join(map(fmt,headers))+'|','|'+'|'.join('---' for _ in headers)+'|']+['|'+'|'.join(map(fmt,r))+'|' for r in rows])+'\n'
def mean(rows,k):
 pairs=[(num(r.get(k)),num(r.get('n')) or 1) for r in rows];pairs=[(v,w) for v,w in pairs if v is not None and math.isfinite(v)]
 return sum(v*w for v,w in pairs)/sum(w for v,w in pairs) if pairs else None
def status(rec):
 p=rec['path'].lower(); rs=rec['rows']
 if 'invalid' in p:return 'EXCLUDED: explicitly invalid campaign'
 if 'smoke' in p:return 'SMOKE: implementation check only'
 if '/generation/' in p and p.startswith('bounded_temperature'):return 'SUPERSEDED: pre-KV-cache-fix generation'
 if 'partial' in p or 'inprogress' in p:return 'PARTIAL: not final'
 if not rs:return 'EMPTY: no result rows'
 if any(r.get('status','').lower() in ('failed','error') for r in rs):return 'MIXED/FAILED rows: use status column'
 if '48962' in p or 'seed70_mixed_48962' in p:return 'HISTORICAL: unrepaired Mixed70 endpoint'
 if 'calibration' in p or '/cal_' in p:return 'CALIBRATION: selection data, not held-out claim'
 return 'ROWS PRESENT: protocol/completeness qualification applies'
by={x['path']:x for x in records}
lines=['# SparseAtt paper evaluation evidence compendium',f'\nSnapshot started **{NOW}**. Paths below are relative to `/mloscratch/homes/navasard/sparse/SparseAtt/eval/results/`, unless prefixed with `analysis/`, `eval/`, `configs/`, or `checkpoints/`. Numeric precision is six significant digits; source SHA-256 values identify the exact TSV snapshot. This document contains the numeric evidence itself, alongside provenance, so routine paper writing does not require opening the bulk result tree.\n']
lines.append('## Reading map\n\nResumed from the prior persisted generator and September 14 snapshot; the original report remains preserved. Start with [calibration and retrieval](#calibration-and-retrieval-directly-recomputed-evidence), [dense PPL](#dense-deployment-context-extension-ppl-endpoint-rows), [seed tables](#explicit-seed-cohort-comparison-tables), and [completion checks](#expected-final-suite-checks). The [JSON appendix](#harness-json-metric-appendix) and [numeric appendix](#full-numeric-evidence-appendix) retain the evidence behind every source link. This file is intentionally several megabytes, not gigabytes: it retains numeric results while omitting bulk model/data binaries and generated prose. Tables described as candidates require protocol verification before inferential statistics; a complete archive is not the same as a complete matched factorial experiment.\n')
lines+=['## Executive interpretation\n',
'The defensible central observation is that Mixed pretraining often improves **untuned long-context deployment**, with the strongest dense-attention PPL differences at 24k–30k in the larger models. Native-context PPL and short ordinary benchmarks do not support universal superiority. Scalar attention-temperature calibration is a serious baseline: it explains much of the default-temperature PPL separation. Any stronger retrieval claim must specify task, context, temperature, scoring mode, and seed. The corrected generated-answer sample is particularly important: teacher-forced answer accuracy is not equivalent to independently generating the full answer.\n',
'This is a snapshot of an evolving archive, not a certification that every archived row is claim-ready. The complete numerical appendix preserves all structured TSV results, including explicitly quarantined experiments and failed rows; their presence is not an endorsement. Active optional jobs can add results after this timestamp. No new evaluation or training was launched to build this artifact.\n',
'## Architecture and experimental meaning\n',
'Models are trained from scratch using a Qwen3-family decoder architecture and tokenizer/config skeleton. The 365M tier has hidden size 768, 28 layers, 6 query heads and 2 KV heads; 1.2B has hidden size 1536 and 28 layers; 3B has hidden size 2304, 36 layers, 24 query heads and 8 KV heads. Exact available checkpoint configs are catalogued below. The usual trained context is 8,192 tokens; native-30k models and adaptation/annealing runs are distinct cohorts. FineWeb is the pretraining corpus; PG19 and arXiv are evaluation OOD corpora.\n',
'Training arm and deployment policy are independent axes. **Dense-trained** uses full causal attention. **Mixed-trained** uses a pool of random block masks whose number of retained random blocks varies; the common 8k mixture is {63,47,31,21,11}, block size 128, pool size 10,000. `sparseatt/sparse_attention.py::_build_mask_pool_inner` samples one NRB value per pool entry and constructs causal within-block masks. **Fixed/static** and **resampled** controls use a fixed sparsity level with different mask reuse; do not relabel either as Mixed. **Dense deployment** uses all causal attention; **random deployment** uses random retained blocks, with mask-mode and seed recorded; **top-k/MoBA deployment** selects blocks based on content. H2O, QUEST, sliding and sink-local are additional deployment policies. Nominal top-k/block fraction is not always realized causal density. Full-budget top-k rows are useful dense-equivalent controls, but retain their evaluator provenance.\n',
'Sources: `sparseatt/sparse_attention.py`, `sparseatt/model.py`, `eval/sparse_eval.py`, `eval/moba_eval.py`, `eval/selector_eval.py`, checkpoint `config.json`, and `analysis/TRAINING_CONFIG_VERIFIED.md`. `eval/moba_eval.py` currently compiles its model; historical selector runs affected by the missing-compile bug must use their repaired replacements.\n',
'## Checkpoints and training exposure\n',
'The paper endpoints are 365M Dense/Mixed seeds 42–47 at step 44,000 (seed48 and other controls are additional cohorts); 1.2B legacy seed42 and current seeds70–72 at step50,462, using repaired Mixed70 and repaired Dense72; 3B Dense/Mixed seed42 at step100,000. Never substitute the old Mixed70 checkpoint48,962 or original prematurely terminated Dense72 for the repaired endpoints. An endpoint step alone does not establish exposure; check the trajectory/config history.\n',
table(['Cohort','Global batch','Steps','Tokens/step','Nominal tokens'],[['365M original core',20,44000,163840,7208960000],['1.2B intended matched endpoint',60,50462,491520,24803082240],['3B endpoint',60,100000,491520,49152000000]]),
'The 3B `60b` directory name is historically misleading: 100,000×60×8,192 =49.152B tokens. The 365M 60-sequence claim in older notes was corrected to20. Current repaired runs were intended to restore the 1.2B exposure contract; this compendium reads checkpoint configs and result identities, not serialized optimizer tensors. `analysis/BOUNDED_TEMPERATURE_VALIDATION_AUDIT_20260907.md` records the seed71/3B exposure audit. Old `PAPER_CHECKPOINT_INVENTORY.md` is stale for the repaired endpoints.\n']
cp_paths=sorted({r.get('checkpoint',r.get('checkpoint_path','')) for x in records for r in x['rows'] if r.get('checkpoint',r.get('checkpoint_path','')).startswith('/')})
cpids={p:f'C{i:03d}' for i,p in enumerate(cp_paths,1)}
lines.append('### Exact checkpoint dictionary\n')
cprows=[]
for p,cid in cpids.items():
 cfg=Path(p)/'config.json'; desc='config unavailable';sha='—'
 if cfg.is_file():
  try:
   raw=cfg.read_bytes();j=json.loads(raw);sha=hashlib.sha256(raw).hexdigest()[:16]
   if isinstance(j,dict):
    keys=('hidden_size','num_hidden_layers','num_attention_heads','num_key_value_heads','max_position_embeddings','max_seq_length','attention_type','dense_mode','sparse_block_size','sparse_num_random_blocks','sparse_mask_pool_size','sparse_mixed_nrb_set','seed','max_steps')
    vals={k:j[k] for k in keys if k in j}
    for outer in ('model','attention','training'):
     if isinstance(j.get(outer),dict):vals.update({outer+'.'+k:j[outer][k] for k in keys if k in j[outer]})
    desc=json.dumps(vals,separators=(',',':'))
  except Exception as e:desc=str(e)
 cprows.append([cid,p,sha,desc])
lines.append(table(['ID','Checkpoint path','config SHA256 prefix','Read config metadata'],cprows))
lines += ['## Calibration and retrieval: directly recomputed evidence\n',
'Attention temperature here scales attention logits (the implementation divides each layer’s query-normalization weight by τ); it is **not decoding temperature**. Lower τ sharpens attention. A fair comparison gives both arms the same grid, selects on calibration windows, and reports held-out PPL. Do not pool unequal corpus/window sets or select τ on retrieval test outcomes.\n',
'The bounded round grid is .50,.60,.70,.75,.80,.85,.90,.95,1,1.10,1.25,1.50,2; corpora FineWeb/PG19/arXiv; 8k and30k; two calibration and two held-out windows per corpus in the stored rows. Retrieval uses five depths and100 examples/depth; generated answers use five examples/depth (25 total), greedily generated after removing answer tokens. Source: `eval/bounded_temperature_validation_dispatcher_20260907.py`, `eval/temperature_protocol_eval_20260906.py`, `eval/temperature_generation_eval_20260907.py`.\n']
calrows=[]
for x in records:
 if ('TEMPERATURE_PROTOCOL_20260906/' not in x['path'] and '/calibration/' not in x['path']) or not x['rows'] or 'split' not in x['fields']:continue
 rs=x['rows']; groups=collections.defaultdict(list)
 for r in rs:
  if r.get('split')=='cal':groups[r.get('tau')].append(r)
 if not groups:continue
 best=min(groups,key=lambda t:sum(float(r['avg_nll']) for r in groups[t])/len(groups[t]))
 def geo(t):
  rr=[r for r in rs if r.get('split')=='heldout' and num(r.get('tau'))==num(t)]
  return math.exp(sum(float(r['avg_nll']) for r in rr)/len(rr)) if rr else None
 calrows.append([x['path'],best,geo('1'),geo(best),len(groups[best])])
lines.append(table(['Source','Selected tau (mean cal NLL)','Heldout PPL tau1 (equal-corpus geo mean)','Heldout selected','Cal corpus rows'],calrows))
lines.append('### Corrected independently generated answers at30k\n\nOnly `generation_cachefixed` is the corrected bounded-generation source. Earlier `/generation/` results are preserved as superseded evidence in the appendix. The small sample supports descriptive proportions, not fine-grained significance.\n')
gen=[]
for x in records:
 if '/generation_cachefixed/' in x['path']:
  gen.append([x['path'],len(x['rows']),mean(x['rows'],'exact_match'),mean(x['rows'],'token_acc'),','.join(sorted({r.get('tau','') for r in x['rows']}))])
lines.append(table(['Source','Examples','Generated EM','Generated token accuracy','Tau'],gen))
lines.append('### Bounded teacher-forced retrieval, all depths pooled within each file\n\nEM and token accuracy are weighted by each depth row’s n. They measure teacher-forced answer positions, not autonomous generation. The full depth breakdown remains in the appendix.\n')
retr=[]
for x in records:
 if x['path'].startswith('BOUNDED_TEMPERATURE_VALIDATION_20260907/retrieval_'):
  retr.append([x['path'],sum(num(r.get('n')) or 0 for r in x['rows']),mean(x['rows'],'exact_match'),mean(x['rows'],'token_acc')])
lines.append(table(['Source','Total n','EM','Token accuracy'],retr))
lines.append('## Dense deployment context-extension PPL: endpoint rows\n\nThe following table extracts dense/full-budget rows from the current dense campaigns and repaired endpoints. Rows retain corpus/window/evaluator provenance; multiple rows for one size/length can represent different windows or evaluation protocols and must not be averaged indiscriminately. Full appendix sections contain all random/top-k budgets, additional seeds, and historical cohorts.\n')
ds=[]
chosen=('DENSE_CONTEXT_EXTENSION','DENSE_CENTRAL_MISSING','DENSE72_REPAIRED_','MIXED70_REPAIRED_MATCHED','SEED71_MIXED_50462','SEED71_DENSE_50462','LEGACY_DENSE_24K_TOPK_REPAIRED')
for x in records:
 if not x['path'].startswith(chosen):continue
 for r in x['rows']:
  dense=r.get('deploy_sparsity')=='dense' or r.get('selector')=='dense' or num(r.get('budget_fraction'))==1
  if not dense or not r.get('perplexity') or 'split' in r or 'bin' in r:continue
  length=r.get('eval_len',''); corpus=r.get('corpus',r.get('dataset',''))
  if not length:
   m=re.search(r'(8192|16384|24576|30720)',x['path']);length=m.group(1) if m else 'see path'
  if not corpus:
   corpus=next((c for c in ['fineweb','arxiv','pg19'] if c in x['path'].lower()),'see path')
  ds.append([cpids.get(r.get('checkpoint'),r.get('label','')),length,Path(corpus).name,r.get('perplexity'),r.get('tokens'),r.get('windows'),x['path']])
lines.append(table(['Checkpoint','Length','Corpus','PPL','Tokens','Windows','Source'],ds))
lines.append('## Task/protocol guide for using the appendix\n')
lines.append(table(['Family','Meaning and caveat','Principal sources'],[
 ['PPL','exp(mean token NLL); lower is better. Use tokens/windows, corpus and evaluator to establish paired cells. Different corpora are not interchangeable.','MATCHED365M_*, P0_FROZEN_MATCHED, P1_CONTROL_MATCHED, SCALE_MATCHED_24K30K, COMMON_CORE_MISSING, DENSE_CONTEXT_EXTENSION_*, repaired endpoints'],
 ['Random mask / top-k ladder','Deployment intervention, distinct from training arm. Keep budget, mask seed/mode, selector, length and corpus fixed.','sparse_eval.py; moba_eval.py; selector_eval.py'],
 ['Passkey / RULER','Teacher-forced exact answer and token accuracy at specified depth, n and task difficulty; floors/ceilings are uninformative for ranking.','PASSKEY*, RULER, P3_*, *_BATTERY, random24'],
 ['Locked P3','One-key8k r1; two-key8k r1; one-key16k r3. One-digit values; 40 examples/depth; 4 budgets ×5 depths. Task difficulty/calibration variants are distinct experiments.','P3_*LOCKED*, common_core_dispatcher_20260903.py'],
 ['Temperature','Cal split chooses tau; heldout split evaluates. Diagnostic sweeps without holdout are exploratory.','TEMPERATURE_PROTOCOL, BOUNDED_TEMPERATURE_VALIDATION, TEMPERATURE_DENSE_DOWNSTREAM'],
 ['Generated answers','Greedy generation of the whole answer. Corrected cachefixed sample is canonical for bounded round.','generation_cachefixed, generation_sanity_rerun.py'],
 ['LongBench','Task-specific score; examples and max-context matter. Optional final suite max_context=8192; does not by itself test 24k/30k extension.','OPTIONAL_FINAL_CURRENT, OPTIONAL_COMPLETE, longbench_eval.py'],
 ['Ordinary benchmarks','ARC, HellaSwag, MMLU, GSM8K, WikiText; few-shot conditions separate. Short prompts are capability checks, not context-extension evidence.','run_benchmarks.py, standard_harness TSVs; JSON contains backend configuration'],
 ['RoPE / dropout / controls','Alternative explanations and boundary conditions; no blanket equivalence across arms.','MATCHED365M_ROPECTL*, MATCHED365M_DROPOUT*, P1_CONTROL_MATCHED, DENSE_DIAGNOSTICS'],
 ['Adaptation/native30k','Different training trajectories, kept separate from scratch-trained8k cohorts.','M2D*, DENSE_TO_MIXED*, MIXED_TO_DENSE*, NATIVE30*, L365M_30K'],
 ['Efficiency','Hardware, batch, compile/cache state differ. Never infer speed from sparsity or combine heterogeneous throughput rows.','THROUGHPUT_AUDIT, efficiency TSVs']]))
lines.append('## Completion and source inventory\n\n`ROWS PRESENT` means parseable values exist, not proof of intended job completeness. Expected-count verification is separately applied to the final repaired core and optional manifests below. The inventory covers every file encountered, including cache/binary/log objects; only compact structured values are reproduced. Logs with failed attempts can coexist with later successful outputs. A stale `.lock` or `.inprogress` file is not proof of a live process.\n')
lines.append(table(['Campaign','Files','Bytes','TSVs','TSV rows','JSONs','Logs'],[[s,c['files'],c['bytes'],c['.tsv'],c['rows'],c['.json'],c['.log']] for s,c in sorted(inventory.items())]))
lines.append('### Expected final suite checks\n')
checks=[]
for prefix in ['DENSE72_REPAIRED_SPARSE_DEPLOYMENTS_20260909','MIXED70_REPAIRED_MATCHED_20260911/sparse_deployments']:
 rr=[x for x in records if x['path'].startswith(prefix)]; good=0
 for x in rr:
  expect=5 if '/topk_ppl/' in x['path'] else 30 if '/random24/' in x['path'] else 20 if '/p3/' in x['path'] else None
  if expect and len(x['rows'])>=expect:good+=1
 checks.append([prefix,19,len(rr),good,'Expected5/30/20 rows for topk/random/P3; content identities retained below'])
rr=[x for x in records if x['path'].startswith('LEGACY_DENSE_24K_TOPK_REPAIRED_20260911')]
checks.append(['LEGACY_DENSE_24K_TOPK_REPAIRED_20260911',3,len(rr),sum(len(x['rows'])>=5 for x in rr),'Expect5 budget rows and checkpoint50462'])
# Import dispatcher without executing its main; build() is side-effect free.
os.environ['OPTIONAL_EVAL_OUTPUT_DIR']=str(RES/'OPTIONAL_FINAL_CURRENT_20260911')
spec=importlib.util.spec_from_file_location('optional_manifest',ROOT/'eval/optional_eval_dispatcher_20260903.py'); mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
missing=[]
for suite in ('final-longbench','final-downstream'):
 jobs=mod.build(suite); ok=0
 for name,p,cmd in jobs:
  valid=False
  try:
   j=json.loads(p.read_text()); valid=bool(j)
   if suite=='final-downstream':valid=isinstance(j,dict) and bool(j.get('results')) and any(isinstance(v,dict) and bool(v.get('lm_eval_results',{}).get('results')) for v in j['results'])
  except:pass
  ok+=valid
  if not valid:missing.append([suite,name,str(p.relative_to(RES))])
 checks.append([suite,len(jobs),ok,ok,'JSON parse/results check; active jobs may finish later'])
lines.append(table(['Suite','Expected','Present','Passing basic check','Criterion'],checks))
lines.append(table(['Suite','Unfinished/invalid job','Expected artifact'],missing))
lines.append('### Interpretation limits and known invalidations\n\nThe old inventory, narrative drafts, and summary reports predate repaired endpoints and are not current completion manifests. Legacy seed42 is valid as its own seed when checkpoint and protocol match; legacy checkpoint46000 is not final50462. Old Mixed70 and Dense72 outputs remain historical and cannot stand in for repaired runs. A downstream GPU-ID launch error used devices0–5 on a four-GPU pod; successful corrected JSON/TSV outputs are the result, while failure attempts remain in logs. The bounded pre-fix generation files are superseded. Missing `--compile` affected historical selector implementations; smoke and explicitly invalid campaigns are excluded from headline evidence.\n\nThe main compendium preserves exact per-depth and per-corpus results rather than fabricating a global pooled win rate. To claim replication, pair model size, seed, training exposure, endpoint, task prompt/difficulty, evaluation examples, deployment mask/temperature and scoring. Do not treat five needle depths or temperature settings as independent training seeds. In particular, the single3B pair cannot establish multiseed uncertainty.\n')
lines.append('## Explicit seed-cohort comparison tables\n\nRequested cohorts are six365M seeds42–47, four1.2B seeds42/70/71/72, and the available3B seed42. Each seed cell below is Dense / Mixed. A dash is missing under that **specific recorded protocol**, not proof that the model has no evaluation anywhere. A brace-enclosed set means conflicting or different repeat values; these are excluded from the descriptive paired mean rather than arbitrarily selecting one. Values are collapsed only when equal to five decimal places. The paired delta is mean(Mixed−Dense) over seeds with one value per arm; PPL lower is better, accuracy/score higher is better. No significance claim follows from these descriptive deltas.\n\nMatching keys preserve known length, corpus/task, deployment, budget, sample/window count and temperature/difficulty. Older TSVs sometimes lack example/mask seeds or full prompt settings; these rows remain **metadata-matched candidates**, not proof of identical examples. Source links resolve to the full numerical evidence below. Calibration and known invalid/superseded runs are omitted here. Checkpoints lacking a full identity in the TSV are included only when a final/current label identifies a unique canonical endpoint; all other such rows remain in the archive appendix.\n')
def cohort(cp,label=''):
 s=cp.lower(); lab=label.lower()
 if s.endswith('/checkpoint-50462'):
  if '/run_20260523_215035/' in s:return ('1.2B',42,'dense')
  if '/l8k1_2b_mixed/' in s:return ('1.2B',42,'mixed')
  m=re.search(r'l8k1p2b_(dense|mixed)_seed(70|71|72)([^/]*)/',s)
  if m:
   arm,seed,suffix=m.groups();seed=int(seed)
   if (arm,seed) in [('mixed',70),('dense',72)] and 'repaired' not in suffix:return None
   return ('1.2B',seed,arm)
 if s.endswith('/checkpoint-44000'):
  m=re.search(r'l8k365m_(dense|mixed)(?:_seed(4[2-7]))?/',s)
  if m:return ('365M',int(m.group(2) or 42),m.group(1))
 if s.endswith('/checkpoint-100000'):
  m=re.search(r'l8k3b_(dense|mixed)_60b/',s)
  if m:return ('3B',42,m.group(1))
 # Exact labels emitted by the repaired/current dispatchers; no intermediate ckpt accepted.
 if cp in ('','checkpoint-50462'):
  m=re.search(r'1p2b_(dense|mixed)_s(70|71|72)(_repaired)?',lab)
  if m:
   arm,seed,repair=m.groups();seed=int(seed)
   if (arm,seed) in [('mixed',70),('dense',72)] and not repair:return None
   return ('1.2B',seed,arm)
 return None
def lengthof(r,path):
 for k in ('eval_len','eval_length','context_length'):
  if r.get(k):return r[k]
 m=re.search(r'(8192|12288|16384|24576|30720)',path)
 if m:return m.group(1)
 m=re.search(r'(?<![a-z0-9])(8|12|16|24|30)k',path.lower())
 return str({'8':8192,'12':12288,'16':16384,'24':24576,'30':30720}[m.group(1)]) if m else '?'
def protocolof(r,path):
 sel=r.get('selector','')
 if not sel:sel='random:'+r.get('mask_mode','unspecified') if 'deploy_sparsity' in r else 'moba_topk' if 'deploy_topk' in r else 'random' if 'deploy' in r else 'unspecified'
 budget=r.get('deploy_sparsity',r.get('deploy_topk',r.get('deploy',r.get('budget','?'))))
 if budget=='dense' or sel=='dense':sel='dense';budget='full'
 tau=r.get('tau','')
 if not tau:
  m=re.search(r'tau([0-9.]+)',path);tau=m.group(1).rstrip('.') if m else 'selected' if 'selected' in path else '1/unspecified'
 difficulty=next((v for v in ('onekey_8k_r1','twokey_8k_r1','onekey_16k_r3','fourkey','twokey') if v in path),'standard')
 meta=[]
 for k in ('seed','eval_seed','example_seed','data_seed','mask_seed','mask_mode','repeats','num_keys','num_pairs','key_length','value_length','value_tokens','scoring','score_mode','rope_theta','rope_factor','rope_scaling','temperature','num_examples','n_examples'):
  if r.get(k) not in (None,''):meta.append(k+'='+str(r[k]))
 return sel,str(budget),'tau='+tau+'; '+difficulty+(' ; '+'; '.join(meta) if meta else '')
cells=collections.defaultdict(lambda:collections.defaultdict(lambda:collections.defaultdict(list)))
def addcell(co,key,val,ref):
 if co and val is not None and math.isfinite(val):cells[(co[0],)+key][co[1]][co[2]].append((val,ref))
for i,x in enumerate(sorted(records,key=lambda a:a['path'])):
 p=x['path']; low=p.lower();ref=f'[F{i}](#result-{i})'
 if any(v in low for v in ('invalid','smoke','calibration','/generation/','partial','_diag','diagnostic','temperature_protocol')):continue
 if p.startswith(('SELECTOR_TRADEOFF','evaluation-provenance')):continue
 grouped=collections.defaultdict(list)
 for r in x['rows']:
  co=cohort(r.get('checkpoint',r.get('ckpt','')),r.get('label',''))
  if not co:continue
  if r.get('status') not in (None,'','success'):continue
  L=lengthof(r,p);sel,bud,extra=protocolof(r,p)
  corpus=Path(r.get('dataset',r.get('corpus',''))).name or next((v for v in ('fineweb','arxiv','pg19','pubmed','gutenberg') if v in low),'?')
  if 'perplexity' in r and num(r.get('perplexity')) is not None and 'split' not in r and 'bin' not in r:
   spec=extra+'; tokens='+str(r.get('tokens','?'))+'; windows='+str(r.get('windows','?'))
   addcell(co,('PPL',L,corpus,sel,bud,spec),num(r['perplexity']),ref)
  if 'exact_match' in r:
   task=r.get('task','') or ('passkey' if 'passkey' in low else '?')
   scoring='generated' if 'prediction' in r or 'gold' in r else 'teacher-forced'
   grouped[(co,L,task,sel,bud,extra,scoring)].append(r)
  if 'score' in r and 'examples' in r:
   addcell(co,('LongBench',L,r.get('task','?'),'dense/HF','full','examples='+str(r.get('examples'))),num(r.get('score')),ref)
 for (co,L,task,sel,bud,extra,scoring),rr in grouped.items():
  n=sum(num(r.get('n')) or 1 for r in rr);nd=len({r.get('depth') for r in rr})
  addcell(co,('Retrieval EM',L,task,sel,bud,extra+f'; {scoring}; n={n:g}; depths={nd}'),mean(rr,'exact_match'),ref)
# Harness JSON retains GSM8K exact_match metrics omitted by some generic TSV schemas.
harness=[]
for p in paths:
 if p.suffix!='.json' or '/hf_exports/' in str(p):continue
 if p.stat().st_size>25000000:continue
 try:j=json.loads(p.read_text())
 except:continue
 if not isinstance(j,dict):continue
 batches=j.get('results')
 if not isinstance(batches,list):continue
 rel=str(p.relative_to(RES))
 for b in batches:
  if not isinstance(b,dict):continue
  lm=b.get('lm_eval_results',{});results=lm.get('results',{})
  if not isinstance(results,dict) or not results:continue
  co=cohort(b.get('checkpoint',''),j.get('label',''));conf=lm.get('config',{});shots=j.get('num_fewshot',conf.get('num_fewshot','?'))
  hid=len(harness);metrics=[]
  for task,rr in results.items():
   if not isinstance(rr,dict):continue
   for metric,val in rr.items():
    if isinstance(val,(int,float)):
     metrics.append([task,metric,val])
     if not ('stderr' in metric or task.startswith('mmlu_')) and 'invalid' not in rel.lower():
      addcell(co,('Benchmark','native/short',task+':'+metric,'dense/HF','full','fewshot='+str(shots)),float(val),f'[J{hid}](#harness-{hid})')
  harness.append((rel,b.get('checkpoint',''),shots,conf,metrics))
coverage=[]
for size,seeds in [('365M',list(range(42,48))),('1.2B',[42,70,71,72]),('3B',[42])]:
 lines.append(f'### {size}: seed-level paired candidates\n')
 out=[]
 for key,seeddata in sorted(cells.items()):
  if key[0]!=size:continue
  vals=[];deltas=[]
  for seed in seeds:
   armvals=[];nums=[]
   for arm in ('dense','mixed'):
    raw=seeddata.get(seed,{}).get(arm,[]);unique=sorted(set(round(v,5) for v,_ in raw)); refs=sorted(set(ref for _,ref in raw))
    if not unique:armvals.append('—');nums.append(None)
    else:
     text=fmt(unique[0]) if len(unique)==1 else '{'+','.join(fmt(v) for v in unique)+'}'
     armvals.append(text+' '+','.join(refs));nums.append(unique[0] if len(unique)==1 else None)
   vals.append(' / '.join(armvals))
   if None not in nums:deltas.append(nums[1]-nums[0])
  out.append(list(key[1:])+vals+[len(deltas),sum(deltas)/len(deltas) if deltas else None])
  coverage.append((size,key[1],len(deltas),len(seeds)))
 lines.append(table(['Metric','Length','Corpus/task','Deployment','Budget','Protocol metadata']+[f'Seed{s} D / M' for s in seeds]+['Pairs','Mean M−D'],out))
lines.append('### Coverage of the candidate seed tables\n\nCounts below are protocol rows, not independent experiments. Full-cohort means both arms have a single nonconflicting value for every requested seed under that row’s recorded metadata. Missing metadata still prevents a claim of exact experimental matching. Benchmark rows include sample-count metadata as well as performance metrics.\n')
summary=collections.defaultdict(lambda:[0,0,0])
for size,metric,npairs,nseeds in coverage:
 if 'sample_len' in metric:continue
 v=summary[(size,metric)];v[0]+=1;v[1]+=int(npairs>0);v[2]+=int(npairs==nseeds)
lines.append(table(['Size','Metric family','Protocol rows','At least one pair','Full requested cohort'],[list(k)+v for k,v in sorted(summary.items())]))
lines.append('## Harness JSON metric appendix\n\nThese numeric metrics include GSM8K and other scores that can be absent from the generic TSV columns. Failed JSON records without an `lm_eval_results.results` object are excluded. MMLU subject scores remain here; the cohort table uses the aggregate MMLU result. Standard errors, where supplied by the harness, are retained.\n')
for i,(path,cp,shots,conf,metrics) in enumerate(harness):
 lines.append(f'### J{i}: {path}\n\n<a id="harness-{i}"></a>\n\nCheckpoint: {cp}; fewshot: {shots}. Backend config: '+json.dumps(conf,separators=(',',':'))+'\n')
 lines.append(table(['Task','Metric','Value'],metrics))
lines.append('## Full numeric evidence appendix\n\nEvery parsed TSV is included below or linked to a byte-identical copy within this document. Constant columns are written once; varying columns are tabulated. Checkpoint paths are replaced by the checkpoint dictionary IDs above; dataset paths remain explicit. Per-example generated text is omitted, and its EM/token-accuracy rows are aggregated by all conditions except example index and answer strings; group counts are shown. All other result rows and their status fields are retained, including zeros and failures. This appendix is archival coverage; obey each entry’s qualification before using it in a paper.\n')
seen={}; current=None
DROP={'gold','prediction','prompt','generated_text','answer','response','example','example_id'}
for i,x in enumerate(sorted(records,key=lambda a:a['path'])):
 if x['suite']!=current:current=x['suite'];lines.append(f'### Campaign: {current}\n')
 path=x['path']; anchor=f'result-{i}';lines.append(f'#### {path}\n\n<a id="{anchor}"></a>\n')
 if x['hash'] in seen:
  lines.append(f'Byte-identical to [{seen[x["hash"]][0]}](#{seen[x["hash"]][1]}). SHA256 `{x["hash"]}`.\n');continue
 seen[x['hash']]=(path,anchor)
 rows=x['rows']; fields=[f for f in x['fields'] if f and f not in DROP]
 lines.append(f'{status(x)}. Rows={len(rows)}; bytes={x["size"]}; SHA256 `{x["hash"]}`.\n')
 if not rows:continue
 if 'prediction' in x['fields'] or 'gold' in x['fields']:
  metrics=[k for k in ('exact_match','token_acc') if k in fields]; keys=[k for k in fields if k not in metrics];groups=collections.defaultdict(list)
  for r in rows:groups[tuple(r.get(k,'') for k in keys)].append(r)
  rows=[dict(zip(keys,key),**{k:mean(rr,k) for k in metrics},examples=len(rr)) for key,rr in groups.items()];fields=keys+metrics+['examples']
 def val(r,k):
  v=r.get(k,'');return cpids.get(v,v) if isinstance(v,str) else v
 const=[k for k in fields if len({str(val(r,k)) for r in rows})==1];vary=[k for k in fields if k not in const]
 if const:lines.append('Constants: '+ '; '.join(f'`{k}`={fmt(val(rows[0],k))}' for k in const)+'.\n')
 if vary:lines.append(table(vary,[[val(r,k) for k in vary] for r in rows]))
 else:lines.append('(Single condition; all values given above.)\n')
lines.append('## Parse warnings\n');lines.append(table(['Path','Issue'],errors) if errors else 'No TSV parsing exceptions.\n')
OUT.write_text('\n'.join(lines)); print('WROTE',OUT,OUT.stat().st_size,'bytes',len(records),'files',sum(len(x['rows']) for x in records),'rows',flush=True)
print('CHECKS',checks,'MISSING',missing,flush=True)
