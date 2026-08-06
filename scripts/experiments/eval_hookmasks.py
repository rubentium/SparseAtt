import os, json, torch
os.environ.setdefault("HF_HOME","/mloscratch/homes/navasard/hf_cache")
import sys; sys.path.insert(0,"/mloscratch/homes/navasard/sparse/SparseAtt")
from sparseatt import load_tokenizer
from sparseatt.sparse_attention import _MaskMod, _causal_mask_mod
from eval.sparse_eval import load_model_for_deploy, build_packed_windows, evaluate_perplexity
from torch.nn.attention.flex_attention import flex_attention, create_block_mask
DEV=torch.device("cuda"); CKR="/mloscratch/homes/navasard/sparse/checkpoints"
TOK="/mloscratch/homes/navasard/qwen3_06b_base"; SCH="/mloscratch/homes/navasard/sparse/SparseAtt/eval/results/SCHEDULE"
NB=64;NRB=31;BS=128;SEQ=8192
H=torch.load("/mloscratch/homes/navasard/sparse/reconstructed_masks/1mask_perlayerfix_TRAINHOOK.pt",map_location="cpu",weights_only=False)
rt_hook=H["rt_pools"]  # 28 x (1,64,31) -- the EXACT masks the new fixed model trains on
print(f"loaded {len(rt_hook)} hook masks (distinct={H['distinct_masks']})",flush=True)
MODELS={"dense_baseline":f"{CKR}/run_20260523_215035/checkpoint-44000",
        "resampled50":f"{CKR}/run_20260527_053212/checkpoint-44000",
        "resampled65":f"{CKR}/run_20260609_063834/checkpoint-44000"}
DS={"finewebval":"/mloscratch/homes/navasard/data/fineweb_val_seed42",
    "pg19ood":"/mloscratch/homes/navasard/data/pg19_ood_windows",
    "arxivood":"/mloscratch/homes/navasard/data/arxiv_ood_windows"}
tok=load_tokenizer(TOK); tok.pad_token=tok.eos_token if tok.pad_token is None else tok.pad_token
wins={d:build_packed_windows(tokenizer=tok,eval_len=SEQ,dataset="",dataset_config=None,split="",text_column="text",max_windows=64,cache_dir=None,pretokenized_dir=p) for d,p in DS.items()}
cf=torch.compile(flex_attention,dynamic=False)
for mtag,ck in MODELS.items():
    m=load_model_for_deploy(checkpoint_dir=ck,deploy_sparsity="31",eval_len=SEQ,block_size=BS,pattern="random",
        force_sparse_layers="all",mask_pool_size=1,mask_seed=1234,h2o_recent=32,device=DEV,dtype=torch.bfloat16,share_masks=False)
    sl=[l.self_attn for l in m.model.layers if getattr(l,"is_sparse",False)]
    for a,rt in zip(sl,rt_hook):
        rtg=rt.to(DEV).to(a._rt_pool.dtype); a._rt_pool=rtg; a.mask_pool_size=1
        bm=create_block_mask(_MaskMod(rtg[0],BS,NRB),B=None,H=None,Q_LEN=SEQ,KV_LEN=SEQ,device=DEV,BLOCK_SIZE=BS)
        bm.mask_mod=_causal_mask_mod; a._mask_pool=[bm]; a._flex_attention=cf
    for d,win in wins.items():
        r=evaluate_perplexity(model=m,windows=win,deploy_sparsity="31",mask_mode="fixed",batch_size=1,device=DEV,dtype=torch.bfloat16)
        json.dump({"results":[{"checkpoint":ck,"deploy_sparsity":"31_hookmask","mask_mode":"fixed_trainhook","eval_len":SEQ,
                   "dataset":d,"realized_block_density":r["realized_block_density"],"perplexity":r["perplexity"]}]},
                  open(f"{SCH}/E1hookmask_{mtag}_{d}.json","w"),indent=2)
        print(f"{mtag}/{d}: ppl={r['perplexity']:.3f} density={r['realized_block_density']:.3f}",flush=True)
    del m; torch.cuda.empty_cache()
print("HOOKMASK EVAL DONE",flush=True)
