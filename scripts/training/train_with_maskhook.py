import os, time, torch
import sparseatt.model as M
OUT=f"/mloscratch/homes/navasard/sparse/reconstructed_masks/1mask_perlayerfix_TRAINHOOK.pt"
_orig=M.Qwen3ForCausalLM.__init__
_saved={"v":False}
def _hook(self,*a,**k):
    _orig(self,*a,**k)
    if _saved["v"]: return
    layers=getattr(getattr(self,"model",None),"layers",None)
    if layers is None: return
    sl=[l.self_attn for l in layers if getattr(l,"is_sparse",False)]
    if not (sl and hasattr(sl[0],"_rt_pool")): return
    if int(os.environ.get("LOCAL_RANK","0"))==0:
        rt=[x._rt_pool.detach().cpu().clone() for x in sl]
        uniq=[]
        for r in rt:
            if not any(torch.equal(r,u) for u in uniq): uniq.append(r)
        os.makedirs(os.path.dirname(OUT),exist_ok=True)
        torch.save({"run":"1mask_perlayerfix","seed":42,"num_layers":len(rt),
                    "pool_size":int(sl[0].mask_pool_size),"distinct_masks":len(uniq),
                    "rt_pools":rt,"saved_at":time.ctime(),"method":"training-time construction hook"},OUT)
        print(f"[MASKHOOK] saved {len(rt)} layers, {len(uniq)} DISTINCT masks -> {OUT}",flush=True)
    _saved["v"]=True
M.Qwen3ForCausalLM.__init__=_hook
import train
train.main()
