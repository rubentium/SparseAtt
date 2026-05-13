"""
Profile why causal-only random block sampling doesn't speed up flex_attention
compared to sampling all blocks (including future) then masking them.

Hypothesis: create_block_mask already prunes fully-empty block pairs at build
time, so both mask pools end up with identical kv_num_blocks per query block
and identical flex_attention compute.
"""

import sys, time
import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

# ── config matching train_config.json ────────────────────────────────────────
SEQ_LEN        = 1024
BLOCK_SIZE     = 128
NUM_RANDOM     = 1
POOL_SIZE      = 5          # small pool is enough to see the pattern
BATCH          = 8
NUM_HEADS      = 16
HEAD_DIM       = 128
WARMUP_ITERS   = 10
TIME_ITERS     = 50
DEVICE         = torch.device("cuda")
DTYPE          = torch.bfloat16
NUM_BLOCKS     = SEQ_LEN // BLOCK_SIZE   # 8


# ── helpers ───────────────────────────────────────────────────────────────────

def build_masks_old(rt_pool):
    """Original: sample from all non-diagonal blocks (can include future)."""
    pool = []
    for i in range(POOL_SIZE):
        for qb in range(NUM_BLOCKS):
            perm = torch.randperm(NUM_BLOCKS - 1, device=DEVICE)[:NUM_RANDOM].clone()
            perm[perm >= qb] += 1          # skip diagonal
            rt_pool[i, qb] = perm.to(dtype=rt_pool.dtype)

        def make_mod(rt, bs, nrb):
            def mask_mod(b, h, q_idx, kv_idx):
                q_block  = q_idx  // bs
                kv_block = kv_idx // bs
                is_local  = q_block == kv_block
                is_global = kv_block == rt[q_block, 0]
                for j in range(1, nrb):
                    is_global = is_global | (kv_block == rt[q_block, j])
                return (is_local | is_global) & (q_idx >= kv_idx)
            return mask_mod

        pool.append(create_block_mask(
            make_mod(rt_pool[i], BLOCK_SIZE, NUM_RANDOM),
            B=None, H=None, Q_LEN=SEQ_LEN, KV_LEN=SEQ_LEN,
            device=DEVICE, BLOCK_SIZE=BLOCK_SIZE,
        ))
    return pool


def build_masks_new(rt_pool):
    """New: only sample from causally valid past blocks."""
    pool = []
    for i in range(POOL_SIZE):
        for qb in range(NUM_BLOCKS):
            num_past = qb
            actual   = min(NUM_RANDOM, num_past)
            if actual > 0:
                perm = torch.randperm(num_past, device=DEVICE)[:actual]
                rt_pool[i, qb, :actual] = perm.to(dtype=rt_pool.dtype)
            if actual < NUM_RANDOM:
                rt_pool[i, qb, actual:] = qb  # fill with diagonal (no-op)

        def make_mod(rt, bs, nrb):
            def mask_mod(b, h, q_idx, kv_idx):
                q_block  = q_idx  // bs
                kv_block = kv_idx // bs
                is_local  = q_block == kv_block
                is_global = kv_block == rt[q_block, 0]
                for j in range(1, nrb):
                    is_global = is_global | (kv_block == rt[q_block, j])
                return (is_local | is_global) & (q_idx >= kv_idx)
            return mask_mod

        pool.append(create_block_mask(
            make_mod(rt_pool[i], BLOCK_SIZE, NUM_RANDOM),
            B=None, H=None, Q_LEN=SEQ_LEN, KV_LEN=SEQ_LEN,
            device=DEVICE, BLOCK_SIZE=BLOCK_SIZE,
        ))
    return pool


def block_stats(pool, label):
    """Print per-query-block kv_num_blocks for the first mask in the pool."""
    m = pool[0]
    # kv_num_blocks shape varies by torch version; flatten to 1-D
    kvn = m.kv_num_blocks.flatten()
    print(f"\n[{label}] kv_num_blocks per query block (mask 0):")
    print("  " + "  ".join(f"qb{i}:{v.item()}" for i, v in enumerate(kvn)))
    print(f"  total kv blocks attended: {kvn.sum().item()}  "
          f"(max possible causal = {NUM_BLOCKS*(NUM_BLOCKS+1)//2})")


def time_flex(pool, q, k, v, label):
    """Warm up then time flex_attention with mask 0."""
    mask = pool[0]
    compiled_flex = torch.compile(flex_attention)
    fn = lambda: compiled_flex(q, k, v, block_mask=mask, enable_gqa=False,
                               kernel_options={"BACKEND": "TRITON"})
    # warmup (triggers compilation)
    for _ in range(WARMUP_ITERS):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(TIME_ITERS):
        fn()
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) / TIME_ITERS * 1000
    print(f"[{label}] flex_attention: {elapsed_ms:.3f} ms/iter")
    return elapsed_ms


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    torch.manual_seed(0)

    rt_old = torch.zeros(POOL_SIZE, NUM_BLOCKS, NUM_RANDOM, dtype=torch.int16, device=DEVICE)
    rt_new = torch.zeros(POOL_SIZE, NUM_BLOCKS, NUM_RANDOM, dtype=torch.int16, device=DEVICE)

    print("Building mask pools …", flush=True)
    pool_old = build_masks_old(rt_old)
    pool_new = build_masks_new(rt_new)

    # ── sparsity comparison ───────────────────────────────────────────────────
    block_stats(pool_old, "OLD (can sample future blocks)")
    block_stats(pool_new, "NEW (causal-only sampling)")

    # Show the raw rt_pool to see if future blocks were actually sampled
    print(f"\n[OLD] rt_pool[0] (random block indices per query block):")
    print(rt_old[0].cpu().tolist())
    print(f"[NEW] rt_pool[0] (random block indices per query block):")
    print(rt_new[0].cpu().tolist())

    # ── timing ───────────────────────────────────────────────────────────────
    q = torch.randn(BATCH, NUM_HEADS, SEQ_LEN, HEAD_DIM, device=DEVICE, dtype=DTYPE)
    k = torch.randn(BATCH, NUM_HEADS, SEQ_LEN, HEAD_DIM, device=DEVICE, dtype=DTYPE)
    v = torch.randn(BATCH, NUM_HEADS, SEQ_LEN, HEAD_DIM, device=DEVICE, dtype=DTYPE)

    print()
    t_old = time_flex(pool_old, q, k, v, "OLD")
    t_new = time_flex(pool_new, q, k, v, "NEW")

    print(f"\nSpeedup NEW vs OLD: {t_old/t_new:.3f}x")

    # ── dense causal baseline ─────────────────────────────────────────────────
    def dense_causal_mod(b, h, q_idx, kv_idx):
        return q_idx >= kv_idx
    dense_mask = create_block_mask(
        dense_causal_mod, B=None, H=None, Q_LEN=SEQ_LEN, KV_LEN=SEQ_LEN,
        device=DEVICE, BLOCK_SIZE=BLOCK_SIZE,
    )
    pool_dense = [dense_mask]
    t_dense = time_flex(pool_dense, q, k, v, "DENSE-CAUSAL")
    print(f"Sparse-OLD vs dense-causal: {t_dense/t_old:.3f}x speedup for sparse")

    # ── sweep seq_len to find crossover ──────────────────────────────────────
    print("\n--- seq_len sweep (compiled, sparse vs dense-causal) ---")
    print(f"{'seq_len':>10}  {'sparse_ms':>10}  {'dense_ms':>10}  {'speedup':>10}  {'sparsity%':>10}")
    for slen in [512, 1024, 2048, 4096, 8192]:
        nb = slen // BLOCK_SIZE
        if nb < 2:
            continue
        rt = torch.zeros(1, nb, NUM_RANDOM, dtype=torch.int16, device=DEVICE)
        # build one sparse mask (causal-only sampling)
        for qb in range(nb):
            num_past = qb; actual = min(NUM_RANDOM, num_past)
            if actual > 0:
                rt[0, qb, :actual] = torch.randperm(num_past, device=DEVICE)[:actual].to(dtype=rt.dtype)
            if actual < NUM_RANDOM:
                rt[0, qb, actual:] = qb
        def _make_mod(r, bs, nrb):
            def mm(b, h, q_idx, kv_idx):
                qb = q_idx // bs; kb = kv_idx // bs
                is_local = qb == kb
                is_global = kb == r[qb, 0]
                for j in range(1, nrb):
                    is_global = is_global | (kb == r[qb, j])
                return (is_local | is_global) & (q_idx >= kv_idx)
            return mm
        smask = create_block_mask(_make_mod(rt[0], BLOCK_SIZE, NUM_RANDOM),
                                  B=None, H=None, Q_LEN=slen, KV_LEN=slen,
                                  device=DEVICE, BLOCK_SIZE=BLOCK_SIZE)
        def _dense_mod(b, h, q_idx, kv_idx): return q_idx >= kv_idx
        dmask = create_block_mask(_dense_mod, B=None, H=None, Q_LEN=slen, KV_LEN=slen,
                                  device=DEVICE, BLOCK_SIZE=BLOCK_SIZE)
        qq = torch.randn(BATCH, NUM_HEADS, slen, HEAD_DIM, device=DEVICE, dtype=DTYPE)
        kk = torch.randn_like(qq); vv = torch.randn_like(qq)
        ts = time_flex([smask], qq, kk, vv, f"sparse@{slen}")
        td = time_flex([dmask], qq, kk, vv, f"dense @{slen}")
        total_causal = nb * (nb + 1) // 2
        total_sparse = smask.kv_num_blocks.flatten().sum().item()
        sparsity = 100.0 * (1.0 - total_sparse / total_causal)
        print(f"{slen:>10}  {ts:>10.3f}  {td:>10.3f}  {td/ts:>10.3f}x  {sparsity:>9.1f}%")


if __name__ == "__main__":
    main()
