"""
Benchmark canonical stochastic sparse attention (per docs/SPARSE_SAMPLING_ALGORITHM.md)
against dense causal flex attention across a range of sequence lengths.

The script measures build time for the mask pool, per-query-block sparsity via
block_stats, and wall-clock flex_attention latency for both sparse and dense-causal
masks at configurable sequence lengths.
"""

import os
import sys
import time
import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sparseatt.sparse_attention import sample_rt_row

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

def _build_masks(rt_pool, num_blocks=None, seq_len=None, pool_size=None):
    """Canonical sampler: uniform over non-diagonal blocks; causality enforced by mask.
    See docs/SPARSE_SAMPLING_ALGORITHM.md for the full algorithm description.
    """
    if num_blocks is None:
        num_blocks = NUM_BLOCKS
    if seq_len is None:
        seq_len = SEQ_LEN
    if pool_size is None:
        pool_size = POOL_SIZE
    pool = []
    for i in range(pool_size):
        for qb in range(num_blocks):
            perm = sample_rt_row(num_blocks, NUM_RANDOM, qb, DEVICE)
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
            B=None, H=None, Q_LEN=seq_len, KV_LEN=seq_len,
            device=DEVICE, BLOCK_SIZE=BLOCK_SIZE,
        ))
    return pool


def block_stats(pool, label):
    """Print per-query-block kv_num_blocks for the first mask in the pool."""
    m = pool[0]
    # kv_num_blocks shape varies by torch version; flatten to 1-D
    kvn = m.kv_num_blocks.flatten()
    total = kvn.sum().item()
    if m.full_kv_num_blocks is not None:
        total += m.full_kv_num_blocks.flatten().sum().item()
    print(f"\n[{label}] kv_num_blocks per query block (mask 0):")
    print("  " + "  ".join(f"qb{i}:{v.item()}" for i, v in enumerate(kvn)))
    print(f"  total kv blocks attended: {total}  "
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

    rt_sparse = torch.zeros(POOL_SIZE, NUM_BLOCKS, NUM_RANDOM, dtype=torch.int16, device=DEVICE)

    print("Building mask pool …", flush=True)
    pool_sparse = _build_masks(rt_sparse)

    # ── sparsity report ───────────────────────────────────────────────────────
    block_stats(pool_sparse, "sparse")

    print(f"\n[sparse] rt_pool[0] (random block indices per query block):")
    print(rt_sparse[0].cpu().tolist())

    # ── timing ───────────────────────────────────────────────────────────────
    q = torch.randn(BATCH, NUM_HEADS, SEQ_LEN, HEAD_DIM, device=DEVICE, dtype=DTYPE)
    k = torch.randn(BATCH, NUM_HEADS, SEQ_LEN, HEAD_DIM, device=DEVICE, dtype=DTYPE)
    v = torch.randn(BATCH, NUM_HEADS, SEQ_LEN, HEAD_DIM, device=DEVICE, dtype=DTYPE)

    print()
    t_sparse = time_flex(pool_sparse, q, k, v, "sparse")

    # ── dense causal baseline ─────────────────────────────────────────────────
    def dense_causal_mod(b, h, q_idx, kv_idx):
        return q_idx >= kv_idx
    dense_mask = create_block_mask(
        dense_causal_mod, B=None, H=None, Q_LEN=SEQ_LEN, KV_LEN=SEQ_LEN,
        device=DEVICE, BLOCK_SIZE=BLOCK_SIZE,
    )
    pool_dense = [dense_mask]
    t_dense = time_flex(pool_dense, q, k, v, "dense-causal")
    print(f"Sparse vs dense-causal: {t_dense/t_sparse:.3f}x speedup for sparse")

    # ── sweep seq_len to find crossover ──────────────────────────────────────
    print("\n--- seq_len sweep (compiled, sparse vs dense-causal) ---")
    print(f"{'seq_len':>10}  {'sparse_ms':>10}  {'dense_ms':>10}  {'speedup':>10}  {'sparsity%':>10}")
    for slen in [512, 1024, 2048, 4096, 8192]:
        nb = slen // BLOCK_SIZE
        if nb < 2:
            continue
        rt = torch.zeros(1, nb, NUM_RANDOM, dtype=torch.int16, device=DEVICE)
        pool_s = _build_masks(rt, num_blocks=nb, seq_len=slen, pool_size=1)
        smask = pool_s[0]
        def _dense_mod(b, h, q_idx, kv_idx): return q_idx >= kv_idx
        dmask = create_block_mask(_dense_mod, B=None, H=None, Q_LEN=slen, KV_LEN=slen,
                                  device=DEVICE, BLOCK_SIZE=BLOCK_SIZE)
        qq = torch.randn(BATCH, NUM_HEADS, slen, HEAD_DIM, device=DEVICE, dtype=DTYPE)
        kk = torch.randn_like(qq); vv = torch.randn_like(qq)
        ts = time_flex([smask], qq, kk, vv, f"sparse@{slen}")
        td = time_flex([dmask], qq, kk, vv, f"dense @{slen}")
        total_causal = nb * (nb + 1) // 2
        total_sparse = smask.kv_num_blocks.flatten().sum().item()
        if smask.full_kv_num_blocks is not None:
            total_sparse += smask.full_kv_num_blocks.flatten().sum().item()
        sparsity = 100.0 * (1.0 - total_sparse / total_causal)
        print(f"{slen:>10}  {ts:>10.3f}  {td:>10.3f}  {td/ts:>10.3f}x  {sparsity:>9.1f}%")


if __name__ == "__main__":
    main()
