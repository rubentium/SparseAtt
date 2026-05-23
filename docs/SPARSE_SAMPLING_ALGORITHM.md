# Sparse Stochastic Attention – Canonical Sampling Algorithm

This document is the **single source of truth** for the sampling algorithm used
by `Qwen2SparseStochasticAttention`.  All other files in the repository contain
only a pointer to this document rather than a copy of the description.

---

## Algorithm

For each transformer layer that uses `Qwen2SparseStochasticAttention`, for each
mask `i` in the pool, and for each query block `qb` in `[0, num_blocks)`:

1. Draw `num_random_blocks` indices **uniformly without replacement** from
   `[0, num_blocks) \ {qb}` — i.e. every non-diagonal block (past **or**
   future) is equally likely.  These indices are stored in `rt_pool[i, qb]`.
2. Build a `BlockMask` with `mask_mod`:
   ```
   (kv_block == qb) OR (kv_block in rt_pool[i, qb])
   AND (idx >= kv_idx)
   ```
   The `idx >= kv_idx` clause **always filters within the diagonal block** and
   **only** zeroes out any sampled `kv_block > qb`.
3. `create_block_mask` discards fully-empty blocks, so above-diagonal picks are
   never materialised in `kv_indices` / `full_kv_indices` and contribute no
   kernel work at runtime.
4. After construction, `bm.mask_mod` is replaced by `causal_mask_mod` because
   the only partial blocks that survive are the diagonal ones, where the
   random-block lookup is dead code.

---

## Observable consequences

- The number of random global blocks **effectively** attended by query block
  `qb` is **not** `num_random_blocks`.  It is binomially distributed with
  expectation `num_random_blocks * qb / (num_blocks - 1)`.
- Early query blocks attend to very few random globals; late query blocks attend
  to nearly all of them.  This position-dependent budget is a **feature of the
  canonical algorithm**, not a bug to fix.
- Realised sparsity is therefore higher (and more position-dependent) than a
  naive reading of `sparse_num_random_blocks` would suggest.

---

## Implementation locations

| File | Role |
|------|------|
| `sparseatt/sparse_attention.py` :: `_build_mask_pool_inner` | Runtime mask construction (authoritative code path) |
| `scripts/build_masks.py` :: `_build_layer` | Offline pre-build script — identical sampling logic |
| `scripts/profile_sparse.py` :: `_build_masks` | Benchmarking helper — same sampler, single-element pool |
