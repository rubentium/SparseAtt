"""
MoBA (Mixture of Block Attention) baseline — arm #2, FlexAttention version.

Content-AWARE block routing: each query-block attends to the top-k key-blocks by
pooled-Q x pooled-K affinity (+ own block, + block-causal). Identical selection to
the dense version, but realised through a FlexAttention block_mask (flash-style
block-sparse kernel) instead of a materialised N^2 matrix -> no O(T^2) memory, no
activation checkpointing, ~same cost as the resampled arm's kernel.

The BlockMask is built per-forward directly from the content-dependent top-k
block indices. Past selected blocks are marked full, while diagonal blocks use a
plain causal mask. Direct metadata construction avoids expanding the routing
lookup over every token pair.

Ref: MoBA — Mixture of Block Attention for Long-Context LLMs (arXiv:2502.13189).
"""
from typing import Optional, Tuple
import math

import torch
import torch.nn.functional as F

try:
    from torch.nn.attention.flex_attention import BlockMask, flex_attention
except ImportError:  # pragma: no cover
    BlockMask = None
    flex_attention = None

from .attention import Qwen3Attention, apply_rotary_pos_emb


def _causal_mask_mod(b, h, q_idx, kv_idx):
    """Plain causal for runtime partial (diagonal) blocks — the block-level pattern
    is already encoded in the BlockMask structure. Avoids an index gather Inductor
    can't lower in a pointwise subgraph (same reason as the sparse-stochastic arm)."""
    return q_idx >= kv_idx


class Qwen3MoBAAttention(Qwen3Attention):
    """Block-sparse attention with content-aware top-k block routing via FlexAttention."""

    def __init__(self, config, layer_idx: int):
        super().__init__(config, layer_idx)
        if flex_attention is None or BlockMask is None:
            raise ImportError("FlexAttention unavailable (needs torch>=2.5)")
        self.block_size = int(getattr(config, "moba_block_size",
                                      getattr(config, "sparse_block_size", 128)))
        self.top_k = int(getattr(config, "moba_top_k", 32))
        self.dense_mode = False
        self._flex_attention = flex_attention

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        output_attentions: bool = False,
    ):
        B, T, _ = hidden_states.size()

        q = self.q_proj(hidden_states).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(B, T, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, T, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        if self.qk_norm == "on":
            q = self.q_norm(q)
            k = self.k_norm(k)
        if self.qk_norm == "off" or self._use_query_temperature:
            q = q * self._query_temperature_scale.to(dtype=q.dtype)
        cos, sin = self.rotary_emb(v, position_ids)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        k = self._repeat_kv(k, self.num_key_value_groups)
        v = self._repeat_kv(v, self.num_key_value_groups)

        if self.dense_mode:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            block_mask = self._build_block_mask(q, k)
            out = self._flex_attention(q, k, v, block_mask=block_mask, enable_gqa=False)

        out = out.transpose(1, 2).contiguous().reshape(B, T, self.attention_hidden_size)
        return self.o_proj(out), None, None

    def _build_block_mask(self, q: torch.Tensor, k: torch.Tensor):
        B, H, T, d = q.shape
        bs = self.block_size
        if T % bs != 0:
            raise ValueError(f"MoBA requires seq_len ({T}) divisible by block_size ({bs})")
        nb = T // bs
        scale = 1.0 / math.sqrt(d)

        # --- content-aware top-k block selection (per batch & head) ---
        qb = q.reshape(B, H, nb, bs, d).mean(dim=3)                 # [B,H,nb,d]
        kb = k.reshape(B, H, nb, bs, d).mean(dim=3)                 # [B,H,nb,d]
        gate = torch.matmul(qb, kb.transpose(-2, -1)) * scale        # [B,H,nb,nb]
        idx = torch.arange(nb, device=q.device)
        gate = gate.masked_fill(idx[None, :] > idx[:, None], float("-inf"))   # block-causal
        kk = min(self.top_k, nb)
        topv, topi = gate.topk(kk, dim=-1)                          # [B,H,nb,kk]

        # Build FlexAttention's block metadata directly. Calling create_block_mask
        # with a content-dependent tensor lookup vmaps that lookup over every token
        # pair, creating an O(T^2) temporary (84 GiB at T=30720). Every selected
        # past block is fully causal; only the diagonal block needs token-level
        # causal masking.
        q_blocks = idx.view(1, 1, nb, 1)
        full_valid = torch.isfinite(topv) & (topi < q_blocks)
        full_kv_num_blocks = full_valid.sum(dim=-1, dtype=torch.int32)
        packed_order = torch.argsort(
            full_valid.to(torch.int8), dim=-1, descending=True, stable=True
        )
        packed_full_indices = topi.gather(-1, packed_order).to(torch.int32)
        full_kv_indices = torch.zeros(
            B, H, nb, nb, dtype=torch.int32, device=q.device
        )
        full_kv_indices[..., :kk] = packed_full_indices

        kv_num_blocks = torch.ones(
            B, H, nb, dtype=torch.int32, device=q.device
        )
        kv_indices = torch.zeros(
            B, H, nb, nb, dtype=torch.int32, device=q.device
        )
        kv_indices[..., 0] = idx.view(1, 1, nb).to(torch.int32)

        return BlockMask.from_kv_blocks(
            kv_num_blocks=kv_num_blocks,
            kv_indices=kv_indices,
            full_kv_num_blocks=full_kv_num_blocks,
            full_kv_indices=full_kv_indices,
            BLOCK_SIZE=bs,
            mask_mod=_causal_mask_mod,
            seq_lengths=(T, T),
        )
