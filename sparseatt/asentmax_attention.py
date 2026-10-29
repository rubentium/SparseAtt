"""
ASEntmax baseline — arm #3 of the elasticity study.

Adaptive-Scalable Entmax: alpha-entmax attention (exact zeros -> content-adaptive
token-level sparsity) with a learnable per-head temperature that interpolates the
distribution between sparse and dense regimes. This is NOT block-sparse and has no
dial-able block-density budget; it is included as a *trained-sparse* alternative,
chiefly for the length-generalization comparison.

Dense manual path (entmax cannot be fused into SDPA/FlexAttention).

Ref: Long-Context Generalization with Sparse Attention (ASEntmax, arXiv:2506.16640,
ICLR 2026).
"""
from typing import Optional, Tuple
import math

import torch
import torch.nn as nn

from .attention import Qwen3Attention, apply_rotary_pos_emb

try:
    from entmax import entmax15, entmax_bisect
except Exception:  # pragma: no cover
    entmax15 = None
    entmax_bisect = None


class Qwen3ASEntmaxAttention(Qwen3Attention):
    """alpha-entmax attention with a learnable temperature (ASEntmax)."""

    def __init__(self, config, layer_idx: int):
        super().__init__(config, layer_idx)
        if entmax15 is None:
            raise ImportError("ASEntmax requires the `entmax` package (pip install entmax)")
        self.alpha = float(getattr(config, "asentmax_alpha", 1.5))
        learn = bool(getattr(config, "asentmax_learn_temp", True))
        init_temp = float(getattr(config, "asentmax_init_temp", 1.0))
        log_t = torch.full((self.num_heads, 1, 1), math.log(init_temp), dtype=torch.float32)
        if learn:
            self.log_temp = nn.Parameter(log_t)
        else:
            self.register_buffer("log_temp", log_t, persistent=False)
        self.dense_mode = False

    def _entmax(self, scores: torch.Tensor) -> torch.Tensor:
        if abs(self.alpha - 1.5) < 1e-6:
            return entmax15(scores, dim=-1)
        return entmax_bisect(scores, alpha=self.alpha, dim=-1)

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

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale        # [B,H,T,T]
        temp = torch.exp(self.log_temp)                              # [H,1,1]
        scores = scores * temp                                      # learnable temperature

        qpos = torch.arange(T, device=q.device)
        causal = qpos[None, :] <= qpos[:, None]                     # [T,T]
        # large finite negative (not -inf) so entmax stays numerically safe
        scores = scores.float().masked_fill(~causal[None, None], -1e9)

        p = self._entmax(scores).to(v.dtype)                        # exact zeros -> sparse
        out = torch.matmul(p, v)
        out = out.transpose(1, 2).contiguous().reshape(B, T, self.attention_hidden_size)
        return self.o_proj(out), None, None
