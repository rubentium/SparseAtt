"""Token-level H2O baseline for the deploy-sparsity evaluator (E4).

What this is
------------
H2O (Heavy-Hitter Oracle, Zhang et al. 2023) is a **training-free** KV-cache
sparsification method: keep a fixed per-query budget of past tokens made up of
(a) a **recent window** (always keep the most recent tokens) plus (b) the
**heavy hitters** — the tokens that have received the most attention so far,
ranked by their *accumulated attention score*. Everything else is dropped.

This module applies H2O's **selection policy** inside our teacher-forced
perplexity eval. It is the *expected* training-free baseline a reviewer will ask
for, and it is content-aware (unlike StreamingLLM's purely positional sink+local
pattern).

Faithfulness / caveats (state these in the paper)
-------------------------------------------------
* H2O is natively a *decode-time, per-step KV-eviction* algorithm. Here we apply
  the same keep-set policy in a single teacher-forced forward pass: for query
  position ``i`` we keep the recent window plus the top heavy-hitters ranked by
  the attention key ``j`` has accumulated from queries ``<= i`` (causal cumulative
  column sum of the softmax matrix). This is H2O's policy, not its sequential
  greedy eviction — frame the comparison as "H2O's selection policy applied in
  our eval setting," not "we ran H2O decode."
* It materialises the full O(T^2) attention matrix per head, so it is memory- and
  compute-heavy. We loop over heads to cap peak memory at ~T*T per head; still,
  prefer a smaller ``--eval-len`` (e.g. 2048-4096) and ``--batch-size 1`` for the
  H2O baseline.

Used only by ``eval/sparse_eval.py``; never touches the training path.
"""

from __future__ import annotations

import math
import types

import torch

from sparseatt.attention import apply_rotary_pos_emb


def h2o_token_density(eval_len: int, budget: int) -> float:
    """Mean kept-token fraction over causal positions for a per-query ``budget``.

    Query ``i`` may attend to ``i + 1`` causal keys but keeps at most ``budget`` of
    them, so density = sum_i min(i+1, budget) / sum_i (i+1).
    """
    kept = sum(min(i + 1, budget) for i in range(eval_len))
    causal = sum(i + 1 for i in range(eval_len))
    return float(kept) / float(causal) if causal else 1.0


def h2o_keep_mask(probs: torch.Tensor, budget: int, recent: int, causal: torch.Tensor) -> torch.Tensor:
    """Boolean keep mask ``[B, T, T]`` for one head.

    ``probs[b, q, j]`` is the causal softmax attention from query ``q`` to key ``j``.
    Keeps, for each query ``i``: the recent window ``(i-recent, i]`` plus the top
    ``budget - recent`` non-recent causal keys ranked by accumulated attention
    ``acc[i, j] = sum_{q<=i} probs[q, j]``.
    """
    B, T, _ = probs.shape
    device = probs.device
    # Accumulated attention each key has received from queries up to i.
    acc = torch.cumsum(probs, dim=1)  # [B, T, T]

    idx = torch.arange(T, device=device)
    qi = idx.view(T, 1)
    kj = idx.view(1, T)
    recent_mask = (kj <= qi) & (kj > qi - recent)  # within recent window (causal)
    past_mask = causal & (~recent_mask)            # non-recent causal candidates

    heavy_budget = max(int(budget) - int(recent), 0)
    keep = recent_mask.unsqueeze(0).expand(B, T, T).clone()

    if heavy_budget > 0:
        neg = torch.finfo(acc.dtype).min
        rank = torch.where(past_mask.unsqueeze(0), acc, torch.full_like(acc, neg))
        topk = min(heavy_budget, T)
        vals, inds = torch.topk(rank, k=topk, dim=-1)
        valid = vals > (neg / 2)  # ignore padded (-inf) picks for short rows
        # OR the heavy hitters in via a separate mask. Using keep.scatter_ directly
        # would WRITE valid=False onto recent/diagonal positions that topk picks
        # for rows with fewer than `topk` real candidates (e.g. the first rows),
        # emptying those rows -> all -inf -> softmax NaN.
        heavy = torch.zeros_like(keep)
        heavy.scatter_(-1, inds, valid)
        keep |= heavy

    keep &= causal.unsqueeze(0)
    return keep


def h2o_attention_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask=None,
    position_ids=None,
    past_key_value=None,
    use_cache: bool = False,
    output_attentions: bool = False,
):
    """Drop-in replacement for ``Qwen3Attention.forward`` that applies H2O masking.

    Teacher-forced / packed-causal only (no KV-cache, no padding mask). Reuses the
    instance's own projections and RoPE, so weights are shared with the checkpoint.
    """
    if attention_mask is not None:
        raise ValueError("H2O eval expects packed causal batches (attention_mask=None).")
    if use_cache or past_key_value is not None:
        raise ValueError("H2O eval does not support the KV-cache path.")

    B, T, _ = hidden_states.size()
    q = self.q_proj(hidden_states).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
    k = self.k_proj(hidden_states).view(B, T, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    v = self.v_proj(hidden_states).view(B, T, self.num_key_value_heads, self.head_dim).transpose(1, 2)

    q = self.q_norm(q)
    k = self.k_norm(k)
    cos, sin = self.rotary_emb(v, position_ids)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)

    k = self._repeat_kv(k, self.num_key_value_groups)
    v = self._repeat_kv(v, self.num_key_value_groups)

    budget = int(self._h2o_budget)
    recent = int(self._h2o_recent)
    scale = 1.0 / math.sqrt(self.head_dim)
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=q.device))
    neg_inf = float("-inf")

    head_outputs = []
    for h in range(self.num_heads):
        qh = q[:, h]                       # [B, T, D]
        kh = k[:, h]
        vh = v[:, h]
        scores = torch.matmul(qh, kh.transpose(-1, -2)).float() * scale  # [B, T, T]
        scores = scores.masked_fill(~causal.unsqueeze(0), neg_inf)
        probs = torch.softmax(scores, dim=-1)
        keep = h2o_keep_mask(probs, budget, recent, causal)
        scores_kept = scores.masked_fill(~keep, neg_inf)
        probs_kept = torch.softmax(scores_kept, dim=-1).to(vh.dtype)
        head_outputs.append(torch.matmul(probs_kept, vh))  # [B, T, D]

    attn = torch.stack(head_outputs, dim=1)  # [B, H, T, D]
    attn = attn.transpose(1, 2).contiguous().reshape(B, T, self.attention_hidden_size)
    attn = self.o_proj(attn)
    return attn, None, None


def install_h2o(model, *, budget: int, recent: int) -> None:
    """Patch every attention layer of a (dense) model to use the H2O keep policy.

    Eval-only: mutates instance ``forward`` bindings and attaches ``_h2o_budget`` /
    ``_h2o_recent``. Build a fresh model per run; there is no uninstall.
    """
    for layer in model.model.layers:
        attn = layer.self_attn
        attn._h2o_budget = int(budget)
        attn._h2o_recent = int(recent)
        attn.forward = types.MethodType(h2o_attention_forward, attn)
