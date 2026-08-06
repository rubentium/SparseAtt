"""Pure tensor operations for Quest-style block scoring."""

from __future__ import annotations

import math

import torch


def quest_block_scores(q: torch.Tensor, k: torch.Tensor, block_size: int):
    """Return query-dependent upper bounds for each query/key block pair."""
    batch, heads, tokens, head_dim = q.shape
    if tokens % block_size:
        raise ValueError(
            f"Sequence length {tokens} is not divisible by block size {block_size}"
        )
    blocks = tokens // block_size
    query_blocks = q.reshape(
        batch, heads, blocks, block_size, head_dim
    ).mean(dim=3)
    key_blocks = k.reshape(batch, heads, blocks, block_size, head_dim)
    key_min = key_blocks.amin(dim=3)
    key_max = key_blocks.amax(dim=3)
    positive_query = query_blocks.clamp_min(0)
    negative_query = query_blocks.clamp_max(0)
    scores = torch.matmul(positive_query, key_max.transpose(-2, -1))
    scores += torch.matmul(negative_query, key_min.transpose(-2, -1))
    return scores / math.sqrt(head_dim)
