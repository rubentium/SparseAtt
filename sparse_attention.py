"""Stochastic sparse attention module separated from dense attention for prototyping."""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
except ImportError:
    create_block_mask = None
    flex_attention = None

try:
    from .config import Qwen3Config
    from .attention import Qwen3Attention, apply_rotary_pos_emb
except ImportError:
    from config import Qwen3Config
    from attention import Qwen3Attention, apply_rotary_pos_emb


class Qwen3SparseStochasticAttention(Qwen3Attention):
    """Block-sparse stochastic attention with a prebuilt mask pool."""

    def __init__(self, config: Qwen3Config, layer_idx: int):
        if create_block_mask is None or flex_attention is None:
            raise ImportError(
                "Sparse attention requires torch.nn.attention.flex_attention support."
            )

        self._create_block_mask = create_block_mask
        self._flex_attention = flex_attention

        super().__init__(config, layer_idx)

        self.seq_len = int(config.sparse_max_seq_length)
        self.block_size = int(config.sparse_block_size)
        self.num_blocks = self.seq_len // self.block_size
        self.mask_pool_size = int(config.sparse_mask_pool_size)

        if self.block_size <= 0:
            raise ValueError("sparse_block_size must be > 0")
        if self.block_size % 64 != 0:
            raise ValueError(
                "sparse_block_size must be divisible by 64 for stable torch.compile flex-attention kernels"
            )
        if self.seq_len <= 0:
            raise ValueError("sparse_max_seq_length must be > 0")
        if self.seq_len % self.block_size != 0:
            raise ValueError(
                f"sparse_max_seq_length ({self.seq_len}) must be divisible by sparse_block_size ({self.block_size})"
            )
        if self.num_blocks < 2:
            raise ValueError("Sparse attention requires at least 2 blocks")
        if self.mask_pool_size <= 0:
            raise ValueError("sparse_mask_pool_size must be > 0")

        self.num_random_blocks = max(
            0,
            min(int(config.sparse_num_random_blocks), self.num_blocks - 1),
        )

        buffer_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.register_buffer(
            "_rt_pool",
            torch.zeros(
                (self.mask_pool_size, self.num_blocks, self.num_random_blocks),
                dtype=torch.int16,
                device=buffer_device,
            ),
        )
        self._mask_pool = self._build_mask_pool(torch.device(buffer_device))

    def _build_mask_pool(self, device: torch.device):
        # Keep mask creation RNG use isolated from model/init RNG streams.
        cpu_rng_state = torch.random.get_rng_state()
        cuda_rng_state = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
        pool = self._build_mask_pool_inner(device)
        torch.random.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state(cuda_rng_state)
        return pool

    def _build_mask_pool_inner(self, device: torch.device):
        pool = []
        block_size = self.block_size
        num_blocks = self.num_blocks
        num_random_blocks = self.num_random_blocks

        def make_mask_mod(rt, bs, nrb):
            def mask_mod(b, h, q_idx, kv_idx):
                q_block = q_idx // bs
                kv_block = kv_idx // bs
                is_local = q_block == kv_block
                if nrb == 0:
                    sparse_pattern = is_local
                else:
                    is_global = kv_block == rt[q_block, 0]
                    for j in range(1, nrb):
                        is_global = is_global | (kv_block == rt[q_block, j])
                    sparse_pattern = is_local | is_global
                return sparse_pattern & (q_idx >= kv_idx)

            return mask_mod

        for i in range(self.mask_pool_size):
            if num_random_blocks > 0:
                for qb in range(num_blocks):
                    perm = torch.randperm(num_blocks - 1, device=self._rt_pool.device)[:num_random_blocks].clone()
                    perm[perm >= qb] += 1
                    self._rt_pool[i, qb] = perm.to(dtype=self._rt_pool.dtype)

            pool.append(
                self._create_block_mask(
                    make_mask_mod(self._rt_pool[i], block_size, num_random_blocks),
                    B=None,
                    H=None,
                    Q_LEN=self.seq_len,
                    KV_LEN=self.seq_len,
                    device=device,
                    BLOCK_SIZE=block_size,
                )
            )

        return pool

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        output_attentions: bool = False,
        block_mask=None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        batch_size, seq_len, _ = hidden_states.size()

        if seq_len != self.seq_len:
            raise ValueError(
                f"Sparse attention requires fixed seq_len={self.seq_len}, got {seq_len}"
            )
        if attention_mask is not None:
            raise ValueError(
                "Sparse attention expects packed fixed-length batches and no additive attention mask."
            )
        if past_key_value is not None or use_cache:
            raise ValueError("Sparse generation/KV-cache is not enabled in this iteration")

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(batch_size, seq_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(batch_size, seq_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        query_states = self.q_norm(query_states)
        key_states = self.k_norm(key_states)

        cos, sin = self.rotary_emb(value_states, position_ids)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        key_states = self._repeat_kv(key_states, self.num_key_value_groups)
        value_states = self._repeat_kv(value_states, self.num_key_value_groups)

        if block_mask is None:
            block_mask = self._mask_pool[0]
        attn_output = self._flex_attention(
            query_states,
            key_states,
            value_states,
            block_mask=block_mask,
            enable_gqa=False,
            kernel_options={"BACKEND": "TRITON"},
        )

        attn_weights = None
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(batch_size, seq_len, self.attention_hidden_size)
        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, None
