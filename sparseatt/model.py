"""
Qwen3 Model Architecture.

Contains the MLP, decoder layers, and full model classes.
"""

from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import Qwen3Config
from .attention import Qwen3RMSNorm, Qwen3Attention
from .sparse_attention import Qwen3SparseStochasticAttention
from .moba_attention import Qwen3MoBAAttention
from .asentmax_attention import Qwen3ASEntmaxAttention


class Qwen3MLP(nn.Module):
    """MLP module for Qwen3 with SwiGLU activation."""
    
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Qwen3DecoderLayer(nn.Module):
    """A single transformer decoder layer for Qwen3."""
    
    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.is_sparse = config.is_layer_sparse(layer_idx)

        if self.is_sparse:
            self.self_attn = Qwen3SparseStochasticAttention(config, layer_idx, mask_cache_dir=config.sparse_mask_cache_dir)
        elif config.attention_type == "moba":
            self.self_attn = Qwen3MoBAAttention(config, layer_idx)
        elif config.attention_type == "asentmax":
            self.self_attn = Qwen3ASEntmaxAttention(config, layer_idx)
        else:
            self.self_attn = Qwen3Attention(config, layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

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
        # Self attention with residual
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        
        attn_kwargs = dict(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            use_cache=use_cache,
            output_attentions=output_attentions,
        )
        if self.is_sparse:
            attn_kwargs["block_mask"] = block_mask
        hidden_states, attn_weights, present_key_value = self.self_attn(**attn_kwargs)
        hidden_states = residual + hidden_states
        
        # MLP with residual
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        
        return hidden_states, attn_weights, present_key_value


class Qwen3Model(nn.Module):
    """The Qwen3 model outputting raw hidden-states without any head on top."""
    
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.config = config
        self.checkpoint_activations = config.checkpoint_activations
        print(f"Checkpoint activations: {self.checkpoint_activations}")
        self.vocab_size = config.vocab_size
        
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            Qwen3DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)
        ])
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        sparse_indices=None,
    ) -> Tuple:
        batch_size, seq_len = input_ids.shape
        
        # Get embeddings
        hidden_states = self.embed_tokens(input_ids)
        
        # Create position_ids if not provided
        if position_ids is None:
            past_seen_tokens = past_key_values[0][0].shape[2] if past_key_values is not None else 0
            position_ids = torch.arange(
                past_seen_tokens, past_seen_tokens + seq_len, dtype=torch.long, device=input_ids.device
            ).unsqueeze(0).expand(batch_size, -1)
        
        # Masking strategy.
        #
        # attention_mask=None is the caller's contract for "packed, fully causal,
        # no padding". In that case dense (and dense_mode) layers skip building an
        # explicit additive mask and take SDPA's is_causal fast path, which keeps
        # the Flash backend eligible and applies the causal upper-triangle skip
        # (~halves attention work). Passing an explicit float mask would instead
        # force SDPA onto the memory-efficient/math backend with no causal skip.
        #
        # Any data-dependent padding detection is done by the caller in eager mode
        # (see _model_attention_mask in train.py), mirroring how sparse mask indices
        # are selected outside the compiled graph to avoid graph breaks / recompiles.
        #
        # A provided attention_mask tensor is treated as possibly padded and forces
        # the explicit additive mask path. A KV-cache offset (past_key_values set)
        # also forces it, because q_len != kv_len breaks is_causal's square-alignment
        # assumption.
        packed_causal = attention_mask is None and past_key_values is None

        # Only the explicit-mask path (padding, or KV-cache decode) ever consumes a
        # concrete padding mask. In the packed_causal fast path it is never read, so
        # leave attention_mask as None and skip even this allocation. Everything below
        # that touches attention_mask is guarded by `not packed_causal`.
        if attention_mask is None and not packed_causal:
            attention_mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device=input_ids.device)

        # A sparse layer running in dense_mode behaves like a dense layer for masking purposes.
        def _is_effectively_dense(layer):
            return not layer.is_sparse or layer.self_attn.dense_mode

        has_any_truly_sparse = any(layer.is_sparse and not layer.self_attn.dense_mode for layer in self.layers)
        has_any_effectively_dense = any(_is_effectively_dense(layer) for layer in self.layers)
        if has_any_truly_sparse and not packed_causal and (attention_mask == 0).any():
            raise ValueError(
                "Sparse attention currently supports packed fixed-length batches only"
            )

        # Build the explicit additive causal mask only when the is_causal fast path
        # cannot be used. When packed_causal is True, dense layers receive
        # attention_mask=None below and use SDPA is_causal instead.
        causal_mask = (
            self._prepare_causal_mask(attention_mask, hidden_states, past_key_values)
            if (has_any_effectively_dense and not packed_causal)
            else None
        )
        
        # Initialize outputs
        all_hidden_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None
        next_cache = () if use_cache else None
        
        # Forward through layers
        for idx, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            
            past_key_value = past_key_values[idx] if past_key_values is not None else None
            block_mask = sparse_indices[idx] if sparse_indices is not None else None
            layer_attn_mask = causal_mask if _is_effectively_dense(decoder_layer) else None
            if self.checkpoint_activations:
                hidden_states, attn_weights, present_key_value = checkpoint(
                    decoder_layer,
                    hidden_states,
                    attention_mask=layer_attn_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    use_cache=use_cache,
                    output_attentions=output_attentions,
                    block_mask=block_mask,
                    use_reentrant=False
                )
            else:
                hidden_states, attn_weights, present_key_value = decoder_layer(
                    hidden_states,
                    attention_mask=layer_attn_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    use_cache=use_cache,
                    output_attentions=output_attentions,
                    block_mask=block_mask,
                )
            
            if use_cache:
                next_cache += (present_key_value,)
            
            if output_attentions:
                all_attentions += (attn_weights,)
        
        # Final layer norm
        hidden_states = self.norm(hidden_states)
        
        if output_hidden_states:
            all_hidden_states += (hidden_states,)
        
        return hidden_states, next_cache, all_hidden_states, all_attentions
    
    def _prepare_causal_mask(
        self,
        attention_mask: torch.Tensor,
        hidden_states: torch.Tensor,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]],
    ) -> torch.Tensor:
        """Prepare the causal attention mask."""
        batch_size, seq_len = attention_mask.shape
        dtype = hidden_states.dtype
        device = hidden_states.device
        
        past_seen_tokens = past_key_values[0][0].shape[2] if past_key_values is not None else 0
        total_len = past_seen_tokens + seq_len
        
        # Create causal mask
        causal_mask = torch.zeros((seq_len, total_len), dtype=dtype, device=device)
        
        if seq_len > 1:
            mask = torch.full((seq_len, seq_len), float("-inf"), dtype=dtype, device=device)
            mask = torch.triu(mask, diagonal=1)
            causal_mask[:, past_seen_tokens:] = mask
        
        # Expand for batch and heads
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
        
        # Apply padding mask if needed
        if attention_mask is not None and (attention_mask == 0).any():
            expanded_mask = attention_mask[:, None, None, :].to(dtype=torch.float32)
            inverted_mask = (1.0 - expanded_mask) * torch.finfo(dtype).min
            causal_mask = causal_mask + inverted_mask.to(dtype=dtype)
        
        return causal_mask


class Qwen3ForCausalLM(nn.Module):
    """Qwen3 model with a causal language modeling head."""
    
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.config = config
        self.model = Qwen3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # Tie weights if specified
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize weights using the model's initializer_range."""
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)

    def enable_dense_mode(self, enabled: bool = True) -> None:
        """Switch all sparse attention layers to/from standard causal SDPA.

        Call this after loading a sparse checkpoint to continue training in
        dense mode without changing any weights:

            model = Qwen3ForCausalLM(config)
            model.load_state_dict(torch.load("checkpoint/pytorch_model.bin"))
            model.enable_dense_mode()
        """
        for layer in self.model.layers:
            if layer.is_sparse:
                layer.self_attn.dense_mode = enabled

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        labels: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        sparse_indices=None,
    ) -> dict:
        hidden_states, next_cache, all_hidden_states, all_attentions = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            sparse_indices=sparse_indices,
        )
        
        loss = None
        logits = None
        # Long-context memory saver: chunked cross-entropy never materialises the full
        # (T, vocab) logits or its gradient (~2x9GB at 32k). Engaged only for seq>8192 with
        # labels, so all existing <=8k behaviour is unchanged (still returns full logits).
        if labels is not None and hidden_states.shape[1] > 8192:
            loss = self._chunked_cross_entropy(hidden_states, labels, chunk_size=4096)
        else:
            logits = self.lm_head(hidden_states)
            if labels is not None:
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, self.config.vocab_size),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
        
        return {
            "loss": loss,
            "logits": logits,
            "past_key_values": next_cache,
            "hidden_states": all_hidden_states,
            "attentions": all_attentions,
        }
    
    def _chunked_cross_entropy(self, hidden_states, labels, chunk_size=4096):
        """Memory-efficient CE: streams the LM head over token chunks with per-chunk
        gradient checkpointing, so the full (T, vocab) logits and its gradient are never
        materialised. Numerically identical to a single mean F.cross_entropy."""
        import torch.utils.checkpoint as _ckpt
        H = hidden_states.shape[-1]
        sh = hidden_states[..., :-1, :].reshape(-1, H)
        sl = labels[..., 1:].reshape(-1)
        w = self.lm_head.weight
        n_valid = (sl != -100).sum().clamp(min=1)
        total = hidden_states.new_zeros(())

        def _chunk_loss(h, lb, weight):
            lg = F.linear(h, weight)
            return F.cross_entropy(lg, lb, ignore_index=-100, reduction="sum")

        for i in range(0, sh.shape[0], chunk_size):
            h = sh[i:i + chunk_size]
            lb = sl[i:i + chunk_size]
            if self.training:
                total = total + _ckpt.checkpoint(_chunk_loss, h, lb, w, use_reentrant=False)
            else:
                total = total + _chunk_loss(h, lb, w)
        return total / n_valid

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        do_sample: bool = True,
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Simple generation method with sampling."""
        if self.config.attention_type == "sparse_stochastic":
            raise NotImplementedError(
                "Sparse generation is intentionally out of scope in this iteration."
            )

        if eos_token_id is None:
            eos_token_id = self.config.eos_token_id
        if pad_token_id is None:
            pad_token_id = eos_token_id
        
        generated = input_ids
        past_key_values = None
        
        for _ in range(max_new_tokens):
            if past_key_values is None:
                outputs = self.forward(input_ids=generated, use_cache=True)
            else:
                outputs = self.forward(
                    input_ids=generated[:, -1:],
                    past_key_values=past_key_values,
                    use_cache=True,
                )
            
            logits = outputs["logits"][:, -1, :]
            past_key_values = outputs["past_key_values"]
            
            if temperature > 0:
                logits = logits / temperature
            
            if top_k > 0:
                top_k_logits, top_k_indices = torch.topk(logits, top_k, dim=-1)
                logits = torch.full_like(logits, float("-inf"))
                logits.scatter_(-1, top_k_indices, top_k_logits)
            
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(-1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = float("-inf")
            
            if do_sample:
                probs = F.softmax(logits, dim=-1)
                probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
                if probs.sum() == 0:
                    probs = torch.ones_like(probs) / probs.shape[-1]
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            
            generated = torch.cat([generated, next_token], dim=-1)
            
            if (next_token == eos_token_id).all():
                break
        
        return generated
    
    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.bfloat16,
        config_overrides: Optional[dict] = None,
    ) -> "Qwen3ForCausalLM":
        """Load a pretrained Qwen3 model from a local directory."""
        import os
        
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        config_path = os.path.join(model_path, "config.json")
        config = Qwen3Config.from_json(config_path)
        if config_overrides:
            for key, value in config_overrides.items():
                if hasattr(config, key):
                    setattr(config, key, value)
        
        model = cls(config)
        
        weights_path = os.path.join(model_path, "model.safetensors")
        if os.path.exists(weights_path):
            from safetensors.torch import load_file
            state_dict = load_file(weights_path)
        else:
            weights_path = os.path.join(model_path, "pytorch_model.bin")
            state_dict = torch.load(weights_path, map_location="cpu")
        
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            print(f"[load] missing={len(missing)} unexpected={len(unexpected)}")
            if missing: print("    missing[:10]:", missing[:10])
            if unexpected: print("    unexpected[:10]:", unexpected[:10])
        model = model.to(device=device, dtype=dtype)
        model.eval()
        
        return model


def load_tokenizer(model_path: str):
    """Load the tokenizer for Qwen3."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
