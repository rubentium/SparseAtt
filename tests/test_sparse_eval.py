"""CPU-runnable tests for the deploy-sparsity evaluator (eval/sparse_eval.py).

These avoid the flex-attention/Triton sparse kernel (which needs CUDA): they
cover the pure packing math, the dense-deploy perplexity path, the realized
block-density accounting, and the streaming deploy pattern's mask structure.
Tests that need the sparse kernel are skipped automatically when flex-attention
is unavailable.
"""

import math
import os
import sys

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.sparse_eval import (  # noqa: E402
    evaluate_perplexity,
    load_model_for_deploy,
    pack_token_stream,
)
from sparseatt import Qwen3Config, Qwen3ForCausalLM  # noqa: E402
from sparseatt.sparse_attention import create_block_mask  # noqa: E402

FLEX_AVAILABLE = create_block_mask is not None


def _tiny_dense_config(seq_len: int = 16) -> Qwen3Config:
    return Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        tie_word_embeddings=True,
        attention_type="dense",
    )


def test_pack_token_stream_basic():
    tokens = torch.arange(25)
    windows = pack_token_stream(tokens, eval_len=8, max_windows=None)
    assert windows.shape == (3, 8)  # 25 // 8 == 3, trailing token dropped
    assert torch.equal(windows[0], torch.arange(8))
    assert torch.equal(windows[1], torch.arange(8, 16))


def test_pack_token_stream_max_windows():
    tokens = torch.arange(100)
    windows = pack_token_stream(tokens, eval_len=10, max_windows=4)
    assert windows.shape == (4, 10)


def test_pack_token_stream_too_short():
    with pytest.raises(ValueError):
        pack_token_stream(torch.arange(5), eval_len=8, max_windows=None)


def test_dense_deploy_perplexity_runs_on_cpu():
    torch.manual_seed(0)
    config = _tiny_dense_config()
    model = Qwen3ForCausalLM(config).to(torch.float32).eval()
    windows = torch.randint(0, config.vocab_size, (3, 16))
    metrics = evaluate_perplexity(
        model=model,
        windows=windows,
        deploy_sparsity="dense",
        mask_mode="resampled",
        batch_size=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert metrics["tokens"] == 3 * 15  # (eval_len - 1) shifted targets per window
    assert metrics["windows"] == 3
    assert metrics["realized_block_density"] == 1.0
    assert math.isfinite(metrics["perplexity"]) and metrics["perplexity"] > 0


@pytest.mark.skipif(not FLEX_AVAILABLE, reason="flex_attention unavailable")
def test_realized_density_random_vs_dense():
    """A sparse layer's realized density must be < 1 and rise with the budget."""
    config = Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        attention_type="sparse_stochastic", sparse_block_size=64,
        sparse_max_seq_length=64 * 8, sparse_num_random_blocks=1, sparse_mask_pool_size=4,
        sparse_layer_indices=None,
    )
    layer = Qwen3ForCausalLM(config).model.layers[0].self_attn
    layer.set_deploy_masks(pattern="random", num_random_blocks=1, pool_size=4, seed=0)
    d1 = layer.realized_block_density()
    layer.set_deploy_masks(pattern="random", num_random_blocks=4, pool_size=4, seed=0)
    d4 = layer.realized_block_density()
    assert 0.0 < d1 < 1.0
    assert d4 >= d1  # more random blocks => denser


@pytest.mark.skipif(not FLEX_AVAILABLE, reason="flex_attention unavailable")
def test_streaming_pattern_density_matches_formula():
    """Streaming (sink + local) density = sum(min(qb+1, 2)) / sum(qb+1)."""
    num_blocks = 8
    config = Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        attention_type="sparse_stochastic", sparse_block_size=64,
        sparse_max_seq_length=64 * num_blocks, sparse_num_random_blocks=1,
        sparse_mask_pool_size=4, sparse_layer_indices=None,
    )
    layer = Qwen3ForCausalLM(config).model.layers[0].self_attn
    layer.set_deploy_masks(pattern="streaming", num_random_blocks=1)
    attended = sum(min(qb + 1, 2) for qb in range(num_blocks))  # diagonal + sink(block 0)
    causal = sum(qb + 1 for qb in range(num_blocks))
    assert math.isclose(layer.realized_block_density(), attended / causal, rel_tol=1e-6)
    assert len(layer._mask_pool) == 1  # deterministic => pool of 1


# --------------------------------------------------------------------------- #
# H2O baseline (eval/h2o.py) — pure torch, no flex kernel needed.
# --------------------------------------------------------------------------- #
def test_h2o_token_density_bounds():
    from eval.h2o import h2o_token_density

    assert h2o_token_density(eval_len=128, budget=1000) == 1.0  # budget >= len => dense
    d = h2o_token_density(eval_len=128, budget=16)
    assert 0.0 < d < 1.0


def test_h2o_keep_mask_budget_and_recency():
    from eval.h2o import h2o_keep_mask

    T, budget, recent = 12, 4, 2
    torch.manual_seed(0)
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool))
    scores = torch.randn(1, T, T).masked_fill(~causal.unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    keep = h2o_keep_mask(probs, budget=budget, recent=recent, causal=causal)
    # Never exceed the per-query budget, never attend to the future.
    assert keep.sum(-1).max().item() <= budget
    assert not (keep & ~causal.unsqueeze(0)).any()
    # The most recent `recent` causal tokens are always kept.
    for i in range(T):
        for j in range(max(0, i - recent + 1), i + 1):
            assert keep[0, i, j]


def test_h2o_end_to_end_cpu():
    from eval.h2o import install_h2o
    from eval.sparse_eval import evaluate_perplexity

    torch.manual_seed(0)
    config = _tiny_dense_config()
    model = Qwen3ForCausalLM(config).to(torch.float32).eval()
    install_h2o(model, budget=6, recent=2)
    windows = torch.randint(0, config.vocab_size, (2, 16))
    metrics = evaluate_perplexity(
        model=model,
        windows=windows,
        deploy_sparsity="6",  # non-dense => H2O-patched attention is exercised
        mask_mode="resampled",
        batch_size=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert metrics["tokens"] == 2 * 15
    assert math.isfinite(metrics["perplexity"]) and metrics["perplexity"] > 0
