import json
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch

from eval.quest_selector import quest_block_scores
from eval.selector_eval import (
    Qwen3Config,
    Qwen3ForCausalLM,
    _h2o_accumulated_history,
    _h2o_build_block_mask,
    _moba_build_block_mask,
    _quest_build_block_mask,
    _sink_local_build_block_mask,
    _sliding_build_block_mask,
    _chunked_cross_entropy_sum,
    load_selector_model,
)


def test_quest_scores_match_bruteforce_upper_bound():
    torch.manual_seed(0)
    query = torch.randn(1, 2, 8, 4)
    key = torch.randn(1, 2, 8, 4)
    scores = quest_block_scores(query, key, block_size=2)

    for head in range(2):
        for query_block in range(4):
            pooled_query = query[
                0, head, query_block * 2 : (query_block + 1) * 2
            ].mean(dim=0)
            for key_block in range(4):
                block_keys = key[
                    0, head, key_block * 2 : (key_block + 1) * 2
                ]
                selected_bound = torch.where(
                    pooled_query >= 0,
                    block_keys.amax(dim=0),
                    block_keys.amin(dim=0),
                )
                expected = (selected_bound * pooled_query).sum()
                expected /= pooled_query.numel() ** 0.5
                torch.testing.assert_close(
                    scores[0, head, query_block, key_block], expected
                )


def test_quest_scores_validate_block_size():
    query = torch.randn(1, 1, 7, 4)
    key = torch.randn(1, 1, 7, 4)
    try:
        quest_block_scores(query, key, block_size=2)
    except ValueError as error:
        assert "not divisible" in str(error)
    else:
        raise AssertionError("Expected invalid sequence length to fail")


def test_sliding_uses_total_budget_including_diagonal():
    attention = type("Attention", (), {"block_size": 2, "top_k": 3})()
    query = torch.zeros(1, 1, 8, 2)
    block_mask = _sliding_build_block_mask(attention, query, query)

    assert block_mask.kv_num_blocks[0, 0].tolist() == [1, 1, 1, 1]
    assert block_mask.full_kv_num_blocks[0, 0].tolist() == [0, 1, 2, 2]
    assert block_mask.full_kv_num_blocks.is_contiguous()
    assert block_mask.full_kv_indices[0, 0, 3, :2].tolist() == [1, 2]


def test_content_selectors_use_exact_total_budget():
    torch.manual_seed(1)
    attention = type("Attention", (), {"block_size": 2, "top_k": 3})()
    query = torch.randn(1, 1, 8, 2)
    key = torch.randn(1, 1, 8, 2)

    for builder in (
        _moba_build_block_mask,
        _quest_build_block_mask,
        _h2o_build_block_mask,
        _sink_local_build_block_mask,
    ):
        block_mask = builder(attention, query, key)
        total = (
            block_mask.kv_num_blocks + block_mask.full_kv_num_blocks
        )[0, 0]
        assert total.tolist() == [1, 2, 3, 3]


def test_sink_local_keeps_sink_and_newest_blocks():
    attention = type("Attention", (), {"block_size": 2, "top_k": 4})()
    query = torch.zeros(1, 1, 12, 2)
    block_mask = _sink_local_build_block_mask(attention, query, query)
    selected = block_mask.full_kv_indices[0, 0, 5, :3].tolist()

    assert set(selected) == {0, 3, 4}


def test_h2o_keeps_fixed_recent_share():
    torch.manual_seed(3)
    attention = type("Attention", (), {"block_size": 2, "top_k": 5})()
    query = torch.randn(1, 1, 12, 2)
    key = torch.randn(1, 1, 12, 2)
    block_mask = _h2o_build_block_mask(attention, query, key)
    selected = set(block_mask.full_kv_indices[0, 0, 5, :4].tolist())

    assert {3, 4}.issubset(selected)


def test_h2o_history_is_exclusive_cumulative_attention():
    probabilities = torch.tensor(
        [[[[0.7, 0.3], [0.2, 0.8], [0.6, 0.4]]]]
    )
    history = _h2o_accumulated_history(probabilities)

    expected = torch.tensor(
        [[[[0.0, 0.0], [0.7, 0.3], [0.9, 1.1]]]]
    )
    torch.testing.assert_close(history, expected)


def test_chunked_cross_entropy_matches_full_loss():
    torch.manual_seed(2)
    logits = torch.randn(2, 11, 17)
    targets = torch.randint(0, 17, (2, 11))
    expected = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        reduction="sum",
    )
    actual = _chunked_cross_entropy_sum(
        logits,
        targets,
        chunk_tokens=3,
    )
    torch.testing.assert_close(actual, expected.to(torch.float64))


def test_selector_model_uses_sparse_attention_and_budget_builder():
    torch.manual_seed(2)
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=16,
        tie_word_embeddings=False,
    )
    dense_model = Qwen3ForCausalLM(config)
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory)
        (checkpoint / "config.json").write_text(json.dumps(asdict(config)))
        torch.save(dense_model.state_dict(), checkpoint / "model.pt")

        for selector, builder in (
            ("quest", _quest_build_block_mask),
            ("h2o", _h2o_build_block_mask),
            ("sink_local", _sink_local_build_block_mask),
        ):
            narrow = load_selector_model(
                checkpoint,
                selector,
                top_k=1,
                block_size=2,
                device=torch.device("cpu"),
                dtype=torch.float32,
                compile_model=False,
            )
            attention = narrow.model.layers[0].self_attn
            assert type(attention).__name__ == "Qwen3MoBAAttention"
            assert attention.top_k == 1
            assert attention.block_size == 2
            assert attention._build_block_mask.__func__ is builder
            if selector == "h2o":
                assert hasattr(attention._flex_attention, "_torchdynamo_orig_callable")
