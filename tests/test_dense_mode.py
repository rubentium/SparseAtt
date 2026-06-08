"""Unit tests for enable_dense_mode / dense_mode flag."""

import copy
import os
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sparseatt.config import Qwen3Config
from sparseatt.model import Qwen3ForCausalLM
from train import (
    _active_dense_step_interval,
    TrainConfig,
    _apply_dense_mode_for_step,
    _normalize_dense_step_intervals,
    _step_uses_dense_attention,
)


# ---------------------------------------------------------------------------
# Minimal config: tiny model so tests run on CPU in <1 s
# ---------------------------------------------------------------------------
def _tiny_sparse_config(**kwargs) -> Qwen3Config:
    """Two-layer model where both layers are sparse."""
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        tie_word_embeddings=False,
        attention_type="sparse_stochastic",
        sparse_block_size=64,
        sparse_num_random_blocks=1,
        sparse_mask_pool_size=4,
        sparse_max_seq_length=128,
        sparse_mask_cache_dir=None,
    )
    for k, v in kwargs.items():
        setattr(cfg, k, v)
    return cfg


def _make_model(cfg: Qwen3Config) -> Qwen3ForCausalLM:
    model = Qwen3ForCausalLM(cfg)
    model.eval()
    return model


def _input(batch=1, seq=128, vocab=256):
    return torch.randint(0, vocab, (batch, seq))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestEnableDenseMode(unittest.TestCase):

    def test_flag_starts_false(self):
        """All sparse layers should have dense_mode=False after construction."""
        model = _make_model(_tiny_sparse_config())
        for layer in model.model.layers:
            if layer.is_sparse:
                self.assertFalse(layer.self_attn.dense_mode)

    def test_enable_sets_flag(self):
        """enable_dense_mode() must flip dense_mode to True on every sparse layer."""
        model = _make_model(_tiny_sparse_config())
        model.enable_dense_mode()
        for layer in model.model.layers:
            if layer.is_sparse:
                self.assertTrue(layer.self_attn.dense_mode)

    def test_disable_restores_flag(self):
        """enable_dense_mode(False) must restore dense_mode to False."""
        model = _make_model(_tiny_sparse_config())
        model.enable_dense_mode()
        model.enable_dense_mode(False)
        for layer in model.model.layers:
            if layer.is_sparse:
                self.assertFalse(layer.self_attn.dense_mode)

    def test_dense_mode_forward_runs(self):
        """Forward pass must complete without error in dense mode."""
        model = _make_model(_tiny_sparse_config())
        model.enable_dense_mode()
        ids = _input(seq=128)
        with torch.no_grad():
            out = model(input_ids=ids)
        self.assertIn("loss", out)
        self.assertEqual(out["logits"].shape, (1, 128, 256))

    def test_sparse_mode_forward_runs(self):
        """Forward pass must complete without error in sparse mode."""
        model = _make_model(_tiny_sparse_config())
        ids = _input(seq=128)
        with torch.no_grad():
            out = model(input_ids=ids)
        self.assertEqual(out["logits"].shape, (1, 128, 256))

    def test_weights_unchanged_by_mode_switch(self):
        """enable_dense_mode must not alter any model parameters."""
        model = _make_model(_tiny_sparse_config())
        params_before = {n: p.clone() for n, p in model.named_parameters()}
        model.enable_dense_mode()
        model.enable_dense_mode(False)
        for name, p in model.named_parameters():
            self.assertTrue(
                torch.equal(params_before[name], p),
                f"Parameter {name} changed after mode switch",
            )

    def test_outputs_differ_between_modes(self):
        """Sparse and dense mode should produce different logits (different attention patterns)."""
        torch.manual_seed(0)
        model = _make_model(_tiny_sparse_config())
        ids = _input(seq=128)

        with torch.no_grad():
            out_sparse = model(input_ids=ids)["logits"].clone()

        model.enable_dense_mode()
        with torch.no_grad():
            out_dense = model(input_ids=ids)["logits"].clone()

        self.assertFalse(
            torch.allclose(out_sparse, out_dense),
            "Sparse and dense outputs should differ",
        )

    def test_checkpoint_roundtrip(self):
        """Saving and reloading state_dict then enabling dense mode preserves weights."""
        model = _make_model(_tiny_sparse_config())
        state = copy.deepcopy(model.state_dict())

        model2 = _make_model(_tiny_sparse_config())
        model2.load_state_dict(state)
        model2.enable_dense_mode()

        ids = _input(seq=128)
        model.enable_dense_mode()
        with torch.no_grad():
            logits1 = model(input_ids=ids)["logits"]
            logits2 = model2(input_ids=ids)["logits"]

        self.assertTrue(
            torch.allclose(logits1, logits2, atol=1e-5),
            "Reloaded model in dense mode should produce identical logits",
        )

    def test_mixed_sparse_dense_layers(self):
        """Only the listed sparse layers should be affected by enable_dense_mode."""
        cfg = _tiny_sparse_config(sparse_layer_indices=[0])  # only layer 0 is sparse
        model = _make_model(cfg)
        self.assertTrue(model.model.layers[0].is_sparse)
        self.assertFalse(model.model.layers[1].is_sparse)

        model.enable_dense_mode()
        self.assertTrue(model.model.layers[0].self_attn.dense_mode)
        # layer 1 is a plain Qwen3Attention — it has no dense_mode attribute
        self.assertFalse(hasattr(model.model.layers[1].self_attn, "dense_mode"))


class TestDenseStepIntervals(unittest.TestCase):

    def test_normalize_dense_step_intervals_sorts(self):
        intervals = _normalize_dense_step_intervals([[10, 12], [2, 4]])
        self.assertEqual(intervals, [(2, 4), (10, 12)])

    def test_normalize_dense_step_intervals_rejects_overlap(self):
        with self.assertRaisesRegex(ValueError, "non-overlapping"):
            _normalize_dense_step_intervals([[2, 4], [4, 6]])

    def test_step_uses_dense_attention_inclusive(self):
        intervals = [(5, 7), (10, 12)]
        self.assertFalse(_step_uses_dense_attention(4, intervals))
        self.assertTrue(_step_uses_dense_attention(5, intervals))
        self.assertTrue(_step_uses_dense_attention(7, intervals))
        self.assertFalse(_step_uses_dense_attention(8, intervals))
        self.assertTrue(_step_uses_dense_attention(10, intervals))

    def test_active_dense_step_interval_returns_matching_range(self):
        intervals = [(5, 7), (10, 12)]
        self.assertIsNone(_active_dense_step_interval(4, intervals))
        self.assertEqual(_active_dense_step_interval(5, intervals), (5, 7))
        self.assertEqual(_active_dense_step_interval(7, intervals), (5, 7))
        self.assertEqual(_active_dense_step_interval(11, intervals), (10, 12))
        self.assertIsNone(_active_dense_step_interval(13, intervals))

    def test_apply_dense_mode_for_step_switches_sparse_layers(self):
        model = _make_model(_tiny_sparse_config())
        cfg = TrainConfig(attention_type="sparse_stochastic")
        intervals = [(3, 5)]

        dense_active = _apply_dense_mode_for_step(model, cfg, 2, intervals)
        self.assertFalse(dense_active)
        self.assertFalse(model.model.layers[0].self_attn.dense_mode)

        dense_active = _apply_dense_mode_for_step(model, cfg, 3, intervals)
        self.assertTrue(dense_active)
        self.assertTrue(model.model.layers[0].self_attn.dense_mode)

        dense_active = _apply_dense_mode_for_step(model, cfg, 6, intervals)
        self.assertFalse(dense_active)
        self.assertFalse(model.model.layers[0].self_attn.dense_mode)

    def test_train_config_reads_dense_step_intervals(self):
        config_text = """
{
  \"attention\": {
    \"type\": \"sparse_stochastic\",
    \"dense_step_intervals\": [[5, 7], [20, 25]]
  }
}
""".strip()
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            handle.write(config_text)
            path = handle.name

        self.addCleanup(lambda: os.path.exists(path) and os.remove(path))

        cfg = TrainConfig.from_json(path)
        self.assertEqual(cfg.dense_step_intervals, [[5, 7], [20, 25]])


if __name__ == "__main__":
    unittest.main()
