"""Unit tests for checkpoint save/load: dataloader position and RNG state."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from sparseatt.config import Qwen3Config
from sparseatt.model import Qwen3ForCausalLM
from train import TrainConfig, save_checkpoint, load_checkpoint


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tiny_config() -> Qwen3Config:
    return Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        tie_word_embeddings=False,
        attention_type="dense",
    )


def _dummy_model():
    m = Qwen3ForCausalLM(_tiny_config())
    return m


def _dummy_optimizer(model):
    opt = AdamW(model.parameters(), lr=1e-3)
    # Take one step so the state dict is non-trivial.
    ids = torch.randint(0, 256, (1, 8))
    loss = model(input_ids=ids, labels=ids)["loss"]
    loss.backward()
    opt.step()
    opt.zero_grad()
    return opt


def _dummy_scheduler(optimizer):
    return LambdaLR(optimizer, lr_lambda=lambda step: 1.0)


def _minimal_config(output_dir: str) -> TrainConfig:
    cfg = TrainConfig()
    cfg.output_dir = output_dir
    cfg.wandb_enabled = False
    return cfg


def _save(tmpdir, step, epoch, micro_step, mask_rng, model=None, opt=None, sched=None):
    """Convenience: create model/opt/sched if not supplied, save, return them."""
    if model is None:
        model = _dummy_model()
    if opt is None:
        opt = _dummy_optimizer(model)
    if sched is None:
        sched = _dummy_scheduler(opt)
    cfg = _minimal_config(tmpdir)
    save_checkpoint(model, opt, sched, step, cfg, rank=0,
                    epoch=epoch, micro_step=micro_step, mask_rng=mask_rng)
    return model, opt, sched


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSaveCheckpointFiles(unittest.TestCase):
    """save_checkpoint writes the expected files."""

    def setUp(self):
        self._tmp = tempfile.mkdtemp()

    def test_model_file_exists(self):
        _save(self._tmp, step=100, epoch=0, micro_step=50, mask_rng=None)
        self.assertTrue((Path(self._tmp) / "checkpoint-100" / "model.pt").exists())

    def test_training_state_file_exists(self):
        _save(self._tmp, step=100, epoch=1, micro_step=20, mask_rng=None)
        self.assertTrue((Path(self._tmp) / "checkpoint-100" / "training_state.pt").exists())

    def test_rng_state_file_exists(self):
        _save(self._tmp, step=100, epoch=0, micro_step=0, mask_rng=None)
        self.assertTrue((Path(self._tmp) / "checkpoint-100" / "rng_state_rank0.pt").exists())

    def test_config_json_exists(self):
        _save(self._tmp, step=100, epoch=0, micro_step=0, mask_rng=None)
        self.assertTrue((Path(self._tmp) / "checkpoint-100" / "config.json").exists())

    def test_training_state_contains_epoch_and_micro_step(self):
        _save(self._tmp, step=200, epoch=3, micro_step=77, mask_rng=None)
        state = torch.load(Path(self._tmp) / "checkpoint-200" / "training_state.pt",
                           weights_only=True)
        self.assertEqual(state["epoch"], 3)
        self.assertEqual(state["micro_step"], 77)
        self.assertEqual(state["step"], 200)


class TestRngStatePersistence(unittest.TestCase):
    """RNG states saved by save_checkpoint are restored by load_checkpoint."""

    def setUp(self):
        self._tmp = tempfile.mkdtemp()

    def _checkpoint_dir(self, step):
        return str(Path(self._tmp) / f"checkpoint-{step}")

    def test_torch_rng_restored(self):
        torch.manual_seed(99)
        model, opt, sched = _save(self._tmp, step=10, epoch=0, micro_step=5, mask_rng=None)

        # Advance the RNG so it's in a different state
        _ = torch.randn(100)
        rng_after_advance = torch.get_rng_state().clone()

        # load_checkpoint should restore to the saved state
        model2 = _dummy_model()
        opt2 = AdamW(model2.parameters(), lr=1e-3)
        sched2 = _dummy_scheduler(opt2)
        load_checkpoint(self._checkpoint_dir(10), model2, opt2, sched2,
                        device=torch.device("cpu"), rank=0)

        restored = torch.get_rng_state()
        # After restore the next draw should equal what was drawn just after save
        torch.manual_seed(99)  # reset to the same point
        _save(self._tmp, step=11, epoch=0, micro_step=0, mask_rng=None)  # re-saves same RNG
        torch.set_rng_state(restored)
        val_restored = torch.randn(4)

        torch.manual_seed(99)
        _save(self._tmp, step=12, epoch=0, micro_step=0, mask_rng=None)
        val_reference = torch.randn(4)

        self.assertTrue(torch.allclose(val_restored, val_reference),
                        "torch CPU RNG not restored correctly")

    def test_numpy_rng_restored(self):
        np.random.seed(7)
        ref_draw = np.random.rand(10).copy()

        np.random.seed(7)  # reset to the same starting point
        _save(self._tmp, step=20, epoch=0, micro_step=0, mask_rng=None)

        # Advance numpy RNG
        np.random.rand(1000)

        model2 = _dummy_model()
        opt2 = AdamW(model2.parameters(), lr=1e-3)
        sched2 = _dummy_scheduler(opt2)
        load_checkpoint(self._checkpoint_dir(20), model2, opt2, sched2,
                        device=torch.device("cpu"), rank=0)

        restored_draw = np.random.rand(10)
        np.testing.assert_array_equal(restored_draw, ref_draw,
                                      err_msg="numpy global RNG not restored correctly")

    def test_mask_rng_state_saved_and_returned(self):
        mask_rng = np.random.RandomState(42)
        _ = mask_rng.randint(0, 100, size=50)  # advance it
        ref_draw = mask_rng.randint(0, 100, size=10).copy()

        # Reset and advance to same point, then save
        mask_rng2 = np.random.RandomState(42)
        _ = mask_rng2.randint(0, 100, size=50)
        _save(self._tmp, step=30, epoch=0, micro_step=0, mask_rng=mask_rng2)

        model3 = _dummy_model()
        opt3 = AdamW(model3.parameters(), lr=1e-3)
        sched3 = _dummy_scheduler(opt3)
        _, _, _, rng_bundle = load_checkpoint(
            self._checkpoint_dir(30), model3, opt3, sched3,
            device=torch.device("cpu"), rank=0
        )

        self.assertIsNotNone(rng_bundle, "rng_bundle should not be None")
        saved_mask_state = rng_bundle.get("mask_rng")
        self.assertIsNotNone(saved_mask_state, "mask_rng state missing from bundle")

        restored_mask_rng = np.random.RandomState()
        restored_mask_rng.set_state(saved_mask_state)
        restored_draw = restored_mask_rng.randint(0, 100, size=10)
        np.testing.assert_array_equal(restored_draw, ref_draw,
                                      err_msg="mask_rng not restored correctly")


class TestLoadCheckpointReturns(unittest.TestCase):
    """load_checkpoint returns the correct (step, epoch, micro_step, rng_state) tuple."""

    def setUp(self):
        self._tmp = tempfile.mkdtemp()

    def _ckpt(self, step):
        return str(Path(self._tmp) / f"checkpoint-{step}")

    def _roundtrip(self, step, epoch, micro_step):
        model, opt, sched = _save(self._tmp, step=step, epoch=epoch,
                                   micro_step=micro_step, mask_rng=None)
        model2 = _dummy_model()
        opt2 = AdamW(model2.parameters(), lr=1e-3)
        sched2 = _dummy_scheduler(opt2)
        return load_checkpoint(self._ckpt(step), model2, opt2, sched2,
                               device=torch.device("cpu"), rank=0)

    def test_step_returned(self):
        step, _, _, _ = self._roundtrip(500, 2, 33)
        self.assertEqual(step, 500)

    def test_epoch_returned(self):
        _, epoch, _, _ = self._roundtrip(501, 3, 0)
        self.assertEqual(epoch, 3)

    def test_micro_step_returned(self):
        _, _, micro_step, _ = self._roundtrip(502, 0, 128)
        self.assertEqual(micro_step, 128)

    def test_missing_rng_file_returns_none(self):
        """Checkpoints without an rng file (e.g. old format) should not crash."""
        model, opt, sched = _save(self._tmp, step=600, epoch=0, micro_step=0, mask_rng=None)
        # Remove the rng file to simulate an old checkpoint
        (Path(self._tmp) / "checkpoint-600" / "rng_state_rank0.pt").unlink()

        model2 = _dummy_model()
        opt2 = AdamW(model2.parameters(), lr=1e-3)
        sched2 = _dummy_scheduler(opt2)
        _, _, _, rng_bundle = load_checkpoint(
            self._ckpt(600), model2, opt2, sched2,
            device=torch.device("cpu"), rank=0
        )
        self.assertIsNone(rng_bundle)

    def test_model_weights_restored(self):
        model = _dummy_model()
        # Set a recognisable weight value in the embedding table
        nn.init.constant_(model.model.embed_tokens.weight, 3.14)
        opt = _dummy_optimizer(model)
        sched = _dummy_scheduler(opt)
        cfg = _minimal_config(self._tmp)
        save_checkpoint(model, opt, sched, 700, cfg, rank=0,
                        epoch=0, micro_step=0, mask_rng=None)

        model2 = _dummy_model()
        opt2 = AdamW(model2.parameters(), lr=1e-3)
        sched2 = _dummy_scheduler(opt2)
        load_checkpoint(self._ckpt(700), model2, opt2, sched2,
                        device=torch.device("cpu"), rank=0)

        self.assertTrue(
            torch.allclose(model.model.embed_tokens.weight.data,
                           model2.model.embed_tokens.weight.data),
            "Model weights not restored after load_checkpoint",
        )


class TestMissingRngFileDoesNotCrash(unittest.TestCase):
    """Backwards-compat: checkpoints without rng files load cleanly."""

    def test_no_rng_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            model, opt, sched = _save(tmp, step=1, epoch=0, micro_step=0, mask_rng=None)
            (Path(tmp) / "checkpoint-1" / "rng_state_rank0.pt").unlink()
            model2 = _dummy_model()
            opt2 = AdamW(model2.parameters(), lr=1e-3)
            sched2 = _dummy_scheduler(opt2)
            # Should not raise
            result = load_checkpoint(
                str(Path(tmp) / "checkpoint-1"), model2, opt2, sched2,
                device=torch.device("cpu"), rank=0
            )
            self.assertEqual(len(result), 4)


class TestCompiledCheckpointCompat(unittest.TestCase):
    """Checkpoints saved from a torch.compile()-wrapped model load correctly."""

    def test_orig_mod_prefix_stripped(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = _dummy_model()
            opt = _dummy_optimizer(model)
            sched = _dummy_scheduler(opt)

            # Simulate a torch.compile checkpoint: prefix every key with _orig_mod.
            state = model.state_dict()
            compiled_state = {f"_orig_mod.{k}": v for k, v in state.items()}
            ckpt_dir = Path(tmp) / "checkpoint-999"
            ckpt_dir.mkdir()
            torch.save(compiled_state, ckpt_dir / "model.pt")
            torch.save({"optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                        "step": 999}, ckpt_dir / "training_state.pt")

            model2 = _dummy_model()
            opt2 = AdamW(model2.parameters(), lr=1e-3)
            sched2 = _dummy_scheduler(opt2)
            step, epoch, micro_step, _ = load_checkpoint(
                str(ckpt_dir), model2, opt2, sched2,
                device=torch.device("cpu"), rank=0
            )
            self.assertEqual(step, 999)
            self.assertTrue(
                torch.allclose(model.model.embed_tokens.weight.data,
                               model2.model.embed_tokens.weight.data),
                "Weights not loaded correctly from compiled checkpoint",
            )


class TestResumeOverridesLearningRate(unittest.TestCase):
    """Resuming with a new config LR should update optimizer and scheduler."""

    def test_optimizer_and_scheduler_use_new_lr(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = _dummy_model()
            old_lr = 5e-4
            new_lr = 9e-4
            opt = AdamW(model.parameters(), lr=old_lr)
            sched = LambdaLR(opt, lr_lambda=lambda step: 1.0)

            ids = torch.randint(0, 256, (1, 8))
            loss = model(input_ids=ids, labels=ids)["loss"]
            loss.backward()
            opt.step()
            opt.zero_grad()
            sched.step()

            cfg = _minimal_config(tmp)
            save_checkpoint(model, opt, sched, step=10, config=cfg, rank=0,
                            epoch=0, micro_step=0, mask_rng=None)

            model2 = _dummy_model()
            opt2 = AdamW(model2.parameters(), lr=new_lr)
            sched2 = LambdaLR(opt2, lr_lambda=lambda step: 1.0)
            resume_cfg = _minimal_config(tmp)
            resume_cfg.learning_rate = new_lr

            load_checkpoint(
                str(Path(tmp) / "checkpoint-10"),
                model2,
                opt2,
                sched2,
                device=torch.device("cpu"),
                rank=0,
                config=resume_cfg,
            )

            self.assertEqual(opt2.defaults["lr"], new_lr)
            self.assertEqual(opt2.param_groups[0]["lr"], new_lr)
            self.assertEqual(opt2.param_groups[0]["initial_lr"], new_lr)
            self.assertEqual(sched2.base_lrs, [new_lr])
            self.assertEqual(sched2.get_last_lr(), [new_lr])


if __name__ == "__main__":
    unittest.main()
