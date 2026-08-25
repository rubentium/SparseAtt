import torch

from sparseatt.attention import Qwen3RotaryEmbedding


def test_training_scale_matches_explicit_scaled_positions():
    x = torch.zeros(1, 2, 8, 16)
    positions = torch.arange(8).unsqueeze(0)
    augmented = Qwen3RotaryEmbedding(16, train_position_scale_set=[0.5])
    reference = Qwen3RotaryEmbedding(16)

    augmented.train()
    reference.eval()
    got_cos, got_sin = augmented(x, positions)
    ref_cos, ref_sin = reference(x, positions.float() * 0.5)
    torch.testing.assert_close(got_cos, ref_cos)
    torch.testing.assert_close(got_sin, ref_sin)


def test_eval_ignores_training_scales():
    x = torch.zeros(1, 2, 8, 16)
    positions = torch.arange(8).unsqueeze(0)
    augmented = Qwen3RotaryEmbedding(16, train_position_scale_set=[0.5])
    reference = Qwen3RotaryEmbedding(16)

    augmented.eval()
    reference.eval()
    got_cos, got_sin = augmented(x, positions)
    ref_cos, ref_sin = reference(x, positions)
    torch.testing.assert_close(got_cos, ref_cos)
    torch.testing.assert_close(got_sin, ref_sin)


def test_invalid_training_scale_rejected():
    try:
        Qwen3RotaryEmbedding(16, train_position_scale_set=[0.0])
    except ValueError as exc:
        assert "finite positive" in str(exc)
    else:
        raise AssertionError("expected invalid RoPE scale to be rejected")
