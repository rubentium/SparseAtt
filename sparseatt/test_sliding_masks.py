import unittest
from types import SimpleNamespace

import torch

from sparseatt.sparse_attention import Qwen3SparseStochasticAttention


class SlidingMaskTest(unittest.TestCase):
    def make_attention(self, blocks=8):
        attention = Qwen3SparseStochasticAttention.__new__(
            Qwen3SparseStochasticAttention
        )
        torch.nn.Module.__init__(attention)
        attention.num_blocks = blocks
        attention.seq_len = blocks * 128
        attention.block_size = 128
        attention.num_random_blocks = 1
        attention.mask_pool_size = 1
        attention._mask_layer_idx = 0
        attention.register_buffer(
            "_rt_pool", torch.zeros((1, blocks, 1), dtype=torch.int16)
        )
        attention._create_block_mask = lambda *args, **kwargs: SimpleNamespace(
            mask_mod=None
        )
        return attention

    def test_sliding_budget_includes_diagonal(self):
        attention = self.make_attention()
        attention.set_deploy_masks(pattern="sliding", num_random_blocks=3)

        self.assertEqual(attention._rt_pool[0, 0].tolist(), [0, 0, 0])
        self.assertEqual(attention._rt_pool[0, 1].tolist(), [0, 1, 1])
        self.assertEqual(attention._rt_pool[0, 4].tolist(), [2, 3, 4])

    def test_sliding_realized_density_matches_budget(self):
        attention = self.make_attention()
        attention.set_deploy_masks(pattern="sliding", num_random_blocks=3)

        attended = sum(min(query_block + 1, 3) for query_block in range(8))
        causal = sum(query_block + 1 for query_block in range(8))
        self.assertAlmostEqual(attention.realized_block_density(), attended / causal)


if __name__ == "__main__":
    unittest.main()
