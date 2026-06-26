import unittest

import torch

from transformer_scratch.module03_multihead import (
    MultiHeadAttention,
    combine_heads,
    split_heads,
)
from transformer_scratch.module02_attention import causal_mask


class TestModule03MultiHead(unittest.TestCase):
    def test_split_combine_inverse(self) -> None:
        torch.manual_seed(0)
        x = torch.randn((2, 5, 8))
        heads = split_heads(x, num_heads=2)
        rebuilt = combine_heads(heads)
        torch.testing.assert_close(rebuilt, x, atol=1e-7, rtol=0.0)

    def test_multihead_output_shape(self) -> None:
        torch.manual_seed(1)
        x = torch.randn((2, 3, 8))
        mha = MultiHeadAttention(d_model=8, num_heads=2, dropout_p=0.0)
        output, weights = mha(x)

        self.assertEqual(output.shape, (2, 3, 8))
        self.assertEqual(weights.shape, (2, 2, 3, 3))
        torch.testing.assert_close(weights.sum(dim=-1), torch.ones((2, 2, 3)), atol=1e-7, rtol=0.0)

    def test_mask_blocks_future(self) -> None:
        torch.manual_seed(2)
        x = torch.randn((1, 4, 8))
        mask = causal_mask(4, device=x.device)
        mha = MultiHeadAttention(d_model=8, num_heads=2, dropout_p=0.0)
        _, weights = mha(x, mask=mask)

        upper = torch.triu(weights, diagonal=1)
        self.assertLess(upper.max().item(), 1e-7)

    def test_cross_attention_shapes(self) -> None:
        torch.manual_seed(3)
        query = torch.randn((2, 3, 8))
        key = torch.randn((2, 5, 8))
        value = torch.randn((2, 5, 8))
        mha = MultiHeadAttention(d_model=8, num_heads=2, dropout_p=0.0)
        output, weights = mha(query, key=key, value=value)

        self.assertEqual(output.shape, (2, 3, 8))
        self.assertEqual(weights.shape, (2, 2, 3, 5))


if __name__ == "__main__":
    unittest.main()
