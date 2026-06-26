import unittest

import math

import torch

from transformer_scratch.module02_attention import (
    ScaledDotProductAttention,
    causal_mask,
    scaled_dot_product_attention,
    softmax,
)


class TestModule02Attention(unittest.TestCase):
    def test_softmax_basic(self) -> None:
        x = torch.tensor([0.0, 0.0])
        output = softmax(x)
        torch.testing.assert_close(output, torch.tensor([0.5, 0.5]), atol=1e-7, rtol=0.0)

    def test_softmax_stability(self) -> None:
        x = torch.tensor([1000.0, 1000.0])
        output = softmax(x)
        self.assertTrue(torch.isfinite(output).all().item())
        torch.testing.assert_close(output, torch.tensor([0.5, 0.5]), atol=1e-7, rtol=0.0)
        torch.testing.assert_close(output.sum(), torch.tensor(1.0), atol=1e-7, rtol=0.0)

    def test_attention_matches_manual(self) -> None:
        q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        k = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        v = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

        output, weights = scaled_dot_product_attention(q, k, v)

        a = 1.0 / math.sqrt(2.0)
        row1 = torch.tensor([math.exp(a), math.exp(0.0)])
        row1 = row1 / row1.sum()
        row2 = torch.tensor([math.exp(0.0), math.exp(a)])
        row2 = row2 / row2.sum()
        expected_weights = torch.stack([row1, row2], dim=0)

        torch.testing.assert_close(weights, expected_weights, atol=1e-7, rtol=0.0)
        torch.testing.assert_close(output, expected_weights, atol=1e-7, rtol=0.0)

    def test_attention_mask_blocks_future(self) -> None:
        torch.manual_seed(0)
        q = torch.randn((3, 4))
        k = torch.randn((3, 4))
        v = torch.randn((3, 4))
        mask = causal_mask(3, device=q.device)

        _, weights = scaled_dot_product_attention(q, k, v, mask=mask)

        upper = torch.triu(weights, diagonal=1)
        self.assertLess(upper.max().item(), 1e-7)
        torch.testing.assert_close(weights.sum(dim=-1), torch.ones(3), atol=1e-7, rtol=0.0)

    def test_attention_batch_shape(self) -> None:
        torch.manual_seed(1)
        q = torch.randn((2, 3, 4))
        k = torch.randn((2, 3, 4))
        v = torch.randn((2, 3, 4))
        mask = causal_mask(3, device=q.device)

        output, weights = scaled_dot_product_attention(q, k, v, mask=mask)

        self.assertEqual(output.shape, (2, 3, 4))
        self.assertEqual(weights.shape, (2, 3, 3))

    def test_module_matches_function(self) -> None:
        torch.manual_seed(2)
        q = torch.randn((3, 4))
        k = torch.randn((3, 4))
        v = torch.randn((3, 4))
        mask = causal_mask(3, device=q.device)

        layer = ScaledDotProductAttention()
        output_module, weights_module = layer(q, k, v, mask=mask)
        output_fn, weights_fn = scaled_dot_product_attention(q, k, v, mask=mask)

        torch.testing.assert_close(output_module, output_fn, atol=1e-7, rtol=0.0)
        torch.testing.assert_close(weights_module, weights_fn, atol=1e-7, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
