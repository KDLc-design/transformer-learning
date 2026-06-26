import unittest

import torch

from transformer_scratch.module05_encoder_block import EncoderBlock
from transformer_scratch.module02_attention import causal_mask


class TestModule05EncoderBlock(unittest.TestCase):
    def test_encoder_block_shape(self) -> None:
        torch.manual_seed(0)
        x = torch.randn((2, 4, 8))
        block = EncoderBlock(d_model=8, num_heads=2, d_ff=16, dropout_p=0.0)
        output, weights = block(x)

        self.assertEqual(output.shape, x.shape)
        self.assertEqual(weights.shape, (2, 2, 4, 4))
        torch.testing.assert_close(weights.sum(dim=-1), torch.ones((2, 2, 4)), atol=1e-6, rtol=0.0)

    def test_encoder_block_with_mask(self) -> None:
        torch.manual_seed(1)
        x = torch.randn((1, 4, 8))
        mask = causal_mask(4, device=x.device)
        block = EncoderBlock(d_model=8, num_heads=2, d_ff=16, dropout_p=0.0)
        _, weights = block(x, mask=mask)

        upper = torch.triu(weights, diagonal=1)
        self.assertLess(upper.max().item(), 1e-7)


if __name__ == "__main__":
    unittest.main()
