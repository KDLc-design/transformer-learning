import unittest

import torch

from transformer_scratch.module06_decoder_block import DecoderBlock
from transformer_scratch.module02_attention import causal_mask


class TestModule06DecoderBlock(unittest.TestCase):
    def test_decoder_block_shapes(self) -> None:
        torch.manual_seed(0)
        x = torch.randn((2, 4, 8))
        memory = torch.randn((2, 5, 8))
        block = DecoderBlock(d_model=8, num_heads=2, d_ff=16, dropout_p=0.0)
        output, self_weights, cross_weights = block(x, memory)

        self.assertEqual(output.shape, x.shape)
        self.assertEqual(self_weights.shape, (2, 2, 4, 4))
        self.assertEqual(cross_weights.shape, (2, 2, 4, 5))

        torch.testing.assert_close(self_weights.sum(dim=-1), torch.ones((2, 2, 4)), atol=1e-6, rtol=0.0)
        torch.testing.assert_close(cross_weights.sum(dim=-1), torch.ones((2, 2, 4)), atol=1e-6, rtol=0.0)

    def test_self_attention_mask_blocks_future(self) -> None:
        torch.manual_seed(1)
        x = torch.randn((1, 4, 8))
        memory = torch.randn((1, 3, 8))
        mask = causal_mask(4, device=x.device)
        block = DecoderBlock(d_model=8, num_heads=2, d_ff=16, dropout_p=0.0)
        _, self_weights, _ = block(x, memory, self_mask=mask)

        upper = torch.triu(self_weights, diagonal=1)
        self.assertLess(upper.max().item(), 1e-7)

    def test_cross_attention_mask(self) -> None:
        torch.manual_seed(2)
        x = torch.randn((1, 3, 8))
        memory = torch.randn((1, 4, 8))
        cross_mask = torch.tensor(
            [[[1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0]]],
            dtype=torch.bool,
        )
        block = DecoderBlock(d_model=8, num_heads=2, d_ff=16, dropout_p=0.0)
        _, _, cross_weights = block(x, memory, cross_mask=cross_mask)

        masked = cross_weights[..., 2:]
        self.assertLess(masked.max().item(), 1e-7)


if __name__ == "__main__":
    unittest.main()
