import unittest

import torch

from transformer_scratch.module04_ffn_norm import (
    FeedForward,
    LayerNorm,
    PreNormBlock,
    ResidualAdd,
)


class TestModule04FFNNorm(unittest.TestCase):
    def test_feedforward_shape(self) -> None:
        torch.manual_seed(0)
        x = torch.randn((2, 3, 8))
        ffn = FeedForward(d_model=8, d_ff=16, dropout_p=0.0)
        output = ffn(x)
        self.assertEqual(output.shape, x.shape)

    def test_layernorm_matches_pytorch(self) -> None:
        torch.manual_seed(1)
        x = torch.randn((2, 4, 6))
        ln_ref = torch.nn.LayerNorm(6, eps=1e-5)
        ln = LayerNorm(6, eps=1e-5)

        with torch.no_grad():
            ln.weight.copy_(ln_ref.weight)
            ln.bias.copy_(ln_ref.bias)

        out_ref = ln_ref(x)
        out = ln(x)
        torch.testing.assert_close(out, out_ref, atol=1e-6, rtol=0.0)

    def test_residual_add(self) -> None:
        torch.manual_seed(2)
        x = torch.randn((2, 2, 4))
        linear = torch.nn.Linear(4, 4, bias=False)
        residual = ResidualAdd(linear, dropout_p=0.0)
        output = residual(x)

        expected = x + linear(x)
        torch.testing.assert_close(output, expected, atol=1e-7, rtol=0.0)

    def test_prenorm_block_shape(self) -> None:
        torch.manual_seed(3)
        x = torch.randn((2, 5, 8))
        block = PreNormBlock(d_model=8, d_ff=32, dropout_p=0.0)
        output = block(x)
        self.assertEqual(output.shape, x.shape)


if __name__ == "__main__":
    unittest.main()
