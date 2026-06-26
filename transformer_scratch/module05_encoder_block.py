from __future__ import annotations

import argparse

import torch

from transformer_scratch.module03_multihead import MultiHeadAttention
from transformer_scratch.module04_ffn_norm import FeedForward, LayerNorm


class EncoderBlock(torch.nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout_p: float = 0.1,
    ) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout_p=dropout_p)
        self.norm1 = LayerNorm(d_model)
        self.attn_dropout = torch.nn.Dropout(dropout_p)

        self.ffn = FeedForward(d_model=d_model, d_ff=d_ff, dropout_p=dropout_p)
        self.norm2 = LayerNorm(d_model)
        self.ffn_dropout = torch.nn.Dropout(dropout_p)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError("x must have shape (batch, seq_len, d_model)")

        attn_out, attn_weights = self.self_attn(self.norm1(x), mask=mask)
        x = x + self.attn_dropout(attn_out)

        ffn_out = self.ffn(self.norm2(x))
        x = x + self.ffn_dropout(ffn_out)
        return x, attn_weights


def explain() -> None:
    steps = [
        "1) Apply LayerNorm to inputs (pre-norm).",
        "2) Run multi-head self-attention with optional mask.",
        "3) Add the residual connection + dropout.",
        "4) Apply LayerNorm again, then the feed-forward network.",
        "5) Add the second residual connection for the final output.",
    ]
    for step in steps:
        print(step)


def demo() -> None:
    torch.manual_seed(0)
    batch = 2
    seq_len = 5
    d_model = 8
    num_heads = 2
    d_ff = 32

    x = torch.randn((batch, seq_len, d_model))
    block = EncoderBlock(d_model=d_model, num_heads=num_heads, d_ff=d_ff, dropout_p=0.0)
    output, weights = block(x)
    print("output shape:", output.shape)
    print("weights shape:", weights.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Module 05 - transformer encoder block.")
    parser.add_argument("--explain", action="store_true", help="Print the core steps.")
    parser.add_argument("--demo", action="store_true", help="Run the demo.")
    args = parser.parse_args()

    if args.explain:
        explain()

    if args.demo or not args.explain:
        demo()
