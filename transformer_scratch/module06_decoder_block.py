from __future__ import annotations

import argparse

import torch

from transformer_scratch.module03_multihead import MultiHeadAttention
from transformer_scratch.module04_ffn_norm import FeedForward, LayerNorm


class DecoderBlock(torch.nn.Module):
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
        self.self_attn_dropout = torch.nn.Dropout(dropout_p)

        self.cross_attn = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout_p=dropout_p)
        self.norm2 = LayerNorm(d_model)
        self.cross_attn_dropout = torch.nn.Dropout(dropout_p)

        self.ffn = FeedForward(d_model=d_model, d_ff=d_ff, dropout_p=dropout_p)
        self.norm3 = LayerNorm(d_model)
        self.ffn_dropout = torch.nn.Dropout(dropout_p)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        self_mask: torch.Tensor | None = None,
        cross_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError("x must have shape (batch, tgt_len, d_model)")
        if memory.ndim != 3:
            raise ValueError("memory must have shape (batch, src_len, d_model)")

        self_attn_out, self_weights = self.self_attn(self.norm1(x), mask=self_mask)
        x = x + self.self_attn_dropout(self_attn_out)

        cross_attn_out, cross_weights = self.cross_attn(
            self.norm2(x),
            key=memory,
            value=memory,
            mask=cross_mask,
        )
        x = x + self.cross_attn_dropout(cross_attn_out)

        ffn_out = self.ffn(self.norm3(x))
        x = x + self.ffn_dropout(ffn_out)
        return x, self_weights, cross_weights


def explain() -> None:
    steps = [
        "1) Apply LayerNorm, then masked self-attention (decoder can’t see future).",
        "2) Add residual connection and dropout.",
        "3) Apply LayerNorm, then cross-attention over encoder outputs.",
        "4) Add residual connection and dropout.",
        "5) Apply LayerNorm, then feed-forward network with residual.",
    ]
    for step in steps:
        print(step)


def demo() -> None:
    torch.manual_seed(0)
    batch = 2
    tgt_len = 4
    src_len = 5
    d_model = 8
    num_heads = 2
    d_ff = 32

    x = torch.randn((batch, tgt_len, d_model))
    memory = torch.randn((batch, src_len, d_model))
    block = DecoderBlock(d_model=d_model, num_heads=num_heads, d_ff=d_ff, dropout_p=0.0)
    output, self_weights, cross_weights = block(x, memory)
    print("output shape:", output.shape)
    print("self-attn weights shape:", self_weights.shape)
    print("cross-attn weights shape:", cross_weights.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Module 06 - transformer decoder block.")
    parser.add_argument("--explain", action="store_true", help="Print the core steps.")
    parser.add_argument("--demo", action="store_true", help="Run the demo.")
    args = parser.parse_args()

    if args.explain:
        explain()

    if args.demo or not args.explain:
        demo()
