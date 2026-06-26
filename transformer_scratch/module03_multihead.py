from __future__ import annotations

import argparse
import math

import torch

from transformer_scratch.module02_attention import causal_mask


def split_heads(x: torch.Tensor, num_heads: int) -> torch.Tensor:
    if x.ndim != 3:
        raise ValueError("input must have shape (batch, seq_len, d_model)")
    batch_size, seq_len, d_model = x.shape
    if d_model % num_heads != 0:
        raise ValueError("d_model must be divisible by num_heads")

    head_dim = d_model // num_heads
    return x.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)


def combine_heads(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 4:
        raise ValueError("input must have shape (batch, num_heads, seq_len, head_dim)")
    batch_size, num_heads, seq_len, head_dim = x.shape
    return x.transpose(1, 2).contiguous().view(batch_size, seq_len, num_heads * head_dim)


def _prepare_attention_mask(
    mask: torch.Tensor,
    batch_size: int,
    num_heads: int,
    query_len: int,
    key_len: int,
    device: torch.device,
) -> torch.Tensor:
    mask_tensor = torch.as_tensor(mask, device=device).to(torch.bool)

    if mask_tensor.ndim == 2:
        if mask_tensor.shape != (query_len, key_len):
            raise ValueError("2D mask must have shape (query_len, key_len)")
        mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)
    elif mask_tensor.ndim == 3:
        if mask_tensor.shape != (batch_size, query_len, key_len):
            raise ValueError("3D mask must have shape (batch, query_len, key_len)")
        mask_tensor = mask_tensor.unsqueeze(1)
    elif mask_tensor.ndim == 4:
        if mask_tensor.shape[-2:] != (query_len, key_len):
            raise ValueError("4D mask must match (batch, heads, query_len, key_len)")
        if mask_tensor.shape[0] != batch_size:
            raise ValueError("mask batch size must match query batch size")
        if mask_tensor.shape[1] not in (1, num_heads):
            raise ValueError("mask head dimension must be 1 or num_heads")
    else:
        raise ValueError("mask must be 2D, 3D, or 4D")

    return mask_tensor


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None = None,
    dropout: torch.nn.Dropout | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if query.ndim != 4:
        raise ValueError("query must have shape (batch, heads, seq_len, head_dim)")

    depth = query.shape[-1]
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(depth)

    if mask is not None:
        neg_inf = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(~mask, neg_inf)

    weights = torch.softmax(scores, dim=-1)
    if dropout is not None:
        weights = dropout(weights)
    output = torch.matmul(weights, value)
    return output, weights


class MultiHeadAttention(torch.nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout_p: float = 0.0) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_proj = torch.nn.Linear(d_model, d_model, bias=False)
        self.k_proj = torch.nn.Linear(d_model, d_model, bias=False)
        self.v_proj = torch.nn.Linear(d_model, d_model, bias=False)
        self.out_proj = torch.nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = torch.nn.Dropout(dropout_p)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        value: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if query.ndim != 3:
            raise ValueError("query must have shape (batch, seq_len, d_model)")

        if key is None:
            key = query
        if value is None:
            value = key

        if key.ndim != 3 or value.ndim != 3:
            raise ValueError("key/value must have shape (batch, seq_len, d_model)")
        if query.shape[0] != key.shape[0] or key.shape[0] != value.shape[0]:
            raise ValueError("batch size must match for query, key, and value")
        if key.shape[1] != value.shape[1]:
            raise ValueError("key/value sequence length must match")
        if query.shape[2] != self.d_model or key.shape[2] != self.d_model or value.shape[2] != self.d_model:
            raise ValueError("last dimension must match d_model")

        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)

        q = split_heads(q, self.num_heads)
        k = split_heads(k, self.num_heads)
        v = split_heads(v, self.num_heads)

        if mask is not None:
            mask = _prepare_attention_mask(
                mask,
                batch_size=query.shape[0],
                num_heads=self.num_heads,
                query_len=query.shape[1],
                key_len=key.shape[1],
                device=query.device,
            )

        attn_output, attn_weights = scaled_dot_product_attention(
            q, k, v, mask=mask, dropout=self.attn_dropout
        )
        combined = combine_heads(attn_output)
        output = self.out_proj(combined)
        return output, attn_weights


def explain() -> None:
    steps = [
        "1) Linearly project inputs into Q, K, V (d_model -> d_model).",
        "2) Split Q, K, V into multiple heads for parallel attention.",
        "3) Apply scaled dot-product attention in each head.",
        "4) Concatenate heads and apply the output projection.",
        "5) Output is ready for the next Transformer layer.",
    ]
    for step in steps:
        print(step)


def demo() -> None:
    torch.manual_seed(0)
    batch = 2
    seq_len = 4
    d_model = 8
    num_heads = 2

    x = torch.randn((batch, seq_len, d_model))
    mask = causal_mask(seq_len, device=x.device)

    mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout_p=0.0)
    output, weights = mha(x, mask=mask)
    print("output shape:", output.shape)
    print("weights shape:", weights.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Module 03 - multi-head attention.")
    parser.add_argument("--explain", action="store_true", help="Print the core steps.")
    parser.add_argument("--demo", action="store_true", help="Run the demo.")
    args = parser.parse_args()

    if args.explain:
        explain()

    if args.demo or not args.explain:
        demo()
