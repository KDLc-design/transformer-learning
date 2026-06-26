from __future__ import annotations

import argparse
import math

import torch


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    x_tensor = torch.as_tensor(x)
    if not x_tensor.is_floating_point():
        x_tensor = x_tensor.float()
    return torch.softmax(x_tensor, dim=dim)


def causal_mask(seq_len: int, device: torch.device | None = None) -> torch.Tensor:
    return torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    q = torch.as_tensor(query)
    k = torch.as_tensor(key)
    v = torch.as_tensor(value)

    if not q.is_floating_point():
        q = q.float()
    if not k.is_floating_point():
        k = k.float()
    if not v.is_floating_point():
        v = v.float()

    if q.ndim not in (2, 3):
        raise ValueError("query must be 2D or 3D")
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("query and key must have the same depth")
    if k.shape[-2] != v.shape[-2]:
        raise ValueError("key and value must have the same sequence length")

    depth = k.shape[-1]
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(depth)

    if mask is not None:
        mask_tensor = torch.as_tensor(mask, device=scores.device).to(torch.bool)
        scores = scores.masked_fill(~mask_tensor, -1e9)

    weights = torch.softmax(scores, dim=-1)
    output = torch.matmul(weights, v)
    return output, weights


class ScaledDotProductAttention(torch.nn.Module):
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return scaled_dot_product_attention(query, key, value, mask=mask)


def explain() -> None:
    steps = [
        "1) Project inputs into queries (Q), keys (K), and values (V).",
        "2) Compute similarity scores: Q @ K^T.",
        "3) Scale scores by 1/sqrt(d_k) for stability.",
        "4) Apply a mask to block illegal positions (optional).",
        "5) Softmax over keys to get attention weights.",
        "6) Compute weighted sum of values as the output.",
    ]
    for step in steps:
        print(step)


def demo() -> None:
    torch.manual_seed(0)
    seq_len = 4
    d_model = 8

    q = torch.randn((seq_len, d_model))
    k = torch.randn((seq_len, d_model))
    v = torch.randn((seq_len, d_model))
    mask = causal_mask(seq_len, device=q.device)

    output, weights = scaled_dot_product_attention(q, k, v, mask=mask)
    print("output shape:", output.shape)
    print("weights shape:", weights.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Module 02 - scaled dot-product attention.")
    parser.add_argument("--explain", action="store_true", help="Print the core steps.")
    parser.add_argument("--demo", action="store_true", help="Run the demo.")
    args = parser.parse_args()

    if args.explain:
        explain()

    if args.demo or not args.explain:
        demo()
