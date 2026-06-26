from __future__ import annotations

import argparse

import torch


class FeedForward(torch.nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout_p: float = 0.1) -> None:
        super().__init__()
        self.linear1 = torch.nn.Linear(d_model, d_ff)
        self.linear2 = torch.nn.Linear(d_ff, d_model)
        self.dropout = torch.nn.Dropout(dropout_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear1(x)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x


class LayerNorm(torch.nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(d_model))
        self.bias = torch.nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        normalized = (x - mean) / torch.sqrt(var + self.eps)
        return normalized * self.weight + self.bias


class ResidualAdd(torch.nn.Module):
    def __init__(self, sublayer: torch.nn.Module, dropout_p: float = 0.1) -> None:
        super().__init__()
        self.sublayer = sublayer
        self.dropout = torch.nn.Dropout(dropout_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dropout(self.sublayer(x))


class PreNormBlock(torch.nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout_p: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm = LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout_p=dropout_p)
        self.residual = ResidualAdd(self.ffn, dropout_p=dropout_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.residual(self.norm(x))


def explain() -> None:
    steps = [
        "1) Apply LayerNorm to stabilize activations (pre-norm).",
        "2) Feed-forward network expands to d_ff and projects back to d_model.",
        "3) Apply dropout inside the FFN.",
        "4) Add the residual connection: x + sublayer(x).",
        "5) Output is ready for the next Transformer sublayer.",
    ]
    for step in steps:
        print(step)


def demo() -> None:
    torch.manual_seed(0)
    batch = 2
    seq_len = 4
    d_model = 8
    d_ff = 32

    x = torch.randn((batch, seq_len, d_model))
    block = PreNormBlock(d_model=d_model, d_ff=d_ff, dropout_p=0.0)
    output = block(x)
    print("output shape:", output.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Module 04 - feed-forward + layer norm + residual.")
    parser.add_argument("--explain", action="store_true", help="Print the core steps.")
    parser.add_argument("--demo", action="store_true", help="Run the demo.")
    args = parser.parse_args()

    if args.explain:
        explain()

    if args.demo or not args.explain:
        demo()
