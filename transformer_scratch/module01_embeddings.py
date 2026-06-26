from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from collections import Counter
from typing import Iterable, List

import torch
import torch.nn.functional as F


DEFAULT_SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]


def basic_tokenize(text: str) -> List[str]:
    return text.lower().strip().split()


@dataclass(frozen=True)
class Vocab:
    token_to_id: dict[str, int]
    id_to_token: List[str]

    def lookup_id(self, token: str) -> int:
        return self.token_to_id.get(token, self.token_to_id["<unk>"])

    def lookup_token(self, idx: int) -> str:
        return self.id_to_token[idx]


def build_vocab(
    texts: Iterable[str],
    min_freq: int = 1,
    specials: Iterable[str] | None = None,
) -> Vocab:
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(basic_tokenize(text))

    vocab_tokens: List[str] = []
    if specials is not None:
        vocab_tokens.extend(specials)

    sorted_tokens = sorted(
        counter.items(),
        key=lambda item: (-item[1], item[0]),
    )
    for token, freq in sorted_tokens:
        if freq >= min_freq and token not in vocab_tokens:
            vocab_tokens.append(token)

    token_to_id = {token: idx for idx, token in enumerate(vocab_tokens)}
    return Vocab(token_to_id=token_to_id, id_to_token=list(vocab_tokens))


def encode(text: str, vocab: Vocab) -> List[int]:
    return [vocab.lookup_id(token) for token in basic_tokenize(text)]


class Embedding(torch.nn.Module):
    def __init__(self, vocab_size: int, d_model: int, seed: int | None = 0) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.weight = torch.nn.Parameter(torch.empty(vocab_size, d_model))

        if seed is None:
            torch.nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(d_model))
        else:
            gen = torch.Generator()
            gen.manual_seed(seed)
            with torch.no_grad():
                values = torch.randn((vocab_size, d_model), generator=gen)
                self.weight.copy_(values / math.sqrt(d_model))

    def forward(self, token_ids: Iterable[int] | torch.Tensor) -> torch.Tensor:
        ids = torch.as_tensor(token_ids, dtype=torch.long, device=self.weight.device)
        return F.embedding(ids, self.weight)


def positional_encoding(
    seq_len: int,
    d_model: int,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    positions = torch.arange(seq_len, device=device, dtype=dtype).unsqueeze(1)
    dims = torch.arange(d_model, device=device, dtype=dtype).unsqueeze(0)
    angle_rates = 1.0 / torch.pow(10000.0, (2 * torch.floor(dims / 2)) / d_model)
    angles = positions * angle_rates

    pe = torch.zeros((seq_len, d_model), device=device, dtype=dtype)
    pe[:, 0::2] = torch.sin(angles[:, 0::2])
    pe[:, 1::2] = torch.cos(angles[:, 1::2])
    return pe


class PositionalEncoding(torch.nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = positional_encoding(max_len, d_model)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, token_embeddings: torch.Tensor) -> torch.Tensor:
        seq_len = token_embeddings.shape[-2]
        return token_embeddings + self.pe[:seq_len].to(token_embeddings.dtype)


def add_positional_encoding(token_embeddings: torch.Tensor) -> torch.Tensor:
    seq_len = token_embeddings.shape[-2]
    d_model = token_embeddings.shape[-1]
    pe = positional_encoding(seq_len, d_model, device=token_embeddings.device, dtype=token_embeddings.dtype)
    return token_embeddings + pe


class InputEmbedding(torch.nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_len: int = 512,
        seed: int | None = 0,
    ) -> None:
        super().__init__()
        self.token_embedding = Embedding(vocab_size, d_model, seed=seed)
        self.position = PositionalEncoding(d_model, max_len=max_len)

    def forward(self, token_ids: Iterable[int] | torch.Tensor) -> torch.Tensor:
        token_vectors = self.token_embedding(token_ids)
        return self.position(token_vectors)


def explain() -> None:
    steps = [
        "1) Tokenize text into lowercase whitespace tokens.",
        "2) Build a vocabulary and map tokens to ids (with <unk> fallback).",
        "3) Look up token embeddings from a learnable matrix.",
        "4) Add sinusoidal positional encoding so order is preserved.",
        "5) Output is ready to feed into attention layers.",
    ]
    for step in steps:
        print(step)


def demo() -> None:
    texts = [
        "Attention is all you need",
        "Transformers are sequence models",
    ]
    vocab = build_vocab(texts, specials=DEFAULT_SPECIAL_TOKENS)
    token_ids = encode("Transformers are all you need", vocab)
    embed = InputEmbedding(len(vocab.id_to_token), d_model=8, max_len=64, seed=42)
    output = embed(token_ids)
    print("token_ids:", token_ids)
    print("output shape:", output.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Module 01 - embeddings and positional encoding.")
    parser.add_argument("--explain", action="store_true", help="Print the core steps.")
    parser.add_argument("--demo", action="store_true", help="Run the demo.")
    args = parser.parse_args()

    if args.explain:
        explain()

    if args.demo or not args.explain:
        demo()
