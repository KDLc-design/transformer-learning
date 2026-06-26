from __future__ import annotations

import argparse

import torch

from transformer_scratch.module01_embeddings import InputEmbedding
from transformer_scratch.module05_encoder_block import EncoderBlock
from transformer_scratch.module06_decoder_block import DecoderBlock


class EncoderStack(torch.nn.Module):
    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout_p: float = 0.1,
    ) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [
                EncoderBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    dropout_p=dropout_p,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        attention_weights = []
        for layer in self.layers:
            x, weights = layer(x, mask=mask)
            attention_weights.append(weights)
        return x, attention_weights


class DecoderStack(torch.nn.Module):
    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout_p: float = 0.1,
    ) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [
                DecoderBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    dropout_p=dropout_p,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        self_mask: torch.Tensor | None = None,
        cross_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        self_weights = []
        cross_weights = []
        for layer in self.layers:
            x, self_w, cross_w = layer(
                x,
                memory=memory,
                self_mask=self_mask,
                cross_mask=cross_mask,
            )
            self_weights.append(self_w)
            cross_weights.append(cross_w)
        return x, self_weights, cross_weights


class Transformer(torch.nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_layers: int,
        max_len: int = 512,
        dropout_p: float = 0.1,
    ) -> None:
        super().__init__()
        self.src_embed = InputEmbedding(vocab_size, d_model, max_len=max_len, seed=0)
        self.tgt_embed = InputEmbedding(vocab_size, d_model, max_len=max_len, seed=1)
        self.encoder = EncoderStack(
            num_layers=num_layers,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout_p=dropout_p,
        )
        self.decoder = DecoderStack(
            num_layers=num_layers,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout_p=dropout_p,
        )
        self.output_proj = torch.nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self,
        src_ids: torch.Tensor,
        tgt_ids: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        tgt_mask: torch.Tensor | None = None,
        cross_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        src = self.src_embed(src_ids)
        memory, enc_weights = self.encoder(src, mask=src_mask)
        tgt = self.tgt_embed(tgt_ids)
        decoder_out, self_weights, cross_weights = self.decoder(
            tgt,
            memory=memory,
            self_mask=tgt_mask,
            cross_mask=cross_mask,
        )
        logits = self.output_proj(decoder_out)
        return logits, enc_weights, self_weights, cross_weights


def explain() -> None:
    steps = [
        "1) Embed source and target token ids with positional encoding.",
        "2) Pass source embeddings through N encoder blocks.",
        "3) Pass target embeddings through N decoder blocks with cross-attention.",
        "4) Project decoder outputs to vocabulary logits.",
        "5) Use logits for training or decoding.",
    ]
    for step in steps:
        print(step)


def demo() -> None:
    torch.manual_seed(0)
    batch = 2
    src_len = 4
    tgt_len = 3
    vocab_size = 20
    d_model = 8
    num_heads = 2
    d_ff = 32
    num_layers = 2

    src_ids = torch.randint(0, vocab_size, (batch, src_len))
    tgt_ids = torch.randint(0, vocab_size, (batch, tgt_len))

    model = Transformer(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        num_layers=num_layers,
        dropout_p=0.0,
    )
    logits, enc_weights, self_weights, cross_weights = model(src_ids, tgt_ids)
    print("logits shape:", logits.shape)
    print("encoder layers:", len(enc_weights))
    print("decoder layers:", len(self_weights))
    print("cross-attn layers:", len(cross_weights))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Module 07 - transformer model wrapper.")
    parser.add_argument("--explain", action="store_true", help="Print the core steps.")
    parser.add_argument("--demo", action="store_true", help="Run the demo.")
    args = parser.parse_args()

    if args.explain:
        explain()

    if args.demo or not args.explain:
        demo()
