from __future__ import annotations

import argparse
from typing import Iterable

import torch
import torch.nn.functional as F

from transformer_scratch.module02_attention import causal_mask
from transformer_scratch.module07_transformer import Transformer


def make_src_mask(src_ids: torch.Tensor, pad_id: int | None) -> torch.Tensor | None:
    if pad_id is None:
        return None
    if src_ids.ndim != 2:
        raise ValueError("src_ids must have shape (batch, src_len)")
    keep = src_ids != pad_id
    return keep.unsqueeze(1).repeat(1, src_ids.size(1), 1)


def make_tgt_mask(tgt_ids: torch.Tensor, pad_id: int | None) -> torch.Tensor:
    if tgt_ids.ndim != 2:
        raise ValueError("tgt_ids must have shape (batch, tgt_len)")
    seq_len = tgt_ids.size(1)
    causal = causal_mask(seq_len, device=tgt_ids.device)
    if pad_id is None:
        return causal
    keep = tgt_ids != pad_id
    pad_mask = keep.unsqueeze(1).repeat(1, seq_len, 1)
    return pad_mask & causal


def make_cross_mask(
    src_ids: torch.Tensor,
    tgt_len: int,
    pad_id: int | None,
) -> torch.Tensor | None:
    if pad_id is None:
        return None
    if src_ids.ndim != 2:
        raise ValueError("src_ids must have shape (batch, src_len)")
    keep = src_ids != pad_id
    return keep.unsqueeze(1).repeat(1, tgt_len, 1)


def sequence_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pad_id: int | None = None,
) -> torch.Tensor:
    if logits.ndim != 3:
        raise ValueError("logits must have shape (batch, seq_len, vocab_size)")
    vocab_size = logits.size(-1)
    flat_logits = logits.reshape(-1, vocab_size)
    flat_targets = targets.reshape(-1)
    if pad_id is None:
        return F.cross_entropy(flat_logits, flat_targets)
    return F.cross_entropy(flat_logits, flat_targets, ignore_index=pad_id)


def train_step(
    model: Transformer,
    optimizer: torch.optim.Optimizer,
    src_ids: torch.Tensor,
    tgt_ids: torch.Tensor,
    pad_id: int | None = None,
) -> float:
    if tgt_ids.size(1) < 2:
        raise ValueError("tgt_ids must have length >= 2 for teacher forcing")

    model.train()
    optimizer.zero_grad(set_to_none=True)

    tgt_in = tgt_ids[:, :-1]
    tgt_out = tgt_ids[:, 1:]

    src_mask = make_src_mask(src_ids, pad_id)
    tgt_mask = make_tgt_mask(tgt_in, pad_id)
    cross_mask = make_cross_mask(src_ids, tgt_in.size(1), pad_id)

    logits, _, _, _ = model(
        src_ids,
        tgt_in,
        src_mask=src_mask,
        tgt_mask=tgt_mask,
        cross_mask=cross_mask,
    )
    loss = sequence_cross_entropy(logits, tgt_out, pad_id=pad_id)
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def greedy_decode(
    model: Transformer,
    src_ids: torch.Tensor,
    start_id: int,
    end_id: int | None,
    max_len: int,
    pad_id: int | None = None,
) -> torch.Tensor:
    model.eval()
    batch = src_ids.size(0)
    device = src_ids.device

    src_mask = make_src_mask(src_ids, pad_id)
    output = torch.full((batch, 1), start_id, dtype=torch.long, device=device)
    finished = torch.zeros(batch, dtype=torch.bool, device=device)

    for _ in range(max_len - 1):
        tgt_mask = make_tgt_mask(output, pad_id)
        cross_mask = make_cross_mask(src_ids, output.size(1), pad_id)
        logits, _, _, _ = model(
            src_ids,
            output,
            src_mask=src_mask,
            tgt_mask=tgt_mask,
            cross_mask=cross_mask,
        )
        next_id = logits[:, -1].argmax(dim=-1, keepdim=True)
        output = torch.cat([output, next_id], dim=1)

        if end_id is not None:
            finished = finished | (next_id.squeeze(1) == end_id)
            if finished.all():
                break

    return output


def build_copy_batch(
    batch: int,
    seq_len: int,
    vocab_size: int,
    bos_id: int,
    eos_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = torch.randint(4, vocab_size, (batch, seq_len), device=device)
    bos = torch.full((batch, 1), bos_id, dtype=torch.long, device=device)
    eos = torch.full((batch, 1), eos_id, dtype=torch.long, device=device)
    src = tokens
    tgt = torch.cat([bos, tokens, eos], dim=1)
    return src, tgt


def explain() -> None:
    steps = [
        "1) Use teacher forcing: feed target inputs shifted right.",
        "2) Build masks: causal for targets and optional padding masks.",
        "3) Compute logits and cross-entropy loss against next tokens.",
        "4) Backprop + optimizer step to update model weights.",
        "5) Use greedy decoding to generate tokens autoregressively.",
    ]
    for step in steps:
        print(step)


def demo() -> None:
    torch.manual_seed(0)
    device = torch.device("cpu")
    vocab_size = 20
    d_model = 16
    num_heads = 2
    d_ff = 64
    num_layers = 2
    bos_id = 2
    eos_id = 3

    model = Transformer(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        num_layers=num_layers,
        dropout_p=0.0,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    src_ids, tgt_ids = build_copy_batch(
        batch=4,
        seq_len=4,
        vocab_size=vocab_size,
        bos_id=bos_id,
        eos_id=eos_id,
        device=device,
    )

    initial_loss = train_step(model, optimizer, src_ids, tgt_ids, pad_id=None)
    for _ in range(30):
        loss = train_step(model, optimizer, src_ids, tgt_ids, pad_id=None)

    decoded = greedy_decode(
        model,
        src_ids=src_ids,
        start_id=bos_id,
        end_id=eos_id,
        max_len=6,
    )
    print("initial loss:", round(initial_loss, 4))
    print("final loss:", round(loss, 4))
    print("decoded shape:", decoded.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Module 08 - training step and greedy decoding.")
    parser.add_argument("--explain", action="store_true", help="Print the core steps.")
    parser.add_argument("--demo", action="store_true", help="Run the demo.")
    args = parser.parse_args()

    if args.explain:
        explain()

    if args.demo or not args.explain:
        demo()
