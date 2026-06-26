from __future__ import annotations

import argparse
from dataclasses import dataclass

import torch

from transformer_scratch.module07_transformer import Transformer
from transformer_scratch.module08_training import (
    build_copy_batch,
    greedy_decode,
    make_cross_mask,
    make_src_mask,
    make_tgt_mask,
    sequence_cross_entropy,
    train_step,
)


@dataclass
class TrainingConfig:
    vocab_size: int = 20
    d_model: int = 16
    num_heads: int = 2
    d_ff: int = 64
    num_layers: int = 2
    batch_size: int = 8
    seq_len: int = 5
    steps: int = 50
    lr: float = 0.01
    bos_id: int = 2
    eos_id: int = 3
    pad_id: int | None = None
    max_decode_len: int = 8
    seed: int = 0
    device: str = "cpu"


def compute_loss(
    model: Transformer,
    src_ids: torch.Tensor,
    tgt_ids: torch.Tensor,
    pad_id: int | None,
) -> float:
    model.eval()
    tgt_in = tgt_ids[:, :-1]
    tgt_out = tgt_ids[:, 1:]
    src_mask = make_src_mask(src_ids, pad_id)
    tgt_mask = make_tgt_mask(tgt_in, pad_id)
    cross_mask = make_cross_mask(src_ids, tgt_in.size(1), pad_id)

    with torch.no_grad():
        logits, _, _, _ = model(
            src_ids,
            tgt_in,
            src_mask=src_mask,
            tgt_mask=tgt_mask,
            cross_mask=cross_mask,
        )
        loss = sequence_cross_entropy(logits, tgt_out, pad_id=pad_id)
    return float(loss.item())


def run_training(config: TrainingConfig) -> dict[str, object]:
    torch.manual_seed(config.seed)
    device = torch.device(config.device)

    model = Transformer(
        vocab_size=config.vocab_size,
        d_model=config.d_model,
        num_heads=config.num_heads,
        d_ff=config.d_ff,
        num_layers=config.num_layers,
        dropout_p=0.0,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

    src_ids, tgt_ids = build_copy_batch(
        batch=config.batch_size,
        seq_len=config.seq_len,
        vocab_size=config.vocab_size,
        bos_id=config.bos_id,
        eos_id=config.eos_id,
        device=device,
    )

    initial_loss = compute_loss(model, src_ids, tgt_ids, config.pad_id)
    loss = initial_loss
    for _ in range(config.steps):
        loss = train_step(model, optimizer, src_ids, tgt_ids, pad_id=config.pad_id)

    decoded = greedy_decode(
        model,
        src_ids=src_ids,
        start_id=config.bos_id,
        end_id=config.eos_id,
        max_len=config.max_decode_len,
        pad_id=config.pad_id,
    )

    return {
        "initial_loss": initial_loss,
        "final_loss": loss,
        "decoded": decoded,
    }


def explain() -> None:
    steps = [
        "1) Build a small Transformer and a tiny copy dataset.",
        "2) Compute initial loss before training.",
        "3) Train for a few steps using teacher forcing.",
        "4) Decode with greedy search to get sample outputs.",
        "5) Report losses and decoded tokens.",
    ]
    for step in steps:
        print(step)


def demo() -> None:
    config = TrainingConfig()
    result = run_training(config)
    decoded = result["decoded"]
    print("initial loss:", round(result["initial_loss"], 4))
    print("final loss:", round(result["final_loss"], 4))
    print("decoded shape:", tuple(decoded.shape))
    print("decoded sample:", decoded[0].tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Module 09 - end-to-end training demo.")
    parser.add_argument("--explain", action="store_true", help="Print the core steps.")
    parser.add_argument("--demo", action="store_true", help="Run the demo.")
    args = parser.parse_args()

    if args.explain:
        explain()

    if args.demo or not args.explain:
        demo()
