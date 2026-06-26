import unittest

import torch

from transformer_scratch.module07_transformer import Transformer
from transformer_scratch.module08_training import (
    greedy_decode,
    sequence_cross_entropy,
    train_step,
)


class TestModule08Training(unittest.TestCase):
    def test_sequence_cross_entropy_ignores_pad(self) -> None:
        pad_id = 0
        logits = torch.zeros((1, 2, 3))
        targets = torch.tensor([[1, pad_id]])

        loss = sequence_cross_entropy(logits, targets, pad_id=pad_id)
        expected = torch.nn.functional.cross_entropy(logits[:, 0, :], targets[:, 0])
        torch.testing.assert_close(loss, expected, atol=1e-7, rtol=0.0)

    def test_train_step_updates_params(self) -> None:
        torch.manual_seed(0)
        vocab_size = 12
        model = Transformer(
            vocab_size=vocab_size,
            d_model=8,
            num_heads=2,
            d_ff=16,
            num_layers=1,
            dropout_p=0.0,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        src_ids = torch.randint(4, vocab_size, (2, 3))
        tgt_ids = torch.randint(4, vocab_size, (2, 4))

        before = [p.detach().clone() for p in model.parameters() if p.requires_grad]
        loss = train_step(model, optimizer, src_ids, tgt_ids, pad_id=None)
        self.assertTrue(torch.isfinite(torch.tensor(loss)))

        changed = False
        for p_old, p_new in zip(before, [p for p in model.parameters() if p.requires_grad]):
            if not torch.allclose(p_old, p_new):
                changed = True
                break
        self.assertTrue(changed)

    def test_greedy_decode_shape(self) -> None:
        torch.manual_seed(1)
        vocab_size = 10
        model = Transformer(
            vocab_size=vocab_size,
            d_model=8,
            num_heads=2,
            d_ff=16,
            num_layers=1,
            dropout_p=0.0,
        )
        src_ids = torch.randint(0, vocab_size, (2, 4))
        decoded = greedy_decode(
            model,
            src_ids=src_ids,
            start_id=1,
            end_id=None,
            max_len=5,
        )
        self.assertEqual(decoded.shape, (2, 5))
        self.assertTrue(torch.all(decoded[:, 0] == 1).item())


if __name__ == "__main__":
    unittest.main()
