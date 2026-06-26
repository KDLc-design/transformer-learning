import unittest

import torch

from transformer_scratch.module07_transformer import Transformer
from transformer_scratch.module02_attention import causal_mask


class TestModule07Transformer(unittest.TestCase):
    def test_transformer_shapes(self) -> None:
        torch.manual_seed(0)
        batch = 2
        src_len = 4
        tgt_len = 3
        vocab_size = 20
        model = Transformer(
            vocab_size=vocab_size,
            d_model=8,
            num_heads=2,
            d_ff=16,
            num_layers=2,
            dropout_p=0.0,
        )
        src_ids = torch.randint(0, vocab_size, (batch, src_len))
        tgt_ids = torch.randint(0, vocab_size, (batch, tgt_len))

        logits, enc_weights, self_weights, cross_weights = model(src_ids, tgt_ids)
        self.assertEqual(logits.shape, (batch, tgt_len, vocab_size))
        self.assertEqual(len(enc_weights), 2)
        self.assertEqual(len(self_weights), 2)
        self.assertEqual(len(cross_weights), 2)
        self.assertEqual(enc_weights[0].shape, (batch, 2, src_len, src_len))
        self.assertEqual(self_weights[0].shape, (batch, 2, tgt_len, tgt_len))
        self.assertEqual(cross_weights[0].shape, (batch, 2, tgt_len, src_len))

    def test_transformer_with_masks(self) -> None:
        torch.manual_seed(1)
        batch = 1
        src_len = 3
        tgt_len = 3
        vocab_size = 10
        model = Transformer(
            vocab_size=vocab_size,
            d_model=8,
            num_heads=2,
            d_ff=16,
            num_layers=1,
            dropout_p=0.0,
        )
        src_ids = torch.randint(0, vocab_size, (batch, src_len))
        tgt_ids = torch.randint(0, vocab_size, (batch, tgt_len))

        tgt_mask = causal_mask(tgt_len, device=tgt_ids.device)
        logits, _, self_weights, _ = model(src_ids, tgt_ids, tgt_mask=tgt_mask)

        upper = torch.triu(self_weights[0], diagonal=1)
        self.assertLess(upper.max().item(), 1e-7)
        self.assertEqual(logits.shape, (batch, tgt_len, vocab_size))


if __name__ == "__main__":
    unittest.main()
