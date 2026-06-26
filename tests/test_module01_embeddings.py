import unittest

import math

import torch

from transformer_scratch.module01_embeddings import (
    DEFAULT_SPECIAL_TOKENS,
    Embedding,
    InputEmbedding,
    add_positional_encoding,
    build_vocab,
    encode,
    positional_encoding,
)


class TestModule01Embeddings(unittest.TestCase):
    def test_build_vocab_and_encode(self) -> None:
        texts = ["Hello world", "Hello there"]
        vocab = build_vocab(texts, specials=DEFAULT_SPECIAL_TOKENS)

        expected_tokens = DEFAULT_SPECIAL_TOKENS + ["hello", "there", "world"]
        self.assertEqual(vocab.id_to_token, expected_tokens)
        self.assertEqual(vocab.token_to_id["<pad>"], 0)
        self.assertEqual(vocab.token_to_id["<unk>"], 1)

        encoded = encode("Hello unknown world", vocab)
        self.assertEqual(
            encoded,
            [
                vocab.token_to_id["hello"],
                vocab.token_to_id["<unk>"],
                vocab.token_to_id["world"],
            ],
        )

    def test_embedding_shape_and_determinism(self) -> None:
        embedding = Embedding(vocab_size=10, d_model=4, seed=123)
        ids = [1, 2, 3]
        output = embedding(ids)

        self.assertEqual(output.shape, (3, 4))

        gen = torch.Generator()
        gen.manual_seed(123)
        expected_weight = torch.randn((10, 4), generator=gen) / math.sqrt(4)
        torch.testing.assert_close(output, expected_weight[ids], atol=1e-7, rtol=0.0)

    def test_positional_encoding_values(self) -> None:
        pe = positional_encoding(seq_len=1, d_model=6)
        self.assertEqual(pe.shape, (1, 6))

        torch.testing.assert_close(pe[0, 0], torch.tensor(0.0), atol=1e-7, rtol=0.0)
        torch.testing.assert_close(pe[0, 1], torch.tensor(1.0), atol=1e-7, rtol=0.0)
        torch.testing.assert_close(pe[0, 2], torch.tensor(0.0), atol=1e-7, rtol=0.0)
        torch.testing.assert_close(pe[0, 3], torch.tensor(1.0), atol=1e-7, rtol=0.0)

    def test_add_positional_encoding(self) -> None:
        token_embeddings = torch.zeros((3, 4))
        output = add_positional_encoding(token_embeddings)
        torch.testing.assert_close(output, positional_encoding(3, 4), atol=1e-7, rtol=0.0)

    def test_input_embedding_matches_manual_sum(self) -> None:
        vocab_size = 6
        d_model = 4
        ids = [0, 1, 2]

        module = InputEmbedding(vocab_size, d_model=d_model, max_len=8, seed=7)
        output = module(ids)

        manual = add_positional_encoding(module.token_embedding(ids))
        torch.testing.assert_close(output, manual, atol=1e-7, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
