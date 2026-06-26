import unittest

import torch

from transformer_scratch.module09_end_to_end import TrainingConfig, run_training


class TestModule09EndToEnd(unittest.TestCase):
    def test_run_training_outputs(self) -> None:
        config = TrainingConfig(steps=3, batch_size=4, seq_len=4, max_decode_len=6)
        result = run_training(config)

        initial_loss = result["initial_loss"]
        final_loss = result["final_loss"]
        decoded = result["decoded"]

        self.assertTrue(torch.isfinite(torch.tensor(initial_loss)))
        self.assertTrue(torch.isfinite(torch.tensor(final_loss)))
        self.assertEqual(decoded.shape[0], config.batch_size)
        self.assertLessEqual(decoded.shape[1], config.max_decode_len)
        self.assertTrue(torch.all(decoded[:, 0] == config.bos_id).item())


if __name__ == "__main__":
    unittest.main()
