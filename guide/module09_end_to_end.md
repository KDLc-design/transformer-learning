# Module 09 - End-to-End Training Demo

Goal
Run a minimal end-to-end training loop that produces decoded outputs. This
connects the model, training step, and greedy decoding into one script.

Why this matters
- You can verify the full pipeline works from inputs to outputs.
- Training uses teacher forcing and masked attention.
- Decoding demonstrates how the model generates sequences.

Core ideas
1) Build a small Transformer with fixed hyperparameters.
2) Create a tiny copy task dataset (source -> same target).
3) Train for a small number of steps.
4) Decode with greedy search from <bos> until <eos> or max length.
5) Print losses and sample decoded tokens.

Files
- `transformer_scratch/module09_end_to_end.py`: training + decoding demo.
- `tests/test_module09_end_to_end.py`: tests that the loop runs and outputs shape.
- `guide/module09_end_to_end_practice.ipynb`: practice notebook without
  solutions.

Try it
Explain core steps:
python transformer_scratch/module09_end_to_end.py --explain

Run the demo:
python transformer_scratch/module09_end_to_end.py --demo

Run the tests:
python -m unittest -v tests/test_module09_end_to_end.py
