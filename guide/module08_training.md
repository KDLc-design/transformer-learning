# Module 08 - Training Step and Greedy Decoding

Goal
Add training utilities (loss + optimizer step) and a greedy decoding loop so
the Transformer can produce outputs end-to-end.

Why this matters
- Training requires teacher forcing and a shifted target sequence.
- Loss must ignore padding tokens when batching.
- Decoding turns model logits into tokens at inference time.

Core ideas
1) Teacher forcing
Use tgt_in = tgt[:, :-1] as input and predict tgt_out = tgt[:, 1:].

2) Masks
- Target mask uses a causal (triangular) mask to block future tokens.
- Optional padding masks prevent attention on pad tokens.

3) Loss
Use cross-entropy over all time steps:
loss = CE(logits, tgt_out), ignoring pad_id if provided.

4) Training step
Forward pass -> loss -> backward -> optimizer step.

5) Greedy decoding
Start with <bos>, then repeatedly:
predict next token from the last timestep and append it.
Stop on <eos> or max_len.

Files
- `transformer_scratch/module08_training.py`: training utilities and decoding.
- `tests/test_module08_training.py`: tests for loss, updates, and decoding.
- `guide/module08_training_practice.ipynb`: practice notebook without
  solutions.

Try it
Explain core steps:
python transformer_scratch/module08_training.py --explain

Run the demo:
python transformer_scratch/module08_training.py --demo

Run the tests:
python -m unittest -v tests/test_module08_training.py
