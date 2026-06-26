# Module 03 - Multi-Head Attention

Goal
Build multi-head attention in PyTorch. This wraps scaled dot-product attention
with learnable projections and produces outputs ready for downstream
Transformer layers.

Why this matters
- Multi-head attention lets the model attend to different patterns in parallel.
- The output projection mixes information across heads.
- This is a core building block used in both encoder and decoder stacks.

Core ideas
1) Linear projections
We project inputs into Q, K, V using learned linear layers:
Q = XW_q, K = XW_k, V = XW_v

2) Split into heads
We reshape (batch, seq_len, d_model) to (batch, heads, seq_len, head_dim).
Each head attends independently with smaller dimensionality.

3) Scaled dot-product attention (per head)
Attention is computed in each head, optionally using a mask.

4) Combine heads + output projection
We concatenate heads and apply a final linear layer to return to d_model.
This output is ready for residual connections and feed-forward layers later.

Mask shapes
The module accepts masks in these shapes:
- (query_len, key_len)
- (batch, query_len, key_len)
- (batch, 1, query_len, key_len)
- (batch, heads, query_len, key_len)

Files
- `transformer_scratch/module03_multihead.py`: multi-head attention and helpers.
- `tests/test_module03_multihead.py`: tests for shapes and masking.
- `guide/module03_multihead_practice.ipynb`: practice notebook without
  solutions.

Try it
Explain core steps:
python transformer_scratch/module03_multihead.py --explain

Run the demo:
python transformer_scratch/module03_multihead.py --demo

Run the tests:
python -m unittest -v tests/test_module03_multihead.py
