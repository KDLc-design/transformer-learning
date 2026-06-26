# Module 02 - Scaled Dot-Product Attention and Masking

Goal
Implement the core computation of a Transformer in PyTorch: scaled dot-product
attention with optional masking (including a causal mask for autoregressive
decoding).

Why this matters
- Attention decides "what to focus on" for each token.
- It replaces recurrence with direct interactions between all token pairs.
- Masking controls which tokens are allowed to attend to which others.

Core ideas
1) Queries, Keys, Values
Each token is represented by three vectors:
- Query (Q): what this token is looking for
- Key (K): what this token offers
- Value (V): the information to aggregate

2) Similarity via dot product
We compare each query against all keys:
scores = Q * K^T

3) Scale by sqrt(d_k)
Dot products grow with dimensionality, making softmax too peaky.
We scale by sqrt(d_k) to stabilize gradients:
scores = (Q * K^T) / sqrt(d_k)

4) Softmax to get attention weights
Each row of scores becomes a probability distribution:
weights = softmax(scores, dim=-1)

5) Weighted sum of values
The output is the weighted sum of the value vectors:
output = weights * V

6) Masks
Masks remove illegal attention links by forcing scores to a large negative value
before softmax. In this module we treat mask entries as:
- True / 1: allowed
- False / 0: blocked

The causal mask (lower-triangular) blocks a token from seeing future tokens:
token i can attend only to tokens 0..i.

Shapes (single sequence)
Q, K, V: (seq_len, d_model)
Scores:   (seq_len, seq_len)
Weights:  (seq_len, seq_len)
Output:   (seq_len, d_model)

Shapes (batch)
Q, K, V: (batch, seq_len, d_model)
Scores:   (batch, seq_len, seq_len)
Weights:  (batch, seq_len, seq_len)
Output:   (batch, seq_len, d_model)

Files
- `transformer_scratch/module02_attention.py`: softmax, attention, causal mask,
  plus a small ScaledDotProductAttention module for reuse.
- `tests/test_module02_attention.py`: tests for correctness and masking.
- `guide/module02_attention_practice.ipynb`: practice notebook without
  solutions.

Try it
Explain core steps:
python transformer_scratch/module02_attention.py --explain

Run the demo:
python transformer_scratch/module02_attention.py --demo

Run the tests:
python -m unittest -v tests/test_module02_attention.py
