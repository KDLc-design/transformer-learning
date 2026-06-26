# Module 05 - Transformer Encoder Block

Goal
Combine self-attention and feed-forward sublayers into a full Transformer
encoder block in PyTorch. This is the core unit stacked in encoder models.

Why this matters
- The encoder block is the building block for encoding input sequences.
- It combines self-attention (context mixing) with an FFN (nonlinearity).
- The output is immediately usable as input to another encoder block or a head.

Core ideas
1) Pre-norm self-attention
We apply LayerNorm, then multi-head self-attention:
Y = X + Dropout(MHA(LN(X)))

2) Pre-norm feed-forward
We apply LayerNorm, then the feed-forward network:
Z = Y + Dropout(FFN(LN(Y)))

3) Masks
Masks control which tokens can attend to others (padding or causal masks).

Shapes
Input:  (batch, seq_len, d_model)
Output: (batch, seq_len, d_model)
Weights: (batch, heads, seq_len, seq_len)

Files
- `transformer_scratch/module05_encoder_block.py`: encoder block.
- `tests/test_module05_encoder_block.py`: tests for shapes and masking.
- `guide/module05_encoder_block_practice.ipynb`: practice notebook without
  solutions.

Try it
Explain core steps:
python transformer_scratch/module05_encoder_block.py --explain

Run the demo:
python transformer_scratch/module05_encoder_block.py --demo

Run the tests:
python -m unittest -v tests/test_module05_encoder_block.py
