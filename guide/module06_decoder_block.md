# Module 06 - Transformer Decoder Block

Goal
Build a Transformer decoder block in PyTorch with masked self-attention, cross-
attention over encoder outputs, and a feed-forward network.

Why this matters
- The decoder generates output tokens step by step.
- Masked self-attention prevents looking ahead.
- Cross-attention lets the decoder condition on encoder representations.

Core ideas
1) Masked self-attention (pre-norm)
Y = X + Dropout(MHA(LN(X), mask=self_mask))

2) Cross-attention (pre-norm)
Z = Y + Dropout(MHA(LN(Y), K=memory, V=memory, mask=cross_mask))

3) Feed-forward (pre-norm)
O = Z + Dropout(FFN(LN(Z)))

Shapes
X:      (batch, tgt_len, d_model)
memory: (batch, src_len, d_model)
Self weights:  (batch, heads, tgt_len, tgt_len)
Cross weights: (batch, heads, tgt_len, src_len)

Mask shapes
- (tgt_len, tgt_len) for self-attention
- (batch, tgt_len, src_len) or (batch, heads, tgt_len, src_len) for cross-attn

Files
- `transformer_scratch/module06_decoder_block.py`: decoder block.
- `tests/test_module06_decoder_block.py`: tests for shapes and masking.
- `guide/module06_decoder_block_practice.ipynb`: practice notebook without
  solutions.

Try it
Explain core steps:
python transformer_scratch/module06_decoder_block.py --explain

Run the demo:
python transformer_scratch/module06_decoder_block.py --demo

Run the tests:
python -m unittest -v tests/test_module06_decoder_block.py
