# Module 04 - Feed-Forward, LayerNorm, Residual (Pre-Norm)

Goal
Implement the standard Transformer feed-forward sublayer, LayerNorm, and a
residual connection in PyTorch. This block is used after attention in each
layer.

Why this matters
- The feed-forward network adds non-linearity and expands model capacity.
- LayerNorm stabilizes training and helps gradients flow.
- Residual connections keep information from being lost across layers.

Core ideas
1) Feed-forward network (FFN)
Two linear layers with a ReLU in between:
FFN(x) = W2 * ReLU(W1 * x)
We apply dropout between the two projections.

2) LayerNorm
Normalize across the feature dimension:
LN(x) = (x - mean) / sqrt(var + eps) * gamma + beta
We implement gamma (weight) and beta (bias) as learnable parameters.

3) Residual connection
Add the sublayer output back to the input:
y = x + Dropout(sublayer(x))

4) Pre-Norm block
Modern Transformers often use "pre-norm":
y = x + Dropout(FFN(LN(x)))

Files
- `transformer_scratch/module04_ffn_norm.py`: FFN, LayerNorm, Residual, PreNorm.
- `tests/test_module04_ffn_norm.py`: tests for shape and correctness.
- `guide/module04_ffn_norm_practice.ipynb`: practice notebook without solutions.

Try it
Explain core steps:
python transformer_scratch/module04_ffn_norm.py --explain

Run the demo:
python transformer_scratch/module04_ffn_norm.py --demo

Run the tests:
python -m unittest -v tests/test_module04_ffn_norm.py
