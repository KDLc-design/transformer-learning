# Module 07 - Transformer Wrapper

Goal
Assemble a minimal Transformer model that includes embeddings, encoder stack,
decoder stack, and an output projection for logits.

Why this matters
- This wrapper connects all previously built components.
- It produces vocabulary logits for training or decoding.
- The structure matches a standard encoder-decoder Transformer.

Core ideas
1) Input embeddings
Use token embeddings + positional encoding for source and target tokens.

2) Encoder stack
Apply N encoder blocks to build contextual representations.

3) Decoder stack
Apply N decoder blocks with masked self-attention and cross-attention.

4) Output projection
Map decoder outputs back to vocabulary logits.

Files
- `transformer_scratch/module07_transformer.py`: Transformer wrapper model.
- `tests/test_module07_transformer.py`: tests for shapes and masking behavior.
- `guide/module07_transformer_practice.ipynb`: practice notebook without
  solutions.

Try it
Explain core steps:
python transformer_scratch/module07_transformer.py --explain

Run the demo:
python transformer_scratch/module07_transformer.py --demo

Run the tests:
python -m unittest -v tests/test_module07_transformer.py
