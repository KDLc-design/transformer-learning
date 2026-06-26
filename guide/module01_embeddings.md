# Module 01 - Tokenization, Vocabulary, Embeddings, Positional Encoding

Goal
Build the very first pieces of a Transformer in PyTorch: turn text into token
ids, map ids to continuous vectors (embeddings), then inject position
information.

Why this matters
- Neural networks operate on numbers, not raw text. The vocabulary and token ids
  are the bridge from text to numbers.
- Embeddings turn discrete ids into dense vectors that the model can learn.
- A Transformer has no recurrence or convolution, so it needs positional
  information to know order. Positional encodings provide that signal.

Core ideas
1) Tokenization (very simple here)
We split text on whitespace and lowercase everything. Real models use subword
tokenizers, but we start simple to see the pipeline end-to-end.

2) Vocabulary
We count token frequencies and assign each token an integer id.
Special tokens:
- <pad>: used later for batching and padding
- <unk>: used for unknown tokens
- <bos>/<eos>: begin/end of sentence tokens (used later for decoding)

3) Embeddings (PyTorch)
An embedding matrix W has shape (vocab_size, d_model).
For a token id i, the embedding is W[i].
We implement this as a tiny torch.nn.Module so it plugs into later layers.

4) Sinusoidal positional encoding (from "Attention Is All You Need")
For position pos and dimension i:
PE[pos, 2i]   = sin(pos / 10000^(2i/d_model))
PE[pos, 2i+1] = cos(pos / 10000^(2i/d_model))

This creates smooth, frequency-based position signals. We add these to the
token embeddings so each token vector carries both content and position.

5) InputEmbedding module
We combine token embeddings + positional encoding into a small module that
returns the final input vectors for attention layers. This is the basic
"ready-to-use" output for the rest of the Transformer.

Files
- `transformer_scratch/module01_embeddings.py`: code for vocab, embeddings, and
  positional encoding, plus a small InputEmbedding module.
- `tests/test_module01_embeddings.py`: tests for correctness.
- `guide/module01_embeddings_practice.ipynb`: practice notebook without
  solutions.

Try it
Explain core steps:
python transformer_scratch/module01_embeddings.py --explain

Run the demo:
python transformer_scratch/module01_embeddings.py --demo

Run the tests:
python -m unittest -v tests/test_module01_embeddings.py
