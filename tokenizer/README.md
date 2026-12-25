# Tokenizer

How text becomes tokens, the first step in a GPT-style model. First a simple tokenizer, then byte-pair encoding (BPE).

## What's inside

- `Tokenizer.ipynb`: a simple tokenizer with `encode()` (text to tokens) and `decode()` (tokens back to text).
- `bpe.py`: byte-pair encoding written from scratch (train, encode, decode). Tests are in `test_bpe.py`.
- `BPE_From_Scratch.ipynb`: trains it on `the-verdict.txt`.
- `Byte_Pair_Encoding.ipynb`: the same idea using the `tiktoken` library.

## Run it

Open the notebooks in Jupyter from this folder, so the text file path resolves.
