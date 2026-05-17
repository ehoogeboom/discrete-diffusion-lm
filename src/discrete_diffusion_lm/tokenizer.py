"""GPT-2 BPE wrapper around tiktoken."""
from __future__ import annotations

from functools import lru_cache

import tiktoken


GPT2_VOCAB_SIZE = 50257   # real tokens (incl. <|endoftext|> = 50256)
GPT2_PADDED_VOCAB = 50304 # round up to a multiple of 64 for faster matmuls
EOT_ID = 50256


@lru_cache(maxsize=1)
def gpt2_encoder() -> tiktoken.Encoding:
    return tiktoken.get_encoding("gpt2")


def encode(text: str) -> list[int]:
    return gpt2_encoder().encode_ordinary(text)


def decode(ids: list[int]) -> str:
    # Drop any ids past the real vocab (mask token, padding) before decoding.
    real = [i for i in ids if i < GPT2_VOCAB_SIZE]
    return gpt2_encoder().decode(real)
