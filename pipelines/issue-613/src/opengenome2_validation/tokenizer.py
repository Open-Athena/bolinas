"""Savanna byte-level reference token accounting."""

import numpy as np

SAVANNA_TOKENIZER_COMMIT = "7b819b8609ce0b29deff79358a294b59d8299d07"
SAVANNA_TOKENIZER_URL = (
    f"https://github.com/Zymrael/savanna/blob/{SAVANNA_TOKENIZER_COMMIT}/"
    "savanna/tokenizer/tokenizer.py#L277-L306"
)
SAVANNA_EOD_ID = 0
SAVANNA_PAD_ID = 1
SAVANNA_VOCAB_SIZE = 512


def encode_savanna_bytes(text: str) -> list[int]:
    """Encode ``text`` into byte token IDs matching Savanna's CharLevelTokenizer.

    Returns the per-byte uint8 token IDs without appending ``SAVANNA_EOD_ID``.
    """
    raw = text.encode("utf-8")
    return np.frombuffer(raw, dtype=np.uint8).tolist()


def count_reference_tokens(text: str) -> tuple[int, int]:
    """Return ``(bp, reference_tokens)`` for one source record.

    Matches Savanna's byte tokenizer: one token ID per UTF-8 byte of ``text``
    plus one end-of-document token per record.
    """
    bp = len(text.encode("utf-8"))
    return bp, bp + 1
