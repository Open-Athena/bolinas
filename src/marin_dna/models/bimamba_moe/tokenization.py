"""Single-nucleotide DNA tokenization, RC augmentation, and BERT MLM masking."""

from dataclasses import dataclass

import numpy as np

from marin_dna.data.dna import reverse_complement

VOCAB_SIZE = 64
PAD_TOKEN_ID = 0
MASK_TOKEN_ID = 1
BOS_TOKEN_ID = 2
EOS_TOKEN_ID = 3
STITCH_TOKEN_ID = 4
BASE_A_ID = 5
BASE_C_ID = 6
BASE_G_ID = 7
BASE_T_ID = 8
BASE_N_ID = 9
NUM_RESERVED_SLOTS = VOCAB_SIZE - 10
MLM_IGNORE_INDEX = -100

CANONICAL_BASE_IDS = (BASE_A_ID, BASE_C_ID, BASE_G_ID, BASE_T_ID)

VOCAB_TOKENS: tuple[str, ...] = (
    "<pad>",
    "<mask>",
    "<bos>",
    "<eos>",
    "<stitch>",
    "A",
    "C",
    "G",
    "T",
    "N",
    *(f"<reserved_{i}>" for i in range(NUM_RESERVED_SLOTS)),
)
assert len(VOCAB_TOKENS) == VOCAB_SIZE

# ASCII byte -> token id lookup table (-1 indicates invalid byte).
_ASCII_TO_ID = np.full(256, -1, dtype=np.int16)
_ASCII_TO_LOWER = np.zeros(256, dtype=bool)

for _ch, _tid, _is_lower in (
    ("A", BASE_A_ID, False),
    ("C", BASE_C_ID, False),
    ("G", BASE_G_ID, False),
    ("T", BASE_T_ID, False),
    ("N", BASE_N_ID, False),
    ("a", BASE_A_ID, True),
    ("c", BASE_C_ID, True),
    ("g", BASE_G_ID, True),
    ("t", BASE_T_ID, True),
    ("n", BASE_N_ID, True),
    ("@", STITCH_TOKEN_ID, False),
    ("\n", EOS_TOKEN_ID, False),
):
    _ASCII_TO_ID[ord(_ch)] = _tid
    _ASCII_TO_LOWER[ord(_ch)] = _is_lower

# Rare IUPAC / RNA ambiguity codes in OpenGenome2 Phase 1 (incl. inosine 'I'
# in ncrna) map to N while preserving case.
for _iupac in "BDHIKMRSVWXY":
    _ASCII_TO_ID[ord(_iupac)] = BASE_N_ID
    _ASCII_TO_LOWER[ord(_iupac)] = False
    _ASCII_TO_ID[ord(_iupac.lower())] = BASE_N_ID
    _ASCII_TO_LOWER[ord(_iupac.lower())] = True

# Token-level complement table preserving special tokens and N.
_COMPLEMENT_ID = np.arange(VOCAB_SIZE, dtype=np.int64)
_COMPLEMENT_ID[BASE_A_ID] = BASE_T_ID
_COMPLEMENT_ID[BASE_T_ID] = BASE_A_ID
_COMPLEMENT_ID[BASE_C_ID] = BASE_G_ID
_COMPLEMENT_ID[BASE_G_ID] = BASE_C_ID

_ID_TO_CHAR = {
    EOS_TOKEN_ID: "\n",
    STITCH_TOKEN_ID: "@",
    BASE_A_ID: "A",
    BASE_C_ID: "C",
    BASE_G_ID: "G",
    BASE_T_ID: "T",
    BASE_N_ID: "N",
}


@dataclass(frozen=True)
class EncodedDna:
    """Tokenized DNA sequence and parallel lowercase repeat mask."""

    input_ids: np.ndarray
    is_lowercase: np.ndarray


@dataclass(frozen=True)
class MlmMaskedBatch:
    """BERT-style masked MLM inputs, labels, and repeat metadata."""

    input_ids: np.ndarray
    labels: np.ndarray
    is_lowercase: np.ndarray
    attention_mask: np.ndarray
    is_rc: np.ndarray


def encode_dna(seq: str) -> EncodedDna:
    """Encode a DNA string into padded vocab-64 token IDs and an is_lowercase mask.

    Normalizes lowercase bases to uppercase IDs while recording ``is_lowercase``,
    maps ``\\n`` to ``<eos>`` (id=3), maps ``@`` to ``<stitch>`` (id=4), and maps
    rare IUPAC / inosine codes (BDHIKMRSVWXY) to ``N`` (id=9). Raises ``ValueError``
    on unsupported characters.
    """
    if not seq:
        return EncodedDna(
            input_ids=np.empty(0, dtype=np.int64),
            is_lowercase=np.empty(0, dtype=bool),
        )
    try:
        raw = seq.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ValueError("DNA sequence must contain ASCII characters only") from exc

    byte_arr = np.frombuffer(raw, dtype=np.uint8)
    ids = _ASCII_TO_ID[byte_arr]
    if np.any(ids < 0):
        bad_bytes = sorted({int(b) for b in byte_arr[ids < 0]})
        bad_chars = [chr(b) for b in bad_bytes]
        raise ValueError(f"Unsupported DNA character(s): {bad_chars!r}")

    return EncodedDna(
        input_ids=ids.astype(np.int64),
        is_lowercase=_ASCII_TO_LOWER[byte_arr].copy(),
    )


def decode_dna_ids(input_ids: np.ndarray | list[int] | tuple[int, ...]) -> str:
    """Decode token IDs back to canonical uppercase DNA / special token strings."""
    out: list[str] = []
    for tid in np.asarray(input_ids, dtype=np.int64).tolist():
        if tid in _ID_TO_CHAR:
            out.append(_ID_TO_CHAR[tid])
        elif 0 <= tid < VOCAB_SIZE:
            out.append(VOCAB_TOKENS[tid])
        else:
            raise ValueError(f"Token id {tid} out of range [0, {VOCAB_SIZE})")
    return "".join(out)


def reverse_complement_encoded(encoded: EncodedDna) -> EncodedDna:
    """Reverse-complement tokenized DNA while preserving ``<stitch>`` and ``is_lowercase``."""
    return EncodedDna(
        input_ids=_COMPLEMENT_ID[encoded.input_ids[::-1]].copy(),
        is_lowercase=encoded.is_lowercase[::-1].copy(),
    )


def reverse_complement_dna_for_vocab(seq: str) -> str:
    """Reverse-complement raw DNA string, normalizing rare IUPAC codes before RC."""
    rc = reverse_complement(seq)
    # Rare IUPAC codes are collapsed to N during tokenization; normalize any remaining ones.
    encoded = encode_dna(rc)
    chars = [_ID_TO_CHAR[int(tid)] for tid in encoded.input_ids]
    return "".join(
        ch.lower() if low and ch in "ACGTN" else ch
        for ch, low in zip(chars, encoded.is_lowercase, strict=True)
    )


def apply_bert_mlm_mask(
    input_ids: np.ndarray,
    is_lowercase: np.ndarray,
    *,
    rng: np.random.Generator,
    mask_prob: float = 0.15,
    replace_mask_prob: float = 0.80,
    replace_random_prob: float = 0.10,
    rc_prob: float = 0.50,
    pad_token_id: int = PAD_TOKEN_ID,
) -> MlmMaskedBatch:
    """Apply per-example RC augmentation and 15% BERT MLM masking on a batch.

    Never masks ``<pad>``, ``<mask>``, ``<bos>``, ``<eos>``, or ``<stitch>``
    (any token id < 5). Random 10% replacements sample uniformly from A/C/G/T.
    """
    if input_ids.ndim != 2 or is_lowercase.shape != input_ids.shape:
        raise ValueError(
            f"Expected matching 2D arrays, got input_ids={input_ids.shape}, "
            f"is_lowercase={is_lowercase.shape}"
        )
    if not (0.0 <= mask_prob <= 1.0):
        raise ValueError(f"mask_prob must be in [0, 1], got {mask_prob}")
    if replace_mask_prob + replace_random_prob > 1.0 + 1e-9:
        raise ValueError("replace_mask_prob + replace_random_prob must be <= 1.0")
    if not (0.0 <= rc_prob <= 1.0):
        raise ValueError(f"rc_prob must be in [0, 1], got {rc_prob}")

    batch_size, seq_len = input_ids.shape
    out_ids = np.array(input_ids, dtype=np.int64, copy=True)
    out_lower = np.array(is_lowercase, dtype=bool, copy=True)
    attention_mask = out_ids != pad_token_id

    # 1. Per-example reverse-complement augmentation over valid (non-pad) prefix.
    is_rc: np.ndarray = np.asarray(rng.random(batch_size) < rc_prob, dtype=bool)
    for b in range(batch_size):
        if not is_rc[b]:
            continue
        valid_len = int(np.sum(attention_mask[b]))
        if valid_len > 0:
            out_ids[b, :valid_len] = _COMPLEMENT_ID[out_ids[b, :valid_len][::-1]]
            out_lower[b, :valid_len] = out_lower[b, :valid_len][::-1]

    # 2. Eligible positions: nucleotide tokens only (A, C, G, T, N -> id >= BASE_A_ID).
    eligible = out_ids >= BASE_A_ID
    mask_draws = rng.random((batch_size, seq_len))
    masked = eligible & (mask_draws < mask_prob)

    labels = np.full((batch_size, seq_len), MLM_IGNORE_INDEX, dtype=np.int64)
    labels[masked] = out_ids[masked]

    # 3. 80% <mask>, 10% random base (A/C/G/T), 10% unchanged.
    action_draws = rng.random((batch_size, seq_len))
    to_mask_tok = masked & (action_draws < replace_mask_prob)
    to_random_tok = (
        masked
        & (action_draws >= replace_mask_prob)
        & (action_draws < replace_mask_prob + replace_random_prob)
    )

    out_ids[to_mask_tok] = MASK_TOKEN_ID
    n_random = int(np.sum(to_random_tok))
    if n_random > 0:
        out_ids[to_random_tok] = rng.integers(
            BASE_A_ID, BASE_T_ID + 1, size=n_random, dtype=np.int64
        )

    return MlmMaskedBatch(
        input_ids=out_ids,
        labels=labels,
        is_lowercase=out_lower,
        attention_mask=attention_mask,
        is_rc=is_rc,
    )
