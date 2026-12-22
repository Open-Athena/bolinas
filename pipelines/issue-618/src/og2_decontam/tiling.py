"""Sequence splitting, window slicing, query/target tiling, and uniform reservoir sampling."""

from __future__ import annotations

import random
from dataclasses import dataclass

from og2_decontam.constants import (
    EVAL_WINDOW_LEN,
    MIN_QUERY_TILE_LEN,
    MIN_WHOLE_WINDOW_QUERY_LEN,
    QUERY_TILE_LEN,
    TARGET_TILE_LEN,
    TARGET_TILE_STEP,
)


@dataclass(frozen=True)
class EvalWindow:
    """A single non-overlapping evaluation window extracted from a record."""

    dataset: str
    stratum: str
    source_id: int
    segment_idx: int
    window_start: int
    bp: int


@dataclass(frozen=True)
class QueryTile:
    """A single query piece belonging to an evaluation window."""

    query_idx: int
    window_idx: int
    offset_in_window: int
    qlen: int


def split_eval_windows(
    text: str,
    window_len: int = EVAL_WINDOW_LEN,
) -> list[tuple[int, int, str]]:
    """Split on '@' and slice non-empty segments into non-overlapping eval windows.

    Returns tuples of (segment_idx, window_start, window_text) using 0-based
    coordinates within each non-empty post-'@' segment. Segments shorter than
    ``window_len`` are kept intact; zero '@' characters remain in returned text.
    """
    windows: list[tuple[int, int, str]] = []
    parts = text.split("@") if "@" in text else [text]
    segment_idx = 0
    for seg in parts:
        seg_len = len(seg)
        if seg_len == 0:
            continue
        if seg_len <= window_len:
            windows.append((segment_idx, 0, seg))
        else:
            for start in range(0, seg_len, window_len):
                windows.append((segment_idx, start, seg[start : start + window_len]))
        segment_idx += 1
    return windows


def tile_eval_window_for_query(
    window_text: str,
    tile_len: int = QUERY_TILE_LEN,
    min_tile_len: int = MIN_QUERY_TILE_LEN,
    min_whole_window_len: int = MIN_WHOLE_WINDOW_QUERY_LEN,
) -> tuple[list[tuple[int, str]], int, int]:
    """Tile a single eval window (no '@') into non-overlapping query pieces.

    Returns (kept_tiles, skipped_tile_count, skipped_bp) where each kept tile
    is (offset_in_window, sequence). Whole windows (start == 0) are retained
    when at least ``min_whole_window_len`` bp (default 15, the -k 15 floor);
    trailing remainder tiles (start > 0) shorter than ``min_tile_len`` are skipped.
    """
    if "@" in window_text:
        raise ValueError("Eval window text must not contain '@' delimiters")
    n = len(window_text)
    if n == 0:
        return [], 0, 0
    tiles: list[tuple[int, str]] = []
    skipped_tiles = 0
    skipped_bp = 0
    for start in range(0, n, tile_len):
        piece = window_text[start : start + tile_len]
        floor = min_whole_window_len if start == 0 else min_tile_len
        if len(piece) >= floor:
            tiles.append((start, piece))
        else:
            skipped_tiles += 1
            skipped_bp += len(piece)
    return tiles, skipped_tiles, skipped_bp


def split_and_tile_target(
    text: str,
    tile_len: int = TARGET_TILE_LEN,
    step: int = TARGET_TILE_STEP,
) -> list[str]:
    """Split training record on '@' and tile segments > tile_len with overlap."""
    out: list[str] = []
    parts = text.split("@") if "@" in text else [text]
    for seg in parts:
        n = len(seg)
        if n == 0:
            continue
        if n <= tile_len:
            out.append(seg)
            continue
        pos = 0
        while pos < n:
            end = min(n, pos + tile_len)
            out.append(seg[pos:end])
            if end == n:
                break
            pos += step
    return out


class UniformWindowReservoir:
    """Algorithm R uniform reservoir sampler without replacement in O(K) RAM.

    If ``max_samples`` is ``None``, retains all offered windows.
    """

    def __init__(self, max_samples: int | None, seed: int) -> None:
        self.max_samples = max_samples
        self._rng = random.Random(seed)
        self._items: list[EvalWindow] = []
        self._seen = 0

    def add(self, window: EvalWindow) -> None:
        if window.bp <= 0:
            return
        if self.max_samples is None:
            self._items.append(window)
            self._seen += 1
            return
        self._seen += 1
        if len(self._items) < self.max_samples:
            self._items.append(window)
            return
        j = self._rng.randrange(self._seen)
        if j < self.max_samples:
            self._items[j] = window

    def finalize(self) -> list[EvalWindow]:
        """Return selected windows sorted by (source_id, segment_idx, window_start)."""
        selected = list(self._items)
        selected.sort(key=lambda w: (w.source_id, w.segment_idx, w.window_start))
        return selected


def partition_shards_balanced(
    shards: list[dict],
    num_groups: int,
) -> list[list[dict]]:
    """Assign shards across ``num_groups`` groups via greedy longest-bp-first packing."""
    if num_groups <= 0:
        raise ValueError(f"num_groups must be positive, got {num_groups}")
    effective = min(num_groups, len(shards))
    groups: list[list[dict]] = [[] for _ in range(effective)]
    loads = [0] * effective
    for shard in sorted(shards, key=lambda s: int(s["bp"]), reverse=True):
        min_idx = min(range(effective), key=lambda i: loads[i])
        groups[min_idx].append(shard)
        loads[min_idx] += int(shard["bp"])
    return groups
