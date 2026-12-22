"""Tests for sequence splitting, window slicing, query/target tiling, and sampling."""

from __future__ import annotations

import pytest

from og2_decontam.tiling import (
    EvalWindow,
    UniformWindowReservoir,
    partition_shards_balanced,
    split_and_tile_target,
    split_eval_windows,
    tile_eval_window_for_query,
)


def test_split_eval_windows_removes_at_delimiters_and_keeps_short_segments() -> None:
    seg0 = "A" * 10
    seg1 = "C" * 17_500
    text = f"@{seg0}@@{seg1}@"
    windows = split_eval_windows(text, window_len=8_000)

    assert windows == [
        (0, 0, seg0),
        (1, 0, "C" * 8_000),
        (1, 8_000, "C" * 8_000),
        (1, 16_000, "C" * 1_500),
    ]
    assert all("@" not in w_text for _, _, w_text in windows)


def test_tile_eval_window_for_query_tracks_offsets_and_short_tail() -> None:
    win = "A" * 1_000 + "C" * 1_000 + "G" * 30
    tiles, skipped_tiles, skipped_bp = tile_eval_window_for_query(
        win, tile_len=1_000, min_tile_len=50
    )

    assert tiles == [(0, "A" * 1_000), (1_000, "C" * 1_000)]
    assert skipped_tiles == 1
    assert skipped_bp == 30


def test_tile_eval_window_for_query_keeps_short_whole_window_above_floor() -> None:
    win = "acgtACGT" * 4  # 32 bp whole window (<50 bp, >=15 bp k-mer floor)
    tiles, skipped_tiles, skipped_bp = tile_eval_window_for_query(
        win, tile_len=1_000, min_tile_len=50, min_whole_window_len=15
    )

    assert tiles == [(0, win)]
    assert skipped_tiles == 0
    assert skipped_bp == 0

    too_short, sk_t, sk_bp = tile_eval_window_for_query(
        "ACGTACGTAC", tile_len=1_000, min_tile_len=50, min_whole_window_len=15
    )
    assert too_short == []
    assert sk_t == 1
    assert sk_bp == 10


def test_tile_eval_window_for_query_rejects_at_delimiter() -> None:
    with pytest.raises(ValueError, match="@"):
        tile_eval_window_for_query("ACGT@TGCA")


def test_split_and_tile_target_recovers_32kb_boundary_with_2kb_overlap() -> None:
    motif = "ACGTTGCAA" * 111 + "G"  # 1,000 bp unique-ish marker
    assert len(motif) == 1_000
    long_seq = "A" * 31_500 + motif + "T" * 37_500
    assert len(long_seq) == 70_000

    tiles = split_and_tile_target(long_seq, tile_len=32_000, step=30_000)

    assert [len(t) for t in tiles] == [32_000, 32_000, 10_000]
    assert motif in tiles[1]
    assert tiles[0][30_000:] == tiles[1][:2_000]


def test_uniform_window_reservoir_exhausts_when_max_samples_is_none() -> None:
    res = UniformWindowReservoir(max_samples=None, seed=42)
    w1 = EvalWindow("sampled_5b", "promoters", 10, 0, 0, 600)
    w2 = EvalWindow("sampled_5b", "promoters", 2, 0, 0, 600)
    res.add(w1)
    res.add(w2)

    assert res.finalize() == [w2, w1]


def test_uniform_window_reservoir_samples_unbiasedly_and_deterministically() -> None:
    def draw(seed: int) -> float:
        res = UniformWindowReservoir(max_samples=200, seed=seed)
        for i in range(1_000):
            bp = 8_000 if i % 2 == 0 else 400
            res.add(EvalWindow("sampled_5b", "mrna", i, 0, 0, bp))
        picked = res.finalize()
        return sum(1 for w in picked if w.bp == 8_000) / len(picked)

    frac1 = draw(123)
    frac2 = draw(123)
    assert frac1 == frac2
    assert 0.38 <= frac1 <= 0.62


def test_partition_shards_balanced_covers_every_shard_once() -> None:
    shards: list[dict[str, object]] = [{"path": f"p{i}", "bp": (i + 1) * 100} for i in range(10)]
    groups = partition_shards_balanced(shards, num_groups=3)

    flat = [str(s["path"]) for g in groups for s in g]
    assert sorted(flat) == sorted(str(s["path"]) for s in shards)
    loads = [sum(int(str(s["bp"])) for s in g) for g in groups]
    assert max(loads) - min(loads) <= 300
