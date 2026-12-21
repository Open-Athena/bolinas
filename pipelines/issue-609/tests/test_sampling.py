"""Tests for deterministic single-count sampling and Savanna byte token counting."""

import numpy as np
import pytest

from opengenome2_export.sampling import (
    hash_record_keys,
    plan_stratum_selection,
    selected_mask_for_shard,
)
from opengenome2_export.tokenizer import count_reference_tokens, encode_savanna_bytes


def test_savanna_byte_counting_preserves_case_and_stitch_markers():
    text = "ACGT@acgtN"
    byte_ids = encode_savanna_bytes(text)
    assert byte_ids == [65, 67, 71, 84, 64, 97, 99, 103, 116, 78]
    bp, tokens = count_reference_tokens(text)
    assert bp == 10
    assert tokens == 11


def test_plan_stratum_selection_is_deterministic_and_hits_target_without_duplication():
    rng = np.random.default_rng(123)
    shards_bp = {
        0: rng.integers(200, 1200, size=500, dtype=np.uint64),
        1: rng.integers(200, 1200, size=700, dtype=np.uint64),
        2: rng.integers(200, 1200, size=600, dtype=np.uint64),
    }
    target_tokens = 450_000

    cutoff_a, counts_a = plan_stratum_selection(
        seed=42,
        stratum_id="mrna",
        stratum_index=4,
        target_tokens=target_tokens,
        shard_indices=[(0, 0), (1, 1), (2, 2)],
        load_shard_bp=lambda idx: shards_bp[idx],
    )
    cutoff_b, counts_b = plan_stratum_selection(
        seed=42,
        stratum_id="mrna",
        stratum_index=4,
        target_tokens=target_tokens,
        shard_indices=[(0, 0), (1, 1), (2, 2)],
        load_shard_bp=lambda idx: shards_bp[idx],
    )
    cutoff_diff_seed, _ = plan_stratum_selection(
        seed=99,
        stratum_id="mrna",
        stratum_index=4,
        target_tokens=target_tokens,
        shard_indices=[(0, 0), (1, 1), (2, 2)],
        load_shard_bp=lambda idx: shards_bp[idx],
    )

    assert cutoff_a == cutoff_b
    assert counts_a == counts_b
    assert abs(cutoff_a.selected_tokens - target_tokens) <= 1201
    assert cutoff_a.cutoff_hash != cutoff_diff_seed.cutoff_hash

    # Every shard contributes proportionally and masks match exact planned counts.
    for global_idx, stratum_shard_idx, sel_rec, sel_bp, sel_tok in counts_a:
        assert sel_rec > 0
        assert sel_tok == sel_bp + sel_rec
        mask = selected_mask_for_shard(
            42, 4, stratum_shard_idx, shards_bp[global_idx].shape[0], cutoff_a
        )
        assert int(mask.sum()) == sel_rec
        assert int(shards_bp[global_idx][mask].sum()) == sel_bp


def test_plan_stratum_selection_fails_when_unique_tokens_insufficient():
    shards_bp = {0: np.array([100, 100, 100], dtype=np.uint64)}
    with pytest.raises(ValueError, match="less than target"):
        plan_stratum_selection(
            seed=42,
            stratum_id="promoters",
            stratum_index=8,
            target_tokens=304,
            shard_indices=[(0, 0)],
            load_shard_bp=lambda idx: shards_bp[idx],
        )


def test_hash_record_keys_differs_across_shards_and_strata():
    k0 = hash_record_keys(42, 0, 0, 10)
    k1 = hash_record_keys(42, 0, 1, 10)
    k2 = hash_record_keys(42, 1, 0, 10)
    assert not np.array_equal(k0, k1)
    assert not np.array_equal(k0, k2)
