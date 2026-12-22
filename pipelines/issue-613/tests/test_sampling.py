"""Tests for deterministic hash selection with exclusions and >1% oversized tail skipping."""

import numpy as np
import pytest

from opengenome2_validation.sampling import (
    hash_record_keys,
    plan_stratum_selection_with_exclusions,
)
from opengenome2_validation.tokenizer import count_reference_tokens, encode_savanna_bytes


def _oracle_select(
    seed: int,
    stratum_index: int,
    shards_bp: dict[int, np.ndarray],
    shards_excl: dict[int, set[int]],
    target_tokens: int,
) -> tuple[dict[int, list[int]], int, int]:
    """Brute-force global-sort reference implementation for small test inputs."""
    candidates: list[tuple[int, int, int, int]] = []
    for shard_idx, bp_arr in sorted(shards_bp.items()):
        keys = hash_record_keys(seed, stratum_index, shard_idx, bp_arr.shape[0])
        excl = shards_excl[shard_idx]
        for rec_idx in range(bp_arr.shape[0]):
            if rec_idx in excl:
                continue
            candidates.append((int(keys[rec_idx]), shard_idx, rec_idx, int(bp_arr[rec_idx])))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    selected: dict[int, list[int]] = {s: [] for s in shards_bp}
    running_tok = 0
    skipped = 0
    for _, shard_idx, rec_idx, bp_val in candidates:
        rec_tok = bp_val + 1
        if running_tok + rec_tok <= target_tokens:
            selected[shard_idx].append(rec_idx)
            running_tok += rec_tok
            if running_tok == target_tokens:
                break
        elif running_tok * 100 < 99 * target_tokens:
            skipped += 1
        else:
            break

    for sel_list in selected.values():
        sel_list.sort()
    return selected, running_tok, skipped


def test_savanna_byte_counting_preserves_case_and_stitch_markers():
    text = "ACGT@acgtN"
    byte_ids = encode_savanna_bytes(text)
    assert byte_ids == [65, 67, 71, 84, 64, 97, 99, 103, 116, 78]
    bp, tokens = count_reference_tokens(text)
    assert bp == 10
    assert tokens == 11


@pytest.mark.parametrize("seed", [1001, 42, 7])
def test_plan_stratum_selection_matches_oracle_with_exclusions_and_oversized_skip(seed: int):
    rng = np.random.default_rng(seed + 10)
    shards_bp = {
        0: rng.integers(300, 1500, size=250, dtype=np.uint64),
        1: rng.integers(300, 1500, size=300, dtype=np.uint64),
        2: rng.integers(300, 1500, size=200, dtype=np.uint64),
    }
    # Inject several huge records that force >1% shortfall skipping near the tail.
    shards_bp[0][10] = 25_000
    shards_bp[1][42] = 30_000
    shards_bp[2][99] = 20_000

    shards_excl = {
        0: set(range(0, 250, 4)),
        1: set(range(1, 300, 5)),
        2: {5, 6, 7, 100, 101},
    }
    shards_excl_arr = {k: np.array(sorted(v), dtype=np.uint64) for k, v in shards_excl.items()}
    target_tokens = 250_000

    expected_sel, expected_tok, expected_skipped = _oracle_select(
        seed, 5, shards_bp, shards_excl, target_tokens
    )

    summary, per_shard = plan_stratum_selection_with_exclusions(
        seed=seed,
        stratum_id="eukaryotic_genic_windows",
        stratum_index=5,
        target_tokens=target_tokens,
        shard_indices=[(0, 0), (1, 1), (2, 2)],
        load_shard_bp=lambda idx: shards_bp[idx],
        load_shard_excluded=lambda idx: shards_excl_arr[idx],
    )

    assert summary.selected_tokens == expected_tok
    assert summary.selected_tokens <= target_tokens
    assert len(summary.skipped_oversized_records) == expected_skipped
    assert summary.excluded_records == sum(len(v) for v in shards_excl.values())

    for sel in per_shard:
        assert sel.selected_indices.tolist() == expected_sel[sel.global_shard_index]
        assert (
            np.intersect1d(sel.selected_indices, shards_excl_arr[sel.global_shard_index]).size == 0
        )


def test_plan_stratum_selection_one_percent_skip_vs_stop_threshold():
    # Craft deterministic record sizes so we test both:
    # 1) stopping when shortfall <= 1% (does NOT skip)
    # 2) skipping when shortfall > 1% and fitting smaller later records
    seed = 1001
    stratum_index = 6
    n = 150
    keys = hash_record_keys(seed, stratum_index, 0, n)
    order = np.argsort(keys)

    # First 90 records in hash order: 109 bp + 1 EOD = 110 tokens each -> 9,900 tokens (99.0% of 10,000)
    # 91st record in hash order: 500 tokens (would exceed 10,000; since 9,900 is exactly 1% below, stop!)
    # 92nd..149th records: 50 tokens each (would fit if not stopped).
    bp_arr = np.full(n, 49, dtype=np.uint64)
    bp_arr[order[:90]] = 109
    bp_arr[order[90]] = 499

    summary_stop, _ = plan_stratum_selection_with_exclusions(
        seed=seed,
        stratum_id="organelle",
        stratum_index=stratum_index,
        target_tokens=10_000,
        shard_indices=[(0, 0)],
        load_shard_bp=lambda _: bp_arr,
        load_shard_excluded=lambda _: np.empty(0, dtype=np.uint64),
    )
    assert summary_stop.selected_tokens == 9_900
    assert summary_stop.selected_records == 90
    assert len(summary_stop.skipped_oversized_records) == 0

    # Now make first 89 records 110 tokens (9,790 tokens = 2.1% below 10,000):
    # 90th record is oversized (499 bp = 500 tokens -> 9,790 + 500 > 10,000).
    # Since 9,790 < 9,900 (>1% below), skip 90th record and pick smaller records until within 1%!
    bp_skip = np.full(n, 49, dtype=np.uint64)
    bp_skip[order[:89]] = 109
    bp_skip[order[89]] = 499

    summary_skip, per_shard_skip = plan_stratum_selection_with_exclusions(
        seed=seed,
        stratum_id="organelle",
        stratum_index=stratum_index,
        target_tokens=10_000,
        shard_indices=[(0, 0)],
        load_shard_bp=lambda _: bp_skip,
        load_shard_excluded=lambda _: np.empty(0, dtype=np.uint64),
    )
    assert len(summary_skip.skipped_oversized_records) == 1
    assert summary_skip.skipped_oversized_records[0].record_index == int(order[89])
    assert int(order[89]) not in set(per_shard_skip[0].selected_indices.tolist())
    assert 9_900 <= summary_skip.selected_tokens <= 10_000


def test_plan_stratum_selection_fails_when_eligible_tokens_insufficient():
    bp = np.array([100, 100, 100], dtype=np.uint64)
    excl = np.array([1], dtype=np.uint64)
    with pytest.raises(ValueError, match="eligible tokens after exclusions"):
        plan_stratum_selection_with_exclusions(
            seed=1001,
            stratum_id="promoters",
            stratum_index=8,
            target_tokens=250,
            shard_indices=[(0, 0)],
            load_shard_bp=lambda _: bp,
            load_shard_excluded=lambda _: excl,
        )
