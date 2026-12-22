"""Tests for Phase 1 strata definitions, 5B weight normalization, and pinned manifests."""

import pytest

from opengenome2_validation.strata import (
    OPENGENOME2_REVISION,
    PHASE1_STRATA,
    PUBLISHED_WEIGHT_SUM_BPS,
    SAMPLED_TARGET_TOKENS,
    apportion_target_tokens,
    load_train_manifest,
    load_valid_manifest,
)


def test_apportion_target_tokens_5b_sums_exactly_and_matches_renormalized_weights():
    quotas = apportion_target_tokens(SAMPLED_TARGET_TOKENS)
    assert sum(quotas.values()) == SAMPLED_TARGET_TOKENS
    assert sum(s.published_weight_bps for s in PHASE1_STRATA) == PUBLISHED_WEIGHT_SUM_BPS

    for stratum in PHASE1_STRATA:
        expected_share = stratum.published_weight_bps / PUBLISHED_WEIGHT_SUM_BPS
        assert quotas[stratum.stratum_id] / SAMPLED_TARGET_TOKENS == pytest.approx(
            expected_share, abs=1e-9
        )


def test_valid_manifest_covers_all_nine_valid_shards():
    shards = load_valid_manifest()
    assert len(shards) == 9
    assert [s.global_shard_index for s in shards] == list(range(9))
    assert [s.stratum_id for s in shards] == [s.stratum_id for s in PHASE1_STRATA]

    for shard in shards:
        assert shard.path.endswith("_valid_chunk1.jsonl.gz")
        assert "_train_" not in shard.path
        assert OPENGENOME2_REVISION in shard.url
        assert shard.size_bytes > 0


def test_train_manifest_covers_all_194_train_shards():
    shards = load_train_manifest()
    assert len(shards) == 194
    assert [s.global_shard_index for s in shards] == list(range(194))

    strata_counts: dict[str, int] = {}
    for shard in shards:
        assert "_train_" in shard.path
        assert "_valid_" not in shard.path
        assert "_test_" not in shard.path
        assert OPENGENOME2_REVISION in shard.url
        assert shard.size_bytes > 0
        strata_counts[shard.stratum_id] = strata_counts.get(shard.stratum_id, 0) + 1

    assert strata_counts == {
        "gtdb_v220_imgpr": 34,
        "metagenomes": 80,
        "imgvr_untagged": 4,
        "mrna_splice_promoter": 19,
        "mrna": 11,
        "eukaryotic_genic_windows": 40,
        "organelle": 1,
        "ncrna": 4,
        "promoters": 1,
    }
