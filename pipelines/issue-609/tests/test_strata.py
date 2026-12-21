"""Tests for Phase 1 strata definitions, weight normalization, and input manifest."""

import pytest

from opengenome2_export.strata import (
    DEFAULT_TARGET_TOKENS,
    OPENGENOME2_REVISION,
    PHASE1_STRATA,
    PUBLISHED_WEIGHT_SUM_BPS,
    apportion_target_tokens,
    load_input_manifest,
)


def test_apportion_target_tokens_matches_spec_table_and_sums_exactly():
    quotas = apportion_target_tokens(DEFAULT_TARGET_TOKENS)
    assert sum(quotas.values()) == DEFAULT_TARGET_TOKENS

    expected_billions = {
        "gtdb_v220_imgpr": 53.7207,
        "metagenomes": 71.6275,
        "imgvr_untagged": 8.9534,
        "mrna_splice_promoter": 26.8603,
        "mrna": 26.8603,
        "eukaryotic_genic_windows": 104.4568,
        "organelle": 1.4922,
        "ncrna": 5.9690,
        "promoters": 0.0597,
    }
    assert sum(s.published_weight_bps for s in PHASE1_STRATA) == PUBLISHED_WEIGHT_SUM_BPS
    for stratum in PHASE1_STRATA:
        actual_billions = quotas[stratum.stratum_id] / 1e9
        assert actual_billions == pytest.approx(expected_billions[stratum.stratum_id], abs=5e-5)


def test_input_manifest_covers_all_nine_training_strata():
    shards = load_input_manifest()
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

    assert set(strata_counts.keys()) == {s.stratum_id for s in PHASE1_STRATA}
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
