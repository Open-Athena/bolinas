"""Tests for associative MMseqs2 hit folding, coverage curves, rules, and matrices."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from og2_decontam.aggregation import (
    ScanAccumulator,
    apply_hits_tsv,
    build_dataset_summary,
    classify_homology_tier,
    compute_window_metrics,
    drops_under_middle,
    drops_under_permissive,
    drops_under_strict,
    fident_to_bp,
    longest_contiguous_run,
)
from og2_decontam.constants import DATASET_SAMPLED, STRATA


def test_fident_to_bp_does_not_promote_below_threshold() -> None:
    assert fident_to_bp(0.0) == 0
    assert fident_to_bp(0.57) == 5_700
    assert fident_to_bp(0.899) == 8_990
    assert fident_to_bp(0.8999) == 8_999
    assert fident_to_bp(0.900) == 9_000
    assert fident_to_bp(0.950) == 9_500
    assert fident_to_bp(1.000) == 10_000


def test_longest_contiguous_run_handles_boundaries_and_empty() -> None:
    assert longest_contiguous_run(np.array([], dtype=np.bool_)) == 0
    assert longest_contiguous_run(np.array([False, False], dtype=np.bool_)) == 0
    assert longest_contiguous_run(np.array([True, True, True], dtype=np.bool_)) == 3
    mask = np.array([True, True, False, True, True, True, False, True], dtype=np.bool_)
    assert longest_contiguous_run(mask) == 3


def test_decontamination_rule_boundaries_use_exact_rational_ratios() -> None:
    # Middle rule: >=10% bp OR >=250 bp span at >=90% identity.
    assert not drops_under_middle(covered_bp_90=249, longest_hit_bp_90=249, window_bp=8_000)
    assert drops_under_middle(covered_bp_90=250, longest_hit_bp_90=250, window_bp=8_000)
    assert not drops_under_middle(covered_bp_90=39, longest_hit_bp_90=39, window_bp=400)
    assert drops_under_middle(covered_bp_90=40, longest_hit_bp_90=39, window_bp=400)

    assert not drops_under_strict(covered_bp_80=799, window_bp=8_000)
    assert drops_under_strict(covered_bp_80=800, window_bp=8_000)

    assert not drops_under_permissive(covered_bp_95=1_999, window_bp=8_000)
    assert drops_under_permissive(covered_bp_95=2_000, window_bp=8_000)

    assert classify_homology_tier(0.6999) == "novel"
    assert classify_homology_tier(0.7000) == "homologous"
    assert classify_homology_tier(0.9200) == "homologous"


def test_scan_accumulator_stitches_tile_boundary_and_merges_associatively(tmp_path: Path) -> None:
    # Single 2,000 bp window in stratum 0 split into two 1,000 bp query tiles.
    window_offsets = np.array([0], dtype=np.uint64)
    window_bps = np.array([2_000], dtype=np.uint64)
    window_stratum_idx = np.array([0], dtype=np.int8)
    tile_window_idx = np.array([0, 0], dtype=np.uint32)
    tile_offset_in_window = np.array([0, 1_000], dtype=np.uint32)
    tile_qlen = np.array([1_000, 1_000], dtype=np.uint32)
    tile_stratum_idx = np.array([0, 0], dtype=np.int8)

    # Shard A hits [851..1000] (1-based inclusive, 150 bp) in tile 0 (reverse strand coords).
    tsv_a = tmp_path / "a.tsv"
    tsv_a.write_text("0\t1|99|0\t0.920\t0.150\t1000\t851\t150\t1e-20\t220.0\n")
    # Shard B hits [1..150] (150 bp) in tile 1 from same stratum (0) at higher bits.
    tsv_b = tmp_path / "b.tsv"
    tsv_b.write_text("1\t0|42|0\t0.910\t0.150\t1\t150\t150\t1e-25\t250.0\n")

    acc_a = ScanAccumulator.zeros(total_bp=2_000, n_windows=1, n_tiles=2)
    acc_b = ScanAccumulator.zeros(total_bp=2_000, n_windows=1, n_tiles=2)
    assert apply_hits_tsv(
        str(tsv_a),
        acc_a,
        window_offsets,
        window_bps,
        window_stratum_idx,
        tile_window_idx,
        tile_offset_in_window,
        tile_qlen,
    ) == 1
    assert apply_hits_tsv(
        str(tsv_b),
        acc_b,
        window_offsets,
        window_bps,
        window_stratum_idx,
        tile_window_idx,
        tile_offset_in_window,
        tile_qlen,
    ) == 1

    # Merge in both orders and verify exact equality.
    merged_ab = ScanAccumulator.zeros(total_bp=2_000, n_windows=1, n_tiles=2)
    merged_ab.merge(acc_a)
    merged_ab.merge(acc_b)

    merged_ba = ScanAccumulator.zeros(total_bp=2_000, n_windows=1, n_tiles=2)
    merged_ba.merge(acc_b)
    merged_ba.merge(acc_a)

    assert np.array_equal(merged_ab.base_max_bp, merged_ba.base_max_bp)
    assert np.array_equal(merged_ab.win_best_train_s, merged_ba.win_best_train_s)

    metrics = compute_window_metrics(merged_ab, window_offsets, window_bps)
    assert int(metrics["covered_bp_90"][0]) == 300
    # Stitched across the 1,000 bp tile boundary -> 300 bp contiguous run -> dropped by middle rule!
    assert int(metrics["longest_hit_bp_90"][0]) == 300
    assert bool(metrics["drop_middle"][0]) is True
    assert float(merged_ab.win_max_fident[0]) == np.float32(0.920)
    assert float(merged_ab.win_same_max_fident[0]) == np.float32(0.910)
    assert float(merged_ab.win_cross_max_fident[0]) == np.float32(0.920)
    assert int(merged_ab.win_best_train_s[0]) == 0

    summary = build_dataset_summary(
        dataset_label=DATASET_SAMPLED,
        acc=merged_ab,
        window_metrics=metrics,
        window_offsets=window_offsets,
        window_bps=window_bps,
        window_stratum_idx=window_stratum_idx,
        window_dataset_mask=np.array([True]),
        tile_stratum_idx=tile_stratum_idx,
        tile_dataset_mask=np.array([True, True]),
        phase1_shares={s: 1.0 / len(STRATA) for s in STRATA},
    )
    assert summary["by_stratum"][STRATA[0]]["bp_covered_pct"]["90"] == 15.0
    assert summary["by_stratum"][STRATA[0]]["bp_covered_pct"]["92"] == 7.5
    assert summary["by_stratum"][STRATA[0]]["bp_covered_pct"]["93"] == 0.0
    assert summary["by_stratum"][STRATA[0]]["rules"]["middle"]["drop_rate"] == 1.0


def test_cross_stratum_matrix_uses_qcov50_and_highest_bits(tmp_path: Path) -> None:
    tsv = tmp_path / "hits.tsv"
    # Tile 0 (stratum 4 = mrna): low-qcov cross hit ignored; two qcov>=0.50 hits -> higher bits wins (stratum 5).
    tsv.write_text(
        "0\t3|1|0\t0.990\t0.400\t1\t400\t400\t1e-50\t999.0\n"
        "0\t4|2|0\t0.950\t0.800\t1\t800\t800\t1e-40\t300.0\n"
        "0\t5|3|0\t0.930\t0.850\t1\t850\t850\t1e-45\t420.0\n"
    )
    acc = ScanAccumulator.zeros(total_bp=1_000, n_windows=1, n_tiles=1)
    apply_hits_tsv(
        str(tsv),
        acc,
        window_offsets=np.array([0], dtype=np.uint64),
        window_bps=np.array([1_000], dtype=np.uint64),
        window_stratum_idx=np.array([4], dtype=np.int8),
        tile_window_idx=np.array([0], dtype=np.uint32),
        tile_offset_in_window=np.array([0], dtype=np.uint32),
        tile_qlen=np.array([1_000], dtype=np.uint32),
    )
    metrics = compute_window_metrics(
        acc,
        np.array([0], dtype=np.uint64),
        np.array([1_000], dtype=np.uint64),
    )
    summary = build_dataset_summary(
        dataset_label=DATASET_SAMPLED,
        acc=acc,
        window_metrics=metrics,
        window_offsets=np.array([0], dtype=np.uint64),
        window_bps=np.array([1_000], dtype=np.uint64),
        window_stratum_idx=np.array([4], dtype=np.int8),
        window_dataset_mask=np.array([True]),
        tile_stratum_idx=np.array([4], dtype=np.int8),
        tile_dataset_mask=np.array([True]),
        phase1_shares={s: 1.0 / len(STRATA) for s in STRATA},
    )
    # At >=0.90, highest bits is stratum 5 (eukaryotic_genic_windows).
    assert summary["cross_stratum_matrix_qcov50"]["0.90"]["mrna"] == {
        "eukaryotic_genic_windows": 100.0
    }
    # At >=0.95, only stratum 4 (mrna) qualifies with qcov>=0.50.
    assert summary["cross_stratum_matrix_qcov50"]["0.95"]["mrna"] == {"mrna": 100.0}


def test_official_valid_uses_phase1_weighting_and_records_bp_weighted() -> None:
    acc = ScanAccumulator.zeros(total_bp=1_100, n_windows=2, n_tiles=2)
    # Window 0 (gtdb_v220_imgpr, 100 bp): 100% covered at 95%.
    acc.base_max_bp[0:100] = 9_500
    # Window 1 (metagenomes, 1,000 bp): 0% covered.
    window_offsets = np.array([0, 100], dtype=np.uint64)
    window_bps = np.array([100, 1_000], dtype=np.uint64)
    window_stratum_idx = np.array([0, 1], dtype=np.int8)
    metrics = compute_window_metrics(acc, window_offsets, window_bps)
    shares = {s: 0.0 for s in STRATA}
    shares["gtdb_v220_imgpr"] = 0.75
    shares["metagenomes"] = 0.25

    summary = build_dataset_summary(
        dataset_label="official_valid",
        acc=acc,
        window_metrics=metrics,
        window_offsets=window_offsets,
        window_bps=window_bps,
        window_stratum_idx=window_stratum_idx,
        window_dataset_mask=np.array([True, True]),
        tile_stratum_idx=np.array([0, 1], dtype=np.int8),
        tile_dataset_mask=np.array([True, True]),
        phase1_shares=shares,
    )
    assert summary["aggregate_weighting"] == "phase1_weighted"
    assert summary["aggregate_bp_covered_pct"]["90"] == 75.0
    assert abs(summary["bp_weighted_bp_covered_pct"]["90"] - (100.0 * 100 / 1_100)) < 1e-4


def test_apply_hits_tsv_preserves_exact_fident_thresholds(tmp_path: Path) -> None:
    # Exact decimal thresholds 0.700, 0.800, 0.900, 0.950 must NOT round down in float32.
    tsv = tmp_path / "exact_thresholds.tsv"
    tsv.write_text(
        "0\t1|1|0\t0.700\t0.300\t1\t300\t300\t1e-20\t200.0\n"
        "0\t2|2|0\t0.800\t0.300\t301\t600\t300\t1e-25\t250.0\n"
        "1\t3|3|0\t0.900\t0.300\t1\t300\t300\t1e-30\t300.0\n"
        "1\t4|4|0\t0.950\t0.500\t301\t800\t500\t1e-40\t400.0\n"
    )
    window_offsets = np.array([0], dtype=np.uint64)
    window_bps = np.array([2_000], dtype=np.uint64)
    window_stratum_idx = np.array([0], dtype=np.int8)
    tile_window_idx = np.array([0, 0], dtype=np.uint32)
    tile_offset_in_window = np.array([0, 1_000], dtype=np.uint32)
    tile_qlen = np.array([1_000, 1_000], dtype=np.uint32)
    tile_stratum_idx = np.array([0, 0], dtype=np.int8)

    acc = ScanAccumulator.zeros(total_bp=2_000, n_windows=1, n_tiles=2)
    assert apply_hits_tsv(
        str(tsv),
        acc,
        window_offsets,
        window_bps,
        window_stratum_idx,
        tile_window_idx,
        tile_offset_in_window,
        tile_qlen,
    ) == 4

    metrics = compute_window_metrics(acc, window_offsets, window_bps)
    assert int(metrics["covered_bp_70"][0]) == 1_400
    assert int(metrics["covered_bp_80"][0]) == 1_100
    assert int(metrics["covered_bp_90"][0]) == 800
    assert int(metrics["covered_bp_95"][0]) == 500
    assert int(metrics["longest_hit_bp_70"][0]) == 800
    assert int(metrics["longest_hit_bp_80"][0]) == 800
    assert int(metrics["longest_hit_bp_90"][0]) == 800
    assert int(metrics["longest_hit_bp_95"][0]) == 500
    assert bool(metrics["drop_strict"][0]) is True
    assert bool(metrics["drop_middle"][0]) is True
    assert bool(metrics["drop_permissive"][0]) is True

    summary = build_dataset_summary(
        dataset_label=DATASET_SAMPLED,
        acc=acc,
        window_metrics=metrics,
        window_offsets=window_offsets,
        window_bps=window_bps,
        window_stratum_idx=window_stratum_idx,
        window_dataset_mask=np.array([True]),
        tile_stratum_idx=tile_stratum_idx,
        tile_dataset_mask=np.array([True, True]),
        phase1_shares={s: 1.0 / len(STRATA) for s in STRATA},
    )
    # Tile 1 has exact fident 0.950 with qcov 0.500 -> must appear in both 0.90 and 0.95 matrices.
    assert summary["cross_stratum_matrix_qcov50"]["0.90"][STRATA[0]] == {STRATA[4]: 50.0}
    assert summary["cross_stratum_matrix_qcov50"]["0.95"][STRATA[0]] == {STRATA[4]: 50.0}


def test_homology_tier_consistent_at_float32_boundary() -> None:
    boundary_f32 = np.float32(0.700)
    widened_f64 = float(boundary_f32)
    assert classify_homology_tier(boundary_f32) == "homologous"
    assert classify_homology_tier(widened_f64) == "homologous"

    acc = ScanAccumulator.zeros(total_bp=1_000, n_windows=1, n_tiles=1)
    acc.win_max_fident[0] = boundary_f32
    window_offsets = np.array([0], dtype=np.uint64)
    window_bps = np.array([1_000], dtype=np.uint64)
    metrics = compute_window_metrics(acc, window_offsets, window_bps)
    summary = build_dataset_summary(
        dataset_label=DATASET_SAMPLED,
        acc=acc,
        window_metrics=metrics,
        window_offsets=window_offsets,
        window_bps=window_bps,
        window_stratum_idx=np.array([0], dtype=np.int8),
        window_dataset_mask=np.array([True]),
        tile_stratum_idx=np.array([0], dtype=np.int8),
        tile_dataset_mask=np.array([True]),
        phase1_shares={s: 1.0 / len(STRATA) for s in STRATA},
    )
    assert summary["by_stratum"][STRATA[0]]["exported_novel_windows"] == 0
    assert summary["by_stratum"][STRATA[0]]["exported_homologous_windows"] == 1


def test_equal_bits_tie_break_is_deterministic_and_commutative(tmp_path: Path) -> None:
    window_offsets = np.array([0], dtype=np.uint64)
    window_bps = np.array([1_000], dtype=np.uint64)
    window_stratum_idx = np.array([4], dtype=np.int8)
    tile_window_idx = np.array([0], dtype=np.uint32)
    tile_offset_in_window = np.array([0], dtype=np.uint32)
    tile_qlen = np.array([1_000], dtype=np.uint32)

    tsv_a = tmp_path / "a.tsv"
    tsv_a.write_text("0\t5|1|0\t0.950\t0.800\t1\t800\t800\t1e-50\t500.0\n")
    tsv_b = tmp_path / "b.tsv"
    tsv_b.write_text("0\t3|2|0\t0.950\t0.800\t1\t800\t800\t1e-50\t500.0\n")

    tsv_ab = tmp_path / "ab.tsv"
    tsv_ab.write_text(tsv_a.read_text() + tsv_b.read_text())
    tsv_ba = tmp_path / "ba.tsv"
    tsv_ba.write_text(tsv_b.read_text() + tsv_a.read_text())

    def fold(path: Path) -> ScanAccumulator:
        acc = ScanAccumulator.zeros(total_bp=1_000, n_windows=1, n_tiles=1)
        apply_hits_tsv(
            str(path),
            acc,
            window_offsets,
            window_bps,
            window_stratum_idx,
            tile_window_idx,
            tile_offset_in_window,
            tile_qlen,
        )
        return acc

    acc_a, acc_b = fold(tsv_a), fold(tsv_b)
    merged_ab = ScanAccumulator.zeros(total_bp=1_000, n_windows=1, n_tiles=1)
    merged_ab.merge(acc_a)
    merged_ab.merge(acc_b)
    merged_ba = ScanAccumulator.zeros(total_bp=1_000, n_windows=1, n_tiles=1)
    merged_ba.merge(acc_b)
    merged_ba.merge(acc_a)

    assert int(merged_ab.win_best_train_s[0]) == 3
    assert int(merged_ba.win_best_train_s[0]) == 3
    assert np.array_equal(merged_ab.tile_best_train_s, merged_ba.tile_best_train_s)

    acc_ab, acc_ba = fold(tsv_ab), fold(tsv_ba)
    assert int(acc_ab.win_best_train_s[0]) == 3
    assert int(acc_ba.win_best_train_s[0]) == 3
    assert np.array_equal(acc_ab.tile_best_train_s, acc_ba.tile_best_train_s)


def test_apply_hits_tsv_distinguishes_empty_from_malformed(tmp_path: Path) -> None:
    empty = tmp_path / "empty.tsv"
    empty.write_text("")
    bad = tmp_path / "bad.tsv"
    bad.write_text("not_a_number\tbad\trow\n")

    acc = ScanAccumulator.zeros(total_bp=1_000, n_windows=1, n_tiles=1)
    window_offsets = np.array([0], dtype=np.uint64)
    window_bps = np.array([1_000], dtype=np.uint64)
    window_stratum_idx = np.array([0], dtype=np.int8)
    tile_window_idx = np.array([0], dtype=np.uint32)
    tile_offset_in_window = np.array([0], dtype=np.uint32)
    tile_qlen = np.array([1_000], dtype=np.uint32)
    assert (
        apply_hits_tsv(
            str(empty),
            acc,
            window_offsets,
            window_bps,
            window_stratum_idx,
            tile_window_idx,
            tile_offset_in_window,
            tile_qlen,
        )
        == 0
    )
    with pytest.raises(pa.ArrowInvalid):
        apply_hits_tsv(
            str(bad),
            acc,
            window_offsets,
            window_bps,
            window_stratum_idx,
            tile_window_idx,
            tile_offset_in_window,
            tile_qlen,
        )
