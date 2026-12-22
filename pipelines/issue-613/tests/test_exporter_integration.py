"""End-to-end integration tests for official valid and disjoint sampled holdout pipelines."""

import gzip
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from opengenome2_validation.cli import _resolve_task_parallelism
from opengenome2_validation.exporter import (
    SOURCES_SCHEMA,
    build_selection_plan,
    export_official_valid,
    export_shards,
    finalize_sampled_export,
    index_shards,
    prepare_exclusions,
)
from opengenome2_validation.strata import OPENGENOME2_REVISION, PHASE1_STRATA, InputShard
from opengenome2_validation.verifier import (
    verify_disjointness,
    verify_official_completeness,
    verify_savanna_comparison,
    verify_savanna_comparison_both,
    verify_schema_and_contiguity,
)


def _write_jsonl_gz(path: Path, texts: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for text in texts:
            fh.write(json.dumps({"text": text}) + "\n")


def _make_synthetic_shards(
    raw_dir: Path,
    specs: list[tuple[int, str, int, str, list[str]]],
) -> list[InputShard]:
    shards: list[InputShard] = []
    for g_idx, sid, s_idx, rel_path, texts in specs:
        fp = raw_dir / rel_path
        _write_jsonl_gz(fp, texts)
        shards.append(
            InputShard(
                global_shard_index=g_idx,
                stratum_id=sid,
                stratum_shard_index=s_idx,
                path=rel_path,
                url=fp.as_uri(),
                size_bytes=fp.stat().st_size,
                oid=f"oid-{g_idx}",
                lfs_sha256=None,
            )
        )
    return shards


def test_official_valid_and_sampled_holdout_end_to_end(tmp_path: Path):
    raw_dir = tmp_path / "hf_raw"

    # 1. Official valid dataset across all 9 strata (preserving case and '@' stitch markers).
    valid_specs = [
        (
            idx,
            stratum.stratum_id,
            0,
            f"json/pretraining_or_both_phases/{stratum.stratum_id}/data_{stratum.stratum_id}_valid_chunk1.jsonl.gz",
            [f"acgt@{'C' * (40 + i)}@tt" if idx % 2 else f"ACGT{'A' * (30 + i)}" for i in range(6)],
        )
        for idx, stratum in enumerate(PHASE1_STRATA)
    ]
    valid_shards = _make_synthetic_shards(raw_dir, valid_specs)
    official_staging = str(tmp_path / "official_staging")
    official_out = str(tmp_path / "official_out")

    official_manifest = export_official_valid(valid_shards, official_staging, official_out)
    assert official_manifest["revision"] == OPENGENOME2_REVISION
    assert official_manifest["totals"]["records"] == 54

    int_res = verify_schema_and_contiguity(official_out)
    assert int_res["passed"] is True
    assert int_res["contiguous_source_ids"] is True

    # 2. Sampled holdout dataset with prior phase1-300b exclusions.
    train_specs = [
        (
            0,
            "gtdb_v220_imgpr",
            0,
            "json/pretraining_or_both_phases/gtdb_v220_imgpr/data_gtdb_train_chunk1.jsonl.gz",
            [f"ACGT{'G' * (40 + i)}" for i in range(50)],
        ),
        (
            1,
            "gtdb_v220_imgpr",
            1,
            "json/pretraining_or_both_phases/gtdb_v220_imgpr/data_gtdb_train_chunk2.jsonl.gz",
            [f"tgca{'c' * (40 + i)}" for i in range(50)],
        ),
        (
            2,
            "eukaryotic_genic_windows",
            0,
            "json/pretraining_or_both_phases/eukaryotic_genic_windows/windows_5kb_train_chunk1.jsonl.gz",
            [f"ACGTacgt@{'T' * (50 + i)}@gg" for i in range(60)],
        ),
    ]
    train_shards = _make_synthetic_shards(raw_dir, train_specs)

    # Create synthetic prior 300B sources.parquet excluding subset of train records.
    excl_path = tmp_path / "phase1_300b_sources.parquet"
    excl_rows: list[tuple[int, str, str, int]] = []
    sid_counter = 0
    for r in range(0, 50, 3):
        excl_rows.append((sid_counter, "gtdb_v220_imgpr", train_specs[0][3], r))
        sid_counter += 1
    for r in range(1, 50, 3):
        excl_rows.append((sid_counter, "gtdb_v220_imgpr", train_specs[1][3], r))
        sid_counter += 1
    for r in range(0, 60, 4):
        excl_rows.append((sid_counter, "eukaryotic_genic_windows", train_specs[2][3], r))
        sid_counter += 1

    excl_table = pa.table(
        {
            "source_id": pa.array([r[0] for r in excl_rows], type=pa.uint64()),
            "stratum": pa.array([r[1] for r in excl_rows], type=pa.string()),
            "hf_shard": pa.array([r[2] for r in excl_rows], type=pa.string()),
            "record_index": pa.array([r[3] for r in excl_rows], type=pa.uint64()),
        },
        schema=SOURCES_SCHEMA,
    )
    pq.write_table(excl_table, excl_path, compression="zstd")

    sampled_staging = str(tmp_path / "sampled_staging")
    sampled_out = str(tmp_path / "sampled_out")

    index_shards(train_shards, sampled_staging, task_index=0, num_tasks=2)
    index_shards(train_shards, sampled_staging, task_index=1, num_tasks=2)
    index_shards(train_shards, sampled_staging, task_index=0, num_tasks=2)

    excl_summary = prepare_exclusions(
        train_shards, sampled_staging, exclusion_sources_uri=str(excl_path)
    )
    assert excl_summary["total_excluded_records"] == len(excl_rows)

    plan = build_selection_plan(
        train_shards,
        sampled_staging,
        exclusion_sources_uri=str(excl_path),
        target_tokens=3_000,
        seed=1001,
    )
    assert plan["total_selected_tokens"] <= 3_000
    assert plan["total_excluded_records"] == len(excl_rows)

    export_shards(sampled_staging, sampled_out, task_index=0, num_tasks=2)
    export_shards(sampled_staging, sampled_out, task_index=1, num_tasks=2)
    export_shards(sampled_staging, sampled_out, task_index=0, num_tasks=2)

    sampled_manifest = finalize_sampled_export(sampled_staging, sampled_out)
    assert sampled_manifest["seed"] == 1001
    assert sampled_manifest["totals"]["excluded_records"] == len(excl_rows)

    # Run all 4 required checks.
    disjoint_report = verify_disjointness(
        sampled_out,
        str(excl_path),
        official_prefix=official_out,
    )
    assert disjoint_report["disjoint"] is True
    assert disjoint_report["overlap_count"] == 0
    assert disjoint_report["train_300b_internal_duplicates"] == 0
    assert disjoint_report["sampled_5b_internal_duplicates"] == 0
    assert disjoint_report["sampled_integrity"]["passed"] is True
    assert disjoint_report["official_integrity"]["passed"] is True
    assert disjoint_report["official_completeness"]["passed"] is True

    savanna_report = verify_savanna_comparison_both(
        official_out, sampled_out, samples_per_stratum=3
    )
    assert savanna_report["all_exact_match"] is True
    assert savanna_report["checked_records"] == 33
    assert any(
        c["has_stitch_marker"] and c["has_lowercase"]
        for c in savanna_report["datasets"]["official"]["comparisons"]
    )
    assert any(
        c["has_stitch_marker"] and c["has_lowercase"]
        for c in savanna_report["datasets"]["sampled"]["comparisons"]
    )


def test_verifier_detects_overlap_and_official_completeness_mismatch(tmp_path: Path):
    raw_dir = tmp_path / "hf_raw"
    valid_specs = [
        (
            0,
            "gtdb_v220_imgpr",
            0,
            "json/pretraining_or_both_phases/gtdb_v220_imgpr/data_gtdb_valid_chunk1.jsonl.gz",
            ["ACGTACGTACGT", "TGCATGCATGCA", "GGGGCCCCAAAA"],
        ),
    ]
    valid_shards = _make_synthetic_shards(raw_dir, valid_specs)
    out_dir = str(tmp_path / "out")
    export_official_valid(valid_shards, str(tmp_path / "stg"), out_dir)

    # verify_official_completeness passes on clean export.
    # Single-stratum completeness works even with 1 shard when called directly:
    # verify_official_completeness enforces 9 valid shards for the full dataset.
    with pytest.raises(ValueError, match="Expected 9 valid input shards"):
        verify_official_completeness(out_dir)

    # verify_disjointness fails if an overlapping (stratum, hf_shard, record_index) exists.
    overlapping_excl = tmp_path / "overlap_sources.parquet"
    pq.write_table(
        pa.table(
            {
                "source_id": pa.array([0], type=pa.uint64()),
                "stratum": pa.array(["gtdb_v220_imgpr"], type=pa.string()),
                "hf_shard": pa.array([valid_specs[0][3]], type=pa.string()),
                "record_index": pa.array([1], type=pa.uint64()),
            },
            schema=SOURCES_SCHEMA,
        ),
        overlapping_excl,
        compression="zstd",
    )
    with pytest.raises(ValueError, match="Disjointness violation"):
        verify_disjointness(out_dir, str(overlapping_excl))

    # Savanna comparison spot-check works on single stratum too.
    comp = verify_savanna_comparison(out_dir, samples_per_stratum=3)
    assert comp["all_exact_match"] is True
    assert comp["checked_records"] == 3


def test_resolve_task_parallelism_from_iris_env(monkeypatch):
    monkeypatch.delenv("IRIS_TASK_ID", raising=False)
    monkeypatch.setenv("IRIS_TASK_INDEX", "5")
    monkeypatch.setenv("IRIS_NUM_TASKS", "24")
    assert _resolve_task_parallelism(None, None) == (5, 24)
