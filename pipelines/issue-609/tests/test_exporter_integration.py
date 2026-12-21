"""End-to-end local integration test for indexing, planning, exporting, and verification."""

import gzip
import json
from pathlib import Path

import pyarrow.parquet as pq

from opengenome2_export.cli import _resolve_task_parallelism
from opengenome2_export.exporter import (
    DATA_SCHEMA,
    SOURCES_SCHEMA,
    build_selection_plan,
    export_shards,
    finalize_export,
    index_shards,
    verify_savanna_comparison,
)
from opengenome2_export.strata import OPENGENOME2_REVISION, InputShard


def _write_jsonl_gz(path: Path, texts: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for t in texts:
            fh.write(json.dumps({"text": t}) + "\n")


def test_end_to_end_export_roundtrip_and_idempotency(tmp_path: Path):
    raw_dir = tmp_path / "hf_raw"
    staging_prefix = str(tmp_path / "staging")
    output_prefix = str(tmp_path / "output")

    # Build synthetic .jsonl.gz shards across two Phase 1 strata with mixed case and '@' stitches.
    gtdb_0 = [f"ACGT{'A' * (40 + i)}" for i in range(40)]
    gtdb_1 = [f"TGCA{'g' * (40 + i)}" for i in range(40)]
    windows_0 = [f"ACGTacgt@{'C' * (60 + i)}@{('t' * 20)}" for i in range(60)]

    shard_specs = [
        (
            0,
            "gtdb_v220_imgpr",
            0,
            "json/pretraining_or_both_phases/gtdb_v220_imgpr/train_chunk1.jsonl.gz",
            gtdb_0,
        ),
        (
            1,
            "gtdb_v220_imgpr",
            1,
            "json/pretraining_or_both_phases/gtdb_v220_imgpr/train_chunk2.jsonl.gz",
            gtdb_1,
        ),
        (
            2,
            "eukaryotic_genic_windows",
            0,
            "json/pretraining_or_both_phases/eukaryotic_genic_windows/train_chunk1.jsonl.gz",
            windows_0,
        ),
    ]

    shards: list[InputShard] = []
    for g_idx, sid, s_idx, rel_path, texts in shard_specs:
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

    # Index across 2 simulated parallel workers, then re-run task 0 to confirm idempotency.
    index_shards(shards, staging_prefix, task_index=0, num_tasks=2)
    index_shards(shards, staging_prefix, task_index=1, num_tasks=2)
    index_shards(shards, staging_prefix, task_index=0, num_tasks=2)

    target_tokens = 3_500
    plan = build_selection_plan(shards, staging_prefix, target_tokens=target_tokens, seed=42)
    assert plan["total_selected_records"] > 0

    export_shards(staging_prefix, output_prefix, task_index=0, num_tasks=2)
    export_shards(staging_prefix, output_prefix, task_index=1, num_tasks=2)
    # Re-run export task 0 to confirm idempotent skip without duplication.
    export_shards(staging_prefix, output_prefix, task_index=0, num_tasks=2)

    manifest = finalize_export(staging_prefix, output_prefix)
    assert manifest["revision"] == OPENGENOME2_REVISION
    assert manifest["seed"] == 42

    # Check data shard schemas, Zstd compression, and case/stitch preservation.
    exported_ids: list[int] = []
    exported_records: dict[int, tuple[str, int]] = {}
    for shard_entry in manifest["output_shards"]:
        part_path = Path(shard_entry["uri"])
        pf = pq.ParquetFile(part_path)
        assert pf.schema_arrow == DATA_SCHEMA
        assert str(pf.metadata.row_group(0).column(0).compression).upper() == "ZSTD"
        tbl = pf.read()
        for row in tbl.to_pylist():
            sid = int(row["source_id"])
            exported_ids.append(sid)
            exported_records[sid] = (row["text"], int(row["bp"]))

    # Verify contiguous unique source_ids and 1-to-1 sources.parquet mapping.
    assert sorted(exported_ids) == list(range(len(exported_ids)))
    assert len(exported_ids) == manifest["totals"]["records"]

    sources_pf = pq.ParquetFile(Path(output_prefix) / "sources.parquet")
    assert sources_pf.schema_arrow == SOURCES_SCHEMA
    sources_rows = sources_pf.read().to_pylist()
    assert len(sources_rows) == len(exported_ids)

    raw_by_path = {rel: texts for _, _, _, rel, texts in shard_specs}
    for srow in sources_rows:
        sid = int(srow["source_id"])
        rec_idx = int(srow["record_index"])
        expected_text = raw_by_path[srow["hf_shard"]][rec_idx]
        actual_text, actual_bp = exported_records[sid]
        assert actual_text == expected_text
        assert actual_bp == len(expected_text.encode("utf-8"))

    # Confirm Savanna comparison passes across every exported stratum.
    comparison = verify_savanna_comparison(output_prefix, samples_per_stratum=2)
    assert comparison["all_exact_match"] is True
    assert comparison["checked_records"] == 4
    assert any(c["has_stitch_marker"] and c["has_lowercase"] for c in comparison["comparisons"])


def test_resolve_task_parallelism_from_iris_task_id(monkeypatch):
    monkeypatch.setenv("IRIS_TASK_ID", "/exedev/og2-index/17:2")
    monkeypatch.setenv("IRIS_NUM_TASKS", "48")
    monkeypatch.delenv("IRIS_TASK_INDEX", raising=False)
    assert _resolve_task_parallelism(None, None) == (17, 48)
