"""Test post-export Parquet verification against real schemas and decontamination rules."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from og2_decontam.constants import CANDIDATE_OVERLAP_SCHEMA, DECONTAM_OUTPUT_SCHEMA
from og2_decontam.pipeline import verify_export_prefix


def test_verify_export_prefix_passes_clean_and_flags_violations(tmp_path: Path, monkeypatch) -> None:
    out_dir = tmp_path / "out"
    shard_dir = out_dir / "data" / "stratum=promoters"
    shard_dir.mkdir(parents=True)
    shard_path = shard_dir / "part-00000.parquet"
    cand_path = out_dir / "candidate_overlap.parquet"

    class _LocalStoragePath:
        def __init__(self, uri: str) -> None:
            self._path = Path(uri)

        def open(self, mode: str = "rb"):
            return self._path.open(mode)

        def read_text(self) -> str:
            return self._path.read_text()

    monkeypatch.setattr("og2_decontam.pipeline.StoragePath", _LocalStoragePath)

    out_table = pa.table(
        {
            "window_id": pa.array([0], type=pa.uint64()),
            "source_id": pa.array([7], type=pa.uint64()),
            "segment_idx": pa.array([0], type=pa.uint32()),
            "window_start": pa.array([0], type=pa.uint64()),
            "stratum": ["promoters"],
            "text": ["ACGTacgt" * 50],
            "bp": pa.array([400], type=pa.uint64()),
            "max_fident": pa.array([0.65], type=pa.float32()),
            "same_source_max_fident": pa.array([0.65], type=pa.float32()),
            "cross_source_max_fident": pa.array([0.0], type=pa.float32()),
            "longest_hit_bp_70": pa.array([0], type=pa.uint64()),
            "longest_hit_bp_80": pa.array([0], type=pa.uint64()),
            "longest_hit_bp_90": pa.array([0], type=pa.uint64()),
            "covered_bp_70": pa.array([0], type=pa.uint64()),
            "covered_bp_80": pa.array([0], type=pa.uint64()),
            "covered_bp_90": pa.array([0], type=pa.uint64()),
            "best_train_stratum": pa.array(["promoters"], type=pa.string()),
            "homology_tier": ["novel"],
        },
        schema=DECONTAM_OUTPUT_SCHEMA,
    )
    pq.write_table(out_table, shard_path, compression="zstd")

    cand_table = pa.table(
        {
            "source_id": pa.array([7, 8], type=pa.uint64()),
            "segment_idx": pa.array([0, 0], type=pa.uint32()),
            "window_start": pa.array([0, 0], type=pa.uint64()),
            "stratum": ["promoters", "promoters"],
            "bp": pa.array([400, 400], type=pa.uint64()),
            "max_fident": pa.array([0.65, 0.95], type=pa.float32()),
            "same_source_max_fident": pa.array([0.65, 0.95], type=pa.float32()),
            "cross_source_max_fident": pa.array([0.0, 0.0], type=pa.float32()),
            "longest_hit_bp_70": pa.array([0, 300], type=pa.uint64()),
            "longest_hit_bp_80": pa.array([0, 300], type=pa.uint64()),
            "longest_hit_bp_90": pa.array([0, 300], type=pa.uint64()),
            "longest_hit_bp_95": pa.array([0, 300], type=pa.uint64()),
            "covered_bp_70": pa.array([0, 300], type=pa.uint64()),
            "covered_bp_80": pa.array([0, 300], type=pa.uint64()),
            "covered_bp_90": pa.array([0, 300], type=pa.uint64()),
            "covered_bp_95": pa.array([0, 300], type=pa.uint64()),
            "best_train_stratum": pa.array(["promoters", "promoters"], type=pa.string()),
            "homology_tier": ["novel", "homologous"],
            "kept": [True, False],
        },
        schema=CANDIDATE_OVERLAP_SCHEMA,
    )
    pq.write_table(cand_table, cand_path, compression="zstd")

    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "output_shards": [{"stratum": "promoters", "uri": str(shard_path)}],
                "totals": {
                    "exported_windows": 1,
                    "exported_bp": 400,
                    "candidate_windows_scanned": 2,
                },
            }
        )
    )
    (out_dir / "overlap_summary.json").write_text(
        json.dumps(
            {
                "sampled_5b": {
                    "by_stratum": {
                        "promoters": {
                            "exported_novel_windows": 1,
                            "exported_homologous_windows": 0,
                        }
                    },
                    "totals": {
                        "exported_windows": 1,
                        "exported_bp": 400,
                        "exported_novel_windows": 1,
                        "exported_homologous_windows": 0,
                        "candidate_windows": 2,
                    },
                }
            }
        )
    )

    clean_report = verify_export_prefix(str(out_dir))
    assert clean_report["all_passed"] is True
    assert clean_report["summary_tier_mismatches"] == 0

    # Exact float32(0.700) window tagged 'homologous' must pass verify_export_prefix.
    boundary_table = out_table.set_column(
        out_table.schema.get_field_index("max_fident"),
        out_table.schema.field(out_table.schema.get_field_index("max_fident")),
        pa.array([0.700], type=pa.float32()),
    ).set_column(
        out_table.schema.get_field_index("homology_tier"),
        out_table.schema.field(out_table.schema.get_field_index("homology_tier")),
        pa.array(["homologous"]),
    )
    pq.write_table(boundary_table, shard_path, compression="zstd")
    (out_dir / "overlap_summary.json").write_text(
        json.dumps(
            {
                "sampled_5b": {
                    "by_stratum": {
                        "promoters": {
                            "exported_novel_windows": 0,
                            "exported_homologous_windows": 1,
                        }
                    },
                    "totals": {
                        "exported_windows": 1,
                        "exported_bp": 400,
                        "exported_novel_windows": 0,
                        "exported_homologous_windows": 1,
                        "candidate_windows": 2,
                    },
                }
            }
        )
    )
    boundary_report = verify_export_prefix(str(out_dir))
    assert boundary_report["all_passed"] is True
    assert boundary_report["homology_tier_violations"] == 0
    assert boundary_report["summary_tier_mismatches"] == 0

    # Introduce a decontamination violation ('@' and >=250 bp hit at >=90% id) and verify failure.
    text_idx = out_table.schema.get_field_index("text")
    long_idx = out_table.schema.get_field_index("longest_hit_bp_90")
    bad_table = out_table.set_column(
        text_idx, out_table.schema.field(text_idx), pa.array(["A" * 200 + "@" + "A" * 199])
    ).set_column(
        long_idx,
        out_table.schema.field(long_idx),
        pa.array([250], type=pa.uint64()),
    )
    pq.write_table(bad_table, shard_path, compression="zstd")
    bad_report = verify_export_prefix(str(out_dir))
    assert bad_report["all_passed"] is False
    assert bad_report["at_delimiter_violations"] == 1
    assert bad_report["middle_rule_violations"] == 1
    assert bad_report["summary_tier_mismatches"] > 0
