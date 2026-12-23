"""Unit and end-to-end tests for phase1-300b-8k-v1 packing, global shuffle, and verification."""

import itertools
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from phase1_pack.packing import (
    WINDOW_SIZE,
    StreamPacker,
    build_global_permutation,
    empty_histogram,
    plan_shard_ranges,
)
from phase1_pack.pipeline import aggregate_verify, finalize_manifest, pack_stratum, verify_stratum


def _write_fake_input_dataset(root: Path, strata_records: dict[str, list[list[str]]]) -> dict:
    """Write a local mirror matching the PR #610 phase1-300b-v1 schema and manifest."""
    strata_meta = []
    output_shards = []
    cur_source_id = 0
    total_records = 0
    total_bp = 0
    total_tokens = 0
    total_bytes = 0

    for sid, shard_recs_list in strata_records.items():
        s_records = 0
        s_bp = 0
        s_tokens = 0
        s_bytes = 0
        for idx, recs in enumerate(shard_recs_list):
            rel_path = f"data/stratum={sid}/part-{idx:05d}.parquet"
            full_path = root / rel_path
            full_path.parent.mkdir(parents=True, exist_ok=True)
            bps = [len(r) for r in recs]
            sids = list(range(cur_source_id, cur_source_id + len(recs)))
            table = pa.table(
                {
                    "source_id": pa.array(sids, type=pa.uint64()),
                    "text": pa.array(recs, type=pa.string()),
                    "bp": pa.array(bps, type=pa.uint64()),
                }
            )
            pq.write_table(table, full_path, compression="zstd")
            sz = full_path.stat().st_size
            bp_sum = sum(bps)
            tok_sum = bp_sum + len(recs)
            output_shards.append(
                {
                    "stratum": sid,
                    "path": rel_path,
                    "uri": str(full_path),
                    "records": len(recs),
                    "bp": bp_sum,
                    "tokens": tok_sum,
                    "source_id_start": cur_source_id,
                    "source_id_end": cur_source_id + len(recs),
                    "file_size_bytes": sz,
                }
            )
            cur_source_id += len(recs)
            s_records += len(recs)
            s_bp += bp_sum
            s_tokens += tok_sum
            s_bytes += sz

        strata_meta.append(
            {
                "stratum": sid,
                "display_name": sid,
                "published_weight_pct": 50.0,
                "records": s_records,
                "actual_bp": s_bp,
                "actual_tokens": s_tokens,
                "output_shards": len(shard_recs_list),
                "parquet_bytes": s_bytes,
            }
        )
        total_records += s_records
        total_bp += s_bp
        total_tokens += s_tokens
        total_bytes += s_bytes

    manifest = {
        "dataset": "synthetic/test",
        "revision": "deadbeef",
        "output_prefix": str(root),
        "totals": {
            "records": total_records,
            "actual_bp": total_bp,
            "actual_tokens": total_tokens,
            "output_shards": len(output_shards),
            "parquet_bytes": total_bytes,
        },
        "strata": strata_meta,
        "output_shards": output_shards,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def test_stream_packer_rejects_embedded_newline_and_invalid_chars() -> None:
    packer = StreamPacker(window_size=16)
    with pytest.raises(ValueError, match="embedded newline"):
        packer.feed(["ACGT\nTGCA"], input_hist=empty_histogram())
    with pytest.raises(ValueError, match="invalid input byte"):
        packer.feed(["ACGTZ"], input_hist=empty_histogram())


def test_global_permutation_is_exact_bijection_and_deterministic() -> None:
    perm_a = build_global_permutation(500, seed=42, stratum="organelle")
    perm_b = build_global_permutation(500, seed=42, stratum="organelle")
    perm_c = build_global_permutation(500, seed=42, stratum="promoters")
    assert np.array_equal(perm_a, perm_b)
    assert not np.array_equal(perm_a, perm_c)
    assert np.array_equal(np.sort(perm_a), np.arange(500, dtype=np.uint32))


def test_end_to_end_pack_finalize_verify_conservation_and_global_shuffle(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    in_dir = tmp_path / "input"
    out_dir = tmp_path / "output"
    stage_dir = tmp_path / "stage"

    # Build length-ordered, composition-skewed input shards (shard 0 all uppercase GC,
    # shard 1 all lowercase AT with '@' stitch markers and rare IUPAC 'R'/'y').
    shard0_recs = [
        "".join(rng.choice(list("GC"), size=int(rng.integers(50, 200)))) for _ in range(900)
    ]
    shard1_recs = [
        "".join(rng.choice(list("at"), size=int(rng.integers(1500, 3000)))) + "@RyN"
        for _ in range(60)
    ]
    # Stratum 2: small single-shard with short records and rare IUPAC + inosine 'I'/'i'.
    small_recs = ["acgt@" * 400 + "BDHIKMRSVWXYi" for _ in range(15)]

    _write_fake_input_dataset(
        in_dir,
        {
            "skewed": [shard0_recs, shard1_recs],
            "tiny": [small_recs],
        },
    )

    s1 = pack_stratum(
        input_prefix=str(in_dir),
        output_prefix=str(out_dir),
        staging_prefix=str(stage_dir),
        stratum="skewed",
        seed=42,
        target_shard_windows=10,
        min_multi_shard_windows=15,
        row_group_windows=4,
        require_pinned=False,
    )
    s2 = pack_stratum(
        input_prefix=str(in_dir),
        output_prefix=str(out_dir),
        staging_prefix=str(stage_dir),
        stratum="tiny",
        seed=42,
        target_shard_windows=10,
        min_multi_shard_windows=15,
        row_group_windows=4,
        require_pinned=False,
    )
    assert s1["output_shards_count"] >= 3
    assert s2["output_shards_count"] == 1

    manifest = finalize_manifest(
        input_prefix=str(in_dir),
        output_prefix=str(out_dir),
        staging_prefix=str(stage_dir),
        seed=42,
        require_pinned=False,
    )
    assert manifest["window_size"] == WINDOW_SIZE
    assert manifest["delimiter"] == "\n"
    assert manifest["shuffle_seed"] == 42

    for sid in ("skewed", "tiny"):
        rep = verify_stratum(
            input_prefix=str(in_dir),
            output_prefix=str(out_dir),
            staging_prefix=str(stage_dir),
            stratum=sid,
            recheck_input=True,
            require_pinned=False,
        )
        assert rep["all_passed"] is True

    agg = aggregate_verify(
        input_prefix=str(in_dir),
        output_prefix=str(out_dir),
        staging_prefix=str(stage_dir),
        require_pinned=False,
    )
    assert agg["all_passed"] is True
    assert agg["input_manifest_unmodified"] is True
    tiny_meta = next(s for s in manifest["strata"] if s["stratum"] == "tiny")
    assert tiny_meta["iupac_other_input"] == 15 * len("BDHIKMRSVWXYi")
    assert (
        tiny_meta["iupac_other_exported"] + tiny_meta["iupac_other_remainder"]
        == tiny_meta["iupac_other_input"]
    )

    # Global shuffle removes composition skew across output shards: every shard of
    # 'skewed' must contain substantial both lowercase (from input shard 1) and GC
    # (from input shard 0).
    skewed_shards = [e for e in manifest["output_shards"] if e["stratum"] == "skewed"]
    for sh in skewed_shards:
        n_tok = sh["tokens"]
        lc_rate = sh["lowercase_count"] / n_tok
        assert 0.10 < lc_rate < 0.90, f"shard {sh['path']} stayed skewed: lc_rate={lc_rate}"

    # Verify exact lossless byte stream reconstruction via inverse permutation.
    expected_stream = "\n".join(shard0_recs + shard1_recs) + "\n"
    expected_windows = [
        expected_stream[i * WINDOW_SIZE : (i + 1) * WINDOW_SIZE]
        for i in range(len(expected_stream) // WINDOW_SIZE)
    ]
    perm = build_global_permutation(len(expected_windows), seed=42, stratum="skewed")
    reconstructed: list[str] = [""] * len(expected_windows)
    for sh in skewed_shards:
        tbl = pq.ParquetFile(out_dir / sh["path"]).read(columns=["window_id", "text"])
        for wid, text in zip(
            tbl.column("window_id").to_pylist(),
            tbl.column("text").to_pylist(),
            strict=True,
        ):
            assert len(text) == WINDOW_SIZE
            reconstructed[wid] = text
    for pack_idx, expected_text in enumerate(expected_windows):
        assert reconstructed[int(perm[pack_idx])] == expected_text


def test_plan_shard_ranges_covers_exact_range() -> None:
    sz, ranges = plan_shard_ranges(100_005, target_shard_windows=50_000, min_multi_shard_windows=10)
    assert ranges[0][0] == 0
    assert ranges[-1][1] == 100_005
    for a, b in itertools.pairwise(ranges):
        assert a[1] == b[0]
    assert all((e - s) <= sz for s, e in ranges)
