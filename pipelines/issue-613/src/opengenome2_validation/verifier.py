"""Verification checks for schema, contiguity, completeness, disjointness, and Savanna parity."""

import logging
import tempfile
from array import array
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from levanter.data.sharded_datasource import UrlDataSource
from rigging.filesystem.storage_path import StoragePath

from opengenome2_validation.exporter import (
    DATA_SCHEMA,
    SOURCES_SCHEMA,
    join_uri,
    open_shard_records,
    read_json,
    with_retry,
)
from opengenome2_validation.strata import InputShard
from opengenome2_validation.tokenizer import (
    SAVANNA_EOD_ID,
    SAVANNA_TOKENIZER_COMMIT,
    SAVANNA_TOKENIZER_URL,
    count_reference_tokens,
    encode_savanna_bytes,
)

logger = logging.getLogger(__name__)


def _check_part_integrity(part_uri: str) -> tuple[int, int, np.ndarray]:
    sp = StoragePath(part_uri)
    with sp.open("rb") as fh:
        pf = pq.ParquetFile(fh)
        if pf.schema_arrow != DATA_SCHEMA:
            raise ValueError(f"Schema mismatch in {part_uri}: {pf.schema_arrow} != {DATA_SCHEMA}")
        rows = 0
        sum_bp = 0
        sid_chunks: list[np.ndarray] = []
        for rg_idx in range(pf.metadata.num_row_groups):
            rg_meta = pf.metadata.row_group(rg_idx)
            for col_idx in range(rg_meta.num_columns):
                codec = rg_meta.column(col_idx).compression
                if str(codec).upper() != "ZSTD":
                    raise ValueError(f"Expected ZSTD compression in {part_uri}, got {codec}")

            tbl = pf.read_row_group(rg_idx, columns=["source_id", "text", "bp"])
            sid_col = tbl.column("source_id")
            text_col = tbl.column("text")
            bp_col = tbl.column("bp")

            char_lens = pc.cast(pc.utf8_length(text_col), pa.uint64())
            byte_lens = pc.cast(pc.binary_length(pc.cast(text_col, pa.binary())), pa.uint64())

            if not bool(pc.all(pc.greater(char_lens, 0)).as_py()):
                raise ValueError(f"Empty text record found in {part_uri} row group {rg_idx}")
            if not bool(pc.all(pc.equal(char_lens, bp_col)).as_py()):
                raise ValueError(f"bp != len(text) found in {part_uri} row group {rg_idx}")
            if not bool(pc.all(pc.equal(byte_lens, bp_col)).as_py()):
                raise ValueError(
                    f"bp != len(text.encode('utf-8')) found in {part_uri} row group {rg_idx}"
                )

            rows += tbl.num_rows
            sum_bp += int(pc.sum(bp_col).as_py() or 0)
            sid_chunks.append(sid_col.to_numpy(zero_copy_only=False).astype(np.uint64, copy=False))

        source_ids = np.concatenate(sid_chunks) if sid_chunks else np.empty(0, dtype=np.uint64)
        return rows, sum_bp, source_ids


def _list_data_parquet_relpaths(output_prefix: str) -> set[str]:
    clean_prefix = output_prefix.rstrip("/")
    data_root = StoragePath(join_uri(clean_prefix, "data"))
    found: set[str] = set()
    for dir_sp, _, filenames in data_root.walk():
        for name in filenames:
            if not name.endswith(".parquet"):
                continue
            full = str(dir_sp / name)
            prefix_with_slash = clean_prefix + "/"
            if full.startswith(prefix_with_slash):
                found.add(full[len(prefix_with_slash) :])
            else:
                found.add(f"data/{(dir_sp / name).relative_to(data_root)}")
    return found


def verify_schema_and_contiguity(output_prefix: str) -> dict[str, Any]:
    """Check 1: Verify schema, ZSTD, non-empty text, ``bp == len(text)``, and ``source_id`` contiguity."""
    manifest = read_json(join_uri(output_prefix, "manifest.json"))
    output_shards = manifest["output_shards"]
    expected_relpaths = {str(entry["path"]) for entry in output_shards}
    actual_relpaths = _list_data_parquet_relpaths(output_prefix)
    if actual_relpaths != expected_relpaths:
        missing = sorted(expected_relpaths - actual_relpaths)
        extra = sorted(actual_relpaths - expected_relpaths)
        raise ValueError(
            f"Data Parquet file set mismatch under {output_prefix}: missing={missing[:5]}, extra={extra[:5]}"
        )

    results: list[tuple[dict[str, Any], tuple[int, int, np.ndarray]]] = []
    with ThreadPoolExecutor(max_workers=min(16, max(1, len(output_shards)))) as pool:
        futs = [
            (entry, pool.submit(_check_part_integrity, str(entry["uri"])))
            for entry in output_shards
        ]
        for entry, fut in futs:
            results.append((entry, fut.result()))

    total_rows = 0
    total_bp = 0
    all_sid_chunks: list[np.ndarray] = []
    for entry, (rows, sum_bp, sids) in results:
        if rows != int(entry["records"]) or sum_bp != int(entry["bp"]):
            raise ValueError(
                f"Manifest mismatch for {entry['path']}: actual=({rows}, {sum_bp}), "
                f"manifest=({entry['records']}, {entry['bp']})"
            )
        expected_start = int(entry["source_id_start"])
        expected_end = int(entry["source_id_end"])
        if expected_end - expected_start != rows:
            raise ValueError(
                f"Invalid source_id range in manifest for {entry['path']}: {expected_start}..{expected_end} vs {rows}"
            )
        if rows > 0 and not np.array_equal(
            sids, np.arange(expected_start, expected_end, dtype=np.uint64)
        ):
            raise ValueError(f"Non-contiguous source_ids inside {entry['path']}")
        total_rows += rows
        total_bp += sum_bp
        all_sid_chunks.append(sids)

    expected_total_records = int(manifest["totals"]["records"])
    expected_total_bp = int(manifest["totals"]["actual_bp"])
    if total_rows != expected_total_records or total_bp != expected_total_bp:
        raise ValueError(
            f"Totals mismatch for {output_prefix}: actual=({total_rows}, {total_bp}), "
            f"manifest=({expected_total_records}, {expected_total_bp})"
        )

    all_data_sids = (
        np.concatenate(all_sid_chunks) if all_sid_chunks else np.empty(0, dtype=np.uint64)
    )
    all_data_sids.sort()
    expected_range = np.arange(expected_total_records, dtype=np.uint64)
    if not np.array_equal(all_data_sids, expected_range):
        raise ValueError(
            f"Data source_ids in {output_prefix} are not contiguous 0..{expected_total_records - 1}"
        )

    # Verify sources.parquet schema, compression, contiguity, and per-stratum counts.
    sources_uri = str(manifest["sources_parquet"]["uri"])
    sources_sids_chunks: list[np.ndarray] = []
    stratum_counts_sources: dict[str, int] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        local_sources = Path(tmpdir) / "sources.parquet"
        StoragePath(sources_uri).download_to(str(local_sources))
        pf = pq.ParquetFile(local_sources)
        if pf.schema_arrow != SOURCES_SCHEMA:
            raise ValueError(
                f"sources.parquet schema mismatch in {sources_uri}: {pf.schema_arrow} != {SOURCES_SCHEMA}"
            )
        for rg_idx in range(pf.metadata.num_row_groups):
            rg_meta = pf.metadata.row_group(rg_idx)
            for col_idx in range(rg_meta.num_columns):
                codec = rg_meta.column(col_idx).compression
                if str(codec).upper() != "ZSTD":
                    raise ValueError(f"Expected ZSTD compression in {sources_uri}, got {codec}")
            tbl = pf.read_row_group(rg_idx, columns=["source_id", "stratum"])
            sources_sids_chunks.append(
                tbl.column("source_id").to_numpy(zero_copy_only=False).astype(np.uint64, copy=False)
            )
            counts = pc.value_counts(tbl.column("stratum")).to_pylist()
            for item in counts:
                stratum_counts_sources[str(item["values"])] = stratum_counts_sources.get(
                    str(item["values"]), 0
                ) + int(item["counts"])

    all_sources_sids = (
        np.concatenate(sources_sids_chunks) if sources_sids_chunks else np.empty(0, dtype=np.uint64)
    )
    all_sources_sids.sort()
    if not np.array_equal(all_sources_sids, expected_range):
        raise ValueError(
            f"sources.parquet source_ids in {output_prefix} are not contiguous 0..{expected_total_records - 1}"
        )

    expected_stratum_counts = {str(s["stratum"]): int(s["records"]) for s in manifest["strata"]}
    if stratum_counts_sources != expected_stratum_counts:
        raise ValueError(
            f"Stratum record counts mismatch between sources.parquet and manifest in {output_prefix}: "
            f"{stratum_counts_sources} != {expected_stratum_counts}"
        )

    logger.info(
        "Check 1 passed for %s: %d shards, %d records, %d bp, contiguous source_id 0..%d",
        output_prefix,
        len(output_shards),
        total_rows,
        total_bp,
        expected_total_records - 1,
    )
    return {
        "output_prefix": output_prefix.rstrip("/"),
        "passed": True,
        "output_shards": len(output_shards),
        "records": total_rows,
        "actual_bp": total_bp,
        "actual_tokens": total_bp + total_rows,
        "contiguous_source_ids": True,
        "zstd_verified": True,
        "non_empty_text_verified": True,
        "bp_equals_text_len_verified": True,
    }


def verify_official_completeness(output_prefix: str) -> dict[str, Any]:
    """Check 2: Independently verify Output 1 matches 100% of all 9 ``*_valid_chunk1.jsonl.gz`` shards."""
    manifest = read_json(join_uri(output_prefix, "manifest.json"))
    input_files = manifest["input_files"]
    if len(input_files) != 9:
        raise ValueError(f"Expected 9 valid input shards, found {len(input_files)}")

    source_counts: dict[str, tuple[int, int, int]] = {}

    def _scan_input(entry: dict[str, Any]) -> tuple[str, int, int, int]:
        shard = InputShard(
            global_shard_index=int(entry["global_shard_index"]),
            stratum_id=str(entry["stratum"]),
            stratum_shard_index=int(entry["stratum_shard_index"]),
            path=str(entry["path"]),
            url=str(entry["url"]),
            size_bytes=int(entry["size_bytes"]),
            oid=str(entry["oid"]),
            lfs_sha256=entry.get("lfs_sha256"),
        )
        n_rec = 0
        sum_bp = 0
        with open_shard_records(shard) as records:
            for rec in records:
                bp, _ = count_reference_tokens(str(rec["text"]))
                n_rec += 1
                sum_bp += bp
        return shard.path, n_rec, sum_bp, sum_bp + n_rec

    for entry in input_files:
        path, n_rec, sum_bp, sum_tok = with_retry(
            f"scan_valid({entry['path']})", partial(_scan_input, entry)
        )
        source_counts[path] = (n_rec, sum_bp, sum_tok)
        if (
            n_rec != int(entry["num_records"])
            or sum_bp != int(entry["bp"])
            or sum_tok != int(entry["tokens"])
        ):
            raise ValueError(
                f"Source count mismatch for {path}: scanned=({n_rec}, {sum_bp}, {sum_tok}), "
                f"manifest=({entry['num_records']}, {entry['bp']}, {entry['tokens']})"
            )

    # Confirm sources.parquet covers every record_index 0..n_rec-1 per shard with zero gaps.
    rec_indices_by_shard: dict[str, list[np.ndarray]] = {p: [] for p in source_counts}
    with tempfile.TemporaryDirectory() as tmpdir:
        local_sources = Path(tmpdir) / "sources.parquet"
        StoragePath(manifest["sources_parquet"]["uri"]).download_to(str(local_sources))
        pf = pq.ParquetFile(local_sources)
        for rg_idx in range(pf.metadata.num_row_groups):
            tbl = pf.read_row_group(rg_idx, columns=["hf_shard", "record_index"])
            shard_col = tbl.column("hf_shard").to_pylist()
            rec_np = tbl.column("record_index").to_numpy(zero_copy_only=False).astype(np.uint64)
            # Group slice indices within row group by shard name.
            unique_shards = set(shard_col)
            for s_path in unique_shards:
                if s_path not in rec_indices_by_shard:
                    raise ValueError(f"Unexpected hf_shard {s_path!r} in official sources.parquet")
                if len(unique_shards) == 1:
                    rec_indices_by_shard[s_path].append(rec_np)
                else:
                    mask = np.array([x == s_path for x in shard_col], dtype=bool)
                    rec_indices_by_shard[s_path].append(rec_np[mask])

    per_stratum: list[dict[str, Any]] = []
    for entry in input_files:
        path = str(entry["path"])
        n_rec, sum_bp, sum_tok = source_counts[path]
        arr = (
            np.sort(np.concatenate(rec_indices_by_shard[path]))
            if rec_indices_by_shard[path]
            else np.empty(0, dtype=np.uint64)
        )
        if not np.array_equal(arr, np.arange(n_rec, dtype=np.uint64)):
            raise ValueError(
                f"Official completeness failed for {path}: sources.parquet record_indices != 0..{n_rec - 1}"
            )
        per_stratum.append(
            {
                "stratum": entry["stratum"],
                "hf_shard": path,
                "source_records": n_rec,
                "exported_records": n_rec,
                "source_bp": sum_bp,
                "exported_bp": sum_bp,
                "source_tokens": sum_tok,
                "exported_tokens": sum_tok,
                "exact_match": True,
            }
        )

    tot_rec = sum(c[0] for c in source_counts.values())
    tot_bp = sum(c[1] for c in source_counts.values())
    tot_tok = sum(c[2] for c in source_counts.values())
    if (
        tot_rec != int(manifest["totals"]["records"])
        or tot_bp != int(manifest["totals"]["actual_bp"])
        or tot_tok != int(manifest["totals"]["actual_tokens"])
    ):
        raise ValueError("Official total mismatch against source valid shards")

    logger.info(
        "Check 2 passed for %s: 9 valid shards, %d records, %d bp, %d tokens (100%% complete)",
        output_prefix,
        tot_rec,
        tot_bp,
        tot_tok,
    )
    return {
        "output_prefix": output_prefix.rstrip("/"),
        "passed": True,
        "shards_checked": len(input_files),
        "records": tot_rec,
        "actual_bp": tot_bp,
        "actual_tokens": tot_tok,
        "per_stratum": per_stratum,
    }


def _load_sorted_keys_by_shard(
    sources_uri: str,
) -> tuple[int, dict[tuple[str, str], np.ndarray], dict[str, int], dict[str, int]]:
    """Stream ``sources.parquet`` and return sorted ``record_index`` arrays per ``(stratum, hf_shard)``."""
    buckets: dict[tuple[str, str], array] = {}
    total_rows = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        local_sources = Path(tmpdir) / "sources.parquet"
        StoragePath(sources_uri).download_to(str(local_sources))
        pf = pq.ParquetFile(local_sources)
        for rg_idx in range(pf.metadata.num_row_groups):
            rg = pf.read_row_group(rg_idx, columns=["stratum", "hf_shard", "record_index"])
            strata_col = rg.column("stratum").to_pylist()
            shard_col = rg.column("hf_shard").to_pylist()
            rec_col = rg.column("record_index").to_pylist()
            for stratum_val, hf_shard, rec_idx in zip(strata_col, shard_col, rec_col, strict=True):
                key = (str(stratum_val), str(hf_shard))
                buf = buckets.get(key)
                if buf is None:
                    buf = array("Q")
                    buckets[key] = buf
                buf.append(int(rec_idx))
                total_rows += 1

    sorted_by_shard: dict[tuple[str, str], np.ndarray] = {}
    dups_by_stratum: dict[str, int] = {}
    records_by_stratum: dict[str, int] = {}

    for (stratum_val, hf_shard), buf in buckets.items():
        arr = np.frombuffer(buf, dtype="<u8").copy()
        arr.sort()
        dups = int(np.sum(arr[1:] == arr[:-1])) if arr.size > 1 else 0
        sorted_by_shard[(stratum_val, hf_shard)] = arr
        dups_by_stratum[stratum_val] = dups_by_stratum.get(stratum_val, 0) + dups
        records_by_stratum[stratum_val] = records_by_stratum.get(stratum_val, 0) + int(arr.size)

    return total_rows, sorted_by_shard, dups_by_stratum, records_by_stratum


def verify_disjointness(
    sampled_prefix: str,
    exclusion_sources_uri: str,
    *,
    official_prefix: str | None = None,
) -> dict[str, Any]:
    """Check 3: Verify zero ``(stratum, hf_shard, record_index)`` overlap and zero duplicates."""
    sampled_sources_uri = join_uri(sampled_prefix, "sources.parquet")

    train_rows, train_by_shard, train_dups_by_stratum, train_recs_by_stratum = (
        _load_sorted_keys_by_shard(exclusion_sources_uri)
    )
    sampled_rows, sampled_by_shard, sampled_dups_by_stratum, sampled_recs_by_stratum = (
        _load_sorted_keys_by_shard(sampled_sources_uri)
    )

    train_internal_dups = sum(train_dups_by_stratum.values())
    sampled_internal_dups = sum(sampled_dups_by_stratum.values())
    if train_internal_dups != 0:
        raise ValueError(
            f"Found {train_internal_dups} internal duplicates in {exclusion_sources_uri}"
        )
    if sampled_internal_dups != 0:
        raise ValueError(
            f"Found {sampled_internal_dups} internal duplicates in {sampled_sources_uri}"
        )

    overlap_by_stratum: dict[str, int] = {}
    total_overlap = 0
    for (stratum_val, hf_shard), sampled_arr in sampled_by_shard.items():
        train_arr = train_by_shard.get((stratum_val, hf_shard))
        if train_arr is None or train_arr.size == 0 or sampled_arr.size == 0:
            overlap_by_stratum.setdefault(stratum_val, 0)
            continue
        inter = np.intersect1d(train_arr, sampled_arr, assume_unique=True)
        n_inter = int(inter.size)
        overlap_by_stratum[stratum_val] = overlap_by_stratum.get(stratum_val, 0) + n_inter
        total_overlap += n_inter

    if total_overlap != 0:
        raise ValueError(
            f"Disjointness violation: found {total_overlap} overlapping records between "
            f"{sampled_sources_uri} and {exclusion_sources_uri}"
        )

    all_strata = sorted(set(train_recs_by_stratum) | set(sampled_recs_by_stratum))
    per_stratum: list[dict[str, Any]] = []
    for stratum_val in all_strata:
        per_stratum.append(
            {
                "stratum": stratum_val,
                "train_300b_records": train_recs_by_stratum.get(stratum_val, 0),
                "train_300b_internal_duplicates": train_dups_by_stratum.get(stratum_val, 0),
                "sampled_5b_records": sampled_recs_by_stratum.get(stratum_val, 0),
                "sampled_5b_internal_duplicates": sampled_dups_by_stratum.get(stratum_val, 0),
                "overlap_count": overlap_by_stratum.get(stratum_val, 0),
            }
        )

    report: dict[str, Any] = {
        "train_300b_sources_uri": exclusion_sources_uri,
        "train_300b_records": train_rows,
        "train_300b_unique_keys": train_rows - train_internal_dups,
        "train_300b_internal_duplicates": train_internal_dups,
        "sampled_5b_sources_uri": sampled_sources_uri,
        "sampled_5b_records": sampled_rows,
        "sampled_5b_unique_keys": sampled_rows - sampled_internal_dups,
        "sampled_5b_internal_duplicates": sampled_internal_dups,
        "overlap_count": total_overlap,
        "disjoint": total_overlap == 0 and train_internal_dups == 0 and sampled_internal_dups == 0,
        "per_stratum": per_stratum,
    }

    report["sampled_integrity"] = verify_schema_and_contiguity(sampled_prefix)
    if official_prefix is not None:
        report["official_integrity"] = verify_schema_and_contiguity(official_prefix)
        report["official_completeness"] = verify_official_completeness(official_prefix)

    logger.info(
        "Check 3 passed: %d train_300b records vs %d sampled_5b records -> 0 overlap, 0 duplicates",
        train_rows,
        sampled_rows,
    )
    return report


def verify_savanna_comparison(
    output_prefix: str,
    *,
    samples_per_stratum: int = 3,
) -> dict[str, Any]:
    """Check 4: Compare exported Parquet records against pinned HF shards and Savanna tokenizer."""
    manifest = read_json(join_uri(output_prefix, "manifest.json"))
    revision = str(manifest["revision"])
    url_by_path = {str(item["path"]): str(item["url"]) for item in manifest["input_files"]}

    shards_by_stratum: dict[str, list[dict[str, Any]]] = {}
    for entry in manifest["output_shards"]:
        shards_by_stratum.setdefault(str(entry["stratum"]), []).append(entry)

    sample_source_ids: dict[int, tuple[str, str, int, str]] = {}
    for stratum_id, shard_entries in shards_by_stratum.items():
        picked_for_stratum = 0
        for shard_entry in shard_entries:
            if picked_for_stratum >= samples_per_stratum:
                break
            with StoragePath(shard_entry["uri"]).open("rb") as fh:
                tbl = pq.ParquetFile(fh).read_row_group(0)
            n_rows = min(tbl.num_rows, 256)
            if n_rows == 0:
                continue
            needed = samples_per_stratum - picked_for_stratum
            picks: list[int] = [0]
            if n_rows > 1 and needed > 1:
                special_idx = next(
                    (
                        i
                        for i in range(1, n_rows)
                        if "@" in str(tbl.column("text")[i].as_py())
                        or any(c.islower() for c in str(tbl.column("text")[i].as_py()))
                    ),
                    n_rows - 1,
                )
                if special_idx not in picks:
                    picks.append(special_idx)
            for idx in range(1, n_rows):
                if len(picks) >= needed:
                    break
                if idx not in picks:
                    picks.append(idx)
            for row_idx in sorted(picks[:needed]):
                sid = int(tbl.column("source_id")[row_idx].as_py())
                text = str(tbl.column("text")[row_idx].as_py())
                bp = int(tbl.column("bp")[row_idx].as_py())
                sample_source_ids[sid] = (stratum_id, text, bp, str(shard_entry["uri"]))
                picked_for_stratum += 1

        if picked_for_stratum != samples_per_stratum:
            raise ValueError(
                f"Expected {samples_per_stratum} samples for {stratum_id}, got {picked_for_stratum}"
            )

    source_mappings: dict[int, tuple[str, str, int]] = {}
    target_id_arr = pa.array(list(sample_source_ids.keys()), type=pa.uint64())
    with tempfile.TemporaryDirectory() as tmpdir:
        local_sources = Path(tmpdir) / "sources.parquet"
        StoragePath(manifest["sources_parquet"]["uri"]).download_to(str(local_sources))
        pf = pq.ParquetFile(local_sources)
        for rg_idx in range(pf.metadata.num_row_groups):
            rg = pf.read_row_group(rg_idx)
            mask = pc.is_in(rg.column("source_id"), value_set=target_id_arr)
            filtered = rg.filter(mask)
            for row in filtered.to_pylist():
                source_mappings[int(row["source_id"])] = (
                    str(row["stratum"]),
                    str(row["hf_shard"]),
                    int(row["record_index"]),
                )

    if set(source_mappings.keys()) != set(sample_source_ids.keys()):
        missing = sorted(set(sample_source_ids.keys()) - set(source_mappings.keys()))
        raise ValueError(f"Missing source_ids in sources.parquet: {missing}")

    comparisons: list[dict[str, Any]] = []
    for sid in sorted(sample_source_ids):
        stratum_id, exported_text, exported_bp, part_uri = sample_source_ids[sid]
        mapped_stratum, hf_shard_path, rec_idx = source_mappings[sid]
        if mapped_stratum != stratum_id:
            raise ValueError(
                f"Stratum mismatch for source_id={sid}: {mapped_stratum} != {stratum_id}"
            )

        hf_url = url_by_path[hf_shard_path]

        def _fetch_hf_text(url: str = hf_url, idx: int = rec_idx) -> str:
            ds = UrlDataSource([url], columns=["text"])
            return str(next(ds.open_shard_at_row(ds.shard_names[0], idx))["text"])

        hf_text = with_retry(f"verify_hf_record({hf_shard_path}:{rec_idx})", _fetch_hf_text)

        if exported_text != hf_text:
            raise ValueError(f"Text mismatch at source_id={sid} ({hf_shard_path}:{rec_idx})")

        # Cross-check against CharLevelTokenizer semantics (Zymrael/savanna@7b819b86):
        # one uint8 byte ID per character/byte plus EOD (id=0).
        byte_ids = encode_savanna_bytes(exported_text)
        if exported_text.isascii():
            char_level_ids = [ord(ch) for ch in exported_text]
            if byte_ids != char_level_ids:
                raise ValueError(
                    f"CharLevelTokenizer mismatch at source_id={sid} ({hf_shard_path}:{rec_idx})"
                )
        savanna_tokens = len(byte_ids) + 1
        if exported_bp != len(byte_ids) or exported_bp != len(exported_text):
            raise ValueError(
                f"bp mismatch at source_id={sid}: exported_bp={exported_bp}, bytes={len(byte_ids)}, chars={len(exported_text)}"
            )

        comparisons.append(
            {
                "source_id": sid,
                "stratum": stratum_id,
                "hf_shard": hf_shard_path,
                "record_index": rec_idx,
                "part_uri": part_uri,
                "text_exact_match": True,
                "is_ascii": exported_text.isascii(),
                "has_lowercase": any(c.islower() for c in exported_text),
                "has_stitch_marker": "@" in exported_text,
                "exported_bp": exported_bp,
                "savanna_byte_ids_len": len(byte_ids),
                "savanna_eod_id": SAVANNA_EOD_ID,
                "savanna_reference_tokens": savanna_tokens,
                "preview_head": exported_text[:48],
                "first_5_byte_ids": byte_ids[:5],
            }
        )

    return {
        "output_prefix": output_prefix.rstrip("/"),
        "revision": revision,
        "savanna_tokenizer_commit": SAVANNA_TOKENIZER_COMMIT,
        "savanna_tokenizer_url": SAVANNA_TOKENIZER_URL,
        "checked_records": len(comparisons),
        "all_exact_match": all(c["text_exact_match"] for c in comparisons),
        "comparisons": comparisons,
    }


def verify_savanna_comparison_both(
    official_prefix: str,
    sampled_prefix: str,
    *,
    samples_per_stratum: int = 3,
) -> dict[str, Any]:
    """Check 4 across both validation datasets (27 records each, 54 total)."""
    official_report = verify_savanna_comparison(
        official_prefix, samples_per_stratum=samples_per_stratum
    )
    sampled_report = verify_savanna_comparison(
        sampled_prefix, samples_per_stratum=samples_per_stratum
    )
    return {
        "revision": official_report["revision"],
        "savanna_tokenizer_commit": SAVANNA_TOKENIZER_COMMIT,
        "savanna_tokenizer_url": SAVANNA_TOKENIZER_URL,
        "samples_per_stratum_per_dataset": samples_per_stratum,
        "checked_records": (
            int(official_report["checked_records"]) + int(sampled_report["checked_records"])
        ),
        "all_exact_match": bool(
            official_report["all_exact_match"] and sampled_report["all_exact_match"]
        ),
        "datasets": {
            "official": official_report,
            "sampled": sampled_report,
        },
    }
