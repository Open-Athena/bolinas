"""Distributed OpenGenome2 Phase 1 Parquet exporters for official and sampled validation splits."""

import http.client
import json
import logging
import os
import random
import tempfile
import time
import urllib.error
import urllib.request
from array import array
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import zstandard as zstd
from levanter.data.sharded_datasource import UrlDataSource
from rigging.filesystem.storage_path import StoragePath

from opengenome2_validation.sampling import (
    StratumSelectionSummary,
    plan_stratum_selection_with_exclusions,
)
from opengenome2_validation.strata import (
    EXCLUSION_SOURCES_URI,
    OPENGENOME2_DATASET,
    OPENGENOME2_REVISION,
    PHASE1_STRATA,
    PUBLISHED_WEIGHT_SUM_BPS,
    SAMPLED_SEED,
    SAMPLED_TARGET_TOKENS,
    STRATUM_BY_ID,
    STRATUM_INDEX_BY_ID,
    InputShard,
    apportion_target_tokens,
)
from opengenome2_validation.tokenizer import (
    SAVANNA_TOKENIZER_COMMIT,
    SAVANNA_TOKENIZER_URL,
    count_reference_tokens,
)

logger = logging.getLogger(__name__)

DATA_SCHEMA = pa.schema(
    [
        pa.field("source_id", pa.uint64(), nullable=False),
        pa.field("text", pa.string(), nullable=False),
        pa.field("bp", pa.uint64(), nullable=False),
    ]
)

SOURCES_SCHEMA = pa.schema(
    [
        pa.field("source_id", pa.uint64(), nullable=False),
        pa.field("stratum", pa.string(), nullable=False),
        pa.field("hf_shard", pa.string(), nullable=False),
        pa.field("record_index", pa.uint64(), nullable=False),
    ]
)

ROW_GROUP_MAX_ROWS = 32_768
ROW_GROUP_MAX_BYTES = 64 * 1024 * 1024
DEFAULT_MAX_RETRIES = 8
RETRY_BASE_DELAY_SECONDS = 5.0


@dataclass(frozen=True)
class PlannedShard:
    """Planned export assignment for one pinned Hugging Face shard."""

    global_shard_index: int
    stratum_id: str
    stratum_index: int
    stratum_shard_index: int
    path: str
    url: str
    size_bytes: int
    oid: str
    lfs_sha256: str | None
    source_num_records: int
    source_total_bp: int
    source_total_tokens: int
    excluded_records: int
    selected_records: int
    selected_bp: int
    selected_tokens: int
    source_id_start: int


def join_uri(prefix: str, *parts: str) -> str:
    """Join URI prefix and path segments with single slashes."""
    clean_prefix = prefix.rstrip("/")
    clean_parts = [p.strip("/") for p in parts if p.strip("/")]
    return "/".join([clean_prefix, *clean_parts])


def write_json(uri: str, payload: dict[str, Any]) -> None:
    """Write formatted JSON payload to a local or S3 ``StoragePath``."""
    dst = StoragePath(uri)
    dst.parent.mkdirs()
    dst.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def read_json(uri: str) -> dict[str, Any]:
    """Read JSON payload from a local or S3 ``StoragePath``."""
    return json.loads(StoragePath(uri).read_text(encoding="utf-8"))


def upload_file(local_path: Path, uri: str) -> None:
    """Upload a local file to a local or S3 ``StoragePath``."""
    dst = StoragePath(uri)
    dst.parent.mkdirs()
    dst.upload_from(str(local_path))


def _retry_delay_seconds(exc: Exception, attempt: int, base_delay: float) -> float:
    retry_after = None
    headers = (
        exc.headers
        if isinstance(exc, (urllib.error.HTTPError, aiohttp.ClientResponseError))
        else None
    )
    if headers is not None:
        raw = headers.get("Retry-After")
        if raw is not None:
            try:
                retry_after = float(raw)
            except ValueError:
                retry_after = None

    backoff = base_delay * (2 ** (attempt - 1))
    jitter = random.uniform(0.5, 1.5)
    delay = backoff * jitter
    if retry_after is not None:
        delay = max(delay, retry_after + random.uniform(1.0, 5.0))
    return min(delay, 180.0)


def with_retry(
    operation_name: str,
    fn: Callable[[], Any],
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_delay: float = RETRY_BASE_DELAY_SECONDS,
) -> Any:
    """Execute ``fn`` with exponential backoff and ``Retry-After`` handling."""
    attempt = 0
    while True:
        try:
            return fn()
        except (
            OSError,
            TimeoutError,
            aiohttp.ClientError,
            http.client.HTTPException,
            urllib.error.URLError,
        ) as exc:
            attempt += 1
            if attempt > max_retries:
                raise
            delay = _retry_delay_seconds(exc, attempt, base_delay)
            logger.warning(
                "%s failed (attempt %d/%d): %s; retrying in %.1fs",
                operation_name,
                attempt,
                max_retries,
                exc,
                delay,
            )
            time.sleep(delay)


@contextmanager
def open_shard_records(shard: InputShard) -> Iterator[Iterator[dict[str, Any]]]:
    """Open one pinned shard via Levanter's ``UrlDataSource``.

    For HTTP(S) shards, downloads the shard in a single sequential GET so the
    Hugging Face resolver is hit once per shard instead of once per range request.
    """
    if shard.url.startswith(("http://", "https://")):
        with tempfile.TemporaryDirectory() as tmpdir:
            local_path = Path(tmpdir) / Path(shard.path).name
            req = urllib.request.Request(
                shard.url, headers={"User-Agent": "marin-dna-opengenome2-validation/0.1"}
            )
            with urllib.request.urlopen(req, timeout=120) as resp, local_path.open("wb") as out:
                while chunk := resp.read(4 * 1024 * 1024):
                    out.write(chunk)
            actual_size = local_path.stat().st_size
            if shard.size_bytes > 0 and actual_size != shard.size_bytes:
                raise OSError(
                    f"Incomplete download for {shard.path}: got {actual_size} bytes, expected {shard.size_bytes}"
                )
            source = UrlDataSource([str(local_path)], columns=["text"])
            yield source.open_shard(source.shard_names[0])
    else:
        source = UrlDataSource([shard.url], columns=["text"])
        if len(source.shard_names) != 1:
            raise RuntimeError(f"Expected 1 shard for {shard.url}, got {source.shard_names}")
        yield source.open_shard(source.shard_names[0])


def _flush_batches(
    data_writer: pq.ParquetWriter,
    sources_writer: pq.ParquetWriter,
    source_ids: list[int],
    texts: list[str],
    bps: list[int],
    rec_indices: list[int],
    stratum_id: str,
    shard_path: str,
) -> None:
    if not source_ids:
        return
    n_rows = len(source_ids)
    data_table = pa.table(
        {
            "source_id": pa.array(source_ids, type=pa.uint64()),
            "text": pa.array(texts, type=pa.string()),
            "bp": pa.array(bps, type=pa.uint64()),
        },
        schema=DATA_SCHEMA,
    )
    data_writer.write_table(data_table)

    sources_table = pa.table(
        {
            "source_id": pa.array(source_ids, type=pa.uint64()),
            "stratum": pa.array([stratum_id] * n_rows, type=pa.string()),
            "hf_shard": pa.array([shard_path] * n_rows, type=pa.string()),
            "record_index": pa.array(rec_indices, type=pa.uint64()),
        },
        schema=SOURCES_SCHEMA,
    )
    sources_writer.write_table(sources_table)

    source_ids.clear()
    texts.clear()
    bps.clear()
    rec_indices.clear()


def _save_uint64_zst(values: np.ndarray, uri: str) -> None:
    arr = np.asarray(values, dtype="<u8")
    compressed = zstd.ZstdCompressor(level=3).compress(arr.tobytes())
    with tempfile.TemporaryDirectory() as tmpdir:
        local_path = Path(tmpdir) / "data.bin.zst"
        local_path.write_bytes(compressed)
        upload_file(local_path, uri)


def _load_uint64_zst(uri: str) -> np.ndarray:
    compressed = StoragePath(uri).read_bytes()
    if not compressed:
        return np.empty(0, dtype=np.uint64)
    raw = zstd.ZstdDecompressor().decompressobj().decompress(compressed)
    if not raw:
        return np.empty(0, dtype=np.uint64)
    return np.frombuffer(raw, dtype="<u8").copy()


def _verify_part_parquet(part_uri: str) -> tuple[int, int, int]:
    """Read persisted part Parquet via ``StoragePath`` and return ``(rows, sum_bp, file_size)``."""
    sp = StoragePath(part_uri)
    file_size = sp.size()
    with sp.open("rb") as fh:
        pf = pq.ParquetFile(fh)
        if pf.schema_arrow != DATA_SCHEMA:
            raise ValueError(f"Schema mismatch in {part_uri}: {pf.schema_arrow} != {DATA_SCHEMA}")
        rows = pf.metadata.num_rows
        sum_bp = 0
        for rg_idx in range(pf.metadata.num_row_groups):
            codec = pf.metadata.row_group(rg_idx).column(0).compression
            if str(codec).upper() != "ZSTD":
                raise ValueError(f"Expected ZSTD compression in {part_uri}, got {codec}")
            col = pf.read_row_group(rg_idx, columns=["bp"]).column("bp")
            col_sum = pc.sum(col).as_py()
            sum_bp += int(col_sum or 0)
    return rows, sum_bp, file_size


# ---------------------------------------------------------------------------
# Output 1: Official Phase 1 valid export (100% of all 9 *_valid_chunk1.jsonl.gz)
# ---------------------------------------------------------------------------


def _export_one_official_shard(
    shard: InputShard,
    *,
    sid_start: int,
    part_rel: str,
    part_uri: str,
    sources_uri: str,
    done_uri: str,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmpdir:
        local_part = Path(tmpdir) / "part.parquet"
        local_sources = Path(tmpdir) / "sources.parquet"

        data_writer = pq.ParquetWriter(local_part, DATA_SCHEMA, compression="zstd")
        sources_writer = pq.ParquetWriter(local_sources, SOURCES_SCHEMA, compression="zstd")

        buf_source_ids: list[int] = []
        buf_texts: list[str] = []
        buf_bps: list[int] = []
        buf_rec_indices: list[int] = []
        buf_bytes = 0

        cur_source_id = sid_start
        num_records = 0
        total_bp = 0
        non_ascii = 0

        try:
            with open_shard_records(shard) as records:
                for rec_idx, record in enumerate(records):
                    text = record["text"]
                    if not isinstance(text, str):
                        raise TypeError(
                            f"Expected str 'text' in {shard.path}, got {type(text).__name__}"
                        )
                    if not text:
                        raise ValueError(f"Empty text record at {shard.path}:{rec_idx}")
                    if not text.isascii():
                        non_ascii += 1
                    bp, _ = count_reference_tokens(text)
                    buf_source_ids.append(cur_source_id)
                    buf_texts.append(text)
                    buf_bps.append(bp)
                    buf_rec_indices.append(rec_idx)
                    buf_bytes += bp
                    cur_source_id += 1
                    num_records += 1
                    total_bp += bp

                    if (
                        len(buf_source_ids) >= ROW_GROUP_MAX_ROWS
                        or buf_bytes >= ROW_GROUP_MAX_BYTES
                    ):
                        _flush_batches(
                            data_writer,
                            sources_writer,
                            buf_source_ids,
                            buf_texts,
                            buf_bps,
                            buf_rec_indices,
                            shard.stratum_id,
                            shard.path,
                        )
                        buf_bytes = 0

            _flush_batches(
                data_writer,
                sources_writer,
                buf_source_ids,
                buf_texts,
                buf_bps,
                buf_rec_indices,
                shard.stratum_id,
                shard.path,
            )
        finally:
            data_writer.close()
            sources_writer.close()

        if num_records == 0:
            raise ValueError(f"Valid shard {shard.path} contained 0 records")
        if non_ascii:
            logger.warning("Shard %s had %d non-ASCII records", shard.path, non_ascii)

        upload_file(local_part, part_uri)
        upload_file(local_sources, sources_uri)
        file_size = os.path.getsize(local_part)

    entry = {
        "global_shard_index": shard.global_shard_index,
        "stratum_id": shard.stratum_id,
        "stratum_shard_index": shard.stratum_shard_index,
        "path": shard.path,
        "url": shard.url,
        "size_bytes": shard.size_bytes,
        "oid": shard.oid,
        "lfs_sha256": shard.lfs_sha256,
        "part_relpath": part_rel,
        "part_uri": part_uri,
        "sources_uri": sources_uri,
        "num_records": num_records,
        "total_bp": total_bp,
        "total_tokens": total_bp + num_records,
        "non_ascii_records": non_ascii,
        "source_id_start": sid_start,
        "source_id_end": cur_source_id,
        "file_size_bytes": file_size,
    }
    write_json(done_uri, entry)
    logger.info(
        "Exported official shard %s (%s): %d records, %d bp, %d tokens",
        shard.stratum_id,
        shard.path,
        num_records,
        total_bp,
        total_bp + num_records,
    )
    return entry


def export_official_valid(
    shards: Sequence[InputShard],
    staging_prefix: str,
    output_prefix: str,
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> dict[str, Any]:
    """Export 100% of records from all Phase 1 ``valid`` shards and finalize ``manifest.json``."""
    ordered_shards = sorted(
        shards,
        key=lambda s: (STRATUM_INDEX_BY_ID[s.stratum_id], s.stratum_shard_index),
    )

    next_source_id = 0
    shard_results: list[dict[str, Any]] = []

    for shard in ordered_shards:
        done_uri = join_uri(staging_prefix, "official", f"{shard.global_shard_index:05d}.done.json")
        part_rel = f"data/stratum={shard.stratum_id}/part-{shard.stratum_shard_index:05d}.parquet"
        part_uri = join_uri(output_prefix, part_rel)
        sources_uri = join_uri(
            staging_prefix, "official_sources", f"{shard.global_shard_index:05d}.parquet"
        )

        if (
            StoragePath(done_uri).exists()
            and StoragePath(part_uri).exists()
            and StoragePath(sources_uri).exists()
        ):
            existing = read_json(done_uri)
            if int(existing["source_id_start"]) == next_source_id:
                logger.info(
                    "Official export already complete for %s (%s)", shard.stratum_id, shard.path
                )
                next_source_id = int(existing["source_id_end"])
                shard_results.append(existing)
                continue

        result = with_retry(
            f"export_official({shard.path})",
            partial(
                _export_one_official_shard,
                shard,
                sid_start=next_source_id,
                part_rel=part_rel,
                part_uri=part_uri,
                sources_uri=sources_uri,
                done_uri=done_uri,
            ),
            max_retries=max_retries,
        )
        next_source_id = int(result["source_id_end"])
        shard_results.append(result)

    # Assemble sources.parquet in contiguous source_id order.
    sources_out_uri = join_uri(output_prefix, "sources.parquet")
    total_sources_rows = 0
    with tempfile.TemporaryDirectory() as tmpdir:
        local_sources = Path(tmpdir) / "sources.parquet"
        writer = pq.ParquetWriter(local_sources, SOURCES_SCHEMA, compression="zstd")
        try:
            for entry in sorted(shard_results, key=lambda e: int(e["source_id_start"])):
                with StoragePath(entry["sources_uri"]).open("rb") as fh:
                    pf = pq.ParquetFile(fh)
                    for rg_idx in range(pf.metadata.num_row_groups):
                        tbl = pf.read_row_group(rg_idx)
                        writer.write_table(tbl)
                        total_sources_rows += tbl.num_rows
        finally:
            writer.close()

        if total_sources_rows != next_source_id:
            raise ValueError(
                f"Official sources.parquet row count {total_sources_rows} != expected {next_source_id}"
            )
        upload_file(local_sources, sources_out_uri)

    # Verify every persisted Parquet part directly from output_prefix.
    verified_parts: dict[int, tuple[int, int, int]] = {}
    with ThreadPoolExecutor(max_workers=min(9, len(shard_results))) as pool:
        futs = [
            (int(e["global_shard_index"]), pool.submit(_verify_part_parquet, str(e["part_uri"])))
            for e in shard_results
        ]
        for g_idx, fut in futs:
            verified_parts[g_idx] = fut.result()

    input_files_manifest: list[dict[str, Any]] = []
    output_shards_manifest: list[dict[str, Any]] = []
    stratum_agg: dict[str, dict[str, int]] = {}

    for entry in shard_results:
        g_idx = int(entry["global_shard_index"])
        rows, sum_bp, file_size = verified_parts[g_idx]
        if rows != int(entry["num_records"]) or sum_bp != int(entry["total_bp"]):
            raise ValueError(
                f"Persisted official shard {entry['part_uri']} has ({rows}, {sum_bp} bp), "
                f"expected ({entry['num_records']}, {entry['total_bp']} bp)"
            )
        tok = sum_bp + rows
        sid = str(entry["stratum_id"])

        input_files_manifest.append(
            {
                "global_shard_index": g_idx,
                "stratum": sid,
                "stratum_shard_index": int(entry["stratum_shard_index"]),
                "path": entry["path"],
                "url": entry["url"],
                "size_bytes": int(entry["size_bytes"]),
                "oid": entry["oid"],
                "lfs_sha256": entry["lfs_sha256"],
                "num_records": rows,
                "bp": sum_bp,
                "tokens": tok,
            }
        )
        output_shards_manifest.append(
            {
                "stratum": sid,
                "path": entry["part_relpath"],
                "uri": entry["part_uri"],
                "records": rows,
                "bp": sum_bp,
                "tokens": tok,
                "source_id_start": int(entry["source_id_start"]),
                "source_id_end": int(entry["source_id_end"]),
                "file_size_bytes": file_size,
            }
        )
        agg = stratum_agg.setdefault(
            sid, {"records": 0, "bp": 0, "tokens": 0, "bytes": 0, "shards": 0}
        )
        agg["records"] += rows
        agg["bp"] += sum_bp
        agg["tokens"] += tok
        agg["bytes"] += file_size
        agg["shards"] += 1

    total_records = sum(v["records"] for v in stratum_agg.values())
    total_bp = sum(v["bp"] for v in stratum_agg.values())
    total_tokens = sum(v["tokens"] for v in stratum_agg.values())
    total_bytes = sum(v["bytes"] for v in stratum_agg.values())

    strata_summary: list[dict[str, Any]] = []
    for stratum in PHASE1_STRATA:
        if stratum.stratum_id not in stratum_agg:
            continue
        agg = stratum_agg[stratum.stratum_id]
        strata_summary.append(
            {
                "stratum": stratum.stratum_id,
                "display_name": STRATUM_BY_ID[stratum.stratum_id].display_name,
                "actual_share": agg["tokens"] / total_tokens if total_tokens else 0.0,
                "records": agg["records"],
                "actual_bp": agg["bp"],
                "actual_tokens": agg["tokens"],
                "output_shards": agg["shards"],
                "parquet_bytes": agg["bytes"],
                "source_total_records": agg["records"],
                "source_total_bp": agg["bp"],
                "source_total_tokens": agg["tokens"],
            }
        )

    manifest = {
        "dataset": OPENGENOME2_DATASET,
        "revision": OPENGENOME2_REVISION,
        "split": "valid",
        "selection_mode": "full",
        "savanna_tokenizer_commit": SAVANNA_TOKENIZER_COMMIT,
        "savanna_tokenizer_url": SAVANNA_TOKENIZER_URL,
        "output_prefix": output_prefix.rstrip("/"),
        "exclusion_source": None,
        "seed": None,
        "sources_parquet": {
            "path": "sources.parquet",
            "uri": sources_out_uri,
            "records": total_sources_rows,
            "file_size_bytes": StoragePath(sources_out_uri).size(),
        },
        "totals": {
            "records": total_records,
            "actual_bp": total_bp,
            "actual_tokens": total_tokens,
            "output_shards": len(output_shards_manifest),
            "parquet_bytes": total_bytes,
            "source_total_records": total_records,
            "source_total_bp": total_bp,
            "source_total_tokens": total_tokens,
        },
        "strata": strata_summary,
        "input_files": input_files_manifest,
        "output_shards": output_shards_manifest,
    }
    manifest_uri = join_uri(output_prefix, "manifest.json")
    write_json(manifest_uri, manifest)
    logger.info(
        "Finalized official valid manifest at %s: %d records, %d bp, %d tokens",
        manifest_uri,
        total_records,
        total_bp,
        total_tokens,
    )
    return manifest


# ---------------------------------------------------------------------------
# Output 2: Disjoint 5B sampled Phase 1 train holdout
# ---------------------------------------------------------------------------


def index_one_shard(
    shard: InputShard,
    staging_prefix: str,
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> dict[str, Any]:
    """Scan one HF shard via ``UrlDataSource`` and persist per-record byte lengths."""
    done_uri = join_uri(staging_prefix, "index", f"{shard.global_shard_index:05d}.done.json")
    bp_uri = join_uri(staging_prefix, "index", f"{shard.global_shard_index:05d}.bp.bin.zst")

    if StoragePath(done_uri).exists() and StoragePath(bp_uri).exists():
        logger.info(
            "Index already complete for shard %d (%s)", shard.global_shard_index, shard.path
        )
        return read_json(done_uri)

    def _run() -> dict[str, Any]:
        bp_values = array("Q")
        total_bp = 0
        max_bp = 0
        non_ascii_records = 0

        with open_shard_records(shard) as records:
            for record in records:
                text = record["text"]
                if not isinstance(text, str):
                    raise TypeError(
                        f"Expected str 'text' in {shard.path}, got {type(text).__name__}"
                    )
                if not text.isascii():
                    non_ascii_records += 1
                bp, _ = count_reference_tokens(text)
                bp_values.append(bp)
                total_bp += bp
                max_bp = max(max_bp, bp)

        num_records = len(bp_values)
        total_tokens = total_bp + num_records
        if non_ascii_records:
            logger.warning("Shard %s had %d non-ASCII records", shard.path, non_ascii_records)

        _save_uint64_zst(np.frombuffer(bp_values, dtype="<u8"), bp_uri)

        stats = {
            "global_shard_index": shard.global_shard_index,
            "stratum_id": shard.stratum_id,
            "stratum_shard_index": shard.stratum_shard_index,
            "path": shard.path,
            "url": shard.url,
            "size_bytes": shard.size_bytes,
            "oid": shard.oid,
            "lfs_sha256": shard.lfs_sha256,
            "num_records": num_records,
            "total_bp": total_bp,
            "total_tokens": total_tokens,
            "max_bp": max_bp,
            "non_ascii_records": non_ascii_records,
            "bp_uri": bp_uri,
        }
        write_json(done_uri, stats)
        logger.info(
            "Indexed shard %d (%s): %d records, %d bp, %d tokens",
            shard.global_shard_index,
            shard.path,
            num_records,
            total_bp,
            total_tokens,
        )
        return stats

    return with_retry(f"index_shard({shard.path})", _run, max_retries=max_retries)


def index_shards(
    shards: Sequence[InputShard],
    staging_prefix: str,
    *,
    task_index: int = 0,
    num_tasks: int = 1,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> list[dict[str, Any]]:
    """Index the subset of shards assigned to ``task_index``."""
    if num_tasks <= 0 or not (0 <= task_index < num_tasks):
        raise ValueError(f"Invalid task_index={task_index}, num_tasks={num_tasks}")

    if num_tasks > 1:
        time.sleep(random.uniform(0.0, min(10.0, 0.5 * num_tasks)))

    results: list[dict[str, Any]] = []
    for pos, shard in enumerate(shards):
        if pos % num_tasks != task_index:
            continue
        results.append(index_one_shard(shard, staging_prefix, max_retries=max_retries))
    return results


def prepare_exclusions(
    shards: Sequence[InputShard],
    staging_prefix: str,
    *,
    exclusion_sources_uri: str = EXCLUSION_SOURCES_URI,
) -> dict[str, Any]:
    """Bucket excluded ``record_index`` values per shard from ``exclusion_sources_uri``."""
    summary_uri = join_uri(staging_prefix, "excluded", "summary.json")
    shard_by_path = {s.path: s for s in shards}

    index_num_records: dict[int, int] = {}
    for shard in shards:
        done_uri = join_uri(staging_prefix, "index", f"{shard.global_shard_index:05d}.done.json")
        if StoragePath(done_uri).exists():
            index_num_records[shard.global_shard_index] = int(read_json(done_uri)["num_records"])

    excluded_by_shard: dict[int, array] = {s.global_shard_index: array("Q") for s in shards}
    total_rows = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        local_sources = Path(tmpdir) / "exclusion_sources.parquet"
        StoragePath(exclusion_sources_uri).download_to(str(local_sources))
        pf = pq.ParquetFile(local_sources)
        for rg_idx in range(pf.metadata.num_row_groups):
            rg = pf.read_row_group(rg_idx, columns=["stratum", "hf_shard", "record_index"])
            strata_col = rg.column("stratum").to_pylist()
            shard_col = rg.column("hf_shard").to_pylist()
            rec_col = rg.column("record_index").to_pylist()
            for stratum_val, hf_shard, rec_idx in zip(strata_col, shard_col, rec_col, strict=True):
                matched_shard = shard_by_path.get(hf_shard)
                if matched_shard is None:
                    raise ValueError(f"Exclusion source contains unknown hf_shard {hf_shard!r}")
                if matched_shard.stratum_id != stratum_val:
                    raise ValueError(
                        f"Stratum mismatch in exclusion source for {hf_shard}: "
                        f"{stratum_val!r} != {matched_shard.stratum_id!r}"
                    )
                excluded_by_shard[matched_shard.global_shard_index].append(int(rec_idx))
                total_rows += 1

    per_shard_counts: dict[str, int] = {}
    per_stratum_counts: dict[str, int] = {}
    for shard in shards:
        arr = np.frombuffer(excluded_by_shard[shard.global_shard_index], dtype="<u8").copy()
        if arr.size > 0:
            arr.sort()
            if arr.size > 1 and not bool(np.all(arr[1:] > arr[:-1])):
                raise ValueError(
                    f"Duplicate excluded record_index found in {exclusion_sources_uri} for {shard.path}"
                )
            if shard.global_shard_index in index_num_records:
                max_n = index_num_records[shard.global_shard_index]
                if int(arr[-1]) >= max_n:
                    raise ValueError(
                        f"Excluded record_index {int(arr[-1])} >= indexed count {max_n} for {shard.path}"
                    )

        excl_uri = join_uri(
            staging_prefix, "excluded", f"{shard.global_shard_index:05d}.excl.bin.zst"
        )
        _save_uint64_zst(arr, excl_uri)
        cnt = int(arr.size)
        per_shard_counts[str(shard.global_shard_index)] = cnt
        per_stratum_counts[shard.stratum_id] = per_stratum_counts.get(shard.stratum_id, 0) + cnt

    summary = {
        "exclusion_sources_uri": exclusion_sources_uri,
        "exclusion_file_size_bytes": StoragePath(exclusion_sources_uri).size(),
        "total_excluded_records": total_rows,
        "per_stratum_excluded_records": per_stratum_counts,
        "per_shard_excluded_records": per_shard_counts,
    }
    write_json(summary_uri, summary)
    logger.info(
        "Prepared exclusions from %s: %d records across %d shards",
        exclusion_sources_uri,
        total_rows,
        len(shards),
    )
    return summary


def build_selection_plan(
    shards: Sequence[InputShard],
    staging_prefix: str,
    *,
    exclusion_sources_uri: str = EXCLUSION_SOURCES_URI,
    target_tokens: int = SAMPLED_TARGET_TOKENS,
    seed: int = SAMPLED_SEED,
) -> dict[str, Any]:
    """Compute the deterministic disjoint selection plan across indexed shards."""
    index_stats: dict[int, dict[str, Any]] = {}
    missing_idx: list[int] = []
    missing_excl: list[int] = []
    for shard in shards:
        done_uri = join_uri(staging_prefix, "index", f"{shard.global_shard_index:05d}.done.json")
        excl_uri = join_uri(
            staging_prefix, "excluded", f"{shard.global_shard_index:05d}.excl.bin.zst"
        )
        if not StoragePath(done_uri).exists():
            missing_idx.append(shard.global_shard_index)
        else:
            index_stats[shard.global_shard_index] = read_json(done_uri)
        if not StoragePath(excl_uri).exists():
            missing_excl.append(shard.global_shard_index)

    if missing_idx:
        raise FileNotFoundError(
            f"Missing index stats for shards: {missing_idx[:10]} (total {len(missing_idx)})"
        )
    if missing_excl:
        raise FileNotFoundError(
            f"Missing exclusion arrays for shards: {missing_excl[:10]} (total {len(missing_excl)})"
        )

    excl_summary_uri = join_uri(staging_prefix, "excluded", "summary.json")
    excl_summary = (
        read_json(excl_summary_uri)
        if StoragePath(excl_summary_uri).exists()
        else {"exclusion_sources_uri": exclusion_sources_uri}
    )

    active_strata_ids = {s.stratum_id for s in shards}
    active_strata = [s for s in PHASE1_STRATA if s.stratum_id in active_strata_ids]
    quotas = apportion_target_tokens(target_tokens, active_strata)

    shards_by_stratum: dict[str, list[InputShard]] = {s.stratum_id: [] for s in active_strata}
    for shard in shards:
        shards_by_stratum[shard.stratum_id].append(shard)

    cutoffs: dict[str, dict[str, Any]] = {}
    planned_shards: list[dict[str, Any]] = []
    next_source_id = 0

    for stratum in active_strata:
        stratum_shards = sorted(
            shards_by_stratum[stratum.stratum_id], key=lambda s: s.stratum_shard_index
        )
        stratum_index = STRATUM_INDEX_BY_ID[stratum.stratum_id]
        summary, per_shard = plan_stratum_selection_with_exclusions(
            seed=seed,
            stratum_id=stratum.stratum_id,
            stratum_index=stratum_index,
            target_tokens=quotas[stratum.stratum_id],
            shard_indices=[(s.global_shard_index, s.stratum_shard_index) for s in stratum_shards],
            load_shard_bp=lambda g_idx: _load_uint64_zst(
                join_uri(staging_prefix, "index", f"{g_idx:05d}.bp.bin.zst")
            ),
            load_shard_excluded=lambda g_idx: _load_uint64_zst(
                join_uri(staging_prefix, "excluded", f"{g_idx:05d}.excl.bin.zst")
            ),
        )
        cutoffs[stratum.stratum_id] = _serialize_stratum_summary(summary)

        shard_by_global = {s.global_shard_index: s for s in stratum_shards}
        for sel in per_shard:
            shard = shard_by_global[sel.global_shard_index]
            st = index_stats[sel.global_shard_index]
            sel_uri = join_uri(
                staging_prefix, "selection", f"{sel.global_shard_index:05d}.sel.bin.zst"
            )
            _save_uint64_zst(sel.selected_indices, sel_uri)
            planned_shards.append(
                asdict(
                    PlannedShard(
                        global_shard_index=shard.global_shard_index,
                        stratum_id=shard.stratum_id,
                        stratum_index=stratum_index,
                        stratum_shard_index=shard.stratum_shard_index,
                        path=shard.path,
                        url=shard.url,
                        size_bytes=shard.size_bytes,
                        oid=shard.oid,
                        lfs_sha256=shard.lfs_sha256,
                        source_num_records=int(st["num_records"]),
                        source_total_bp=int(st["total_bp"]),
                        source_total_tokens=int(st["total_tokens"]),
                        excluded_records=sel.excluded_records,
                        selected_records=sel.selected_records,
                        selected_bp=sel.selected_bp,
                        selected_tokens=sel.selected_tokens,
                        source_id_start=next_source_id,
                    )
                )
            )
            next_source_id += sel.selected_records

    plan = {
        "dataset": OPENGENOME2_DATASET,
        "revision": OPENGENOME2_REVISION,
        "split": "train",
        "seed": seed,
        "target_tokens": target_tokens,
        "published_weight_sum_bps": PUBLISHED_WEIGHT_SUM_BPS,
        "exclusion_source": {
            "uri": exclusion_sources_uri,
            "records": excl_summary.get("total_excluded_records"),
            "file_size_bytes": excl_summary.get("exclusion_file_size_bytes"),
        },
        "total_selected_records": next_source_id,
        "total_selected_bp": sum(c["selected_bp"] for c in cutoffs.values()),
        "total_selected_tokens": sum(c["selected_tokens"] for c in cutoffs.values()),
        "total_excluded_records": sum(c["excluded_records"] for c in cutoffs.values()),
        "total_eligible_records": sum(c["eligible_records"] for c in cutoffs.values()),
        "total_eligible_bp": sum(c["eligible_bp"] for c in cutoffs.values()),
        "total_eligible_tokens": sum(c["eligible_tokens"] for c in cutoffs.values()),
        "cutoffs": cutoffs,
        "shards": planned_shards,
    }
    plan_uri = join_uri(staging_prefix, "selection_plan.json")
    write_json(plan_uri, plan)
    logger.info(
        "Wrote selection plan to %s: %d records, %d tokens across %d shards (excluded %d prior records)",
        plan_uri,
        plan["total_selected_records"],
        plan["total_selected_tokens"],
        len(planned_shards),
        plan["total_excluded_records"],
    )
    return plan


def _serialize_stratum_summary(summary: StratumSelectionSummary) -> dict[str, Any]:
    data = asdict(summary)
    data["skipped_oversized_records_count"] = len(summary.skipped_oversized_records)
    return data


def export_one_shard(
    planned: PlannedShard,
    *,
    staging_prefix: str,
    output_prefix: str,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> dict[str, Any]:
    """Stream one shard via ``UrlDataSource`` and write selected records to Zstd Parquet."""
    done_uri = join_uri(staging_prefix, "export", f"{planned.global_shard_index:05d}.done.json")
    part_rel = f"data/stratum={planned.stratum_id}/part-{planned.stratum_shard_index:05d}.parquet"
    part_uri = join_uri(output_prefix, part_rel)
    sources_uri = join_uri(staging_prefix, "sources", f"{planned.global_shard_index:05d}.parquet")

    if StoragePath(done_uri).exists():
        existing = read_json(done_uri)
        if existing["selected_records"] == 0 or (
            StoragePath(part_uri).exists() and StoragePath(sources_uri).exists()
        ):
            logger.info(
                "Export already complete for shard %d (%s)",
                planned.global_shard_index,
                planned.path,
            )
            return existing

    if planned.selected_records == 0:
        result = {
            "global_shard_index": planned.global_shard_index,
            "stratum_id": planned.stratum_id,
            "stratum_shard_index": planned.stratum_shard_index,
            "part_relpath": None,
            "part_uri": None,
            "sources_uri": None,
            "selected_records": 0,
            "selected_bp": 0,
            "selected_tokens": 0,
            "source_id_start": planned.source_id_start,
            "source_id_end": planned.source_id_start,
            "file_size_bytes": 0,
        }
        write_json(done_uri, result)
        return result

    sel_uri = join_uri(staging_prefix, "selection", f"{planned.global_shard_index:05d}.sel.bin.zst")
    selected_indices = _load_uint64_zst(sel_uri)
    if selected_indices.shape[0] != planned.selected_records:
        raise ValueError(
            f"Selection array count {selected_indices.shape[0]} != planned {planned.selected_records} "
            f"for {planned.path}"
        )
    mask = np.zeros(planned.source_num_records, dtype=bool)
    mask[selected_indices] = True

    shard = InputShard(
        global_shard_index=planned.global_shard_index,
        stratum_id=planned.stratum_id,
        stratum_shard_index=planned.stratum_shard_index,
        path=planned.path,
        url=planned.url,
        size_bytes=planned.size_bytes,
        oid=planned.oid,
        lfs_sha256=planned.lfs_sha256,
    )

    def _run() -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as tmpdir:
            local_part = Path(tmpdir) / "part.parquet"
            local_sources = Path(tmpdir) / "sources.parquet"

            data_writer = pq.ParquetWriter(local_part, DATA_SCHEMA, compression="zstd")
            sources_writer = pq.ParquetWriter(local_sources, SOURCES_SCHEMA, compression="zstd")

            buf_source_ids: list[int] = []
            buf_texts: list[str] = []
            buf_bps: list[int] = []
            buf_rec_indices: list[int] = []
            buf_bytes = 0

            next_source_id = planned.source_id_start
            seen_records = 0
            written_records = 0
            written_bp = 0

            try:
                with open_shard_records(shard) as records:
                    for rec_idx, record in enumerate(records):
                        seen_records += 1
                        if rec_idx >= mask.shape[0]:
                            raise ValueError(
                                f"Shard {shard.path} yielded more records than indexed "
                                f"({planned.source_num_records})"
                            )
                        if not mask[rec_idx]:
                            continue
                        text = record["text"]
                        if not isinstance(text, str) or not text:
                            raise ValueError(
                                f"Invalid empty/non-str text at {shard.path}:{rec_idx}"
                            )
                        bp, _ = count_reference_tokens(text)
                        buf_source_ids.append(next_source_id)
                        buf_texts.append(text)
                        buf_bps.append(bp)
                        buf_rec_indices.append(rec_idx)
                        buf_bytes += bp
                        next_source_id += 1
                        written_records += 1
                        written_bp += bp

                        if (
                            len(buf_source_ids) >= ROW_GROUP_MAX_ROWS
                            or buf_bytes >= ROW_GROUP_MAX_BYTES
                        ):
                            _flush_batches(
                                data_writer,
                                sources_writer,
                                buf_source_ids,
                                buf_texts,
                                buf_bps,
                                buf_rec_indices,
                                planned.stratum_id,
                                planned.path,
                            )
                            buf_bytes = 0

                _flush_batches(
                    data_writer,
                    sources_writer,
                    buf_source_ids,
                    buf_texts,
                    buf_bps,
                    buf_rec_indices,
                    planned.stratum_id,
                    planned.path,
                )
            finally:
                data_writer.close()
                sources_writer.close()

            if seen_records != planned.source_num_records:
                raise ValueError(
                    f"Shard {shard.path} yielded {seen_records} records, expected "
                    f"{planned.source_num_records}"
                )
            if written_records != planned.selected_records or written_bp != planned.selected_bp:
                raise ValueError(
                    f"Shard {shard.path} mismatch: wrote ({written_records}, {written_bp} bp) vs "
                    f"planned ({planned.selected_records}, {planned.selected_bp} bp)"
                )

            upload_file(local_part, part_uri)
            upload_file(local_sources, sources_uri)
            file_size = os.path.getsize(local_part)

        result = {
            "global_shard_index": planned.global_shard_index,
            "stratum_id": planned.stratum_id,
            "stratum_shard_index": planned.stratum_shard_index,
            "part_relpath": part_rel,
            "part_uri": part_uri,
            "sources_uri": sources_uri,
            "selected_records": written_records,
            "selected_bp": written_bp,
            "selected_tokens": written_bp + written_records,
            "source_id_start": planned.source_id_start,
            "source_id_end": next_source_id,
            "file_size_bytes": file_size,
        }
        write_json(done_uri, result)
        logger.info(
            "Exported %s: %d records, %d tokens, %.2f MB",
            part_rel,
            written_records,
            written_bp + written_records,
            file_size / (1024 * 1024),
        )
        return result

    return with_retry(f"export_shard({planned.path})", _run, max_retries=max_retries)


def export_shards(
    staging_prefix: str,
    output_prefix: str,
    *,
    task_index: int = 0,
    num_tasks: int = 1,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> list[dict[str, Any]]:
    """Export all planned shards assigned to ``task_index``."""
    if num_tasks <= 0 or not (0 <= task_index < num_tasks):
        raise ValueError(f"Invalid task_index={task_index}, num_tasks={num_tasks}")

    plan = read_json(join_uri(staging_prefix, "selection_plan.json"))
    planned_shards = [PlannedShard(**entry) for entry in plan["shards"]]

    if num_tasks > 1:
        time.sleep(random.uniform(0.0, min(10.0, 0.5 * num_tasks)))

    results: list[dict[str, Any]] = []
    for pos, planned in enumerate(planned_shards):
        if pos % num_tasks != task_index:
            continue
        results.append(
            export_one_shard(
                planned,
                staging_prefix=staging_prefix,
                output_prefix=output_prefix,
                max_retries=max_retries,
            )
        )
    return results


def finalize_sampled_export(
    staging_prefix: str,
    output_prefix: str,
) -> dict[str, Any]:
    """Assemble ``sources.parquet``, verify persisted data shards, and write ``manifest.json``."""
    plan = read_json(join_uri(staging_prefix, "selection_plan.json"))
    planned_shards = [PlannedShard(**entry) for entry in plan["shards"]]

    export_done: dict[int, dict[str, Any]] = {}
    missing: list[int] = []
    for planned in planned_shards:
        done_uri = join_uri(staging_prefix, "export", f"{planned.global_shard_index:05d}.done.json")
        if not StoragePath(done_uri).exists():
            missing.append(planned.global_shard_index)
            continue
        export_done[planned.global_shard_index] = read_json(done_uri)
    if missing:
        raise FileNotFoundError(
            f"Missing export markers for shards: {missing[:10]} (total {len(missing)})"
        )

    sources_out_uri = join_uri(output_prefix, "sources.parquet")
    total_sources_rows = 0
    with tempfile.TemporaryDirectory() as tmpdir:
        local_sources = Path(tmpdir) / "sources.parquet"
        writer = pq.ParquetWriter(local_sources, SOURCES_SCHEMA, compression="zstd")
        try:
            for planned in sorted(planned_shards, key=lambda s: s.source_id_start):
                done = export_done[planned.global_shard_index]
                src_uri = done.get("sources_uri")
                if not src_uri:
                    continue
                with StoragePath(src_uri).open("rb") as fh:
                    pf = pq.ParquetFile(fh)
                    for rg_idx in range(pf.metadata.num_row_groups):
                        tbl = pf.read_row_group(rg_idx)
                        writer.write_table(tbl)
                        total_sources_rows += tbl.num_rows
        finally:
            writer.close()

        expected_rows = int(plan["total_selected_records"])
        if total_sources_rows != expected_rows:
            raise ValueError(
                f"sources.parquet row count {total_sources_rows} != expected {expected_rows}"
            )
        upload_file(local_sources, sources_out_uri)

    part_uris_to_verify: list[tuple[int, str]] = []
    for planned in planned_shards:
        done = export_done[planned.global_shard_index]
        part_uri = done.get("part_uri")
        if part_uri:
            part_uris_to_verify.append((planned.global_shard_index, str(part_uri)))

    verified_parts: dict[int, tuple[int, int, int]] = {}
    if part_uris_to_verify:
        with ThreadPoolExecutor(max_workers=min(16, len(part_uris_to_verify))) as pool:
            futs = [
                (g_idx, pool.submit(_verify_part_parquet, uri))
                for g_idx, uri in part_uris_to_verify
            ]
            for g_idx, fut in futs:
                verified_parts[g_idx] = fut.result()

    output_shards_manifest: list[dict[str, Any]] = []
    input_files_manifest: list[dict[str, Any]] = []
    stratum_actual: dict[str, dict[str, int]] = {}
    stratum_source: dict[str, dict[str, int]] = {}

    for planned in planned_shards:
        input_files_manifest.append(
            {
                "global_shard_index": planned.global_shard_index,
                "stratum": planned.stratum_id,
                "stratum_shard_index": planned.stratum_shard_index,
                "path": planned.path,
                "url": planned.url,
                "size_bytes": planned.size_bytes,
                "oid": planned.oid,
                "lfs_sha256": planned.lfs_sha256,
                "num_records": planned.source_num_records,
                "bp": planned.source_total_bp,
                "tokens": planned.source_total_tokens,
                "excluded_records": planned.excluded_records,
            }
        )
        src_agg = stratum_source.setdefault(
            planned.stratum_id, {"records": 0, "bp": 0, "tokens": 0, "excluded": 0}
        )
        src_agg["records"] += planned.source_num_records
        src_agg["bp"] += planned.source_total_bp
        src_agg["tokens"] += planned.source_total_tokens
        src_agg["excluded"] += planned.excluded_records

        act_agg = stratum_actual.setdefault(
            planned.stratum_id, {"records": 0, "bp": 0, "tokens": 0, "bytes": 0, "shards": 0}
        )
        done = export_done[planned.global_shard_index]
        part_uri = done.get("part_uri")
        if part_uri:
            rows, sum_bp, file_size = verified_parts[planned.global_shard_index]
            if rows != planned.selected_records or sum_bp != planned.selected_bp:
                raise ValueError(
                    f"Persisted shard {part_uri} has ({rows}, {sum_bp} bp), expected "
                    f"({planned.selected_records}, {planned.selected_bp} bp)"
                )
            tok = sum_bp + rows
            act_agg["records"] += rows
            act_agg["bp"] += sum_bp
            act_agg["tokens"] += tok
            act_agg["bytes"] += file_size
            act_agg["shards"] += 1
            output_shards_manifest.append(
                {
                    "stratum": planned.stratum_id,
                    "path": done["part_relpath"],
                    "uri": part_uri,
                    "records": rows,
                    "bp": sum_bp,
                    "tokens": tok,
                    "source_id_start": planned.source_id_start,
                    "source_id_end": planned.source_id_start + rows,
                    "file_size_bytes": file_size,
                }
            )

    total_actual_records = sum(v["records"] for v in stratum_actual.values())
    total_actual_bp = sum(v["bp"] for v in stratum_actual.values())
    total_actual_tokens = sum(v["tokens"] for v in stratum_actual.values())
    total_actual_bytes = sum(v["bytes"] for v in stratum_actual.values())
    total_source_records = sum(v["records"] for v in stratum_source.values())
    total_source_bp = sum(v["bp"] for v in stratum_source.values())
    total_source_tokens = sum(v["tokens"] for v in stratum_source.values())
    total_excluded_records = sum(v["excluded"] for v in stratum_source.values())

    active_strata = [s for s in PHASE1_STRATA if s.stratum_id in stratum_actual]
    quotas = apportion_target_tokens(int(plan["target_tokens"]), active_strata)

    strata_summary: list[dict[str, Any]] = []
    for stratum in active_strata:
        sid = stratum.stratum_id
        act = stratum_actual[sid]
        src = stratum_source[sid]
        cutoff_info = plan["cutoffs"][sid]
        strata_summary.append(
            {
                "stratum": sid,
                "display_name": STRATUM_BY_ID[sid].display_name,
                "published_weight_pct": stratum.published_weight_bps / 100.0,
                "target_share": stratum.target_share,
                "target_tokens": quotas[sid],
                "actual_share": act["tokens"] / total_actual_tokens if total_actual_tokens else 0.0,
                "records": act["records"],
                "actual_bp": act["bp"],
                "actual_tokens": act["tokens"],
                "output_shards": act["shards"],
                "parquet_bytes": act["bytes"],
                "source_total_records": src["records"],
                "source_total_bp": src["bp"],
                "source_total_tokens": src["tokens"],
                "excluded_records": src["excluded"],
                "eligible_records": int(cutoff_info["eligible_records"]),
                "eligible_bp": int(cutoff_info["eligible_bp"]),
                "eligible_tokens": int(cutoff_info["eligible_tokens"]),
                "skipped_oversized_records": int(cutoff_info["skipped_oversized_records_count"]),
            }
        )

    manifest = {
        "dataset": OPENGENOME2_DATASET,
        "revision": OPENGENOME2_REVISION,
        "split": "train",
        "selection_mode": "deterministic_hash_without_replacement",
        "savanna_tokenizer_commit": SAVANNA_TOKENIZER_COMMIT,
        "savanna_tokenizer_url": SAVANNA_TOKENIZER_URL,
        "output_prefix": output_prefix.rstrip("/"),
        "exclusion_source": plan["exclusion_source"],
        "seed": int(plan["seed"]),
        "target_tokens": int(plan["target_tokens"]),
        "published_weight_sum_pct": PUBLISHED_WEIGHT_SUM_BPS / 100.0,
        "sources_parquet": {
            "path": "sources.parquet",
            "uri": sources_out_uri,
            "records": total_sources_rows,
            "file_size_bytes": StoragePath(sources_out_uri).size(),
        },
        "totals": {
            "records": total_actual_records,
            "actual_bp": total_actual_bp,
            "actual_tokens": total_actual_tokens,
            "output_shards": len(output_shards_manifest),
            "parquet_bytes": total_actual_bytes,
            "source_total_records": total_source_records,
            "source_total_bp": total_source_bp,
            "source_total_tokens": total_source_tokens,
            "excluded_records": total_excluded_records,
            "eligible_records": int(plan["total_eligible_records"]),
            "eligible_bp": int(plan["total_eligible_bp"]),
            "eligible_tokens": int(plan["total_eligible_tokens"]),
        },
        "strata": strata_summary,
        "cutoffs": plan["cutoffs"],
        "input_files": input_files_manifest,
        "output_shards": output_shards_manifest,
    }
    manifest_uri = join_uri(output_prefix, "manifest.json")
    write_json(manifest_uri, manifest)
    logger.info(
        "Finalized sampled manifest at %s: %d records, %d bp, %d tokens",
        manifest_uri,
        total_actual_records,
        total_actual_bp,
        total_actual_tokens,
    )
    return manifest
