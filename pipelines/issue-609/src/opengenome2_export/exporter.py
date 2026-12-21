"""Distributed OpenGenome2 Phase 1 Parquet exporter using Levanter, Rigging, and PyArrow."""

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

from opengenome2_export.sampling import (
    StratumCutoff,
    plan_stratum_selection,
    selected_mask_for_shard,
)
from opengenome2_export.strata import (
    DEFAULT_SEED,
    DEFAULT_TARGET_TOKENS,
    OPENGENOME2_DATASET,
    OPENGENOME2_REVISION,
    PHASE1_STRATA,
    PUBLISHED_WEIGHT_SUM_BPS,
    STRATUM_BY_ID,
    STRATUM_INDEX_BY_ID,
    InputShard,
    apportion_target_tokens,
)
from opengenome2_export.tokenizer import (
    SAVANNA_EOD_ID,
    SAVANNA_TOKENIZER_COMMIT,
    SAVANNA_TOKENIZER_URL,
    count_reference_tokens,
    encode_savanna_bytes,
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
    selected_records: int
    selected_bp: int
    selected_tokens: int
    source_id_start: int


def _join_uri(prefix: str, *parts: str) -> str:
    clean_prefix = prefix.rstrip("/")
    clean_parts = [p.strip("/") for p in parts if p.strip("/")]
    return "/".join([clean_prefix, *clean_parts])


def _write_json(uri: str, payload: dict[str, Any]) -> None:
    dst = StoragePath(uri)
    dst.parent.mkdirs()
    dst.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _read_json(uri: str) -> dict[str, Any]:
    return json.loads(StoragePath(uri).read_text(encoding="utf-8"))


def _upload_file(local_path: Path, uri: str) -> None:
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


def _with_retry(
    operation_name: str,
    fn: Callable[[], Any],
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_delay: float = RETRY_BASE_DELAY_SECONDS,
) -> Any:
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
def _open_shard_records(shard: InputShard) -> Iterator[Iterator[dict[str, Any]]]:
    """Open one pinned shard via Levanter's ``UrlDataSource``.

    For HTTP(S) shards, downloads the shard in a single sequential GET so the
    Hugging Face resolver is hit once per shard instead of once per 5 MiB range.
    """
    if shard.url.startswith(("http://", "https://")):
        with tempfile.TemporaryDirectory() as tmpdir:
            local_path = Path(tmpdir) / Path(shard.path).name
            req = urllib.request.Request(
                shard.url, headers={"User-Agent": "marin-dna-opengenome2-export/0.1"}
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


def index_one_shard(
    shard: InputShard,
    staging_prefix: str,
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> dict[str, Any]:
    """Scan one HF shard via ``UrlDataSource`` and persist per-record byte lengths."""
    done_uri = _join_uri(staging_prefix, "index", f"{shard.global_shard_index:05d}.done.json")
    bp_uri = _join_uri(staging_prefix, "index", f"{shard.global_shard_index:05d}.bp.bin.zst")

    if StoragePath(done_uri).exists() and StoragePath(bp_uri).exists():
        logger.info(
            "Index already complete for shard %d (%s)", shard.global_shard_index, shard.path
        )
        return _read_json(done_uri)

    def _run() -> dict[str, Any]:
        bp_values = array("Q")
        total_bp = 0
        max_bp = 0
        non_ascii_records = 0

        with _open_shard_records(shard) as records:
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

        arr = np.frombuffer(bp_values, dtype="<u8")
        compressed = zstd.ZstdCompressor(level=3).compress(arr.tobytes())
        with tempfile.TemporaryDirectory() as tmpdir:
            local_bp = Path(tmpdir) / f"{shard.global_shard_index:05d}.bp.bin.zst"
            local_bp.write_bytes(compressed)
            _upload_file(local_bp, bp_uri)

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
        _write_json(done_uri, stats)
        logger.info(
            "Indexed shard %d (%s): %d records, %d bp, %d tokens",
            shard.global_shard_index,
            shard.path,
            num_records,
            total_bp,
            total_tokens,
        )
        return stats

    return _with_retry(f"index_shard({shard.path})", _run, max_retries=max_retries)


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


def _load_bp_array(staging_prefix: str, global_shard_index: int) -> np.ndarray:
    bp_uri = _join_uri(staging_prefix, "index", f"{global_shard_index:05d}.bp.bin.zst")
    compressed = StoragePath(bp_uri).read_bytes()
    raw = zstd.ZstdDecompressor().decompressobj().decompress(compressed)
    return np.frombuffer(raw, dtype="<u8").copy()


def build_selection_plan(
    shards: Sequence[InputShard],
    staging_prefix: str,
    *,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute the deterministic single-count selection plan across indexed shards."""
    index_stats: dict[int, dict[str, Any]] = {}
    missing: list[int] = []
    for shard in shards:
        done_uri = _join_uri(staging_prefix, "index", f"{shard.global_shard_index:05d}.done.json")
        if not StoragePath(done_uri).exists():
            missing.append(shard.global_shard_index)
            continue
        index_stats[shard.global_shard_index] = _read_json(done_uri)
    if missing:
        raise FileNotFoundError(
            f"Missing index stats for shards: {missing[:10]} (total {len(missing)})"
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
        cutoff, per_shard = plan_stratum_selection(
            seed=seed,
            stratum_id=stratum.stratum_id,
            stratum_index=stratum_index,
            target_tokens=quotas[stratum.stratum_id],
            shard_indices=[(s.global_shard_index, s.stratum_shard_index) for s in stratum_shards],
            load_shard_bp=lambda g_idx: _load_bp_array(staging_prefix, g_idx),
        )
        cutoffs[stratum.stratum_id] = asdict(cutoff)

        shard_by_global = {s.global_shard_index: s for s in stratum_shards}
        for global_idx, _, sel_rec, sel_bp, sel_tok in per_shard:
            shard = shard_by_global[global_idx]
            st = index_stats[global_idx]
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
                        selected_records=sel_rec,
                        selected_bp=sel_bp,
                        selected_tokens=sel_tok,
                        source_id_start=next_source_id,
                    )
                )
            )
            next_source_id += sel_rec

    plan = {
        "dataset": OPENGENOME2_DATASET,
        "revision": OPENGENOME2_REVISION,
        "seed": seed,
        "target_tokens": target_tokens,
        "published_weight_sum_bps": PUBLISHED_WEIGHT_SUM_BPS,
        "total_selected_records": next_source_id,
        "total_selected_bp": sum(c["selected_bp"] for c in cutoffs.values()),
        "total_selected_tokens": sum(c["selected_tokens"] for c in cutoffs.values()),
        "cutoffs": cutoffs,
        "shards": planned_shards,
    }
    plan_uri = _join_uri(staging_prefix, "selection_plan.json")
    _write_json(plan_uri, plan)
    logger.info(
        "Wrote selection plan to %s: %d records, %d tokens across %d shards",
        plan_uri,
        plan["total_selected_records"],
        plan["total_selected_tokens"],
        len(planned_shards),
    )
    return plan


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


def export_one_shard(
    planned: PlannedShard,
    cutoff: StratumCutoff,
    *,
    seed: int,
    staging_prefix: str,
    output_prefix: str,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> dict[str, Any]:
    """Stream one shard via ``UrlDataSource`` and write selected records to Zstd Parquet."""
    done_uri = _join_uri(staging_prefix, "export", f"{planned.global_shard_index:05d}.done.json")
    part_rel = f"data/stratum={planned.stratum_id}/part-{planned.stratum_shard_index:05d}.parquet"
    part_uri = _join_uri(output_prefix, part_rel)
    sources_uri = _join_uri(staging_prefix, "sources", f"{planned.global_shard_index:05d}.parquet")

    if StoragePath(done_uri).exists():
        existing = _read_json(done_uri)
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
        _write_json(done_uri, result)
        return result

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
    mask = selected_mask_for_shard(
        seed,
        planned.stratum_index,
        planned.stratum_shard_index,
        planned.source_num_records,
        cutoff,
    )
    if int(mask.sum()) != planned.selected_records:
        raise ValueError(
            f"Mask count {int(mask.sum())} != planned {planned.selected_records} for {planned.path}"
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
                with _open_shard_records(shard) as records:
                    for rec_idx, record in enumerate(records):
                        seen_records += 1
                        if rec_idx >= mask.shape[0]:
                            raise ValueError(
                                f"Shard {shard.path} yielded more records than indexed ({planned.source_num_records})"
                            )
                        if not mask[rec_idx]:
                            continue
                        text = record["text"]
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
                    f"Shard {shard.path} yielded {seen_records} records, expected {planned.source_num_records}"
                )
            if written_records != planned.selected_records or written_bp != planned.selected_bp:
                raise ValueError(
                    f"Shard {shard.path} mismatch: wrote ({written_records}, {written_bp} bp) vs "
                    f"planned ({planned.selected_records}, {planned.selected_bp} bp)"
                )

            _upload_file(local_part, part_uri)
            _upload_file(local_sources, sources_uri)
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
        _write_json(done_uri, result)
        logger.info(
            "Exported %s: %d records, %d tokens, %.2f MB",
            part_rel,
            written_records,
            written_bp + written_records,
            file_size / (1024 * 1024),
        )
        return result

    return _with_retry(f"export_shard({planned.path})", _run, max_retries=max_retries)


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

    plan = _read_json(_join_uri(staging_prefix, "selection_plan.json"))
    seed = int(plan["seed"])
    cutoffs = {k: StratumCutoff(**v) for k, v in plan["cutoffs"].items()}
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
                cutoffs[planned.stratum_id],
                seed=seed,
                staging_prefix=staging_prefix,
                output_prefix=output_prefix,
                max_retries=max_retries,
            )
        )
    return results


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


def finalize_export(
    staging_prefix: str,
    output_prefix: str,
) -> dict[str, Any]:
    """Assemble ``sources.parquet``, verify persisted data shards, and write ``manifest.json``."""
    plan = _read_json(_join_uri(staging_prefix, "selection_plan.json"))
    planned_shards = [PlannedShard(**entry) for entry in plan["shards"]]

    export_done: dict[int, dict[str, Any]] = {}
    missing: list[int] = []
    for planned in planned_shards:
        done_uri = _join_uri(
            staging_prefix, "export", f"{planned.global_shard_index:05d}.done.json"
        )
        if not StoragePath(done_uri).exists():
            missing.append(planned.global_shard_index)
            continue
        export_done[planned.global_shard_index] = _read_json(done_uri)
    if missing:
        raise FileNotFoundError(
            f"Missing export markers for shards: {missing[:10]} (total {len(missing)})"
        )

    sources_out_uri = _join_uri(output_prefix, "sources.parquet")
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
        _upload_file(local_sources, sources_out_uri)

    # Verify every persisted data shard directly from output_prefix in parallel.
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
            }
        )
        src_agg = stratum_source.setdefault(
            planned.stratum_id, {"records": 0, "bp": 0, "tokens": 0}
        )
        src_agg["records"] += planned.source_num_records
        src_agg["bp"] += planned.source_total_bp
        src_agg["tokens"] += planned.source_total_tokens

        act_agg = stratum_actual.setdefault(
            planned.stratum_id, {"records": 0, "bp": 0, "tokens": 0, "bytes": 0, "shards": 0}
        )
        done = export_done[planned.global_shard_index]
        part_uri = done.get("part_uri")
        if part_uri:
            rows, sum_bp, file_size = verified_parts[planned.global_shard_index]
            if rows != planned.selected_records or sum_bp != planned.selected_bp:
                raise ValueError(
                    f"Persisted shard {part_uri} has ({rows}, {sum_bp} bp), expected ({planned.selected_records}, {planned.selected_bp} bp)"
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

    active_strata = [s for s in PHASE1_STRATA if s.stratum_id in stratum_actual]
    quotas = apportion_target_tokens(int(plan["target_tokens"]), active_strata)

    strata_summary: list[dict[str, Any]] = []
    for stratum in active_strata:
        sid = stratum.stratum_id
        act = stratum_actual[sid]
        src = stratum_source[sid]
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
            }
        )

    manifest = {
        "dataset": OPENGENOME2_DATASET,
        "revision": OPENGENOME2_REVISION,
        "savanna_tokenizer_commit": SAVANNA_TOKENIZER_COMMIT,
        "savanna_tokenizer_url": SAVANNA_TOKENIZER_URL,
        "output_prefix": output_prefix.rstrip("/"),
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
        },
        "strata": strata_summary,
        "input_files": input_files_manifest,
        "output_shards": output_shards_manifest,
    }
    manifest_uri = _join_uri(output_prefix, "manifest.json")
    _write_json(manifest_uri, manifest)
    logger.info(
        "Finalized manifest at %s: %d records, %d bp, %d tokens",
        manifest_uri,
        total_actual_records,
        total_actual_bp,
        total_actual_tokens,
    )
    return manifest


def verify_savanna_comparison(
    output_prefix: str,
    *,
    samples_per_stratum: int = 2,
) -> dict[str, Any]:
    """Compare exported Parquet records against pinned HF shards and Savanna byte tokenization."""
    manifest = _read_json(_join_uri(output_prefix, "manifest.json"))
    revision = str(manifest["revision"])
    url_by_path = {str(item["path"]): str(item["url"]) for item in manifest["input_files"]}

    shards_by_stratum: dict[str, list[dict[str, Any]]] = {}
    for entry in manifest["output_shards"]:
        shards_by_stratum.setdefault(str(entry["stratum"]), []).append(entry)

    # Read sources.parquet lookup indices for selected sample source_ids.
    sample_source_ids: dict[int, tuple[str, str, int, str]] = {}
    for stratum_id, shard_entries in shards_by_stratum.items():
        first_shard = shard_entries[0]
        with StoragePath(first_shard["uri"]).open("rb") as fh:
            tbl = pq.ParquetFile(fh).read_row_group(0)
        n_rows = min(tbl.num_rows, 256)
        picks: list[int] = [0]
        if n_rows > 1 and samples_per_stratum > 1:
            # Prefer a row with lowercase or '@' stitch markers if available in early rows.
            special_idx = next(
                (
                    i
                    for i in range(1, n_rows)
                    if "@" in str(tbl.column("text")[i].as_py())
                    or any(c.islower() for c in str(tbl.column("text")[i].as_py()))
                ),
                n_rows - 1,
            )
            picks.append(special_idx)
        for idx in range(1, n_rows):
            if len(picks) >= samples_per_stratum:
                break
            if idx not in picks:
                picks.append(idx)
        picks = sorted(picks[:samples_per_stratum])
        for row_idx in picks:
            sid = int(tbl.column("source_id")[row_idx].as_py())
            text = str(tbl.column("text")[row_idx].as_py())
            bp = int(tbl.column("bp")[row_idx].as_py())
            sample_source_ids[sid] = (stratum_id, text, bp, first_shard["uri"])

    # Look up each sampled source_id in sources.parquet (download once locally for fast scan).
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

        hf_text = _with_retry(f"verify_hf_record({hf_shard_path}:{rec_idx})", _fetch_hf_text)

        if exported_text != hf_text:
            raise ValueError(f"Text mismatch at source_id={sid} ({hf_shard_path}:{rec_idx})")

        byte_ids = encode_savanna_bytes(exported_text)
        savanna_tokens = len(byte_ids) + 1  # +1 EOD (id=0)
        if exported_bp != len(byte_ids):
            raise ValueError(f"bp mismatch at source_id={sid}: {exported_bp} != {len(byte_ids)}")

        comparisons.append(
            {
                "source_id": sid,
                "stratum": stratum_id,
                "hf_shard": hf_shard_path,
                "record_index": rec_idx,
                "part_uri": part_uri,
                "text_exact_match": True,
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
        "checked_records": len(comparisons),
        "all_exact_match": all(c["text_exact_match"] for c in comparisons),
        "comparisons": comparisons,
    }
