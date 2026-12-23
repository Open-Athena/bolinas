"""Bitwise-deterministic (seed, global_step, sample_idx) Parquet streaming & MLM replay."""

import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import queue as queue_mod
import signal
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq

from marin_dna.models.bimamba_moe.tokenization import (
    EOS_TOKEN_ID,
    PAD_TOKEN_ID,
    MlmMaskedBatch,
    apply_bert_mlm_mask,
    encode_dna,
)

MASK64 = (1 << 64) - 1

PINNED_OPENGENOME2_DATASET = "arcinstitute/opengenome2"
PINNED_OPENGENOME2_REVISION = "84d2a7e690c8bb395d1f4868822dfa031ea561c6"
PINNED_PHASE1_DATA_PREFIX = (
    "s3://marin-us-east-02a/MarinDNA/data/opengenome2/phase1-300b-v1"
)
PINNED_PHASE1_TOTAL_SHARDS = 194
PINNED_PHASE1_TOTAL_RECORDS = 48_895_795
PINNED_PHASE1_TOTAL_BP = 299_923_651_217
PINNED_PHASE1_TOTAL_TOKENS = 299_972_547_012
PINNED_PHASE1_PARQUET_BYTES = 93_526_864_587
PINNED_PHASE1_MANIFEST_CANONICAL_SHA256 = (
    "dac2b49093e6a5fd6710ae5e52e261a4d462cf16bf68e9c687088a64933516e7"
)

_OUTPUT_SHARD_KEYS = frozenset(
    {
        "stratum",
        "path",
        "uri",
        "records",
        "bp",
        "tokens",
        "source_id_start",
        "source_id_end",
        "file_size_bytes",
    }
)

PHASE1_STRATA_IDS: frozenset[str] = frozenset(
    {
        "gtdb_v220_imgpr",
        "metagenomes",
        "imgvr_untagged",
        "mrna_splice_promoter",
        "mrna",
        "eukaryotic_genic_windows",
        "organelle",
        "ncrna",
        "promoters",
    }
)


def splitmix64(x: int) -> int:
    """Deterministic 64-bit SplitMix64 mixing function (matching issue-609)."""
    z = (x + 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64


def sample_seed_64(seed: int, global_step: int, sample_idx: int) -> int:
    """Derive a unique deterministic 64-bit RNG seed from (seed, global_step, sample_idx)."""
    h = splitmix64(seed)
    h = splitmix64(h ^ (global_step + 0x517CC1B727220A95))
    h = splitmix64(h ^ (sample_idx + 0x94D049BB133111EB))
    return h


@dataclass(frozen=True)
class ParquetShardInfo:
    """Metadata for a single Phase 1 Parquet shard."""

    uri: str
    stratum: str
    actual_tokens: int
    size_bytes: int
    records: int
    bp: int = 0


@dataclass(frozen=True)
class DatasetManifestInfo:
    """Validated Phase 1 manifest, inventory digests, and eligible shards."""

    shards: tuple[ParquetShardInfo, ...]
    eligible_strata: tuple[str, ...]
    manifest_sha256: str
    manifest_canonical_sha256: str
    inventory_sha256: str
    total_parquet_bytes: int
    weighting_method: str
    dataset_revision: str


def canonical_manifest_sha256(payload: dict[str, Any]) -> str:
    """Compute canonical JSON SHA-256 independent of whitespace/key ordering."""
    canon = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canon).hexdigest()


def validate_phase1_parquet_schema(schema: pa.Schema, uri: str) -> None:
    """Validate the pinned PR #610 Parquet schema: source_id:uint64, text:string, bp:uint64."""
    expected = {
        "source_id": (pa.uint64(),),
        "text": (pa.string(), pa.large_string()),
        "bp": (pa.uint64(),),
    }
    for col, allowed_types in expected.items():
        if col not in schema.names:
            raise ValueError(f"Parquet shard {uri} missing required column {col!r}")
        field_type = schema.field(col).type
        if field_type not in allowed_types:
            raise ValueError(
                f"Parquet shard {uri} column {col!r} has type {field_type}, "
                f"expected one of {allowed_types}"
            )


def _validate_phase1_manifest(
    payload: dict[str, Any], *, canonical_sha: str
) -> tuple[dict[str, int], dict[str, int], dict[str, int], dict[str, int], list[str]]:
    strata_entries = payload.get("strata")
    if not isinstance(strata_entries, list) or not strata_entries:
        raise ValueError("Phase 1 manifest.json missing non-empty 'strata' list")
    strata_tokens: dict[str, int] = {}
    strata_counts: dict[str, int] = {}
    strata_bytes: dict[str, int] = {}
    strata_records: dict[str, int] = {}
    for entry in strata_entries:
        sid = str(entry.get("stratum", ""))
        tok = int(entry.get("actual_tokens", 0))
        cnt = int(entry.get("output_shards", 0))
        p_bytes = int(entry.get("parquet_bytes", 0))
        recs = int(entry.get("records", 0))
        if not sid or tok <= 0 or cnt <= 0:
            raise ValueError(
                f"Invalid Phase 1 stratum entry in manifest.json: {entry!r}"
            )
        strata_tokens[sid] = tok
        strata_counts[sid] = cnt
        strata_bytes[sid] = p_bytes
        strata_records[sid] = recs

    missing = PHASE1_STRATA_IDS - set(strata_tokens.keys())
    if missing:
        raise ValueError(f"Phase 1 manifest.json missing strata: {sorted(missing)}")

    if payload.get("dataset") == PINNED_OPENGENOME2_DATASET:
        if canonical_sha != PINNED_PHASE1_MANIFEST_CANONICAL_SHA256:
            raise ValueError(
                f"Pinned PR #610 manifest canonical SHA-256 mismatch: {canonical_sha} != "
                f"{PINNED_PHASE1_MANIFEST_CANONICAL_SHA256}"
            )
        rev = str(payload.get("revision", ""))
        if rev != PINNED_OPENGENOME2_REVISION:
            raise ValueError(
                f"Pinned OpenGenome2 revision mismatch: got {rev!r}, "
                f"expected {PINNED_OPENGENOME2_REVISION!r}"
            )
        totals = payload.get("totals", {})
        if int(totals.get("output_shards", 0)) != PINNED_PHASE1_TOTAL_SHARDS:
            raise ValueError(
                f"Pinned Phase 1 output_shards mismatch: {totals.get('output_shards')} != {PINNED_PHASE1_TOTAL_SHARDS}"
            )
        if int(totals.get("records", 0)) != PINNED_PHASE1_TOTAL_RECORDS:
            raise ValueError(
                f"Pinned Phase 1 records mismatch: {totals.get('records')} != {PINNED_PHASE1_TOTAL_RECORDS}"
            )
        if int(totals.get("actual_bp", 0)) != PINNED_PHASE1_TOTAL_BP:
            raise ValueError(
                f"Pinned Phase 1 actual_bp mismatch: {totals.get('actual_bp')} != {PINNED_PHASE1_TOTAL_BP}"
            )
        if int(totals.get("actual_tokens", 0)) != PINNED_PHASE1_TOTAL_TOKENS:
            raise ValueError(
                f"Pinned Phase 1 actual_tokens mismatch: {totals.get('actual_tokens')} != {PINNED_PHASE1_TOTAL_TOKENS}"
            )
        if int(totals.get("parquet_bytes", 0)) != PINNED_PHASE1_PARQUET_BYTES:
            raise ValueError(
                f"Pinned Phase 1 parquet_bytes mismatch: {totals.get('parquet_bytes')} != {PINNED_PHASE1_PARQUET_BYTES}"
            )

    return (
        strata_tokens,
        strata_counts,
        strata_bytes,
        strata_records,
        sorted(strata_tokens.keys()),
    )


def _compute_inventory_sha256(shards: list[ParquetShardInfo]) -> str:
    h = hashlib.sha256()
    for s in sorted(shards, key=lambda x: x.uri):
        h.update(f"{s.uri}\t{s.stratum}\t{s.size_bytes}\t{s.actual_tokens}\n".encode())
    return h.hexdigest()


def _parse_output_shards(
    base_prefix: str,
    payload: dict[str, Any],
    *,
    canonical_sha: str,
    require_phase1_strata: bool,
) -> tuple[list[ParquetShardInfo], list[str], str]:
    entries = payload.get("output_shards")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Manifest missing non-empty 'output_shards' list")

    strata_tokens, strata_counts, strata_bytes, strata_records, strata_list = (
        _validate_phase1_manifest(payload, canonical_sha=canonical_sha)
    )
    output_prefix = str(payload.get("output_prefix", "")).rstrip("/")
    normalized_base = base_prefix.rstrip("/")

    shards: list[ParquetShardInfo] = []
    by_stratum_cnt: dict[str, int] = {s: 0 for s in strata_list}
    by_stratum_tok: dict[str, int] = {s: 0 for s in strata_list}
    by_stratum_rec: dict[str, int] = {s: 0 for s in strata_list}
    by_stratum_bytes: dict[str, int] = {s: 0 for s in strata_list}

    cur_source_id = 0
    total_bp = 0
    for idx, e in enumerate(entries):
        if not isinstance(e, dict) or not _OUTPUT_SHARD_KEYS.issubset(e.keys()):
            raise ValueError(
                f"output_shards[{idx}] missing required keys {sorted(_OUTPUT_SHARD_KEYS)}"
            )
        sid = str(e["stratum"])
        if sid not in strata_tokens:
            raise ValueError(f"output_shards[{idx}] has unknown stratum {sid!r}")
        raw_path = str(e["path"]).lstrip("/")
        row_uri = str(e["uri"])
        expected_prefix_path = f"data/stratum={sid}/"
        if not raw_path.startswith(expected_prefix_path) or not raw_path.endswith(
            ".parquet"
        ):
            raise ValueError(
                f"output_shards[{idx}] path {raw_path!r} inconsistent with stratum {sid!r}"
            )
        if output_prefix and row_uri != f"{output_prefix}/{raw_path}":
            raise ValueError(
                f"output_shards[{idx}] uri {row_uri!r} != {output_prefix}/{raw_path!r}"
            )
        if not row_uri.endswith(f"/{raw_path}"):
            raise ValueError(
                f"output_shards[{idx}] uri {row_uri!r} does not end with /{raw_path!r}"
            )

        recs = int(e["records"])
        bp = int(e["bp"])
        tok = int(e["tokens"])
        sz = int(e["file_size_bytes"])
        sid_start = int(e["source_id_start"])
        sid_end = int(e["source_id_end"])
        if recs <= 0 or bp <= 0 or tok <= 0 or sz <= 0:
            raise ValueError(
                f"output_shards[{idx}] must have positive counts/sizes, got {e!r}"
            )
        if sid_end - sid_start != recs:
            raise ValueError(
                f"output_shards[{idx}] source_id span {sid_start}..{sid_end} != records {recs}"
            )
        if sid_start != cur_source_id:
            raise ValueError(
                f"output_shards[{idx}] source_id_start {sid_start} != expected {cur_source_id}"
            )
        cur_source_id = sid_end
        if bp + recs != tok:
            raise ValueError(
                f"output_shards[{idx}] bp ({bp}) + records ({recs}) != tokens ({tok})"
            )

        # Keep base_prefix authoritative when reading from a local/fake mirror while
        # preserving exact S3 URI when base_prefix matches output_prefix.
        resolved_uri = (
            row_uri
            if normalized_base == output_prefix
            else f"{normalized_base}/{raw_path}"
        )
        shards.append(
            ParquetShardInfo(
                uri=resolved_uri,
                stratum=sid,
                actual_tokens=tok,
                size_bytes=sz,
                records=recs,
                bp=bp,
            )
        )
        by_stratum_cnt[sid] += 1
        by_stratum_tok[sid] += tok
        by_stratum_rec[sid] += recs
        by_stratum_bytes[sid] += sz
        total_bp += bp

    totals = payload.get("totals", {})
    if int(totals.get("output_shards", 0)) != len(shards):
        raise ValueError(
            f"output_shards count {len(shards)} != totals.output_shards {totals.get('output_shards')}"
        )
    if int(totals.get("actual_tokens", 0)) != sum(s.actual_tokens for s in shards):
        raise ValueError("Sum of output_shards tokens != totals.actual_tokens")
    if int(totals.get("records", 0)) != sum(s.records for s in shards):
        raise ValueError("Sum of output_shards records != totals.records")
    if int(totals.get("actual_bp", 0)) != total_bp:
        raise ValueError("Sum of output_shards bp != totals.actual_bp")
    if int(totals.get("parquet_bytes", 0)) != sum(s.size_bytes for s in shards):
        raise ValueError("Sum of output_shards file_size_bytes != totals.parquet_bytes")

    if require_phase1_strata:
        for sid in strata_list:
            if by_stratum_cnt[sid] != strata_counts[sid]:
                raise ValueError(
                    f"Stratum {sid!r} shard count {by_stratum_cnt[sid]} != {strata_counts[sid]}"
                )
            if by_stratum_tok[sid] != strata_tokens[sid]:
                raise ValueError(
                    f"Stratum {sid!r} tokens {by_stratum_tok[sid]} != {strata_tokens[sid]}"
                )
            if strata_records[sid] > 0 and by_stratum_rec[sid] != strata_records[sid]:
                raise ValueError(
                    f"Stratum {sid!r} records {by_stratum_rec[sid]} != {strata_records[sid]}"
                )
            if strata_bytes[sid] > 0 and by_stratum_bytes[sid] != strata_bytes[sid]:
                raise ValueError(
                    f"Stratum {sid!r} bytes {by_stratum_bytes[sid]} != {strata_bytes[sid]}"
                )

    shards.sort(key=lambda s: s.uri)
    return shards, strata_list, "manifest_per_shard_exact_tokens"


def _parse_shards_list(
    base_prefix: str, entries: list[dict[str, Any]]
) -> list[ParquetShardInfo]:
    shards: list[ParquetShardInfo] = []
    for e in entries:
        tok = int(e.get("actual_tokens", e.get("actual_bp", 0)))
        if tok <= 0:
            raise ValueError(f"Shard entry missing positive actual_tokens: {e!r}")
        raw_path = str(e["path"])
        uri = (
            raw_path
            if raw_path.startswith(("s3://", "/"))
            else f"{base_prefix}/{raw_path}"
        )
        size_bytes = int(e.get("size_bytes", e.get("file_size_bytes", 0)))
        if size_bytes <= 0 and not uri.startswith("s3://"):
            size_bytes = Path(uri).stat().st_size
        shards.append(
            ParquetShardInfo(
                uri=uri,
                stratum=str(e["stratum"]),
                actual_tokens=tok,
                size_bytes=size_bytes,
                records=int(e["records"]),
            )
        )
    shards.sort(key=lambda s: s.uri)
    return shards


def load_dataset_manifest(
    data_prefix: str,
    *,
    require_phase1_strata: bool = True,
    require_pinned_export: bool = False,
) -> DatasetManifestInfo:
    """Load and validate Phase 1 manifest, exact inventory digest, and per-shard tokens."""
    normalized = data_prefix.rstrip("/")
    if require_pinned_export and normalized != PINNED_PHASE1_DATA_PREFIX:
        raise ValueError(
            f"Acceptance mode requires pinned data prefix {PINNED_PHASE1_DATA_PREFIX!r}, "
            f"got {normalized!r}"
        )
    if normalized.startswith("s3://"):
        from rigging.filesystem.storage_path import StoragePath

        manifest_path = StoragePath(f"{normalized}/manifest.json")
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Missing manifest.json at {normalized}/manifest.json"
            )
        raw_manifest = manifest_path.read_text()
    else:
        manifest_file = Path(normalized) / "manifest.json"
        if not manifest_file.exists():
            raise FileNotFoundError(f"Missing manifest.json at {manifest_file}")
        raw_manifest = manifest_file.read_text(encoding="utf-8")

    manifest_sha = hashlib.sha256(raw_manifest.encode("utf-8")).hexdigest()
    payload = json.loads(raw_manifest)
    canonical_sha = canonical_manifest_sha256(payload)

    if require_pinned_export:
        if payload.get("dataset") != PINNED_OPENGENOME2_DATASET:
            raise ValueError(
                f"Pinned export requires dataset {PINNED_OPENGENOME2_DATASET!r}, "
                f"got {payload.get('dataset')!r}"
            )
        if canonical_sha != PINNED_PHASE1_MANIFEST_CANONICAL_SHA256:
            raise ValueError(
                f"Pinned manifest canonical SHA-256 mismatch: {canonical_sha} != "
                f"{PINNED_PHASE1_MANIFEST_CANONICAL_SHA256}"
            )
        if (
            str(payload.get("output_prefix", "")).rstrip("/")
            != PINNED_PHASE1_DATA_PREFIX
        ):
            raise ValueError("Pinned manifest output_prefix mismatch")

    if "output_shards" in payload:
        shards, strata_list, weighting = _parse_output_shards(
            normalized,
            payload,
            canonical_sha=canonical_sha,
            require_phase1_strata=require_phase1_strata,
        )
    elif "shards" in payload:
        if payload.get("dataset") == PINNED_OPENGENOME2_DATASET:
            raise ValueError(
                "Pinned OpenGenome2 manifest must use exact top-level 'output_shards'"
            )
        shards = _parse_shards_list(normalized, payload["shards"])
        strata_list = sorted({s.stratum for s in shards})
        weighting = "manifest_per_shard_tokens"
        if require_phase1_strata:
            missing = PHASE1_STRATA_IDS - set(strata_list)
            if missing:
                raise ValueError(f"Manifest missing Phase 1 strata: {sorted(missing)}")
    else:
        raise ValueError(
            "Manifest missing top-level 'output_shards' (or generic test 'shards')"
        )

    return DatasetManifestInfo(
        shards=tuple(shards),
        eligible_strata=tuple(strata_list),
        manifest_sha256=manifest_sha,
        manifest_canonical_sha256=canonical_sha,
        inventory_sha256=_compute_inventory_sha256(shards),
        total_parquet_bytes=sum(s.size_bytes for s in shards),
        weighting_method=weighting,
        dataset_revision=str(payload.get("revision", "")),
    )


def load_shard_manifest(
    data_prefix: str, *, require_phase1_strata: bool = True
) -> tuple[list[ParquetShardInfo], list[str]]:
    """Convenience wrapper returning ``(shards, eligible_strata)``."""
    info = load_dataset_manifest(
        data_prefix, require_phase1_strata=require_phase1_strata
    )
    return list(info.shards), list(info.eligible_strata)


_DEFAULT_LOCAL_CACHE_MAX_BYTES = 6 * 1024 * 1024 * 1024
_CACHE_UTIME_MIN_INTERVAL_S = 30.0
_CACHE_EVICT_PROTECT_AGE_S = 10.0

_RowGroupEntry = tuple[pa.Array, np.ndarray | None, memoryview | None, int, Any]


def _extract_string_array_views(arr: pa.Array, owner: Any = None) -> _RowGroupEntry:
    offsets: np.ndarray | None = None
    values_mv: memoryview | None = None
    if arr.null_count == 0 and (
        pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type)
    ):
        bufs = arr.buffers()
        if len(bufs) >= 3 and bufs[1] is not None and bufs[2] is not None:
            off_dtype = np.int64 if pa.types.is_large_string(arr.type) else np.int32
            offsets = np.frombuffer(bufs[1], dtype=off_dtype)
            values_mv = memoryview(bufs[2])
    return (arr, offsets, values_mv, int(arr.offset), owner)


def _stratum_salt_64(stratum: str) -> int:
    digest = hashlib.sha256(stratum.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _shard_cache_key(shard: ParquetShardInfo) -> str:
    raw = f"{shard.uri}\0{shard.size_bytes}\0{shard.records}".encode()
    return hashlib.sha256(raw).hexdigest()[:24]


def _maybe_evict_disk_cache(
    cache_dir: Path,
    *,
    max_bytes: int,
    protect_path: Path,
) -> None:
    if max_bytes <= 0:
        return
    lock_path = cache_dir / ".evict.lock"
    try:
        with lock_path.open("a+", encoding="utf-8") as lock_fh:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            try:
                now = time.time()
                entries: list[tuple[float, int, Path]] = []
                total_bytes = 0
                for p in cache_dir.glob("*.arrow"):
                    try:
                        st = p.stat()
                    except FileNotFoundError:
                        continue
                    total_bytes += st.st_size
                    entries.append((st.st_mtime, st.st_size, p))
                if total_bytes <= max_bytes:
                    return
                target_bytes = int(max_bytes * 0.85)
                entries.sort(key=lambda item: item[0])
                for mtime, sz, path in entries:
                    if total_bytes <= target_bytes:
                        break
                    if (
                        path == protect_path
                        or (now - mtime) < _CACHE_EVICT_PROTECT_AGE_S
                    ):
                        continue
                    try:
                        path.unlink()
                        total_bytes -= sz
                    except OSError:
                        continue
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        return


class _SharedRowGroupStore:
    """Thread-safe RAM + optional node-shared Arrow IPC mmap cache for Parquet row groups."""

    def __init__(
        self,
        *,
        validate_schema: bool = True,
        max_ram_entries: int = 24,
        local_cache_dir: Path | None = None,
        local_cache_max_bytes: int = _DEFAULT_LOCAL_CACHE_MAX_BYTES,
    ) -> None:
        self._validate_schema = validate_schema
        self._max_ram_entries = max(1, int(max_ram_entries))
        self._local_cache_dir = local_cache_dir
        self._local_cache_max_bytes = int(local_cache_max_bytes)

        self._lock = threading.Lock()
        self._key_locks: dict[str, threading.Lock] = {}
        self._num_rgs_cache: dict[str, int] = {}
        self._rg_cache: OrderedDict[tuple[str, int], _RowGroupEntry] = OrderedDict()
        self._pf_tls = threading.local()
        self._pf_handles_lock = threading.Lock()
        self._all_pf_caches: list[OrderedDict[str, tuple[pq.ParquetFile, Any]]] = []
        self._validated_uris: set[str] = set()

        if self._local_cache_dir is not None:
            self._local_cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_key_lock(self, key: str) -> threading.Lock:
        with self._lock:
            lock = self._key_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._key_locks[key] = lock
            return lock

    def _thread_pf_cache(self) -> OrderedDict[str, tuple[pq.ParquetFile, Any]]:
        cache: OrderedDict[str, tuple[pq.ParquetFile, Any]] | None = getattr(
            self._pf_tls, "pf_cache", None
        )
        if cache is None:
            cache = OrderedDict()
            self._pf_tls.pf_cache = cache
            with self._pf_handles_lock:
                self._all_pf_caches.append(cache)
        return cache

    def _open_parquet(self, uri: str) -> pq.ParquetFile:
        pf_cache = self._thread_pf_cache()
        cached = pf_cache.get(uri)
        if cached is not None:
            pf_cache.move_to_end(uri)
            return cached[0]
        open_file: Any = None
        if uri.startswith("s3://"):
            from rigging.filesystem.storage_path import StoragePath

            open_file = StoragePath(uri).open("rb")
            handle = open_file.__enter__()
            try:
                pf = pq.ParquetFile(handle, pre_buffer=True)
            except Exception:
                open_file.__exit__(None, None, None)
                raise
        else:
            pf = pq.ParquetFile(uri)
        try:
            if self._validate_schema and uri not in self._validated_uris:
                validate_phase1_parquet_schema(pf.schema_arrow, uri)
                self._validated_uris.add(uri)
        except Exception:
            if open_file is not None:
                open_file.__exit__(None, None, None)
            raise
        pf_cache[uri] = (pf, open_file)
        if len(pf_cache) > 32:
            _, (_evicted_pf, evicted_open_file) = pf_cache.popitem(last=False)
            if evicted_open_file is not None:
                evicted_open_file.__exit__(None, None, None)
        return pf

    def _use_disk_cache(self, shard: ParquetShardInfo) -> bool:
        return self._local_cache_dir is not None and shard.uri.startswith("s3://")

    def get_num_row_groups(self, shard: ParquetShardInfo) -> int:
        with self._lock:
            cached = self._num_rgs_cache.get(shard.uri)
            if cached is not None:
                return cached

        key_lock = self._get_key_lock(f"meta:{shard.uri}")
        with key_lock:
            with self._lock:
                cached = self._num_rgs_cache.get(shard.uri)
                if cached is not None:
                    return cached

            if self._use_disk_cache(shard):
                assert self._local_cache_dir is not None
                skey = _shard_cache_key(shard)
                meta_path = self._local_cache_dir / f"{skey}.meta.json"
                if meta_path.exists():
                    try:
                        payload = json.loads(meta_path.read_text(encoding="utf-8"))
                        if not self._validate_schema or bool(
                            payload.get("schema_valid", False)
                        ):
                            num_rgs = max(1, int(payload["num_row_groups"]))
                            with self._lock:
                                self._num_rgs_cache[shard.uri] = num_rgs
                            return num_rgs
                    except (OSError, ValueError, KeyError):
                        pass

                lock_path = self._local_cache_dir / f"{skey}.meta.lock"
                with lock_path.open("a+", encoding="utf-8") as lock_fh:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                    try:
                        if meta_path.exists():
                            try:
                                payload = json.loads(
                                    meta_path.read_text(encoding="utf-8")
                                )
                                if not self._validate_schema or bool(
                                    payload.get("schema_valid", False)
                                ):
                                    num_rgs = max(1, int(payload["num_row_groups"]))
                                    with self._lock:
                                        self._num_rgs_cache[shard.uri] = num_rgs
                                    return num_rgs
                            except (OSError, ValueError, KeyError):
                                pass
                        pf = self._open_parquet(shard.uri)
                        num_rgs = max(1, int(pf.num_row_groups))
                        tmp = (
                            self._local_cache_dir
                            / f"{skey}.meta.tmp.{os.getpid()}.{threading.get_ident()}"
                        )
                        try:
                            tmp.write_text(
                                json.dumps(
                                    {
                                        "num_row_groups": num_rgs,
                                        "schema_valid": bool(self._validate_schema),
                                    }
                                ),
                                encoding="utf-8",
                            )
                            os.replace(tmp, meta_path)
                        except OSError:
                            tmp.unlink(missing_ok=True)
                    finally:
                        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                with self._lock:
                    self._num_rgs_cache[shard.uri] = num_rgs
                return num_rgs

            pf = self._open_parquet(shard.uri)
            num_rgs = max(1, int(pf.num_row_groups))
            with self._lock:
                self._num_rgs_cache[shard.uri] = num_rgs
            return num_rgs

    def _open_mmap_arrow(self, arrow_path: Path) -> _RowGroupEntry:
        try:
            st = arrow_path.stat()
            if (time.time() - st.st_mtime) > _CACHE_UTIME_MIN_INTERVAL_S:
                os.utime(arrow_path, None)
        except OSError:
            pass
        mmap_fh = pa.memory_map(str(arrow_path), "r")
        reader = pa_ipc.open_file(mmap_fh)
        arr = reader.read_all().column("text").combine_chunks()
        return _extract_string_array_views(arr, owner=mmap_fh)

    def read_row_group(self, shard: ParquetShardInfo, rg_idx: int) -> _RowGroupEntry:
        cache_key = (shard.uri, rg_idx)
        with self._lock:
            cached = self._rg_cache.get(cache_key)
            if cached is not None:
                self._rg_cache.move_to_end(cache_key)
                return cached

        key_lock = self._get_key_lock(f"rg:{shard.uri}:{rg_idx}")
        with key_lock:
            with self._lock:
                cached = self._rg_cache.get(cache_key)
                if cached is not None:
                    self._rg_cache.move_to_end(cache_key)
                    return cached

            entry: _RowGroupEntry
            if self._use_disk_cache(shard):
                assert self._local_cache_dir is not None
                skey = _shard_cache_key(shard)
                arrow_path = self._local_cache_dir / f"{skey}_rg{rg_idx:05d}.arrow"
                try:
                    entry = self._open_mmap_arrow(arrow_path)
                except (FileNotFoundError, OSError, pa.ArrowInvalid):
                    entry = self._fetch_and_cache_rg(shard, rg_idx, arrow_path)
            else:
                pf = self._open_parquet(shard.uri)
                # use_threads=False avoids PyArrow spawning internal threads per worker.
                table = pf.read_row_group(rg_idx, columns=["text"], use_threads=False)
                arr = table.column("text").combine_chunks()
                entry = _extract_string_array_views(arr)

            with self._lock:
                self._rg_cache[cache_key] = entry
                self._rg_cache.move_to_end(cache_key)
                while len(self._rg_cache) > self._max_ram_entries:
                    # Drop the cache reference only; let Python GC close mmap_fh once
                    # all concurrent readers release zero-copy views into the mapping.
                    self._rg_cache.popitem(last=False)
            return entry

    def _fetch_and_cache_rg(
        self, shard: ParquetShardInfo, rg_idx: int, arrow_path: Path
    ) -> _RowGroupEntry:
        assert self._local_cache_dir is not None
        skey = _shard_cache_key(shard)
        lock_path = self._local_cache_dir / f"{skey}_rg{rg_idx:05d}.lock"
        entry: _RowGroupEntry
        with lock_path.open("a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                if arrow_path.exists():
                    try:
                        return self._open_mmap_arrow(arrow_path)
                    except (OSError, pa.ArrowInvalid):
                        arrow_path.unlink(missing_ok=True)
                pf = self._open_parquet(shard.uri)
                table = pf.read_row_group(rg_idx, columns=["text"], use_threads=False)
                tmp_path = (
                    self._local_cache_dir
                    / f"{skey}_rg{rg_idx:05d}.tmp.{os.getpid()}.{threading.get_ident()}"
                )
                try:
                    with (
                        pa.OSFile(str(tmp_path), "wb") as sink,
                        pa_ipc.new_file(sink, table.schema) as writer,
                    ):
                        writer.write_table(table)
                    os.replace(tmp_path, arrow_path)
                except Exception:
                    tmp_path.unlink(missing_ok=True)
                    raise
                # Map before releasing flock and before eviction so concurrent unlinks
                # keep the open inode valid.
                entry = self._open_mmap_arrow(arrow_path)
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        _maybe_evict_disk_cache(
            self._local_cache_dir,
            max_bytes=self._local_cache_max_bytes,
            protect_path=arrow_path,
        )
        return entry

    def close(self) -> None:
        with self._pf_handles_lock:
            for pf_cache in self._all_pf_caches:
                for _pf, open_file in pf_cache.values():
                    if open_file is not None:
                        open_file.__exit__(None, None, None)
                pf_cache.clear()
            self._all_pf_caches.clear()
        with self._lock:
            self._rg_cache.clear()


class DeterministicParquetSampler:
    """World-size-invariant, restart-invariant mixed-strata deterministic DNA MLM sampler."""

    def __init__(
        self,
        shards: list[ParquetShardInfo] | tuple[ParquetShardInfo, ...],
        *,
        seed: int = 42,
        seq_len: int = 8192,
        steps_per_shard: int = 64,
        mask_prob: float = 0.15,
        rc_prob: float = 0.50,
        validate_schema: bool = True,
        local_cache_dir: Path | str | None = None,
        local_cache_max_bytes: int = _DEFAULT_LOCAL_CACHE_MAX_BYTES,
        _shared_store: _SharedRowGroupStore | None = None,
    ) -> None:
        if not shards:
            raise ValueError("shards must be non-empty")
        self.shards = list(shards)
        self.seed = seed
        self.seq_len = seq_len
        self.steps_per_shard = max(1, steps_per_shard)
        self.mask_prob = mask_prob
        self.rc_prob = rc_prob
        self.validate_schema = validate_schema

        by_stratum: dict[str, list[ParquetShardInfo]] = {}
        for s in self.shards:
            by_stratum.setdefault(s.stratum, []).append(s)

        self._strata: tuple[str, ...] = tuple(sorted(by_stratum.keys()))
        self._stratum_shards: dict[str, tuple[ParquetShardInfo, ...]] = {}
        self._stratum_shard_cdfs: dict[str, np.ndarray] = {}
        self._stratum_salts: dict[str, int] = {}
        stratum_totals: list[int] = []

        for stratum in self._strata:
            s_shards = tuple(sorted(by_stratum[stratum], key=lambda item: item.uri))
            self._stratum_shards[stratum] = s_shards
            s_weights = np.array(
                [max(1, item.actual_tokens) for item in s_shards], dtype=np.float64
            )
            self._stratum_shard_cdfs[stratum] = np.cumsum(s_weights) / float(
                np.sum(s_weights)
            )
            self._stratum_salts[stratum] = _stratum_salt_64(stratum)
            stratum_totals.append(int(np.sum(s_weights)))

        st_weights = np.array(stratum_totals, dtype=np.float64)
        self._stratum_cdf = np.cumsum(st_weights) / float(np.sum(st_weights))
        self._strata_by_priority: tuple[str, ...] = tuple(
            s
            for s, _w in sorted(
                zip(self._strata, stratum_totals, strict=True),
                key=lambda item: item[1],
                reverse=True,
            )
        )

        self._owns_store = _shared_store is None
        self._store = (
            _shared_store
            if _shared_store is not None
            else _SharedRowGroupStore(
                validate_schema=validate_schema,
                max_ram_entries=max(24, len(self._strata) * 2 + 4),
                local_cache_dir=(
                    Path(local_cache_dir) if local_cache_dir is not None else None
                ),
                local_cache_max_bytes=local_cache_max_bytes,
            )
        )
        self.touched_shards: set[str] = set()
        self.touched_strata: set[str] = set()

    def close(self) -> None:
        """Close cached open Parquet/StoragePath handles and memory maps."""
        if self._owns_store:
            self._store.close()

    def _slice_row_text(
        self,
        entry: _RowGroupEntry,
        row_idx: int,
        *,
        start: int,
        length: int,
    ) -> str:
        arr, offsets, values_mv, arr_offset, _owner = entry
        if offsets is not None and values_mv is not None:
            b_start = int(offsets[row_idx + arr_offset])
            b_end = int(offsets[row_idx + arr_offset + 1])
            s0 = b_start + start
            s1 = min(b_end, s0 + length)
            try:
                return bytes(values_mv[s0:s1]).decode("ascii")
            except UnicodeDecodeError:
                pass
        full = str(arr[row_idx].as_py())
        return full[start : start + length]

    def _row_byte_len(
        self,
        entry: _RowGroupEntry,
        row_idx: int,
    ) -> int:
        arr, offsets, values_mv, arr_offset, _owner = entry
        if offsets is not None and values_mv is not None:
            return int(offsets[row_idx + arr_offset + 1]) - int(
                offsets[row_idx + arr_offset]
            )
        return len(str(arr[row_idx].as_py()))

    def _stratum_for_sample(self, global_step: int, sample_idx: int) -> str:
        if len(self._strata) == 1:
            return self._strata[0]
        s64 = sample_seed_64(self.seed, global_step, sample_idx)
        h = splitmix64(s64 ^ 0xB7E151628AED2A6B)
        u = (h >> 11) * (1.0 / float(1 << 53))
        idx = int(np.searchsorted(self._stratum_cdf, u, side="right"))
        idx = min(idx, len(self._strata) - 1)
        return self._strata[idx]

    def _shard_for_stratum_block(self, stratum: str, block_id: int) -> ParquetShardInfo:
        s_shards = self._stratum_shards[stratum]
        if len(s_shards) == 1:
            return s_shards[0]
        salt = self._stratum_salts[stratum]
        h = splitmix64(self.seed ^ salt ^ splitmix64(block_id + 0x243F6A8885A308D3))
        u = (h >> 11) * (1.0 / float(1 << 53))
        idx = int(np.searchsorted(self._stratum_shard_cdfs[stratum], u, side="right"))
        idx = min(idx, len(s_shards) - 1)
        return s_shards[idx]

    def _rg_idx_for_stratum_block(
        self, stratum: str, block_id: int, num_rgs: int
    ) -> int:
        if num_rgs <= 1:
            return 0
        salt = self._stratum_salts[stratum]
        h = splitmix64(self.seed ^ salt ^ splitmix64(block_id + 0x13198A2E03707344))
        return int(h % num_rgs)

    def prewarm_stratum_block(self, stratum: str, block_id: int) -> None:
        """Load the active row group for ``(stratum, block_id)`` into shared cache."""
        shard = self._shard_for_stratum_block(stratum, block_id)
        num_rgs = self._store.get_num_row_groups(shard)
        rg_idx = self._rg_idx_for_stratum_block(stratum, block_id, num_rgs)
        self._store.read_row_group(shard, rg_idx)

    def _sample_sequence_with_meta(
        self, global_step: int, sample_idx: int
    ) -> tuple[np.ndarray, np.ndarray, str, str]:
        stratum = self._stratum_for_sample(global_step, sample_idx)
        block_id = global_step // self.steps_per_shard
        shard = self._shard_for_stratum_block(stratum, block_id)
        self.touched_shards.add(shard.uri)
        self.touched_strata.add(shard.stratum)

        num_rgs = self._store.get_num_row_groups(shard)
        rg_idx = self._rg_idx_for_stratum_block(stratum, block_id, num_rgs)
        rg_entry = self._store.read_row_group(shard, rg_idx)
        num_rows = len(rg_entry[0])
        if num_rows == 0:
            return (
                np.full(self.seq_len, PAD_TOKEN_ID, dtype=np.int64),
                np.zeros(self.seq_len, dtype=bool),
                shard.uri,
                shard.stratum,
            )

        s64 = sample_seed_64(self.seed, global_step, sample_idx)
        row_idx = int(splitmix64(s64 ^ 0xA4093822299F31D0) % num_rows)
        first_len = self._row_byte_len(rg_entry, row_idx)
        if first_len >= self.seq_len:
            max_offset = first_len - self.seq_len
            offset = int(splitmix64(s64 ^ 0x082EFA98EC4E6C89) % (max_offset + 1))
            window = self._slice_row_text(
                rg_entry, row_idx, start=offset, length=self.seq_len
            )
            encoded = encode_dna(window)
            return encoded.input_ids, encoded.is_lowercase, shard.uri, shard.stratum

        ids_parts: list[np.ndarray] = []
        lower_parts: list[np.ndarray] = []
        remaining = self.seq_len
        cur = row_idx
        while remaining > 0:
            rec_text = self._slice_row_text(
                rg_entry, cur % num_rows, start=0, length=remaining
            )
            enc = encode_dna(rec_text)
            if len(enc.input_ids) > 0:
                ids_parts.append(enc.input_ids)
                lower_parts.append(enc.is_lowercase)
                remaining -= len(enc.input_ids)
            if remaining > 0:
                ids_parts.append(np.array([EOS_TOKEN_ID], dtype=np.int64))
                lower_parts.append(np.array([False], dtype=bool))
                remaining -= 1
            cur += 1

        return (
            np.concatenate(ids_parts)[: self.seq_len],
            np.concatenate(lower_parts)[: self.seq_len],
            shard.uri,
            shard.stratum,
        )

    def sample_sequence(
        self, global_step: int, sample_idx: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Deterministically extract and tokenize one ``seq_len`` window for (step, sample_idx)."""
        ids, lower, _uri, _stratum = self._sample_sequence_with_meta(
            global_step, sample_idx
        )
        return ids, lower

    def sample_batch_with_meta(
        self,
        global_step: int,
        sample_indices: list[int] | range,
    ) -> tuple[MlmMaskedBatch, tuple[str, ...], tuple[str, ...]]:
        """Build a deterministic mixed-strata BERT MLM batch plus touched shard/stratum metadata."""
        raw_ids: list[np.ndarray] = []
        raw_lower: list[np.ndarray] = []
        step_shards: set[str] = set()
        step_strata: set[str] = set()
        for s_idx in sample_indices:
            seq_ids, seq_lower, s_uri, s_stratum = self._sample_sequence_with_meta(
                global_step, int(s_idx)
            )
            raw_ids.append(seq_ids)
            raw_lower.append(seq_lower)
            step_shards.add(s_uri)
            step_strata.add(s_stratum)

        batch_ids = np.stack(raw_ids, axis=0)
        batch_lower = np.stack(raw_lower, axis=0)

        out_ids = np.empty_like(batch_ids)
        out_labels = np.empty_like(batch_ids)
        out_lower = np.empty_like(batch_lower)
        out_attn = np.empty_like(batch_lower)
        out_rc = np.empty(len(sample_indices), dtype=bool)

        for i, s_idx in enumerate(sample_indices):
            rng = np.random.default_rng(
                sample_seed_64(self.seed ^ 0x452821E638D01377, global_step, int(s_idx))
            )
            masked_one = apply_bert_mlm_mask(
                batch_ids[i : i + 1],
                batch_lower[i : i + 1],
                rng=rng,
                mask_prob=self.mask_prob,
                rc_prob=self.rc_prob,
            )
            out_ids[i] = masked_one.input_ids[0]
            out_labels[i] = masked_one.labels[0]
            out_lower[i] = masked_one.is_lowercase[0]
            out_attn[i] = masked_one.attention_mask[0]
            out_rc[i] = bool(masked_one.is_rc[0])

        return (
            MlmMaskedBatch(
                input_ids=out_ids,
                labels=out_labels,
                is_lowercase=out_lower,
                attention_mask=out_attn,
                is_rc=out_rc,
            ),
            tuple(sorted(step_shards)),
            tuple(sorted(step_strata)),
        )

    def sample_batch(
        self,
        global_step: int,
        sample_indices: list[int] | range,
    ) -> MlmMaskedBatch:
        """Build a deterministic BERT MLM batch for the requested global sample indices."""
        batch, _shards, _strata = self.sample_batch_with_meta(
            global_step, sample_indices
        )
        return batch


def _pack_batch_for_ipc(batch: MlmMaskedBatch) -> tuple[Any, ...]:
    """Pack MlmMaskedBatch into compact arrays (int8 when lossless) for fast IPC."""
    in_min = int(batch.input_ids.min()) if batch.input_ids.size else 0
    in_max = int(batch.input_ids.max()) if batch.input_ids.size else 0
    lb_min = int(batch.labels.min()) if batch.labels.size else 0
    lb_max = int(batch.labels.max()) if batch.labels.size else 0
    compact = -128 <= in_min <= in_max <= 127 and -128 <= lb_min <= lb_max <= 127
    if compact:
        return (
            True,
            batch.input_ids.astype(np.int8, copy=False),
            batch.labels.astype(np.int8, copy=False),
            batch.is_lowercase,
            batch.attention_mask,
            batch.is_rc,
        )
    return (
        False,
        batch.input_ids,
        batch.labels,
        batch.is_lowercase,
        batch.attention_mask,
        batch.is_rc,
    )


def _unpack_batch_from_ipc(packed: tuple[Any, ...]) -> MlmMaskedBatch:
    compact, ids, labels, is_lower, attn, is_rc = packed
    if compact:
        return MlmMaskedBatch(
            input_ids=ids.astype(np.int64),
            labels=labels.astype(np.int64),
            is_lowercase=is_lower,
            attention_mask=attn,
            is_rc=is_rc,
        )
    return MlmMaskedBatch(
        input_ids=ids,
        labels=labels,
        is_lowercase=is_lower,
        attention_mask=attn,
        is_rc=is_rc,
    )


def _prefetch_subprocess_main(
    shards: tuple[ParquetShardInfo, ...],
    start_step: int,
    end_step: int,
    sample_indices: list[int],
    seed: int,
    seq_len: int,
    steps_per_shard: int,
    mask_prob: float,
    rc_prob: float,
    validate_schema: bool,
    num_workers: int,
    prefetch_steps: int,
    local_cache_dir: str | None,
    local_cache_max_bytes: int,
    out_queue: Any,
    stop_event: Any,
) -> None:
    """Dedicated spawn child process running threaded S3/Parquet prefetch outside main GIL."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    inner: PrefetchingParquetLoader | None = None
    cur_step = start_step
    try:
        inner = PrefetchingParquetLoader(
            shards,
            start_step=start_step,
            end_step=end_step,
            sample_indices=sample_indices,
            seed=seed,
            seq_len=seq_len,
            steps_per_shard=steps_per_shard,
            mask_prob=mask_prob,
            rc_prob=rc_prob,
            validate_schema=validate_schema,
            num_workers=num_workers,
            prefetch_steps=prefetch_steps,
            local_cache_dir=local_cache_dir,
            local_cache_max_bytes=local_cache_max_bytes,
            use_subprocess=False,
        )
        for step in range(start_step, end_step):
            cur_step = step
            if stop_event.is_set():
                break
            batch, step_shards, step_strata = inner._next_batch_with_meta(step)
            msg: tuple[Any, ...] = (
                "ok",
                step,
                _pack_batch_for_ipc(batch),
                step_shards,
                step_strata,
            )
            while not stop_event.is_set():
                try:
                    out_queue.put(msg, timeout=0.2)
                    break
                except queue_mod.Full:
                    continue
    except Exception as exc:  # noqa: BLE001 - forward worker exceptions across IPC queue
        err_msg: tuple[Any, ...] = ("err", cur_step, type(exc).__name__, str(exc))
        while not stop_event.is_set():
            try:
                out_queue.put(err_msg, timeout=0.2)
                break
            except queue_mod.Full:
                continue
    finally:
        if inner is not None:
            inner.close(wait=False)
        if stop_event.is_set():
            out_queue.cancel_join_thread()


class PrefetchingParquetLoader:
    """Bounded multi-threaded (optionally out-of-process) deterministic prefetch loader.

    Shares a single in-process row-group store (and optional node-shared Arrow IPC
    mmap disk cache) across worker threads, asynchronously pre-warms upcoming stratum
    blocks so cross-region S3 fetches overlap with GPU compute, and keeps batches
    bitwise-identical to ``DeterministicParquetSampler``.
    """

    def __init__(
        self,
        shards: list[ParquetShardInfo] | tuple[ParquetShardInfo, ...],
        *,
        start_step: int,
        end_step: int,
        sample_indices: list[int] | range,
        seed: int = 42,
        seq_len: int = 8192,
        steps_per_shard: int = 64,
        mask_prob: float = 0.15,
        rc_prob: float = 0.50,
        validate_schema: bool = True,
        num_workers: int = 4,
        prefetch_steps: int = 8,
        local_cache_dir: Path | str | None = None,
        local_cache_max_bytes: int = _DEFAULT_LOCAL_CACHE_MAX_BYTES,
        use_subprocess: bool = False,
    ) -> None:
        self._shards = tuple(shards)
        self._start_step = start_step
        self._end_step = end_step
        self._sample_indices = list(sample_indices)
        self._seed = seed
        self._seq_len = seq_len
        self._steps_per_shard = max(1, steps_per_shard)
        self._mask_prob = mask_prob
        self._rc_prob = rc_prob
        self._validate_schema = validate_schema
        self._num_workers = max(0, int(num_workers))
        self._prefetch_steps = max(0, int(prefetch_steps))
        self._local_cache_dir = (
            str(local_cache_dir) if local_cache_dir is not None else None
        )
        self._local_cache_max_bytes = int(local_cache_max_bytes)
        self._use_subprocess = bool(use_subprocess)

        self.touched_shards: set[str] = set()
        self.touched_strata: set[str] = set()

        self._tls = threading.local()
        self._shared_store: _SharedRowGroupStore | None = None
        self._template_sampler: DeterministicParquetSampler | None = None
        self._sync_sampler: DeterministicParquetSampler | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._prewarm_executor: ThreadPoolExecutor | None = None
        self._prewarmed_blocks: set[int] = set()
        self._prewarm_futures: deque[Future[None]] = deque()
        self._queue: deque[
            tuple[int, Future[tuple[MlmMaskedBatch, tuple[str, ...], tuple[str, ...]]]]
        ] = deque()
        self._next_submit_step = start_step
        self._proc: Any = None
        self._ipc_queue: Any = None
        self._stop_event: Any = None
        self._terminal_error: tuple[int, str, str] | None = None
        self._closed = False

        if self._num_workers > 0 and self._prefetch_steps > 0 and start_step < end_step:
            if self._use_subprocess:
                ctx = mp.get_context("spawn")
                self._ipc_queue = ctx.Queue(maxsize=self._prefetch_steps)
                self._stop_event = ctx.Event()
                self._proc = ctx.Process(
                    target=_prefetch_subprocess_main,
                    args=(
                        self._shards,
                        self._start_step,
                        self._end_step,
                        self._sample_indices,
                        self._seed,
                        self._seq_len,
                        self._steps_per_shard,
                        self._mask_prob,
                        self._rc_prob,
                        self._validate_schema,
                        self._num_workers,
                        self._prefetch_steps,
                        self._local_cache_dir,
                        self._local_cache_max_bytes,
                        self._ipc_queue,
                        self._stop_event,
                    ),
                    daemon=True,
                )
                self._proc.start()
            else:
                num_strata = len({s.stratum for s in self._shards})
                self._shared_store = _SharedRowGroupStore(
                    validate_schema=self._validate_schema,
                    max_ram_entries=max(24, num_strata * 2 + 4),
                    local_cache_dir=(
                        Path(self._local_cache_dir)
                        if self._local_cache_dir is not None
                        else None
                    ),
                    local_cache_max_bytes=self._local_cache_max_bytes,
                )
                self._template_sampler = self._make_sampler()
                self._executor = ThreadPoolExecutor(
                    max_workers=self._num_workers,
                    thread_name_prefix="parquet-prefetch",
                )
                self._prewarm_executor = ThreadPoolExecutor(
                    max_workers=min(4, max(1, self._num_workers)),
                    thread_name_prefix="parquet-prewarm",
                )
                self._schedule_block_prewarm(start_step // self._steps_per_shard)
                self._fill_queue()
        else:
            self._sync_sampler = self._make_sampler()

    def _make_sampler(self) -> DeterministicParquetSampler:
        return DeterministicParquetSampler(
            self._shards,
            seed=self._seed,
            seq_len=self._seq_len,
            steps_per_shard=self._steps_per_shard,
            mask_prob=self._mask_prob,
            rc_prob=self._rc_prob,
            validate_schema=self._validate_schema,
            local_cache_dir=self._local_cache_dir,
            local_cache_max_bytes=self._local_cache_max_bytes,
            _shared_store=self._shared_store,
        )

    def _thread_sampler(self) -> DeterministicParquetSampler:
        sampler: DeterministicParquetSampler | None = getattr(
            self._tls, "sampler", None
        )
        if sampler is None:
            sampler = self._make_sampler()
            self._tls.sampler = sampler
        return sampler

    def _schedule_block_prewarm(self, block_id: int) -> None:
        if (
            self._prewarm_executor is None
            or self._template_sampler is None
            or self._closed
            or block_id in self._prewarmed_blocks
        ):
            return
        if block_id * self._steps_per_shard >= self._end_step:
            return
        self._prewarmed_blocks.add(block_id)
        for stratum in self._template_sampler._strata_by_priority:
            fut = self._prewarm_executor.submit(self._prewarm_one, stratum, block_id)
            self._prewarm_futures.append(fut)
        while len(self._prewarm_futures) > 64:
            self._prewarm_futures.popleft()

    def _prewarm_one(self, stratum: str, block_id: int) -> None:
        if self._closed or self._template_sampler is None:
            return
        try:
            self._template_sampler.prewarm_stratum_block(stratum, block_id)
        except Exception:  # noqa: BLE001 - errors surface deterministically on demand in _load_step
            return

    def _load_step(
        self, step: int
    ) -> tuple[MlmMaskedBatch, tuple[str, ...], tuple[str, ...]]:
        sampler = self._thread_sampler()
        return sampler.sample_batch_with_meta(step, self._sample_indices)

    def _fill_queue(self) -> None:
        if self._executor is None or self._closed:
            return
        while (
            len(self._queue) < self._prefetch_steps
            and self._next_submit_step < self._end_step
        ):
            step = self._next_submit_step
            self._next_submit_step += 1
            block_id = step // self._steps_per_shard
            self._schedule_block_prewarm(block_id)
            self._schedule_block_prewarm(block_id + 1)
            fut = self._executor.submit(self._load_step, step)
            self._queue.append((step, fut))

    @staticmethod
    def _raise_worker_error(err_step: int, exc_name: str, exc_msg: str) -> None:
        if exc_name == "FileNotFoundError":
            raise FileNotFoundError(exc_msg)
        if exc_name == "ValueError":
            raise ValueError(exc_msg)
        raise RuntimeError(
            f"Prefetch subprocess failed at step {err_step} ({exc_name}): {exc_msg}"
        )

    def _next_batch_with_meta(
        self, step: int
    ) -> tuple[MlmMaskedBatch, tuple[str, ...], tuple[str, ...]]:
        if self._closed:
            raise RuntimeError("PrefetchingParquetLoader is closed")
        if self._proc is not None:
            if step >= self._end_step:
                raise IndexError(f"Step {step} is past end_step {self._end_step}")
            if self._terminal_error is not None:
                self._raise_worker_error(*self._terminal_error)
            assert self._ipc_queue is not None
            while True:
                try:
                    msg = self._ipc_queue.get(timeout=0.5)
                    break
                except queue_mod.Empty:
                    if self._proc is None or not self._proc.is_alive():
                        try:
                            msg = self._ipc_queue.get_nowait()
                            break
                        except queue_mod.Empty:
                            exitcode = (
                                self._proc.exitcode if self._proc is not None else None
                            )
                            raise RuntimeError(
                                f"Prefetch subprocess exited unexpectedly with exitcode={exitcode}"
                            ) from None
            status = msg[0]
            if status == "err":
                _status, err_step, exc_name, exc_msg = msg
                self._terminal_error = (err_step, exc_name, exc_msg)
                self._raise_worker_error(err_step, exc_name, exc_msg)
            _status, queued_step, packed_batch, step_shards, step_strata = msg
            if queued_step != step:
                raise ValueError(f"Expected step {queued_step}, got {step}")
            return _unpack_batch_from_ipc(packed_batch), step_shards, step_strata

        if self._executor is None:
            assert self._sync_sampler is not None
            return self._sync_sampler.sample_batch_with_meta(step, self._sample_indices)

        if not self._queue:
            raise IndexError(
                f"Requested step {step} beyond configured end_step {self._end_step}"
            )
        queued_step, fut = self._queue.popleft()
        if queued_step != step:
            raise ValueError(f"Expected step {queued_step}, got {step}")
        # Refill before waiting so background workers stay saturated.
        self._fill_queue()
        return fut.result()

    def next_batch(self, step: int) -> MlmMaskedBatch:
        """Return the deterministic batch for ``step`` and top up the prefetch queue."""
        batch, step_shards, step_strata = self._next_batch_with_meta(step)
        self.touched_shards.update(step_shards)
        self.touched_strata.update(step_strata)
        return batch

    def close(self, *, wait: bool = True) -> None:
        """Cancel pending prefetches, join workers, and close all open shard handles."""
        if self._closed:
            return
        self._closed = True
        if self._stop_event is not None:
            self._stop_event.set()
        if self._ipc_queue is not None:
            while True:
                try:
                    self._ipc_queue.get_nowait()
                except (queue_mod.Empty, OSError, ValueError):
                    break
        if self._proc is not None:
            self._proc.join(timeout=3.0)
            if self._proc.is_alive():
                self._proc.kill()
                self._proc.join(timeout=2.0)
            self._proc = None
        if self._ipc_queue is not None:
            self._ipc_queue.close()
            self._ipc_queue.cancel_join_thread()
            self._ipc_queue = None
        self._stop_event = None
        while self._queue:
            _, fut = self._queue.popleft()
            fut.cancel()
        while self._prewarm_futures:
            self._prewarm_futures.popleft().cancel()
        had_executor = self._executor is not None or self._prewarm_executor is not None
        if self._executor is not None:
            self._executor.shutdown(wait=wait, cancel_futures=True)
            self._executor = None
        if self._prewarm_executor is not None:
            self._prewarm_executor.shutdown(wait=wait, cancel_futures=True)
            self._prewarm_executor = None
        if wait or not had_executor:
            if self._shared_store is not None:
                self._shared_store.close()
                self._shared_store = None
            if self._sync_sampler is not None:
                self._sync_sampler.close()
        self._template_sampler = None
        self._sync_sampler = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()
