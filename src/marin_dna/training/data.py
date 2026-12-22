"""Bitwise-deterministic (seed, global_step, sample_idx) Parquet streaming & MLM replay."""

import hashlib
import json
import multiprocessing as mp
import queue as queue_mod
import signal
import threading
from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
import pyarrow as pa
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


class DeterministicParquetSampler:
    """World-size-invariant, restart-invariant deterministic DNA MLM batch sampler."""

    def __init__(
        self,
        shards: list[ParquetShardInfo] | tuple[ParquetShardInfo, ...],
        *,
        seed: int = 42,
        seq_len: int = 8192,
        steps_per_shard: int = 1,
        mask_prob: float = 0.15,
        rc_prob: float = 0.50,
        validate_schema: bool = True,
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

        weights = np.array(
            [max(1, s.actual_tokens) for s in self.shards], dtype=np.float64
        )
        self.cdf = np.cumsum(weights) / float(np.sum(weights))

        self._pf_cache: OrderedDict[str, tuple[pq.ParquetFile, Any]] = OrderedDict()
        self._rg_cache: OrderedDict[
            tuple[str, int], tuple[pa.Array, np.ndarray | None, memoryview | None, int]
        ] = OrderedDict()
        self._validated_uris: set[str] = set()
        self.touched_shards: set[str] = set()
        self.touched_strata: set[str] = set()

    def close(self) -> None:
        """Close cached open Parquet/StoragePath file context managers."""
        for _pf, open_file in self._pf_cache.values():
            if open_file is not None:
                open_file.__exit__(None, None, None)
        self._pf_cache.clear()
        self._rg_cache.clear()

    def _open_parquet(self, uri: str) -> pq.ParquetFile:
        cached = self._pf_cache.get(uri)
        if cached is not None:
            self._pf_cache.move_to_end(uri)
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
            if self.validate_schema and uri not in self._validated_uris:
                validate_phase1_parquet_schema(pf.schema_arrow, uri)
                self._validated_uris.add(uri)
        except Exception:
            if open_file is not None:
                open_file.__exit__(None, None, None)
            raise
        self._pf_cache[uri] = (pf, open_file)
        if len(self._pf_cache) > 32:
            _, (_evicted_pf, evicted_open_file) = self._pf_cache.popitem(last=False)
            if evicted_open_file is not None:
                evicted_open_file.__exit__(None, None, None)
        return pf

    def _read_row_group_array(
        self, uri: str, rg_idx: int
    ) -> tuple[pa.Array, np.ndarray | None, memoryview | None, int]:
        key = (uri, rg_idx)
        cached = self._rg_cache.get(key)
        if cached is not None:
            self._rg_cache.move_to_end(key)
            return cached
        pf = self._open_parquet(uri)
        # use_threads=False avoids PyArrow spawning internal threads per prefetch worker.
        table = pf.read_row_group(rg_idx, columns=["text"], use_threads=False)
        arr = table.column("text").combine_chunks()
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
        entry = (arr, offsets, values_mv, int(arr.offset))
        self._rg_cache[key] = entry
        if len(self._rg_cache) > 2:
            self._rg_cache.popitem(last=False)
        return entry

    def _slice_row_text(
        self,
        entry: tuple[pa.Array, np.ndarray | None, memoryview | None, int],
        row_idx: int,
        *,
        start: int,
        length: int,
    ) -> str:
        arr, offsets, values_mv, arr_offset = entry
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
        entry: tuple[pa.Array, np.ndarray | None, memoryview | None, int],
        row_idx: int,
    ) -> int:
        arr, offsets, values_mv, arr_offset = entry
        if offsets is not None and values_mv is not None:
            return int(offsets[row_idx + arr_offset + 1]) - int(
                offsets[row_idx + arr_offset]
            )
        return len(str(arr[row_idx].as_py()))

    def _shard_for_step(self, global_step: int) -> ParquetShardInfo:
        block_id = global_step // self.steps_per_shard
        h = splitmix64(self.seed ^ splitmix64(block_id + 0x243F6A8885A308D3))
        u = (h >> 11) * (1.0 / float(1 << 53))
        idx = int(np.searchsorted(self.cdf, u, side="right"))
        idx = min(idx, len(self.shards) - 1)
        return self.shards[idx]

    def sample_sequence(
        self, global_step: int, sample_idx: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Deterministically extract and tokenize one ``seq_len`` window for (step, sample_idx)."""
        shard = self._shard_for_step(global_step)
        self.touched_shards.add(shard.uri)
        self.touched_strata.add(shard.stratum)

        pf = self._open_parquet(shard.uri)
        num_rgs = max(1, pf.num_row_groups)

        s64 = sample_seed_64(self.seed, global_step, sample_idx)
        rg_idx = int(splitmix64(s64 ^ 0x13198A2E03707344) % num_rgs)
        rg_entry = self._read_row_group_array(shard.uri, rg_idx)
        num_rows = len(rg_entry[0])
        if num_rows == 0:
            return (
                np.full(self.seq_len, PAD_TOKEN_ID, dtype=np.int64),
                np.zeros(self.seq_len, dtype=bool),
            )

        row_idx = int(splitmix64(s64 ^ 0xA4093822299F31D0) % num_rows)
        first_len = self._row_byte_len(rg_entry, row_idx)
        if first_len >= self.seq_len:
            max_offset = first_len - self.seq_len
            offset = int(splitmix64(s64 ^ 0x082EFA98EC4E6C89) % (max_offset + 1))
            window = self._slice_row_text(
                rg_entry, row_idx, start=offset, length=self.seq_len
            )
            encoded = encode_dna(window)
            return encoded.input_ids, encoded.is_lowercase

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

        return np.concatenate(ids_parts)[: self.seq_len], np.concatenate(lower_parts)[
            : self.seq_len
        ]

    def sample_batch(
        self,
        global_step: int,
        sample_indices: list[int] | range,
    ) -> MlmMaskedBatch:
        """Build a deterministic BERT MLM batch for the requested global sample indices."""
        raw_ids: list[np.ndarray] = []
        raw_lower: list[np.ndarray] = []
        for s_idx in sample_indices:
            seq_ids, seq_lower = self.sample_sequence(global_step, int(s_idx))
            raw_ids.append(seq_ids)
            raw_lower.append(seq_lower)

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

        return MlmMaskedBatch(
            input_ids=out_ids,
            labels=out_labels,
            is_lowercase=out_lower,
            attention_mask=out_attn,
            is_rc=out_rc,
        )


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
            use_subprocess=False,
        )
        for step in range(start_step, end_step):
            cur_step = step
            if stop_event.is_set():
                break
            batch, shard_uri, shard_stratum = inner._next_batch_with_meta(step)
            msg: tuple[Any, ...] = (
                "ok",
                step,
                _pack_batch_for_ipc(batch),
                shard_uri,
                shard_stratum,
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

    When ``use_subprocess=True``, S3/Parquet I/O and CPU tokenization run inside a
    dedicated spawned child process so background threads never contend on the training
    process's Python GIL. Batches remain bitwise-identical to ``DeterministicParquetSampler``,
    and ``touched_shards`` / ``touched_strata`` are recorded strictly for consumed steps.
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
        steps_per_shard: int = 1,
        mask_prob: float = 0.15,
        rc_prob: float = 0.50,
        validate_schema: bool = True,
        num_workers: int = 4,
        prefetch_steps: int = 8,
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
        self._use_subprocess = bool(use_subprocess)

        self.touched_shards: set[str] = set()
        self.touched_strata: set[str] = set()

        self._tls = threading.local()
        self._samplers_lock = threading.Lock()
        self._samplers: list[DeterministicParquetSampler] = []
        self._sync_sampler: DeterministicParquetSampler | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._queue: deque[tuple[int, Future[tuple[MlmMaskedBatch, str, str]]]] = (
            deque()
        )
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
                        self._ipc_queue,
                        self._stop_event,
                    ),
                    daemon=True,
                )
                self._proc.start()
            else:
                self._executor = ThreadPoolExecutor(
                    max_workers=self._num_workers,
                    thread_name_prefix="parquet-prefetch",
                )
                self._fill_queue()
        else:
            self._sync_sampler = self._make_sampler()

    def _make_sampler(self) -> DeterministicParquetSampler:
        sampler = DeterministicParquetSampler(
            self._shards,
            seed=self._seed,
            seq_len=self._seq_len,
            steps_per_shard=self._steps_per_shard,
            mask_prob=self._mask_prob,
            rc_prob=self._rc_prob,
            validate_schema=self._validate_schema,
        )
        with self._samplers_lock:
            self._samplers.append(sampler)
        return sampler

    def _thread_sampler(self) -> DeterministicParquetSampler:
        sampler: DeterministicParquetSampler | None = getattr(
            self._tls, "sampler", None
        )
        if sampler is None:
            sampler = self._make_sampler()
            self._tls.sampler = sampler
        return sampler

    def _load_step(self, step: int) -> tuple[MlmMaskedBatch, str, str]:
        sampler = self._thread_sampler()
        shard = sampler._shard_for_step(step)
        batch = sampler.sample_batch(step, self._sample_indices)
        return batch, shard.uri, shard.stratum

    def _fill_queue(self) -> None:
        if self._executor is None or self._closed:
            return
        while (
            len(self._queue) < self._prefetch_steps
            and self._next_submit_step < self._end_step
        ):
            step = self._next_submit_step
            self._next_submit_step += 1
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

    def _next_batch_with_meta(self, step: int) -> tuple[MlmMaskedBatch, str, str]:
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
            _status, queued_step, packed_batch, shard_uri, shard_stratum = msg
            if queued_step != step:
                raise ValueError(f"Expected step {queued_step}, got {step}")
            return _unpack_batch_from_ipc(packed_batch), shard_uri, shard_stratum

        if self._executor is None:
            assert self._sync_sampler is not None
            shard = self._sync_sampler._shard_for_step(step)
            batch = self._sync_sampler.sample_batch(step, self._sample_indices)
            return batch, shard.uri, shard.stratum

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
        batch, shard_uri, shard_stratum = self._next_batch_with_meta(step)
        self.touched_shards.add(shard_uri)
        self.touched_strata.add(shard_stratum)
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
        had_executor = self._executor is not None
        if self._executor is not None:
            self._executor.shutdown(wait=wait, cancel_futures=True)
            self._executor = None
        if wait or not had_executor:
            with self._samplers_lock:
                for sampler in self._samplers:
                    sampler.close()
                self._samplers.clear()
        self._sync_sampler = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()
