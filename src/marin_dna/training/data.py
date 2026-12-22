"""Bitwise-deterministic (seed, global_step, sample_idx) Parquet streaming & MLM replay."""

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
        self._rg_cache: OrderedDict[tuple[str, int], list[str]] = OrderedDict()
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
                pf = pq.ParquetFile(handle)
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
        if len(self._pf_cache) > 4:
            _, (_evicted_pf, evicted_open_file) = self._pf_cache.popitem(last=False)
            if evicted_open_file is not None:
                evicted_open_file.__exit__(None, None, None)
        return pf

    def _read_row_group_texts(self, uri: str, rg_idx: int) -> list[str]:
        key = (uri, rg_idx)
        cached = self._rg_cache.get(key)
        if cached is not None:
            self._rg_cache.move_to_end(key)
            return cached
        pf = self._open_parquet(uri)
        table = pf.read_row_group(rg_idx, columns=["text"])
        texts = table.column("text").to_pylist()
        self._rg_cache[key] = texts
        if len(self._rg_cache) > 2:
            self._rg_cache.popitem(last=False)
        return texts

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
        texts = self._read_row_group_texts(shard.uri, rg_idx)
        num_rows = len(texts)
        if num_rows == 0:
            return (
                np.full(self.seq_len, PAD_TOKEN_ID, dtype=np.int64),
                np.zeros(self.seq_len, dtype=bool),
            )

        row_idx = int(splitmix64(s64 ^ 0xA4093822299F31D0) % num_rows)
        first_text = texts[row_idx]
        if len(first_text) >= self.seq_len:
            max_offset = len(first_text) - self.seq_len
            offset = int(splitmix64(s64 ^ 0x082EFA98EC4E6C89) % (max_offset + 1))
            encoded = encode_dna(first_text[offset : offset + self.seq_len])
            return encoded.input_ids, encoded.is_lowercase

        ids_parts: list[np.ndarray] = []
        lower_parts: list[np.ndarray] = []
        remaining = self.seq_len
        cur = row_idx
        while remaining > 0:
            rec_text = texts[cur % num_rows]
            if len(rec_text) > remaining:
                rec_text = rec_text[:remaining]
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
