"""Sequential without-replacement 8k Parquet streaming & deterministic MLM replay."""

import bisect
import fcntl
import hashlib
import heapq
import json
import math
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
    MlmMaskedBatch,
    apply_bert_mlm_mask,
    encode_dna,
)

MASK64 = (1 << 64) - 1

PINNED_OPENGENOME2_DATASET = "arcinstitute/opengenome2"
PINNED_OPENGENOME2_REVISION = "84d2a7e690c8bb395d1f4868822dfa031ea561c6"
PINNED_PHASE1_DATA_PREFIX = (
    "s3://marin-us-east-02a/MarinDNA/data/opengenome2/phase1-300b-8k-v1"
)
PINNED_PHASE1_WINDOW_SIZE = 8192
PINNED_PHASE1_TOTAL_SHARDS = 370
PINNED_PHASE1_TOTAL_WINDOWS = 36_617_738
PINNED_PHASE1_TOTAL_TOKENS = 299_972_509_696
PINNED_PHASE1_PARQUET_BYTES = 93_871_493_681
PINNED_PHASE1_MANIFEST_CANONICAL_SHA256 = (
    "9a11c60730d92329786a003fcb2f42babe7b4542f977f5002d245442dea24553"
)

_OUTPUT_SHARD_KEYS = frozenset(
    {
        "stratum",
        "path",
        "uri",
        "windows",
        "tokens",
        "window_id_start",
        "window_id_end",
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

_WEIGHT_INT_SCALE = 10**12
_MASK_SEED_SALT = 0x452821E638D01377
_EPOCH_SEED_SALT = 0x9E3779B97F4A7C15


def splitmix64(x: int) -> int:
    """Deterministic 64-bit SplitMix64 mixing function."""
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


def mask_rng_seed_64(seed: int, global_step: int, sample_idx: int, epoch: int) -> int:
    """Derive a deterministic 64-bit masking/RC RNG seed including the stratum epoch."""
    base = sample_seed_64(seed ^ _MASK_SEED_SALT, global_step, sample_idx)
    return splitmix64(base ^ ((int(epoch) * _EPOCH_SEED_SALT) & MASK64))


@dataclass(frozen=True)
class ParquetShardInfo:
    """Metadata for a single pre-packed fixed-window Parquet shard."""

    uri: str
    stratum: str
    windows: int
    tokens: int
    size_bytes: int
    window_id_start: int
    window_id_end: int
    row_groups: int = 0


@dataclass(frozen=True)
class DatasetManifestInfo:
    """Validated Phase 1 8k manifest, inventory digests, and eligible shards."""

    shards: tuple[ParquetShardInfo, ...]
    eligible_strata: tuple[str, ...]
    strata_windows: dict[str, int]
    strata_input_tokens: dict[str, int]
    manifest_sha256: str
    manifest_canonical_sha256: str
    inventory_sha256: str
    total_parquet_bytes: int
    total_windows: int
    window_size: int
    weighting_method: str
    dataset_revision: str


@dataclass(frozen=True)
class WindowAssignment:
    """Deterministic assignment of one global sample slot to a pre-packed window."""

    stratum: str
    window_id: int
    epoch: int
    shard_uri: str


def canonical_manifest_sha256(payload: dict[str, Any]) -> str:
    """Compute canonical JSON SHA-256 independent of whitespace/key ordering."""
    canon = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canon).hexdigest()


def validate_phase1_parquet_schema(schema: pa.Schema, uri: str) -> None:
    """Validate the pre-packed 8k Parquet schema: window_id:uint64, text:string."""
    expected = {
        "window_id": (pa.uint64(),),
        "text": (pa.string(), pa.large_string()),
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


def _compute_inventory_sha256(shards: list[ParquetShardInfo]) -> str:
    h = hashlib.sha256()
    for s in sorted(shards, key=lambda x: x.uri):
        h.update(
            f"{s.uri}\t{s.stratum}\t{s.size_bytes}\t{s.window_id_start}\t{s.window_id_end}\n".encode()
        )
    return h.hexdigest()


def _parse_manifest_shards(
    base_prefix: str,
    payload: dict[str, Any],
    *,
    require_phase1_strata: bool,
    require_pinned_export: bool,
) -> tuple[list[ParquetShardInfo], list[str], dict[str, int], dict[str, int], int]:
    entries = payload.get("output_shards")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Manifest missing non-empty 'output_shards' list")

    strata_entries = payload.get("strata")
    if not isinstance(strata_entries, list) or not strata_entries:
        raise ValueError("Manifest missing non-empty 'strata' list")

    window_size = int(payload.get("window_size", 0))
    if window_size <= 0:
        raise ValueError(f"Manifest missing positive 'window_size', got {window_size}")
    if require_pinned_export and window_size != PINNED_PHASE1_WINDOW_SIZE:
        raise ValueError(
            f"Pinned export requires window_size={PINNED_PHASE1_WINDOW_SIZE}, got {window_size}"
        )

    strata_windows: dict[str, int] = {}
    strata_input_tokens: dict[str, int] = {}
    strata_counts: dict[str, int] = {}
    strata_bytes: dict[str, int] = {}
    for entry in strata_entries:
        sid = str(entry.get("stratum", ""))
        wins = int(entry.get("windows", 0))
        cnt = int(entry.get("output_shards", 0))
        p_bytes = int(entry.get("parquet_bytes", 0))
        in_tok = int(entry.get("input_tokens", entry.get("exported_tokens", 0)))
        if not sid or wins <= 0 or cnt <= 0:
            raise ValueError(f"Invalid stratum entry in manifest.json: {entry!r}")
        strata_windows[sid] = wins
        strata_input_tokens[sid] = in_tok
        strata_counts[sid] = cnt
        strata_bytes[sid] = p_bytes

    strata_list = sorted(strata_windows.keys())
    if require_phase1_strata:
        missing = PHASE1_STRATA_IDS - set(strata_list)
        if missing:
            raise ValueError(f"Phase 1 manifest.json missing strata: {sorted(missing)}")

    output_prefix = str(payload.get("output_prefix", "")).rstrip("/")
    normalized_base = base_prefix.rstrip("/")

    shards: list[ParquetShardInfo] = []
    by_stratum_ranges: dict[str, list[tuple[int, int]]] = {s: [] for s in strata_list}
    by_stratum_bytes: dict[str, int] = {s: 0 for s in strata_list}

    for idx, e in enumerate(entries):
        if not isinstance(e, dict) or not _OUTPUT_SHARD_KEYS.issubset(e.keys()):
            raise ValueError(
                f"output_shards[{idx}] missing required keys {sorted(_OUTPUT_SHARD_KEYS)}"
            )
        sid = str(e["stratum"])
        if sid not in strata_windows:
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

        wins = int(e["windows"])
        tok = int(e["tokens"])
        sz = int(e["file_size_bytes"])
        wid_start = int(e["window_id_start"])
        wid_end = int(e["window_id_end"])
        rgs = int(e.get("row_groups", 0))
        if wins <= 0 or tok <= 0 or sz <= 0:
            raise ValueError(
                f"output_shards[{idx}] must have positive counts/sizes, got {e!r}"
            )
        if wid_end - wid_start != wins:
            raise ValueError(
                f"output_shards[{idx}] window_id span {wid_start}..{wid_end} != windows {wins}"
            )
        if tok != wins * window_size:
            raise ValueError(
                f"output_shards[{idx}] tokens ({tok}) != windows ({wins}) * window_size ({window_size})"
            )

        resolved_uri = (
            row_uri
            if normalized_base == output_prefix
            else f"{normalized_base}/{raw_path}"
        )
        shards.append(
            ParquetShardInfo(
                uri=resolved_uri,
                stratum=sid,
                windows=wins,
                tokens=tok,
                size_bytes=sz,
                window_id_start=wid_start,
                window_id_end=wid_end,
                row_groups=rgs,
            )
        )
        by_stratum_ranges[sid].append((wid_start, wid_end))
        by_stratum_bytes[sid] += sz

    for sid in strata_list:
        ranges = sorted(by_stratum_ranges[sid])
        if len(ranges) != strata_counts[sid]:
            raise ValueError(
                f"Stratum {sid!r} shard count {len(ranges)} != {strata_counts[sid]}"
            )
        cur = 0
        for s0, s1 in ranges:
            if s0 != cur:
                raise ValueError(
                    f"Stratum {sid!r} non-contiguous window_id_start {s0} != expected {cur}"
                )
            cur = s1
        if cur != strata_windows[sid]:
            raise ValueError(
                f"Stratum {sid!r} window count {cur} != {strata_windows[sid]}"
            )
        if strata_bytes[sid] > 0 and by_stratum_bytes[sid] != strata_bytes[sid]:
            raise ValueError(
                f"Stratum {sid!r} bytes {by_stratum_bytes[sid]} != {strata_bytes[sid]}"
            )

    totals = payload.get("totals", {})
    if int(totals.get("output_shards", 0)) != len(shards):
        raise ValueError(
            f"output_shards count {len(shards)} != totals.output_shards {totals.get('output_shards')}"
        )
    if int(totals.get("windows", 0)) != sum(s.windows for s in shards):
        raise ValueError("Sum of output_shards windows != totals.windows")
    if int(totals.get("exported_tokens", 0)) != sum(s.tokens for s in shards):
        raise ValueError("Sum of output_shards tokens != totals.exported_tokens")
    if int(totals.get("parquet_bytes", 0)) != sum(s.size_bytes for s in shards):
        raise ValueError("Sum of output_shards file_size_bytes != totals.parquet_bytes")

    shards.sort(key=lambda s: (s.stratum, s.window_id_start))
    return shards, strata_list, strata_windows, strata_input_tokens, window_size


def load_dataset_manifest(
    data_prefix: str,
    *,
    require_phase1_strata: bool = True,
    require_pinned_export: bool = False,
) -> DatasetManifestInfo:
    """Load and validate a pre-packed Phase 1 8k manifest and exact inventory digest."""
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
        if str(payload.get("revision", "")) != PINNED_OPENGENOME2_REVISION:
            raise ValueError(
                f"Pinned OpenGenome2 revision mismatch: got {payload.get('revision')!r}, "
                f"expected {PINNED_OPENGENOME2_REVISION!r}"
            )
        if (
            str(payload.get("output_prefix", "")).rstrip("/")
            != PINNED_PHASE1_DATA_PREFIX
        ):
            raise ValueError("Pinned manifest output_prefix mismatch")
        if canonical_sha != PINNED_PHASE1_MANIFEST_CANONICAL_SHA256:
            raise ValueError(
                f"Pinned manifest canonical SHA-256 mismatch: {canonical_sha} != "
                f"{PINNED_PHASE1_MANIFEST_CANONICAL_SHA256}"
            )
        totals = payload.get("totals", {})
        if int(totals.get("output_shards", 0)) != PINNED_PHASE1_TOTAL_SHARDS:
            raise ValueError("Pinned Phase 1 output_shards mismatch")
        if int(totals.get("windows", 0)) != PINNED_PHASE1_TOTAL_WINDOWS:
            raise ValueError("Pinned Phase 1 windows mismatch")
        if int(totals.get("exported_tokens", 0)) != PINNED_PHASE1_TOTAL_TOKENS:
            raise ValueError("Pinned Phase 1 exported_tokens mismatch")
        if int(totals.get("parquet_bytes", 0)) != PINNED_PHASE1_PARQUET_BYTES:
            raise ValueError("Pinned Phase 1 parquet_bytes mismatch")

    shards, strata_list, strata_windows, strata_input_tokens, window_size = (
        _parse_manifest_shards(
            normalized,
            payload,
            require_phase1_strata=require_phase1_strata,
            require_pinned_export=require_pinned_export,
        )
    )
    return DatasetManifestInfo(
        shards=tuple(shards),
        eligible_strata=tuple(strata_list),
        strata_windows=strata_windows,
        strata_input_tokens=strata_input_tokens,
        manifest_sha256=manifest_sha,
        manifest_canonical_sha256=canonical_sha,
        inventory_sha256=_compute_inventory_sha256(shards),
        total_parquet_bytes=sum(s.size_bytes for s in shards),
        total_windows=sum(s.windows for s in shards),
        window_size=window_size,
        weighting_method="sequential_virtual_time_without_replacement",
        dataset_revision=str(payload.get("revision", "")),
    )


def resolve_stratum_integer_weights(
    eligible_strata: tuple[str, ...] | list[str],
    *,
    stratum_weights: dict[str, float] | None = None,
    strata_windows: dict[str, int] | None = None,
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Resolve active strata and exact positive integer scheduling weights.

    When ``stratum_weights`` is ``None``, defaults to exact exported ``strata_windows``
    counts (which match published Phase 1 token shares to ~3.1e-8 and ensure all 9 strata
    finish epoch 0 simultaneously at ``global_slot = sum(W_s)`` with zero early wraps).
    """
    available = tuple(sorted(eligible_strata))
    available_set = set(available)
    if not available:
        raise ValueError("eligible_strata must be non-empty")

    if stratum_weights is None:
        if strata_windows and all(int(strata_windows.get(s, 0)) > 0 for s in available):
            return available, tuple(int(strata_windows[s]) for s in available)
        return available, tuple(1 for _ in available)

    unknown = set(stratum_weights.keys()) - available_set
    if unknown:
        raise ValueError(f"Unknown strata in stratum_weights: {sorted(unknown)}")
    for sid, w in stratum_weights.items():
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(
                f"stratum_weights[{sid!r}] must be finite and >= 0.0, got {w!r}"
            )

    active: list[tuple[str, float]] = [
        (s, float(stratum_weights.get(s, 0.0)))
        for s in available
        if float(stratum_weights.get(s, 0.0)) > 0.0
    ]
    if not active:
        raise ValueError("stratum_weights must contain at least one positive weight")

    raw_vals = [w for _s, w in active]
    total = sum(raw_vals)
    # Preserve exact equality for uniform mixtures (e.g. 1/9 across all strata).
    first = raw_vals[0]
    if all(abs(w - first) <= 1e-12 * abs(first) for w in raw_vals[1:]):
        return tuple(s for s, _w in active), tuple(1 for _ in active)

    int_weights = tuple(
        max(1, round((w / total) * _WEIGHT_INT_SCALE)) for w in raw_vals
    )
    return tuple(s for s, _w in active), int_weights


def resolve_stratum_weights(
    eligible_strata: tuple[str, ...] | list[str],
    *,
    stratum_weights: dict[str, float] | None = None,
    strata_windows: dict[str, int] | None = None,
) -> dict[str, float]:
    """Return normalized floating-point stratum mixture shares summing to 1.0."""
    active_strata, int_weights = resolve_stratum_integer_weights(
        eligible_strata,
        stratum_weights=stratum_weights,
        strata_windows=strata_windows,
    )
    total = float(sum(int_weights))
    return {
        s: float(w) / total for s, w in zip(active_strata, int_weights, strict=True)
    }


class _VirtualTimeKey:
    """Exact rational comparison key for ``(2*k + 1) / (2*p_s)`` with tie-break ``idx``."""

    __slots__ = ("den", "idx", "num")

    def __init__(self, num: int, den: int, idx: int) -> None:
        self.num = num
        self.den = den
        self.idx = idx

    def __lt__(self, other: "_VirtualTimeKey") -> bool:
        lhs = self.num * other.den
        rhs = other.num * self.den
        if lhs != rhs:
            return lhs < rhs
        return self.idx < other.idx


def _count_visits_lt(p_s: int, t_num: int, den: int) -> int:
    """Count integer k >= 0 such that ``(2*k + 1) / (2*p_s) < t_num / den``."""
    rhs = 2 * p_s * t_num
    if rhs <= den:
        return 0
    max_odd = (rhs - 1) // den
    return (max_odd + 1) // 2


class VirtualTimeStratumScheduler:
    """Exact closed-form, zero-drift deterministic stratum scheduler.

    Assigns each visit ``k = 0, 1, 2, ...`` of stratum ``s`` virtual timestamp
    ``(2*k + 1) / (2*P_s)`` and emits visits in strictly ascending virtual-time order
    (breaking exact ties by stratum index). Guarantees:
    - O(S) direct seek to any ``global_slot`` with exact prefix agreement.
    - Prefix count discrepancy ``|c_s(N) - w_s * N|`` is ``< 1`` for ``S <= 2``
      (and empirically ``< 0.5`` on Phase 1 weights), bounded by ``< S`` in general.
    - Strictly sequential ``k_s = 0, 1, ..., W_s - 1`` within each stratum before
      wrapping cleanly to ``epoch = k_s // W_s, window_id = k_s % W_s``.
    """

    def __init__(
        self,
        strata: tuple[str, ...],
        int_weights: tuple[int, ...],
        strata_windows: dict[str, int],
    ) -> None:
        if not strata or len(strata) != len(int_weights):
            raise ValueError(
                "strata and int_weights must be non-empty and equal length"
            )
        self.strata = strata
        self.int_weights = int_weights
        self.windows_per_stratum = tuple(int(strata_windows[s]) for s in strata)
        for s, w, n_win in zip(
            self.strata, self.int_weights, self.windows_per_stratum, strict=True
        ):
            if w <= 0 or n_win <= 0:
                raise ValueError(
                    f"Stratum {s!r} requires positive weight and windows, got weight={w}, windows={n_win}"
                )
        self._p_sum = sum(self.int_weights)
        self._den = 2 * self._p_sum

    def _counts_before(self, global_slot: int) -> list[int]:
        if global_slot < 0:
            raise ValueError(f"global_slot must be >= 0, got {global_slot}")
        if global_slot == 0:
            return [0] * len(self.strata)
        if len(self.strata) == 1:
            return [global_slot]

        s_count = len(self.strata)
        lo = max(0, 2 * global_slot - s_count - 2)
        hi = 2 * global_slot + s_count + 2
        # Binary search the largest t_num such that sum_s count_lt(s, t_num) <= global_slot.
        while lo < hi:
            mid = (lo + hi + 1) // 2
            tot = sum(_count_visits_lt(p_s, mid, self._den) for p_s in self.int_weights)
            if tot <= global_slot:
                lo = mid
            else:
                hi = mid - 1
        t_num = lo
        counts = [_count_visits_lt(p_s, t_num, self._den) for p_s in self.int_weights]
        rem = global_slot - sum(counts)
        if rem > 0:
            candidates = [
                _VirtualTimeKey(2 * counts[i] + 1, 2 * self.int_weights[i], i)
                for i in range(s_count)
            ]
            candidates.sort()
            for key in candidates[:rem]:
                counts[key.idx] += 1
        return counts

    def state_at(self, global_slot: int) -> list[tuple[_VirtualTimeKey, int, int]]:
        """Return min-heap state seeded immediately before ``global_slot``."""
        counts = self._counts_before(global_slot)
        heap: list[tuple[_VirtualTimeKey, int, int]] = []
        for idx, k in enumerate(counts):
            key = _VirtualTimeKey(2 * k + 1, 2 * self.int_weights[idx], idx)
            heap.append((key, idx, k))
        heapq.heapify(heap)
        return heap

    def pop_next(
        self, heap: list[tuple[_VirtualTimeKey, int, int]]
    ) -> tuple[str, int, int]:
        """Advance heap by one slot and return ``(stratum, window_id, epoch)``."""
        _key, idx, k = heapq.heappop(heap)
        next_k = k + 1
        next_key = _VirtualTimeKey(2 * next_k + 1, 2 * self.int_weights[idx], idx)
        heapq.heappush(heap, (next_key, idx, next_k))
        n_win = self.windows_per_stratum[idx]
        return self.strata[idx], k % n_win, k // n_win

    def assignment_at(self, global_slot: int) -> tuple[str, int, int]:
        """Return exact ``(stratum, window_id, epoch)`` for an arbitrary ``global_slot``."""
        if global_slot < 0:
            raise ValueError(f"global_slot must be >= 0, got {global_slot}")
        if len(self.strata) == 1:
            n_win = self.windows_per_stratum[0]
            return self.strata[0], global_slot % n_win, global_slot // n_win
        heap = self.state_at(global_slot)
        return self.pop_next(heap)

    def assignments_range(
        self, start_slot: int, count: int
    ) -> list[tuple[str, int, int]]:
        """Return exact ``(stratum, window_id, epoch)`` for ``count`` consecutive slots."""
        if start_slot < 0:
            raise ValueError(f"start_slot must be >= 0, got {start_slot}")
        if count <= 0:
            return []
        if len(self.strata) == 1:
            sid = self.strata[0]
            n_win = self.windows_per_stratum[0]
            return [
                (sid, (start_slot + offset) % n_win, (start_slot + offset) // n_win)
                for offset in range(count)
            ]
        heap = self.state_at(start_slot)
        return [self.pop_next(heap) for _ in range(count)]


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


def _shard_cache_key(shard: ParquetShardInfo) -> str:
    raw = (
        f"{shard.uri}\0{shard.size_bytes}\0{shard.window_id_start}\0{shard.window_id_end}"
    ).encode()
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
        self._rg_offsets_cache: dict[str, tuple[int, ...]] = {}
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

    @staticmethod
    def _compute_rg_offsets(pf: pq.ParquetFile) -> tuple[int, ...]:
        offsets = [0]
        acc = 0
        for rg_idx in range(pf.num_row_groups):
            acc += int(pf.metadata.row_group(rg_idx).num_rows)
            offsets.append(acc)
        return tuple(offsets)

    def get_row_group_offsets(self, shard: ParquetShardInfo) -> tuple[int, ...]:
        """Return cumulative row counts ``(0, r0, r0+r1, ..., total_rows)`` for ``shard``."""
        with self._lock:
            cached = self._rg_offsets_cache.get(shard.uri)
            if cached is not None:
                return cached

        key_lock = self._get_key_lock(f"meta:{shard.uri}")
        with key_lock:
            with self._lock:
                cached = self._rg_offsets_cache.get(shard.uri)
                if cached is not None:
                    return cached

            if self._use_disk_cache(shard):
                assert self._local_cache_dir is not None
                skey = _shard_cache_key(shard)
                meta_path = self._local_cache_dir / f"{skey}.meta.json"
                if meta_path.exists():
                    try:
                        payload = json.loads(meta_path.read_text(encoding="utf-8"))
                        raw_offs = payload.get("rg_offsets")
                        if (
                            isinstance(raw_offs, list)
                            and len(raw_offs) >= 2
                            and (
                                not self._validate_schema
                                or bool(payload.get("schema_valid", False))
                            )
                        ):
                            offs = tuple(int(v) for v in raw_offs)
                            with self._lock:
                                self._rg_offsets_cache[shard.uri] = offs
                            return offs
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
                                raw_offs = payload.get("rg_offsets")
                                if (
                                    isinstance(raw_offs, list)
                                    and len(raw_offs) >= 2
                                    and (
                                        not self._validate_schema
                                        or bool(payload.get("schema_valid", False))
                                    )
                                ):
                                    offs = tuple(int(v) for v in raw_offs)
                                    with self._lock:
                                        self._rg_offsets_cache[shard.uri] = offs
                                    return offs
                            except (OSError, ValueError, KeyError):
                                pass
                        pf = self._open_parquet(shard.uri)
                        offs = self._compute_rg_offsets(pf)
                        tmp = (
                            self._local_cache_dir
                            / f"{skey}.meta.tmp.{os.getpid()}.{threading.get_ident()}"
                        )
                        try:
                            tmp.write_text(
                                json.dumps(
                                    {
                                        "rg_offsets": list(offs),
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
                    self._rg_offsets_cache[shard.uri] = offs
                return offs

            pf = self._open_parquet(shard.uri)
            offs = self._compute_rg_offsets(pf)
            with self._lock:
                self._rg_offsets_cache[shard.uri] = offs
            return offs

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
                table = pf.read_row_group(rg_idx, columns=["text"], use_threads=False)
                arr = table.column("text").combine_chunks()
                entry = _extract_string_array_views(arr)

            with self._lock:
                self._rg_cache[cache_key] = entry
                self._rg_cache.move_to_end(cache_key)
                while len(self._rg_cache) > self._max_ram_entries:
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


class SequentialParquetSampler:
    """World-size-invariant, restart-invariant sequential without-replacement 8k sampler.

    Within each active stratum, consumes pre-packed windows strictly in order
    (``window_id = 0, 1, ..., W_s - 1``) so 100% of windows are visited once per epoch
    with zero duplicates and zero skipped windows before wrapping to the next epoch
    with fresh deterministic masking and reverse-complement augmentation.
    """

    def __init__(
        self,
        shards: list[ParquetShardInfo] | tuple[ParquetShardInfo, ...],
        *,
        global_batch_size: int,
        seed: int = 42,
        seq_len: int = PINNED_PHASE1_WINDOW_SIZE,
        stratum_weights: dict[str, float] | None = None,
        mask_prob: float = 0.15,
        rc_prob: float = 0.50,
        validate_schema: bool = True,
        local_cache_dir: Path | str | None = None,
        local_cache_max_bytes: int = _DEFAULT_LOCAL_CACHE_MAX_BYTES,
        _shared_store: _SharedRowGroupStore | None = None,
    ) -> None:
        if not shards:
            raise ValueError("shards must be non-empty")
        if global_batch_size <= 0:
            raise ValueError(
                f"global_batch_size must be positive, got {global_batch_size}"
            )
        if seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}")

        self.shards = list(shards)
        self.global_batch_size = int(global_batch_size)
        self.seed = int(seed)
        self.seq_len = int(seq_len)
        self.mask_prob = float(mask_prob)
        self.rc_prob = float(rc_prob)
        self.validate_schema = bool(validate_schema)

        by_stratum: dict[str, list[ParquetShardInfo]] = {}
        for s in self.shards:
            by_stratum.setdefault(s.stratum, []).append(s)

        self._stratum_shards: dict[str, tuple[ParquetShardInfo, ...]] = {}
        self._stratum_starts: dict[str, tuple[int, ...]] = {}
        self._strata_windows: dict[str, int] = {}
        for sid, s_list in sorted(by_stratum.items()):
            ordered = tuple(sorted(s_list, key=lambda item: item.window_id_start))
            cur = 0
            for sh in ordered:
                if sh.window_id_start != cur:
                    raise ValueError(
                        f"Stratum {sid!r} shard {sh.uri} window_id_start {sh.window_id_start} != {cur}"
                    )
                cur = sh.window_id_end
            self._stratum_shards[sid] = ordered
            self._stratum_starts[sid] = tuple(sh.window_id_start for sh in ordered)
            self._strata_windows[sid] = cur

        active_strata, int_weights = resolve_stratum_integer_weights(
            tuple(sorted(by_stratum.keys())),
            stratum_weights=stratum_weights,
            strata_windows=self._strata_windows,
        )
        self.scheduler = VirtualTimeStratumScheduler(
            active_strata,
            int_weights,
            self._strata_windows,
        )
        self.stratum_shares: dict[str, float] = {
            s: float(w) / float(sum(int_weights))
            for s, w in zip(active_strata, int_weights, strict=True)
        }

        self._owns_store = _shared_store is None
        self._store = (
            _shared_store
            if _shared_store is not None
            else _SharedRowGroupStore(
                validate_schema=validate_schema,
                max_ram_entries=max(24, len(active_strata) * 2 + 4),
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

    def _locate_shard(self, stratum: str, window_id: int) -> ParquetShardInfo:
        starts = self._stratum_starts[stratum]
        idx = bisect.bisect_right(starts, window_id) - 1
        shard = self._stratum_shards[stratum][idx]
        assert shard.window_id_start <= window_id < shard.window_id_end
        return shard

    def _locate_row_group(
        self, shard: ParquetShardInfo, window_id: int
    ) -> tuple[int, int]:
        local_idx = window_id - shard.window_id_start
        rg_offsets = self._store.get_row_group_offsets(shard)
        rg_idx = bisect.bisect_right(rg_offsets, local_idx) - 1
        row_in_rg = local_idx - rg_offsets[rg_idx]
        if rg_idx >= len(rg_offsets) - 1 or row_in_rg < 0:
            raise ValueError(
                f"Shard {shard.uri} metadata inconsistent for window_id={window_id} "
                f"(local_idx={local_idx}, total_rows={rg_offsets[-1]})"
            )
        return rg_idx, row_in_rg

    def _read_row_text(self, entry: _RowGroupEntry, row_idx: int) -> str:
        arr, offsets, values_mv, arr_offset, _owner = entry
        if offsets is not None and values_mv is not None:
            b_start = int(offsets[row_idx + arr_offset])
            b_end = int(offsets[row_idx + arr_offset + 1])
            return bytes(values_mv[b_start:b_end]).decode("ascii")
        return str(arr[row_idx].as_py())

    def sample_assignment(self, global_step: int, sample_idx: int) -> WindowAssignment:
        """Return exact ``(stratum, window_id, epoch, shard_uri)`` for ``(step, sample_idx)``."""
        if sample_idx < 0 or sample_idx >= self.global_batch_size:
            raise ValueError(
                f"sample_idx {sample_idx} out of range [0, {self.global_batch_size})"
            )
        global_slot = global_step * self.global_batch_size + sample_idx
        stratum, window_id, epoch = self.scheduler.assignment_at(global_slot)
        shard = self._locate_shard(stratum, window_id)
        return WindowAssignment(
            stratum=stratum,
            window_id=window_id,
            epoch=epoch,
            shard_uri=shard.uri,
        )

    def _load_window_with_assignment(
        self, stratum: str, window_id: int, epoch: int
    ) -> tuple[np.ndarray, np.ndarray, WindowAssignment]:
        shard = self._locate_shard(stratum, window_id)
        rg_idx, row_in_rg = self._locate_row_group(shard, window_id)
        rg_entry = self._store.read_row_group(shard, rg_idx)
        text = self._read_row_text(rg_entry, row_in_rg)
        if len(text) != self.seq_len:
            raise ValueError(
                f"Expected fixed window length {self.seq_len} in {shard.uri} "
                f"(stratum={stratum}, window_id={window_id}), got {len(text)}"
            )
        encoded = encode_dna(text)
        self.touched_shards.add(shard.uri)
        self.touched_strata.add(stratum)
        return (
            encoded.input_ids,
            encoded.is_lowercase,
            WindowAssignment(
                stratum=stratum,
                window_id=window_id,
                epoch=epoch,
                shard_uri=shard.uri,
            ),
        )

    def sample_batch_with_meta(
        self,
        global_step: int,
        sample_indices: list[int] | range,
    ) -> tuple[
        MlmMaskedBatch, tuple[str, ...], tuple[str, ...], tuple[WindowAssignment, ...]
    ]:
        """Build a deterministic sequential BERT MLM batch plus touched metadata & assignments."""
        indices = [int(i) for i in sample_indices]
        if not indices:
            raise ValueError("sample_indices must be non-empty")
        for idx in indices:
            if idx < 0 or idx >= self.global_batch_size:
                raise ValueError(
                    f"sample_idx {idx} out of range [0, {self.global_batch_size})"
                )

        step_slots = self.scheduler.assignments_range(
            global_step * self.global_batch_size, self.global_batch_size
        )

        raw_ids: list[np.ndarray] = []
        raw_lower: list[np.ndarray] = []
        assignments: list[WindowAssignment] = []
        step_shards: set[str] = set()
        step_strata: set[str] = set()

        for s_idx in indices:
            stratum, window_id, epoch = step_slots[s_idx]
            seq_ids, seq_lower, asgn = self._load_window_with_assignment(
                stratum, window_id, epoch
            )
            raw_ids.append(seq_ids)
            raw_lower.append(seq_lower)
            assignments.append(asgn)
            step_shards.add(asgn.shard_uri)
            step_strata.add(asgn.stratum)

        batch_ids = np.stack(raw_ids, axis=0)
        batch_lower = np.stack(raw_lower, axis=0)

        out_ids = np.empty_like(batch_ids)
        out_labels = np.empty_like(batch_ids)
        out_lower = np.empty_like(batch_lower)
        out_attn = np.empty_like(batch_lower)
        out_rc = np.empty(len(indices), dtype=bool)

        for i, (s_idx, asgn) in enumerate(zip(indices, assignments, strict=True)):
            rng = np.random.default_rng(
                mask_rng_seed_64(self.seed, global_step, s_idx, asgn.epoch)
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
            tuple(assignments),
        )

    def sample_batch(
        self,
        global_step: int,
        sample_indices: list[int] | range,
    ) -> MlmMaskedBatch:
        """Build a deterministic sequential BERT MLM batch for ``(global_step, sample_indices)``."""
        batch, _shards, _strata, _asgns = self.sample_batch_with_meta(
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
    global_batch_size: int,
    sample_indices: list[int],
    seed: int,
    seq_len: int,
    stratum_weights: dict[str, float] | None,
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
            global_batch_size=global_batch_size,
            sample_indices=sample_indices,
            seed=seed,
            seq_len=seq_len,
            stratum_weights=stratum_weights,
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
            batch, step_shards, step_strata, assignments = inner._next_batch_full(step)
            msg: tuple[Any, ...] = (
                "ok",
                step,
                _pack_batch_for_ipc(batch),
                step_shards,
                step_strata,
                assignments,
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
    """Bounded multi-threaded (optionally out-of-process) sequential prefetch loader.

    Shares a single row-group store (and optional node-shared Arrow IPC mmap disk cache)
    across worker threads and keeps batches bitwise-identical to
    ``SequentialParquetSampler``.
    """

    def __init__(
        self,
        shards: list[ParquetShardInfo] | tuple[ParquetShardInfo, ...],
        *,
        start_step: int,
        end_step: int,
        global_batch_size: int,
        sample_indices: list[int] | range,
        seed: int = 42,
        seq_len: int = PINNED_PHASE1_WINDOW_SIZE,
        stratum_weights: dict[str, float] | None = None,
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
        self._global_batch_size = int(global_batch_size)
        self._sample_indices = list(sample_indices)
        self._seed = int(seed)
        self._seq_len = int(seq_len)
        self._stratum_weights = (
            dict(stratum_weights) if stratum_weights is not None else None
        )
        self._mask_prob = float(mask_prob)
        self._rc_prob = float(rc_prob)
        self._validate_schema = bool(validate_schema)
        self._num_workers = max(0, int(num_workers))
        self._prefetch_steps = max(0, int(prefetch_steps))
        self._local_cache_dir = (
            str(local_cache_dir) if local_cache_dir is not None else None
        )
        self._local_cache_max_bytes = int(local_cache_max_bytes)
        self._use_subprocess = bool(use_subprocess)

        self.touched_shards: set[str] = set()
        self.touched_strata: set[str] = set()
        self.last_assignments: tuple[WindowAssignment, ...] = ()

        self._tls = threading.local()
        self._shared_store: _SharedRowGroupStore | None = None
        self._sync_sampler: SequentialParquetSampler | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._queue: deque[
            tuple[
                int,
                Future[
                    tuple[
                        MlmMaskedBatch,
                        tuple[str, ...],
                        tuple[str, ...],
                        tuple[WindowAssignment, ...],
                    ]
                ],
            ]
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
                        self._global_batch_size,
                        self._sample_indices,
                        self._seed,
                        self._seq_len,
                        self._stratum_weights,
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
                self._executor = ThreadPoolExecutor(
                    max_workers=self._num_workers,
                    thread_name_prefix="parquet-prefetch",
                )
                self._fill_queue()
        else:
            self._sync_sampler = self._make_sampler()

    def _make_sampler(self) -> SequentialParquetSampler:
        return SequentialParquetSampler(
            self._shards,
            global_batch_size=self._global_batch_size,
            seed=self._seed,
            seq_len=self._seq_len,
            stratum_weights=self._stratum_weights,
            mask_prob=self._mask_prob,
            rc_prob=self._rc_prob,
            validate_schema=self._validate_schema,
            local_cache_dir=self._local_cache_dir,
            local_cache_max_bytes=self._local_cache_max_bytes,
            _shared_store=self._shared_store,
        )

    def _thread_sampler(self) -> SequentialParquetSampler:
        sampler: SequentialParquetSampler | None = getattr(self._tls, "sampler", None)
        if sampler is None:
            sampler = self._make_sampler()
            self._tls.sampler = sampler
        return sampler

    def _load_step(
        self, step: int
    ) -> tuple[
        MlmMaskedBatch, tuple[str, ...], tuple[str, ...], tuple[WindowAssignment, ...]
    ]:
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

    def _next_batch_full(
        self, step: int
    ) -> tuple[
        MlmMaskedBatch, tuple[str, ...], tuple[str, ...], tuple[WindowAssignment, ...]
    ]:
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
            (
                _status,
                queued_step,
                packed_batch,
                step_shards,
                step_strata,
                assignments,
            ) = msg
            if queued_step != step:
                raise ValueError(f"Expected step {queued_step}, got {step}")
            return (
                _unpack_batch_from_ipc(packed_batch),
                step_shards,
                step_strata,
                assignments,
            )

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
        batch, step_shards, step_strata, assignments = self._next_batch_full(step)
        self.touched_shards.update(step_shards)
        self.touched_strata.update(step_strata)
        self.last_assignments = assignments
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
            if self._shared_store is not None:
                self._shared_store.close()
                self._shared_store = None
            if self._sync_sampler is not None:
                self._sync_sampler.close()
        self._sync_sampler = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()
