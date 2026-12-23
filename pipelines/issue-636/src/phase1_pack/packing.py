"""Lossless 8,192-token packing, exact global shuffle, and Zstd Parquet writing."""

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

WINDOW_SIZE = 8192
ROW_GROUP_WINDOWS = 8192
DEFAULT_SHUFFLE_SEED = 42
DELIMITER_CHAR = "\n"
DELIMITER_BYTE = b"\n"

# Target ~100k windows/shard (~800 MiB raw, ~250-300 MiB Zstd Parquet).
DEFAULT_TARGET_SHARD_WINDOWS = 100_000
MIN_MULTI_SHARD_WINDOWS = 50_000

PINNED_INPUT_PREFIX = "s3://marin-us-east-02a/MarinDNA/data/opengenome2/phase1-300b-v1"
PINNED_OUTPUT_PREFIX = "s3://marin-us-east-02a/MarinDNA/data/opengenome2/phase1-300b-8k-v1"
PINNED_INPUT_MANIFEST_CANONICAL_SHA256 = (
    "dac2b49093e6a5fd6710ae5e52e261a4d462cf16bf68e9c687088a64933516e7"
)
PINNED_OPENGENOME2_DATASET = "arcinstitute/opengenome2"
PINNED_OPENGENOME2_REVISION = "84d2a7e690c8bb395d1f4868822dfa031ea561c6"

OUTPUT_ARROW_SCHEMA = pa.schema(
    [
        pa.field("window_id", pa.uint64(), nullable=False),
        pa.field("text", pa.string(), nullable=False),
    ]
)

_BUCKET_REC_DTYPE = np.dtype([("slot", "<u4"), ("text", f"V{WINDOW_SIZE}")])
_BUCKET_REC_BYTES = WINDOW_SIZE + 4


def _build_byte_masks() -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    input_valid = np.zeros(256, dtype=bool)
    output_valid = np.zeros(256, dtype=bool)
    is_lower = np.zeros(256, dtype=bool)
    is_stitch = np.zeros(256, dtype=bool)
    is_newline = np.zeros(256, dtype=bool)
    is_n = np.zeros(256, dtype=bool)
    is_iupac_other = np.zeros(256, dtype=bool)
    is_gc = np.zeros(256, dtype=bool)

    for ch in "ACGT":
        input_valid[ord(ch)] = True
        input_valid[ord(ch.lower())] = True
        is_lower[ord(ch.lower())] = True
    for ch in "CG":
        is_gc[ord(ch)] = True
        is_gc[ord(ch.lower())] = True
    for ch in "N":
        input_valid[ord(ch)] = True
        input_valid[ord(ch.lower())] = True
        is_lower[ord(ch.lower())] = True
        is_n[ord(ch)] = True
        is_n[ord(ch.lower())] = True
    # Rare IUPAC ambiguity codes plus inosine ('I'/'i', present in ncrna).
    for ch in "BDHIKMRSVWXY":
        input_valid[ord(ch)] = True
        input_valid[ord(ch.lower())] = True
        is_lower[ord(ch.lower())] = True
        is_iupac_other[ord(ch)] = True
        is_iupac_other[ord(ch.lower())] = True
    input_valid[ord("@")] = True
    is_stitch[ord("@")] = True

    output_valid[:] = input_valid
    output_valid[ord("\n")] = True
    is_newline[ord("\n")] = True
    return (
        input_valid,
        output_valid,
        is_lower,
        is_stitch,
        is_newline,
        is_n,
        is_iupac_other,
        is_gc,
    )


(
    INPUT_VALID_MASK,
    OUTPUT_VALID_MASK,
    LOWER_MASK,
    STITCH_MASK,
    NEWLINE_MASK,
    N_MASK,
    IUPAC_OTHER_MASK,
    GC_MASK,
) = _build_byte_masks()


@dataclass(frozen=True)
class ByteStats:
    """Exact ASCII byte-composition counts derived from a 256-bin uint64 histogram."""

    total_bytes: int
    lowercase: int
    stitch: int
    newline: int
    n_base: int
    iupac_other: int
    gc: int
    at: int

    def to_dict(self) -> dict[str, int]:
        return {
            "total_bytes": int(self.total_bytes),
            "lowercase": int(self.lowercase),
            "stitch": int(self.stitch),
            "newline": int(self.newline),
            "n_base": int(self.n_base),
            "iupac_other": int(self.iupac_other),
            "gc": int(self.gc),
            "at": int(self.at),
        }

    def __add__(self, other: "ByteStats") -> "ByteStats":
        return ByteStats(
            total_bytes=self.total_bytes + other.total_bytes,
            lowercase=self.lowercase + other.lowercase,
            stitch=self.stitch + other.stitch,
            newline=self.newline + other.newline,
            n_base=self.n_base + other.n_base,
            iupac_other=self.iupac_other + other.iupac_other,
            gc=self.gc + other.gc,
            at=self.at + other.at,
        )


def empty_histogram() -> np.ndarray:
    """Return a zeroed 256-bin uint64 byte histogram."""
    return np.zeros(256, dtype=np.uint64)


def update_histogram(hist: np.ndarray, byte_arr: np.ndarray, *, allow_newline: bool) -> None:
    """Accumulate byte counts into ``hist`` and validate the ASCII alphabet."""
    if byte_arr.size == 0:
        return
    counts = np.bincount(byte_arr, minlength=256).astype(np.uint64, copy=False)
    valid_mask = OUTPUT_VALID_MASK if allow_newline else INPUT_VALID_MASK
    invalid_count = int(counts[~valid_mask].sum())
    if invalid_count > 0:
        bad_bytes = [int(i) for i in np.flatnonzero(counts & (~valid_mask))]
        raise ValueError(
            f"Encountered {invalid_count} invalid byte(s): {bad_bytes!r} "
            f"(chars={[chr(b) for b in bad_bytes]!r})"
        )
    hist += counts


def stats_from_histogram(hist: np.ndarray) -> ByteStats:
    """Summarize exact byte composition from a validated 256-bin histogram."""
    total = int(hist.sum())
    gc = int(hist[GC_MASK].sum())
    at = int(hist[ord("A")] + hist[ord("T")] + hist[ord("a")] + hist[ord("t")])
    return ByteStats(
        total_bytes=total,
        lowercase=int(hist[LOWER_MASK].sum()),
        stitch=int(hist[STITCH_MASK].sum()),
        newline=int(hist[NEWLINE_MASK].sum()),
        n_base=int(hist[N_MASK].sum()),
        iupac_other=int(hist[IUPAC_OTHER_MASK].sum()),
        gc=gc,
        at=at,
    )


def stratum_shuffle_seed(seed: int, stratum: str) -> int:
    """Derive a deterministic 64-bit per-stratum shuffle seed from ``(seed, stratum)``."""
    digest = hashlib.sha256(f"{seed}:{stratum}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def build_global_permutation(num_windows: int, *, seed: int, stratum: str) -> np.ndarray:
    """Build an exact uniform random bijection over ``0..num_windows - 1``."""
    if num_windows <= 0:
        raise ValueError(f"num_windows must be positive, got {num_windows}")
    if num_windows > np.iinfo(np.uint32).max:
        raise ValueError(f"num_windows exceeds uint32 range: {num_windows}")
    s_seed = stratum_shuffle_seed(seed, stratum)
    rng = np.random.default_rng([int(seed) & ((1 << 64) - 1), s_seed])
    perm = rng.permutation(num_windows).astype(np.uint32, copy=False)
    return perm


def plan_shard_ranges(
    num_windows: int,
    *,
    target_shard_windows: int = DEFAULT_TARGET_SHARD_WINDOWS,
    min_multi_shard_windows: int = MIN_MULTI_SHARD_WINDOWS,
) -> tuple[int, list[tuple[int, int]]]:
    """Return ``(shard_size, [(start, end), ...])`` partitioning ``0..num_windows``."""
    if num_windows <= 0:
        raise ValueError(f"num_windows must be positive, got {num_windows}")
    if num_windows < min_multi_shard_windows:
        return num_windows, [(0, num_windows)]
    num_shards = max(2, math.ceil(num_windows / target_shard_windows))
    shard_size = math.ceil(num_windows / num_shards)
    ranges: list[tuple[int, int]] = []
    start = 0
    while start < num_windows:
        end = min(num_windows, start + shard_size)
        ranges.append((start, end))
        start = end
    return shard_size, ranges


class StreamPacker:
    """Incrementally concatenate records with trailing ``\\n`` and emit 8,192-byte windows."""

    def __init__(self, *, window_size: int = WINDOW_SIZE) -> None:
        self.window_size = int(window_size)
        self._carry = bytearray()
        self.input_records = 0
        self.input_bp = 0
        self.input_tokens = 0
        self.windows_emitted = 0

    def feed(
        self,
        records: list[str],
        *,
        input_hist: np.ndarray,
    ) -> tuple[int, int, np.ndarray]:
        """Consume a batch of record strings and return any complete fixed windows."""
        if not records:
            return 0, 0, np.empty((0, self.window_size), dtype=np.uint8)
        n_rec = len(records)
        joined = DELIMITER_CHAR.join(records)
        try:
            raw_joined = joined.encode("ascii")
        except UnicodeEncodeError as exc:
            raise ValueError("Input DNA records must contain ASCII characters only") from exc

        # Exact bp excludes the (n_rec - 1) inserted separators.
        bp_in_batch = len(raw_joined) - (n_rec - 1)
        if bp_in_batch < 0:
            raise ValueError(f"Invalid bp calculation: {bp_in_batch}")

        # Validate input alphabet (including rejecting any embedded '\n') via a raw check
        # using one combined byte histogram minus the exact inserted delimiter count.
        joined_u8 = np.frombuffer(raw_joined, dtype=np.uint8)
        counts = np.bincount(joined_u8, minlength=256).astype(np.uint64, copy=False)
        expected_sep = n_rec - 1
        actual_nl = int(counts[ord("\n")])
        if actual_nl != expected_sep:
            raise ValueError(
                f"Input records contain embedded newline character(s): "
                f"found {actual_nl}, expected {expected_sep} separators"
            )
        counts[ord("\n")] = 0
        invalid_count = int(counts[~INPUT_VALID_MASK].sum())
        if invalid_count > 0:
            bad_bytes = [int(i) for i in np.flatnonzero(counts & (~INPUT_VALID_MASK))]
            raise ValueError(f"Encountered {invalid_count} invalid input byte(s): {bad_bytes!r}")
        input_hist += counts

        self.input_records += n_rec
        self.input_bp += bp_in_batch
        self.input_tokens += bp_in_batch + n_rec

        self._carry.extend(raw_joined)
        self._carry.extend(DELIMITER_BYTE)

        n_win = len(self._carry) // self.window_size
        if n_win == 0:
            return n_rec, bp_in_batch, np.empty((0, self.window_size), dtype=np.uint8)

        consume = n_win * self.window_size
        out_u8 = (
            np.frombuffer(self._carry, dtype=np.uint8, count=consume)
            .reshape(n_win, self.window_size)
            .copy()
        )
        del self._carry[:consume]
        self.windows_emitted += n_win
        return n_rec, bp_in_batch, out_u8

    def remainder_bytes(self) -> bytes:
        """Return the single trailing partial remainder (< window_size bytes)."""
        assert len(self._carry) < self.window_size
        return bytes(self._carry)


def scatter_windows_to_buckets(
    windows_u8: np.ndarray,
    perm: np.ndarray,
    *,
    start_pack_idx: int,
    shard_size: int,
    bucket_files: list[Any],
    export_hist: np.ndarray,
) -> None:
    """Assign each packed window its exact global ``window_id`` and append to its bucket file."""
    n_win = int(windows_u8.shape[0])
    if n_win == 0:
        return
    if windows_u8.shape[1] != WINDOW_SIZE:
        raise ValueError(f"Expected window width {WINDOW_SIZE}, got {windows_u8.shape[1]}")

    update_histogram(export_hist, windows_u8.ravel(), allow_newline=True)

    wids = perm[start_pack_idx : start_pack_idx + n_win]
    bucket_ids = wids // shard_size
    slots = (wids - bucket_ids * shard_size).astype(np.uint32, copy=False)

    order = np.argsort(bucket_ids, kind="stable")
    sorted_buckets = bucket_ids[order]
    sorted_slots = slots[order]
    sorted_windows = windows_u8[order]

    recs = np.empty(n_win, dtype=_BUCKET_REC_DTYPE)
    recs["slot"] = sorted_slots
    recs["text"] = np.ascontiguousarray(sorted_windows).view(f"V{WINDOW_SIZE}").ravel()

    boundaries = np.flatnonzero(sorted_buckets[1:] != sorted_buckets[:-1]) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [n_win]))
    for s, e in zip(starts.tolist(), ends.tolist(), strict=True):
        b_idx = int(sorted_buckets[s])
        bucket_files[b_idx].write(recs[s:e].tobytes())


def write_ordered_shard_parquet(
    bucket_path: Path,
    parquet_path: Path,
    *,
    window_id_start: int,
    window_id_end: int,
    row_group_windows: int = ROW_GROUP_WINDOWS,
    zstd_level: int = 3,
) -> tuple[ByteStats, int]:
    """Reorder one bucket file into exact contiguous ``window_id`` order and write Zstd Parquet."""
    expected_n = window_id_end - window_id_start
    if expected_n <= 0:
        raise ValueError(f"Invalid shard range [{window_id_start}, {window_id_end})")
    expected_bytes = expected_n * _BUCKET_REC_BYTES
    actual_bytes = bucket_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"Bucket {bucket_path} byte size {actual_bytes} != expected {expected_bytes} "
            f"for {expected_n} windows"
        )

    raw = bucket_path.read_bytes()
    recs = np.frombuffer(raw, dtype=_BUCKET_REC_DTYPE)
    if len(recs) != expected_n:
        raise ValueError(f"Bucket {bucket_path} record count {len(recs)} != {expected_n}")

    slots = recs["slot"]
    if int(slots.max()) >= expected_n:
        raise ValueError(f"Bucket {bucket_path} contains out-of-range slot {int(slots.max())}")
    seen = np.zeros(expected_n, dtype=bool)
    seen[slots] = True
    if not bool(seen.all()):
        missing_count = int((~seen).sum())
        raise ValueError(f"Bucket {bucket_path} missing {missing_count} window slot(s)")

    raw_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(expected_n, _BUCKET_REC_BYTES)
    ordered = np.empty((expected_n, WINDOW_SIZE), dtype=np.uint8)
    ordered[slots] = raw_u8[:, 4:]
    del raw, raw_u8, recs, seen, slots

    shard_hist = empty_histogram()
    update_histogram(shard_hist, ordered.ravel(), allow_newline=True)

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    num_row_groups = 0
    with pq.ParquetWriter(
        str(parquet_path),
        schema=OUTPUT_ARROW_SCHEMA,
        compression="zstd",
        compression_level=zstd_level,
        use_dictionary=False,
    ) as writer:
        for offset in range(0, expected_n, row_group_windows):
            end = min(expected_n, offset + row_group_windows)
            n_rg = end - offset
            rg_bytes = np.ascontiguousarray(ordered[offset:end])
            offsets_arr = np.arange(n_rg + 1, dtype=np.int32) * WINDOW_SIZE
            text_arr = pa.Array.from_buffers(
                pa.string(),
                n_rg,
                [None, pa.py_buffer(offsets_arr), pa.py_buffer(rg_bytes)],
            )
            wid_arr = pa.array(
                np.arange(window_id_start + offset, window_id_start + end, dtype=np.uint64),
                type=pa.uint64(),
            )
            table = pa.Table.from_arrays([wid_arr, text_arr], schema=OUTPUT_ARROW_SCHEMA)
            writer.write_table(table, row_group_size=n_rg)
            num_row_groups += 1

    return stats_from_histogram(shard_hist), num_row_groups


def verify_output_shard_file(
    parquet_path_or_handle: Any,
    *,
    expected_window_id_start: int,
    expected_window_id_end: int,
    uri: str,
) -> tuple[ByteStats, int]:
    """Verify schema, contiguous ``window_id``, exact 8,192-byte rows, and valid ASCII alphabet."""
    pf = pq.ParquetFile(parquet_path_or_handle)
    schema = pf.schema_arrow
    if schema.names != ["window_id", "text"]:
        raise ValueError(f"{uri}: unexpected columns {schema.names}")
    if schema.field("window_id").type != pa.uint64():
        raise ValueError(f"{uri}: window_id type {schema.field('window_id').type} != uint64")
    if schema.field("text").type not in (pa.string(), pa.large_string()):
        raise ValueError(f"{uri}: text type {schema.field('text').type} != string")

    hist = empty_histogram()
    expected_cur = expected_window_id_start
    total_rows = 0
    for rg_idx in range(pf.num_row_groups):
        table = pf.read_row_group(rg_idx, columns=["window_id", "text"], use_threads=False)
        wid_col = table.column("window_id")
        txt_col = table.column("text")
        if wid_col.null_count != 0 or txt_col.null_count != 0:
            raise ValueError(f"{uri} rg={rg_idx}: contains null values")

        wids = wid_col.to_numpy(zero_copy_only=False)
        n_rows = len(wids)
        expected_wids = np.arange(expected_cur, expected_cur + n_rows, dtype=np.uint64)
        if not np.array_equal(wids, expected_wids):
            raise ValueError(
                f"{uri} rg={rg_idx}: window_id range mismatch "
                f"(expected {expected_cur}..{expected_cur + n_rows})"
            )
        expected_cur += n_rows
        total_rows += n_rows

        # Verify exact 8,192-byte string lengths directly from Arrow offsets + data buffers.
        for chunk in txt_col.chunks:
            bufs = chunk.buffers()
            off_dtype = np.int64 if pa.types.is_large_string(chunk.type) else np.int32
            offsets = np.frombuffer(bufs[1], dtype=off_dtype)
            c_off = int(chunk.offset)
            c_len = len(chunk)
            c_offsets = offsets[c_off : c_off + c_len + 1]
            lengths = np.diff(c_offsets)
            if not bool(np.all(lengths == WINDOW_SIZE)):
                bad_min = int(lengths.min())
                bad_max = int(lengths.max())
                raise ValueError(
                    f"{uri} rg={rg_idx}: row byte length outside {WINDOW_SIZE} "
                    f"(min={bad_min}, max={bad_max})"
                )
            b_start = int(c_offsets[0])
            b_end = int(c_offsets[-1])
            data_u8 = np.frombuffer(bufs[2], dtype=np.uint8, count=b_end - b_start, offset=b_start)
            update_histogram(hist, data_u8, allow_newline=True)

    if expected_cur != expected_window_id_end:
        raise ValueError(
            f"{uri}: window_id ended at {expected_cur}, expected {expected_window_id_end}"
        )
    if total_rows != (expected_window_id_end - expected_window_id_start):
        raise ValueError(f"{uri}: row count mismatch")
    return stats_from_histogram(hist), pf.num_row_groups


def compute_uniformity_summary(shard_stats: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute cross-shard composition uniformity metrics across output shards in a stratum."""
    if not shard_stats:
        return {"num_shards": 0}
    metrics = ("lowercase_rate", "stitch_rate", "newline_rate", "n_rate", "gc_rate")
    summary: dict[str, Any] = {"num_shards": len(shard_stats)}
    for key in metrics:
        vals = np.array([float(s[key]) for s in shard_stats], dtype=np.float64)
        mean = float(vals.mean())
        std = float(vals.std(ddof=0))
        summary[key] = {
            "mean": mean,
            "std": std,
            "min": float(vals.min()),
            "max": float(vals.max()),
            "cv": float(std / mean) if mean > 0.0 else 0.0,
            "max_abs_dev": float(np.max(np.abs(vals - mean))),
        }
    return summary
