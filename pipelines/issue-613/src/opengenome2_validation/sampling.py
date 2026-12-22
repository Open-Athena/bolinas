"""Deterministic single-count without-replacement sampling with exclusions."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

NUM_HASH_BUCKETS = 4096
BUCKET_SHIFT = 52  # 64 - 12 = 52 -> maps uint64 to [0, 4096)
BUCKET_SCAN_CHUNK = 128
_MASK64 = 0xFFFFFFFFFFFFFFFF
_SPLITMIX_GAMMA = np.uint64(0x9E3779B97F4A7C15)
_SPLITMIX_C1 = np.uint64(0xBF58476D1CE4E5B9)
_SPLITMIX_C2 = np.uint64(0x94D049BB133111EB)


def _splitmix64_scalar(value: int) -> int:
    z = (value + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def hash_record_keys(
    seed: int, stratum_index: int, shard_index: int, num_records: int
) -> np.ndarray:
    """Compute deterministic 64-bit pseudo-random keys for records ``0..num_records-1``."""
    if num_records < 0:
        raise ValueError(f"num_records must be non-negative, got {num_records}")
    if num_records == 0:
        return np.empty(0, dtype=np.uint64)

    # Fold (seed, stratum_index, shard_index) into an independent 64-bit salt.
    salt = _splitmix64_scalar(seed & _MASK64)
    salt = _splitmix64_scalar(salt ^ (stratum_index & _MASK64))
    salt = _splitmix64_scalar(salt ^ (shard_index & _MASK64))

    idx = np.arange(num_records, dtype=np.uint64)
    z = idx + np.uint64(salt) + _SPLITMIX_GAMMA
    z = (z ^ (z >> np.uint64(30))) * _SPLITMIX_C1
    z = (z ^ (z >> np.uint64(27))) * _SPLITMIX_C2
    z = z ^ (z >> np.uint64(31))
    return z


@dataclass(frozen=True)
class SkippedRecord:
    """Oversized tail record skipped because stopping earlier would leave >1% shortfall."""

    stratum_shard_index: int
    record_index: int
    bp: int
    tokens: int
    running_tokens_before: int


@dataclass(frozen=True)
class ShardSelection:
    """Exact selected record indices and token totals for one shard."""

    global_shard_index: int
    stratum_shard_index: int
    selected_indices: np.ndarray  # sorted unique uint64 record indices
    selected_records: int
    selected_bp: int
    selected_tokens: int
    excluded_records: int


@dataclass(frozen=True)
class StratumSelectionSummary:
    """Auditable selection summary for one stratum."""

    stratum_id: str
    stratum_index: int
    target_tokens: int
    select_all_eligible: bool
    boundary_bucket: int
    selected_records: int
    selected_bp: int
    selected_tokens: int
    source_total_records: int
    source_total_bp: int
    source_total_tokens: int
    excluded_records: int
    eligible_records: int
    eligible_bp: int
    eligible_tokens: int
    skipped_oversized_records: tuple[SkippedRecord, ...]
    last_selected_hash: int | None
    last_selected_shard_index: int | None
    last_selected_record_index: int | None


def _eligible_mask(n_rec: int, excl: np.ndarray) -> np.ndarray:
    eligible = np.ones(n_rec, dtype=bool)
    if excl.size == 0:
        return eligible
    if int(excl.max()) >= n_rec:
        raise ValueError(f"Excluded record index {int(excl.max())} >= shard size {n_rec}")
    if excl.size > 1 and not bool(np.all(excl[1:] > excl[:-1])):
        raise ValueError("Excluded record indices must be strictly increasing and unique")
    eligible[excl] = False
    return eligible


def _exceeds_one_percent_shortfall(running_tokens: int, target_tokens: int) -> bool:
    """Return True if ``running_tokens`` is strictly more than 1% below ``target_tokens``."""
    return running_tokens * 100 < 99 * target_tokens


def plan_stratum_selection_with_exclusions(
    *,
    seed: int,
    stratum_id: str,
    stratum_index: int,
    target_tokens: int,
    shard_indices: Iterable[tuple[int, int]],
    load_shard_bp: Callable[[int], np.ndarray],
    load_shard_excluded: Callable[[int], np.ndarray],
) -> tuple[StratumSelectionSummary, list[ShardSelection]]:
    """Select an exact single-count subset <= ``target_tokens`` excluding prior exports.

    Candidate (non-excluded) records are scanned in deterministic hash order
    ``(hash_key, stratum_shard_index, record_index)``, stopping when adding the next
    record would exceed ``target_tokens``. If stopping before an oversized record would
    leave the stratum strictly more than 1% below ``target_tokens``, that record is
    skipped and scanning continues.
    """
    if target_tokens <= 0:
        raise ValueError(f"target_tokens must be positive, got {target_tokens}")

    shards = list(shard_indices)
    if not shards:
        raise ValueError(f"No shards supplied for stratum {stratum_id}")

    bucket_tokens = np.zeros(NUM_HASH_BUCKETS, dtype=np.uint64)
    bucket_records = np.zeros(NUM_HASH_BUCKETS, dtype=np.uint64)
    bucket_bp = np.zeros(NUM_HASH_BUCKETS, dtype=np.uint64)
    shard_meta: list[tuple[int, int, int, int, int, int]] = []

    source_total_records = 0
    source_total_bp = 0
    source_total_tokens = 0
    excluded_total_records = 0
    eligible_total_records = 0
    eligible_total_bp = 0
    eligible_total_tokens = 0

    for global_idx, stratum_shard_idx in shards:
        bp = np.asarray(load_shard_bp(global_idx), dtype=np.uint64)
        n_rec = int(bp.shape[0])
        s_bp = int(bp.sum(dtype=np.uint64))
        s_tok = s_bp + n_rec
        source_total_records += n_rec
        source_total_bp += s_bp
        source_total_tokens += s_tok

        excl = np.asarray(load_shard_excluded(global_idx), dtype=np.uint64)
        eligible = _eligible_mask(n_rec, excl)
        n_excl = int(excl.size)
        n_elig = n_rec - n_excl
        excluded_total_records += n_excl
        shard_meta.append((global_idx, stratum_shard_idx, n_rec, s_bp, n_excl, n_elig))

        if n_elig == 0:
            continue

        elig_bp = bp[eligible]
        e_bp = int(elig_bp.sum(dtype=np.uint64))
        e_tok = e_bp + n_elig
        eligible_total_records += n_elig
        eligible_total_bp += e_bp
        eligible_total_tokens += e_tok

        keys = hash_record_keys(seed, stratum_index, stratum_shard_idx, n_rec)
        elig_keys = keys[eligible]
        buckets = (elig_keys >> np.uint64(BUCKET_SHIFT)).astype(np.intp)
        elig_tok = elig_bp + np.uint64(1)
        bucket_records += np.bincount(buckets, minlength=NUM_HASH_BUCKETS).astype(np.uint64)
        bucket_bp += np.bincount(buckets, weights=elig_bp, minlength=NUM_HASH_BUCKETS).astype(
            np.uint64
        )
        bucket_tokens += np.bincount(buckets, weights=elig_tok, minlength=NUM_HASH_BUCKETS).astype(
            np.uint64
        )

    if eligible_total_tokens < target_tokens:
        raise ValueError(
            f"Stratum {stratum_id!r} has only {eligible_total_tokens:,} eligible tokens after "
            f"exclusions, which is less than target {target_tokens:,}"
        )

    if eligible_total_tokens == target_tokens:
        per_shard_all: list[ShardSelection] = []
        for global_idx, stratum_shard_idx, n_rec, _, n_excl, n_elig in shard_meta:
            bp = np.asarray(load_shard_bp(global_idx), dtype=np.uint64)
            excl = np.asarray(load_shard_excluded(global_idx), dtype=np.uint64)
            eligible = _eligible_mask(n_rec, excl)
            sel_idx = np.flatnonzero(eligible).astype(np.uint64)
            sel_bp = int(bp[sel_idx].sum(dtype=np.uint64))
            per_shard_all.append(
                ShardSelection(
                    global_shard_index=global_idx,
                    stratum_shard_index=stratum_shard_idx,
                    selected_indices=sel_idx,
                    selected_records=n_elig,
                    selected_bp=sel_bp,
                    selected_tokens=sel_bp + n_elig,
                    excluded_records=n_excl,
                )
            )
        summary_all = StratumSelectionSummary(
            stratum_id=stratum_id,
            stratum_index=stratum_index,
            target_tokens=target_tokens,
            select_all_eligible=True,
            boundary_bucket=NUM_HASH_BUCKETS,
            selected_records=eligible_total_records,
            selected_bp=eligible_total_bp,
            selected_tokens=eligible_total_tokens,
            source_total_records=source_total_records,
            source_total_bp=source_total_bp,
            source_total_tokens=source_total_tokens,
            excluded_records=excluded_total_records,
            eligible_records=eligible_total_records,
            eligible_bp=eligible_total_bp,
            eligible_tokens=eligible_total_tokens,
            skipped_oversized_records=(),
            last_selected_hash=None,
            last_selected_shard_index=None,
            last_selected_record_index=None,
        )
        return summary_all, per_shard_all

    # Every record in buckets < boundary_bucket has cumulative sum strictly < target_tokens,
    # so all eligible records in buckets < boundary_bucket fit unconditionally.
    cum_tokens = np.cumsum(bucket_tokens, dtype=np.uint64)
    boundary_bucket = int(np.searchsorted(cum_tokens, np.uint64(target_tokens), side="left"))

    running_records = int(bucket_records[:boundary_bucket].sum()) if boundary_bucket > 0 else 0
    running_bp = int(bucket_bp[:boundary_bucket].sum()) if boundary_bucket > 0 else 0
    running_tokens = int(cum_tokens[boundary_bucket - 1]) if boundary_bucket > 0 else 0

    extra_selected_by_shard: dict[int, list[int]] = {
        stratum_shard_idx: [] for _, stratum_shard_idx, _, _, _, _ in shard_meta
    }
    skipped_oversized: list[SkippedRecord] = []
    last_selected: tuple[int, int, int] | None = None
    stopped = False

    # Scan boundary_bucket alone first; continue in chunks only if oversized tail skipping
    # leaves the stratum needing records from later buckets.
    scan_ranges: list[tuple[int, int]] = [(boundary_bucket, boundary_bucket + 1)]
    for b_start in range(boundary_bucket + 1, NUM_HASH_BUCKETS, BUCKET_SCAN_CHUNK):
        scan_ranges.append((b_start, min(b_start + BUCKET_SCAN_CHUNK, NUM_HASH_BUCKETS)))

    for b_start, b_end in scan_ranges:
        if stopped:
            break
        if int(bucket_records[b_start:b_end].sum()) == 0:
            continue

        c_keys: list[np.ndarray] = []
        c_shards: list[np.ndarray] = []
        c_recs: list[np.ndarray] = []
        c_bps: list[np.ndarray] = []

        for global_idx, stratum_shard_idx, n_rec, _, _, n_elig in shard_meta:
            if n_elig == 0:
                continue
            bp = np.asarray(load_shard_bp(global_idx), dtype=np.uint64)
            excl = np.asarray(load_shard_excluded(global_idx), dtype=np.uint64)
            eligible = _eligible_mask(n_rec, excl)
            keys = hash_record_keys(seed, stratum_index, stratum_shard_idx, n_rec)
            buckets = keys >> np.uint64(BUCKET_SHIFT)
            in_range = eligible & (buckets >= np.uint64(b_start)) & (buckets < np.uint64(b_end))
            if not np.any(in_range):
                continue
            rec_idx = np.flatnonzero(in_range).astype(np.uint64)
            c_keys.append(keys[in_range])
            c_shards.append(np.full(rec_idx.shape[0], stratum_shard_idx, dtype=np.uint64))
            c_recs.append(rec_idx)
            c_bps.append(bp[in_range])

        if not c_keys:
            continue

        all_keys = np.concatenate(c_keys)
        all_shards = np.concatenate(c_shards)
        all_recs = np.concatenate(c_recs)
        all_bps = np.concatenate(c_bps)

        order = np.lexsort((all_recs, all_shards, all_keys))
        sorted_keys = all_keys[order]
        sorted_shards = all_shards[order]
        sorted_recs = all_recs[order]
        sorted_bps = all_bps[order]

        for idx in range(sorted_keys.shape[0]):
            rec_bp = int(sorted_bps[idx])
            rec_tok = rec_bp + 1
            if running_tokens + rec_tok <= target_tokens:
                pick_shard = int(sorted_shards[idx])
                pick_rec = int(sorted_recs[idx])
                extra_selected_by_shard[pick_shard].append(pick_rec)
                running_records += 1
                running_bp += rec_bp
                running_tokens += rec_tok
                last_selected = (int(sorted_keys[idx]), pick_shard, pick_rec)
                if running_tokens == target_tokens:
                    stopped = True
                    break
            elif _exceeds_one_percent_shortfall(running_tokens, target_tokens):
                skipped_oversized.append(
                    SkippedRecord(
                        stratum_shard_index=int(sorted_shards[idx]),
                        record_index=int(sorted_recs[idx]),
                        bp=rec_bp,
                        tokens=rec_tok,
                        running_tokens_before=running_tokens,
                    )
                )
            else:
                stopped = True
                break

    if running_records == 0:
        raise ValueError(
            f"Stratum {stratum_id!r} selected 0 records; every eligible record exceeds target {target_tokens:,}"
        )

    per_shard: list[ShardSelection] = []
    for global_idx, stratum_shard_idx, n_rec, _, n_excl, n_elig in shard_meta:
        if n_elig == 0:
            per_shard.append(
                ShardSelection(
                    global_shard_index=global_idx,
                    stratum_shard_index=stratum_shard_idx,
                    selected_indices=np.empty(0, dtype=np.uint64),
                    selected_records=0,
                    selected_bp=0,
                    selected_tokens=0,
                    excluded_records=n_excl,
                )
            )
            continue

        bp = np.asarray(load_shard_bp(global_idx), dtype=np.uint64)
        excl = np.asarray(load_shard_excluded(global_idx), dtype=np.uint64)
        eligible = _eligible_mask(n_rec, excl)
        if boundary_bucket > 0:
            keys = hash_record_keys(seed, stratum_index, stratum_shard_idx, n_rec)
            prefix_mask = eligible & (
                (keys >> np.uint64(BUCKET_SHIFT)) < np.uint64(boundary_bucket)
            )
            prefix_recs = np.flatnonzero(prefix_mask).astype(np.uint64)
        else:
            prefix_recs = np.empty(0, dtype=np.uint64)

        extra_list = extra_selected_by_shard[stratum_shard_idx]
        if extra_list:
            extra_recs = np.asarray(extra_list, dtype=np.uint64)
            sel_idx = np.sort(np.concatenate([prefix_recs, extra_recs]))
        else:
            sel_idx = prefix_recs

        if sel_idx.size > 1 and not bool(np.all(sel_idx[1:] > sel_idx[:-1])):
            raise AssertionError(
                f"Duplicate selected record detected in shard {global_idx} ({stratum_id})"
            )
        if excl.size > 0 and sel_idx.size > 0:
            overlap = np.intersect1d(sel_idx, excl, assume_unique=True)
            if overlap.size > 0:
                raise AssertionError(
                    f"Selected record overlaps exclusion set in shard {global_idx}: {overlap[:5]}"
                )

        sel_rec = int(sel_idx.size)
        sel_bp = int(bp[sel_idx].sum(dtype=np.uint64)) if sel_rec > 0 else 0
        per_shard.append(
            ShardSelection(
                global_shard_index=global_idx,
                stratum_shard_index=stratum_shard_idx,
                selected_indices=sel_idx,
                selected_records=sel_rec,
                selected_bp=sel_bp,
                selected_tokens=sel_bp + sel_rec,
                excluded_records=n_excl,
            )
        )

    assert sum(s.selected_records for s in per_shard) == running_records
    assert sum(s.selected_bp for s in per_shard) == running_bp
    assert sum(s.selected_tokens for s in per_shard) == running_tokens
    assert running_tokens <= target_tokens

    summary = StratumSelectionSummary(
        stratum_id=stratum_id,
        stratum_index=stratum_index,
        target_tokens=target_tokens,
        select_all_eligible=False,
        boundary_bucket=boundary_bucket,
        selected_records=running_records,
        selected_bp=running_bp,
        selected_tokens=running_tokens,
        source_total_records=source_total_records,
        source_total_bp=source_total_bp,
        source_total_tokens=source_total_tokens,
        excluded_records=excluded_total_records,
        eligible_records=eligible_total_records,
        eligible_bp=eligible_total_bp,
        eligible_tokens=eligible_total_tokens,
        skipped_oversized_records=tuple(skipped_oversized),
        last_selected_hash=last_selected[0] if last_selected is not None else None,
        last_selected_shard_index=last_selected[1] if last_selected is not None else None,
        last_selected_record_index=last_selected[2] if last_selected is not None else None,
    )
    return summary, per_shard
