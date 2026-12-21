"""Deterministic single-count without-replacement sampling across sharded strata."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

NUM_HASH_BUCKETS = 4096
BUCKET_SHIFT = 52  # 64 - 12 = 52 -> maps uint64 to [0, 4096)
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
class ShardSelectionCount:
    """Selected counts for a single shard under a stratum cutoff."""

    global_shard_index: int
    stratum_id: str
    stratum_shard_index: int
    selected_records: int
    selected_bp: int
    selected_tokens: int
    source_id_start: int


@dataclass(frozen=True)
class StratumCutoff:
    """Exact lexicographic cutoff ``(hash, shard_index, record_index)`` for one stratum."""

    stratum_id: str
    stratum_index: int
    target_tokens: int
    select_all: bool
    cutoff_hash: int
    cutoff_shard_index: int
    cutoff_record_index: int
    selected_records: int
    selected_bp: int
    selected_tokens: int
    source_total_records: int
    source_total_bp: int
    source_total_tokens: int


def selected_mask_for_shard(
    seed: int,
    stratum_index: int,
    stratum_shard_index: int,
    num_records: int,
    cutoff: StratumCutoff,
) -> np.ndarray:
    """Return boolean selection mask of length ``num_records`` for one shard."""
    if num_records == 0:
        return np.empty(0, dtype=bool)
    if cutoff.select_all:
        return np.ones(num_records, dtype=bool)

    keys = hash_record_keys(seed, stratum_index, stratum_shard_index, num_records)
    cutoff_key = np.uint64(cutoff.cutoff_hash)
    mask = keys < cutoff_key

    if stratum_shard_index < cutoff.cutoff_shard_index:
        mask |= keys == cutoff_key
    elif stratum_shard_index == cutoff.cutoff_shard_index:
        idx = np.arange(num_records, dtype=np.int64)
        mask |= (keys == cutoff_key) & (idx <= cutoff.cutoff_record_index)

    return mask


def plan_stratum_selection(
    *,
    seed: int,
    stratum_id: str,
    stratum_index: int,
    target_tokens: int,
    shard_indices: Iterable[tuple[int, int]],
    load_shard_bp: Callable[[int], np.ndarray],
) -> tuple[StratumCutoff, list[tuple[int, int, int, int, int]]]:
    """Select an exact single-count record subset for one stratum near ``target_tokens``.

    ``shard_indices`` yields ``(global_shard_index, stratum_shard_index)``.
    ``load_shard_bp(global_shard_index)`` returns a 1D ``uint64`` array of per-record byte lengths.

    Returns ``(cutoff, per_shard_counts)`` where each entry in ``per_shard_counts`` is
    ``(global_shard_index, stratum_shard_index, selected_records, selected_bp, selected_tokens)``.
    """
    if target_tokens <= 0:
        raise ValueError(f"target_tokens must be positive, got {target_tokens}")

    shards = list(shard_indices)
    if not shards:
        raise ValueError(f"No shards supplied for stratum {stratum_id}")

    # Pass 1: accumulate 4096-bucket token histogram and total source counts.
    bucket_tokens = np.zeros(NUM_HASH_BUCKETS, dtype=np.uint64)
    bucket_records = np.zeros(NUM_HASH_BUCKETS, dtype=np.uint64)
    bucket_bp = np.zeros(NUM_HASH_BUCKETS, dtype=np.uint64)
    shard_totals: list[tuple[int, int, int, int, int]] = []

    source_total_records = 0
    source_total_bp = 0
    source_total_tokens = 0

    for global_idx, stratum_shard_idx in shards:
        bp = np.asarray(load_shard_bp(global_idx), dtype=np.uint64)
        n_rec = int(bp.shape[0])
        s_bp = int(bp.sum(dtype=np.uint64))
        s_tok = s_bp + n_rec
        source_total_records += n_rec
        source_total_bp += s_bp
        source_total_tokens += s_tok
        shard_totals.append((global_idx, stratum_shard_idx, n_rec, s_bp, s_tok))

        if n_rec == 0:
            continue
        keys = hash_record_keys(seed, stratum_index, stratum_shard_idx, n_rec)
        buckets = (keys >> np.uint64(BUCKET_SHIFT)).astype(np.intp)
        tok = bp + np.uint64(1)
        bucket_records += np.bincount(buckets, minlength=NUM_HASH_BUCKETS).astype(np.uint64)
        bucket_bp += np.bincount(buckets, weights=bp, minlength=NUM_HASH_BUCKETS).astype(np.uint64)
        bucket_tokens += np.bincount(buckets, weights=tok, minlength=NUM_HASH_BUCKETS).astype(
            np.uint64
        )

    if source_total_tokens < target_tokens:
        raise ValueError(
            f"Stratum {stratum_id!r} has only {source_total_tokens:,} unique reference tokens, "
            f"which is less than target {target_tokens:,}"
        )

    if source_total_tokens == target_tokens:
        cutoff = StratumCutoff(
            stratum_id=stratum_id,
            stratum_index=stratum_index,
            target_tokens=target_tokens,
            select_all=True,
            cutoff_hash=_MASK64,
            cutoff_shard_index=shards[-1][1],
            cutoff_record_index=0,
            selected_records=source_total_records,
            selected_bp=source_total_bp,
            selected_tokens=source_total_tokens,
            source_total_records=source_total_records,
            source_total_bp=source_total_bp,
            source_total_tokens=source_total_tokens,
        )
        return cutoff, shard_totals

    # Locate the unique boundary bucket b* where cumulative tokens cross target_tokens.
    cum_tokens = np.cumsum(bucket_tokens, dtype=np.uint64)
    boundary_bucket = int(np.searchsorted(cum_tokens, np.uint64(target_tokens), side="left"))
    prefix_records = int(bucket_records[:boundary_bucket].sum()) if boundary_bucket > 0 else 0
    prefix_bp = int(bucket_bp[:boundary_bucket].sum()) if boundary_bucket > 0 else 0
    prefix_tokens = int(cum_tokens[boundary_bucket - 1]) if boundary_bucket > 0 else 0

    # Pass 2: gather records in boundary_bucket and sort by (key, shard_idx, rec_idx).
    b_keys: list[np.ndarray] = []
    b_shards: list[np.ndarray] = []
    b_recs: list[np.ndarray] = []
    b_bps: list[np.ndarray] = []

    for global_idx, stratum_shard_idx, n_rec, _, _ in shard_totals:
        if n_rec == 0:
            continue
        bp = np.asarray(load_shard_bp(global_idx), dtype=np.uint64)
        keys = hash_record_keys(seed, stratum_index, stratum_shard_idx, n_rec)
        in_bucket = (keys >> np.uint64(BUCKET_SHIFT)) == np.uint64(boundary_bucket)
        if not np.any(in_bucket):
            continue
        rec_idx = np.flatnonzero(in_bucket).astype(np.uint64)
        b_keys.append(keys[in_bucket])
        b_shards.append(np.full(rec_idx.shape[0], stratum_shard_idx, dtype=np.uint64))
        b_recs.append(rec_idx)
        b_bps.append(bp[in_bucket])

    all_keys = np.concatenate(b_keys)
    all_shards = np.concatenate(b_shards)
    all_recs = np.concatenate(b_recs)
    all_bps = np.concatenate(b_bps)

    order = np.lexsort((all_recs, all_shards, all_keys))
    sorted_keys = all_keys[order]
    sorted_shards = all_shards[order]
    sorted_recs = all_recs[order]
    sorted_bps = all_bps[order]
    sorted_toks = sorted_bps + np.uint64(1)

    running_toks = prefix_tokens + np.cumsum(sorted_toks, dtype=np.uint64)
    # Pick the index minimizing |running_toks - target_tokens| (tie-break <= target_tokens).
    idx_ge = int(np.searchsorted(running_toks, np.uint64(target_tokens), side="left"))
    if idx_ge == 0:
        pick_idx = 0
    elif idx_ge >= running_toks.shape[0]:
        pick_idx = int(running_toks.shape[0] - 1)
    else:
        over_err = int(running_toks[idx_ge]) - target_tokens
        under_err = target_tokens - int(running_toks[idx_ge - 1])
        pick_idx = idx_ge - 1 if under_err <= over_err else idx_ge

    cutoff = StratumCutoff(
        stratum_id=stratum_id,
        stratum_index=stratum_index,
        target_tokens=target_tokens,
        select_all=False,
        cutoff_hash=int(sorted_keys[pick_idx]),
        cutoff_shard_index=int(sorted_shards[pick_idx]),
        cutoff_record_index=int(sorted_recs[pick_idx]),
        selected_records=prefix_records + pick_idx + 1,
        selected_bp=prefix_bp + int(sorted_bps[: pick_idx + 1].sum(dtype=np.uint64)),
        selected_tokens=int(running_toks[pick_idx]),
        source_total_records=source_total_records,
        source_total_bp=source_total_bp,
        source_total_tokens=source_total_tokens,
    )

    # Compute exact per-shard selected counts to assign contiguous global source_id ranges.
    per_shard_counts: list[tuple[int, int, int, int, int]] = []
    for global_idx, stratum_shard_idx, n_rec, _, _ in shard_totals:
        if n_rec == 0:
            per_shard_counts.append((global_idx, stratum_shard_idx, 0, 0, 0))
            continue
        bp = np.asarray(load_shard_bp(global_idx), dtype=np.uint64)
        mask = selected_mask_for_shard(seed, stratum_index, stratum_shard_idx, n_rec, cutoff)
        sel_rec = int(mask.sum())
        sel_bp = int(bp[mask].sum(dtype=np.uint64))
        per_shard_counts.append((global_idx, stratum_shard_idx, sel_rec, sel_bp, sel_bp + sel_rec))

    assert sum(c[2] for c in per_shard_counts) == cutoff.selected_records
    assert sum(c[3] for c in per_shard_counts) == cutoff.selected_bp
    assert sum(c[4] for c in per_shard_counts) == cutoff.selected_tokens

    return cutoff, per_shard_counts
