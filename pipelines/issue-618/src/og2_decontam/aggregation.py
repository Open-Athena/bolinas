"""Associative per-base and per-window MMseqs2 hit aggregation and rule evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pa_pc
import pyarrow.csv as pa_csv

from og2_decontam.constants import (
    ALL_CURVE_IDENTITY_PCTS,
    FIDENT_BP_SCALE,
    HOMOLOGY_NOVEL_THRESHOLD,
    HOMOLOGY_TIER_HOMOLOGOUS,
    HOMOLOGY_TIER_NOVEL,
    MATRIX_IDENTITY_THRESHOLDS,
    MATRIX_QCOV_THRESHOLD,
    MIDDLE_COV_DEN,
    MIDDLE_COV_NUM,
    MIDDLE_ID_PCT,
    MIDDLE_LONGEST_SPAN_BP,
    NO_TRAIN_STRATUM_IDX,
    PAIRED_WINDOW_STD_NATS,
    PERMISSIVE_COV_DEN,
    PERMISSIVE_COV_NUM,
    PERMISSIVE_ID_PCT,
    SINGLE_MODEL_WINDOW_STD_NATS,
    STRATA,
    STRATUM_TO_IDX,
    STRICT_COV_DEN,
    STRICT_COV_NUM,
    STRICT_ID_PCT,
    SUMMARY_IDENTITY_PCTS,
)


def fident_to_bp(fident: float) -> int:
    """Convert fractional identity [0, 1] to floored basis points [0, 10000].

    Using floor with a tiny epsilon avoids IEEE-754 under-representation of
    decimal values such as 0.57 while never promoting 0.8999 to 9000.
    """
    if fident <= 0.0:
        return 0
    if fident >= 1.0:
        return FIDENT_BP_SCALE
    return min(FIDENT_BP_SCALE, math.floor(fident * FIDENT_BP_SCALE + 1e-6))


def longest_contiguous_run(mask: np.ndarray) -> int:
    """Return length of the longest contiguous True run in a 1D boolean array."""
    if mask.size == 0 or not bool(mask.any()):
        return 0
    padded = np.empty(mask.size + 2, dtype=np.bool_)
    padded[0] = False
    padded[1:-1] = mask
    padded[-1] = False
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return int((ends - starts).max())


def drops_under_strict(covered_bp_80: int, window_bp: int) -> bool:
    """Strict rule: >=80% identity and >=10% of window bases covered."""
    return covered_bp_80 * STRICT_COV_DEN >= window_bp * STRICT_COV_NUM


def drops_under_middle(covered_bp_90: int, longest_hit_bp_90: int, window_bp: int) -> bool:
    """Selected middle rule: >=90% id covering >=10% bp OR any >=250 bp span."""
    return (
        covered_bp_90 * MIDDLE_COV_DEN >= window_bp * MIDDLE_COV_NUM
        or longest_hit_bp_90 >= MIDDLE_LONGEST_SPAN_BP
    )


def drops_under_permissive(covered_bp_95: int, window_bp: int) -> bool:
    """Permissive rule: >=95% identity and >=25% of window bases covered."""
    return covered_bp_95 * PERMISSIVE_COV_DEN >= window_bp * PERMISSIVE_COV_NUM


def fident_array_to_bp(fidents: np.ndarray) -> np.ndarray:
    """Convert float64 fractional identities [0, 1] to floored basis points [0, 10000]."""
    return np.clip(
        np.floor(fidents.astype(np.float64) * FIDENT_BP_SCALE + 1e-6),
        0,
        FIDENT_BP_SCALE,
    ).astype(np.uint16)


def classify_homology_tier(max_fident: float | np.floating) -> str:
    """Classify an eval window as 'novel' (<70% id) or 'homologous' (>=70% id).

    Comparison is performed in float32 to match ``ScanAccumulator.win_max_fident``
    and exported Parquet ``max_fident`` storage precision.
    """
    return (
        HOMOLOGY_TIER_NOVEL
        if np.float32(max_fident) < np.float32(HOMOLOGY_NOVEL_THRESHOLD)
        else HOMOLOGY_TIER_HOMOLOGOUS
    )


def _better_bits_mask(
    cur_bits: np.ndarray,
    cur_ts: np.ndarray,
    cand_bits: np.ndarray,
    cand_ts: np.ndarray,
) -> np.ndarray:
    """Return True where candidate (bits, train_stratum_idx) beats current.

    Breaks equal-``bits`` ties deterministically in favor of the smaller valid
    ``train_stratum_idx`` so merges and row folding are commutative.
    """
    return (cand_bits > cur_bits) | (
        (cand_bits == cur_bits)
        & (cand_ts >= 0)
        & ((cur_ts < 0) | (cand_ts < cur_ts))
    )


def _apply_best_bits(
    cur_bits: np.ndarray,
    cur_ts: np.ndarray,
    idxs: np.ndarray,
    cand_bits: np.ndarray,
    cand_ts: np.ndarray,
) -> None:
    """Fold candidate (bits, train_stratum_idx) pairs into (cur_bits, cur_ts)."""
    mask = _better_bits_mask(cur_bits[idxs], cur_ts[idxs], cand_bits, cand_ts)
    if not bool(mask.any()):
        return
    sub_idxs = idxs[mask]
    sub_bits = cand_bits[mask]
    sub_ts = cand_ts[mask]
    # Primary ascending bits, secondary descending train_stratum_idx so the
    # highest bits (and on ties smallest stratum_idx) is applied last.
    order = np.lexsort((-sub_ts.astype(np.int32), sub_bits))
    for pos in order:
        i = int(sub_idxs[pos])
        bv = float(sub_bits[pos])
        tv = int(sub_ts[pos])
        cb = float(cur_bits[i])
        ct = int(cur_ts[i])
        if bv > cb or (bv == cb and tv >= 0 and (ct < 0 or tv < ct)):
            cur_bits[i] = bv
            cur_ts[i] = tv


@dataclass
class ScanAccumulator:
    """Associative accumulator merged identically within and across target shards."""

    base_max_bp: np.ndarray  # uint16, length = sum(window.bp)
    win_max_fident: np.ndarray  # float32, length = n_windows
    win_same_max_fident: np.ndarray  # float32, length = n_windows
    win_cross_max_fident: np.ndarray  # float32, length = n_windows
    win_best_bits: np.ndarray  # float32, length = n_windows (-1.0 when no hit)
    win_best_train_s: np.ndarray  # int8, length = n_windows (NO_TRAIN_STRATUM_IDX when no hit)
    # Per-1kb-query-tile best (bits, train_stratum_idx) at qcov >= 0.50 for 9x9 matrices.
    tile_best_bits: np.ndarray  # float32, shape (len(MATRIX_IDENTITY_THRESHOLDS), n_tiles)
    tile_best_train_s: np.ndarray  # int8, shape (len(MATRIX_IDENTITY_THRESHOLDS), n_tiles)

    @classmethod
    def zeros(cls, total_bp: int, n_windows: int, n_tiles: int) -> ScanAccumulator:
        n_mats = len(MATRIX_IDENTITY_THRESHOLDS)
        return cls(
            base_max_bp=np.zeros(total_bp, dtype=np.uint16),
            win_max_fident=np.zeros(n_windows, dtype=np.float32),
            win_same_max_fident=np.zeros(n_windows, dtype=np.float32),
            win_cross_max_fident=np.zeros(n_windows, dtype=np.float32),
            win_best_bits=np.full(n_windows, -1.0, dtype=np.float32),
            win_best_train_s=np.full(n_windows, NO_TRAIN_STRATUM_IDX, dtype=np.int8),
            tile_best_bits=np.full((n_mats, n_tiles), -1.0, dtype=np.float32),
            tile_best_train_s=np.full((n_mats, n_tiles), NO_TRAIN_STRATUM_IDX, dtype=np.int8),
        )

    def merge(self, other: ScanAccumulator) -> None:
        """Merge another ScanAccumulator in place (commutative and associative)."""
        np.maximum(self.base_max_bp, other.base_max_bp, out=self.base_max_bp)
        np.maximum(self.win_max_fident, other.win_max_fident, out=self.win_max_fident)
        np.maximum(
            self.win_same_max_fident,
            other.win_same_max_fident,
            out=self.win_same_max_fident,
        )
        np.maximum(
            self.win_cross_max_fident,
            other.win_cross_max_fident,
            out=self.win_cross_max_fident,
        )
        better_win = _better_bits_mask(
            self.win_best_bits,
            self.win_best_train_s,
            other.win_best_bits,
            other.win_best_train_s,
        )
        if bool(better_win.any()):
            self.win_best_bits[better_win] = other.win_best_bits[better_win]
            self.win_best_train_s[better_win] = other.win_best_train_s[better_win]
        better_tile = _better_bits_mask(
            self.tile_best_bits,
            self.tile_best_train_s,
            other.tile_best_bits,
            other.tile_best_train_s,
        )
        if bool(better_tile.any()):
            self.tile_best_bits[better_tile] = other.tile_best_bits[better_tile]
            self.tile_best_train_s[better_tile] = other.tile_best_train_s[better_tile]


_TSV_COLUMNS = (
    "query",
    "target",
    "fident",
    "qcov",
    "qstart",
    "qend",
    "alnlen",
    "evalue",
    "bits",
)
_TSV_COLUMN_TYPES = {
    "query": pa.int32(),
    "target": pa.string(),
    "fident": pa.float64(),
    "qcov": pa.float32(),
    "qstart": pa.int32(),
    "qend": pa.int32(),
    "bits": pa.float32(),
}


def apply_hits_tsv(
    tsv_path: str,
    acc: ScanAccumulator,
    window_offsets: np.ndarray,
    window_bps: np.ndarray,
    window_stratum_idx: np.ndarray,
    tile_window_idx: np.ndarray,
    tile_offset_in_window: np.ndarray,
    tile_qlen: np.ndarray,
) -> int:
    """Fold an MMseqs2 convertalis TSV file into ``acc`` via streaming PyArrow CSV."""
    base_max = acc.base_max_bp
    win_max = acc.win_max_fident
    win_same = acc.win_same_max_fident
    win_cross = acc.win_cross_max_fident
    win_bits = acc.win_best_bits
    win_ts = acc.win_best_train_s
    tile_bits = acc.tile_best_bits
    tile_ts = acc.tile_best_train_s
    n_mats = len(MATRIX_IDENTITY_THRESHOLDS)

    read_opts = pa_csv.ReadOptions(
        column_names=list(_TSV_COLUMNS),
        block_size=32 * 1024 * 1024,
        use_threads=True,
    )
    parse_opts = pa_csv.ParseOptions(delimiter="\t")
    conv_opts = pa_csv.ConvertOptions(
        column_types=_TSV_COLUMN_TYPES,
        include_columns=["query", "target", "fident", "qcov", "qstart", "qend", "bits"],
    )

    if Path(tsv_path).stat().st_size == 0:
        return 0

    hit_count = 0
    reader = pa_csv.open_csv(
        tsv_path,
        read_options=read_opts,
        parse_options=parse_opts,
        convert_options=conv_opts,
    )

    for batch in reader:
        n_rows = batch.num_rows
        if n_rows == 0:
            continue
        hit_count += n_rows
        q_idxs = batch.column(0).to_numpy(zero_copy_only=False)
        # First ASCII digit of target header "<stratum_idx>|<source_id>|<tile_idx>" is 0..8.
        t_strs = pa_pc.utf8_slice_codeunits(batch.column(1), 0, 1).cast(pa.int8()).to_numpy(
            zero_copy_only=False
        )
        # Keep fident in float64 for exact threshold checks and basis-point conversion.
        fidents_f64 = batch.column(2).to_numpy(zero_copy_only=False)
        fidents_f32 = fidents_f64.astype(np.float32)
        qcovs = batch.column(3).to_numpy(zero_copy_only=False)
        qstarts = batch.column(4).to_numpy(zero_copy_only=False)
        qends = batch.column(5).to_numpy(zero_copy_only=False)
        bits_arr = batch.column(6).to_numpy(zero_copy_only=False)

        lo = np.minimum(qstarts, qends)
        hi = np.maximum(qstarts, qends)

        w_idxs = tile_window_idx[q_idxs]
        q_offs = tile_offset_in_window[q_idxs]
        qlens = tile_qlen[q_idxs]
        w_offs = window_offsets[w_idxs]
        w_bps = window_bps[w_idxs]

        # Vectorized window-level max_fident updates (stored in float32).
        np.maximum.at(win_max, w_idxs, fidents_f32)
        is_same = t_strs == window_stratum_idx[w_idxs]
        if bool(is_same.any()):
            np.maximum.at(win_same, w_idxs[is_same], fidents_f32[is_same])
        is_cross = ~is_same
        if bool(is_cross.any()):
            np.maximum.at(win_cross, w_idxs[is_cross], fidents_f32[is_cross])

        # Update window-level best (bits, train_stratum) with deterministic tie-breaking.
        _apply_best_bits(win_bits, win_ts, w_idxs, bits_arr, t_strs)

        # Update per-tile 9x9 matrix best (bits, train_stratum) at qcov >= 0.50 in float64.
        q50_mask = qcovs >= MATRIX_QCOV_THRESHOLD
        if bool(q50_mask.any()):
            q50_q = q_idxs[q50_mask]
            q50_f = fidents_f64[q50_mask]
            q50_b = bits_arr[q50_mask]
            q50_t = t_strs[q50_mask]
            for m_idx in range(n_mats):
                thr = MATRIX_IDENTITY_THRESHOLDS[m_idx]
                sub = q50_f >= thr
                if bool(sub.any()):
                    _apply_best_bits(
                        tile_bits[m_idx],
                        tile_ts[m_idx],
                        q50_q[sub],
                        q50_b[sub],
                        q50_t[sub],
                    )

        # Vectorized basis-point conversion from float64; update per-base slices.
        start0 = np.maximum(0, lo - 1).astype(np.int64)
        end0 = np.minimum(qlens, hi).astype(np.int64)
        abs_starts = w_offs.astype(np.int64) + q_offs.astype(np.int64) + start0
        abs_ends = np.minimum(
            w_offs.astype(np.int64) + w_bps.astype(np.int64),
            w_offs.astype(np.int64) + q_offs.astype(np.int64) + end0,
        )
        fid_bps = fident_array_to_bp(fidents_f64)
        valid = (abs_ends > abs_starts) & (fid_bps > 0)
        if bool(valid.any()):
            v_s = abs_starts[valid].tolist()
            v_e = abs_ends[valid].tolist()
            v_f = fid_bps[valid].tolist()
            for s_pos, e_pos, fv in zip(v_s, v_e, v_f, strict=True):
                seg = base_max[s_pos:e_pos]
                np.maximum(seg, fv, out=seg)

    return hit_count


def compute_window_metrics(
    acc: ScanAccumulator,
    window_offsets: np.ndarray,
    window_bps: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute per-window covered_bp, longest_hit_bp, rules, and curve histograms."""
    n_windows = len(window_bps)
    covered: dict[int, np.ndarray] = {
        pct: np.zeros(n_windows, dtype=np.uint64) for pct in SUMMARY_IDENTITY_PCTS
    }
    longest: dict[int, np.ndarray] = {
        pct: np.zeros(n_windows, dtype=np.uint64) for pct in SUMMARY_IDENTITY_PCTS
    }
    drop_strict = np.zeros(n_windows, dtype=np.bool_)
    drop_middle = np.zeros(n_windows, dtype=np.bool_)
    drop_permissive = np.zeros(n_windows, dtype=np.bool_)

    # Per-window bincount across integer % floors (0..100) for fast curve aggregation.
    base_max = acc.base_max_bp
    for i in range(n_windows):
        start = int(window_offsets[i])
        bp = int(window_bps[i])
        arr = base_max[start : start + bp]
        for pct in SUMMARY_IDENTITY_PCTS:
            mask = arr >= (pct * 100)
            cov = int(np.count_nonzero(mask))
            covered[pct][i] = cov
            longest[pct][i] = longest_contiguous_run(mask) if cov > 0 else 0
        drop_strict[i] = drops_under_strict(int(covered[STRICT_ID_PCT][i]), bp)
        drop_middle[i] = drops_under_middle(
            int(covered[MIDDLE_ID_PCT][i]),
            int(longest[MIDDLE_ID_PCT][i]),
            bp,
        )
        drop_permissive[i] = drops_under_permissive(int(covered[PERMISSIVE_ID_PCT][i]), bp)

    out: dict[str, np.ndarray] = {
        "drop_strict": drop_strict,
        "drop_middle": drop_middle,
        "drop_permissive": drop_permissive,
    }
    for pct in SUMMARY_IDENTITY_PCTS:
        out[f"covered_bp_{pct}"] = covered[pct]
        out[f"longest_hit_bp_{pct}"] = longest[pct]
    return out


def compute_bp_covered_curve(
    base_max_bp: np.ndarray,
    window_offsets: np.ndarray,
    window_bps: np.ndarray,
    indices: np.ndarray,
) -> tuple[int, dict[str, float]]:
    """Return (total_bp, {pct_str: covered_pct}) for the selected window indices."""
    hist = np.zeros(101, dtype=np.uint64)
    total_bp = 0
    for idx in indices:
        i = int(idx)
        start = int(window_offsets[i])
        bp = int(window_bps[i])
        total_bp += bp
        arr = base_max_bp[start : start + bp]
        # Floor basis points to integer percent (0..100).
        pct_arr = arr // 100
        hist += np.bincount(pct_arr, minlength=101).astype(np.uint64)
    # Reverse cumulative sum: count of bases >= pct%.
    cum_ge = np.cumsum(hist[::-1])[::-1]
    curve: dict[str, float] = {}
    denom = max(1, total_bp)
    for pct in ALL_CURVE_IDENTITY_PCTS:
        curve[f"{pct}"] = round(100.0 * int(cum_ge[pct]) / denom, 6)
    return total_bp, curve


def compute_cross_stratum_matrices(
    tile_best_train_s: np.ndarray,
    tile_stratum_idx: np.ndarray,
    tile_dataset_mask: np.ndarray,
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute 9x9 cross-stratum matrices (% of 1 kb tiles) at qcov >= 0.50."""
    matrices: dict[str, dict[str, dict[str, float]]] = {}
    for m_idx, thr in enumerate(MATRIX_IDENTITY_THRESHOLDS):
        mat: dict[str, dict[str, float]] = {}
        row_best = tile_best_train_s[m_idx]
        for s in STRATA:
            s_idx = STRATUM_TO_IDX[s]
            sel = tile_dataset_mask & (tile_stratum_idx == s_idx)
            n_tiles = int(np.count_nonzero(sel))
            if n_tiles == 0:
                mat[s] = {}
                continue
            vals = row_best[sel]
            hits = vals[vals >= 0]
            if hits.size == 0:
                mat[s] = {}
                continue
            counts = np.bincount(hits.astype(np.int64), minlength=len(STRATA))
            mat[s] = {
                STRATA[ti]: round(100.0 * int(counts[ti]) / n_tiles, 6)
                for ti in range(len(STRATA))
                if counts[ti] > 0
            }
        matrices[f"{thr:.2f}"] = mat
    return matrices


def estimate_se(n_windows: int, std_nats: float) -> float | None:
    """Return standard error std_nats / sqrt(n_windows)."""
    if n_windows <= 0:
        return None
    return std_nats / math.sqrt(n_windows)


def build_dataset_summary(
    dataset_label: str,
    acc: ScanAccumulator,
    window_metrics: dict[str, np.ndarray],
    window_offsets: np.ndarray,
    window_bps: np.ndarray,
    window_stratum_idx: np.ndarray,
    window_dataset_mask: np.ndarray,
    tile_stratum_idx: np.ndarray,
    tile_dataset_mask: np.ndarray,
    phase1_shares: dict[str, float],
    selected_window_indices: np.ndarray | None = None,
) -> dict:
    """Build exact per-stratum, aggregate, matrix, and survival summaries."""
    by_stratum: dict[str, dict] = {}
    selected_set = (
        {int(x) for x in selected_window_indices}
        if selected_window_indices is not None
        else None
    )

    for s in STRATA:
        s_idx = STRATUM_TO_IDX[s]
        idxs = np.flatnonzero(window_dataset_mask & (window_stratum_idx == s_idx))
        n_cand = int(idxs.size)
        if n_cand == 0:
            continue
        tot_bp, curve = compute_bp_covered_curve(
            acc.base_max_bp, window_offsets, window_bps, idxs
        )
        n_drop_strict = int(np.count_nonzero(window_metrics["drop_strict"][idxs]))
        n_drop_middle = int(np.count_nonzero(window_metrics["drop_middle"][idxs]))
        n_drop_perm = int(np.count_nonzero(window_metrics["drop_permissive"][idxs]))

        survive_strict = n_cand - n_drop_strict
        survive_middle = n_cand - n_drop_middle
        survive_perm = n_cand - n_drop_perm

        # Bp-weighted survival under middle rule as an additional diagnostic.
        kept_middle_mask = ~window_metrics["drop_middle"][idxs]
        kept_middle_idxs = idxs[kept_middle_mask]
        kept_middle_bp = int(window_bps[kept_middle_idxs].sum())

        n_novel_surviving = int(
            np.count_nonzero(
                acc.win_max_fident[kept_middle_idxs] < np.float32(HOMOLOGY_NOVEL_THRESHOLD)
            )
        )
        n_short_high_id_surviving = int(
            np.count_nonzero(acc.win_max_fident[kept_middle_idxs] >= np.float32(0.90))
        )

        # Exported subset metrics (after deterministic 5k cap for sampled_5b).
        if selected_set is not None:
            exp_idxs = np.array([int(i) for i in idxs if int(i) in selected_set], dtype=np.int64)
        else:
            exp_idxs = kept_middle_idxs
        exp_n = int(exp_idxs.size)
        exp_bp = int(window_bps[exp_idxs].sum()) if exp_n > 0 else 0
        exp_novel = (
            int(
                np.count_nonzero(
                    acc.win_max_fident[exp_idxs] < np.float32(HOMOLOGY_NOVEL_THRESHOLD)
                )
            )
            if exp_n > 0
            else 0
        )
        exp_homol = exp_n - exp_novel
        exp_short_high_id = (
            int(np.count_nonzero(acc.win_max_fident[exp_idxs] >= np.float32(0.90)))
            if exp_n > 0
            else 0
        )

        by_stratum[s] = {
            "candidate_windows": n_cand,
            "candidate_bp": tot_bp,
            "bp_covered_pct": curve,
            "rules": {
                "strict": {
                    "dropped_windows": n_drop_strict,
                    "surviving_windows": survive_strict,
                    "survival_rate": round(survive_strict / n_cand, 6),
                    "drop_rate": round(n_drop_strict / n_cand, 6),
                },
                "middle": {
                    "dropped_windows": n_drop_middle,
                    "surviving_windows": survive_middle,
                    "survival_rate": round(survive_middle / n_cand, 6),
                    "drop_rate": round(n_drop_middle / n_cand, 6),
                    "surviving_bp": kept_middle_bp,
                    "surviving_bp_rate": round(kept_middle_bp / max(1, tot_bp), 6),
                },
                "permissive": {
                    "dropped_windows": n_drop_perm,
                    "surviving_windows": survive_perm,
                    "survival_rate": round(survive_perm / n_cand, 6),
                    "drop_rate": round(n_drop_perm / n_cand, 6),
                },
            },
            "surviving_middle_novel_windows": n_novel_surviving,
            "surviving_middle_short_ge90_windows": n_short_high_id_surviving,
            "exported_windows": exp_n,
            "exported_bp": exp_bp,
            "exported_novel_windows": exp_novel,
            "exported_homologous_windows": exp_homol,
            "exported_novel_frac": round(exp_novel / max(1, exp_n), 6),
            "exported_short_ge90_windows": exp_short_high_id,
            "est_single_model_se_nats": (
                round(se, 6)
                if (se := estimate_se(exp_n, SINGLE_MODEL_WINDOW_STD_NATS)) is not None
                else None
            ),
            "est_paired_diff_se_nats": (
                round(se, 6)
                if (se := estimate_se(exp_n, PAIRED_WINDOW_STD_NATS)) is not None
                else None
            ),
        }

    # Primary aggregate uses Phase-1 target_share weighting for both datasets.
    p1_sum = sum(phase1_shares[s] for s in by_stratum)
    p1_weights = {s: phase1_shares[s] / max(1e-12, p1_sum) for s in by_stratum}
    tot_bp_all = sum(by_stratum[s]["candidate_bp"] for s in by_stratum)
    bp_weights = {s: by_stratum[s]["candidate_bp"] / max(1, tot_bp_all) for s in by_stratum}

    agg_curve: dict[str, float] = {}
    bp_weighted_curve: dict[str, float] = {}
    for pct in ALL_CURVE_IDENTITY_PCTS:
        key = f"{pct}"
        agg_curve[key] = round(
            sum(p1_weights[s] * by_stratum[s]["bp_covered_pct"][key] for s in by_stratum),
            6,
        )
        bp_weighted_curve[key] = round(
            sum(bp_weights[s] * by_stratum[s]["bp_covered_pct"][key] for s in by_stratum),
            6,
        )

    agg_survival = {}
    for rule_name in ("strict", "middle", "permissive"):
        agg_survival[rule_name] = round(
            sum(p1_weights[s] * by_stratum[s]["rules"][rule_name]["survival_rate"] for s in by_stratum),
            6,
        )

    matrices = compute_cross_stratum_matrices(
        acc.tile_best_train_s,
        tile_stratum_idx,
        tile_dataset_mask,
    )

    total_exported_windows = sum(by_stratum[s]["exported_windows"] for s in by_stratum)
    total_exported_bp = sum(by_stratum[s]["exported_bp"] for s in by_stratum)
    total_exported_novel = sum(by_stratum[s]["exported_novel_windows"] for s in by_stratum)
    for val in by_stratum.values():
        val["exported_bp_share"] = round(val["exported_bp"] / max(1, total_exported_bp), 6)

    return {
        "dataset": dataset_label,
        "aggregate_weighting": "phase1_weighted",
        "aggregate_bp_covered_pct": agg_curve,
        "bp_weighted_bp_covered_pct": bp_weighted_curve,
        "aggregate_rule_survival_rate": agg_survival,
        "by_stratum": by_stratum,
        "cross_stratum_matrix_qcov50": matrices,
        "totals": {
            "candidate_windows": sum(by_stratum[s]["candidate_windows"] for s in by_stratum),
            "candidate_bp": sum(by_stratum[s]["candidate_bp"] for s in by_stratum),
            "exported_windows": total_exported_windows,
            "exported_bp": total_exported_bp,
            "exported_novel_windows": total_exported_novel,
            "exported_homologous_windows": total_exported_windows - total_exported_novel,
            "exported_novel_frac": round(
                total_exported_novel / max(1, total_exported_windows), 6
            ),
            "est_single_model_se_nats": (
                round(se, 6)
                if (se := estimate_se(total_exported_windows, SINGLE_MODEL_WINDOW_STD_NATS))
                is not None
                else None
            ),
            "est_paired_diff_se_nats": (
                round(se, 6)
                if (se := estimate_se(total_exported_windows, PAIRED_WINDOW_STD_NATS)) is not None
                else None
            ),
        },
    }
