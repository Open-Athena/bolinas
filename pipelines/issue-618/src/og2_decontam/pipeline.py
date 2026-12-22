"""CLI pipeline stages for OpenGenome2 Phase 1 validation decontamination."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import random
import resource
import shutil
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath

from og2_decontam.aggregation import (
    ScanAccumulator,
    apply_hits_tsv,
    build_dataset_summary,
    classify_homology_tier,
    compute_window_metrics,
    drops_under_middle,
)
from og2_decontam.constants import (
    CANDIDATE_OVERLAP_SCHEMA,
    CANDIDATE_WINDOW_TARGETS,
    DATASET_OFFICIAL,
    DATASET_SAMPLED,
    DECONTAM_OUTPUT_SCHEMA,
    DEFAULT_SEED,
    DOWNSAMPLE_SEED,
    EVAL_WINDOW_LEN,
    HOMOLOGY_TIER_NOVEL,
    MIDDLE_COV_DEN,
    MIDDLE_COV_NUM,
    MIDDLE_ID_PCT,
    MIDDLE_LONGEST_SPAN_BP,
    MIN_QUERY_TILE_LEN,
    MIN_WHOLE_WINDOW_QUERY_LEN,
    MMSEQS_COV_MODE,
    MMSEQS_EVALUE,
    MMSEQS_MASK_LOWER_CASE,
    MMSEQS_MAX_SEQS,
    MMSEQS_MIN_COV,
    MMSEQS_MIN_SEQ_ID,
    MMSEQS_SEARCH_TYPE,
    MMSEQS_STRAND,
    NO_TRAIN_STRATUM_IDX,
    OUTPUT_PREFIX,
    QUERY_TILE_LEN,
    SCRATCH_ROOT,
    STRATA,
    STRATUM_TO_IDX,
    TARGET_CLEAN_WINDOWS_PER_STRATUM,
    TARGET_TILE_LEN,
    TARGET_TILE_OVERLAP,
    TRAIN_PREFIX,
    VAL_OFFICIAL_PREFIX,
    VAL_SAMPLED_PREFIX,
)
from og2_decontam.mmseqs_runner import (
    build_mmseqs_db,
    resolve_mmseqs_binary,
    run_mmseqs_search,
    run_synthetic_sanity_tests,
)
from og2_decontam.tiling import (
    EvalWindow,
    UniformWindowReservoir,
    partition_shards_balanced,
    split_and_tile_target,
    split_eval_windows,
    tile_eval_window_for_query,
)

LOGGER = logging.getLogger(__name__)

WINDOWS_META_SCHEMA = pa.schema(
    [
        pa.field("window_idx", pa.uint32(), nullable=False),
        pa.field("dataset", pa.string(), nullable=False),
        pa.field("stratum", pa.string(), nullable=False),
        pa.field("stratum_idx", pa.int8(), nullable=False),
        pa.field("source_id", pa.uint64(), nullable=False),
        pa.field("segment_idx", pa.uint32(), nullable=False),
        pa.field("window_start", pa.uint64(), nullable=False),
        pa.field("bp", pa.uint64(), nullable=False),
        pa.field("base_offset", pa.uint64(), nullable=False),
    ]
)

QUERIES_META_SCHEMA = pa.schema(
    [
        pa.field("query_idx", pa.uint32(), nullable=False),
        pa.field("window_idx", pa.uint32(), nullable=False),
        pa.field("dataset", pa.string(), nullable=False),
        pa.field("stratum_idx", pa.int8(), nullable=False),
        pa.field("offset_in_window", pa.uint32(), nullable=False),
        pa.field("qlen", pa.uint32(), nullable=False),
    ]
)


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _pick_work_dir(prefix: str) -> Path:
    candidates = [os.environ.get("TMPDIR"), "/scratch", "/tmp", os.getcwd()]
    best_path: Path | None = None
    best_free = -1
    for c in candidates:
        if not c:
            continue
        p = Path(c)
        if p.exists() and os.access(p, os.W_OK):
            free = shutil.disk_usage(p).free
            if free > best_free:
                best_free = free
                best_path = p
    base = best_path or Path("/tmp")
    wd = Path(tempfile.mkdtemp(prefix=prefix, dir=str(base)))
    LOGGER.info("Selected work_dir=%s (free=%.1f GiB)", wd, best_free / (1024**3))
    return wd


def _read_json_s3(uri: str) -> dict:
    return json.loads(StoragePath(uri).read_text())


def _write_json_s3(uri: str, payload: dict) -> None:
    StoragePath(uri).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _upload_file_s3(local_path: Path, uri: str) -> None:
    with open(local_path, "rb") as src, StoragePath(uri).open("wb") as dst:
        shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)


def _download_file_s3(uri: str, local_path: Path) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    with StoragePath(uri).open("rb") as src, open(local_path, "wb") as dst:
        shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)


def _save_accumulator_s3(acc: ScanAccumulator, uri_prefix: str, work_dir: Path) -> dict[str, int]:
    """Persist ScanAccumulator as Zstd-compressed binary blobs under ``uri_prefix``."""
    arrays = {
        "base_max_bp": acc.base_max_bp,
        "win_max_fident": acc.win_max_fident,
        "win_same_max_fident": acc.win_same_max_fident,
        "win_cross_max_fident": acc.win_cross_max_fident,
        "win_best_bits": acc.win_best_bits,
        "win_best_train_s": acc.win_best_train_s,
        "tile_best_bits": acc.tile_best_bits,
        "tile_best_train_s": acc.tile_best_train_s,
    }
    sizes: dict[str, int] = {}
    for name, arr in arrays.items():
        buf = pa.py_buffer(arr.tobytes())
        compressed = pa.compress(buf, codec="zstd", asbytes=True)
        local_file = work_dir / f"{name}.zst"
        local_file.write_bytes(compressed)
        _upload_file_s3(local_file, f"{uri_prefix}/{name}.zst")
        sizes[name] = len(compressed)
        local_file.unlink(missing_ok=True)
    return sizes


def _load_accumulator_s3(
    uri_prefix: str,
    total_bp: int,
    n_windows: int,
    n_tiles: int,
    work_dir: Path,
) -> ScanAccumulator:
    """Load a Zstd-compressed ScanAccumulator from ``uri_prefix``."""
    n_mats = len(ScanAccumulator.zeros(0, 0, 0).tile_best_bits)

    def load_arr(name: str, dtype: np.dtype, shape: tuple[int, ...]) -> np.ndarray:
        local_file = work_dir / f"load_{name}.zst"
        _download_file_s3(f"{uri_prefix}/{name}.zst", local_file)
        compressed = local_file.read_bytes()
        expected_items = int(np.prod(shape))
        expected_bytes = expected_items * np.dtype(dtype).itemsize
        raw = pa.decompress(
            pa.py_buffer(compressed),
            decompressed_size=expected_bytes,
            codec="zstd",
        ).to_pybytes()
        local_file.unlink(missing_ok=True)
        return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()

    return ScanAccumulator(
        base_max_bp=load_arr("base_max_bp", np.dtype(np.uint16), (total_bp,)),
        win_max_fident=load_arr("win_max_fident", np.dtype(np.float32), (n_windows,)),
        win_same_max_fident=load_arr("win_same_max_fident", np.dtype(np.float32), (n_windows,)),
        win_cross_max_fident=load_arr("win_cross_max_fident", np.dtype(np.float32), (n_windows,)),
        win_best_bits=load_arr("win_best_bits", np.dtype(np.float32), (n_windows,)),
        win_best_train_s=load_arr("win_best_train_s", np.dtype(np.int8), (n_windows,)),
        tile_best_bits=load_arr("tile_best_bits", np.dtype(np.float32), (n_mats, n_tiles)),
        tile_best_train_s=load_arr("tile_best_train_s", np.dtype(np.int8), (n_mats, n_tiles)),
    )


def _select_eval_windows_for_dataset(
    prefix: str,
    dataset_label: str,
    targets_by_stratum: dict[str, int | None],
    seed: int,
) -> tuple[list[EvalWindow], dict[str, dict]]:
    """Stream all shards of a validation dataset and select 8 kb eval windows."""
    manifest = _read_json_s3(f"{prefix}/manifest.json")
    shards_by_s: dict[str, list[str]] = {s: [] for s in STRATA}
    for sh in manifest["output_shards"]:
        shards_by_s[sh["stratum"]].append(sh["path"])

    def process_stratum(stratum: str) -> tuple[str, list[EvalWindow], dict]:
        target_k = targets_by_stratum[stratum]
        reservoir = UniformWindowReservoir(
            max_samples=target_k,
            seed=seed + STRATUM_TO_IDX[stratum] * 1009,
        )
        n_records = 0
        total_windows = 0
        total_bp = 0
        for rel in shards_by_s[stratum]:
            with StoragePath(f"{prefix}/{rel}").open("rb") as fh:
                pf = pq.ParquetFile(fh)
                for batch in pf.iter_batches(columns=["source_id", "text"], batch_size=2048):
                    sids = batch.column(0).to_pylist()
                    texts = batch.column(1).to_pylist()
                    for sid, text in zip(sids, texts, strict=True):
                        n_records += 1
                        for seg_idx, win_start, win_text in split_eval_windows(text):
                            bp = len(win_text)
                            total_windows += 1
                            total_bp += bp
                            reservoir.add(
                                EvalWindow(
                                    dataset=dataset_label,
                                    stratum=stratum,
                                    source_id=int(sid),
                                    segment_idx=seg_idx,
                                    window_start=win_start,
                                    bp=bp,
                                )
                            )
        selected = reservoir.finalize()
        stats = {
            "shards": len(shards_by_s[stratum]),
            "records": n_records,
            "total_pool_windows": total_windows,
            "total_pool_bp": total_bp,
            "exhausted": target_k is None or len(selected) == total_windows,
            "selected_windows": len(selected),
            "selected_bp": sum(w.bp for w in selected),
        }
        LOGGER.info(
            "  [%s/%s] pool=%d windows (%.2fM bp) -> selected=%d (exhausted=%s)",
            dataset_label,
            stratum,
            total_windows,
            total_bp / 1e6,
            len(selected),
            stats["exhausted"],
        )
        return stratum, selected, stats

    all_selected: list[EvalWindow] = []
    pool_stats: dict[str, dict] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=9) as ex:
        results = list(ex.map(process_stratum, STRATA))
    results.sort(key=lambda item: STRATUM_TO_IDX[item[0]])
    for stratum, selected, stats in results:
        all_selected.extend(selected)
        pool_stats[stratum] = stats
    return all_selected, pool_stats


def _write_queries_and_metadata(
    prefix: str,
    dataset_label: str,
    selected_windows: list[EvalWindow],
    window_idx_map: dict[tuple[str, int, int, int], int],
    fasta_fh,
    tile_rows: list[tuple[int, int, str, int, int, int]],
    next_query_idx: int,
) -> tuple[int, dict[str, dict]]:
    """Second pass streaming selected windows to emit 1 kb query FASTA tiles."""
    needed_by_s: dict[str, dict[int, dict[tuple[int, int], int]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for w in selected_windows:
        key = (w.stratum, w.source_id, w.segment_idx, w.window_start)
        needed_by_s[w.stratum][w.source_id][(w.segment_idx, w.window_start)] = window_idx_map[key]

    manifest = _read_json_s3(f"{prefix}/manifest.json")
    shards_by_s: dict[str, list[str]] = {s: [] for s in STRATA}
    for sh in manifest["output_shards"]:
        shards_by_s[sh["stratum"]].append(sh["path"])

    skip_stats: dict[str, dict] = {}
    matched_windows = 0
    for stratum in STRATA:
        needed_for_s = needed_by_s.get(stratum)
        if not needed_for_s:
            skip_stats[stratum] = {"query_tiles": 0, "skipped_lt50_tiles": 0, "skipped_lt50_bp": 0}
            continue
        s_idx = STRATUM_TO_IDX[stratum]
        kept_tiles_s = 0
        skip_tiles_s = 0
        skip_bp_s = 0
        for rel in shards_by_s[stratum]:
            with StoragePath(f"{prefix}/{rel}").open("rb") as fh:
                pf = pq.ParquetFile(fh)
                for batch in pf.iter_batches(columns=["source_id", "text"], batch_size=2048):
                    sids = batch.column(0).to_pylist()
                    texts = batch.column(1).to_pylist()
                    for sid, text in zip(sids, texts, strict=True):
                        want_segs = needed_for_s.get(int(sid))
                        if not want_segs:
                            continue
                        for seg_idx, win_start, win_text in split_eval_windows(text):
                            w_idx = want_segs.get((seg_idx, win_start))
                            if w_idx is None:
                                continue
                            matched_windows += 1
                            tiles, sk_t, sk_bp = tile_eval_window_for_query(
                                win_text,
                                tile_len=QUERY_TILE_LEN,
                                min_tile_len=MIN_QUERY_TILE_LEN,
                                min_whole_window_len=MIN_WHOLE_WINDOW_QUERY_LEN,
                            )
                            skip_tiles_s += sk_t
                            skip_bp_s += sk_bp
                            for q_off, seq in tiles:
                                q_idx = next_query_idx
                                next_query_idx += 1
                                fasta_fh.write(f">{q_idx}\n{seq}\n")
                                tile_rows.append(
                                    (q_idx, w_idx, dataset_label, s_idx, q_off, len(seq))
                                )
                                kept_tiles_s += 1
        skip_stats[stratum] = {
            "query_tiles": kept_tiles_s,
            "skipped_lt50_tiles": skip_tiles_s,
            "skipped_lt50_bp": skip_bp_s,
        }

    if matched_windows != len(selected_windows):
        raise RuntimeError(
            f"Matched {matched_windows} windows vs {len(selected_windows)} selected for {dataset_label}"
        )
    return next_query_idx, skip_stats


def cmd_prepare_queries(args: argparse.Namespace) -> None:
    t0 = time.monotonic()
    work_dir = _pick_work_dir("og2_prep_")
    try:
        sampled_targets = (
            {s: args.cap_per_stratum for s in STRATA}
            if args.cap_per_stratum is not None
            else dict(CANDIDATE_WINDOW_TARGETS)
        )
        official_targets: dict[str, int | None] = (
            {s: args.official_cap_per_stratum for s in STRATA}
            if args.official_cap_per_stratum is not None
            else {s: None for s in STRATA}
        )

        LOGGER.info("Selecting eval windows from sampled-5b-v1 ...")
        sampled_wins, sampled_pool = _select_eval_windows_for_dataset(
            VAL_SAMPLED_PREFIX, DATASET_SAMPLED, sampled_targets, seed=DEFAULT_SEED
        )
        LOGGER.info("Selecting eval windows from official-v1 ...")
        official_wins, official_pool = _select_eval_windows_for_dataset(
            VAL_OFFICIAL_PREFIX, DATASET_OFFICIAL, official_targets, seed=DEFAULT_SEED + 500
        )

        all_windows = sampled_wins + official_wins
        base_offset = 0
        win_idx_map_sampled: dict[tuple[str, int, int, int], int] = {}
        win_idx_map_official: dict[tuple[str, int, int, int], int] = {}
        win_cols: dict[str, list] = defaultdict(list)

        for w_idx, w in enumerate(all_windows):
            win_cols["window_idx"].append(w_idx)
            win_cols["dataset"].append(w.dataset)
            win_cols["stratum"].append(w.stratum)
            win_cols["stratum_idx"].append(STRATUM_TO_IDX[w.stratum])
            win_cols["source_id"].append(w.source_id)
            win_cols["segment_idx"].append(w.segment_idx)
            win_cols["window_start"].append(w.window_start)
            win_cols["bp"].append(w.bp)
            win_cols["base_offset"].append(base_offset)
            base_offset += w.bp
            key = (w.stratum, w.source_id, w.segment_idx, w.window_start)
            if w.dataset == DATASET_SAMPLED:
                win_idx_map_sampled[key] = w_idx
            else:
                win_idx_map_official[key] = w_idx

        queries_fa = work_dir / "queries.fa"
        tile_rows: list[tuple[int, int, str, int, int, int]] = []
        next_q = 0
        with open(queries_fa, "w") as fq:
            LOGGER.info("Extracting 1 kb query tiles from sampled-5b-v1 ...")
            next_q, sampled_skip = _write_queries_and_metadata(
                VAL_SAMPLED_PREFIX,
                DATASET_SAMPLED,
                sampled_wins,
                win_idx_map_sampled,
                fq,
                tile_rows,
                next_q,
            )
            LOGGER.info("Extracting 1 kb query tiles from official-v1 ...")
            next_q, official_skip = _write_queries_and_metadata(
                VAL_OFFICIAL_PREFIX,
                DATASET_OFFICIAL,
                official_wins,
                win_idx_map_official,
                fq,
                tile_rows,
                next_q,
            )

        win_table = pa.table(win_cols, schema=WINDOWS_META_SCHEMA)
        q_table = pa.table(
            {
                "query_idx": [r[0] for r in tile_rows],
                "window_idx": [r[1] for r in tile_rows],
                "dataset": [r[2] for r in tile_rows],
                "stratum_idx": [r[3] for r in tile_rows],
                "offset_in_window": [r[4] for r in tile_rows],
                "qlen": [r[5] for r in tile_rows],
            },
            schema=QUERIES_META_SCHEMA,
        )

        win_pq = work_dir / "windows_meta.parquet"
        q_pq = work_dir / "queries_meta.parquet"
        pq.write_table(win_table, win_pq, compression="zstd")
        pq.write_table(q_table, q_pq, compression="zstd")

        # Save Phase-1 shares from sampled-5b-v1 manifest.
        sampled_manifest = _read_json_s3(f"{VAL_SAMPLED_PREFIX}/manifest.json")
        phase1_shares = {st["stratum"]: float(st["target_share"]) for st in sampled_manifest["strata"]}

        # Upload bundle to run scratch prefix.
        q_prefix = f"{args.run_scratch}/queries"
        _upload_file_s3(queries_fa, f"{q_prefix}/queries.fa")
        _upload_file_s3(win_pq, f"{q_prefix}/windows_meta.parquet")
        _upload_file_s3(q_pq, f"{q_prefix}/queries_meta.parquet")

        meta = {
            "n_windows": len(all_windows),
            "n_sampled_windows": len(sampled_wins),
            "n_official_windows": len(official_wins),
            "n_query_tiles": next_q,
            "total_window_bp": base_offset,
            "queries_fasta_bytes": queries_fa.stat().st_size,
            "eval_window_len": EVAL_WINDOW_LEN,
            "query_tile_len": QUERY_TILE_LEN,
            "min_query_tile_len": MIN_QUERY_TILE_LEN,
            "min_whole_window_query_len": MIN_WHOLE_WINDOW_QUERY_LEN,
            "sampling_method": "uniform_without_replacement_across_all_windows",
            "target_tile_len": TARGET_TILE_LEN,
            "target_tile_overlap": TARGET_TILE_OVERLAP,
            "seed": DEFAULT_SEED,
            "phase1_target_shares": phase1_shares,
            "sampled_pool_stats": sampled_pool,
            "official_pool_stats": official_pool,
            "sampled_tile_stats": sampled_skip,
            "official_tile_stats": official_skip,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
        }
        _write_json_s3(f"{q_prefix}/query_manifest.json", meta)
        LOGGER.info(
            "Prepared %d windows (%d sampled, %d official), %d query tiles (%.1f MB FASTA) in %.1fs",
            len(all_windows),
            len(sampled_wins),
            len(official_wins),
            next_q,
            queries_fa.stat().st_size / 1e6,
            meta["elapsed_seconds"],
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _fetch_mmseqs(mmseqs_s3_uri: str, work_dir: Path) -> Path:
    local_bin = work_dir / "mmseqs"
    _download_file_s3(mmseqs_s3_uri, local_bin)
    return resolve_mmseqs_binary(local_bin)


def cmd_sanity_test(args: argparse.Namespace) -> None:
    work_dir = _pick_work_dir("og2_sanity_")
    try:
        mmseqs = _fetch_mmseqs(args.mmseqs_uri, work_dir)
        checks = run_synthetic_sanity_tests(mmseqs, work_dir, threads=args.threads)
        payload = {"checks": checks, "all_passed": all(checks.values())}
        if args.output_uri:
            _write_json_s3(args.output_uri, payload)
        print(json.dumps(payload, indent=2))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


@dataclass(frozen=True)
class QueryMeta:
    window_offsets: np.ndarray
    window_bps: np.ndarray
    window_stratum_idx: np.ndarray
    tile_window_idx: np.ndarray
    tile_offset_in_window: np.ndarray
    tile_qlen: np.ndarray
    tile_stratum_idx: np.ndarray
    window_table: pa.Table
    query_table: pa.Table


def _load_query_meta_arrays(q_prefix: str, work_dir: Path) -> QueryMeta:
    win_pq = work_dir / "windows_meta.parquet"
    q_pq = work_dir / "queries_meta.parquet"
    _download_file_s3(f"{q_prefix}/windows_meta.parquet", win_pq)
    _download_file_s3(f"{q_prefix}/queries_meta.parquet", q_pq)
    wt = pq.read_table(win_pq)
    qt = pq.read_table(q_pq)
    return QueryMeta(
        window_offsets=wt["base_offset"].to_numpy(),
        window_bps=wt["bp"].to_numpy(),
        window_stratum_idx=wt["stratum_idx"].to_numpy(),
        tile_window_idx=qt["window_idx"].to_numpy(),
        tile_offset_in_window=qt["offset_in_window"].to_numpy(),
        tile_qlen=qt["qlen"].to_numpy(),
        tile_stratum_idx=qt["stratum_idx"].to_numpy(),
        window_table=wt,
        query_table=qt,
    )


def _extract_target_chunk_fasta(
    shards: list[dict],
    out_fa: Path,
    max_workers: int = 12,
) -> tuple[int, int, int]:
    """Stream training shards in parallel, split on '@', tile >32 kb with 2 kb overlap."""
    part_dir = out_fa.parent / f"{out_fa.stem}_parts"
    part_dir.mkdir(parents=True, exist_ok=True)

    def extract_one(args: tuple[int, dict]) -> tuple[Path, int, int, int]:
        idx, sh = args
        part_path = part_dir / f"part_{idx:03d}.fa"
        s_idx = STRATUM_TO_IDX[sh["stratum"]]
        uri = sh["uri"]
        recs = 0
        tiles = 0
        t_bp = 0
        with StoragePath(uri).open("rb") as fh, open(part_path, "w") as fout:
            pf = pq.ParquetFile(fh)
            for batch in pf.iter_batches(columns=["source_id", "text"], batch_size=2048):
                sids = batch.column(0).to_pylist()
                texts = batch.column(1).to_pylist()
                for sid, text in zip(sids, texts, strict=True):
                    recs += 1
                    pieces = split_and_tile_target(text)
                    for t_idx, piece in enumerate(pieces):
                        fout.write(f">{s_idx}|{sid}|{t_idx}\n{piece}\n")
                        tiles += 1
                        t_bp += len(piece)
        return part_path, recs, tiles, t_bp

    records = 0
    tiles = 0
    tile_bp = 0
    workers = min(max_workers, max(1, len(shards)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(extract_one, enumerate(shards)))

    with open(out_fa, "wb") as fout:
        for part_path, recs, n_t, t_bp in results:
            records += recs
            tiles += n_t
            tile_bp += t_bp
            with open(part_path, "rb") as fin:
                shutil.copyfileobj(fin, fout, length=8 * 1024 * 1024)
            part_path.unlink(missing_ok=True)
    shutil.rmtree(part_dir, ignore_errors=True)
    return records, tiles, tile_bp


def _group_shards_into_batches(shards: list[dict], max_bp_per_batch: int) -> list[list[dict]]:
    batches: list[list[dict]] = []
    cur: list[dict] = []
    cur_bp = 0
    for sh in shards:
        sh_bp = int(sh["bp"])
        if cur and cur_bp + sh_bp > max_bp_per_batch:
            batches.append(cur)
            cur = []
            cur_bp = 0
        cur.append(sh)
        cur_bp += sh_bp
    if cur:
        batches.append(cur)
    return batches


def cmd_scan_shard_group(args: argparse.Namespace) -> None:
    t0 = time.monotonic()
    work_dir = _pick_work_dir(f"og2_scan_g{args.group_idx}_")
    try:
        train_manifest = _read_json_s3(f"{TRAIN_PREFIX}/manifest.json")
        all_shards = train_manifest["output_shards"]
        if args.max_shards is not None:
            all_shards = all_shards[: args.max_shards]
        groups = partition_shards_balanced(all_shards, args.num_groups)
        if args.group_idx >= len(groups):
            raise ValueError(f"group_idx={args.group_idx} out of range for {len(groups)} groups")
        my_shards = groups[args.group_idx]
        my_bp = sum(int(sh["bp"]) for sh in my_shards)
        LOGGER.info(
            "Group %d/%d: %d shards, %.2fB bp, threads=%d",
            args.group_idx,
            len(groups),
            len(my_shards),
            my_bp / 1e9,
            args.threads,
        )

        mmseqs = _fetch_mmseqs(args.mmseqs_uri, work_dir)
        q_prefix = f"{args.run_scratch}/queries"
        q_manifest = _read_json_s3(f"{q_prefix}/query_manifest.json")
        meta = _load_query_meta_arrays(q_prefix, work_dir)
        q_fa = work_dir / "queries.fa"
        _download_file_s3(f"{q_prefix}/queries.fa", q_fa)
        q_db = work_dir / "queryDB"
        t_qdb = build_mmseqs_db(mmseqs, q_fa, q_db, mask_lower=int(MMSEQS_MASK_LOWER_CASE))
        q_fa.unlink(missing_ok=True)
        LOGGER.info("Built queryDB (%d tiles) in %.1fs", q_manifest["n_query_tiles"], t_qdb)

        acc = ScanAccumulator.zeros(
            total_bp=int(q_manifest["total_window_bp"]),
            n_windows=int(q_manifest["n_windows"]),
            n_tiles=int(q_manifest["n_query_tiles"]),
        )

        batches = _group_shards_into_batches(my_shards, max_bp_per_batch=args.batch_max_bp)
        batch_stats: list[dict] = []
        total_hits = 0

        for b_idx, batch_shards in enumerate(batches):
            b_dir = work_dir / f"batch_{b_idx}"
            b_dir.mkdir(parents=True, exist_ok=True)
            t_fa = b_dir / "target.fa"

            t_ext0 = time.monotonic()
            recs, n_tiles, tile_bp = _extract_target_chunk_fasta(batch_shards, t_fa)
            t_ext = time.monotonic() - t_ext0

            tsv_path, timing = run_mmseqs_search(
                mmseqs=mmseqs,
                query_db=q_db,
                target_fasta=t_fa,
                run_dir=b_dir,
                threads=args.threads,
                split_memory_limit=args.split_memory_limit,
            )
            t_fa.unlink(missing_ok=True)

            t_fold0 = time.monotonic()
            hits = apply_hits_tsv(
                tsv_path=str(tsv_path),
                acc=acc,
                window_offsets=meta.window_offsets,
                window_bps=meta.window_bps,
                window_stratum_idx=meta.window_stratum_idx,
                tile_window_idx=meta.tile_window_idx,
                tile_offset_in_window=meta.tile_offset_in_window,
                tile_qlen=meta.tile_qlen,
            )
            t_fold = time.monotonic() - t_fold0
            total_hits += hits
            shutil.rmtree(b_dir, ignore_errors=True)

            stat = {
                "batch_idx": b_idx,
                "shards": [sh["path"] for sh in batch_shards],
                "records": recs,
                "target_tiles": n_tiles,
                "target_tile_bp": tile_bp,
                "hits": hits,
                "extract_seconds": round(t_ext, 2),
                "fold_seconds": round(t_fold, 2),
                **timing,
            }
            batch_stats.append(stat)
            LOGGER.info(
                "  Batch %d/%d: %.2fB tile-bp | ext=%.1fs db=%.1fs search=%.1fs conv=%.1fs fold=%.1fs | hits=%d (%.1f MB)",
                b_idx + 1,
                len(batches),
                tile_bp / 1e9,
                t_ext,
                timing["createdb_seconds"],
                timing["search_seconds"],
                timing["convertalis_seconds"],
                t_fold,
                hits,
                int(timing["tsv_bytes"]) / 1e6,
            )

        out_prefix = (
            args.partials_prefix.rstrip("/")
            if args.partials_prefix
            else f"{args.run_scratch}/partials/group_{args.group_idx:03d}"
        )
        comp_sizes = _save_accumulator_s3(acc, out_prefix, work_dir)
        peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        group_manifest = {
            "group_idx": args.group_idx,
            "num_groups": len(groups),
            "shards": [sh["path"] for sh in my_shards],
            "total_shard_bp": my_bp,
            "total_hits": total_hits,
            "threads": args.threads,
            "split_memory_limit": args.split_memory_limit,
            "query_db_seconds": round(t_qdb, 2),
            "peak_rss_mb": round(peak_rss_mb, 1),
            "compressed_bytes": comp_sizes,
            "total_compressed_bytes": sum(comp_sizes.values()),
            "batches": batch_stats,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
        }
        _write_json_s3(f"{out_prefix}/group_manifest.json", group_manifest)
        LOGGER.info(
            "Group %d finished in %.1fs (hits=%d, peak_rss=%.1f MB, partial=%.1f MB)",
            args.group_idx,
            group_manifest["elapsed_seconds"],
            total_hits,
            peak_rss_mb,
            sum(comp_sizes.values()) / 1e6,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _fetch_texts_for_selected(
    selected_rows: list[tuple[int, str, int, int, int]],
) -> dict[tuple[str, int, int, int], str]:
    """Stream sampled-5b-v1 to attach exact case-preserved text for exported windows."""
    needed: dict[str, dict[int, set[tuple[int, int]]]] = defaultdict(lambda: defaultdict(set))
    for _, stratum, source_id, seg_idx, win_start in selected_rows:
        needed[stratum][source_id].add((seg_idx, win_start))

    manifest = _read_json_s3(f"{VAL_SAMPLED_PREFIX}/manifest.json")
    shards_by_s: dict[str, list[str]] = {s: [] for s in STRATA}
    for sh in manifest["output_shards"]:
        shards_by_s[sh["stratum"]].append(sh["path"])

    texts_out: dict[tuple[str, int, int, int], str] = {}
    for stratum in STRATA:
        want_s = needed.get(stratum)
        if not want_s:
            continue
        for rel in shards_by_s[stratum]:
            with StoragePath(f"{VAL_SAMPLED_PREFIX}/{rel}").open("rb") as fh:
                pf = pq.ParquetFile(fh)
                for batch in pf.iter_batches(columns=["source_id", "text"], batch_size=2048):
                    sids = batch.column(0).to_pylist()
                    texts = batch.column(1).to_pylist()
                    for sid, text in zip(sids, texts, strict=True):
                        want_segs = want_s.get(int(sid))
                        if not want_segs:
                            continue
                        for seg_idx, win_start, win_text in split_eval_windows(text):
                            if (seg_idx, win_start) in want_segs:
                                texts_out[(stratum, int(sid), seg_idx, win_start)] = win_text
    if len(texts_out) != len(selected_rows):
        raise RuntimeError(f"Fetched {len(texts_out)} texts vs {len(selected_rows)} expected")
    return texts_out


def cmd_aggregate_and_export(args: argparse.Namespace) -> None:
    t0 = time.monotonic()
    work_dir = _pick_work_dir("og2_agg_")
    try:
        q_prefix = f"{args.run_scratch}/queries"
        q_manifest = _read_json_s3(f"{q_prefix}/query_manifest.json")
        meta = _load_query_meta_arrays(q_prefix, work_dir)
        wt = meta.window_table
        qt = meta.query_table

        total_bp = int(q_manifest["total_window_bp"])
        n_windows = int(q_manifest["n_windows"])
        n_tiles = int(q_manifest["n_query_tiles"])

        # Merge all partial ScanAccumulators associatively.
        acc = ScanAccumulator.zeros(total_bp=total_bp, n_windows=n_windows, n_tiles=n_tiles)
        group_manifests: list[dict] = []
        covered_shards: list[str] = []
        for g_idx in range(args.num_groups):
            gp = f"{args.run_scratch}/partials/group_{g_idx:03d}"
            gm = _read_json_s3(f"{gp}/group_manifest.json")
            group_manifests.append(gm)
            covered_shards.extend(gm["shards"])
            part = _load_accumulator_s3(gp, total_bp, n_windows, n_tiles, work_dir)
            acc.merge(part)
            del part
            LOGGER.info("Merged group %d/%d (%d hits)", g_idx + 1, args.num_groups, gm["total_hits"])

        # Verify complete shard coverage unless running a partial smoke export.
        train_manifest = _read_json_s3(f"{TRAIN_PREFIX}/manifest.json")
        expected_shards = [sh["path"] for sh in train_manifest["output_shards"]]
        if not args.allow_partial_train and sorted(covered_shards) != sorted(expected_shards):
            missing = set(expected_shards) - set(covered_shards)
            dups = len(covered_shards) - len(set(covered_shards))
            raise RuntimeError(
                f"Incomplete/duplicate shard coverage: missing={len(missing)}, duplicates={dups}"
            )

        LOGGER.info("Computing per-window coverage, longest spans, and decontamination rules ...")
        w_metrics = compute_window_metrics(acc, meta.window_offsets, meta.window_bps)

        datasets = wt["dataset"].to_pylist()
        strata_col = wt["stratum"].to_pylist()
        source_ids = wt["source_id"].to_pylist()
        seg_idxs = wt["segment_idx"].to_pylist()
        win_starts = wt["window_start"].to_pylist()
        win_bps_list = wt["bp"].to_pylist()

        w_ds_sampled = np.array([d == DATASET_SAMPLED for d in datasets], dtype=np.bool_)
        w_ds_official = ~w_ds_sampled
        q_datasets = qt["dataset"].to_pylist()
        q_ds_sampled = np.array([d == DATASET_SAMPLED for d in q_datasets], dtype=np.bool_)
        q_ds_official = ~q_ds_sampled

        # Deterministic universal 5,000-window export cap for every stratum.
        rng = random.Random(DOWNSAMPLE_SEED)
        selected_indices: list[int] = []
        downsample_notes: dict[str, dict] = {}
        for stratum in STRATA:
            s_idx = STRATUM_TO_IDX[stratum]
            surv_idxs = [
                int(i)
                for i in np.flatnonzero(
                    w_ds_sampled & (meta.window_stratum_idx == s_idx) & (~w_metrics["drop_middle"])
                )
            ]
            if len(surv_idxs) <= TARGET_CLEAN_WINDOWS_PER_STRATUM:
                chosen = surv_idxs
                downsampled = False
            else:
                chosen = sorted(rng.sample(surv_idxs, TARGET_CLEAN_WINDOWS_PER_STRATUM))
                downsampled = True
            selected_indices.extend(chosen)
            downsample_notes[stratum] = {
                "surviving_before_cap": len(surv_idxs),
                "exported_after_cap": len(chosen),
                "downsampled": downsampled,
                "target_cap": TARGET_CLEAN_WINDOWS_PER_STRATUM,
            }
            if len(surv_idxs) < TARGET_CLEAN_WINDOWS_PER_STRATUM:
                LOGGER.warning(
                    "Stratum %s yielded %d < %d surviving windows (exhausted pool).",
                    stratum,
                    len(surv_idxs),
                    TARGET_CLEAN_WINDOWS_PER_STRATUM,
                )

        selected_indices_arr = np.array(selected_indices, dtype=np.int64)
        phase1_shares = q_manifest["phase1_target_shares"]

        sampled_summary = build_dataset_summary(
            dataset_label=DATASET_SAMPLED,
            acc=acc,
            window_metrics=w_metrics,
            window_offsets=meta.window_offsets,
            window_bps=meta.window_bps,
            window_stratum_idx=meta.window_stratum_idx,
            window_dataset_mask=w_ds_sampled,
            tile_stratum_idx=meta.tile_stratum_idx,
            tile_dataset_mask=q_ds_sampled,
            phase1_shares=phase1_shares,
            selected_window_indices=selected_indices_arr,
        )
        official_summary = build_dataset_summary(
            dataset_label=DATASET_OFFICIAL,
            acc=acc,
            window_metrics=w_metrics,
            window_offsets=meta.window_offsets,
            window_bps=meta.window_bps,
            window_stratum_idx=meta.window_stratum_idx,
            window_dataset_mask=w_ds_official,
            tile_stratum_idx=meta.tile_stratum_idx,
            tile_dataset_mask=q_ds_official,
            phase1_shares=phase1_shares,
            selected_window_indices=None,
        )

        # Fetch exact case-preserved text for exported windows and write Parquet shards.
        selected_rows = [
            (i, strata_col[i], int(source_ids[i]), int(seg_idxs[i]), int(win_starts[i]))
            for i in selected_indices
        ]
        LOGGER.info("Fetching exact text for %d exported windows from sampled-5b-v1 ...", len(selected_rows))
        texts_map = _fetch_texts_for_selected(selected_rows)

        output_prefix = args.output_prefix.rstrip("/")
        output_shards: list[dict] = []
        next_window_id = 0
        for stratum in STRATA:
            s_rows = [r for r in selected_rows if r[1] == stratum]
            s_rows.sort(key=lambda r: (r[2], r[3], r[4]))
            if not s_rows:
                continue
            cols: dict[str, list] = defaultdict(list)
            for w_idx, s_name, sid, seg_idx, win_start in s_rows:
                txt = texts_map[(s_name, sid, seg_idx, win_start)]
                bp_val = len(txt)
                if bp_val != int(win_bps_list[w_idx]):
                    raise RuntimeError(f"bp mismatch for {(s_name, sid, seg_idx, win_start)}")
                if "@" in txt:
                    raise RuntimeError(f"Found '@' in exported text for {(s_name, sid, seg_idx, win_start)}")
                best_ts = int(acc.win_best_train_s[w_idx])
                best_name = None if best_ts == NO_TRAIN_STRATUM_IDX else STRATA[best_ts]
                max_fid = float(acc.win_max_fident[w_idx])
                cols["window_id"].append(next_window_id)
                next_window_id += 1
                cols["source_id"].append(sid)
                cols["segment_idx"].append(seg_idx)
                cols["window_start"].append(win_start)
                cols["stratum"].append(s_name)
                cols["text"].append(txt)
                cols["bp"].append(bp_val)
                cols["max_fident"].append(max_fid)
                cols["same_source_max_fident"].append(float(acc.win_same_max_fident[w_idx]))
                cols["cross_source_max_fident"].append(float(acc.win_cross_max_fident[w_idx]))
                cols["longest_hit_bp_70"].append(int(w_metrics["longest_hit_bp_70"][w_idx]))
                cols["longest_hit_bp_80"].append(int(w_metrics["longest_hit_bp_80"][w_idx]))
                cols["longest_hit_bp_90"].append(int(w_metrics["longest_hit_bp_90"][w_idx]))
                cols["covered_bp_70"].append(int(w_metrics["covered_bp_70"][w_idx]))
                cols["covered_bp_80"].append(int(w_metrics["covered_bp_80"][w_idx]))
                cols["covered_bp_90"].append(int(w_metrics["covered_bp_90"][w_idx]))
                cols["best_train_stratum"].append(best_name)
                cols["homology_tier"].append(classify_homology_tier(max_fid))

            table = pa.table(cols, schema=DECONTAM_OUTPUT_SCHEMA)
            rel_path = f"data/stratum={stratum}/part-00000.parquet"
            local_pq = work_dir / f"{stratum}.parquet"
            pq.write_table(table, local_pq, compression="zstd")
            _upload_file_s3(local_pq, f"{output_prefix}/{rel_path}")
            output_shards.append(
                {
                    "stratum": stratum,
                    "path": rel_path,
                    "uri": f"{output_prefix}/{rel_path}",
                    "windows": len(s_rows),
                    "bp": int(sum(cols["bp"])),
                    "tokens": int(sum(cols["bp"]) + len(s_rows)),
                    "file_size_bytes": local_pq.stat().st_size,
                }
            )
            local_pq.unlink(missing_ok=True)

        # Write candidate_overlap.parquet for ALL scanned sampled-5b-v1 windows (kept & dropped).
        cand_cols: dict[str, list] = defaultdict(list)
        sampled_idxs = np.flatnonzero(w_ds_sampled)
        for idx in sampled_idxs:
            i = int(idx)
            best_ts = int(acc.win_best_train_s[i])
            best_name = None if best_ts == NO_TRAIN_STRATUM_IDX else STRATA[best_ts]
            max_fid = float(acc.win_max_fident[i])
            cand_cols["source_id"].append(int(source_ids[i]))
            cand_cols["segment_idx"].append(int(seg_idxs[i]))
            cand_cols["window_start"].append(int(win_starts[i]))
            cand_cols["stratum"].append(strata_col[i])
            cand_cols["bp"].append(int(win_bps_list[i]))
            cand_cols["max_fident"].append(max_fid)
            cand_cols["same_source_max_fident"].append(float(acc.win_same_max_fident[i]))
            cand_cols["cross_source_max_fident"].append(float(acc.win_cross_max_fident[i]))
            cand_cols["longest_hit_bp_70"].append(int(w_metrics["longest_hit_bp_70"][i]))
            cand_cols["longest_hit_bp_80"].append(int(w_metrics["longest_hit_bp_80"][i]))
            cand_cols["longest_hit_bp_90"].append(int(w_metrics["longest_hit_bp_90"][i]))
            cand_cols["longest_hit_bp_95"].append(int(w_metrics["longest_hit_bp_95"][i]))
            cand_cols["covered_bp_70"].append(int(w_metrics["covered_bp_70"][i]))
            cand_cols["covered_bp_80"].append(int(w_metrics["covered_bp_80"][i]))
            cand_cols["covered_bp_90"].append(int(w_metrics["covered_bp_90"][i]))
            cand_cols["covered_bp_95"].append(int(w_metrics["covered_bp_95"][i]))
            cand_cols["best_train_stratum"].append(best_name)
            cand_cols["homology_tier"].append(classify_homology_tier(max_fid))
            cand_cols["kept"].append(not bool(w_metrics["drop_middle"][i]))

        cand_table = pa.table(cand_cols, schema=CANDIDATE_OVERLAP_SCHEMA)
        cand_pq = work_dir / "candidate_overlap.parquet"
        pq.write_table(cand_table, cand_pq, compression="zstd")
        _upload_file_s3(cand_pq, f"{output_prefix}/candidate_overlap.parquet")
        cand_size = cand_pq.stat().st_size

        sanity_results = None
        if args.sanity_uri:
            sanity_results = _read_json_s3(args.sanity_uri)

        overlap_summary = {
            "decontamination_rule": {
                "name": "middle",
                "identity_pct": MIDDLE_ID_PCT,
                "covered_bp_ratio": MIDDLE_COV_NUM / MIDDLE_COV_DEN,
                "longest_hit_bp": MIDDLE_LONGEST_SPAN_BP,
                "description": "Drop if covered_bp_90 / bp >= 0.10 or longest_hit_bp_90 >= 250",
            },
            "scan_coverage": {
                "train_shards_scanned": len(covered_shards),
                "train_shards_total": len(expected_shards),
                "train_bp_scanned": sum(int(gm["total_shard_bp"]) for gm in group_manifests),
                "total_hits_folded": sum(int(gm["total_hits"]) for gm in group_manifests),
                "full_100pct_train": len(covered_shards) == len(expected_shards),
            },
            "sampled_5b": sampled_summary,
            "official_valid": official_summary,
            "downsample": downsample_notes,
            "query_stats": {
                "sampled_pool_stats": q_manifest["sampled_pool_stats"],
                "official_pool_stats": q_manifest["official_pool_stats"],
                "sampled_tile_stats": q_manifest["sampled_tile_stats"],
                "official_tile_stats": q_manifest["official_tile_stats"],
            },
        }
        _write_json_s3(f"{output_prefix}/overlap_summary.json", overlap_summary)

        manifest = {
            "dataset": "opengenome2-phase1-decontam-v1",
            "output_prefix": output_prefix,
            "inputs": {
                "train_prefix": TRAIN_PREFIX,
                "train_shards_scanned": len(covered_shards),
                "train_shards_total": len(expected_shards),
                "train_bp_scanned": sum(int(gm["total_shard_bp"]) for gm in group_manifests),
                "val_sampled_prefix": VAL_SAMPLED_PREFIX,
                "val_official_prefix": VAL_OFFICIAL_PREFIX,
                "opengenome2_revision": train_manifest.get("revision"),
                "savanna_tokenizer_commit": train_manifest.get("savanna_tokenizer_commit"),
            },
            "scan_config": {
                "eval_window_len": EVAL_WINDOW_LEN,
                "query_tile_len": QUERY_TILE_LEN,
                "min_query_tile_len": MIN_QUERY_TILE_LEN,
                "min_whole_window_query_len": MIN_WHOLE_WINDOW_QUERY_LEN,
                "sampling_method": "uniform_without_replacement_across_all_windows",
                "target_tile_len": TARGET_TILE_LEN,
                "target_tile_overlap": TARGET_TILE_OVERLAP,
                "mmseqs_flags": {
                    "search_type": MMSEQS_SEARCH_TYPE,
                    "strand": MMSEQS_STRAND,
                    "mask_lower_case": MMSEQS_MASK_LOWER_CASE,
                    "cov_mode": MMSEQS_COV_MODE,
                    "min_seq_id": MMSEQS_MIN_SEQ_ID,
                    "c": MMSEQS_MIN_COV,
                    "e": MMSEQS_EVALUE,
                    "max_seqs": MMSEQS_MAX_SEQS,
                },
                "kept_column_semantics": (
                    "True iff the candidate window survived the selected middle rule "
                    "(before deterministic downsampling to 5,000 windows per non-exhausted stratum)."
                ),
                "longest_hit_bp_semantics": (
                    "Longest contiguous run of bases in the 8 kb eval window whose per-base "
                    "max_fident meets the threshold (stitches adjacent 1 kb query tiles)."
                ),
                "sampling_seed": DEFAULT_SEED,
                "downsample_seed": DOWNSAMPLE_SEED,
                "num_shard_groups": args.num_groups,
            },
            "sanity_tests": sanity_results,
            "totals": {
                "exported_windows": int(sum(sh["windows"] for sh in output_shards)),
                "exported_bp": int(sum(sh["bp"] for sh in output_shards)),
                "exported_tokens_savanna_approx": int(sum(sh["tokens"] for sh in output_shards)),
                "exported_parquet_bytes": int(sum(sh["file_size_bytes"] for sh in output_shards)),
                "candidate_windows_scanned": len(sampled_idxs),
                "candidate_overlap_bytes": cand_size,
                "official_windows_audited": int(official_summary["totals"]["candidate_windows"]),
                "official_bp_audited": int(official_summary["totals"]["candidate_bp"]),
            },
            "output_shards": output_shards,
            "candidate_overlap_path": "candidate_overlap.parquet",
            "overlap_summary_path": "overlap_summary.json",
            "aggregate_elapsed_seconds": round(time.monotonic() - t0, 2),
        }
        _write_json_s3(f"{output_prefix}/manifest.json", manifest)
        LOGGER.info(
            "Exported %d windows (%.2fM bp) and %d candidate rows to %s in %.1fs",
            manifest["totals"]["exported_windows"],
            manifest["totals"]["exported_bp"] / 1e6,
            manifest["totals"]["candidate_windows_scanned"],
            output_prefix,
            manifest["aggregate_elapsed_seconds"],
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def verify_export_prefix(output_prefix: str) -> dict:
    """Verify schemas, zero '@', bp == len(text), zero rule violations, and exact counts."""
    prefix = output_prefix.rstrip("/")
    manifest = _read_json_s3(f"{prefix}/manifest.json")
    summary = _read_json_s3(f"{prefix}/overlap_summary.json")

    total_windows = 0
    total_bp = 0
    at_violations = 0
    bp_violations = 0
    rule_violations = 0
    tier_violations = 0
    prev_window_id = -1
    window_id_gaps = 0
    schema_checks: dict[str, bool] = {}
    stratum_novel: dict[str, int] = {}
    stratum_homol: dict[str, int] = {}

    for sh in manifest["output_shards"]:
        stratum = sh["stratum"]
        with StoragePath(sh["uri"]).open("rb") as fh:
            table = pq.read_table(fh)
        schema_checks[stratum] = table.schema.equals(DECONTAM_OUTPUT_SCHEMA, check_metadata=False)
        if not schema_checks[stratum]:
            raise RuntimeError(
                f"Schema mismatch in {sh['uri']}:\nExpected: {DECONTAM_OUTPUT_SCHEMA}\nGot: {table.schema}"
            )
        wids = table["window_id"].to_pylist()
        texts = table["text"].to_pylist()
        bps = table["bp"].to_pylist()
        cov90 = table["covered_bp_90"].to_pylist()
        long90 = table["longest_hit_bp_90"].to_pylist()
        max_fid = table["max_fident"].to_pylist()
        tiers = table["homology_tier"].to_pylist()
        s_novel = 0
        s_homol = 0
        for wid, txt, bp, c90, l90, mf, tier in zip(
            wids, texts, bps, cov90, long90, max_fid, tiers, strict=True
        ):
            if wid != prev_window_id + 1:
                window_id_gaps += 1
            prev_window_id = wid
            if "@" in txt:
                at_violations += 1
            if len(txt) != bp:
                bp_violations += 1
            if drops_under_middle(int(c90), int(l90), int(bp)):
                rule_violations += 1
            expected_tier = classify_homology_tier(mf)
            if tier != expected_tier:
                tier_violations += 1
            if tier == HOMOLOGY_TIER_NOVEL:
                s_novel += 1
            else:
                s_homol += 1
            total_windows += 1
            total_bp += int(bp)
        stratum_novel[stratum] = s_novel
        stratum_homol[stratum] = s_homol

    summary_tier_mismatches = 0
    by_stratum = summary["sampled_5b"]["by_stratum"]
    for s_name, s_stats in by_stratum.items():
        if stratum_novel.get(s_name, 0) != s_stats["exported_novel_windows"]:
            summary_tier_mismatches += 1
        if stratum_homol.get(s_name, 0) != s_stats["exported_homologous_windows"]:
            summary_tier_mismatches += 1
    if sum(stratum_novel.values()) != summary["sampled_5b"]["totals"]["exported_novel_windows"]:
        summary_tier_mismatches += 1
    if sum(stratum_homol.values()) != summary["sampled_5b"]["totals"]["exported_homologous_windows"]:
        summary_tier_mismatches += 1

    # Verify candidate_overlap.parquet schema & counts.
    with StoragePath(f"{prefix}/candidate_overlap.parquet").open("rb") as fh:
        cand_table = pq.read_table(fh)
    cand_schema_ok = cand_table.schema.equals(CANDIDATE_OVERLAP_SCHEMA, check_metadata=False)
    cand_rows = cand_table.num_rows
    cand_kept = cand_table["kept"].to_pylist()
    cand_bps = cand_table["bp"].to_pylist()
    cand_cov90 = cand_table["covered_bp_90"].to_pylist()
    cand_long90 = cand_table["longest_hit_bp_90"].to_pylist()
    cand_rule_mismatch = sum(
        1
        for k, bp, c90, l90 in zip(cand_kept, cand_bps, cand_cov90, cand_long90, strict=True)
        if k != (not drops_under_middle(int(c90), int(l90), int(bp)))
    )

    report = {
        "output_prefix": prefix,
        "all_output_schemas_match": all(schema_checks.values()),
        "candidate_schema_matches": cand_schema_ok,
        "total_exported_windows": total_windows,
        "manifest_exported_windows": manifest["totals"]["exported_windows"],
        "summary_exported_windows": summary["sampled_5b"]["totals"]["exported_windows"],
        "total_exported_bp": total_bp,
        "manifest_exported_bp": manifest["totals"]["exported_bp"],
        "summary_exported_bp": summary["sampled_5b"]["totals"]["exported_bp"],
        "candidate_rows": cand_rows,
        "manifest_candidate_rows": manifest["totals"]["candidate_windows_scanned"],
        "summary_candidate_rows": summary["sampled_5b"]["totals"]["candidate_windows"],
        "at_delimiter_violations": at_violations,
        "bp_length_violations": bp_violations,
        "middle_rule_violations": rule_violations,
        "homology_tier_violations": tier_violations,
        "summary_tier_mismatches": summary_tier_mismatches,
        "window_id_gaps": window_id_gaps,
        "candidate_kept_rule_mismatches": cand_rule_mismatch,
    }
    report["all_passed"] = (
        report["all_output_schemas_match"]
        and report["candidate_schema_matches"]
        and total_windows == report["manifest_exported_windows"] == report["summary_exported_windows"]
        and total_bp == report["manifest_exported_bp"] == report["summary_exported_bp"]
        and cand_rows == report["manifest_candidate_rows"] == report["summary_candidate_rows"]
        and at_violations == 0
        and bp_violations == 0
        and rule_violations == 0
        and tier_violations == 0
        and summary_tier_mismatches == 0
        and window_id_gaps == 0
        and cand_rule_mismatch == 0
    )
    return report


def cmd_verify_output(args: argparse.Namespace) -> None:
    report = verify_export_prefix(args.output_prefix)
    if args.report_uri:
        _write_json_s3(args.report_uri, report)
    print(json.dumps(report, indent=2))
    if not report["all_passed"]:
        raise RuntimeError(f"Post-export verification failed: {report}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OG2 Phase 1 validation decontamination pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare-queries")
    p_prep.add_argument("--run-scratch", default=SCRATCH_ROOT)
    p_prep.add_argument("--cap-per-stratum", type=int, default=None)
    p_prep.add_argument("--official-cap-per-stratum", type=int, default=None)
    p_prep.set_defaults(func=cmd_prepare_queries)

    p_san = sub.add_parser("sanity-test")
    p_san.add_argument("--mmseqs-uri", required=True)
    p_san.add_argument("--threads", type=int, default=4)
    p_san.add_argument("--output-uri", default=None)
    p_san.set_defaults(func=cmd_sanity_test)

    p_scan = sub.add_parser("scan-shard-group")
    p_scan.add_argument("--run-scratch", default=SCRATCH_ROOT)
    p_scan.add_argument("--mmseqs-uri", required=True)
    p_scan.add_argument("--group-idx", type=int, required=True)
    p_scan.add_argument("--num-groups", type=int, required=True)
    p_scan.add_argument("--threads", type=int, default=120)
    p_scan.add_argument("--batch-max-bp", type=int, default=3_500_000_000)
    p_scan.add_argument("--split-memory-limit", default="256G")
    p_scan.add_argument("--max-shards", type=int, default=None)
    p_scan.add_argument("--partials-prefix", default=None)
    p_scan.set_defaults(func=cmd_scan_shard_group)

    p_agg = sub.add_parser("aggregate-and-export")
    p_agg.add_argument("--run-scratch", default=SCRATCH_ROOT)
    p_agg.add_argument("--output-prefix", default=OUTPUT_PREFIX)
    p_agg.add_argument("--num-groups", type=int, required=True)
    p_agg.add_argument("--sanity-uri", default=None)
    p_agg.add_argument("--allow-partial-train", action="store_true")
    p_agg.set_defaults(func=cmd_aggregate_and_export)

    p_ver = sub.add_parser("verify-output")
    p_ver.add_argument("--output-prefix", default=OUTPUT_PREFIX)
    p_ver.add_argument("--report-uri", default=None)
    p_ver.set_defaults(func=cmd_verify_output)

    return parser


def main() -> None:
    _setup_logging()
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
