"""End-to-end S3/local CLI for packing, finalizing, and verifying phase1-300b-8k-v1."""

import argparse
import hashlib
import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from phase1_pack.packing import (
    DEFAULT_SHUFFLE_SEED,
    DEFAULT_TARGET_SHARD_WINDOWS,
    DELIMITER_CHAR,
    MIN_MULTI_SHARD_WINDOWS,
    PINNED_INPUT_MANIFEST_CANONICAL_SHA256,
    PINNED_INPUT_PREFIX,
    PINNED_OPENGENOME2_DATASET,
    PINNED_OPENGENOME2_REVISION,
    PINNED_OUTPUT_PREFIX,
    ROW_GROUP_WINDOWS,
    WINDOW_SIZE,
    StreamPacker,
    build_global_permutation,
    compute_uniformity_summary,
    empty_histogram,
    plan_shard_ranges,
    scatter_windows_to_buckets,
    stats_from_histogram,
    stratum_shuffle_seed,
    update_histogram,
    verify_output_shard_file,
    write_ordered_shard_parquet,
)

# Read chunks sized to stay memory-bounded even with 214M bp chromosomes.
_READ_BATCH_ROWS = 4096
_READ_BATCH_MAX_BYTES = 32 * 1024 * 1024


def canonical_manifest_sha256(payload: dict[str, Any]) -> str:
    """Compute canonical JSON SHA-256 independent of whitespace and key order."""
    canon = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(canon).hexdigest()


def _is_s3(uri: str) -> bool:
    return uri.startswith("s3://")


def _read_text(uri: str) -> str:
    if _is_s3(uri):
        from rigging.filesystem.storage_path import StoragePath

        return str(StoragePath(uri).read_text())
    return Path(uri).read_text(encoding="utf-8")


def _write_text(uri: str, text: str) -> None:
    if _is_s3(uri):
        from rigging.filesystem.storage_path import StoragePath

        StoragePath(uri).write_text(text)
        return
    path = Path(uri)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _upload_file(local_path: Path, uri: str) -> int:
    size_bytes = local_path.stat().st_size
    if _is_s3(uri):
        from rigging.filesystem.storage_path import StoragePath

        sp = StoragePath(uri)
        # Stream upload in large chunks with simple retry on transient errors.
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                with local_path.open("rb") as src, sp.open("wb") as dst:
                    while True:
                        buf = src.read(16 * 1024 * 1024)
                        if not buf:
                            break
                        dst.write(buf)
                return size_bytes
            except Exception as exc:  # noqa: BLE001 - retry transient S3 upload failures
                last_exc = exc
                if attempt < 3:
                    time.sleep(2.0 * (attempt + 1))
        assert last_exc is not None
        raise last_exc
    dst_path = Path(uri)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if local_path.resolve() != dst_path.resolve():
        dst_path.write_bytes(local_path.read_bytes())
    return size_bytes


def _open_parquet_handle(uri: str) -> tuple[Any, Any]:
    """Return ``(handle_or_path, context_manager_or_None)`` for ``pq.ParquetFile``."""
    if _is_s3(uri):
        from rigging.filesystem.storage_path import StoragePath

        cm = StoragePath(uri).open("rb")
        fh = cm.__enter__()
        return fh, cm
    return uri, None


def _iter_input_text_batches(uri: str) -> list[list[str]] | Any:
    """Yield memory-bounded lists of record strings from one input Parquet shard."""
    handle, cm = _open_parquet_handle(uri)
    try:
        pf = pq.ParquetFile(handle, pre_buffer=True)
        for rg_idx in range(pf.num_row_groups):
            table = pf.read_row_group(rg_idx, columns=["text"], use_threads=False)
            col = table.column("text").combine_chunks()
            total_rows = len(col)
            if total_rows == 0:
                continue
            bufs = col.buffers()
            off_dtype = np.int64 if pa.types.is_large_string(col.type) else np.int32
            offsets = np.frombuffer(bufs[1], dtype=off_dtype)
            c_off = int(col.offset)
            start = 0
            while start < total_rows:
                # Choose an end index keeping slice byte length bounded.
                end = min(total_rows, start + _READ_BATCH_ROWS)
                byte_len = int(offsets[c_off + end]) - int(offsets[c_off + start])
                if byte_len > _READ_BATCH_MAX_BYTES and (end - start) > 1:
                    # Shrink batch cleanly (at least 1 row to make progress on huge chromosomes).
                    row_bytes = int(offsets[c_off + start + 1]) - int(offsets[c_off + start])
                    if row_bytes >= _READ_BATCH_MAX_BYTES:
                        end = start + 1
                    else:
                        step = max(
                            1,
                            int((end - start) * (_READ_BATCH_MAX_BYTES / max(byte_len, 1))),
                        )
                        end = min(total_rows, start + step)
                batch = col.slice(start, end - start).to_pylist()
                yield batch
                start = end
    finally:
        if cm is not None:
            cm.__exit__(None, None, None)


def _load_input_manifest(input_prefix: str, *, require_pinned: bool) -> tuple[dict[str, Any], str]:
    raw = _read_text(f"{input_prefix.rstrip('/')}/manifest.json")
    payload = json.loads(raw)
    canon_sha = canonical_manifest_sha256(payload)
    if require_pinned and canon_sha != PINNED_INPUT_MANIFEST_CANONICAL_SHA256:
        raise ValueError(
            f"Input manifest canonical SHA-256 mismatch: {canon_sha} != "
            f"{PINNED_INPUT_MANIFEST_CANONICAL_SHA256}"
        )
    return payload, canon_sha


def pack_stratum(
    *,
    input_prefix: str,
    output_prefix: str,
    staging_prefix: str,
    stratum: str,
    seed: int = DEFAULT_SHUFFLE_SEED,
    target_shard_windows: int = DEFAULT_TARGET_SHARD_WINDOWS,
    min_multi_shard_windows: int = MIN_MULTI_SHARD_WINDOWS,
    row_group_windows: int = ROW_GROUP_WINDOWS,
    zstd_level: int = 3,
    pass2_workers: int = 4,
    work_dir: Path | None = None,
    require_pinned: bool = True,
) -> dict[str, Any]:
    """Pack and globally shuffle one stratum from ``input_prefix`` into ``output_prefix``."""
    t0 = time.monotonic()
    norm_in = input_prefix.rstrip("/")
    norm_out = output_prefix.rstrip("/")
    norm_stage = staging_prefix.rstrip("/")

    manifest, input_canon_sha = _load_input_manifest(norm_in, require_pinned=require_pinned)
    stratum_entries = [e for e in manifest["strata"] if e["stratum"] == stratum]
    if len(stratum_entries) != 1:
        raise ValueError(f"Stratum {stratum!r} not uniquely found in input manifest")
    stratum_meta = stratum_entries[0]

    input_shards = sorted(
        [e for e in manifest["output_shards"] if e["stratum"] == stratum],
        key=lambda e: str(e["path"]),
    )
    if not input_shards:
        raise ValueError(f"No input shards found for stratum {stratum!r}")

    expected_records = int(stratum_meta["records"])
    expected_bp = int(stratum_meta["actual_bp"])
    expected_tokens = int(stratum_meta["actual_tokens"])
    if expected_bp + expected_records != expected_tokens:
        raise ValueError(
            f"Input manifest invariant violated for {stratum}: "
            f"bp ({expected_bp}) + records ({expected_records}) != tokens ({expected_tokens})"
        )

    expected_windows = expected_tokens // WINDOW_SIZE
    expected_remainder = expected_tokens % WINDOW_SIZE
    perm = build_global_permutation(expected_windows, seed=seed, stratum=stratum)
    shard_size, shard_ranges = plan_shard_ranges(
        expected_windows,
        target_shard_windows=target_shard_windows,
        min_multi_shard_windows=min_multi_shard_windows,
    )

    print(
        f"[{stratum}] starting: {len(input_shards)} input shards, "
        f"{expected_records:,} records, {expected_tokens:,} tokens -> "
        f"{expected_windows:,} windows (rem={expected_remainder}) across "
        f"{len(shard_ranges)} output shard(s), seed={seed}",
        flush=True,
    )

    input_hist = empty_histogram()
    export_hist = empty_histogram()
    packer = StreamPacker(window_size=WINDOW_SIZE)

    ctx_dir = (
        tempfile.TemporaryDirectory(prefix=f"pack_{stratum}_", dir=work_dir)
        if work_dir is not None
        else tempfile.TemporaryDirectory(prefix=f"pack_{stratum}_")
    )
    with ctx_dir as tmp_str:
        tmp_root = Path(tmp_str)
        bucket_paths = [tmp_root / f"bucket_{k:05d}.bin" for k in range(len(shard_ranges))]

        # Pass 1: stream input shards in canonical sorted order, pack, and scatter.
        t_pass1 = time.monotonic()
        with ExitStack() as stack:
            bucket_files = [
                stack.enter_context(bp.open("wb", buffering=4 * 1024 * 1024)) for bp in bucket_paths
            ]
            pack_cursor = 0
            for s_idx, shard_entry in enumerate(input_shards):
                rel_path = str(shard_entry["path"]).lstrip("/")
                shard_uri = f"{norm_in}/{rel_path}"
                for batch in _iter_input_text_batches(shard_uri):
                    _n_rec, _bp, windows_u8 = packer.feed(batch, input_hist=input_hist)
                    n_win = int(windows_u8.shape[0])
                    if n_win > 0:
                        scatter_windows_to_buckets(
                            windows_u8,
                            perm,
                            start_pack_idx=pack_cursor,
                            shard_size=shard_size,
                            bucket_files=bucket_files,
                            export_hist=export_hist,
                        )
                        pack_cursor += n_win
                if (s_idx + 1) % max(1, len(input_shards) // 8) == 0 or (s_idx + 1) == len(
                    input_shards
                ):
                    elapsed = time.monotonic() - t_pass1
                    print(
                        f"[{stratum}] pass1 {s_idx + 1}/{len(input_shards)} shards "
                        f"({pack_cursor:,}/{expected_windows:,} windows, {elapsed:.1f}s)",
                        flush=True,
                    )

        del perm

        remainder = packer.remainder_bytes()
        rem_hist = empty_histogram()
        update_histogram(rem_hist, np.frombuffer(remainder, dtype=np.uint8), allow_newline=True)

        input_stats = stats_from_histogram(input_hist)
        export_stats = stats_from_histogram(export_hist)
        rem_stats = stats_from_histogram(rem_hist)

        # Verify exact conservation before writing output shards.
        if packer.input_records != expected_records:
            raise ValueError(
                f"{stratum}: input_records {packer.input_records} != {expected_records}"
            )
        if packer.input_bp != expected_bp:
            raise ValueError(f"{stratum}: input_bp {packer.input_bp} != {expected_bp}")
        if packer.input_tokens != expected_tokens:
            raise ValueError(f"{stratum}: input_tokens {packer.input_tokens} != {expected_tokens}")
        if packer.windows_emitted != expected_windows:
            raise ValueError(f"{stratum}: windows {packer.windows_emitted} != {expected_windows}")
        if len(remainder) != expected_remainder:
            raise ValueError(f"{stratum}: remainder {len(remainder)} != {expected_remainder}")
        if (
            packer.windows_emitted * WINDOW_SIZE + len(remainder)
            != input_stats.total_bytes + packer.input_records
        ):
            raise ValueError(f"{stratum}: token conservation mismatch")
        if export_stats.lowercase + rem_stats.lowercase != input_stats.lowercase:
            raise ValueError(f"{stratum}: lowercase count conservation mismatch")
        if export_stats.stitch + rem_stats.stitch != input_stats.stitch:
            raise ValueError(f"{stratum}: '@' stitch count conservation mismatch")
        if export_stats.newline + rem_stats.newline != packer.input_records:
            raise ValueError(f"{stratum}: '\\n' delimiter conservation mismatch")
        if export_stats.n_base + rem_stats.n_base != input_stats.n_base:
            raise ValueError(f"{stratum}: 'N' count conservation mismatch")
        if export_stats.iupac_other + rem_stats.iupac_other != input_stats.iupac_other:
            raise ValueError(f"{stratum}: IUPAC count conservation mismatch")

        # Pass 2: reorder each bucket into exact contiguous window_id order, write Zstd Parquet, upload, unlink.
        t_pass2 = time.monotonic()

        def _finish_one_shard(
            k: int, wid_start: int, wid_end: int
        ) -> tuple[dict[str, Any], dict[str, Any], int]:
            b_path = bucket_paths[k]
            pq_path = tmp_root / f"part-{k:05d}.parquet"
            shard_stats, num_rgs = write_ordered_shard_parquet(
                b_path,
                pq_path,
                window_id_start=wid_start,
                window_id_end=wid_end,
                row_group_windows=row_group_windows,
                zstd_level=zstd_level,
            )
            b_path.unlink()

            rel_out_path = f"data/stratum={stratum}/part-{k:05d}.parquet"
            out_uri = f"{norm_out}/{rel_out_path}"
            file_size_bytes = _upload_file(pq_path, out_uri)
            pq_path.unlink()

            n_win = wid_end - wid_start
            n_tok = n_win * WINDOW_SIZE
            meta = {
                "stratum": stratum,
                "path": rel_out_path,
                "uri": out_uri,
                "windows": n_win,
                "tokens": n_tok,
                "window_id_start": wid_start,
                "window_id_end": wid_end,
                "row_groups": num_rgs,
                "file_size_bytes": file_size_bytes,
                "lowercase_count": shard_stats.lowercase,
                "stitch_count": shard_stats.stitch,
                "newline_count": shard_stats.newline,
                "n_count": shard_stats.n_base,
                "iupac_other_count": shard_stats.iupac_other,
                "gc_count": shard_stats.gc,
                "at_count": shard_stats.at,
            }
            comp = {
                "path": rel_out_path,
                "windows": n_win,
                "lowercase_rate": shard_stats.lowercase / float(n_tok),
                "stitch_rate": shard_stats.stitch / float(n_tok),
                "newline_rate": shard_stats.newline / float(n_tok),
                "n_rate": shard_stats.n_base / float(n_tok),
                "gc_rate": shard_stats.gc / float(max(1, shard_stats.gc + shard_stats.at)),
            }
            return meta, comp, file_size_bytes

        n_workers = max(1, min(int(pass2_workers), len(shard_ranges)))
        results_by_k: dict[int, tuple[dict[str, Any], dict[str, Any], int]] = {}
        total_parquet_bytes = 0
        done_count = 0
        if n_workers == 1:
            for k, (wid_start, wid_end) in enumerate(shard_ranges):
                res = _finish_one_shard(k, wid_start, wid_end)
                results_by_k[k] = res
                total_parquet_bytes += res[2]
                done_count += 1
                if done_count % max(1, len(shard_ranges) // 8) == 0 or done_count == len(
                    shard_ranges
                ):
                    elapsed = time.monotonic() - t_pass2
                    print(
                        f"[{stratum}] pass2 {done_count}/{len(shard_ranges)} shards uploaded "
                        f"({total_parquet_bytes / 1e9:.2f} GB, {elapsed:.1f}s)",
                        flush=True,
                    )
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futs = {
                    pool.submit(_finish_one_shard, k, wid_start, wid_end): k
                    for k, (wid_start, wid_end) in enumerate(shard_ranges)
                }
                for fut in as_completed(futs):
                    k = futs[fut]
                    res = fut.result()
                    results_by_k[k] = res
                    total_parquet_bytes += res[2]
                    done_count += 1
                    if done_count % max(1, len(shard_ranges) // 8) == 0 or done_count == len(
                        shard_ranges
                    ):
                        elapsed = time.monotonic() - t_pass2
                        print(
                            f"[{stratum}] pass2 {done_count}/{len(shard_ranges)} shards uploaded "
                            f"({total_parquet_bytes / 1e9:.2f} GB, {elapsed:.1f}s)",
                            flush=True,
                        )

        output_shards_meta = [results_by_k[k][0] for k in range(len(shard_ranges))]
        shard_composition_stats = [results_by_k[k][1] for k in range(len(shard_ranges))]

    summary = {
        "stratum": stratum,
        "display_name": stratum_meta.get("display_name", stratum),
        "published_weight_pct": stratum_meta.get("published_weight_pct"),
        "input_manifest_canonical_sha256": input_canon_sha,
        "shuffle_seed": seed,
        "stratum_shuffle_seed_u64": stratum_shuffle_seed(seed, stratum),
        "window_size": WINDOW_SIZE,
        "row_group_windows": row_group_windows,
        "shard_size_windows": shard_size,
        "input_records": packer.input_records,
        "input_bp": packer.input_bp,
        "input_tokens": packer.input_tokens,
        "windows": packer.windows_emitted,
        "exported_tokens": packer.windows_emitted * WINDOW_SIZE,
        "remainder_tokens": len(remainder),
        "output_shards_count": len(output_shards_meta),
        "parquet_bytes": total_parquet_bytes,
        "input_stats": input_stats.to_dict(),
        "export_stats": export_stats.to_dict(),
        "remainder_stats": rem_stats.to_dict(),
        "uniformity": compute_uniformity_summary(shard_composition_stats),
        "output_shards": output_shards_meta,
        "duration_seconds": round(time.monotonic() - t0, 3),
    }
    _write_text(
        f"{norm_stage}/strata/{stratum}.json",
        json.dumps(summary, indent=2) + "\n",
    )
    print(
        f"[{stratum}] DONE in {summary['duration_seconds']:.1f}s: "
        f"{summary['windows']:,} windows, {total_parquet_bytes / 1e9:.3f} GB",
        flush=True,
    )
    return summary


def finalize_manifest(
    *,
    input_prefix: str,
    output_prefix: str,
    staging_prefix: str,
    strata: list[str] | None = None,
    seed: int = DEFAULT_SHUFFLE_SEED,
    require_pinned: bool = True,
) -> dict[str, Any]:
    """Assemble and write output root ``manifest.json`` from per-stratum staging summaries."""
    norm_in = input_prefix.rstrip("/")
    norm_out = output_prefix.rstrip("/")
    norm_stage = staging_prefix.rstrip("/")

    in_manifest, input_canon_sha = _load_input_manifest(norm_in, require_pinned=require_pinned)
    ordered_strata = (
        strata if strata is not None else [str(e["stratum"]) for e in in_manifest["strata"]]
    )

    strata_rows: list[dict[str, Any]] = []
    all_output_shards: list[dict[str, Any]] = []
    totals = {
        "input_records": 0,
        "input_bp": 0,
        "input_tokens": 0,
        "windows": 0,
        "exported_tokens": 0,
        "remainder_tokens": 0,
        "lowercase_input": 0,
        "lowercase_exported": 0,
        "lowercase_remainder": 0,
        "stitch_input": 0,
        "stitch_exported": 0,
        "stitch_remainder": 0,
        "newline_exported": 0,
        "newline_remainder": 0,
        "n_input": 0,
        "n_exported": 0,
        "n_remainder": 0,
        "output_shards": 0,
        "parquet_bytes": 0,
    }

    for sid in ordered_strata:
        s = json.loads(_read_text(f"{norm_stage}/strata/{sid}.json"))
        in_st = s["input_stats"]
        ex_st = s["export_stats"]
        rm_st = s["remainder_stats"]
        strata_rows.append(
            {
                "stratum": sid,
                "display_name": s["display_name"],
                "published_weight_pct": s["published_weight_pct"],
                "input_records": s["input_records"],
                "input_bp": s["input_bp"],
                "input_tokens": s["input_tokens"],
                "windows": s["windows"],
                "exported_tokens": s["exported_tokens"],
                "remainder_tokens": s["remainder_tokens"],
                "lowercase_input": in_st["lowercase"],
                "lowercase_exported": ex_st["lowercase"],
                "lowercase_remainder": rm_st["lowercase"],
                "stitch_input": in_st["stitch"],
                "stitch_exported": ex_st["stitch"],
                "stitch_remainder": rm_st["stitch"],
                "newline_exported": ex_st["newline"],
                "newline_remainder": rm_st["newline"],
                "n_input": in_st["n_base"],
                "n_exported": ex_st["n_base"],
                "n_remainder": rm_st["n_base"],
                "iupac_other_input": in_st["iupac_other"],
                "iupac_other_exported": ex_st["iupac_other"],
                "iupac_other_remainder": rm_st["iupac_other"],
                "output_shards": s["output_shards_count"],
                "parquet_bytes": s["parquet_bytes"],
                "row_group_windows": s["row_group_windows"],
                "shard_size_windows": s["shard_size_windows"],
                "stratum_shuffle_seed_u64": s["stratum_shuffle_seed_u64"],
                "uniformity": s["uniformity"],
            }
        )
        all_output_shards.extend(s["output_shards"])

        totals["input_records"] += int(s["input_records"])
        totals["input_bp"] += int(s["input_bp"])
        totals["input_tokens"] += int(s["input_tokens"])
        totals["windows"] += int(s["windows"])
        totals["exported_tokens"] += int(s["exported_tokens"])
        totals["remainder_tokens"] += int(s["remainder_tokens"])
        totals["lowercase_input"] += int(in_st["lowercase"])
        totals["lowercase_exported"] += int(ex_st["lowercase"])
        totals["lowercase_remainder"] += int(rm_st["lowercase"])
        totals["stitch_input"] += int(in_st["stitch"])
        totals["stitch_exported"] += int(ex_st["stitch"])
        totals["stitch_remainder"] += int(rm_st["stitch"])
        totals["newline_exported"] += int(ex_st["newline"])
        totals["newline_remainder"] += int(rm_st["newline"])
        totals["n_input"] += int(in_st["n_base"])
        totals["n_exported"] += int(ex_st["n_base"])
        totals["n_remainder"] += int(rm_st["n_base"])
        totals["output_shards"] += int(s["output_shards_count"])
        totals["parquet_bytes"] += int(s["parquet_bytes"])

    manifest: dict[str, Any] = {
        "schema_version": "phase1-8k-v1",
        "dataset": in_manifest.get("dataset", PINNED_OPENGENOME2_DATASET),
        "revision": in_manifest.get("revision", PINNED_OPENGENOME2_REVISION),
        "input_prefix": norm_in,
        "input_manifest_canonical_sha256": input_canon_sha,
        "output_prefix": norm_out,
        "window_size": WINDOW_SIZE,
        "row_group_windows": ROW_GROUP_WINDOWS,
        "delimiter": DELIMITER_CHAR,
        "delimiter_token_name": "<eos>",
        "delimiter_token_id": 3,
        "shuffle_seed": seed,
        "shuffle_algorithm": (
            "exact global within-stratum uniform permutation via "
            "np.random.default_rng([seed, sha256(f'{seed}:{stratum}')[:8]]).permutation(W_s)"
        ),
        "parquet_schema": {
            "window_id": "uint64 (contiguous 0..W_s-1 per stratum)",
            "text": "string (exact 8192 ASCII bytes, zero padding)",
        },
        "compression": "zstd",
        "totals": totals,
        "strata": strata_rows,
        "output_shards": all_output_shards,
    }
    _write_text(
        f"{norm_out}/manifest.json",
        json.dumps(manifest, indent=2) + "\n",
    )
    print(
        f"[finalize] wrote {norm_out}/manifest.json "
        f"(canonical_sha256={canonical_manifest_sha256(manifest)}, "
        f"windows={totals['windows']:,}, shards={totals['output_shards']}, "
        f"bytes={totals['parquet_bytes']:,})",
        flush=True,
    )
    return manifest


def verify_stratum(
    *,
    input_prefix: str,
    output_prefix: str,
    staging_prefix: str,
    stratum: str,
    recheck_input: bool = True,
    require_pinned: bool = True,
) -> dict[str, Any]:
    """Independently verify one stratum's output shards and conservation invariants."""
    t0 = time.monotonic()
    norm_in = input_prefix.rstrip("/")
    norm_out = output_prefix.rstrip("/")
    norm_stage = staging_prefix.rstrip("/")

    in_manifest, in_canon_sha = _load_input_manifest(norm_in, require_pinned=require_pinned)
    out_manifest = json.loads(_read_text(f"{norm_out}/manifest.json"))

    s_entries = [e for e in out_manifest["strata"] if e["stratum"] == stratum]
    if len(s_entries) != 1:
        raise ValueError(f"Stratum {stratum!r} missing or duplicated in output manifest")
    s_meta = s_entries[0]
    out_shards = sorted(
        [e for e in out_manifest["output_shards"] if e["stratum"] == stratum],
        key=lambda e: int(e["window_id_start"]),
    )
    if not out_shards:
        raise ValueError(f"No output shards listed for stratum {stratum!r}")

    cur_wid = 0
    total_rows = 0
    total_bytes = 0
    shard_comp: list[dict[str, Any]] = []

    for shard in out_shards:
        rel_path = str(shard["path"]).lstrip("/")
        uri = f"{norm_out}/{rel_path}"
        wid_start = int(shard["window_id_start"])
        wid_end = int(shard["window_id_end"])
        if wid_start != cur_wid:
            raise ValueError(f"{stratum}: non-contiguous window_id_start {wid_start} != {cur_wid}")
        handle, cm = _open_parquet_handle(uri)
        try:
            shard_stats, num_rgs = verify_output_shard_file(
                handle,
                expected_window_id_start=wid_start,
                expected_window_id_end=wid_end,
                uri=uri,
            )
        finally:
            if cm is not None:
                cm.__exit__(None, None, None)

        if num_rgs != int(shard["row_groups"]):
            raise ValueError(f"{uri}: row_groups {num_rgs} != {shard['row_groups']}")
        if shard_stats.lowercase != int(shard["lowercase_count"]):
            raise ValueError(f"{uri}: lowercase mismatch")
        if shard_stats.stitch != int(shard["stitch_count"]):
            raise ValueError(f"{uri}: stitch mismatch")
        if shard_stats.newline != int(shard["newline_count"]):
            raise ValueError(f"{uri}: newline mismatch")
        if shard_stats.n_base != int(shard["n_count"]):
            raise ValueError(f"{uri}: n_count mismatch")
        if shard_stats.iupac_other != int(shard["iupac_other_count"]):
            raise ValueError(f"{uri}: iupac_other mismatch")

        n_win = wid_end - wid_start
        n_tok = n_win * WINDOW_SIZE
        cur_wid = wid_end
        total_rows += n_win
        total_bytes += int(shard["file_size_bytes"])
        shard_comp.append(
            {
                "path": rel_path,
                "windows": n_win,
                "lowercase_rate": shard_stats.lowercase / float(n_tok),
                "stitch_rate": shard_stats.stitch / float(n_tok),
                "newline_rate": shard_stats.newline / float(n_tok),
                "n_rate": shard_stats.n_base / float(n_tok),
                "gc_rate": shard_stats.gc / float(max(1, shard_stats.gc + shard_stats.at)),
            }
        )

    out_lowercase = sum(int(s["lowercase_count"]) for s in out_shards)
    out_stitch = sum(int(s["stitch_count"]) for s in out_shards)
    out_newline = sum(int(s["newline_count"]) for s in out_shards)
    out_n = sum(int(s["n_count"]) for s in out_shards)
    out_iupac = sum(int(s["iupac_other_count"]) for s in out_shards)

    assert total_rows == int(s_meta["windows"])
    assert total_rows * WINDOW_SIZE == int(s_meta["exported_tokens"])
    assert total_rows * WINDOW_SIZE + int(s_meta["remainder_tokens"]) == (
        int(s_meta["input_bp"]) + int(s_meta["input_records"])
    )
    assert out_lowercase == int(s_meta["lowercase_exported"])
    assert out_stitch == int(s_meta["stitch_exported"])
    assert out_newline == int(s_meta["newline_exported"])
    assert out_n == int(s_meta["n_exported"])

    input_recheck: dict[str, int] | None = None
    if recheck_input:
        in_hist = empty_histogram()
        in_records = 0
        in_bp = 0
        in_shards = sorted(
            [e for e in in_manifest["output_shards"] if e["stratum"] == stratum],
            key=lambda e: str(e["path"]),
        )
        for ish in in_shards:
            rel_path = str(ish["path"]).lstrip("/")
            for batch in _iter_input_text_batches(f"{norm_in}/{rel_path}"):
                if not batch:
                    continue
                n_rec = len(batch)
                joined = DELIMITER_CHAR.join(batch).encode("ascii")
                u8 = np.frombuffer(joined, dtype=np.uint8)
                counts = np.bincount(u8, minlength=256).astype(np.uint64, copy=False)
                if int(counts[ord("\n")]) != n_rec - 1:
                    raise ValueError(f"{stratum}: embedded newline found in input shard {rel_path}")
                counts[ord("\n")] = 0
                in_hist += counts
                in_records += n_rec
                in_bp += len(joined) - (n_rec - 1)
        in_st = stats_from_histogram(in_hist)
        assert in_records == int(s_meta["input_records"])
        assert in_bp == int(s_meta["input_bp"])
        assert in_st.lowercase == out_lowercase + int(s_meta["lowercase_remainder"])
        assert in_st.stitch == out_stitch + int(s_meta["stitch_remainder"])
        assert in_records == out_newline + int(s_meta["newline_remainder"])
        assert in_st.n_base == out_n + int(s_meta["n_remainder"])
        assert in_st.iupac_other == out_iupac + int(s_meta["iupac_other_remainder"])
        input_recheck = {
            "records": in_records,
            "bp": in_bp,
            "tokens": in_bp + in_records,
            "lowercase": in_st.lowercase,
            "stitch": in_st.stitch,
            "n_base": in_st.n_base,
            "iupac_other": in_st.iupac_other,
        }

    report = {
        "stratum": stratum,
        "all_passed": True,
        "input_manifest_canonical_sha256": in_canon_sha,
        "verified_windows": total_rows,
        "verified_exported_tokens": total_rows * WINDOW_SIZE,
        "remainder_tokens": int(s_meta["remainder_tokens"]),
        "verified_shards": len(out_shards),
        "verified_parquet_bytes": total_bytes,
        "lowercase_exported": out_lowercase,
        "stitch_exported": out_stitch,
        "newline_exported": out_newline,
        "n_exported": out_n,
        "input_recheck": input_recheck,
        "uniformity": compute_uniformity_summary(shard_comp),
        "duration_seconds": round(time.monotonic() - t0, 3),
    }
    _write_text(
        f"{norm_stage}/verify/{stratum}.json",
        json.dumps(report, indent=2) + "\n",
    )
    print(
        f"[verify:{stratum}] PASSED in {report['duration_seconds']:.1f}s "
        f"({total_rows:,} windows across {len(out_shards)} shards)",
        flush=True,
    )
    return report


def aggregate_verify(
    *,
    input_prefix: str,
    output_prefix: str,
    staging_prefix: str,
    strata: list[str] | None = None,
    require_pinned: bool = True,
) -> dict[str, Any]:
    """Combine per-stratum verification reports into a single dataset verification receipt."""
    norm_in = input_prefix.rstrip("/")
    norm_out = output_prefix.rstrip("/")
    norm_stage = staging_prefix.rstrip("/")

    _in_manifest, in_canon_sha = _load_input_manifest(norm_in, require_pinned=require_pinned)
    out_manifest = json.loads(_read_text(f"{norm_out}/manifest.json"))
    out_canon_sha = canonical_manifest_sha256(out_manifest)
    ordered_strata = (
        strata if strata is not None else [str(e["stratum"]) for e in out_manifest["strata"]]
    )

    per_stratum: dict[str, Any] = {}
    for sid in ordered_strata:
        per_stratum[sid] = json.loads(_read_text(f"{norm_stage}/verify/{sid}.json"))
        if not per_stratum[sid].get("all_passed", False):
            raise ValueError(f"Stratum {sid} failed verification")

    report = {
        "all_passed": True,
        "input_prefix": norm_in,
        "input_manifest_canonical_sha256": in_canon_sha,
        "input_manifest_unmodified": (
            in_canon_sha == out_manifest["input_manifest_canonical_sha256"]
        ),
        "output_prefix": norm_out,
        "output_manifest_canonical_sha256": out_canon_sha,
        "totals": out_manifest["totals"],
        "strata_verified": ordered_strata,
        "per_stratum": per_stratum,
    }
    _write_text(
        f"{norm_stage}/verify_report.json",
        json.dumps(report, indent=2) + "\n",
    )
    print(f"[aggregate-verify] ALL PASSED ({len(ordered_strata)} strata)", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-pack phase1-300b-v1 -> phase1-300b-8k-v1")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack-stratum")
    p_pack.add_argument("--input-prefix", default=PINNED_INPUT_PREFIX)
    p_pack.add_argument("--output-prefix", default=PINNED_OUTPUT_PREFIX)
    p_pack.add_argument("--staging-prefix", required=True)
    p_pack.add_argument("--stratum", required=True)
    p_pack.add_argument("--seed", type=int, default=DEFAULT_SHUFFLE_SEED)
    p_pack.add_argument("--target-shard-windows", type=int, default=DEFAULT_TARGET_SHARD_WINDOWS)
    p_pack.add_argument("--min-multi-shard-windows", type=int, default=MIN_MULTI_SHARD_WINDOWS)
    p_pack.add_argument("--row-group-windows", type=int, default=ROW_GROUP_WINDOWS)
    p_pack.add_argument("--zstd-level", type=int, default=3)
    p_pack.add_argument("--pass2-workers", type=int, default=4)
    p_pack.add_argument("--work-dir", type=Path, default=None)
    p_pack.add_argument("--no-require-pinned", action="store_true")

    p_fin = sub.add_parser("finalize-manifest")
    p_fin.add_argument("--input-prefix", default=PINNED_INPUT_PREFIX)
    p_fin.add_argument("--output-prefix", default=PINNED_OUTPUT_PREFIX)
    p_fin.add_argument("--staging-prefix", required=True)
    p_fin.add_argument("--strata", nargs="*", default=None)
    p_fin.add_argument("--seed", type=int, default=DEFAULT_SHUFFLE_SEED)
    p_fin.add_argument("--no-require-pinned", action="store_true")

    p_ver = sub.add_parser("verify-stratum")
    p_ver.add_argument("--input-prefix", default=PINNED_INPUT_PREFIX)
    p_ver.add_argument("--output-prefix", default=PINNED_OUTPUT_PREFIX)
    p_ver.add_argument("--staging-prefix", required=True)
    p_ver.add_argument("--stratum", required=True)
    p_ver.add_argument("--skip-input-recheck", action="store_true")
    p_ver.add_argument("--no-require-pinned", action="store_true")

    p_agg = sub.add_parser("aggregate-verify")
    p_agg.add_argument("--input-prefix", default=PINNED_INPUT_PREFIX)
    p_agg.add_argument("--output-prefix", default=PINNED_OUTPUT_PREFIX)
    p_agg.add_argument("--staging-prefix", required=True)
    p_agg.add_argument("--strata", nargs="*", default=None)
    p_agg.add_argument("--no-require-pinned", action="store_true")

    args = parser.parse_args()
    if args.cmd == "pack-stratum":
        pack_stratum(
            input_prefix=args.input_prefix,
            output_prefix=args.output_prefix,
            staging_prefix=args.staging_prefix,
            stratum=args.stratum,
            seed=args.seed,
            target_shard_windows=args.target_shard_windows,
            min_multi_shard_windows=args.min_multi_shard_windows,
            row_group_windows=args.row_group_windows,
            zstd_level=args.zstd_level,
            pass2_workers=args.pass2_workers,
            work_dir=args.work_dir,
            require_pinned=not args.no_require_pinned,
        )
    elif args.cmd == "finalize-manifest":
        finalize_manifest(
            input_prefix=args.input_prefix,
            output_prefix=args.output_prefix,
            staging_prefix=args.staging_prefix,
            strata=args.strata,
            seed=args.seed,
            require_pinned=not args.no_require_pinned,
        )
    elif args.cmd == "verify-stratum":
        verify_stratum(
            input_prefix=args.input_prefix,
            output_prefix=args.output_prefix,
            staging_prefix=args.staging_prefix,
            stratum=args.stratum,
            recheck_input=not args.skip_input_recheck,
            require_pinned=not args.no_require_pinned,
        )
    elif args.cmd == "aggregate-verify":
        aggregate_verify(
            input_prefix=args.input_prefix,
            output_prefix=args.output_prefix,
            staging_prefix=args.staging_prefix,
            strata=args.strata,
            require_pinned=not args.no_require_pinned,
        )


if __name__ == "__main__":
    main()
