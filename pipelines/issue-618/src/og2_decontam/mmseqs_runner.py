"""MMseqs2 subprocess wrapper, binary staging, and synthetic sanity tests."""

from __future__ import annotations

import logging
import random
import shutil
import subprocess
import time
from pathlib import Path

from og2_decontam.constants import (
    MMSEQS_COV_MODE,
    MMSEQS_EVALUE,
    MMSEQS_FORMAT_OUTPUT,
    MMSEQS_MASK_LOWER_CASE,
    MMSEQS_MAX_SEQS,
    MMSEQS_MIN_COV,
    MMSEQS_MIN_SEQ_ID,
    MMSEQS_SEARCH_TYPE,
    MMSEQS_STRAND,
)
from og2_decontam.tiling import split_and_tile_target

LOGGER = logging.getLogger(__name__)
_REVCOMP_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(seq: str) -> str:
    return seq.translate(_REVCOMP_TABLE)[::-1]


def run_cmd(cmd: list[str]) -> tuple[float, str]:
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    dt = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit {proc.returncode}): {' '.join(cmd)}\n{proc.stdout[-4000:]}"
        )
    return dt, proc.stdout


def resolve_mmseqs_binary(local_path: Path | None = None) -> Path:
    """Resolve and verify an executable MMseqs2 binary."""
    if local_path is not None and local_path.exists():
        local_path.chmod(0o755)
        return local_path
    found = shutil.which("mmseqs")
    if found is not None:
        return Path(found)
    raise FileNotFoundError(
        "MMseqs2 binary not found. Stage the static Linux x86_64 AVX2 binary and pass its path."
    )


def build_mmseqs_db(mmseqs: Path, fasta_path: Path, db_path: Path, mask_lower: int = 1) -> float:
    dt, _ = run_cmd(
        [
            str(mmseqs),
            "createdb",
            str(fasta_path),
            str(db_path),
            "--mask-lower-case",
            str(mask_lower),
        ]
    )
    return dt


def run_mmseqs_search(
    mmseqs: Path,
    query_db: Path,
    target_fasta: Path,
    run_dir: Path,
    threads: int,
    split_memory_limit: str | None = "256G",
    mask_lower: int = int(MMSEQS_MASK_LOWER_CASE),
    strand: int = int(MMSEQS_STRAND),
    min_seq_id: str = MMSEQS_MIN_SEQ_ID,
    min_cov: str = MMSEQS_MIN_COV,
) -> tuple[Path, dict[str, float | int]]:
    """Build target DB, search with pinned Spec flags, convertalis to TSV, clean DBs."""
    run_dir.mkdir(parents=True, exist_ok=True)
    target_db = run_dir / "targetDB"
    result_db = run_dir / "resultDB"
    tmp_dir = run_dir / "tmp"
    tsv_path = run_dir / "hits.tsv"

    t_db = build_mmseqs_db(mmseqs, target_fasta, target_db, mask_lower=mask_lower)
    search_cmd = [
        str(mmseqs),
        "search",
        str(query_db),
        str(target_db),
        str(result_db),
        str(tmp_dir),
        "--search-type",
        MMSEQS_SEARCH_TYPE,
        "--strand",
        str(strand),
        "--mask-lower-case",
        str(mask_lower),
        "--cov-mode",
        MMSEQS_COV_MODE,
        "--min-seq-id",
        min_seq_id,
        "-c",
        min_cov,
        "-e",
        MMSEQS_EVALUE,
        "--max-seqs",
        MMSEQS_MAX_SEQS,
        "--threads",
        str(threads),
    ]
    if split_memory_limit is not None:
        search_cmd.extend(["--split-memory-limit", split_memory_limit])
    t_search, _ = run_cmd(search_cmd)
    t_conv, _ = run_cmd(
        [
            str(mmseqs),
            "convertalis",
            str(query_db),
            str(target_db),
            str(result_db),
            str(tsv_path),
            "--format-output",
            MMSEQS_FORMAT_OUTPUT,
            "--threads",
            str(threads),
        ]
    )
    shutil.rmtree(tmp_dir, ignore_errors=True)
    for pattern in ("targetDB*", "resultDB*"):
        for path in run_dir.glob(pattern):
            path.unlink(missing_ok=True)

    return tsv_path, {
        "createdb_seconds": round(t_db, 2),
        "search_seconds": round(t_search, 2),
        "convertalis_seconds": round(t_conv, 2),
        "total_seconds": round(t_db + t_search + t_conv, 2),
        "tsv_bytes": tsv_path.stat().st_size,
    }


def run_synthetic_sanity_tests(mmseqs: Path, work_dir: Path, threads: int = 4) -> dict[str, bool]:
    """Verify --strand 2, --mask-lower-case 1, and 32 kb + 2 kb boundary recovery."""
    tdir = work_dir / "sanity"
    tdir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(12345)

    def rand_dna(length: int, lower: bool = False) -> str:
        alphabet = "acgt" if lower else "ACGT"
        return "".join(rng.choice(alphabet) for _ in range(length))

    seq_upper = rand_dna(1_000, lower=False)
    seq_lower = rand_dna(1_000, lower=True)
    seq_rc = revcomp(seq_upper)
    # Plant a 1 kb query directly across the 32,000 bp chunk boundary (31,500..32,500).
    seq_boundary = rand_dna(1_000, lower=False)
    long_target = rand_dna(31_500) + seq_boundary + rand_dna(37_500)

    q_fa = tdir / "q.fa"
    t_fa = tdir / "t.fa"
    with open(q_fa, "w") as fq:
        fq.write(f">q_upper\n{seq_upper}\n")
        fq.write(f">q_lower\n{seq_lower}\n")
        fq.write(f">q_boundary\n{seq_boundary}\n")
    with open(t_fa, "w") as ft:
        ft.write(f">t_rc_upper\n{seq_rc}\n")
        ft.write(f">t_lower\n{seq_lower}\n")
        ft.writelines(
            f">t_long_{idx}\n{chunk}\n" for idx, chunk in enumerate(split_and_tile_target(long_target))
        )

    def search_hits(mask_lower: int, strand: int) -> set[tuple[str, str]]:
        sdir = tdir / f"m{mask_lower}_s{strand}"
        sdir.mkdir(parents=True, exist_ok=True)
        qdb = sdir / "qDB"
        build_mmseqs_db(mmseqs, q_fa, qdb, mask_lower=mask_lower)
        tsv, _ = run_mmseqs_search(
            mmseqs=mmseqs,
            query_db=qdb,
            target_fasta=t_fa,
            run_dir=sdir,
            threads=threads,
            split_memory_limit="16G",
            mask_lower=mask_lower,
            strand=strand,
            min_seq_id="0.8",
            min_cov="0.8",
        )
        hits: set[tuple[str, str]] = set()
        for line in tsv.read_text().splitlines():
            if line.strip():
                parts = line.split("\t")
                hits.add((parts[0], parts[1]))
        return hits

    h_m1_s2 = search_hits(mask_lower=1, strand=2)
    h_m1_s1 = search_hits(mask_lower=1, strand=1)
    h_m0_s2 = search_hits(mask_lower=0, strand=2)

    checks = {
        "rc_found_with_strand2": ("q_upper", "t_rc_upper") in h_m1_s2,
        "rc_missed_with_strand1": ("q_upper", "t_rc_upper") not in h_m1_s1,
        "lower_masked_with_m1": ("q_lower", "t_lower") not in h_m1_s2,
        "lower_found_with_m0": ("q_lower", "t_lower") in h_m0_s2,
        "boundary_recovered": any(
            q == "q_boundary" and t.startswith("t_long_") for q, t in h_m1_s2
        ),
    }
    LOGGER.info("Synthetic MMseqs2 sanity checks: %s", checks)
    if not all(checks.values()):
        raise RuntimeError(f"Synthetic MMseqs2 sanity checks failed: {checks}")
    return checks
