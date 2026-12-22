"""Pinned inputs, strata definitions, thresholds, and Arrow schemas."""

from __future__ import annotations

import pyarrow as pa

TRAIN_PREFIX = "s3://marin-us-east-02a/MarinDNA/data/opengenome2/phase1-300b-v1"
VAL_SAMPLED_PREFIX = (
    "s3://marin-us-east-02a/MarinDNA/data/validation/opengenome2-phase1-sampled-5b-v1"
)
VAL_OFFICIAL_PREFIX = (
    "s3://marin-us-east-02a/MarinDNA/data/validation/opengenome2-phase1-official-v1"
)
OUTPUT_PREFIX = (
    "s3://marin-us-east-02a/MarinDNA/data/validation/opengenome2-phase1-decontam-v1"
)
SCRATCH_ROOT = "s3://marin-us-east-08a/tmp/ttl=1d/issue-618-og2-decontam"

DATASET_SAMPLED = "sampled_5b"
DATASET_OFFICIAL = "official_valid"

STRATA: tuple[str, ...] = (
    "gtdb_v220_imgpr",
    "metagenomes",
    "imgvr_untagged",
    "mrna_splice_promoter",
    "mrna",
    "eukaryotic_genic_windows",
    "organelle",
    "ncrna",
    "promoters",
)

STRATUM_DISPLAY_NAMES: dict[str, str] = {
    "gtdb_v220_imgpr": "GTDB + IMG/PR",
    "metagenomes": "Metagenomes",
    "imgvr_untagged": "IMG/VR",
    "mrna_splice_promoter": "Euk mRNA (stitched)",
    "mrna": "Euk mRNA",
    "eukaryotic_genic_windows": "Euk 5 kb windows",
    "organelle": "Organelles",
    "ncrna": "ncRNA",
    "promoters": "Promoters",
}

STRATUM_TO_IDX: dict[str, int] = {stratum: idx for idx, stratum in enumerate(STRATA)}
NO_TRAIN_STRATUM_IDX = -1

EVAL_WINDOW_LEN = 8_000
QUERY_TILE_LEN = 1_000
MIN_QUERY_TILE_LEN = 50
MIN_WHOLE_WINDOW_QUERY_LEN = 15
TARGET_TILE_LEN = 32_000
TARGET_TILE_OVERLAP = 2_000
TARGET_TILE_STEP = TARGET_TILE_LEN - TARGET_TILE_OVERLAP

TARGET_CLEAN_WINDOWS_PER_STRATUM = 5_000
CANDIDATE_WINDOW_TARGETS: dict[str, int | None] = {
    "gtdb_v220_imgpr": 20_000,
    "metagenomes": 20_000,
    "imgvr_untagged": None,  # exhaust 100%
    "mrna_splice_promoter": 60_000,
    "mrna": 50_000,
    "eukaryotic_genic_windows": 30_000,
    "organelle": None,  # exhaust 100%
    "ncrna": None,  # exhaust 100%
    "promoters": None,  # exhaust 100%
}

DEFAULT_SEED = 2026
DOWNSAMPLE_SEED = 6180

MMSEQS_MIN_SEQ_ID = "0.5"
MMSEQS_MIN_COV = "0.1"
MMSEQS_COV_MODE = "2"
MMSEQS_EVALUE = "1e-3"
MMSEQS_MAX_SEQS = "1000"
MMSEQS_SEARCH_TYPE = "3"
MMSEQS_STRAND = "2"
MMSEQS_MASK_LOWER_CASE = "1"
MMSEQS_FORMAT_OUTPUT = "query,target,fident,qcov,qstart,qend,alnlen,evalue,bits"

# Identity thresholds stored in basis points (0..10000) inside per-base uint16 arrays.
FIDENT_BP_SCALE = 10_000
CURVE_IDENTITY_PCTS: tuple[int, ...] = tuple(range(70, 100))
ALL_CURVE_IDENTITY_PCTS: tuple[int, ...] = (50,) + CURVE_IDENTITY_PCTS
SUMMARY_IDENTITY_PCTS: tuple[int, ...] = (70, 80, 90, 95)
MATRIX_IDENTITY_THRESHOLDS: tuple[float, ...] = (0.70, 0.90, 0.95)
MATRIX_QCOV_THRESHOLD = 0.50

# Decontamination rule thresholds (exact rational comparisons via cross-multiplication).
STRICT_ID_PCT = 80
STRICT_COV_NUM = 1
STRICT_COV_DEN = 10

MIDDLE_ID_PCT = 90
MIDDLE_COV_NUM = 1
MIDDLE_COV_DEN = 10
MIDDLE_LONGEST_SPAN_BP = 250

PERMISSIVE_ID_PCT = 95
PERMISSIVE_COV_NUM = 1
PERMISSIVE_COV_DEN = 4

HOMOLOGY_NOVEL_THRESHOLD = 0.70
HOMOLOGY_TIER_NOVEL = "novel"
HOMOLOGY_TIER_HOMOLOGOUS = "homologous"

# Expected single-model and paired-diff window std devs (nats) for SE annotations.
SINGLE_MODEL_WINDOW_STD_NATS = 0.25
PAIRED_WINDOW_STD_NATS = 0.064

DECONTAM_OUTPUT_SCHEMA = pa.schema(
    [
        pa.field("window_id", pa.uint64(), nullable=False),
        pa.field("source_id", pa.uint64(), nullable=False),
        pa.field("segment_idx", pa.uint32(), nullable=False),
        pa.field("window_start", pa.uint64(), nullable=False),
        pa.field("stratum", pa.string(), nullable=False),
        pa.field("text", pa.string(), nullable=False),
        pa.field("bp", pa.uint64(), nullable=False),
        pa.field("max_fident", pa.float32(), nullable=False),
        pa.field("same_source_max_fident", pa.float32(), nullable=False),
        pa.field("cross_source_max_fident", pa.float32(), nullable=False),
        pa.field("longest_hit_bp_70", pa.uint64(), nullable=False),
        pa.field("longest_hit_bp_80", pa.uint64(), nullable=False),
        pa.field("longest_hit_bp_90", pa.uint64(), nullable=False),
        pa.field("covered_bp_70", pa.uint64(), nullable=False),
        pa.field("covered_bp_80", pa.uint64(), nullable=False),
        pa.field("covered_bp_90", pa.uint64(), nullable=False),
        pa.field("best_train_stratum", pa.string(), nullable=True),
        pa.field("homology_tier", pa.string(), nullable=False),
    ]
)

CANDIDATE_OVERLAP_SCHEMA = pa.schema(
    [
        pa.field("source_id", pa.uint64(), nullable=False),
        pa.field("segment_idx", pa.uint32(), nullable=False),
        pa.field("window_start", pa.uint64(), nullable=False),
        pa.field("stratum", pa.string(), nullable=False),
        pa.field("bp", pa.uint64(), nullable=False),
        pa.field("max_fident", pa.float32(), nullable=False),
        pa.field("same_source_max_fident", pa.float32(), nullable=False),
        pa.field("cross_source_max_fident", pa.float32(), nullable=False),
        pa.field("longest_hit_bp_70", pa.uint64(), nullable=False),
        pa.field("longest_hit_bp_80", pa.uint64(), nullable=False),
        pa.field("longest_hit_bp_90", pa.uint64(), nullable=False),
        pa.field("longest_hit_bp_95", pa.uint64(), nullable=False),
        pa.field("covered_bp_70", pa.uint64(), nullable=False),
        pa.field("covered_bp_80", pa.uint64(), nullable=False),
        pa.field("covered_bp_90", pa.uint64(), nullable=False),
        pa.field("covered_bp_95", pa.uint64(), nullable=False),
        pa.field("best_train_stratum", pa.string(), nullable=True),
        pa.field("homology_tier", pa.string(), nullable=False),
        pa.field("kept", pa.bool_(), nullable=False),
    ]
)
