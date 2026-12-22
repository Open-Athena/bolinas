# OpenGenome2 Phase 1 validation exports

Exports two Phase 1 validation datasets from the pinned `arcinstitute/opengenome2` release (`84d2a7e690c8bb395d1f4868822dfa031ea561c6`) to CoreWeave Zstd Parquet:

1. **Official `valid` split (`opengenome2-phase1-official-v1`):** `s3://marin-us-east-02a/MarinDNA/data/validation/opengenome2-phase1-official-v1/` (100% of all 9 `*_valid_chunk1.jsonl.gz` shards).
2. **Disjoint 5B `train` holdout (`opengenome2-phase1-sampled-5b-v1`):** `s3://marin-us-east-02a/MarinDNA/data/validation/opengenome2-phase1-sampled-5b-v1/` (5B target Savanna reference tokens across all 9 `*_train_chunk*.jsonl.gz` strata, disjoint from `phase1-300b-v1/sources.parquet`).

## Layout and schema

Both datasets share the PR #610 Parquet schema and provenance layout:

- `data/stratum=<id>/part-*.parquet`: Zstd-compressed Parquet shards with schema `source_id: uint64`, `text: string` (preserving original case and `@` stitch markers), `bp: uint64`.
- `sources.parquet`: contiguous zero-based `source_id` mapping to `(stratum, hf_shard, record_index)`.
- `manifest.json`: pinned revision, input shards, exclusion source (for Output 2), seed, output shards, and exact per-stratum and total record/bp/token/byte counts.
- Reference token count: one byte ID per UTF-8 byte of `text` plus one EOD token (`eod_id = 0`) per record (`Zymrael/savanna@7b819b86`, `savanna/tokenizer/tokenizer.py#L277-L306`).

## Output 1: Official Phase 1 `valid`

| Phase 1 stratum | Records | Actual bp | Actual tokens | Parquet bytes |
|---|---:|---:|---:|---:|
| GTDBv220 + IMG/PR | 50 | 1,431,395 | 1,431,445 | 449,330 |
| MGD metagenomics | 1,000 | 50,494,388 | 50,495,388 | 15,375,405 |
| IMG/VR | 50 | 363,466 | 363,516 | 111,962 |
| Eukaryotic mRNA, stitched | 1,000 | 3,488,490 | 3,489,490 | 1,094,890 |
| Eukaryotic mRNA | 1,000 | 2,142,469 | 2,143,469 | 672,187 |
| Eukaryotic 5 kb windows, stitched | 10 | 9,296,284 | 9,296,294 | 3,044,750 |
| Organelles | 100 | 3,859,718 | 3,859,818 | 1,143,224 |
| ncRNA | 1,000 | 764,708 | 765,708 | 236,514 |
| EPDnew promoters | 1,000 | 600,000 | 601,000 | 192,786 |
| **Total** | **5,210** | **72,440,918** | **72,446,128** | **22,321,048** |

## Output 2: Disjoint 5B holdout (`seed = 1001`)

Candidate records exclude all `48,895,795` `(stratum, hf_shard, record_index)` entries in `s3://marin-us-east-02a/MarinDNA/data/opengenome2/phase1-300b-v1/sources.parquet` (`335,970,449` eligible records remaining). Records are selected without replacement in deterministic SplitMix64 hash order (`seed = 1001`), stopping when adding the next record would exceed the stratum budget (or skipping an oversized tail record if stopping would leave the stratum more than 1% below target).

| Phase 1 stratum | Target tokens | Records | Actual bp | Actual tokens | Parquet bytes |
|---|---:|---:|---:|---:|---:|
| GTDBv220 + IMG/PR | 895,344,210 | 43,941 | 895,299,918 | 895,343,859 | 271,965,670 |
| MGD metagenomics | 1,193,792,280 | 298,466 | 1,193,485,399 | 1,193,783,865 | 369,200,962 |
| IMG/VR | 149,224,035 | 10,997 | 149,079,709 | 149,090,706 | 45,691,165 |
| Eukaryotic mRNA, stitched | 447,672,105 | 129,046 | 447,540,876 | 447,669,922 | 139,451,604 |
| Eukaryotic mRNA | 447,672,105 | 202,723 | 447,466,778 | 447,669,501 | 139,958,192 |
| Eukaryotic 5 kb windows, stitched | 1,740,947,075 | 7,373 | 1,736,928,944 | 1,736,936,317 | 557,301,540 |
| Organelles | 24,870,673 | 278 | 24,840,054 | 24,840,332 | 7,123,143 |
| ncRNA | 99,482,690 | 120,217 | 99,362,094 | 99,482,311 | 29,601,267 |
| EPDnew promoters | 994,827 | 1,655 | 993,000 | 994,655 | 316,990 |
| **Total** | **5,000,000,000** | **814,696** | **4,994,996,772** | **4,995,811,468** | **1,560,610,533** |

## Verification artifacts

- `evidence/official_manifest.json`: Output 1 `manifest.json` copy (`5,210` records, `72,446,128` tokens).
- `evidence/sampled_manifest.json`: Output 2 `manifest.json` copy (`814,696` records, `4,995,811,468` tokens).
- `evidence/disjointness_check.json`: programmatic proof of zero `(stratum, hf_shard, record_index)` intersection with `phase1-300b-v1/sources.parquet` (`48,895,795` vs `814,696`, `0` internal duplicates), plus schema/contiguity and official completeness checks.
- `evidence/savanna_comparison.json`: 54-record cross-check (27 per dataset, 3 per stratum) against pinned HF source shards and `Zymrael/savanna@7b819b86` `CharLevelTokenizer` (`all_exact_match: true`).

## Usage

Run local tests and static checks:

```bash
cd pipelines/issue-613
uv sync --locked --group dev
uv run --locked pytest -v
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
```

Run exports and verification on Iris `cw-us-east-02a`:

```bash
STAGING_OFFICIAL="s3://marin-us-east-08a/tmp/ttl=1d/opengenome2-phase1-official-v1/staging"
OUT_OFFICIAL="s3://marin-us-east-02a/MarinDNA/data/validation/opengenome2-phase1-official-v1"
STAGING_SAMPLED="s3://marin-us-east-08a/tmp/ttl=1d/opengenome2-phase1-sampled-5b-v1-seed1001/staging"
OUT_SAMPLED="s3://marin-us-east-02a/MarinDNA/data/validation/opengenome2-phase1-sampled-5b-v1"

uv run --locked iris --cluster=marin job run --user eczech --target-cluster cw-us-east-02a --priority batch \
  --cpu 4 --memory 16GB --disk 16GB --enable-extra-resources \
  -- bash -c "set -euo pipefail; python -m opengenome2_validation.cli export-official --staging-prefix '$STAGING_OFFICIAL' --output-prefix '$OUT_OFFICIAL'; python -m opengenome2_validation.cli verify-integrity --output-prefix '$OUT_OFFICIAL' --check-official-completeness"

uv run --locked iris --cluster=marin job run --user eczech --target-cluster cw-us-east-02a --priority batch \
  --replicas 24 --cpu 2 --memory 8GB --disk 24GB --enable-extra-resources --max-retries 10 \
  -- python -m opengenome2_validation.cli index --staging-prefix "$STAGING_SAMPLED"

uv run --locked iris --cluster=marin job run --user eczech --target-cluster cw-us-east-02a --priority batch \
  --cpu 4 --memory 16GB --disk 16GB --enable-extra-resources \
  -- bash -c "set -euo pipefail; python -m opengenome2_validation.cli prepare-exclusions --staging-prefix '$STAGING_SAMPLED'; python -m opengenome2_validation.cli plan --staging-prefix '$STAGING_SAMPLED' --target-tokens 5000000000 --seed 1001"

uv run --locked iris --cluster=marin job run --user eczech --target-cluster cw-us-east-02a --priority batch \
  --replicas 24 --cpu 2 --memory 8GB --disk 24GB --enable-extra-resources --max-retries 10 \
  -- python -m opengenome2_validation.cli export --staging-prefix "$STAGING_SAMPLED" --output-prefix "$OUT_SAMPLED"

uv run --locked iris --cluster=marin job run --user eczech --target-cluster cw-us-east-02a --priority batch \
  --cpu 8 --memory 32GB --disk 32GB --enable-extra-resources \
  -- bash -c "set -euo pipefail; python -m opengenome2_validation.cli finalize-sampled --staging-prefix '$STAGING_SAMPLED' --output-prefix '$OUT_SAMPLED'; python -m opengenome2_validation.cli verify-disjointness --sampled-prefix '$OUT_SAMPLED' --official-prefix '$OUT_OFFICIAL' --report-path '$STAGING_SAMPLED/evidence/disjointness_check.json'; python -m opengenome2_validation.cli verify-savanna --official-prefix '$OUT_OFFICIAL' --sampled-prefix '$OUT_SAMPLED' --samples-per-stratum 3 --report-path '$STAGING_SAMPLED/evidence/savanna_comparison.json'"
```
