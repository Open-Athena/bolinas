# OpenGenome2 Phase 1 300B export

Exports 300B reference tokens of Phase 1 training data from the pinned `arcinstitute/opengenome2` release (`84d2a7e690c8bb395d1f4868822dfa031ea561c6`) to CoreWeave Zstd Parquet at `s3://marin-us-east-02a/MarinDNA/data/opengenome2/phase1-300b-v1/`.

## Source data and sampling

- Input manifest: 194 `*_train_chunk*.jsonl.gz` shards across all nine directories in `json/pretraining_or_both_phases/` (`590,559,429,534` compressed bytes; `384,866,244` records; `2,019,859,567,231` Savanna reference tokens). Validation and test shards are excluded.
- Target weights: published Evo 2 Phase 1 loader weights (which sum to `100.52%`) renormalized to `100%` and apportioned across `300,000,000,000` reference tokens.
- Reference token count: one byte ID per byte of `text` plus one end-of-document token (`eod_id = 0`) per record, matching Savanna's `CharLevelTokenizer` (`Zymrael/savanna` at `7b819b8609ce0b29deff79358a294b59d8299d07`, `savanna/tokenizer/tokenizer.py#L277-L306`).
- Sampling: deterministic SplitMix64 hash ordering per record (`seed = 42`) selects whole source records once without replacement across all shards of each stratum. Original case and `@` stitch markers are preserved verbatim.

## Output layout

- `data/stratum=<id>/part-*.parquet`: 194 Zstd-compressed Parquet shards (`93,526,864,587` bytes total) with schema `source_id: uint64`, `text: string`, `bp: uint64`.
- `sources.parquet`: `48,895,795` rows (`282,727,475` bytes) mapping each `source_id` to `stratum`, `hf_shard`, and zero-based `record_index`.
- `manifest.json` (`s3://marin-us-east-02a/MarinDNA/data/opengenome2/phase1-300b-v1/manifest.json`): full record of input files, pinned revision, seed, output shards, per-stratum totals, and overall totals (`evidence/manifest.json` stores a checked-in copy).
- `evidence/savanna_comparison.json`: Marin–Savanna verification across 27 sampled records (3 per stratum), confirming exact text parity, case and `@` stitch preservation, and byte-level reference token counts.

## Export results

| Phase 1 stratum | Target share | Target tokens (B) | Actual share | Records | Actual bp | Actual tokens |
|---|---:|---:|---:|---:|---:|---:|
| GTDBv220 + IMG/PR | 17.9069% | 53.7207 | 17.9085% | 2,612,499 | 53,718,077,086 | 53,720,689,585 |
| MGD metagenomics | 23.8758% | 71.6275 | 23.8780% | 17,859,306 | 71,609,675,954 | 71,627,535,260 |
| IMG/VR | 2.9845% | 8.9534 | 2.9848% | 655,307 | 8,952,787,747 | 8,953,443,054 |
| Eukaryotic mRNA, stitched | 8.9534% | 26.8603 | 8.9543% | 7,741,923 | 26,852,585,353 | 26,860,327,276 |
| Eukaryotic mRNA | 8.9534% | 26.8603 | 8.9543% | 12,204,550 | 26,848,124,051 | 26,860,328,601 |
| Eukaryotic 5 kb windows, stitched | 34.8189% | 104.4568 | 34.8129% | 408,903 | 104,428,859,630 | 104,429,268,533 |
| Organelles | 0.4974% | 1.4922 | 0.4975% | 17,159 | 1,492,275,665 | 1,492,292,824 |
| ncRNA | 1.9897% | 5.9690 | 1.9898% | 7,296,830 | 5,961,674,931 | 5,968,971,761 |
| EPDnew promoters | 0.0199% | 0.0597 | 0.0199% | 99,318 | 59,590,800 | 59,690,118 |
| **Total** | **100%** | **300.0000** | **100%** | **48,895,795** | **299,923,651,217** | **299,972,547,012** |

The realized total of `299,972,547,012` reference tokens (`-27,452,988`, or `-0.0092%` relative to 300B) reflects whole-record selection boundaries without splitting records; single records in `eukaryotic_genic_windows` reach `213,942,776` bp.

## Usage

Run local tests and static checks:

```bash
cd pipelines/issue-609
uv sync --locked --group dev
uv run --locked pytest -v
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
```

Run the four-step export on Iris `cw-us-east-02a`:

```bash
STAGING="s3://marin-us-east-08a/tmp/ttl=1d/opengenome2-phase1-300b-v1-seed42/staging"
OUT="s3://marin-us-east-02a/MarinDNA/data/opengenome2/phase1-300b-v1"

uv run --locked iris --cluster=marin job run --target-cluster cw-us-east-02a --priority batch \
  --replicas 24 --cpu 2 --memory 8GB --disk 24GB --enable-extra-resources --max-retries 10 \
  -- python -m opengenome2_export.cli index --staging-prefix "$STAGING"

uv run --locked iris --cluster=marin job run --target-cluster cw-us-east-02a --priority batch \
  --cpu 4 --memory 16GB --disk 16GB --enable-extra-resources \
  -- python -m opengenome2_export.cli plan --staging-prefix "$STAGING" --target-tokens 300000000000 --seed 42

uv run --locked iris --cluster=marin job run --target-cluster cw-us-east-02a --priority batch \
  --replicas 24 --cpu 2 --memory 8GB --disk 24GB --enable-extra-resources --max-retries 10 \
  -- python -m opengenome2_export.cli export --staging-prefix "$STAGING" --output-prefix "$OUT"

uv run --locked iris --cluster=marin job run --target-cluster cw-us-east-02a --priority batch \
  --cpu 8 --memory 32GB --disk 32GB --enable-extra-resources \
  -- bash -c "set -euo pipefail; python -m opengenome2_export.cli finalize --staging-prefix '$STAGING' --output-prefix '$OUT'; python -m opengenome2_export.cli verify --output-prefix '$OUT' --samples-per-stratum 3"
```
