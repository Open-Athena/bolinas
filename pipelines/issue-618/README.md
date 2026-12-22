# OpenGenome2 Phase 1 Validation Decontamination (`issue-618`)

Decontaminates `opengenome2-phase1-sampled-5b-v1` against 100% of `opengenome2/phase1-300b-v1` (all 194 training shards across all 9 Phase 1 strata) using MMseqs2 nucleotide search, exports fixed `8 kb` clean evaluation windows to `s3://marin-us-east-02a/MarinDNA/data/validation/opengenome2-phase1-decontam-v1/`, and audits `opengenome2-phase1-official-v1` (read-only) in the same scan.

## Layout

- `src/og2_decontam/constants.py`: pinned S3 prefixes, strata, MMseqs2 flags, thresholds, and Arrow schemas.
- `src/og2_decontam/tiling.py`: `@`-splitting, `8 kb` eval window slicing, `1 kb` query tiling, `32 kb + 2 kb` target tiling, `UniformWindowReservoir` (`uniform_without_replacement_across_all_windows`) across all shards, and shard packing.
- `src/og2_decontam/aggregation.py`: associative `ScanAccumulator` (per-base `uint16` `max_fident_bp` + per-window/per-tile scalars), decontamination rules, `70–99%` coverage curves, and `9x9` cross-source matrices.
- `src/og2_decontam/mmseqs_runner.py`: MMseqs2 subprocess runner and synthetic sanity tests (`--strand 2`, `--mask-lower-case 1`, `32 kb + 2 kb` boundary recovery).
- `src/og2_decontam/pipeline.py`: CLI stages (`prepare-queries`, `sanity-test`, `scan-shard-group`, `aggregate-and-export`, `verify-output`).
- `src/og2_decontam/render_figures.py`: SVG renderer generating `assets/fig1_overlap_landscape.svg`, `assets/fig2_thresholds_and_yield.svg`, and `assets/fig3_official_valid_overlap.svg` directly from `overlap_summary.json`.
- `tests/`: unit tests and local MMseqs2 synthetic sanity test.
- `assets/`: final publication SVGs.
- `evidence/`: exact copies of `manifest.json`, `overlap_summary.json`, `query_manifest.json`, `sanity_results.json`, and `verify_report.json`.

The 24 MB static Linux x86_64 AVX2 `mmseqs` binary is staged to 1-day TTL scratch on CoreWeave object storage during Iris runs and is never committed to git.
