# Pipeline Archive

Secondary pipelines, one-off experiments, and verification artifacts preserved via permanent Git refs (`refs/archive/<id>`) rather than kept on `mdna2`.

Inspect any entry: `git fetch origin <ref> && git show <ref>:<path>`

---

## issue-609 · OpenGenome2 Phase 1 300B export

- **Ref:** `refs/archive/issue-609` · **Commit:** [`d39b170e`](https://github.com/Open-Athena/marin-dna/tree/d39b170e7eacb415a335dada4442f5ea4eeb304e/pipelines/issue-609) · **PR:** `#610` · **Path:** `pipelines/issue-609/`
- **Scope:** Export 300B Savanna byte-tokenizer reference tokens from pinned `arcinstitute/opengenome2` (`84d2a7e6`, 194 `*_train_chunk*.jsonl.gz` shards, 2.02T pool across 384.9M records); 9 Phase 1 strata renormalized from 100.52% published weights; single-count whole records preserving case and `@` stitch markers; realized 299,972,547,012 tokens (48,895,795 records).
- **Outputs:** `s3://marin-us-east-02a/MarinDNA/data/opengenome2/phase1-300b-v1/`: 194 Zstd Parquet shards (`data/stratum=<id>/part-*.parquet`, 93.5 GB total, schema `source_id: uint64`, `text: string`, `bp: uint64`), `sources.parquet` (48.9M rows, 282.7 MB, mapping `source_id -> stratum, hf_shard, record_index`), `manifest.json`.
- **Implementation:** 4-stage Iris CLI (`index -> plan -> export -> finalize/verify`) on `cw-us-east-02a`; Levanter `UrlDataSource`, Rigging `StoragePath`, PyArrow Zstd Parquet; deterministic SplitMix64 hash sampling without replacement (`seed=42`, `sampling.py`); 24 batch replicas (`2 CPU / 8GB`) for index and export, `8 CPU / 32GB` for finalize/verify; 1d TTL staging under `s3://marin-us-east-08a/tmp/ttl=1d/...`.
- **Quirks & gotchas:** 48 replicas hit HF HTTP 429s (solved via single streaming GET + `Retry-After` backoff at 24 replicas); `eukaryotic_genic_windows` has single records up to 213.9M bp, stopping whole-record selection 27.5M tokens (-0.009%) below 300B; `uv` required `marin-finelog==0.2.101.dev50424389447` (`INTRA_CLUSTER_CIDRS`) and `httpx>=0.28.1,<1` (`aiobotocore` `TimeoutException`).
- **Verification:** `pytest` (8 tests), `ruff`, `mypy`; streaming `sources.parquet` uniqueness/contiguity check; 27-record cross-check (3/stratum) vs. pinned `Zymrael/savanna` (`7b819b86`) `CharLevelTokenizer` (`all_exact_match: true`); exact artifacts in `pipelines/issue-609/evidence/manifest.json` and `pipelines/issue-609/evidence/savanna_comparison.json`.
