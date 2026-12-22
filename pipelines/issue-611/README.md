# Bi-Mamba-2 MoE H100 Runtime and Throughput Baseline

Secondary Iris execution package for `Open-Athena/marin-dna#611` (`PR #612`).
Keeps heavy CUDA, Triton, PyTorch, Hugging Face, W&B, and Iris dependencies separated
from the root `marin-dna` lockfile.

## Environment and pinned specs

- Locked dependencies (`pipelines/issue-611/uv.lock`): `torch==2.16.0+cu132`,
  `triton==3.9.0`, `transformers==5.27.1`, `wandb==0.32.0`, `marin-rigging==0.2.532.dev50603826217`,
  `marin-iris==0.2.532.dev50603826217`, and editable `marin-dna`.
- Medium model: `d=1024, L=11, nheads=32, E=256, k=4, d_ff=512, d_shared=1024`
  (`252,047,936` active / `4,612,026,944` total / `1,078,022,775` dense-equiv,
  `539,045,888` fwd FLOPs/tok, `1,617,137,664` train FLOPs/tok = `1.62 GFLOPs/tok`,
  `6.6%` SSD, `989.5e12` H100 BF16 peak).
- Input data: `s3://marin-us-east-02a/MarinDNA/data/opengenome2/phase1-300b-v1/`
  (pinned `arcinstitute/opengenome2` rev `84d2a7e6`, 194 Zstd Parquet shards,
  `93,526,864,587` bytes, `299,972,547,012` tokens).
- Every Iris GPU task exports:
  `C_INCLUDE_PATH=/uv/cache/python/cpython-3.13-linux-x86_64-gnu/include/python3.13`
  and `WANDB_BASE_URL=https://api.forge.coreweave.com`, and verifies staged `uv.lock`
  SHA-256 (`MARIN_EXPECTED_LOCK_SHA256`).

## Stage cost caps, storage/transfers, and gates

All Iris jobs run with `--user eczech --priority batch --target-cluster cw-us-east-02a`
and explicit `--timeout` hard caps (zero cross-region or public-internet egress).

1. **Bounded pre-gate smoke (`H100x1`, `--parity-scale smoke`, `--timeout 900`):**
   - Cap `<= 0.25 H100-hours` (est. ~0.1 H100h); 0 S3 dataset reads; `< 50 KB` receipt.
   - Verifies CUDA BF16 forward/backward parity + `F.grouped_mm` execution only (`preflight_smoke_only: true`).
2. **Gate 1 (`H100x1`, `--parity-scale medium`, `--timeout 1800`):**
   - Cap `<= 0.5 H100-hours` (est. ~0.2 H100h); 1 real Phase 1 shard read (~500 MB LOTA).
   - Verifies Medium real-input BF16 fwd+bwd parity, Medium HF reload (`0.0` diff),
     Medium `FlopCounterMode` exact `1.000x/3.000x` over 2 chunks (`seq_len=256 >= 2*Q`), and full pytest.
3. **8-GPU rows (qualified before 32-GPU commitment, online W&B required, no checkpoint writes):**
   - `8 H100` (`1x8`), `8k`, `DP=8, CP=1, EP=1`, `GBS=16` (`131,072` tok/step, 10 warmup + 60 measure): cap `<= 4.0 H100h` (`--timeout 1800`, est. ~1.0 H100h, ~2-3 GB LOTA).
   - `8 H100` (`1x8`), `8k`, `DP=8, CP=1, EP=8`, `GBS=16`: cap `<= 4.0 H100h` (`--timeout 1800`, est. ~1.0 H100h, ~2-3 GB LOTA).
   - `8 H100` (`1x8`), `64k`, `DP=2, CP=4, EP=1`, `GBS=2`, `--activation-checkpointing`: cap `<= 5.3 H100h` (`--timeout 2400`, est. ~1.5 H100h, ~3-5 GB LOTA).
4. **Preemption DCP resume (`8 H100`, `--mode resume_test`, `--timeout 3600`):**
   - Cap `<= 8.0 H100h` (est. ~2.5 H100h); ~55-74 GB per S3 DCP checkpoint (`~110-148 GB` writes + `~55-74 GB` node-once S3 restore under fresh `s3://marin-us-east-08a/tmp/ttl=1d/...` root).
   - Two separate `torchrun` processes (200 + 200 steps), verifying loaded S3 marker and complete unique `(step, sample_idx)` window replay.
5. **Optimizer smokes (`8 H100`, `--mode wandb_smoke`, `--timeout 1800`):**
   - Live W&B runs on `eric-czech/marin-dna-2` for `AdamH` and `MuonH` (`<= 4.0 H100h` each).
6. **32-GPU row (`4x8` H100, `--timeout 2400`, scheduled only after 8-GPU rows qualify and EP winner is chosen):**
   - `32 H100`, `8k`, `DP=32, CP=1, EP={best}`, `GBS=64` (larger-global-batch comparison at `524,288` tok/step): cap `<= 21.3 H100h` (est. ~5-8 H100h, ~5-8 GB LOTA).
