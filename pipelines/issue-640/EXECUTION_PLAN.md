# Pilot IsoFLOPs Execution Plan & Operational Receipts (Issue #640)

Secondary operational record for the `Bi-Mamba-2 MoE` pilot IsoFLOPs calibration and efficiency study (`Open-Athena/marin-dna`, base `mdna2`).

## Pinned Inputs & Environment
- **Model & Hyperparameter Recipe:** `ScalingHeuristic` from `src/marin_dna/models/bimamba_moe/scaling.py` (calibrated in `#629`), with exact analytic FLOPs from `compute_flops(spec).train_flops_per_token * realized_tokens` (no `6ND`, no Chinchilla loss surface).
- **Training Data:** `s3://marin-us-east-02a/MarinDNA/data/opengenome2/phase1-300b-8k-v1` (299.97B tokens, pre-packed 8,192-token windows, `seed=42`). Note: the single extreme-left endpoint `r4-c3e19-d384` consumed 309.59B tokens (1.032 epochs, a +3.2% single-pass wrap); all other 91 completed runs stayed strictly within 1.0 epoch.
- **Validation Data:** Full 35,399-window `s3://marin-us-east-02a/MarinDNA/data/validation/opengenome2-phase1-decontam-v1` (`eval_seed=42`, `mask_prob=0.15`, `repeat_weight=0.1` for 10:1 repeat-weighted primary loss and unweighted 1:1 companion metric).
- **Software Lock:** Isolated `pipelines/issue-640/uv.lock` (168 packages, PyTorch `2.16.0+cu132`, Triton `3.9`, `marin-iris`, `marin-rigging`, `scipy`, `matplotlib`, `wandb`). Primary `src/marin_dna/` was left unmodified.
- **Ephemeral S3 Transport:** `s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp640/{r1a,r1b,r2,r2_bench,r3_c1e19,r4_c3e19,r5_c1e20}` (all 111 JSON receipts persisted in `pipelines/issue-640/evidence/`; zero permanent checkpoints retained).
- **W&B Project:** `https://forge.coreweave.com/wandb/eric-czech/marin-dna-2`, run prefix `mdna-exp640-`, synced via dedicated batch CPU uploaders (`mdna-exp640-wandb-{r1b,r2,r3,r4,r5}`, 5/5 succeeded).

## Staged Execution Inventory

| Stage | Purpose | Completed Runs | Failed/OOM Probes | Completed-Receipt GPU-Hours | Evidence Dir |
| --- | --- | ---: | ---: | ---: | --- |
| `r1a` | Multi-scale profiling (`d=384..1280`, `1x/4x/8x`, EP/AC/mb/val, `torch.profiler`) | 39 | 17 (OOM boundary mapping) | 4.1 | `evidence/r1a/` |
| `r1b` | Pre-pilot (3e17 6w, 1e18 6w, 1e18 GBS probe 32..256) | 16 | 0 | 53.0 | `evidence/r1b/` |
| `r2_bench` | `torch.compile` block-level parity/speed audit (`d=512, 768, 1024`) | 5 | 1 (`d=1024 EP=8` Dynamo crash) | 1.3 | `evidence/r2_bench/` |
| `r2` | 16x H100 gang bench, 1e18 5w equivalence + `d=256`, 3e18 5w + harvested 1e18 horizon | 12 | 0 | 66.1 | `evidence/r2/` |
| `r3_c1e19` | 1e19 6w default + harvested 3e18 horizon + `d512-b256`, `d512-b128`, `d384-b256` | 9 | 0 | 258.6 | `evidence/r3_c1e19/` |
| `r4_c3e19` | 3e19 7w clean (`d=384..1152`, `GBS<=256`) + `d1024-b128` step-trough fix | 8 | 0 | 618.8 | `evidence/r4_c3e19/` |
| `r5_c1e20` | 1e20 3w out-of-sample confirmation (`d=640, 768, 896`, 32x H100 each) | 3 | 0 | 781.8 | `evidence/r5_c1e20/` |
| **Total** | **Full pilot ladder (3e17 to 1e20)** | **92** | **18** | **1,783.8** | `evidence/summary_metrics.json` |

*Note: Exact sum of completed-receipt H100 GPU-hours is 1,783.8 (stage rows above round individually to 1,783.7). Including `r4-c3e19-d1152`'s pre-resume segment before automatic step-8,000 S3 checkpoint recovery (~41 GPU-hours), total cluster compute was ~1,825 H100 GPU-hours.*

## Pipeline Modules (`pipelines/issue-640/src/isoflops_pilot/`)
- `spec.py`: Typed `IsoFlopRunSpec`, `MergeHorizonSpec`, `choose_execution_policy(...)`, and `build_isoflop_run_spec(...)` calling `#629`'s `ScalingHeuristic`.
- `runner.py`: Distributed PyTorch / FSDP2 / EP runner wrapping `marin_dna.training.trainer.run_training`, writing metrics, step profiles, and JSON receipts to the S3 bus.
- `submit.py`: Iris job submitter and multi-node gang coordinator (`launch-gang` via `iris_ctx()` registry, adapted from `refs/archive/issue-620`) plus OpenBao-only batch CPU W&B uploader submitter (adapted from `refs/archive/issue-628`).
- `s3_bus.py`: CoreWeave S3 credentials and single-writer-per-key bus helpers.
- `analysis.py`: Marin-inspired Huber-robust quadratic fitter in centered `log10(tokens)` with analytic BFGS gradient (`gtol=1e-12`), exact analytic `compute_flops()` interpolation across `d % 128 == 0`, direct power-law regression, and leave-high-out extrapolation evaluator.
- `report.py`: Deterministic generator for `evidence/summary_metrics.json` and all 5 figures (`figures/fig1..fig5.svg`).
- `launch_r1a_profile.py`, `launch_r1b_prepilot.py`, `launch_r2.py`, `launch_r3_c1e19.py`, `launch_r4_c3e19.py`, `kernel_probe.py`, `inspect_results.py`, `wandb_uploader.py`.

## Step-Time Phase Breakdown (Steady-State Profiling)

| Config | Step (ms) | Fw+Bw (%) | Grad Clip + Optim (%) | MoE Router-Bias Sync (%) | Telemetry Sync (%) | Data IO H2D (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `d=384, 4x, EP=1, b=32, ga=1` | 102.8 | 86.0 | 7.6 | 2.9 | 2.5 | 0.6 |
| `d=512, 8x, EP=1, b=64, ga=1` | 170.2 | 88.4 | 6.4 | 2.4 | 2.1 | 0.5 |
| `d=768, 8x, EP=1, b=128, ga=2` | 672.0 | 94.5 | 3.1 | 1.3 | 0.7 | 0.2 |
| `d=768, 16x, EP=1, b=128, ga=1` | 359.3 | 89.0 | 8.0 | 1.4 | 1.2 | 0.2 |
| `d=1024, 8x, EP=8, b=128, ga=4` | 1,299.9 | 95.2 | 3.1 | 0.9 | 0.4 | 0.1 |
| `d=1024, 16x, EP=8, b=128, ga=2` | 670.4 | 93.6 | 3.9 | 1.1 | 0.8 | 0.1 |
| `d=1280, 8x, EP=8, b=128, ga=8` | 2,328.6 | 95.5 | 3.2 | 0.6 | 0.3 | 0.1 |

## Verification Commands
```bash
# From repository root (archived under refs/archive/issue-640)
./pipelines/issue-640/.venv/bin/pytest -q pipelines/issue-640/tests/test_isoflops_pilot.py
./pipelines/issue-640/.venv/bin/ruff check pipelines/issue-640/src pipelines/issue-640/tests
./pipelines/issue-640/.venv/bin/mypy --config-file /dev/null --ignore-missing-imports pipelines/issue-640/src/isoflops_pilot/
./pipelines/issue-640/.venv/bin/python -m isoflops_pilot.report
```
