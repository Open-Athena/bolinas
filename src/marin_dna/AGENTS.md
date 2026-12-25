# `src/marin_dna` Package Boundaries

This package separates published model architectures from execution backends, training runtimes, and one-off experiment pipelines.

## Layer boundaries

1. **Reference models (`src/marin_dna/models/`):**
   - Idiomatic Hugging Face `PreTrainedModel` + `PretrainedConfig` definitions (`src/marin_dna/models/bimamba_moe/`).
   - Keep `config.json` strictly architectural: no hardware, parallelism, precision, or kernel selection flags.
   - Define the canonical `state_dict` parameter tree, analytic FLOPs/token (`flops.py`), and calibrated `ScalingHeuristic` (`scaling.py`).
   - Pure-Python and NumPy submodules (`spec.py`, `tokenization.py`, `flops.py`, `scaling.py`) must remain importable without `torch`, `transformers`, or `wandb` so root `marin-dna` stays free of heavy runtime dependencies.

2. **Composable backends (`src/marin_dna/backends/`):**
   - *Tier 1 (Composable ops):* Strongly typed `Protocol`, `StrEnum`, and frozen dataclass interfaces (`BlockOps`, no untyped config dicts) for kernel swaps (for example, Triton SSD or `F.grouped_mm`) and distributed sharding (`DeviceMesh` FSDP2 x CP x EP) that leave the canonical `state_dict` tree unchanged.
   - *Tier 2 (Bespoke engines):* Self-contained execution engines that fuse across module boundaries or repack weights live outside `models/` and must implement lossless `load_canonical_state_dict` and `export_canonical_state_dict`.

3. **Training runtime (`src/marin_dna/training/`):**
   - Optimizers (`AdamH`, `MuonH`), deterministic `(seed, global_step, sample_idx)` replay, S3 Parquet streaming, DCP preemption checkpointing, and telemetry.
   - Depends on `models/` and `backends/`; `models/` must never import `backends/` or `training/`.

## Promotion rule

Prototype experimental kernels and schedules outside `src/marin_dna/` (for example under `pipelines/`). Promote into `src/marin_dna/backends/` or `src/marin_dna/training/` only after:
- Measured speedup on target hardware.
- Forward and backward numerical parity against the pure-PyTorch reference.
- Lossless canonical `state_dict` round-trip verification under the exact same analytic FLOPs/token numerator.
