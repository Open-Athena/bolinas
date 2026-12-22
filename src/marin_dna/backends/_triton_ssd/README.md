# Vendored Pure-Triton Mamba-2 SSD Kernels

This directory adapts the pure-Triton Mamba-2 SSD and gated RMSNorm kernels from
`state-spaces/mamba==2.3.2.post1` (Apache-2.0 License) under `src/marin_dna/backends/`.

## Rationale (Spec §2)

CoreWeave Iris H100 nodes run Python 3.13 + PyTorch 2.16+cu132 + Triton 3.9 without `nvcc`.
The upstream `mamba-ssm==2.3.2.post1` source distribution runs `import torch` in `setup.py`,
pulls `tilelang`, `apache-tvm-ffi`, and `quack-kernels`, and eagerly imports
`selective_scan_cuda` in `mamba_ssm/__init__.py`.

Per Spec §2 ("a clean Apache-2.0 wrapper avoiding `mamba_ssm/__init__.py`'s eager
`selective_scan_cuda` import"), only the pure-Triton SSD files and gated RMSNorm are
included here, with `causal-conv1d` handled by PyTorch `F.conv1d` (`torch.compile`) and
no C++/CUDA extension imports.

## Provenance and modifications

- **Upstream source:** `mamba_ssm==2.3.2.post1` (`mamba_ssm-2.3.2.post1.tar.gz`, Apache-2.0).
- **Files adapted:**
  - `mamba_ssm/ops/triton/ssd_bmm.py` -> `ssd_bmm.py`
  - `mamba_ssm/ops/triton/ssd_chunk_state.py` -> `ssd_chunk_state.py`
  - `mamba_ssm/ops/triton/ssd_state_passing.py` -> `ssd_state_passing.py`
  - `mamba_ssm/ops/triton/ssd_chunk_scan.py` -> `ssd_chunk_scan.py`
  - `mamba_ssm/ops/triton/ssd_combined.py` -> `ssd_combined.py`
  - `mamba_ssm/ops/triton/layernorm_gated.py` -> `layernorm_gated.py`
  - `mamba_ssm/ops/triton/k_activations.py` -> `k_activations.py`
  - `mamba_ssm/ops/triton/softplus.py` -> `softplus.py`
  - `mamba_ssm/utils/determinism.py` -> `determinism.py`
  - `mamba_ssm/utils/torch.py` -> `torch_amp.py`
- **Changes made:** Rewrote `mamba_ssm.*` package imports to `marin_dna.backends._triton_ssd.*`,
  removed unused `causal_conv1d` / `selective_scan` / `MambaSplitConv1dScanCombinedFn`
  C++/CUDA extension paths from `ssd_combined.py`, kept `_state_passing_bwd` `dinitstates`
  in `torch.float32` so CP backward boundary gradients avoid BF16 rounding, trimmed
  trailing whitespace / extra EOF blank lines, and added provenance headers. Core
  pure-Triton `mamba_chunk_scan_combined` kernels and math are unchanged.
