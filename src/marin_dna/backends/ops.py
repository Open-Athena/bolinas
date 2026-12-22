"""Tier 1 typed BlockOps protocols and kernel implementations."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, runtime_checkable

import torch
import torch.nn.functional as F

from marin_dna.models.bimamba_moe.modeling_bimamba_moe import ssd_chunk_scan_reference


class SsdBackendKind(StrEnum):
    """Mamba-2 SSD scan kernel selection."""

    REFERENCE = "reference"
    TRITON = "triton"


class MoeBackendKind(StrEnum):
    """Routed MoE expert GEMM backend selection."""

    REFERENCE = "reference"
    GROUPED_MM = "grouped_mm"


class ConvBackendKind(StrEnum):
    """Causal 1D depthwise convolution backend selection."""

    REFERENCE = "reference"
    COMPILED = "compiled"
    TRITON = "triton"


@dataclass(frozen=True)
class BackendConfig:
    """Strictly typed execution backend configuration (separate from model config.json)."""

    ssd: SsdBackendKind = SsdBackendKind.REFERENCE
    moe: MoeBackendKind = MoeBackendKind.REFERENCE
    conv: ConvBackendKind = ConvBackendKind.REFERENCE
    activation_checkpointing: bool = False


@runtime_checkable
class BlockOps(Protocol):
    """Composable Tier 1 ops boundary leaving the canonical state_dict unchanged."""

    def ssd_scan(
        self,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        *,
        chunk_size: int,
        dt_bias: torch.Tensor,
        D: torch.Tensor,
        initial_states: torch.Tensor | None = None,
        return_final_states: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]: ...

    def causal_conv1d(
        self,
        xBC: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        *,
        d_conv: int,
        halo: torch.Tensor | None = None,
    ) -> torch.Tensor: ...

    def swiglu(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor: ...

    def rms_norm_gated(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        *,
        eps: float,
        norm_before_gate: bool,
    ) -> torch.Tensor: ...

    def routed_moe(
        self,
        x_flat: torch.Tensor,
        selected_experts: torch.Tensor,
        combine_weights: torch.Tensor | None,
        gate_proj: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        *,
        num_local_experts: int,
    ) -> torch.Tensor: ...


def _causal_conv1d_impl(
    xBC: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    d_conv: int,
    halo: torch.Tensor | None,
) -> torch.Tensor:
    # xBC: [batch, seq_len, conv_dim]
    x_t = xBC.transpose(1, 2)  # [batch, conv_dim, seq_len]
    if halo is not None:
        x_padded = torch.cat([halo.transpose(1, 2), x_t], dim=-1)
    else:
        x_padded = F.pad(x_t, (d_conv - 1, 0))
    conv_dim = weight.shape[0]
    y_t = F.conv1d(x_padded, weight, bias, padding=0, groups=conv_dim)
    return F.silu(y_t.transpose(1, 2))


def use_bf16_grouped_mm(x_flat: torch.Tensor) -> bool:
    """Return True when CUDA BF16 F.grouped_mm should execute (direct BF16 or BF16 autocast)."""
    if not x_flat.is_cuda:
        return False
    if x_flat.dtype == torch.bfloat16:
        return True
    return torch.is_autocast_enabled("cuda") and (
        torch.get_autocast_dtype("cuda") == torch.bfloat16
    )


def _routed_moe_reference(
    x_flat: torch.Tensor,
    selected_experts: torch.Tensor,
    combine_weights: torch.Tensor | None,
    gate_proj: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    *,
    num_local_experts: int,
) -> torch.Tensor:
    num_tokens = x_flat.shape[0]
    top_k = selected_experts.shape[1]
    flat_experts = selected_experts.reshape(-1)
    flat_weights = combine_weights.reshape(-1) if combine_weights is not None else None
    token_indices = (
        torch.arange(num_tokens, device=x_flat.device)
        .unsqueeze(1)
        .expand(num_tokens, top_k)
        .reshape(-1)
    )
    order = torch.argsort(flat_experts, stable=True)
    sorted_experts = flat_experts[order]
    sorted_tokens = token_indices[order]
    sorted_weights = flat_weights[order] if flat_weights is not None else None
    counts = torch.bincount(sorted_experts, minlength=num_local_experts).tolist()

    out = torch.zeros_like(x_flat)
    offset = 0
    for expert_idx, count in enumerate(counts):
        if count == 0:
            continue
        tok_idx = sorted_tokens[offset : offset + count]
        x_e = x_flat[tok_idx]
        g_w = gate_proj[expert_idx].to(x_e.dtype)
        u_w = up_proj[expert_idx].to(x_e.dtype)
        d_w = down_proj[expert_idx].to(x_e.dtype)
        h_e = F.silu(F.linear(x_e, g_w)) * F.linear(x_e, u_w)
        y_e = F.linear(h_e, d_w)
        if sorted_weights is not None:
            y_e = y_e * sorted_weights[offset : offset + count].unsqueeze(-1)
        out.index_add_(0, tok_idx, y_e.to(out.dtype))
        offset += count
    return out


def run_grouped_mm_presorted(
    x_sorted: torch.Tensor,
    offs: torch.Tensor,
    gate_proj: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
) -> torch.Tensor:
    """Execute BF16 SwiGLU expert MLP via F.grouped_mm on pre-sorted tokens."""
    from marin_dna.backends._triton_conv1d import triton_swiglu

    g_w = gate_proj.to(torch.bfloat16).transpose(-2, -1)
    u_w = up_proj.to(torch.bfloat16).transpose(-2, -1)
    d_w = down_proj.to(torch.bfloat16).transpose(-2, -1)

    gate_out = F.grouped_mm(x_sorted, g_w, offs=offs, out_dtype=torch.bfloat16)
    up_out = F.grouped_mm(x_sorted, u_w, offs=offs, out_dtype=torch.bfloat16)
    hidden = triton_swiglu(gate_out, up_out)
    return F.grouped_mm(hidden, d_w, offs=offs, out_dtype=torch.bfloat16)


def _routed_moe_grouped_mm(
    x_flat: torch.Tensor,
    selected_experts: torch.Tensor,
    combine_weights: torch.Tensor | None,
    gate_proj: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    *,
    num_local_experts: int,
) -> torch.Tensor:
    if not use_bf16_grouped_mm(x_flat):
        return _routed_moe_reference(
            x_flat,
            selected_experts,
            combine_weights,
            gate_proj,
            up_proj,
            down_proj,
            num_local_experts=num_local_experts,
        )

    top_k = selected_experts.shape[1]
    flat_experts = selected_experts.reshape(-1)
    if flat_experts.numel() == 0:
        return torch.zeros_like(x_flat)

    # Sort by expert id (int32 radix sort is faster than int64 stable sort and preserves
    # identical expert grouping; F.grouped_mm accumulates within each expert).
    order = torch.argsort(flat_experts.to(torch.int32), stable=False)
    sorted_experts = flat_experts[order]

    # Async fixed-size expert histogram avoiding torch.bincount's host synchronization.
    counts = torch.zeros(num_local_experts, device=x_flat.device, dtype=torch.int32)
    ones = torch.ones(1, device=x_flat.device, dtype=torch.int32).expand_as(
        sorted_experts
    )
    counts.scatter_add_(0, sorted_experts, ones)
    offs = torch.cumsum(counts, dim=0, dtype=torch.int32)

    x_bf16 = x_flat.to(torch.bfloat16)
    if top_k == 1:
        sorted_tokens = order
    else:
        sorted_tokens = torch.div(order, top_k, rounding_mode="floor")
    x_sorted = x_bf16[sorted_tokens].contiguous()

    down_out = run_grouped_mm_presorted(x_sorted, offs, gate_proj, up_proj, down_proj)

    if combine_weights is not None:
        from marin_dna.backends._triton_moe import triton_moe_weighted_unpermute

        out = triton_moe_weighted_unpermute(down_out, order, combine_weights)
    elif top_k == 1:
        out = torch.empty(
            x_bf16.shape, dtype=down_out.dtype, device=down_out.device
        ).index_copy(0, sorted_tokens, down_out)
    else:
        out = torch.zeros_like(x_bf16)
        out.index_add_(0, sorted_tokens, down_out)
    return out.to(x_flat.dtype)


class ReferenceBlockOps:
    """Pure-PyTorch BlockOps implementation for CPU tests and parity reference."""

    def ssd_scan(
        self,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        *,
        chunk_size: int,
        dt_bias: torch.Tensor,
        D: torch.Tensor,
        initial_states: torch.Tensor | None = None,
        return_final_states: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return ssd_chunk_scan_reference(
            x,
            dt,
            A,
            B,
            C,
            chunk_size=chunk_size,
            dt_bias=dt_bias,
            D=D,
            initial_states=initial_states,
            return_final_states=return_final_states,
        )

    def causal_conv1d(
        self,
        xBC: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        *,
        d_conv: int,
        halo: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _causal_conv1d_impl(xBC, weight, bias, d_conv, halo)

    def swiglu(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return F.silu(gate) * up

    def rms_norm_gated(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        *,
        eps: float,
        norm_before_gate: bool,
    ) -> torch.Tensor:
        dtype = x.dtype
        x_f = x.float()
        z_f = z.float()
        if not norm_before_gate:
            x_f = x_f * F.silu(z_f)
        rstd = torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + eps)
        out = x_f * rstd * weight.float()
        if norm_before_gate:
            out = out * F.silu(z_f)
        return out.to(dtype)

    def routed_moe(
        self,
        x_flat: torch.Tensor,
        selected_experts: torch.Tensor,
        combine_weights: torch.Tensor | None,
        gate_proj: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        *,
        num_local_experts: int,
    ) -> torch.Tensor:
        return _routed_moe_reference(
            x_flat,
            selected_experts,
            combine_weights,
            gate_proj,
            up_proj,
            down_proj,
            num_local_experts=num_local_experts,
        )


class TritonGroupedBlockOps(ReferenceBlockOps):
    """H100 Tier 1 BlockOps: Triton SSD + Triton causal conv1d + F.grouped_mm + SwiGLU."""

    def __init__(self, config: BackendConfig | None = None) -> None:
        self.config = config or BackendConfig(
            ssd=SsdBackendKind.TRITON,
            moe=MoeBackendKind.GROUPED_MM,
            conv=ConvBackendKind.TRITON,
        )
        self._compiled_conv = None
        if self.config.conv == ConvBackendKind.COMPILED:
            self._compiled_conv = torch.compile(_causal_conv1d_impl, dynamic=True)
        self.grouped_mm_calls = 0

    def ssd_scan(
        self,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        *,
        chunk_size: int,
        dt_bias: torch.Tensor,
        D: torch.Tensor,
        initial_states: torch.Tensor | None = None,
        return_final_states: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.config.ssd != SsdBackendKind.TRITON or not x.is_cuda:
            return super().ssd_scan(
                x,
                dt,
                A,
                B,
                C,
                chunk_size=chunk_size,
                dt_bias=dt_bias,
                D=D,
                initial_states=initial_states,
                return_final_states=return_final_states,
            )
        from marin_dna.backends._triton_ssd.ssd_combined import (
            mamba_chunk_scan_combined,
        )

        return mamba_chunk_scan_combined(
            x if x.stride(-1) == 1 else x.contiguous(),
            dt if dt.stride(-1) == 1 else dt.contiguous(),
            A.float(),
            B if B.stride(-1) == 1 else B.contiguous(),
            C if C.stride(-1) == 1 else C.contiguous(),
            chunk_size=chunk_size,
            D=D,
            dt_bias=dt_bias,
            dt_softplus=True,
            initial_states=initial_states.float()
            if initial_states is not None
            else None,
            return_final_states=return_final_states,
        )

    def causal_conv1d(
        self,
        xBC: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        *,
        d_conv: int,
        halo: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.config.conv == ConvBackendKind.TRITON and xBC.is_cuda:
            from marin_dna.backends._triton_conv1d import triton_causal_conv1d_silu

            return triton_causal_conv1d_silu(
                xBC, weight, bias, d_conv=d_conv, halo=halo
            )
        if self._compiled_conv is not None and xBC.is_cuda:
            return self._compiled_conv(xBC, weight, bias, d_conv, halo)
        return super().causal_conv1d(xBC, weight, bias, d_conv=d_conv, halo=halo)

    def swiglu(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if self.config.ssd == SsdBackendKind.TRITON and gate.is_cuda:
            from marin_dna.backends._triton_conv1d import triton_swiglu

            return triton_swiglu(gate, up)
        return super().swiglu(gate, up)

    def rms_norm_gated(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        *,
        eps: float,
        norm_before_gate: bool,
    ) -> torch.Tensor:
        if self.config.ssd == SsdBackendKind.TRITON and x.is_cuda:
            from marin_dna.backends._triton_ssd.layernorm_gated import rmsnorm_fn

            return rmsnorm_fn(
                x,
                weight,
                None,
                z=z,
                eps=eps,
                norm_before_gate=norm_before_gate,
            )
        return super().rms_norm_gated(
            x, z, weight, eps=eps, norm_before_gate=norm_before_gate
        )

    def routed_moe(
        self,
        x_flat: torch.Tensor,
        selected_experts: torch.Tensor,
        combine_weights: torch.Tensor | None,
        gate_proj: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        *,
        num_local_experts: int,
    ) -> torch.Tensor:
        if self.config.moe == MoeBackendKind.GROUPED_MM:
            if use_bf16_grouped_mm(x_flat):
                self.grouped_mm_calls += 1
            return _routed_moe_grouped_mm(
                x_flat,
                selected_experts,
                combine_weights,
                gate_proj,
                up_proj,
                down_proj,
                num_local_experts=num_local_experts,
            )
        return super().routed_moe(
            x_flat,
            selected_experts,
            combine_weights,
            gate_proj,
            up_proj,
            down_proj,
            num_local_experts=num_local_experts,
        )
