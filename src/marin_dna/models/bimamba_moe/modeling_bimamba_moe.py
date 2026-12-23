"""Pure-PyTorch Hugging Face reference model for Bi-Mamba-2 MoE (MLM)."""

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, ClassVar, Protocol, runtime_checkable

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedModel
from transformers.modeling_outputs import MaskedLMOutput

from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig


@dataclass
class MoeLayerStats:
    """Routing diagnostics and valid-token margin tensor from one MoE layer."""

    expert_counts: torch.Tensor
    s_minus_alpha: torch.Tensor
    valid_flat: torch.Tensor
    qb_beta: torch.Tensor
    bias_std: torch.Tensor


@dataclass
class BiMamba2MoeOutput(MaskedLMOutput):
    """MaskedLMOutput extended with per-layer MoE routing stats."""

    moe_stats: tuple[MoeLayerStats, ...] | None = None


@runtime_checkable
class ValidPrefixPlan(Protocol):
    """Symmetric involution permuting each sample's valid prefix while fixing trailing pad."""

    def apply(self, x: torch.Tensor) -> torch.Tensor: ...


class _UnresolvedPlan(Enum):
    SENTINEL = 0


def _gather_along_seq(x: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    idx = perm.view(*perm.shape, *([1] * (x.ndim - 2))).expand_as(x)
    return torch.gather(x, dim=1, index=idx)


class _InvolutionPermuteFn(torch.autograd.Function):
    """Deterministic gather-only autograd op for a symmetric dim=1 involution."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(perm)
        return _gather_along_seq(x, perm)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None]:
        (perm,) = ctx.saved_tensors
        return _gather_along_seq(grad_out, perm), None


@dataclass(frozen=True)
class LocalValidPrefixPlan:
    """Single-rank (cp=1) valid-prefix involution plan reused across all layers."""

    perm: torch.Tensor

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        return _InvolutionPermuteFn.apply(x, self.perm)


def validate_and_build_local_valid_prefix_plan(
    attention_mask: torch.Tensor,
) -> LocalValidPrefixPlan | None:
    """Validate contiguous right-padding on ``attention_mask`` and build local involution.

    Returns ``None`` when all positions are valid so callers take the zero-overhead
    unpadded fast path.
    """
    if attention_mask.ndim != 2:
        raise ValueError(
            "attention_mask must be 2D [batch, seq_len], "
            f"got shape {tuple(attention_mask.shape)}"
        )
    batch_size, seq_len = attention_mask.shape
    if batch_size == 0 or seq_len == 0:
        return None

    if attention_mask.dtype == torch.bool:
        token_valid = attention_mask
        has_invalid_values = token_valid.new_zeros((), dtype=torch.bool)
    else:
        has_invalid_values = ((attention_mask != 0) & (attention_mask != 1)).any()
        token_valid = attention_mask != 0

    has_pad = (~token_valid).any()
    has_zero_to_one = (
        (~token_valid[:, :-1] & token_valid[:, 1:]).any()
        if seq_len > 1
        else token_valid.new_zeros((), dtype=torch.bool)
    )
    invalid_vals_b, has_pad_b, bad_order_b = torch.stack(
        [has_invalid_values, has_pad, has_zero_to_one]
    ).tolist()
    if invalid_vals_b:
        raise ValueError("attention_mask must contain only boolean or 0/1 values")
    if bad_order_b:
        raise ValueError(
            "attention_mask must use contiguous right-padding (1...1 0...0 per sample); "
            "left-padded or non-contiguous masks are not supported"
        )
    if not has_pad_b:
        return None

    valid_lengths = token_valid.sum(dim=1, dtype=torch.long)
    positions = torch.arange(
        seq_len, device=token_valid.device, dtype=torch.long
    ).unsqueeze(0)
    perm = torch.where(
        positions < valid_lengths.unsqueeze(1),
        valid_lengths.unsqueeze(1) - 1 - positions,
        positions,
    )
    return LocalValidPrefixPlan(perm=perm)


@runtime_checkable
class ExecutionHooks(Protocol):
    """Optional Tier 1 runtime hooks keeping canonical module __call__ / FSDP2 intact."""

    @property
    def cp_size(self) -> int: ...

    @property
    def ep_size(self) -> int: ...

    @property
    def compute_local_qb(self) -> bool: ...

    def build_valid_prefix_plan(
        self, attention_mask: torch.Tensor
    ) -> ValidPrefixPlan | None: ...

    def serialize_reverse_branch(
        self, u_rev: torch.Tensor, fwd_out: torch.Tensor
    ) -> torch.Tensor: ...

    def conv_halo(
        self, xBC: torch.Tensor, *, d_conv: int, reverse: bool
    ) -> torch.Tensor | None: ...

    def causal_conv1d(
        self,
        xBC: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        *,
        d_conv: int,
        halo: torch.Tensor | None,
    ) -> torch.Tensor: ...

    def recv_initial_state(
        self,
        trigger: torch.Tensor,
        *,
        state_shape: tuple[int, ...],
        state_dtype: torch.dtype,
        reverse: bool,
    ) -> torch.Tensor | None: ...

    def send_final_state(
        self,
        y_local: torch.Tensor,
        final_state: torch.Tensor,
        *,
        reverse: bool,
    ) -> torch.Tensor: ...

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
        initial_states: torch.Tensor | None,
        return_final_states: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]: ...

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

    def select_experts(
        self, layer_idx: int, selected_experts: torch.Tensor
    ) -> torch.Tensor: ...

    def routed_moe(
        self,
        x_flat: torch.Tensor,
        selected_experts: torch.Tensor,
        combine_weights: torch.Tensor,
        gate_proj: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        *,
        num_experts: int,
    ) -> torch.Tensor: ...


class RMSNormGated(nn.Module):
    """Gated RMSNorm matching Mamba-2's inner normalization."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-5,
        norm_before_gate: bool = False,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
        self.norm_before_gate = norm_before_gate

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_f = x.float()
        z_f = z.float()
        if not self.norm_before_gate:
            x_f = x_f * F.silu(z_f)
        rstd = torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + self.eps)
        out = x_f * rstd * self.weight.float()
        if self.norm_before_gate:
            out = out * F.silu(z_f)
        return out.to(dtype)


def _segsum(x: torch.Tensor) -> torch.Tensor:
    """Numerically stable log-domain segment sum for intra-chunk SSD decay."""
    size = x.size(-1)
    x_rep = x.unsqueeze(-1).expand(*x.shape, size)
    mask = torch.tril(
        torch.ones(size, size, device=x.device, dtype=torch.bool), diagonal=-1
    )
    x_rep = x_rep.masked_fill(~mask, 0.0)
    x_segsum = torch.cumsum(x_rep, dim=-2)
    tril_mask = torch.tril(
        torch.ones(size, size, device=x.device, dtype=torch.bool), diagonal=0
    )
    return x_segsum.masked_fill(~tril_mask, -torch.inf)


def ssd_chunk_scan_reference(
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
    """Pure-PyTorch SSD chunk scan with grouped C @ B^T and elementwise state recurrence."""
    batch, seq_len, nheads, headdim = x.shape
    ngroups = B.shape[2]
    d_state = B.shape[3]
    heads_per_group = nheads // ngroups

    rem = seq_len % chunk_size
    if rem != 0:
        pad = chunk_size - rem
        x_in = F.pad(x, (0, 0, 0, 0, 0, pad))
        dt_in = F.pad(dt, (0, 0, 0, pad))
        B_in = F.pad(B, (0, 0, 0, 0, 0, pad))
        C_in = F.pad(C, (0, 0, 0, 0, 0, pad))
        dt_eff = F.softplus(dt_in.float() + dt_bias.float())
        valid_mask = torch.ones(
            (1, seq_len + pad, 1), device=x.device, dtype=torch.float32
        )
        valid_mask[:, seq_len:, :] = 0.0
        dt_eff = dt_eff * valid_mask
    else:
        x_in = x
        dt_eff = F.softplus(dt.float() + dt_bias.float())
        B_in = B
        C_in = C

    padded_len = x_in.shape[1]
    n_chunks = padded_len // chunk_size
    dtype = x.dtype

    x_scaled = x_in.float() * dt_eff.unsqueeze(-1)
    dA = A.float().view(1, 1, nheads) * dt_eff

    X_blk = x_scaled.view(batch, n_chunks, chunk_size, nheads, headdim)
    B_blk = B_in.float().view(batch, n_chunks, chunk_size, ngroups, d_state)
    C_blk = C_in.float().view(batch, n_chunks, chunk_size, ngroups, d_state)
    A_blk = dA.view(batch, n_chunks, chunk_size, nheads).permute(0, 1, 3, 2)
    A_cumsum = torch.cumsum(A_blk, dim=-1)

    CB = torch.einsum("bclgn,bcsgn->bcgls", C_blk, B_blk)
    L_mask = torch.exp(_segsum(A_blk))
    attn = CB.repeat_interleave(heads_per_group, dim=2) * L_mask
    Y_diag = torch.einsum("bchls,bcshp->bclhp", attn, X_blk)

    decay_states = torch.exp(A_cumsum[..., -1:] - A_cumsum)
    B_heads = B_blk.repeat_interleave(heads_per_group, dim=3)
    X_dec = X_blk * decay_states.permute(0, 1, 3, 2).unsqueeze(-1)
    states = torch.einsum("bclhn,bclhp->bchnp", B_heads, X_dec)

    if initial_states is None:
        prev_state = torch.zeros(
            batch, nheads, headdim, d_state, device=x.device, dtype=torch.float32
        )
    else:
        prev_state = initial_states.float()
    states_hp = states.permute(0, 1, 2, 4, 3)
    chunk_decay = torch.exp(A_cumsum[..., -1])
    chunk_states: list[torch.Tensor] = []
    for chunk_idx in range(n_chunks):
        chunk_states.append(prev_state)
        prev_state = (
            chunk_decay[:, chunk_idx, :, None, None] * prev_state
            + states_hp[:, chunk_idx]
        )
    states_in = torch.stack(chunk_states, dim=1)
    final_state = prev_state

    state_decay_out = torch.exp(A_cumsum)
    C_heads = C_blk.repeat_interleave(heads_per_group, dim=3)
    Y_off_raw = torch.einsum("bclhn,bchpn->bclhp", C_heads, states_in)
    Y_off = Y_off_raw * state_decay_out.permute(0, 1, 3, 2).unsqueeze(-1)

    y = (Y_diag + Y_off).reshape(batch, padded_len, nheads, headdim)[:, :seq_len]
    y = y.to(dtype) + D.to(dtype).view(1, 1, nheads, 1) * x
    if return_final_states:
        return y, final_state
    return y


class Mamba2Mixer(nn.Module):
    """Canonical unidirectional Mamba-2 SSD mixer."""

    def __init__(self, config: BiMamba2MoeConfig) -> None:
        super().__init__()
        self.d_model = config.hidden_size
        self.d_state = config.d_state
        self.d_conv = config.d_conv
        self.expand = config.expand
        self.head_dim = config.head_dim
        self.num_heads = config.num_heads
        self.ngroups = config.ngroups
        self.chunk_size = config.chunk_size
        self.d_inner = self.expand * self.d_model
        self.conv_dim = self.d_inner + 2 * self.ngroups * self.d_state

        d_in_proj = 2 * self.d_inner + 2 * self.ngroups * self.d_state + self.num_heads
        self.in_proj = nn.Linear(self.d_model, d_in_proj, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=self.d_conv,
            groups=self.conv_dim,
            bias=config.conv_bias,
            padding=0,
        )

        self.dt_bias = nn.Parameter(torch.empty(self.num_heads))
        self.A_log = nn.Parameter(torch.empty(self.num_heads))
        self.D = nn.Parameter(torch.ones(self.num_heads))
        self.norm = RMSNormGated(
            self.d_inner,
            eps=config.rms_norm_eps,
            norm_before_gate=config.norm_before_gate,
        )
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)
        self._reset_mamba_parameters()

    def _reset_mamba_parameters(
        self,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init_floor: float = 1e-4,
        A_init_range: tuple[float, float] = (1.0, 16.0),
    ) -> None:
        dt = torch.exp(
            torch.rand(self.num_heads) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_bias.copy_(inv_dt)
            A = torch.empty(self.num_heads).uniform_(*A_init_range)
            self.A_log.copy_(torch.log(A))
            self.D.fill_(1.0)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        initial_states: torch.Tensor | None = None,
        return_final_states: bool = False,
        exec_hooks: ExecutionHooks | None = None,
        reverse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, _ = hidden_states.shape
        zxbcdt = self.in_proj(hidden_states)
        z, xBC, dt = torch.split(
            zxbcdt, [self.d_inner, self.conv_dim, self.num_heads], dim=-1
        )

        if exec_hooks is not None:
            halo = exec_hooks.conv_halo(xBC, d_conv=self.d_conv, reverse=reverse)
            xBC_conv = exec_hooks.causal_conv1d(
                xBC,
                self.conv1d.weight,
                self.conv1d.bias,
                d_conv=self.d_conv,
                halo=halo,
            )
        else:
            xBC_t = F.pad(xBC.transpose(1, 2), (self.d_conv - 1, 0))
            xBC_conv = F.silu(self.conv1d(xBC_t).transpose(1, 2))

        x, B, C = torch.split(
            xBC_conv,
            [self.d_inner, self.ngroups * self.d_state, self.ngroups * self.d_state],
            dim=-1,
        )

        A = -torch.exp(self.A_log.float())
        x_heads = x.view(batch, seq_len, self.num_heads, self.head_dim)
        B_grp = B.view(batch, seq_len, self.ngroups, self.d_state)
        C_grp = C.view(batch, seq_len, self.ngroups, self.d_state)

        if exec_hooks is not None:
            use_cp = exec_hooks.cp_size > 1
            if use_cp:
                init_state = exec_hooks.recv_initial_state(
                    x_heads,
                    state_shape=(batch, self.num_heads, self.head_dim, self.d_state),
                    state_dtype=torch.float32,
                    reverse=reverse,
                )
                ssd_res = exec_hooks.ssd_scan(
                    x_heads,
                    dt,
                    A,
                    B_grp,
                    C_grp,
                    chunk_size=self.chunk_size,
                    dt_bias=self.dt_bias,
                    D=self.D,
                    initial_states=init_state,
                    return_final_states=True,
                )
                assert isinstance(ssd_res, tuple)
                y_heads, final_state = ssd_res
                y_heads = exec_hooks.send_final_state(
                    y_heads, final_state, reverse=reverse
                )
            else:
                ssd_res = exec_hooks.ssd_scan(
                    x_heads,
                    dt,
                    A,
                    B_grp,
                    C_grp,
                    chunk_size=self.chunk_size,
                    dt_bias=self.dt_bias,
                    D=self.D,
                    initial_states=initial_states,
                    return_final_states=return_final_states,
                )
                if return_final_states:
                    assert isinstance(ssd_res, tuple)
                    y_heads, final_state = ssd_res
                else:
                    assert isinstance(ssd_res, torch.Tensor)
                    y_heads = ssd_res
                    final_state = None
            y = exec_hooks.rms_norm_gated(
                y_heads.reshape(batch, seq_len, self.d_inner),
                z,
                self.norm.weight,
                eps=self.norm.eps,
                norm_before_gate=self.norm.norm_before_gate,
            )
            out = self.out_proj(y)
            if return_final_states:
                assert final_state is not None
                return out, final_state
            return out

        ssd_out = ssd_chunk_scan_reference(
            x_heads,
            dt,
            A,
            B_grp,
            C_grp,
            chunk_size=self.chunk_size,
            dt_bias=self.dt_bias,
            D=self.D,
            initial_states=initial_states,
            return_final_states=return_final_states,
        )
        if return_final_states:
            assert isinstance(ssd_out, tuple)
            y_heads, final_state = ssd_out
        else:
            assert isinstance(ssd_out, torch.Tensor)
            y_heads = ssd_out
            final_state = None

        y = self.norm(y_heads.reshape(batch, seq_len, self.d_inner), z)
        out = self.out_proj(y)
        if return_final_states:
            assert final_state is not None
            return out, final_state
        return out


class SwiGLUMlp(nn.Module):
    """Canonical SwiGLU MLP used by the shared MoE expert."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(
        self, x: torch.Tensor, *, exec_hooks: ExecutionHooks | None = None
    ) -> torch.Tensor:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        act = (
            exec_hooks.swiglu(gate, up) if exec_hooks is not None else F.silu(gate) * up
        )
        return self.down_proj(act)


class BiMamba2RoutedExperts(nn.Module):
    """Stacked 3D routed SwiGLU expert weights compatible with F.grouped_mm and EP."""

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.global_num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Parameter(
            torch.empty(num_experts, intermediate_size, hidden_size)
        )
        self.up_proj = nn.Parameter(
            torch.empty(num_experts, intermediate_size, hidden_size)
        )
        self.down_proj = nn.Parameter(
            torch.empty(num_experts, hidden_size, intermediate_size)
        )

    def forward(
        self,
        x_flat: torch.Tensor,
        selected_experts: torch.Tensor,
        combine_weights: torch.Tensor,
        *,
        exec_hooks: ExecutionHooks | None = None,
    ) -> torch.Tensor:
        """Dropless expert dispatch (delegates to ExecutionHooks when provided)."""
        if exec_hooks is not None:
            return exec_hooks.routed_moe(
                x_flat,
                selected_experts,
                combine_weights,
                self.gate_proj,
                self.up_proj,
                self.down_proj,
                num_experts=self.global_num_experts,
            )

        num_tokens, _hidden_size = x_flat.shape
        top_k = selected_experts.shape[1]

        flat_experts = selected_experts.reshape(-1)
        flat_weights = combine_weights.reshape(-1)
        token_indices = (
            torch.arange(num_tokens, device=x_flat.device)
            .unsqueeze(1)
            .expand(num_tokens, top_k)
            .reshape(-1)
        )

        order = torch.argsort(flat_experts, stable=True)
        sorted_experts = flat_experts[order]
        sorted_tokens = token_indices[order]
        sorted_weights = flat_weights[order]
        counts = torch.bincount(sorted_experts, minlength=self.num_experts).tolist()

        out = torch.zeros_like(x_flat)
        offset = 0
        for expert_idx, count in enumerate(counts):
            if count == 0:
                continue
            tok_idx = sorted_tokens[offset : offset + count]
            w_e = sorted_weights[offset : offset + count].unsqueeze(-1)
            x_e = x_flat[tok_idx]
            h_e = F.silu(F.linear(x_e, self.gate_proj[expert_idx])) * F.linear(
                x_e, self.up_proj[expert_idx]
            )
            y_e = F.linear(h_e, self.down_proj[expert_idx]) * w_e
            out.index_add_(0, tok_idx, y_e.to(out.dtype))
            offset += count
        return out


@torch.no_grad()
def compute_qb_beta_local(
    s_minus_alpha: torch.Tensor,
    token_valid: torch.Tensor,
    *,
    num_experts_per_token: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-expert QB margin threshold beta on local tokens."""
    valid_mask = token_valid.bool()
    valid_count = valid_mask.sum(dtype=torch.int64)
    if int(valid_count.item()) == 0:
        return (
            torch.zeros(num_experts, device=s_minus_alpha.device, dtype=torch.float32),
            valid_count,
        )

    valid_scores = s_minus_alpha[valid_mask].float()
    logical_k = max(
        1,
        min(
            int(valid_count.item()),
            int(valid_count.item()) * num_experts_per_token // num_experts,
        ),
    )
    kth = int(valid_count.item()) - logical_k + 1
    beta = torch.kthvalue(valid_scores, k=kth, dim=0).values
    return beta, valid_count


class BiMamba2MoeSparseMlp(nn.Module):
    """Dropless SwiGLU MoE with 1 shared expert and QB-routed experts (zero aux loss)."""

    router_bias: torch.Tensor

    def __init__(self, config: BiMamba2MoeConfig, *, layer_idx: int = 0) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_experts = config.num_experts
        self.num_experts_per_token = config.num_experts_per_token
        self.routing_renorm_sum = config.routing_renorm_sum

        self.router = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.register_buffer(
            "router_bias",
            torch.zeros(config.num_experts, dtype=torch.float32),
            persistent=True,
        )
        self.shared_expert = (
            SwiGLUMlp(config.hidden_size, config.shared_expert_intermediate_size)
            if config.shared_expert_intermediate_size > 0
            else None
        )
        self.experts = BiMamba2RoutedExperts(
            config.num_experts, config.hidden_size, config.moe_intermediate_size
        )

    @torch.no_grad()
    def update_qb_bias(self, qb_beta: torch.Tensor) -> None:
        """Apply closed-form centered QB margin bias update between steps."""
        new_bias = -qb_beta.float()
        new_bias = new_bias - new_bias.mean()
        self.router_bias.copy_(new_bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        token_valid: torch.Tensor | None = None,
        exec_hooks: ExecutionHooks | None = None,
    ) -> tuple[torch.Tensor, MoeLayerStats]:
        batch, seq_len, hidden_size = hidden_states.shape
        x_flat = hidden_states.reshape(-1, hidden_size)
        num_tokens = x_flat.shape[0]
        dtype = hidden_states.dtype

        # Genuine FP32 projection/accumulation for router logits (not widened BF16).
        with torch.amp.autocast(device_type=x_flat.device.type, enabled=False):
            router_logits = F.linear(x_flat.float(), self.router.weight.float())
        biased_logits = router_logits + self.router_bias.detach().float()
        top_k_plus_1 = min(self.num_experts, self.num_experts_per_token + 1)
        topk_vals, topk_idx = torch.topk(biased_logits, top_k_plus_1, dim=-1)
        qb_alpha = topk_vals[:, -1:]
        free_selected = (
            topk_idx[:, :-1] if top_k_plus_1 > self.num_experts_per_token else topk_idx
        )
        selected_experts = (
            exec_hooks.select_experts(self.layer_idx, free_selected)
            if exec_hooks is not None
            else free_selected
        )

        selected_logits = torch.gather(router_logits, dim=-1, index=selected_experts)
        combine_weights = torch.sigmoid(selected_logits)
        combine_weights = combine_weights * (
            self.routing_renorm_sum / (combine_weights.sum(dim=-1, keepdim=True) + 1e-9)
        )
        combine_weights = combine_weights.to(dtype)

        routed_out = self.experts(
            x_flat, selected_experts, combine_weights, exec_hooks=exec_hooks
        )
        if self.shared_expert is not None:
            routed_out = routed_out + self.shared_expert(x_flat, exec_hooks=exec_hooks)

        with torch.no_grad():
            if token_valid is None:
                valid_flat = torch.ones(
                    num_tokens, device=x_flat.device, dtype=torch.bool
                )
            else:
                valid_flat = token_valid.reshape(-1).bool()
            s_minus_alpha = (router_logits - qb_alpha).detach()
            if exec_hooks is None or exec_hooks.compute_local_qb:
                qb_beta, _ = compute_qb_beta_local(
                    s_minus_alpha,
                    valid_flat,
                    num_experts_per_token=self.num_experts_per_token,
                    num_experts=self.num_experts,
                )
            else:
                qb_beta = torch.empty(0, device=x_flat.device, dtype=torch.float32)
            flat_sel = selected_experts.reshape(-1)
            counts = torch.zeros(
                self.num_experts, device=x_flat.device, dtype=torch.int64
            )
            if token_valid is None:
                ones = torch.ones(1, device=x_flat.device, dtype=torch.int64).expand_as(
                    flat_sel
                )
                counts.scatter_add_(0, flat_sel, ones)
            else:
                valid_weights = (
                    valid_flat.to(torch.int64)
                    .unsqueeze(1)
                    .expand_as(selected_experts)
                    .reshape(-1)
                )
                counts.scatter_add_(0, flat_sel, valid_weights)
            stats = MoeLayerStats(
                expert_counts=counts,
                s_minus_alpha=s_minus_alpha,
                valid_flat=valid_flat,
                qb_beta=qb_beta,
                bias_std=self.router_bias.std(unbiased=False),
            )

        return routed_out.view(batch, seq_len, hidden_size), stats


class BiMamba2MoeBlock(nn.Module):
    """Canonical PreNorm Untied Bidirectional Mamba-2 + MoE block."""

    def __init__(self, config: BiMamba2MoeConfig, *, layer_idx: int = 0) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.mixer_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mamba_fwd = Mamba2Mixer(config)
        self.mamba_rev = Mamba2Mixer(config)
        self.mlp_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.moe = BiMamba2MoeSparseMlp(config, layer_idx=layer_idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        token_valid: torch.Tensor | None = None,
        exec_hooks: ExecutionHooks | None = None,
        reverse_plan: ValidPrefixPlan
        | None
        | _UnresolvedPlan = _UnresolvedPlan.SENTINEL,
    ) -> tuple[torch.Tensor, MoeLayerStats]:
        if isinstance(reverse_plan, _UnresolvedPlan):
            if token_valid is None:
                resolved_plan: ValidPrefixPlan | None = None
            elif exec_hooks is not None and exec_hooks.cp_size > 1:
                resolved_plan = exec_hooks.build_valid_prefix_plan(token_valid)
            else:
                resolved_plan = validate_and_build_local_valid_prefix_plan(token_valid)
        else:
            resolved_plan = reverse_plan

        u = self.mixer_norm(hidden_states)
        fwd_out = self.mamba_fwd(u, exec_hooks=exec_hooks, reverse=False)
        assert isinstance(fwd_out, torch.Tensor)
        if resolved_plan is None:
            u_rev = torch.flip(u, dims=(1,))
            if exec_hooks is not None:
                u_rev = exec_hooks.serialize_reverse_branch(u_rev, fwd_out)
            rev_raw = self.mamba_rev(u_rev, exec_hooks=exec_hooks, reverse=True)
            assert isinstance(rev_raw, torch.Tensor)
            rev_out = torch.flip(rev_raw, dims=(1,))
        else:
            # Serialize before the CP all-to-all involution so backward completes the
            # reverse branch's collectives before launching forward-branch CP P2P.
            u_rev_in = (
                exec_hooks.serialize_reverse_branch(u, fwd_out)
                if exec_hooks is not None
                else u
            )
            u_rev = resolved_plan.apply(u_rev_in)
            # Valid-prefix involution places each sample's reversed valid prefix at
            # global [0 .. n_b - 1] and keeps <pad> at [n_b .. P - 1], so the reverse
            # mixer scans left-to-right across CP ranks with <pad> strictly at the tail.
            rev_raw = self.mamba_rev(u_rev, exec_hooks=exec_hooks, reverse=False)
            assert isinstance(rev_raw, torch.Tensor)
            rev_out = resolved_plan.apply(rev_raw)
        hidden_states = hidden_states + 0.5 * (fwd_out + rev_out)

        moe_out, moe_stats = self.moe(
            self.mlp_norm(hidden_states),
            token_valid=token_valid,
            exec_hooks=exec_hooks,
        )
        hidden_states = hidden_states + moe_out
        return hidden_states, moe_stats


class BiMamba2MoePreTrainedModel(PreTrainedModel):
    """Hugging Face PreTrainedModel base class for Bi-Mamba-2 MoE."""

    config_class = BiMamba2MoeConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules: ClassVar[list[str]] = ["BiMamba2MoeBlock"]

    def _init_weights(self, module: nn.Module) -> None:
        std = float(self.config.initializer_range)
        conv_std = float(self.config.conv_initializer_range)
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, nn.Conv1d):
            nn.init.normal_(module.weight, mean=0.0, std=conv_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.RMSNorm, RMSNormGated)):
            nn.init.ones_(module.weight)
        elif isinstance(module, BiMamba2RoutedExperts):
            nn.init.normal_(module.gate_proj, mean=0.0, std=std)
            nn.init.normal_(module.up_proj, mean=0.0, std=std)
            nn.init.normal_(module.down_proj, mean=0.0, std=std)
        elif isinstance(module, Mamba2Mixer):
            module._reset_mamba_parameters()


class BiMamba2MoeModel(BiMamba2MoePreTrainedModel):
    """Backbone stack of Untied Bi-Mamba-2 + MoE blocks."""

    def __init__(self, config: BiMamba2MoeConfig) -> None:
        super().__init__(config)
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id
        )
        self.layers = nn.ModuleList(
            [
                BiMamba2MoeBlock(config, layer_idx=i)
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.gradient_checkpointing = False
        self.last_residual_sq_sum: torch.Tensor | None = None
        self.last_residual_elem_count: torch.Tensor | None = None
        self.post_init()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        exec_hooks: ExecutionHooks | None = None,
    ) -> tuple[torch.Tensor, tuple[MoeLayerStats, ...]]:
        if attention_mask is not None:
            if attention_mask.shape != input_ids.shape:
                raise ValueError(
                    f"attention_mask shape {tuple(attention_mask.shape)} must match "
                    f"input_ids shape {tuple(input_ids.shape)}"
                )
            if exec_hooks is not None and exec_hooks.cp_size > 1:
                reverse_plan: ValidPrefixPlan | None = (
                    exec_hooks.build_valid_prefix_plan(attention_mask)
                )
            else:
                reverse_plan = validate_and_build_local_valid_prefix_plan(
                    attention_mask
                )
            token_valid: torch.Tensor | None = attention_mask.bool()
        else:
            reverse_plan = None
            token_valid = None

        hidden_states = self.embed_tokens(input_ids)

        all_moe_stats: list[MoeLayerStats] = []
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                hidden_states, stats = self._gradient_checkpointing_func(
                    layer.__call__,
                    hidden_states,
                    token_valid=token_valid,
                    exec_hooks=exec_hooks,
                    reverse_plan=reverse_plan,
                )
            else:
                hidden_states, stats = layer(
                    hidden_states,
                    token_valid=token_valid,
                    exec_hooks=exec_hooks,
                    reverse_plan=reverse_plan,
                )
            all_moe_stats.append(stats)

        with torch.no_grad():
            if token_valid is not None:
                h_sq = hidden_states.detach().float().square().sum(dim=-1)
                self.last_residual_sq_sum = (h_sq * token_valid.to(h_sq.dtype)).sum()
                self.last_residual_elem_count = token_valid.sum(
                    dtype=torch.float32
                ) * float(hidden_states.shape[-1])
            else:
                self.last_residual_sq_sum = (
                    hidden_states.detach().float().square().sum()
                )
                self.last_residual_elem_count = torch.tensor(
                    float(hidden_states.numel()),
                    dtype=torch.float32,
                    device=hidden_states.device,
                )

        hidden_states = self.norm(hidden_states)
        return hidden_states, tuple(all_moe_stats)


class BiMamba2MoeForMaskedLM(BiMamba2MoePreTrainedModel):
    """Bi-Mamba-2 MoE with untied MLM output head."""

    def __init__(self, config: BiMamba2MoeConfig) -> None:
        super().__init__(config)
        self.model = BiMamba2MoeModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Linear) -> None:
        self.lm_head = new_embeddings

    @torch.no_grad()
    def apply_qb_bias_updates(
        self, qb_betas: tuple[torch.Tensor, ...] | list[torch.Tensor]
    ) -> None:
        """Apply per-layer QB bias updates between optimization steps."""
        if len(qb_betas) != len(self.model.layers):
            raise ValueError(
                f"Expected {len(self.model.layers)} QB beta vectors, got {len(qb_betas)}"
            )
        for layer_mod, beta in zip(self.model.layers, qb_betas, strict=True):
            if not torch.isfinite(beta).all():
                raise ValueError("Non-finite QB beta encountered during bias update")
            layer = getattr(layer_mod, "_checkpoint_wrapped_module", layer_mod)
            assert isinstance(layer, BiMamba2MoeBlock)
            layer.moe.update_qb_bias(beta)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        return_dict: bool | None = None,
        *,
        exec_hooks: ExecutionHooks | None = None,
    ) -> BiMamba2MoeOutput | tuple[torch.Tensor, ...]:
        hidden_states, moe_stats = self.model(
            input_ids, attention_mask=attention_mask, exec_hooks=exec_hooks
        )
        logits = self.lm_head(hidden_states)

        loss: torch.Tensor | None = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.float().reshape(-1, self.config.vocab_size),
                labels.reshape(-1),
                ignore_index=-100,
            )

        use_return_dict = (
            self.config.use_return_dict if return_dict is None else return_dict
        )
        if not use_return_dict:
            output = (logits,)
            return (loss,) + output if loss is not None else output

        return BiMamba2MoeOutput(
            loss=loss,
            logits=logits,
            hidden_states=None,
            attentions=None,
            moe_stats=moe_stats,
        )
