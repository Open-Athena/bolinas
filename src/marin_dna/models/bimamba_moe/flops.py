"""Exact parameter census and analytic FLOPs/token for Bi-Mamba-2 MoE."""

import math
from dataclasses import dataclass

from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec

H100_BF16_PEAK_FLOPS_PER_SEC = 989.5e12


@dataclass(frozen=True)
class ParameterCensus:
    """Exact parameter counts for a Bi-Mamba-2 MoE specification."""

    embedding_params: int
    lm_head_params: int
    active_linear_params: int
    active_conv1d_params: int
    active_non_matmul_params: int
    total_routed_expert_params: int
    active_routed_expert_params: int

    @property
    def active_matmul_conv_params(self) -> int:
        """All active linear (mm/bmm/addmm, including lm_head) and conv1d weights."""
        return self.active_linear_params + self.active_conv1d_params

    @property
    def active_non_embed_params(self) -> int:
        return self.active_matmul_conv_params + self.active_non_matmul_params

    @property
    def active_params(self) -> int:
        return self.active_non_embed_params + self.embedding_params

    @property
    def total_non_embed_params(self) -> int:
        return (
            self.active_non_embed_params
            - self.active_routed_expert_params
            + self.total_routed_expert_params
        )

    @property
    def total_params(self) -> int:
        return self.total_non_embed_params + self.embedding_params

    @property
    def dense_equiv_params(self) -> float:
        """Geometric-mean dense-equivalent size sqrt(N_total * N_active) (non-embedding)."""
        return math.sqrt(self.total_non_embed_params * self.active_non_embed_params)


@dataclass(frozen=True)
class FlopBreakdown:
    """Analytic per-token FLOPs and MFU helper for Bi-Mamba-2 MoE."""

    census: ParameterCensus
    linear_conv_fwd_flops_per_token: int
    ssd_fwd_flops_per_token: int

    @property
    def fwd_flops_per_token(self) -> int:
        return self.linear_conv_fwd_flops_per_token + self.ssd_fwd_flops_per_token

    @property
    def train_flops_per_token(self) -> int:
        return 3 * self.fwd_flops_per_token

    @property
    def ssd_fraction(self) -> float:
        return self.ssd_fwd_flops_per_token / self.fwd_flops_per_token

    def mfu_percent(
        self,
        tokens_per_second_per_gpu: float,
        peak_flops_per_sec: float = H100_BF16_PEAK_FLOPS_PER_SEC,
    ) -> float:
        """Compute H100 BF16 Model FLOPs Utilization (%)."""
        return (
            self.train_flops_per_token * tokens_per_second_per_gpu / peak_flops_per_sec
        ) * 100.0


def count_parameters(spec: BiMamba2MoeSpec) -> ParameterCensus:
    """Compute exact active, total, matmul+conv, and non-embedding parameter counts."""
    d = spec.hidden_size
    n_layers = spec.num_hidden_layers
    d_inner = spec.d_inner
    conv_dim = spec.conv_dim

    # One Mamba-2 scan: in_proj + out_proj (linears), conv1d.weight, and non-matmul params.
    scan_linear = d * spec.in_proj_dim + d_inner * d
    scan_conv_w = conv_dim * spec.d_conv
    scan_conv_b = conv_dim if spec.conv_bias else 0
    # dt_bias, A_log, D (each nheads) + RMSNormGated weight (d_inner).
    scan_non_matmul = scan_conv_b + 3 * spec.num_heads + d_inner

    # Untied forward + reverse Mamba-2 per layer.
    bi_mamba_linear = 2 * scan_linear
    bi_mamba_conv_w = 2 * scan_conv_w
    bi_mamba_non_matmul = 2 * scan_non_matmul

    # Block pre-norms (RMSNorm_1, RMSNorm_2) + router + shared SwiGLU + routed SwiGLU.
    block_norms = 2 * d
    router_linear = d * spec.num_experts
    shared_linear = (
        3 * d * spec.shared_expert_intermediate_size
        if spec.shared_expert_intermediate_size > 0
        else 0
    )
    one_routed_expert = 3 * d * spec.moe_intermediate_size
    active_routed = spec.num_experts_per_token * one_routed_expert
    total_routed = spec.num_experts * one_routed_expert

    embed_params = spec.vocab_size * d
    lm_head_params = 0 if spec.tie_word_embeddings else spec.vocab_size * d
    final_norm_params = d

    active_linear = (
        n_layers * (bi_mamba_linear + router_linear + shared_linear + active_routed)
        + lm_head_params
    )
    active_conv1d = n_layers * bi_mamba_conv_w
    active_non_matmul = (
        n_layers * (bi_mamba_non_matmul + block_norms) + final_norm_params
    )

    return ParameterCensus(
        embedding_params=embed_params,
        lm_head_params=lm_head_params,
        active_linear_params=active_linear,
        active_conv1d_params=active_conv1d,
        active_non_matmul_params=active_non_matmul,
        total_routed_expert_params=n_layers * total_routed,
        active_routed_expert_params=n_layers * active_routed,
    )


def compute_flops(spec: BiMamba2MoeSpec) -> FlopBreakdown:
    """Compute exact analytic forward and training FLOPs/token for Bi-Mamba-2 MoE.

    Matches PyTorch FlopCounterMode on the pure-PyTorch reference:
    - F_fwd = 2 * N_active_matmul_conv + F_ssd_fwd
    - F_ssd_fwd = 2 * L * [2 * ngroups * Q * d_state + 2 * nheads * (Q * headdim + 2 * d_state * headdim)]
    - F_train = 3 * F_fwd
    """
    census = count_parameters(spec)
    linear_conv_fwd = 2 * census.active_matmul_conv_params
    ssd_per_scan = (
        2 * spec.ngroups * spec.chunk_size * spec.d_state
        + 2
        * spec.num_heads
        * (spec.chunk_size * spec.head_dim + 2 * spec.d_state * spec.head_dim)
    )
    ssd_fwd = 2 * spec.num_hidden_layers * ssd_per_scan
    return FlopBreakdown(
        census=census,
        linear_conv_fwd_flops_per_token=linear_conv_fwd,
        ssd_fwd_flops_per_token=ssd_fwd,
    )
