"""Canonical architectural specification for Bi-Mamba-2 MoE."""

import math
from dataclasses import dataclass

DEFAULT_CONV_INITIALIZER_RANGE = 0.02


def default_initializer_range(hidden_size: int) -> float:
    """Width-scaled default init std: 0.5 / sqrt(d)."""
    if hidden_size <= 0:
        raise ValueError(f"hidden_size must be positive, got {hidden_size}")
    return 0.5 / math.sqrt(hidden_size)


@dataclass(frozen=True)
class BiMamba2MoeSpec:
    """Strictly architectural hyperparameters for Bi-Mamba-2 MoE (no runtime flags)."""

    vocab_size: int = 64
    hidden_size: int = 1024
    num_hidden_layers: int = 11
    num_heads: int = 32
    head_dim: int = 64
    expand: int = 2
    d_state: int = 128
    ngroups: int = 1
    d_conv: int = 4
    chunk_size: int = 128
    num_experts: int = 256
    num_experts_per_token: int = 4
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 1024
    rms_norm_eps: float = 1e-5
    conv_bias: bool = True
    norm_before_gate: bool = False
    tie_word_embeddings: bool = False
    initializer_range: float | None = None
    conv_initializer_range: float = DEFAULT_CONV_INITIALIZER_RANGE
    routing_renorm_sum: float = 2.5

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {self.hidden_size}")
        if self.num_hidden_layers <= 0:
            raise ValueError(
                f"num_hidden_layers must be positive, got {self.num_hidden_layers}"
            )
        if self.expand <= 0:
            raise ValueError(f"expand must be positive, got {self.expand}")
        if self.head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {self.head_dim}")
        if self.num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {self.num_heads}")
        if self.d_inner != self.num_heads * self.head_dim:
            raise ValueError(
                f"expand * hidden_size ({self.d_inner}) must equal "
                f"num_heads * head_dim ({self.num_heads * self.head_dim})"
            )
        if self.ngroups <= 0 or self.num_heads % self.ngroups != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by ngroups ({self.ngroups})"
            )
        if self.d_state <= 0:
            raise ValueError(f"d_state must be positive, got {self.d_state}")
        if self.d_conv <= 0:
            raise ValueError(f"d_conv must be positive, got {self.d_conv}")
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")
        if self.num_experts <= 0:
            raise ValueError(f"num_experts must be positive, got {self.num_experts}")
        if not (1 <= self.num_experts_per_token <= self.num_experts):
            raise ValueError(
                f"num_experts_per_token ({self.num_experts_per_token}) must be in [1, {self.num_experts}]"
            )
        if self.moe_intermediate_size <= 0:
            raise ValueError(
                f"moe_intermediate_size must be positive, got {self.moe_intermediate_size}"
            )
        if self.shared_expert_intermediate_size < 0:
            raise ValueError(
                "shared_expert_intermediate_size must be non-negative, got "
                f"{self.shared_expert_intermediate_size}"
            )
        if self.initializer_range is None:
            object.__setattr__(
                self,
                "initializer_range",
                default_initializer_range(self.hidden_size),
            )
        elif not math.isfinite(self.initializer_range) or self.initializer_range <= 0.0:
            raise ValueError(
                f"initializer_range must be positive and finite, got {self.initializer_range}"
            )
        if (
            not math.isfinite(self.conv_initializer_range)
            or self.conv_initializer_range <= 0.0
        ):
            raise ValueError(
                "conv_initializer_range must be positive and finite, got "
                f"{self.conv_initializer_range}"
            )

    @property
    def d_inner(self) -> int:
        return self.expand * self.hidden_size

    @property
    def conv_dim(self) -> int:
        return self.d_inner + 2 * self.ngroups * self.d_state

    @property
    def in_proj_dim(self) -> int:
        return 2 * self.d_inner + 2 * self.ngroups * self.d_state + self.num_heads


def medium_bimamba_moe_spec() -> BiMamba2MoeSpec:
    """Return the pinned Medium Bi-Mamba-2 MoE benchmark specification."""
    return BiMamba2MoeSpec()


def default_moe_intermediate_size(hidden_size: int) -> int:
    """Marin expert FFN width: ceil((d / 2) / 64) * 64."""
    return math.ceil((hidden_size / 2) / 64) * 64


def default_num_layers(hidden_size: int) -> int:
    """Marin layer depth rule: round(d / (64 + 4 * log2(d) - 9))."""
    if hidden_size <= 0:
        raise ValueError(f"hidden_size must be positive, got {hidden_size}")
    return round(hidden_size / (64.0 + 4.0 * math.log2(hidden_size) - 9.0))
