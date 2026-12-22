"""ScalingHeuristic v0: deterministic target FLOPs -> ModelSpec + TrainConfig."""

import math
from dataclasses import dataclass

from marin_dna.models.bimamba_moe.flops import FlopBreakdown, compute_flops
from marin_dna.models.bimamba_moe.spec import (
    BiMamba2MoeSpec,
    default_moe_intermediate_size,
    default_num_layers,
)
from marin_dna.models.bimamba_moe.tokenization import VOCAB_SIZE

DEFAULT_SEQ_LEN = 8192
DEFAULT_MIN_BATCH_SIZE = 32
DEFAULT_TARGET_STEPS = 2**14
DEFAULT_CHINCHILLA_TOKENS_PER_DENSE_PARAM = 20.0


def _round_to_power_of_two(x: float) -> int:
    if x <= 1.0:
        return 1
    return 2 ** math.ceil(math.log2(x))


@dataclass(frozen=True)
class ScaledTrainConfig:
    """Training hyperparameters derived by ScalingHeuristic v0 (Marin May-Recipe)."""

    target_flops: float
    tokens: float
    seq_len: int
    batch_size: int
    tokens_per_batch: int
    num_steps: int
    adam_lr: float
    muonh_lr: float
    beta1: float
    beta2: float
    epsilon: float
    warmup_fraction: float
    min_lr_ratio: float
    lr_schedule: str


@dataclass(frozen=True)
class ScalingRecommendation:
    """Complete deterministic output of ScalingHeuristic v0."""

    model_spec: BiMamba2MoeSpec
    flop_breakdown: FlopBreakdown
    train_config: ScaledTrainConfig


@dataclass(frozen=True)
class ScalingHeuristic:
    """Deterministic target FLOPs -> Bi-Mamba-2 MoE model and optimizer schedule (v0).

    Follows Marin defaults:
    - Architecture: E=256, k=4, d_ff=ceil((d/2)/128)*128, d_shared=d,
      L=round(d / (64 + 4*log2(d) - 9)), head_dim=64, expand=2, d_state=128,
      ngroups=1, d_conv=4, chunk_size=128, vocab_size=64.
    - Schedule/LR (Marin May-Recipe):
      tokens = C / F_train
      batch_size = max(min_batch_size, pow2_ceil(tokens / (target_steps * seq_len)))
      adam_lr = min(max_lr, lr_coeff * tokens^lr_tokens_exp * d^lr_dim_exp * sqrt(tpb))
      muonh_lr = min(max_lr, muonh_ratio * adam_lr)
      beta2 = clip(beta2_base^(tpb / beta2_ref_tpb), min_beta2, max_beta2)
      epsilon = epsilon_coeff * sqrt(tokens / tpb)
    """

    num_experts: int = 256
    num_experts_per_token: int = 4
    head_dim: int = 64
    expand: int = 2
    d_state: int = 128
    ngroups: int = 1
    d_conv: int = 4
    chunk_size: int = 128
    vocab_size: int = VOCAB_SIZE

    lr_coeff: float = 0.06602
    lr_tokens_exp: float = -0.395
    lr_dim_exp: float = -0.150
    muonh_ratio: float = 13.0 / 3.0
    epsilon_coeff: float = 9.676e-18
    beta1: float = 0.9062
    beta2_base: float = 0.999
    beta2_reference_tpb: int = 131_072
    min_beta2: float = 0.95
    max_beta2: float = 0.9999
    max_learning_rate: float = 0.05
    warmup_fraction: float = 0.01
    min_lr_ratio: float = 0.05
    lr_schedule: str = "linear"

    target_steps: int = DEFAULT_TARGET_STEPS
    min_batch_size: int = DEFAULT_MIN_BATCH_SIZE

    def build_model_spec(self, hidden_size: int) -> BiMamba2MoeSpec:
        """Construct the deterministic BiMamba2MoeSpec for a given hidden dimension."""
        d_inner = self.expand * hidden_size
        if d_inner % self.head_dim != 0:
            raise ValueError(
                f"expand * hidden_size ({d_inner}) must be divisible by head_dim ({self.head_dim})"
            )
        num_heads = d_inner // self.head_dim
        return BiMamba2MoeSpec(
            vocab_size=self.vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=default_num_layers(hidden_size),
            num_heads=num_heads,
            head_dim=self.head_dim,
            expand=self.expand,
            d_state=self.d_state,
            ngroups=self.ngroups,
            d_conv=self.d_conv,
            chunk_size=self.chunk_size,
            num_experts=self.num_experts,
            num_experts_per_token=self.num_experts_per_token,
            moe_intermediate_size=default_moe_intermediate_size(hidden_size),
            shared_expert_intermediate_size=hidden_size,
        )

    def select_hidden_size(
        self,
        target_flops: float,
        *,
        candidate_hidden_sizes: tuple[int, ...] = tuple(range(256, 4097, 128)),
        tokens_per_dense_param: float = DEFAULT_CHINCHILLA_TOKENS_PER_DENSE_PARAM,
    ) -> int:
        """Select the hidden size closest to compute-optimal tokens/dense_equiv ratio."""
        if target_flops <= 0:
            raise ValueError(f"target_flops must be positive, got {target_flops}")

        best_d = candidate_hidden_sizes[0]
        best_err = float("inf")
        for d in candidate_hidden_sizes:
            spec = self.build_model_spec(d)
            flops = compute_flops(spec)
            optimal_budget = (
                flops.train_flops_per_token
                * tokens_per_dense_param
                * flops.census.dense_equiv_params
            )
            err = abs(math.log(target_flops / optimal_budget))
            if err < best_err:
                best_err = err
                best_d = d
        return best_d

    def recommend(
        self,
        target_flops: float,
        *,
        hidden_size: int | None = None,
        seq_len: int = DEFAULT_SEQ_LEN,
    ) -> ScalingRecommendation:
        """Map a target FLOP budget to exact ModelSpec + ScaledTrainConfig."""
        if target_flops <= 0:
            raise ValueError(f"target_flops must be positive, got {target_flops}")
        if seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}")

        d = (
            self.select_hidden_size(target_flops)
            if hidden_size is None
            else hidden_size
        )
        model_spec = self.build_model_spec(d)
        flop_breakdown = compute_flops(model_spec)

        tokens = target_flops / flop_breakdown.train_flops_per_token
        batch_exact = tokens / (self.target_steps * seq_len)
        batch_size = max(self.min_batch_size, _round_to_power_of_two(batch_exact))
        tokens_per_batch = batch_size * seq_len
        num_steps = max(1, round(tokens / tokens_per_batch))

        adam_lr = min(
            self.max_learning_rate,
            self.lr_coeff
            * (tokens**self.lr_tokens_exp)
            * (d**self.lr_dim_exp)
            * math.sqrt(tokens_per_batch),
        )
        muonh_lr = min(self.max_learning_rate, self.muonh_ratio * adam_lr)
        beta2 = max(
            self.min_beta2,
            min(
                self.max_beta2,
                self.beta2_base ** (tokens_per_batch / self.beta2_reference_tpb),
            ),
        )
        epsilon = self.epsilon_coeff * math.sqrt(tokens / tokens_per_batch)

        train_config = ScaledTrainConfig(
            target_flops=target_flops,
            tokens=tokens,
            seq_len=seq_len,
            batch_size=batch_size,
            tokens_per_batch=tokens_per_batch,
            num_steps=num_steps,
            adam_lr=adam_lr,
            muonh_lr=muonh_lr,
            beta1=self.beta1,
            beta2=beta2,
            epsilon=epsilon,
            warmup_fraction=self.warmup_fraction,
            min_lr_ratio=self.min_lr_ratio,
            lr_schedule=self.lr_schedule,
        )
        return ScalingRecommendation(
            model_spec=model_spec,
            flop_breakdown=flop_breakdown,
            train_config=train_config,
        )
