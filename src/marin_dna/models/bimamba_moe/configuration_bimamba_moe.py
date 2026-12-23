"""Hugging Face PretrainedConfig for Bi-Mamba-2 MoE (strictly architectural)."""

from transformers import PretrainedConfig

from marin_dna.models.bimamba_moe.spec import (
    DEFAULT_CONV_INITIALIZER_RANGE,
    BiMamba2MoeSpec,
    default_initializer_range,
)
from marin_dna.models.bimamba_moe.tokenization import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    MASK_TOKEN_ID,
    PAD_TOKEN_ID,
    VOCAB_SIZE,
)


class BiMamba2MoeConfig(PretrainedConfig):
    """Strictly architectural Hugging Face configuration for Bi-Mamba-2 MoE."""

    model_type = "bimamba2_moe"

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        hidden_size: int = 1024,
        num_hidden_layers: int = 11,
        num_heads: int = 32,
        head_dim: int = 64,
        expand: int = 2,
        d_state: int = 128,
        ngroups: int = 1,
        d_conv: int = 4,
        chunk_size: int = 128,
        num_experts: int = 256,
        num_experts_per_token: int = 4,
        moe_intermediate_size: int = 512,
        shared_expert_intermediate_size: int = 1024,
        rms_norm_eps: float = 1e-5,
        conv_bias: bool = True,
        norm_before_gate: bool = False,
        initializer_range: float | None = None,
        conv_initializer_range: float = DEFAULT_CONV_INITIALIZER_RANGE,
        routing_renorm_sum: float = 2.5,
        pad_token_id: int = PAD_TOKEN_ID,
        mask_token_id: int = MASK_TOKEN_ID,
        bos_token_id: int = BOS_TOKEN_ID,
        eos_token_id: int = EOS_TOKEN_ID,
        tie_word_embeddings: bool = False,
        **kwargs: object,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.expand = expand
        self.d_state = d_state
        self.ngroups = ngroups
        self.d_conv = d_conv
        self.chunk_size = chunk_size
        self.num_experts = num_experts
        self.num_experts_per_token = num_experts_per_token
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_expert_intermediate_size = shared_expert_intermediate_size
        self.rms_norm_eps = rms_norm_eps
        self.conv_bias = conv_bias
        self.norm_before_gate = norm_before_gate
        self.initializer_range = (
            default_initializer_range(hidden_size)
            if initializer_range is None
            else float(initializer_range)
        )
        self.conv_initializer_range = float(conv_initializer_range)
        self.routing_renorm_sum = routing_renorm_sum
        self.mask_token_id = mask_token_id

        # Validate architectural invariants via BiMamba2MoeSpec.
        self.to_spec()

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    def to_spec(self) -> BiMamba2MoeSpec:
        """Convert to the runtime-free architectural BiMamba2MoeSpec."""
        return BiMamba2MoeSpec(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            expand=self.expand,
            d_state=self.d_state,
            ngroups=self.ngroups,
            d_conv=self.d_conv,
            chunk_size=self.chunk_size,
            num_experts=self.num_experts,
            num_experts_per_token=self.num_experts_per_token,
            moe_intermediate_size=self.moe_intermediate_size,
            shared_expert_intermediate_size=self.shared_expert_intermediate_size,
            rms_norm_eps=self.rms_norm_eps,
            conv_bias=self.conv_bias,
            norm_before_gate=self.norm_before_gate,
            tie_word_embeddings=bool(getattr(self, "tie_word_embeddings", False)),
            initializer_range=self.initializer_range,
            conv_initializer_range=self.conv_initializer_range,
            routing_renorm_sum=self.routing_renorm_sum,
        )

    @classmethod
    def from_spec(cls, spec: BiMamba2MoeSpec) -> "BiMamba2MoeConfig":
        """Build a Hugging Face config from a BiMamba2MoeSpec."""
        return cls(
            vocab_size=spec.vocab_size,
            hidden_size=spec.hidden_size,
            num_hidden_layers=spec.num_hidden_layers,
            num_heads=spec.num_heads,
            head_dim=spec.head_dim,
            expand=spec.expand,
            d_state=spec.d_state,
            ngroups=spec.ngroups,
            d_conv=spec.d_conv,
            chunk_size=spec.chunk_size,
            num_experts=spec.num_experts,
            num_experts_per_token=spec.num_experts_per_token,
            moe_intermediate_size=spec.moe_intermediate_size,
            shared_expert_intermediate_size=spec.shared_expert_intermediate_size,
            rms_norm_eps=spec.rms_norm_eps,
            conv_bias=spec.conv_bias,
            norm_before_gate=spec.norm_before_gate,
            initializer_range=spec.initializer_range,
            conv_initializer_range=spec.conv_initializer_range,
            routing_renorm_sum=spec.routing_renorm_sum,
            tie_word_embeddings=spec.tie_word_embeddings,
        )
