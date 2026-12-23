"""Bi-Mamba-2 MoE reference model, tokenization, FLOPs, and ScalingHeuristic."""

from marin_dna.models.bimamba_moe.flops import (
    H100_BF16_PEAK_FLOPS_PER_SEC as H100_BF16_PEAK_FLOPS_PER_SEC,
)
from marin_dna.models.bimamba_moe.flops import FlopBreakdown as FlopBreakdown
from marin_dna.models.bimamba_moe.flops import ParameterCensus as ParameterCensus
from marin_dna.models.bimamba_moe.flops import compute_flops as compute_flops
from marin_dna.models.bimamba_moe.flops import count_parameters as count_parameters
from marin_dna.models.bimamba_moe.scaling import ScaledTrainConfig as ScaledTrainConfig
from marin_dna.models.bimamba_moe.scaling import ScalingHeuristic as ScalingHeuristic
from marin_dna.models.bimamba_moe.scaling import (
    ScalingRecommendation as ScalingRecommendation,
)
from marin_dna.models.bimamba_moe.spec import (
    DEFAULT_CONV_INITIALIZER_RANGE as DEFAULT_CONV_INITIALIZER_RANGE,
)
from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec as BiMamba2MoeSpec
from marin_dna.models.bimamba_moe.spec import (
    default_initializer_range as default_initializer_range,
)
from marin_dna.models.bimamba_moe.spec import (
    default_moe_intermediate_size as default_moe_intermediate_size,
)
from marin_dna.models.bimamba_moe.spec import default_num_layers as default_num_layers
from marin_dna.models.bimamba_moe.spec import (
    medium_bimamba_moe_spec as medium_bimamba_moe_spec,
)
from marin_dna.models.bimamba_moe.tokenization import BASE_A_ID as BASE_A_ID
from marin_dna.models.bimamba_moe.tokenization import BASE_C_ID as BASE_C_ID
from marin_dna.models.bimamba_moe.tokenization import BASE_G_ID as BASE_G_ID
from marin_dna.models.bimamba_moe.tokenization import BASE_N_ID as BASE_N_ID
from marin_dna.models.bimamba_moe.tokenization import BASE_T_ID as BASE_T_ID
from marin_dna.models.bimamba_moe.tokenization import BOS_TOKEN_ID as BOS_TOKEN_ID
from marin_dna.models.bimamba_moe.tokenization import EOS_TOKEN_ID as EOS_TOKEN_ID
from marin_dna.models.bimamba_moe.tokenization import MASK_TOKEN_ID as MASK_TOKEN_ID
from marin_dna.models.bimamba_moe.tokenization import (
    MLM_IGNORE_INDEX as MLM_IGNORE_INDEX,
)
from marin_dna.models.bimamba_moe.tokenization import PAD_TOKEN_ID as PAD_TOKEN_ID
from marin_dna.models.bimamba_moe.tokenization import STITCH_TOKEN_ID as STITCH_TOKEN_ID
from marin_dna.models.bimamba_moe.tokenization import VOCAB_SIZE as VOCAB_SIZE
from marin_dna.models.bimamba_moe.tokenization import VOCAB_TOKENS as VOCAB_TOKENS
from marin_dna.models.bimamba_moe.tokenization import EncodedDna as EncodedDna
from marin_dna.models.bimamba_moe.tokenization import MlmMaskedBatch as MlmMaskedBatch
from marin_dna.models.bimamba_moe.tokenization import (
    apply_bert_mlm_mask as apply_bert_mlm_mask,
)
from marin_dna.models.bimamba_moe.tokenization import decode_dna_ids as decode_dna_ids
from marin_dna.models.bimamba_moe.tokenization import encode_dna as encode_dna
from marin_dna.models.bimamba_moe.tokenization import (
    reverse_complement_dna_for_vocab as reverse_complement_dna_for_vocab,
)
from marin_dna.models.bimamba_moe.tokenization import (
    reverse_complement_encoded as reverse_complement_encoded,
)

# Register HF AutoConfig / AutoModelForMaskedLM only when torch & transformers are installed.
try:
    from transformers import AutoConfig, AutoModelForMaskedLM

    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import (
        BiMamba2MoeConfig,
    )
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import (
        BiMamba2MoeForMaskedLM,
    )

    AutoConfig.register(BiMamba2MoeConfig.model_type, BiMamba2MoeConfig, exist_ok=True)
    AutoModelForMaskedLM.register(
        BiMamba2MoeConfig, BiMamba2MoeForMaskedLM, exist_ok=True
    )
except ImportError:
    pass
