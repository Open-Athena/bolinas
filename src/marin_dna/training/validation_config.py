"""Pure-Python configuration and Phase 1 stratum weights for decontaminated validation."""

import math
from dataclasses import dataclass

PINNED_DECONTAM_VAL_PREFIX = (
    "s3://marin-us-east-02a/MarinDNA/data/validation/opengenome2-phase1-decontam-v1"
)

# Pinned PR #610 Phase 1 300B realized training token counts per stratum.
PHASE1_STRATA_TOKENS: dict[str, int] = {
    "gtdb_v220_imgpr": 53_720_689_585,
    "metagenomes": 71_627_535_260,
    "imgvr_untagged": 8_953_443_054,
    "mrna_splice_promoter": 26_860_327_276,
    "mrna": 26_860_328_601,
    "eukaryotic_genic_windows": 104_429_268_533,
    "organelle": 1_492_292_824,
    "ncrna": 5_968_971_761,
    "promoters": 59_690_118,
}

_PHASE1_TOTAL_TOKENS = sum(PHASE1_STRATA_TOKENS.values())
PHASE1_STRATA_TOKEN_SHARES: dict[str, float] = {
    stratum: float(tokens) / float(_PHASE1_TOTAL_TOKENS)
    for stratum, tokens in PHASE1_STRATA_TOKENS.items()
}

DEFAULT_SOFTMASK_REPEAT_WEIGHT = 0.1
HOMOLOGY_TIERS: tuple[str, ...] = ("novel", "homologous")


@dataclass(frozen=True)
class ValidationConfig:
    """Configuration for deterministic fixed-mask MLM validation on decontaminated Phase 1."""

    data_prefix: str = PINNED_DECONTAM_VAL_PREFIX
    eval_seed: int = 2026
    mask_prob: float = 0.15
    repeat_weight: float = DEFAULT_SOFTMASK_REPEAT_WEIGHT
    eval_every: int = 0
    eval_final: bool = False
    eval_merged_windows: bool = True
    max_windows_per_stratum: int | None = None
    batch_size: int = 8
    require_all_phase1_strata: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.data_prefix, str) or not self.data_prefix.strip():
            raise ValueError(
                "ValidationConfig.data_prefix must be a non-empty path or s3:// URI"
            )
        if not (0.0 < self.mask_prob <= 1.0):
            raise ValueError(f"mask_prob must be in (0, 1], got {self.mask_prob}")
        if not math.isfinite(self.repeat_weight) or self.repeat_weight < 0.0:
            raise ValueError(
                f"repeat_weight must be finite and >= 0.0, got {self.repeat_weight}"
            )
        if self.eval_every < 0:
            raise ValueError(f"eval_every must be >= 0, got {self.eval_every}")
        if (
            self.max_windows_per_stratum is not None
            and self.max_windows_per_stratum < 1
        ):
            raise ValueError(
                "max_windows_per_stratum must be >= 1 when set, "
                f"got {self.max_windows_per_stratum}"
            )
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
