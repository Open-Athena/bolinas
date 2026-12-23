"""Pinned setup, calibrated LRs, and frozen numerical thresholds for Issue #633."""

import math
from dataclasses import dataclass

from marin_dna.models.bimamba_moe.scaling import ScalingHeuristic
from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
from marin_dna.training.lr_schedule import LrScheduleConfig, LrScheduleKind
from marin_dna.training.optimizer_config import HyperballOptimizerConfig, OptimizerKind
from marin_dna.training.validation_config import (
    DEFAULT_SOFTMASK_REPEAT_WEIGHT,
    PHASE1_STRATA_TOKEN_SHARES,
    PINNED_DECONTAM_VAL_PREFIX,
)

# Pinned datasets
PINNED_TRAIN_PREFIX = "s3://marin-us-east-02a/MarinDNA/data/opengenome2/phase1-300b-8k-v1"
PINNED_VAL_PREFIX = PINNED_DECONTAM_VAL_PREFIX
DEFAULT_SCRATCH_ROOT = "s3://marin-us-east-08a/tmp/ttl=1d/mdna2-issue633"

# Pinned reference scales & training setup
REF_HIDDEN_SIZE = 384
LARGE_INIT_HIDDEN_SIZE = 1024
PINNED_SEQ_LEN = 8192
PINNED_GLOBAL_BATCH_SIZE = 32
PINNED_TOKENS_PER_STEP = PINNED_GLOBAL_BATCH_SIZE * PINNED_SEQ_LEN  # 262,144
PINNED_TOTAL_STEPS = 1000
PINNED_WARMUP_STEPS = 10  # 1% linear warmup
PINNED_MASK_PROB = 0.15
PINNED_RC_PROB = 0.50
PINNED_REPEAT_WEIGHT = DEFAULT_SOFTMASK_REPEAT_WEIGHT  # 0.1 (10:1)
PINNED_SEED = 42
PINNED_EVAL_SEED = 2026

# #626-calibrated d=384 LRs (d384_lr0p3x optimal bowl center)
CALIBRATED_MUONH_LR = 0.002768353735376423
ADAM_TO_MUONH_RATIO = 3.0 / 13.0
CALIBRATED_ADAM_LR = ADAM_TO_MUONH_RATIO * CALIBRATED_MUONH_LR  # 0.0006388508620099438
PINNED_BETA1 = 0.9062
PINNED_EPSILON = 1e-8
PINNED_MOMENTUM = 0.95
PINNED_MAX_GRAD_NORM = 1.0

# 1.1 Loss at initialization (frozen)
INIT_CE_MIN = 4.15
INIT_CE_MAX = 4.42
INIT_CE_WIDTH_DIFF_MAX = 0.10

# 1.2 Input-independent & i.i.d. noise floor (frozen)
NOISE_FLOOR_STEPS = 100
CONST_INPUT_MARGIN = 0.005
IID_MASK_CE_MIN = 1.381
IID_NONMASK_CE_MIN = 1.068
IID_ALL_CE_MIN = 1.319

# 1.3 Single-batch overfit (frozen)
OVERFIT_FULL_MASK_CE_MAX = 0.02
OVERFIT_FULL_MASK_ACC_MIN = 0.995
OVERFIT_FULL_MASK_MAX_STEPS = 300
OVERFIT_801010_CE_MAX = 0.05
OVERFIT_801010_ACC_MIN = 0.990
OVERFIT_801010_MAX_STEPS = 400

# 1.4 Backprop isolation & parameter liveness (frozen)
CROSS_EXAMPLE_GRAD_MAX = 0.0
LIVENESS_STEPS = 5

# 1.5 Pre-model batch audit (frozen)
AUDIT_NUM_BATCHES = 100
AUDIT_MASK_RATE_TARGET = 0.15
AUDIT_MASK_RATE_TOL = 0.005
AUDIT_ACTION_MASK_TARGET = 0.80
AUDIT_ACTION_RANDOM_TARGET = 0.10
AUDIT_ACTION_UNCHANGED_TARGET = 0.10
AUDIT_ACTION_TOL = 0.005
AUDIT_RC_TARGET = 0.50
AUDIT_RC_TOL = 0.05
AUDIT_STRATUM_SHARE_TOL = 0.02

# 2.1 Left-only vs. right-only directional probe (frozen)
DIR_PROBE_SEQ_LEN = 512
DIR_PROBE_SEPARATION = 32
DIR_PROBE_MAX_STEPS = 500
DIR_PROBE_ACC_MIN = 0.995
DIR_PROBE_CE_MAX = 0.02
DIR_PROBE_GRAD_RATIO_MIN = 0.5
DIR_PROBE_GRAD_RATIO_MAX = 2.0
DIR_PROBE_ABLATED_ACC_MIN = 0.20
DIR_PROBE_ABLATED_ACC_MAX = 0.30
DIR_PROBE_INTACT_ACC_MIN = 0.990

# 2.2 Inter-chunk state passing (frozen)
INTERCHUNK_SEPARATION = 192  # > chunk_size=128
INTERCHUNK_ACC_MIN = 0.990
INTERCHUNK_CE_MAX = 0.05

# 2.3 Real-DNA directional ablation (frozen)
REAL_ABLATION_DEGRADATION_MIN = 0.05
REAL_ABLATION_ASYMMETRY_MAX = 0.02

# 3.1 Real-step Quantile Balancing health (frozen)
QB_TAIL_STEPS = 100
QB_DEAD_EXPERTS_MAX = 0
QB_MAX_LOAD_RATIO_MAX = 2.0
QB_ENTROPY_NORM_MIN = 0.90
QB_BIAS_STD_MAX = 1.0
QB_HYPERBALL_DRIFT_MAX = 1e-4

# 3.2 Frozen-router control (frozen)
FROZEN_ROUTER_GAIN_MIN = 0.002

# 4.1 Dumb biological baselines (frozen)
KMER_BEAT_MARGIN_MIN = 0.02

# 4.2 Reverse-complement symmetry (frozen)
RC_SYM_AGG_DIFF_MAX = 0.005
RC_SYM_SLICE_DIFF_MAX = 0.01
RC_SYM_PROB_CORR_MIN = 0.90
# Phase 1 decontam-v1 uses stratum ID "mrna" (Spec prose refers to "eukaryotic_mrna").
RC_SHORT_PADDED_STRATA: tuple[str, ...] = ("promoters", "mrna")
RC_NEAR_FULL_MIN_BP = 7168

# 4.3 Softmask (10:1) mixed-case effect (frozen)
SOFTMASK_UPPER_CROSS_CE = 0.20
SOFTMASK_0P1_GAP_MIN = 0.25
SOFTMASK_1P0_GAP_ABS_MAX = 0.05
SOFTMASK_LOG_MATCH_TOL = 1e-4

# 4.4 <stitch>, <eos>, and N boundary sanity (frozen)
BOUNDARY_WINDOW_BP = 16
BOUNDARY_LOGIT_RATIO_MAX = 1.5
BOUNDARY_SPECIAL_PROB_MAX = 1e-3

# Expected lowercase repeat-masked status per Phase 1 stratum (from PR #610/#618)
STRATUM_EXPECTS_LOWERCASE: dict[str, bool] = {
    "gtdb_v220_imgpr": False,
    "metagenomes": False,
    "imgvr_untagged": False,
    "mrna_splice_promoter": False,
    "mrna": False,
    "eukaryotic_genic_windows": True,
    "organelle": False,
    "ncrna": False,
    "promoters": False,
}

PHASE1_WEIGHTS: dict[str, float] = dict(PHASE1_STRATA_TOKEN_SHARES)


def compute_beta2(tokens_per_batch: int = PINNED_TOKENS_PER_STEP) -> float:
    """Compute batch-size-scaled beta2 matching ScalingHeuristic v0."""
    h = ScalingHeuristic()
    return max(
        h.min_beta2,
        min(
            h.max_beta2,
            h.beta2_base ** (tokens_per_batch / h.beta2_reference_tpb),
        ),
    )


def build_model_spec(hidden_size: int = REF_HIDDEN_SIZE) -> BiMamba2MoeSpec:
    """Return canonical BiMamba2MoeSpec for the given hidden size."""
    return ScalingHeuristic().build_model_spec(hidden_size)


def build_muonh_config(
    *,
    muonh_lr: float = CALIBRATED_MUONH_LR,
    tokens_per_batch: int = PINNED_TOKENS_PER_STEP,
) -> HyperballOptimizerConfig:
    """Build calibrated MuonH optimizer config (router in plain Adam)."""
    return HyperballOptimizerConfig(
        kind=OptimizerKind.MUONH,
        learning_rate=muonh_lr,
        adam_lr=ADAM_TO_MUONH_RATIO * muonh_lr,
        beta1=PINNED_BETA1,
        beta2=compute_beta2(tokens_per_batch),
        epsilon=PINNED_EPSILON,
        momentum=PINNED_MOMENTUM,
        nesterov=True,
        ns_steps=5,
        muon_epsilon=PINNED_EPSILON,
        max_grad_norm=PINNED_MAX_GRAD_NORM,
    )


def build_adamh_config(
    *,
    adamh_lr: float = CALIBRATED_ADAM_LR,
    tokens_per_batch: int = PINNED_TOKENS_PER_STEP,
) -> HyperballOptimizerConfig:
    """Build matched AdamH optimizer config."""
    return HyperballOptimizerConfig(
        kind=OptimizerKind.ADAMH,
        learning_rate=adamh_lr,
        adam_lr=adamh_lr,
        beta1=PINNED_BETA1,
        beta2=compute_beta2(tokens_per_batch),
        epsilon=PINNED_EPSILON,
        max_grad_norm=PINNED_MAX_GRAD_NORM,
    )


def build_wsm_schedule(
    *, warmup_steps: int = PINNED_WARMUP_STEPS
) -> LrScheduleConfig:
    """Build WSM schedule with linear warmup."""
    return LrScheduleConfig(kind=LrScheduleKind.WSM, warmup_steps=warmup_steps)


def theoretical_step0_ce(vocab_size: int = 64, logit_var: float = 0.25) -> float:
    """Theoretical step-0 cross-entropy ln(V) + logit_var / 2."""
    return math.log(float(vocab_size)) + 0.5 * logit_var


@dataclass(frozen=True)
class CheckReceipt:
    """Canonical structured result for one sanity check."""

    check_id: str
    title: str
    passed: bool
    summary: str
    thresholds: dict[str, float | int | str | bool]
    metrics: dict[str, object]
