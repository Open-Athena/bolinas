"""7D search space transforms and Stage 1/2/3 trial specifications for Issue #628."""

from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from marin_dna.models.bimamba_moe.flops import compute_flops
from marin_dna.models.bimamba_moe.spec import (
    DEFAULT_CONV_INITIALIZER_RANGE,
    BiMamba2MoeSpec,
    default_initializer_range,
    default_moe_intermediate_size,
    default_num_layers,
)
from marin_dna.training.lr_schedule import (
    DecayCurve,
    LrScheduleConfig,
    LrScheduleKind,
    MergeCurve,
    MergeWindowConfig,
)
from marin_dna.training.optimizer_config import HyperballOptimizerConfig, OptimizerKind

PINNED_DATA_PREFIX = (
    "s3://marin-us-east-02a/MarinDNA/data/opengenome2/phase1-300b-8k-v1"
)
PINNED_VAL_PREFIX = (
    "s3://marin-us-east-02a/MarinDNA/data/validation/opengenome2-phase1-decontam-v1"
)
PINNED_S3_SCRATCH_ROOT = "s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp628"
PINNED_WANDB_ENTITY = "eric-czech"
PINNED_WANDB_PROJECT = "marin-dna-2"

PINNED_D_REF = 384
PINNED_SEQ_LEN = 8192
PINNED_GBS_REF = 32
PINNED_TPB_REF = PINNED_GBS_REF * PINNED_SEQ_LEN  # 262,144
PINNED_D_MAX_TOKENS = 3_500_000_000
PINNED_STAGE1_STEPS = round(PINNED_D_MAX_TOKENS / PINNED_TPB_REF)  # 13,351
PINNED_WARMUP_FRACTION = 0.01
PINNED_REPEAT_WEIGHT = 0.1
PINNED_SEED = 42
PINNED_EVAL_SEED = 2026
PINNED_MAX_GRAD_NORM = 1.0
PINNED_MIN_BETA2 = 0.80
PINNED_MAX_BETA2 = 0.9999
PINNED_WSD_MIN_LR_RATIO = 0.05
PINNED_VAL_BATCH_SIZE = 32
PINNED_NODE_RG_CACHE_DIR = "/tmp/mdna_exp628_rg_cache"
PINNED_NODE_VAL_CACHE_DIR = "/tmp/marin_dna_val_cache"

STAGE1_HORIZONS_TOKENS: tuple[tuple[str, int], ...] = (
    ("1p2b", 1_200_000_000),
    ("1p8b", 1_800_000_000),
    ("2p7b", 2_700_000_000),
    ("3p5b", 3_500_000_000),
)

STAGE2_HORIZONS_TOKENS: tuple[tuple[str, int], ...] = (
    ("2p7b", 2_700_000_000),
    ("4p2b", 4_200_000_000),
    ("6p5b", 6_500_000_000),
    ("9p8b", 9_800_000_000),
    ("14p0b", 14_000_000_000),
)


@dataclass(frozen=True)
class SearchDim:
    """One bounded dimension of the Stage 1 7D search box."""

    name: str
    low: float
    high: float
    transform: str  # "log" or "log1m"

    def from_unit(self, u: float) -> float:
        u_c = min(1.0, max(0.0, float(u)))
        if self.transform == "log":
            return math.exp(
                math.log(self.low) + u_c * (math.log(self.high) - math.log(self.low))
            )
        if self.transform == "log1m":
            lo = math.log(1.0 - self.low)
            hi = math.log(1.0 - self.high)
            return 1.0 - math.exp(lo + u_c * (hi - lo))
        raise ValueError(f"Unsupported transform {self.transform!r}")

    def to_unit(self, value: float) -> float:
        val = float(value)
        if self.transform == "log":
            return (math.log(val) - math.log(self.low)) / (
                math.log(self.high) - math.log(self.low)
            )
        if self.transform == "log1m":
            lo = math.log(1.0 - self.low)
            hi = math.log(1.0 - self.high)
            return (math.log(1.0 - val) - lo) / (hi - lo)
        raise ValueError(f"Unsupported transform {self.transform!r}")


STAGE1_SEARCH_DIMS: tuple[SearchDim, ...] = (
    SearchDim("muonh_lr", 0.0005, 0.012, "log"),
    SearchDim("adam_to_muon_ratio", 0.03, 3.0, "log"),
    SearchDim("beta1", 0.80, 0.96, "log1m"),
    SearchDim("beta2", 0.90, 0.999, "log1m"),
    SearchDim("epsilon", 1e-12, 1e-6, "log"),
    SearchDim("muon_momentum", 0.85, 0.98, "log1m"),
    SearchDim("init_scale_mult", 0.25, 4.0, "log"),
)

SEARCH_DIM_NAMES: tuple[str, ...] = tuple(d.name for d in STAGE1_SEARCH_DIMS)
SEARCH_NDIM = len(STAGE1_SEARCH_DIMS)


@dataclass(frozen=True)
class Stage1Hyperparams:
    """Decoded Stage 1 7D hyperparameters."""

    muonh_lr: float
    adam_to_muon_ratio: float
    beta1: float
    beta2: float
    epsilon: float
    muon_momentum: float
    init_scale_mult: float

    @property
    def adam_lr(self) -> float:
        return self.adam_to_muon_ratio * self.muonh_lr


def unit_to_params(u: np.ndarray | list[float] | tuple[float, ...]) -> Stage1Hyperparams:
    """Map a 7D point in [0, 1]^7 to decoded Stage1Hyperparams."""
    if len(u) != SEARCH_NDIM:
        raise ValueError(f"Expected {SEARCH_NDIM}D vector, got len={len(u)}")
    vals = {
        dim.name: dim.from_unit(float(u[i]))
        for i, dim in enumerate(STAGE1_SEARCH_DIMS)
    }
    return Stage1Hyperparams(**vals)


def params_to_unit(params: Stage1Hyperparams) -> np.ndarray:
    """Map Stage1Hyperparams back to [0, 1]^7."""
    raw = asdict(params)
    return np.asarray(
        [dim.to_unit(float(raw[dim.name])) for dim in STAGE1_SEARCH_DIMS],
        dtype=np.float64,
    )


def build_model_spec_with_init_mult(
    hidden_size: int,
    *,
    init_scale_mult: float = 1.0,
) -> BiMamba2MoeSpec:
    """Construct canonical BiMamba2MoeSpec with width-scaled init * init_scale_mult."""
    if not math.isfinite(init_scale_mult) or init_scale_mult <= 0.0:
        raise ValueError(
            f"init_scale_mult must be positive and finite, got {init_scale_mult}"
        )
    expand = 2
    head_dim = 64
    d_inner = expand * hidden_size
    if d_inner % head_dim != 0:
        raise ValueError(f"2 * hidden_size ({d_inner}) must be divisible by {head_dim}")
    return BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=hidden_size,
        num_hidden_layers=default_num_layers(hidden_size),
        num_heads=d_inner // head_dim,
        head_dim=head_dim,
        expand=expand,
        d_state=128,
        ngroups=1,
        d_conv=4,
        chunk_size=128,
        num_experts=256,
        num_experts_per_token=4,
        moe_intermediate_size=default_moe_intermediate_size(hidden_size),
        shared_expert_intermediate_size=hidden_size,
        initializer_range=init_scale_mult * default_initializer_range(hidden_size),
        conv_initializer_range=DEFAULT_CONV_INITIALIZER_RANGE,
    )


def scale_beta2(
    beta2_ref: float,
    tokens_per_batch: int,
    *,
    tpb_ref: int = PINNED_TPB_REF,
    min_beta2: float = PINNED_MIN_BETA2,
    max_beta2: float = PINNED_MAX_BETA2,
) -> float:
    """Scale Adam beta2 across batch size with clip to [min_beta2, max_beta2]."""
    scaled = float(beta2_ref) ** (float(tokens_per_batch) / float(tpb_ref))
    return max(min_beta2, min(max_beta2, scaled))


def scale_epsilon(
    epsilon_ref: float,
    num_steps: int,
    *,
    steps_ref: int = PINNED_STAGE1_STEPS,
    hold_constant: bool = False,
) -> float:
    """Scale Adam epsilon by sqrt(S / S_ref), or hold constant when GP shows flat sensitivity."""
    if hold_constant:
        return float(epsilon_ref)
    return float(epsilon_ref) * math.sqrt(float(num_steps) / float(steps_ref))


@dataclass(frozen=True)
class MergeHorizonSpec:
    """Serializable specification for one WSM evaluation horizon."""

    name: str
    target_step: int
    window_steps: int
    snapshot_every: int
    tokens: int


def build_wsm_merge_horizons(
    horizons_tokens: tuple[tuple[str, int], ...],
    *,
    tokens_per_batch: int,
    total_steps_override: int | None = None,
    window_fraction: float = 0.20,
    snapshots_per_window: int = 20,
) -> tuple[int, tuple[MergeHorizonSpec, ...]]:
    """Build non-overlapping 20%-window WSM evaluation horizons and total step count."""
    if not horizons_tokens:
        raise ValueError("horizons_tokens must be non-empty")

    full_total_steps = max(1, round(horizons_tokens[-1][1] / tokens_per_batch))
    total_steps = (
        int(total_steps_override)
        if total_steps_override is not None
        else full_total_steps
    )
    if total_steps < 5:
        raise ValueError(f"total_steps must be >= 5, got {total_steps}")

    out: list[MergeHorizonSpec] = []
    if total_steps_override is not None:
        # Scale horizons proportionally for short smoke runs while preserving non-overlap.
        max_tok = float(horizons_tokens[-1][1])
        for idx, (name, tok) in enumerate(horizons_tokens):
            if idx == len(horizons_tokens) - 1:
                step = total_steps
            else:
                step = max(2, round(total_steps * (float(tok) / max_tok)))
            if out and step <= out[-1].target_step:
                step = out[-1].target_step + 1
            win_steps = max(1, round(window_fraction * step))
            if out:
                max_win = step - out[-1].target_step
                win_steps = max(1, min(win_steps, max_win))
            snap_every = max(1, win_steps // snapshots_per_window)
            out.append(
                MergeHorizonSpec(
                    name=name,
                    target_step=step,
                    window_steps=win_steps,
                    snapshot_every=snap_every,
                    tokens=step * tokens_per_batch,
                )
            )
    else:
        for name, tok in horizons_tokens:
            step = max(1, round(tok / tokens_per_batch))
            win_steps = max(1, round(window_fraction * step))
            snap_every = max(1, win_steps // snapshots_per_window)
            out.append(
                MergeHorizonSpec(
                    name=name,
                    target_step=step,
                    window_steps=win_steps,
                    snapshot_every=snap_every,
                    tokens=step * tokens_per_batch,
                )
            )

    for prev, nxt in itertools.pairwise(out):
        nxt_start = nxt.target_step - nxt.window_steps + 1
        if nxt_start <= prev.target_step:
            raise ValueError(
                f"Overlapping WSM merge windows: {prev.name} ends at {prev.target_step}, "
                f"{nxt.name} starts at {nxt_start}"
            )
    return total_steps, tuple(out)


def to_merge_window_configs(
    horizons: tuple[MergeHorizonSpec, ...],
) -> tuple[MergeWindowConfig, ...]:
    """Convert MergeHorizonSpec entries to trainer MergeWindowConfig (mean, noreproj)."""
    return tuple(
        MergeWindowConfig(
            name=h.name,
            window_steps=h.window_steps,
            snapshot_every=h.snapshot_every,
            curve=MergeCurve.MEAN,
            target_step=h.target_step,
            reproject_hyperball=False,
        )
        for h in horizons
    )


@dataclass(frozen=True)
class TrialSpec:
    """Complete JSON-serializable specification for one Stage 1/2/3 training trial."""

    trial_id: str
    stage: str  # "s1", "s2", "s3", "smoke"
    attempt: int
    hidden_size: int
    global_batch_size: int
    grad_accum_steps: int
    seq_len: int
    total_steps: int
    warmup_steps: int
    muonh_lr: float
    adam_to_muon_ratio: float
    beta1: float
    beta2: float
    epsilon: float
    muon_momentum: float
    init_scale_mult: float
    horizons: tuple[MergeHorizonSpec, ...]
    primary_horizon: str
    data_prefix: str = PINNED_DATA_PREFIX
    val_prefix: str = PINNED_VAL_PREFIX
    repeat_weight: float = PINNED_REPEAT_WEIGHT
    seed: int = PINNED_SEED
    eval_seed: int = PINNED_EVAL_SEED
    val_batch_size: int = PINNED_VAL_BATCH_SIZE
    max_val_windows_per_stratum: int | None = None
    data_cache_dir: str = PINNED_NODE_RG_CACHE_DIR
    data_cache_max_bytes: int = 24 * 1024 * 1024 * 1024
    activation_checkpointing: bool = False
    lr_schedule_kind: str = "wsm"  # "wsm" or "wsd"
    decay_steps: int | None = None
    decay_curve: str | None = None
    min_lr_ratio: float | None = None
    temporary_ckpt_root: str | None = None
    temporary_every: int = 0
    temporary_keep: int = 2
    init_from: str | None = None
    max_steps_this_invocation: int | None = None
    eval_final_live: bool = False
    unit_coords: tuple[float, ...] | None = None
    tags: dict[str, Any] | None = None

    @property
    def adam_lr(self) -> float:
        return self.adam_to_muon_ratio * self.muonh_lr

    @property
    def tokens_per_batch(self) -> int:
        return self.global_batch_size * self.seq_len

    @property
    def wandb_run_id(self) -> str:
        return f"mdna-exp628-{self.trial_id}-a{self.attempt}"

    def model_spec(self) -> BiMamba2MoeSpec:
        return build_model_spec_with_init_mult(
            self.hidden_size, init_scale_mult=self.init_scale_mult
        )

    def optimizer_config(self) -> HyperballOptimizerConfig:
        return HyperballOptimizerConfig(
            kind=OptimizerKind.MUONH,
            learning_rate=self.muonh_lr,
            adam_lr=self.adam_lr,
            beta1=self.beta1,
            beta2=self.beta2,
            epsilon=self.epsilon,
            momentum=self.muon_momentum,
            nesterov=True,
            ns_steps=5,
            muon_epsilon=1e-8,
            max_grad_norm=PINNED_MAX_GRAD_NORM,
        )

    def lr_schedule_config(self) -> LrScheduleConfig:
        if self.lr_schedule_kind == "wsm":
            return LrScheduleConfig(
                kind=LrScheduleKind.WSM,
                warmup_steps=self.warmup_steps,
            )
        if self.lr_schedule_kind == "wsd":
            assert self.decay_steps is not None
            curve = (
                DecayCurve(self.decay_curve)
                if self.decay_curve is not None
                else DecayCurve.ONE_MINUS_SQRT
            )
            return LrScheduleConfig(
                kind=LrScheduleKind.WSD,
                warmup_steps=self.warmup_steps,
                decay_steps=self.decay_steps,
                decay_curve=curve,
                min_lr_ratio=(
                    self.min_lr_ratio
                    if self.min_lr_ratio is not None
                    else PINNED_WSD_MIN_LR_RATIO
                ),
            )
        raise ValueError(f"Unsupported lr_schedule_kind {self.lr_schedule_kind!r}")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["horizons"] = [asdict(h) for h in self.horizons]
        if self.unit_coords is not None:
            d["unit_coords"] = list(self.unit_coords)
        return d

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TrialSpec:
        d = dict(payload)
        d["horizons"] = tuple(MergeHorizonSpec(**h) for h in d["horizons"])
        if d.get("unit_coords") is not None:
            d["unit_coords"] = tuple(float(x) for x in d["unit_coords"])
        return cls(**d)


def build_stage1_trial_spec(
    *,
    trial_id: str,
    unit_coords: np.ndarray | list[float] | tuple[float, ...],
    attempt: int = 1,
    grad_accum_steps: int = 4,
    total_steps_override: int | None = None,
    max_val_windows_per_stratum: int | None = None,
    val_batch_size: int = PINNED_VAL_BATCH_SIZE,
    stage: str = "s1",
    tags: dict[str, Any] | None = None,
) -> TrialSpec:
    """Build a Stage 1 single-H100 trial spec at d_ref=384, GBS=32, D_max=3.5B."""
    params = unit_to_params(unit_coords)
    total_steps, horizons = build_wsm_merge_horizons(
        STAGE1_HORIZONS_TOKENS,
        tokens_per_batch=PINNED_TPB_REF,
        total_steps_override=total_steps_override,
    )
    warmup_steps = max(1, round(PINNED_WARMUP_FRACTION * total_steps))
    return TrialSpec(
        trial_id=trial_id,
        stage=stage,
        attempt=attempt,
        hidden_size=PINNED_D_REF,
        global_batch_size=PINNED_GBS_REF,
        grad_accum_steps=grad_accum_steps,
        seq_len=PINNED_SEQ_LEN,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        muonh_lr=params.muonh_lr,
        adam_to_muon_ratio=params.adam_to_muon_ratio,
        beta1=params.beta1,
        beta2=params.beta2,
        epsilon=params.epsilon,
        muon_momentum=params.muon_momentum,
        init_scale_mult=params.init_scale_mult,
        horizons=horizons,
        primary_horizon=horizons[-1].name,
        val_batch_size=val_batch_size,
        max_val_windows_per_stratum=max_val_windows_per_stratum,
        data_cache_max_bytes=24 * 1024 * 1024 * 1024,
        unit_coords=tuple(float(x) for x in unit_coords),
        tags=tags,
    )


def build_stage2_trial_spec(
    *,
    trial_id: str,
    global_batch_size: int,
    muonh_lr: float,
    calibrated: Stage1Hyperparams,
    hold_epsilon_constant: bool,
    constant_epsilon: float = 1e-8,
    attempt: int = 1,
    grad_accum_steps: int = 4,
    temporary_ckpt_root: str | None = None,
    temporary_every: int = 2000,
    total_steps_override: int | None = None,
    tags: dict[str, Any] | None = None,
) -> TrialSpec:
    """Build a Stage 2 (GBS, LR) grid trial at d_ref=384 to 14B tokens."""
    tpb = global_batch_size * PINNED_SEQ_LEN
    total_steps, horizons = build_wsm_merge_horizons(
        STAGE2_HORIZONS_TOKENS,
        tokens_per_batch=tpb,
        total_steps_override=total_steps_override,
    )
    warmup_steps = max(1, round(PINNED_WARMUP_FRACTION * total_steps))
    beta2 = scale_beta2(calibrated.beta2, tpb)
    eps = (
        constant_epsilon
        if hold_epsilon_constant
        else scale_epsilon(calibrated.epsilon, total_steps, hold_constant=False)
    )
    return TrialSpec(
        trial_id=trial_id,
        stage="s2",
        attempt=attempt,
        hidden_size=PINNED_D_REF,
        global_batch_size=global_batch_size,
        grad_accum_steps=grad_accum_steps,
        seq_len=PINNED_SEQ_LEN,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        muonh_lr=muonh_lr,
        adam_to_muon_ratio=calibrated.adam_to_muon_ratio,
        beta1=calibrated.beta1,
        beta2=beta2,
        epsilon=eps,
        muon_momentum=calibrated.muon_momentum,
        init_scale_mult=calibrated.init_scale_mult,
        horizons=horizons,
        primary_horizon=horizons[-1].name,
        data_cache_max_bytes=48 * 1024 * 1024 * 1024,
        temporary_ckpt_root=temporary_ckpt_root,
        temporary_every=temporary_every if temporary_ckpt_root else 0,
        temporary_keep=2,
        tags=tags,
    )


def summarize_stage1_compute_budget() -> dict[str, Any]:
    """Return pinned Stage 1 model and compute budget metadata."""
    spec = build_model_spec_with_init_mult(PINNED_D_REF, init_scale_mult=1.0)
    flops = compute_flops(spec)
    total_tokens = PINNED_STAGE1_STEPS * PINNED_TPB_REF
    return {
        "d_ref": PINNED_D_REF,
        "num_layers": spec.num_hidden_layers,
        "active_params": flops.census.active_params,
        "total_params": flops.census.total_params,
        "train_flops_per_token": flops.train_flops_per_token,
        "gbs_ref": PINNED_GBS_REF,
        "tpb_ref": PINNED_TPB_REF,
        "stage1_steps": PINNED_STAGE1_STEPS,
        "stage1_tokens": total_tokens,
        "stage1_flops": float(total_tokens) * float(flops.train_flops_per_token),
    }
