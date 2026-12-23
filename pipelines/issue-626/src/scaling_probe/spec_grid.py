"""Deterministic experiment grid, prior centers, and WSM/WSD schedules for Issue #626."""

import itertools
import math
from dataclasses import dataclass

from marin_dna.models.bimamba_moe.flops import FlopBreakdown, compute_flops
from marin_dna.models.bimamba_moe.scaling import ScalingHeuristic
from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
from marin_dna.training.lr_schedule import (
    DecayCurve,
    LrScheduleConfig,
    LrScheduleKind,
    MergeCurve,
    MergeWindowConfig,
)
from marin_dna.training.optimizer_config import HyperballOptimizerConfig, OptimizerKind

PINNED_SEQ_LEN = 8192
PINNED_GLOBAL_BATCH_SIZE = 32
PINNED_TOKENS_PER_STEP = PINNED_GLOBAL_BATCH_SIZE * PINNED_SEQ_LEN  # 262,144
PINNED_REPEAT_WEIGHT = 0.1
PINNED_WARMUP_FRACTION = 0.01
PINNED_WSD_BRANCH_FRACTION = 0.80
PINNED_WSD_MIN_LR_RATIO = 0.05
PINNED_SEED = 42
PINNED_EVAL_SEED = 2026
PINNED_EPSILON = 1e-8
PINNED_MOMENTUM = 0.95
PINNED_MAX_GRAD_NORM = 1.0
PINNED_BETA1 = 0.9062
PINNED_ADAM_TO_MUONH_RATIO = 3.0 / 13.0

# Pinned Spec token horizons and first-milestone FLOPs floors per width so
# milestones span 3.0e16 to 4.10e18 FLOPs with full cross-width overlap.
WIDTH_HORIZON_TOKENS: dict[int, float] = {
    256: 4.5e9,
    384: 4.5e9,
    512: 3.6e9,
    640: 5.0e9,
    768: 6.0e9,
}

WIDTH_FIRST_MILESTONE_FLOPS: dict[int, float] = {
    256: 3.0e16,
    384: 6.0e16,
    512: 1.2e17,
    640: 2.5e17,
    768: 5.0e17,
}

DEFAULT_LR_MULTIPLIERS: tuple[float, ...] = (0.3, 1.0, 3.0)
ALL_WSM_VARIANTS: tuple[tuple[str, MergeCurve, bool], ...] = (
    ("mean_noreproj", MergeCurve.MEAN, False),
    ("mean_reproj", MergeCurve.MEAN, True),
    ("1sqrt_noreproj", MergeCurve.ONE_MINUS_SQRT, False),
    ("1sqrt_reproj", MergeCurve.ONE_MINUS_SQRT, True),
)
LIGHT_WSM_VARIANTS: tuple[tuple[str, MergeCurve, bool], ...] = (
    ("mean_noreproj", MergeCurve.MEAN, False),
    ("1sqrt_noreproj", MergeCurve.ONE_MINUS_SQRT, False),
)


@dataclass(frozen=True)
class MilestonePlan:
    """One log-spaced evaluation milestone along a probe run."""

    index: int  # 1..5
    step: int
    tokens: int
    flops: float
    window_steps: int
    snapshot_every: int
    full_four_variants: bool


@dataclass(frozen=True)
class WidthPlan:
    """Fixed architecture, token horizon, prior LR, and milestones for one width."""

    hidden_size: int
    model_spec: BiMamba2MoeSpec
    flop_breakdown: FlopBreakdown
    total_steps: int
    branch_step: int
    warmup_steps: int
    total_tokens: int
    total_flops: float
    prior_muonh_lr: float
    beta2: float
    milestones: tuple[MilestonePlan, ...]


@dataclass(frozen=True)
class ProbeRunSpec:
    """Complete deterministic specification for one (width, lr_mult) paired WSM+WSD run."""

    run_key: str
    width_plan: WidthPlan
    lr_multiplier: float
    muonh_lr: float
    adam_lr: float
    optimizer: HyperballOptimizerConfig
    wsm_schedule: LrScheduleConfig
    wsd_schedule: LrScheduleConfig
    phase1_merge_windows: tuple[MergeWindowConfig, ...]
    phase2_merge_windows: tuple[MergeWindowConfig, ...]


def format_lr_mult_tag(lr_mult: float) -> str:
    """Format an LR multiplier into a URL/W&B-safe tag like '0p3x', '1p0x', '3p0x'."""
    formatted = f"{lr_mult:.3f}".rstrip("0")
    if formatted.endswith("."):
        formatted += "0"
    return formatted.replace(".", "p") + "x"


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


def compute_prior_muonh_lr(
    hidden_size: int,
    total_tokens: int,
    *,
    tokens_per_batch: int = PINNED_TOKENS_PER_STEP,
) -> float:
    """Compute ScalingHeuristic v0 MuonH prior center at fixed global batch size."""
    h = ScalingHeuristic()
    adam_lr = min(
        h.max_learning_rate,
        h.lr_coeff
        * (float(total_tokens) ** h.lr_tokens_exp)
        * (float(hidden_size) ** h.lr_dim_exp)
        * math.sqrt(float(tokens_per_batch)),
    )
    return min(h.max_learning_rate, h.muonh_ratio * adam_lr)


def build_width_plan(
    hidden_size: int,
    *,
    total_steps_override: int | None = None,
    num_milestones: int = 5,
    snapshots_per_window: int = 20,
    tokens_per_step: int = PINNED_TOKENS_PER_STEP,
) -> WidthPlan:
    """Build exact model spec, compute horizon, prior center, and 5 log-spaced milestones."""
    if hidden_size not in WIDTH_HORIZON_TOKENS:
        raise ValueError(
            f"Unsupported hidden_size {hidden_size}; expected one of {sorted(WIDTH_HORIZON_TOKENS)}"
        )
    if num_milestones < 2:
        raise ValueError(f"num_milestones must be >= 2, got {num_milestones}")

    h = ScalingHeuristic()
    spec = h.build_model_spec(hidden_size)
    flops = compute_flops(spec)

    if total_steps_override is not None:
        total_steps = int(total_steps_override)
        if total_steps < 10:
            raise ValueError(f"total_steps_override must be >= 10, got {total_steps}")
    else:
        total_steps = max(1, round(WIDTH_HORIZON_TOKENS[hidden_size] / tokens_per_step))

    total_tokens = total_steps * tokens_per_step
    total_flops = float(total_tokens) * float(flops.train_flops_per_token)
    branch_step = round(PINNED_WSD_BRANCH_FRACTION * total_steps)
    warmup_steps = max(1, round(PINNED_WARMUP_FRACTION * total_steps))

    if total_steps_override is not None:
        first_step = max(warmup_steps + 2, round(0.18 * total_steps))
    else:
        first_flops = WIDTH_FIRST_MILESTONE_FLOPS[hidden_size]
        first_step = max(
            warmup_steps + 2,
            round(first_flops / (float(tokens_per_step) * float(flops.train_flops_per_token))),
        )

    log_start = math.log(float(first_step))
    log_end = math.log(float(total_steps))
    raw_steps: list[int] = []
    for i in range(num_milestones):
        if i == num_milestones - 1:
            step = total_steps
        else:
            frac = float(i) / float(num_milestones - 1)
            step = round(math.exp(log_start + frac * (log_end - log_start)))
            # Keep every pre-final milestone strictly before the 0.8T branch point.
            step = min(step, branch_step - 1)
        if raw_steps and step <= raw_steps[-1]:
            step = raw_steps[-1] + 1
        raw_steps.append(step)

    if raw_steps[-2] >= branch_step:
        raise ValueError(
            f"Pre-final milestone {raw_steps[-2]} must be < branch_step {branch_step}"
        )

    mid_full_index = max(2, (num_milestones + 1) // 2)  # m3 for 5 milestones
    milestones: list[MilestonePlan] = []
    for idx, step in enumerate(raw_steps, start=1):
        if idx == num_milestones:
            win_steps = total_steps - branch_step
        else:
            win_steps = max(1, round(0.20 * step))
        snap_every = max(1, win_steps // snapshots_per_window)
        toks = step * tokens_per_step
        milestones.append(
            MilestonePlan(
                index=idx,
                step=step,
                tokens=toks,
                flops=float(toks) * float(flops.train_flops_per_token),
                window_steps=win_steps,
                snapshot_every=snap_every,
                full_four_variants=(idx == mid_full_index or idx == num_milestones),
            )
        )

    # Verify non-overlapping 20% windows across consecutive milestones.
    for prev, nxt in itertools.pairwise(milestones):
        nxt_start = nxt.step - nxt.window_steps + 1
        if nxt_start <= prev.step:
            raise ValueError(
                f"Overlapping WSM merge windows at d={hidden_size}: "
                f"m{prev.index} ends at {prev.step}, m{nxt.index} starts at {nxt_start}"
            )

    prior_lr = compute_prior_muonh_lr(
        hidden_size,
        # Anchor prior to the canonical Spec horizon even during short smoke overrides.
        round(WIDTH_HORIZON_TOKENS[hidden_size] / tokens_per_step) * tokens_per_step,
        tokens_per_batch=tokens_per_step,
    )
    return WidthPlan(
        hidden_size=hidden_size,
        model_spec=spec,
        flop_breakdown=flops,
        total_steps=total_steps,
        branch_step=branch_step,
        warmup_steps=warmup_steps,
        total_tokens=total_tokens,
        total_flops=total_flops,
        prior_muonh_lr=prior_lr,
        beta2=compute_beta2(tokens_per_step),
        milestones=tuple(milestones),
    )


def build_probe_run_spec(
    hidden_size: int,
    lr_multiplier: float,
    *,
    total_steps_override: int | None = None,
    num_milestones: int = 5,
    snapshots_per_window: int = 20,
    tokens_per_step: int = PINNED_TOKENS_PER_STEP,
) -> ProbeRunSpec:
    """Build exact Phase 1/2 WSM + Phase 3 WSD run specification for one (d, lr_mult)."""
    if not math.isfinite(lr_multiplier) or lr_multiplier <= 0.0:
        raise ValueError(f"lr_multiplier must be positive and finite, got {lr_multiplier}")

    wp = build_width_plan(
        hidden_size,
        total_steps_override=total_steps_override,
        num_milestones=num_milestones,
        snapshots_per_window=snapshots_per_window,
        tokens_per_step=tokens_per_step,
    )
    muonh_lr = wp.prior_muonh_lr * lr_multiplier
    adam_lr = PINNED_ADAM_TO_MUONH_RATIO * muonh_lr
    run_key = f"d{hidden_size}_lr{format_lr_mult_tag(lr_multiplier)}"

    optimizer = HyperballOptimizerConfig(
        kind=OptimizerKind.MUONH,
        learning_rate=muonh_lr,
        adam_lr=adam_lr,
        beta1=PINNED_BETA1,
        beta2=wp.beta2,
        epsilon=PINNED_EPSILON,
        momentum=PINNED_MOMENTUM,
        nesterov=True,
        ns_steps=5,
        muon_epsilon=PINNED_EPSILON,
        max_grad_norm=PINNED_MAX_GRAD_NORM,
    )
    wsm_schedule = LrScheduleConfig(
        kind=LrScheduleKind.WSM,
        warmup_steps=wp.warmup_steps,
    )
    wsd_schedule = LrScheduleConfig(
        kind=LrScheduleKind.WSD,
        warmup_steps=wp.warmup_steps,
        decay_steps=wp.total_steps - wp.branch_step,
        decay_curve=DecayCurve.ONE_MINUS_SQRT,
        min_lr_ratio=PINNED_WSD_MIN_LR_RATIO,
    )

    phase1_windows: list[MergeWindowConfig] = []
    phase2_windows: list[MergeWindowConfig] = []
    for ms in wp.milestones:
        variants = ALL_WSM_VARIANTS if ms.full_four_variants else LIGHT_WSM_VARIANTS
        if ms.step < wp.branch_step:
            # 1-step window captures exact live weights at log-spaced pre-branch milestones.
            phase1_windows.append(
                MergeWindowConfig(
                    name=f"m{ms.index}_live",
                    window_steps=1,
                    snapshot_every=1,
                    curve=MergeCurve.MEAN,
                    target_step=ms.step,
                    reproject_hyperball=False,
                )
            )
            for tag, curve, reproj in variants:
                phase1_windows.append(
                    MergeWindowConfig(
                        name=f"m{ms.index}_{tag}",
                        window_steps=ms.window_steps,
                        snapshot_every=ms.snapshot_every,
                        curve=curve,
                        target_step=ms.step,
                        reproject_hyperball=reproj,
                    )
                )
        else:
            # Final milestone m5 runs in Phase 2 (0.8T -> T); live eval uses eval_final=True.
            for tag, curve, reproj in ALL_WSM_VARIANTS:
                phase2_windows.append(
                    MergeWindowConfig(
                        name=f"m{ms.index}_{tag}",
                        window_steps=ms.window_steps,
                        snapshot_every=ms.snapshot_every,
                        curve=curve,
                        target_step=ms.step,
                        reproject_hyperball=reproj,
                    )
                )

    return ProbeRunSpec(
        run_key=run_key,
        width_plan=wp,
        lr_multiplier=lr_multiplier,
        muonh_lr=muonh_lr,
        adam_lr=adam_lr,
        optimizer=optimizer,
        wsm_schedule=wsm_schedule,
        wsd_schedule=wsd_schedule,
        phase1_merge_windows=tuple(phase1_windows),
        phase2_merge_windows=tuple(phase2_windows),
    )


def build_default_sweep_grid() -> list[ProbeRunSpec]:
    """Return the pinned 15-run sweep grid (5 widths x 3 LRs)."""
    runs: list[ProbeRunSpec] = []
    for d in sorted(WIDTH_HORIZON_TOKENS):
        for mult in DEFAULT_LR_MULTIPLIERS:
            runs.append(build_probe_run_spec(d, mult))
    return runs
