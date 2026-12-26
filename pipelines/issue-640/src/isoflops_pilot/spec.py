"""Typed run specifications for Pilot IsoFLOPs sweep (Issue #640)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from marin_dna.models.bimamba_moe.flops import compute_flops
from marin_dna.models.bimamba_moe.scaling import DEFAULT_TARGET_STEPS, ScalingHeuristic
from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
from marin_dna.training.lr_schedule import (
    DecayCurve,
    LrScheduleConfig,
    LrScheduleKind,
    MergeCurve,
    MergeWindowConfig,
)
from marin_dna.training.optimizer_config import HyperballOptimizerConfig, OptimizerKind

PINNED_DATA_PREFIX = "s3://marin-us-east-02a/MarinDNA/data/opengenome2/phase1-300b-8k-v1"
PINNED_VAL_PREFIX = "s3://marin-us-east-02a/MarinDNA/data/validation/opengenome2-phase1-decontam-v1"
PINNED_NODE_RG_CACHE_DIR = "/tmp/mdna_exp640_rg_cache"
PINNED_SEQ_LEN = 8192
PINNED_REPEAT_WEIGHT = 0.1
PINNED_SEED = 42
PINNED_EVAL_SEED = 42
PINNED_WANDB_ENTITY = "eric-czech"
PINNED_WANDB_PROJECT = "marin-dna-2"
PINNED_WANDB_PREFIX = "mdna-exp640"


def max_safe_micro_batch(hidden_size: int) -> int:
    """Empirical 80GB H100 HBM-safe micro-batch ceiling without activation checkpointing."""
    if hidden_size <= 512:
        return 16
    if hidden_size <= 768:
        return 8
    if hidden_size <= 1152:
        return 4
    return 2


def choose_execution_policy(
    *,
    hidden_size: int,
    global_batch_size: int,
    nproc_per_node: int = 8,
    replicas: int = 1,
) -> tuple[int, int, bool]:
    """Return generalizable (ep, grad_accum_steps, activation_checkpointing) for H100 runs.

    Policy calibrated from Round 1A multi-scale profiling (zero optimization-math change):
    1. EP crossover: EP=1 for d <= 768 (<=1.89B total params), EP=min(8, nproc_per_node)
       for d >= 896 (>=3.21B total params).
    2. AC=False across d <= 1280, packing micro_batch_size up to the HBM-safe ceiling.
    """
    world_size = nproc_per_node * replicas
    if global_batch_size % world_size != 0:
        raise ValueError(
            f"global_batch_size ({global_batch_size}) must be divisible by world_size ({world_size})"
        )
    ep = 1 if hidden_size <= 768 else min(8, nproc_per_node)
    local_bs = global_batch_size // world_size
    mb_cap = max_safe_micro_batch(hidden_size)
    # Pick largest divisor of local_bs <= mb_cap
    mb = 1
    for cand in range(min(local_bs, mb_cap), 0, -1):
        if local_bs % cand == 0:
            mb = cand
            break
    grad_accum_steps = local_bs // mb
    return ep, grad_accum_steps, False


@dataclass(frozen=True)
class MergeHorizonSpec:
    """One WSM merge evaluation horizon."""

    name: str
    target_step: int
    window_steps: int
    snapshot_every: int
    tokens: int

    def to_merge_window_config(self) -> MergeWindowConfig:
        return MergeWindowConfig(
            name=self.name,
            curve=MergeCurve.MEAN,
            window_steps=self.window_steps,
            snapshot_every=self.snapshot_every,
            target_step=self.target_step,
            reproject_hyperball=False,
        )


@dataclass(frozen=True)
class IsoFlopRunSpec:
    """Complete self-contained specification for one IsoFLOPs training or profiling run."""

    run_id: str
    stage: str
    budget_flops: float
    hidden_size: int
    global_batch_size: int
    grad_accum_steps: int
    seq_len: int
    total_steps: int
    warmup_steps: int
    muonh_lr: float
    adam_lr: float
    beta1: float
    beta2: float
    epsilon: float
    muon_momentum: float
    init_scale_mult: float
    max_grad_norm: float = 1.0
    lr_schedule_kind: str = "wsm"
    decay_steps: int | None = None
    decay_curve: str | None = None
    min_lr_ratio: float | None = None
    horizons: tuple[MergeHorizonSpec, ...] = ()
    primary_horizon: str = "final"
    nproc_per_node: int = 8
    replicas: int = 1
    ep: int = 8
    activation_checkpointing: bool = False
    val_batch_size: int = 32
    max_val_windows_per_stratum: int | None = None
    eval_final_live: bool = False
    run_validation: bool = True
    collect_step_profile: bool = False
    max_steps_this_invocation: int | None = None
    temporary_ckpt_root: str | None = None
    temporary_every: int = 0
    temporary_keep: int = 2
    data_prefix: str = PINNED_DATA_PREFIX
    val_prefix: str = PINNED_VAL_PREFIX
    data_cache_dir: str = PINNED_NODE_RG_CACHE_DIR
    data_cache_max_bytes: int = 48 * 1024 * 1024 * 1024
    repeat_weight: float = PINNED_REPEAT_WEIGHT
    seed: int = PINNED_SEED
    eval_seed: int = PINNED_EVAL_SEED
    attempt: int = 1
    label: str = "pilot_wsm"
    tags: dict[str, Any] = field(default_factory=dict)

    @property
    def world_size(self) -> int:
        return self.nproc_per_node * self.replicas

    @property
    def wandb_run_id(self) -> str:
        suffix = f"-a{self.attempt}" if self.attempt > 1 else ""
        return f"{PINNED_WANDB_PREFIX}-{self.run_id}{suffix}"

    def model_spec(self) -> BiMamba2MoeSpec:
        h = ScalingHeuristic(init_scale_mult=self.init_scale_mult)
        return h.build_model_spec(self.hidden_size)

    def optimizer_config(self) -> HyperballOptimizerConfig:
        return HyperballOptimizerConfig(
            kind=OptimizerKind.MUONH,
            learning_rate=self.muonh_lr,
            adam_lr=self.adam_lr,
            beta1=self.beta1,
            beta2=self.beta2,
            epsilon=self.epsilon,
            momentum=self.muon_momentum,
            max_grad_norm=self.max_grad_norm,
        )

    def lr_schedule_config(self) -> LrScheduleConfig:
        if self.lr_schedule_kind == "wsm":
            return LrScheduleConfig(kind=LrScheduleKind.WSM, warmup_steps=self.warmup_steps)
        curve = DecayCurve(self.decay_curve) if self.decay_curve else DecayCurve.ONE_MINUS_SQRT
        return LrScheduleConfig(
            kind=LrScheduleKind.WSD,
            warmup_steps=self.warmup_steps,
            decay_steps=int(self.decay_steps or 1),
            decay_curve=curve,
            min_lr_ratio=float(self.min_lr_ratio if self.min_lr_ratio is not None else 0.05),
        )

    def realized_tokens(self) -> int:
        return self.total_steps * self.global_batch_size * self.seq_len

    def realized_flops(self) -> float:
        fb = compute_flops(self.model_spec())
        return float(fb.train_flops_per_token * self.realized_tokens())

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["horizons"] = [asdict(h) for h in self.horizons]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IsoFlopRunSpec:
        d = dict(data)
        d["horizons"] = tuple(MergeHorizonSpec(**h) for h in d.get("horizons", ()))
        return cls(**d)


def build_isoflop_run_spec(
    *,
    run_id: str,
    stage: str,
    hidden_size: int,
    budget_flops: float,
    nproc_per_node: int,
    ep: int,
    grad_accum_steps: int = 1,
    replicas: int = 1,
    batch_size_override: int | None = None,
    target_steps: int = DEFAULT_TARGET_STEPS,
    min_batch_size: int = 32,
    activation_checkpointing: bool = False,
    val_batch_size: int = 32,
    run_validation: bool = True,
    extra_horizon_flops: tuple[tuple[str, float], ...] = (),
    collect_step_profile: bool = False,
    max_steps_this_invocation: int | None = None,
    temporary_ckpt_root: str | None = None,
    temporary_every: int = 0,
    attempt: int = 1,
    label: str = "pilot_wsm",
    tags: dict[str, Any] | None = None,
) -> IsoFlopRunSpec:
    """Build an IsoFlopRunSpec strictly from the calibrated #628 ScalingHeuristic."""
    h = ScalingHeuristic(target_steps=target_steps, min_batch_size=min_batch_size)
    rec = h.recommend(
        hidden_size=hidden_size,
        target_flops=budget_flops,
        batch_size=batch_size_override,
        seq_len=PINNED_SEQ_LEN,
    )
    tc = rec.train_config
    world_size = nproc_per_node * replicas
    if tc.batch_size % world_size != 0:
        raise ValueError(
            f"global_batch_size ({tc.batch_size}) must be divisible by world_size ({world_size})"
        )
    local_bs = tc.batch_size // world_size
    if local_bs % grad_accum_steps != 0:
        raise ValueError(
            f"local_batch_size ({local_bs}) must be divisible by grad_accum_steps ({grad_accum_steps})"
        )

    fb = rec.flop_breakdown
    horizons: list[MergeHorizonSpec] = []
    if run_validation:
        for h_name, h_flops in extra_horizon_flops:
            if h_flops <= 0 or h_flops >= budget_flops:
                raise ValueError(
                    f"Extra horizon {h_name!r} flops ({h_flops:.3e}) must lie in (0, {budget_flops:.3e})"
                )
            h_tokens = h_flops / fb.train_flops_per_token
            h_step = max(tc.warmup_steps + 20, round(h_tokens / tc.tokens_per_batch))
            h_step = min(h_step, tc.num_steps - 1)
            h_win = max(1, round(0.20 * h_step))
            horizons.append(
                MergeHorizonSpec(
                    name=h_name,
                    target_step=h_step,
                    window_steps=h_win,
                    snapshot_every=max(1, h_win // 20),
                    tokens=h_step * tc.tokens_per_batch,
                )
            )
        win_steps = int(tc.wsm_window_steps or max(1, round(0.20 * tc.num_steps)))
        horizons.append(
            MergeHorizonSpec(
                name="final",
                target_step=tc.num_steps,
                window_steps=win_steps,
                snapshot_every=max(1, win_steps // 20),
                tokens=tc.num_steps * tc.tokens_per_batch,
            )
        )

    realized_tokens = tc.num_steps * tc.tokens_per_batch
    realized_flops = float(fb.train_flops_per_token * realized_tokens)
    all_tags: dict[str, Any] = {
        "stage": stage,
        "label": label,
        "budget_flops": float(budget_flops),
        "realized_flops": realized_flops,
        "hidden_size": hidden_size,
        "num_layers": rec.model_spec.num_hidden_layers,
        "active_params": fb.census.active_params,
        "total_params": fb.census.total_params,
        "dense_equiv_params": fb.census.dense_equiv_params,
        "train_flops_per_token": fb.train_flops_per_token,
        "ssd_fraction": fb.ssd_fraction,
        "tokens_per_active_param": realized_tokens / fb.census.active_params,
        "tokens_per_total_param": realized_tokens / fb.census.total_params,
        "global_batch_size": tc.batch_size,
        "micro_batch_size": local_bs // grad_accum_steps,
        "grad_accum_steps": grad_accum_steps,
        "nproc_per_node": nproc_per_node,
        "replicas": replicas,
        "world_size": world_size,
        "ep": ep,
        "target_steps_setting": target_steps,
    }
    if tags:
        all_tags.update(tags)

    return IsoFlopRunSpec(
        run_id=run_id,
        stage=stage,
        budget_flops=float(budget_flops),
        hidden_size=hidden_size,
        global_batch_size=tc.batch_size,
        grad_accum_steps=grad_accum_steps,
        seq_len=PINNED_SEQ_LEN,
        total_steps=tc.num_steps,
        warmup_steps=tc.warmup_steps,
        muonh_lr=tc.muonh_lr,
        adam_lr=tc.adam_lr,
        beta1=tc.beta1,
        beta2=tc.beta2,
        epsilon=tc.epsilon,
        muon_momentum=tc.muon_momentum,
        init_scale_mult=h.init_scale_mult,
        horizons=tuple(horizons),
        primary_horizon="final",
        nproc_per_node=nproc_per_node,
        replicas=replicas,
        ep=ep,
        activation_checkpointing=activation_checkpointing,
        val_batch_size=val_batch_size,
        run_validation=run_validation,
        collect_step_profile=collect_step_profile,
        max_steps_this_invocation=max_steps_this_invocation,
        temporary_ckpt_root=temporary_ckpt_root,
        temporary_every=temporary_every,
        attempt=attempt,
        label=label,
        tags=all_tags,
    )
