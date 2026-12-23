"""Marin-aligned W&B and local metrics.jsonl telemetry writer."""

import json
import math
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from marin_dna.models.bimamba_moe.flops import FlopBreakdown
from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
from marin_dna.training.checkpoint_config import CheckpointConfig
from marin_dna.training.lr_schedule import LrScheduleConfig, MergeWindowConfig
from marin_dna.training.optimizer_config import HyperballOptimizerConfig
from marin_dna.training.validation_config import (
    DEFAULT_SOFTMASK_REPEAT_WEIGHT,
    ValidationConfig,
)


def compute_step_metrics(
    *,
    loss: float,
    loss_unweighted: float | None = None,
    masked_acc: float,
    masked_fraction: float,
    duration: float,
    global_batch_tokens: int,
    world_size: int,
    total_tokens: int,
    flops_per_token: FlopBreakdown,
    lr: float,
    grad_norm: float,
    grad_norm_unconstrained: float = 0.0,
    weight_norm: float = 0.0,
    update_norm: float = 0.0,
    update_weight_ratio: float = 0.0,
    unconstrained_weight_norm: float = 0.0,
    unconstrained_update_weight_ratio: float = 0.0,
    hyperball_max_drift: float = 0.0,
    logits_logsumexp_sq: float = 0.0,
    logits_max_abs: float = 0.0,
    final_norm_rms: float = 0.0,
    embed_rms: float = 0.0,
    router_rms: float = 0.0,
    moe_max_load_ratio_mean: float,
    moe_max_load_ratio_worst: float,
    moe_dead_experts: int,
    moe_bias_std: float,
    moe_routing_entropy_norm: float = 0.0,
    moe_min_layer_expert_grad_ratio: float = 0.0,
    activations_residual_rms: float = 0.0,
    mamba_decay_rate_max: float = 0.0,
    mamba_dt_bias_rms: float = 0.0,
    peak_mem_gb: float,
) -> dict[str, float | int]:
    """Compute exact Marin-aligned step telemetry dictionary."""
    safe_duration = max(duration, 1e-9)
    tps_global = float(global_batch_tokens) / safe_duration
    tps_per_gpu = tps_global / float(max(1, world_size))
    mfu = flops_per_token.mfu_percent(tps_per_gpu)
    total_flops = float(total_tokens) * float(flops_per_token.train_flops_per_token)
    unweighted_val = float(loss if loss_unweighted is None else loss_unweighted)
    return {
        "train/loss": float(loss),
        "train/bpb": float(loss) / math.log(2.0),
        "train/loss_unweighted": unweighted_val,
        "train/bpb_unweighted": unweighted_val / math.log(2.0),
        "train/masked_acc": float(masked_acc),
        "train/masked_fraction": float(masked_fraction),
        "throughput/duration": float(duration),
        "throughput/tokens_per_second": tps_global,
        "throughput/tokens_per_second_per_gpu": tps_per_gpu,
        "throughput/mfu": mfu,
        "throughput/total_tokens": int(total_tokens),
        "throughput/total_flops": total_flops,
        "logits/logsumexp_sq": float(logits_logsumexp_sq),
        "logits/max_abs": float(logits_max_abs),
        "norms/final_norm_rms": float(final_norm_rms),
        "norms/embed_rms": float(embed_rms),
        "norms/router_rms": float(router_rms),
        "optim/lr": float(lr),
        "optim/grad_norm": float(grad_norm),
        "optim/grad_norm_unconstrained": float(grad_norm_unconstrained),
        "optim/weight_norm": float(weight_norm),
        "optim/update_norm": float(update_norm),
        "optim/update_weight_ratio": float(update_weight_ratio),
        "optim/unconstrained_weight_norm": float(unconstrained_weight_norm),
        "optim/unconstrained_update_weight_ratio": float(
            unconstrained_update_weight_ratio
        ),
        "optim/hyperball_max_drift": float(hyperball_max_drift),
        "moe/max_load_ratio": float(moe_max_load_ratio_mean),
        "moe/max_load_ratio_worst_layer": float(moe_max_load_ratio_worst),
        "moe/dead_experts": int(moe_dead_experts),
        "moe/bias_std": float(moe_bias_std),
        "moe/routing_entropy_norm": float(moe_routing_entropy_norm),
        "moe/min_layer_expert_grad_ratio": float(moe_min_layer_expert_grad_ratio),
        "activations/residual_rms": float(activations_residual_rms),
        "mamba/decay_rate_max": float(mamba_decay_rate_max),
        "mamba/dt_bias_rms": float(mamba_dt_bias_rms),
        "system/peak_mem_gb": float(peak_mem_gb),
    }


def build_run_metadata(
    *,
    model_spec: BiMamba2MoeSpec,
    flop_breakdown: FlopBreakdown,
    dp: int,
    cp: int,
    ep: int,
    optimizer: HyperballOptimizerConfig,
    seq_len: int,
    global_batch_tokens: int,
    total_steps: int,
    lr_schedule: LrScheduleConfig,
    merge_windows: Sequence[MergeWindowConfig],
    checkpoint: CheckpointConfig,
    git_sha: str,
    gpu_type: str,
    world_size: int,
    repeat_weight: float = DEFAULT_SOFTMASK_REPEAT_WEIGHT,
    validation: ValidationConfig | None = None,
    seed: int = 42,
    grad_accum_steps: int = 1,
    data_prefix: str | None = None,
    stratum_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Build static wandb.config / run manifest metadata."""
    return {
        "model": {
            **asdict(model_spec),
            "active_params": flop_breakdown.census.active_params,
            "total_params": flop_breakdown.census.total_params,
            "dense_equiv_params": flop_breakdown.census.dense_equiv_params,
            "flops_per_token": flop_breakdown.train_flops_per_token,
            "fwd_flops_per_token": flop_breakdown.fwd_flops_per_token,
            "ssd_fraction": flop_breakdown.ssd_fraction,
        },
        "parallel": {
            "dp": dp,
            "cp": cp,
            "ep": ep,
            "world_size": world_size,
        },
        "train": {
            "optimizer": {
                "kind": optimizer.kind.value,
                "learning_rate": float(optimizer.learning_rate),
                "adam_lr": float(optimizer.adam_lr),
                "beta1": float(optimizer.beta1),
                "beta2": float(optimizer.beta2),
                "epsilon": float(optimizer.epsilon),
                "momentum": float(optimizer.momentum),
                "nesterov": bool(optimizer.nesterov),
                "ns_steps": int(optimizer.ns_steps),
                "muon_epsilon": float(optimizer.muon_epsilon),
                "max_grad_norm": (
                    float(optimizer.max_grad_norm)
                    if optimizer.max_grad_norm is not None
                    else None
                ),
            },
            "repeat_weight": float(repeat_weight),
            "seq_len": seq_len,
            "global_batch_tokens": global_batch_tokens,
            "grad_accum_steps": int(grad_accum_steps),
            "seed": int(seed),
            "data_prefix": data_prefix,
            "stratum_weights": (
                dict(stratum_weights) if stratum_weights is not None else None
            ),
            "total_steps": total_steps,
            "lr_schedule": {
                "kind": lr_schedule.kind.value,
                "warmup_steps": lr_schedule.warmup_steps,
                "decay_steps": lr_schedule.decay_steps,
                "decay_curve": (
                    lr_schedule.decay_curve.value
                    if lr_schedule.decay_curve is not None
                    else None
                ),
                "min_lr_ratio": lr_schedule.min_lr_ratio,
            },
            "merge_windows": [
                {
                    "name": w.name,
                    "curve": w.curve.value,
                    "window_steps": w.window_steps,
                    "snapshot_every": w.snapshot_every,
                    "target_step": w.resolve_target_step(total_steps),
                    "reproject_hyperball": w.reproject_hyperball,
                }
                for w in merge_windows
            ],
        },
        "validation": (
            {
                "enabled": True,
                **asdict(validation),
            }
            if validation is not None
            else {"enabled": False}
        ),
        "checkpoint": {
            "enabled": checkpoint.is_enabled,
            "temporary_root": checkpoint.temporary_root,
            "temporary_every": checkpoint.temporary_every,
            "temporary_keep": checkpoint.temporary_keep,
            "permanent_root": checkpoint.permanent_root,
            "permanent_every": checkpoint.permanent_every,
            "save_final": bool(checkpoint.save_final),
            "init_from": checkpoint.init_from,
        },
        "run": {
            "git_sha": git_sha,
            "gpu_type": gpu_type,
        },
    }


class MetricsTracker:
    """Rank-0 telemetry sink writing local metrics.jsonl and optional live W&B."""

    def __init__(
        self,
        metrics_path: Path,
        *,
        metadata: dict[str, Any],
        enable_wandb: bool = False,
        wandb_entity: str = "eric-czech",
        wandb_project: str = "marin-dna-2",
        wandb_run_name: str | None = None,
        wandb_run_id: str | None = None,
        wandb_api_key: str | None = None,
    ) -> None:
        self.metrics_path = metrics_path
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        self.wandb_entity = wandb_entity
        self.wandb_project = wandb_project
        self._wandb_run: Any = None
        self.wandb_url: str | None = None
        self.wandb_run_path: str | None = None

        if enable_wandb:
            import wandb

            init_kwargs: dict[str, Any] = {
                "entity": wandb_entity,
                "project": wandb_project,
                "name": wandb_run_name,
                "id": wandb_run_id,
                "resume": "allow" if wandb_run_id is not None else None,
                "config": metadata,
            }
            if wandb_api_key:
                init_kwargs["settings"] = wandb.Settings(api_key=wandb_api_key)
            self._wandb_run = wandb.init(**init_kwargs)
            self.wandb_url = getattr(self._wandb_run, "url", None)
            run_id = getattr(self._wandb_run, "id", None)
            if run_id:
                self.wandb_run_path = f"{wandb_entity}/{wandb_project}/{run_id}"

    def log(self, step: int, metrics: dict[str, float | int]) -> None:
        record = {"step": step, **metrics}
        with self.metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        if self._wandb_run is not None:
            self._wandb_run.log(metrics, step=step)

    def close(self) -> None:
        if self._wandb_run is not None:
            self._wandb_run.finish()
            self._wandb_run = None


def verify_wandb_online_history(
    *,
    run_path: str,
    metrics_path: Path,
    api_key: str | None = None,
    timeout_seconds: float = 15.0,
) -> dict[str, Any]:
    """Verify logged online W&B run history matches local metrics.jsonl."""
    import wandb

    local_rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    api = wandb.Api(api_key=api_key) if api_key else wandb.Api()
    deadline = time.monotonic() + timeout_seconds
    remote_rows: list[dict[str, Any]] = []
    while True:
        run = api.run(run_path)
        # CoreWeave Forge implements run.history(pandas=False) (scan_history returns []).
        raw_rows = run.history(samples=max(len(local_rows) + 16, 500), pandas=False)
        remote_rows = sorted(
            [row for row in raw_rows if "train/loss" in row],
            key=lambda r: int(r.get("_step", 0)),
        )
        if len(remote_rows) == len(local_rows) or time.monotonic() >= deadline:
            break
        time.sleep(1.0)

    if len(remote_rows) != len(local_rows):
        raise RuntimeError(
            f"Online W&B history count {len(remote_rows)} != metrics.jsonl {len(local_rows)} "
            f"for {run_path}"
        )
    if local_rows and remote_rows:
        last_local = float(local_rows[-1]["train/loss"])
        last_remote = float(remote_rows[-1]["train/loss"])
        if abs(last_local - last_remote) > 1e-4:
            raise RuntimeError(
                f"Online W&B final train/loss {last_remote} != metrics.jsonl {last_local}"
            )
    return {
        "wandb_run_path": run_path,
        "remote_history_rows": len(remote_rows),
        "local_history_rows": len(local_rows),
    }
