"""GPU training and multi-config profiling runner for Pilot IsoFLOPs (Issue #640)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import socket
import sysconfig
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from marin_dna.backends.distributed import ParallelConfig
from marin_dna.backends.ops import (
    BackendConfig,
    ConvBackendKind,
    MoeBackendKind,
    SsdBackendKind,
)
from marin_dna.models.bimamba_moe.flops import compute_flops
from marin_dna.training.checkpoint_config import CheckpointConfig
from marin_dna.training.data import load_dataset_manifest, resolve_stratum_weights
from marin_dna.training.telemetry import build_run_metadata
from marin_dna.training.trainer import TrainRunConfig, run_training
from marin_dna.training.validation_config import ValidationConfig

from isoflops_pilot.s3_bus import BusClient
from isoflops_pilot.spec import IsoFlopRunSpec

PREEMPT_EXIT_CODE = 75

TRIPWIRE_KEYS: tuple[str, ...] = (
    "train/loss",
    "train/loss_unweighted",
    "logits/logsumexp_sq",
    "logits/max_abs",
    "norms/final_norm_rms",
    "norms/embed_rms",
    "norms/router_rms",
    "optim/grad_norm",
    "optim/grad_norm_unconstrained",
    "optim/update_weight_ratio",
    "optim/unconstrained_update_weight_ratio",
    "optim/hyperball_max_drift",
    "moe/max_load_ratio",
    "moe/max_load_ratio_worst_layer",
    "moe/dead_experts",
    "moe/bias_std",
    "moe/routing_entropy_norm",
    "moe/min_layer_expert_grad_ratio",
    "activations/residual_rms",
    "mamba/decay_rate_max",
    "mamba/dt_bias_rms",
    "throughput/duration",
    "throughput/tokens_per_second",
    "throughput/tokens_per_second_per_gpu",
    "throughput/mfu",
    "system/peak_mem_gb",
)


def ensure_python_include_path() -> None:
    """Ensure C_INCLUDE_PATH includes Python.h on cold Iris nodes for Triton JIT."""
    cur = os.environ.get("C_INCLUDE_PATH", "")
    if cur and any((Path(p) / "Python.h").is_file() for p in cur.split(":") if p):
        return
    inc = sysconfig.get_path("include")
    if inc and (Path(inc) / "Python.h").is_file():
        os.environ["C_INCLUDE_PATH"] = f"{inc}:{cur}" if cur else inc


def summarize_metrics_jsonl(metrics_path: Path) -> dict[str, Any]:
    """Summarize stability tripwires, throughput, and validation losses from metrics.jsonl."""
    if not metrics_path.is_file():
        return {"num_rows": 0, "summary": {}, "val_wsm": {}, "val_live": {}}

    rows: list[dict[str, Any]] = []
    with metrics_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    if not rows:
        return {"num_rows": 0, "summary": {}, "val_wsm": {}, "val_live": {}}

    rows.sort(key=lambda r: int(r["step"]))
    n = len(rows)
    tail_start = max(0, n - max(1, n // 10))
    steady_start = min(10, n - 1)

    summary: dict[str, dict[str, float]] = {}
    for key in TRIPWIRE_KEYS:
        vals = [
            float(r[key])
            for r in rows
            if key in r and r[key] is not None and math.isfinite(float(r[key]))
        ]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        tail_vals = [
            float(r[key])
            for r in rows[tail_start:]
            if key in r and r[key] is not None and math.isfinite(float(r[key]))
        ]
        steady_vals = [
            float(r[key])
            for r in rows[steady_start:]
            if key in r and r[key] is not None and math.isfinite(float(r[key]))
        ]
        summary[key] = {
            "initial": float(arr[0]),
            "mid": float(arr[len(arr) // 2]),
            "final": float(arr[-1]),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "p95": float(np.percentile(arr, 95)),
            "steady_mean": float(np.mean(steady_vals)) if steady_vals else float(arr.mean()),
            "steady_median": (
                float(np.median(steady_vals)) if steady_vals else float(np.median(arr))
            ),
            "last_10pct_mean": float(np.mean(tail_vals)) if tail_vals else float(arr[-1]),
        }

    val_wsm: dict[str, dict[str, Any]] = {}
    val_live: dict[str, Any] = {}
    for r in rows:
        for k, v in r.items():
            if k.startswith("val_wsm/"):
                rest = k[len("val_wsm/") :]
                if "/" in rest:
                    horizon, mkey = rest.split("/", 1)
                    val_wsm.setdefault(horizon, {"step": int(r["step"])})[mkey] = v
            elif k.startswith("val/"):
                val_live["step"] = int(r["step"])
                val_live[k[len("val/") :]] = v

    return {
        "num_rows": n,
        "first_step": int(rows[0]["step"]),
        "last_step": int(rows[-1]["step"]),
        "summary": summary,
        "val_wsm": val_wsm,
        "val_live": val_live,
    }


def summarize_step_profile(step_profile: list[dict[str, float]], warmup: int = 8) -> dict[str, float]:
    """Compute steady-state phase timing means (ms) from TrainRunConfig.collect_step_profile."""
    if not step_profile:
        return {}
    steady = step_profile[min(warmup, max(0, len(step_profile) - 1)) :]
    keys = [
        "data_io_h2d_ms",
        "forward_ms",
        "backward_ms",
        "grad_clip_optim_ms",
        "qb_bias_sync_ms",
        "telemetry_sync_ms",
        "total_bucketed_ms",
    ]
    out: dict[str, float] = {"measured_steps": float(len(steady))}
    for k in keys:
        vals = [float(r[k]) for r in steady if k in r]
        if vals:
            out[k] = float(np.mean(vals))
            out[f"{k}_median"] = float(np.median(vals))
    return out


def run_spec_local(
    spec: IsoFlopRunSpec,
    *,
    work_dir: Path,
    manage_process_group: bool = True,
) -> tuple[int, dict[str, Any] | None]:
    """Execute one IsoFlopRunSpec using marin_dna.training.trainer.run_training."""
    ensure_python_include_path()
    use_cuda = torch.cuda.is_available()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    created_pg = False
    if manage_process_group and world_size > 1 and not dist.is_initialized():
        if use_cuda:
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl" if use_cuda else "gloo")
        created_pg = True

    rank = dist.get_rank() if dist.is_initialized() else 0
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")

    try:
        work_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = work_dir / "metrics.jsonl"
        metadata_path = work_dir / "metadata.json"

        model_spec = spec.model_spec()
        optimizer_cfg = spec.optimizer_config()
        lr_schedule_cfg = spec.lr_schedule_config()
        merge_windows = (
            tuple(h.to_merge_window_config() for h in spec.horizons)
            if (spec.lr_schedule_kind == "wsm" and spec.run_validation)
            else ()
        )
        parallel = ParallelConfig(dp=world_size, cp=1, ep=spec.ep)
        backend = BackendConfig(
            ssd=SsdBackendKind.TRITON,
            moe=MoeBackendKind.GROUPED_MM,
            conv=ConvBackendKind.TRITON,
            activation_checkpointing=spec.activation_checkpointing,
        )
        checkpoint_cfg = CheckpointConfig(
            temporary_root=spec.temporary_ckpt_root,
            temporary_every=spec.temporary_every,
            temporary_keep=spec.temporary_keep,
            permanent_root=None,
            permanent_every=0,
            save_final=False,
        )
        val_cfg: ValidationConfig | None = None
        if spec.run_validation:
            val_cfg = ValidationConfig(
                data_prefix=spec.val_prefix,
                eval_seed=spec.eval_seed,
                mask_prob=0.15,
                repeat_weight=spec.repeat_weight,
                eval_every=0,
                eval_final=spec.eval_final_live or (spec.lr_schedule_kind == "wsd"),
                eval_merged_windows=(spec.lr_schedule_kind == "wsm"),
                max_windows_per_stratum=spec.max_val_windows_per_stratum,
                batch_size=spec.val_batch_size,
                require_all_phase1_strata=True,
            )

        git_sha = os.environ.get("MARIN_GIT_SHA", "unknown")
        gpu_type = torch.cuda.get_device_name(device) if use_cuda else "cpu"
        flops = compute_flops(model_spec)

        if rank == 0:
            manifest_info = load_dataset_manifest(
                spec.data_prefix,
                require_phase1_strata=True,
                require_pinned_export=False,
            )
            resolved_weights = resolve_stratum_weights(
                manifest_info.eligible_strata,
                stratum_weights=None,
                strata_windows=manifest_info.strata_windows,
            )
            metadata = build_run_metadata(
                model_spec=model_spec,
                flop_breakdown=flops,
                dp=parallel.dp,
                cp=parallel.cp,
                ep=parallel.ep,
                world_size=world_size,
                optimizer=optimizer_cfg,
                seq_len=spec.seq_len,
                global_batch_tokens=spec.global_batch_size * spec.seq_len,
                grad_accum_steps=spec.grad_accum_steps,
                total_steps=spec.total_steps,
                repeat_weight=spec.repeat_weight,
                lr_schedule=lr_schedule_cfg,
                merge_windows=merge_windows,
                checkpoint=checkpoint_cfg,
                validation=val_cfg,
                seed=spec.seed,
                data_prefix=spec.data_prefix,
                stratum_weights=resolved_weights,
                git_sha=git_sha,
                gpu_type=gpu_type,
            )
            metadata["isoflop_spec"] = spec.to_dict()
            metadata["hostname"] = socket.gethostname()
            metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

        if use_cuda:
            torch.cuda.reset_peak_memory_stats(device)

        train_cfg = TrainRunConfig(
            model_spec=model_spec,
            metrics_path=metrics_path,
            data_prefix=spec.data_prefix,
            parallel=parallel,
            backend=backend,
            optimizer=optimizer_cfg,
            checkpoint=checkpoint_cfg,
            validation=val_cfg,
            seq_len=spec.seq_len,
            global_batch_size=spec.global_batch_size,
            grad_accum_steps=spec.grad_accum_steps,
            total_steps=spec.total_steps,
            repeat_weight=spec.repeat_weight,
            lr_schedule=lr_schedule_cfg,
            merge_windows=merge_windows,
            seed=spec.seed,
            data_cache_dir=spec.data_cache_dir,
            data_cache_max_bytes=spec.data_cache_max_bytes,
            bf16=True,
            enable_wandb=False,
            collect_step_profile=spec.collect_step_profile,
            git_sha=git_sha,
            gpu_type=gpu_type,
            max_steps_this_invocation=spec.max_steps_this_invocation,
        )

        t0 = time.perf_counter()
        result = run_training(train_cfg)
        wall = time.perf_counter() - t0

        payload: dict[str, Any] | None = None
        if rank == 0:
            metrics_summary = summarize_metrics_jsonl(metrics_path)
            val_wsm = metrics_summary.get("val_wsm", {})
            val_live = metrics_summary.get("val_live", {})
            prim = val_wsm.get(spec.primary_horizon, {}) if val_wsm else val_live
            primary_loss = prim.get("loss")
            primary_loss_unw = prim.get("loss_unweighted")
            step_prof_raw = result.get("step_profile", [])
            step_prof_summary = summarize_step_profile(step_prof_raw)

            preempted = bool(result.get("preempted", False))
            status = "preempted" if preempted else "completed"
            if (
                not preempted
                and spec.run_validation
                and (primary_loss is None or not math.isfinite(float(primary_loss)))
            ):
                status = "diverged"

            payload = {
                "run_id": spec.run_id,
                "stage": spec.stage,
                "label": spec.label,
                "status": status,
                "wandb_run_id": spec.wandb_run_id,
                "hostname": socket.gethostname(),
                "gpu_type": gpu_type,
                "world_size": world_size,
                "ep": spec.ep,
                "git_sha": git_sha,
                "wall_seconds": wall,
                "preempted": preempted,
                "final_step": int(result.get("final_step", 0)),
                "total_tokens": int(result.get("total_tokens", 0)),
                "total_flops": float(result.get("total_flops", 0.0)),
                "grouped_mm_calls": int(result.get("grouped_mm_calls", 0)),
                "primary_horizon": spec.primary_horizon,
                "primary_loss": float(primary_loss) if primary_loss is not None else None,
                "primary_loss_unweighted": (
                    float(primary_loss_unw) if primary_loss_unw is not None else None
                ),
                "step_profile_summary": step_prof_summary,
                "metrics_summary": metrics_summary,
                "spec": spec.to_dict(),
                "census": {
                    "active_params": flops.census.active_params,
                    "total_params": flops.census.total_params,
                    "dense_equiv_params": flops.census.dense_equiv_params,
                    "train_flops_per_token": flops.train_flops_per_token,
                    "ssd_fraction": flops.ssd_fraction,
                },
            }

        rc = PREEMPT_EXIT_CODE if bool(result.get("preempted", False)) else 0
        return rc, payload
    finally:
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


def execute_bus_specs(
    *,
    bus_root: str,
    spec_rel_paths: list[str],
) -> int:
    """Execute one or more IsoFlopRunSpecs sequentially inside one allocation and publish to S3."""
    ensure_python_include_path()
    use_cuda = torch.cuda.is_available()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    created_pg = False
    if world_size > 1 and not dist.is_initialized():
        if use_cuda:
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl" if use_cuda else "gloo")
        created_pg = True

    rank = dist.get_rank() if dist.is_initialized() else 0
    bus = BusClient(bus_root)
    overall_rc = 0

    try:
        for spec_rel in spec_rel_paths:
            raw = bus.read_json(spec_rel)
            if raw is None:
                raise FileNotFoundError(f"Spec not found on bus: {spec_rel}")
            spec = IsoFlopRunSpec.from_dict(raw)

            work_dir = Path(tempfile.mkdtemp(prefix=f"isoflop_{spec.run_id}_"))
            try:
                rc, payload = run_spec_local(
                    spec, work_dir=work_dir, manage_process_group=False
                )
                if rank == 0 and payload is not None:
                    metrics_path = work_dir / "metrics.jsonl"
                    metadata_path = work_dir / "metadata.json"
                    if metrics_path.is_file():
                        bus.upload_file(metrics_path, f"runs/{spec.run_id}/metrics.jsonl")
                    if metadata_path.is_file():
                        bus.upload_file(metadata_path, f"runs/{spec.run_id}/metadata.json")
                    bus.write_json(f"results/{spec.run_id}.json", payload)
                    mfu_val = (
                        payload["metrics_summary"]
                        .get("summary", {})
                        .get("throughput/mfu", {})
                        .get("steady_median")
                    )
                    st = payload["status"]
                    ws = payload["wall_seconds"]
                    l10 = payload["primary_loss"]
                    print(
                        f"[isoflops_pilot] DONE {spec.run_id} status={st} wall={ws:.1f}s loss10={l10} mfu={mfu_val}",
                        flush=True,
                    )
                if rc != 0:
                    overall_rc = rc
            except Exception as exc:
                if rank == 0:
                    err_payload = {
                        "run_id": spec.run_id,
                        "stage": spec.stage,
                        "label": spec.label,
                        "status": "failed",
                        "reason": f"{type(exc).__name__}: {exc}",
                        "wandb_run_id": spec.wandb_run_id,
                        "hostname": socket.gethostname(),
                        "world_size": world_size,
                        "ep": spec.ep,
                        "spec": spec.to_dict(),
                    }
                    bus.write_json(f"results/{spec.run_id}.json", err_payload)
                    print(f"[isoflops_pilot] FAILED {spec.run_id}: {exc}", flush=True)
                overall_rc = 1
                if len(spec_rel_paths) == 1:
                    raise
            finally:
                shutil.rmtree(work_dir, ignore_errors=True)
                if dist.is_initialized():
                    dist.barrier()
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()

    return overall_rc


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute IsoFlopRunSpec(s) from S3 bus")
    parser.add_argument("--bus-root", required=True)
    parser.add_argument("--spec-rel", action="append", required=True)
    args = parser.parse_args()
    rc = execute_bus_specs(bus_root=args.bus_root, spec_rel_paths=args.spec_rel)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
