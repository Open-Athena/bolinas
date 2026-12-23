"""H100 distributed runner for Issue #626 scaling floor and WSM vs WSD probe."""

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from marin_dna.backends.distributed import ParallelConfig, ParallelMesh, build_parallel_mesh
from marin_dna.backends.engine import (
    BiMamba2MoeRuntime,
    apply_activation_checkpointing,
    apply_fsdp2,
)
from marin_dna.backends.ops import (
    BackendConfig,
    ConvBackendKind,
    MoeBackendKind,
    SsdBackendKind,
    TritonGroupedBlockOps,
)
from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
from marin_dna.training.checkpoint_config import CheckpointConfig
from marin_dna.training.checkpointing import (
    TrainingStateful,
    load_dcp_checkpoint,
    read_latest_checkpoint,
    resolve_init_checkpoint,
)
from marin_dna.training.data import PINNED_PHASE1_DATA_PREFIX
from marin_dna.training.merging import load_merged_checkpoint
from marin_dna.training.optimizers import MarinHyperballOptimizer
from marin_dna.training.telemetry import verify_wandb_online_history
from marin_dna.training.trainer import TrainRunConfig, run_training
from marin_dna.training.validation import load_decontaminated_validation_dataset
from marin_dna.training.validation_config import (
    PINNED_DECONTAM_VAL_PREFIX,
    ValidationConfig,
)

from scaling_probe.per_window_eval import (
    PerWindowEvalStats,
    compute_stratified_paired_se,
    evaluate_per_window_mlm,
)
from scaling_probe.spec_grid import (
    ALL_WSM_VARIANTS,
    PINNED_EVAL_SEED,
    PINNED_GLOBAL_BATCH_SIZE,
    PINNED_REPEAT_WEIGHT,
    PINNED_SEED,
    PINNED_SEQ_LEN,
    ProbeRunSpec,
    build_probe_run_spec,
)
from scaling_probe.submit import compute_lock_sha256, compute_staged_source_sha256

TRIPWIRE_KEYS: tuple[str, ...] = (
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
    "train/loss",
    "train/loss_unweighted",
    "throughput/tokens_per_second",
    "throughput/tokens_per_second_per_gpu",
    "throughput/mfu",
    "system/peak_mem_gb",
)


PREEMPT_EXIT_CODE = 75


def _upload_file_to_s3(local_path: Path, dst_uri: str) -> None:
    if not dst_uri.startswith("s3://"):
        dst = Path(dst_uri)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_path, dst)
        return
    from rigging.filesystem.storage_path import StoragePath

    with local_path.open("rb") as src_fh, StoragePath(dst_uri).open("wb") as dst_fh:
        shutil.copyfileobj(src_fh, dst_fh, length=8 * 1024 * 1024)


def _download_file_from_uri(src_uri: str, dst_path: Path) -> bool:
    if not src_uri.startswith("s3://"):
        src = Path(src_uri)
        if not src.is_file():
            return False
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst_path)
        return True
    from rigging.filesystem.storage_path import StoragePath

    sp = StoragePath(src_uri)
    if not sp.exists():
        return False
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with sp.open("rb") as src_fh, dst_path.open("wb") as dst_fh:
        shutil.copyfileobj(src_fh, dst_fh, length=8 * 1024 * 1024)
    return True


def _write_json_to_uri(payload: dict[str, Any], uri: str) -> None:
    text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    if uri.startswith("s3://"):
        from rigging.filesystem.storage_path import StoragePath

        StoragePath(uri).write_text(text)
        return
    dst = Path(uri)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text, encoding="utf-8")


def _read_json_from_uri(uri: str) -> dict[str, Any] | None:
    if uri.startswith("s3://"):
        from rigging.filesystem.storage_path import StoragePath

        sp = StoragePath(uri)
        if not sp.exists():
            return None
        return dict(json.loads(sp.read_text()))
    src = Path(uri)
    if not src.is_file():
        return None
    return dict(json.loads(src.read_text(encoding="utf-8")))


def strip_large_run_fields(res: dict[str, Any] | None) -> dict[str, Any] | None:
    """Drop per-sample fingerprint arrays from run_training return dicts before serialization."""
    if res is None:
        return None
    return {
        k: v
        for k, v in res.items()
        if k not in ("replay_fingerprints", "post_scatter_fingerprints")
    }


def persist_phase_artifacts(
    *,
    outputs_root: str,
    phase_name: str,
    result: dict[str, Any],
    metrics_path: Path,
    metrics_remote_name: str,
) -> None:
    """Persist intermediate phase result JSON and metrics JSONL so resume retains full history."""
    base = outputs_root.rstrip("/")
    stripped = strip_large_run_fields(result)
    assert stripped is not None
    _write_json_to_uri(stripped, f"{base}/{phase_name}_result.json")
    if metrics_path.is_file():
        _upload_file_to_s3(metrics_path, f"{base}/{metrics_remote_name}")


def restore_phase1_artifacts(
    *,
    outputs_root: str,
    metrics_wsm_path: Path,
) -> dict[str, Any]:
    """Reload persisted Phase 1 result and metrics JSONL when resuming past branch_step."""
    base = outputs_root.rstrip("/")
    phase1_res = _read_json_from_uri(f"{base}/phase1_result.json")
    if phase1_res is None:
        raise FileNotFoundError(
            f"Cannot resume past Phase 1 without persisted {base}/phase1_result.json"
        )
    if not metrics_wsm_path.is_file() or metrics_wsm_path.stat().st_size == 0:
        downloaded = _download_file_from_uri(
            f"{base}/metrics_wsm_phase1.jsonl", metrics_wsm_path
        )
        if not downloaded:
            raise FileNotFoundError(
                f"Cannot resume past Phase 1 without persisted {base}/metrics_wsm_phase1.jsonl"
            )
    return phase1_res


def _verify_staged_digests() -> tuple[str, str]:
    repo_root = Path(__file__).resolve().parents[4]
    lock_sha = compute_lock_sha256(repo_root / "pipelines" / "issue-626" / "uv.lock")
    source_sha = compute_staged_source_sha256(repo_root)
    if os.environ.get("MARIN_REQUIRE_STAGED_DIGEST") == "1":
        exp_lock = os.environ.get("MARIN_EXPECTED_LOCK_SHA256", "")
        exp_src = os.environ.get("MARIN_EXPECTED_SOURCE_SHA256", "")
        if exp_lock and lock_sha != exp_lock:
            raise RuntimeError(f"Staged uv.lock SHA mismatch: {lock_sha} != {exp_lock}")
        if exp_src and source_sha != exp_src:
            raise RuntimeError(f"Staged source SHA mismatch: {source_sha} != {exp_src}")
    return lock_sha, source_sha


def _resolve_wandb_api_key(enable_wandb: bool) -> str | None:
    if not enable_wandb:
        return None
    from rigging.secrets import require_secret

    return str(require_secret("WANDB_API_KEY")).strip()


def summarize_metrics_jsonl(
    metrics_path: Path,
    *,
    trajectory_points: int = 60,
) -> dict[str, Any]:
    """Summarize stability tripwires, throughput, and loss trajectory from metrics.jsonl."""
    if not metrics_path.is_file():
        return {"num_rows": 0, "summary": {}, "trajectory": []}

    rows: list[dict[str, Any]] = []
    with metrics_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        return {"num_rows": 0, "summary": {}, "trajectory": []}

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
            "p95": float(np.percentile(arr, 95)),
            "steady_mean": float(np.mean(steady_vals)) if steady_vals else float(arr.mean()),
            "last_10pct_mean": float(np.mean(tail_vals)) if tail_vals else float(arr[-1]),
        }

    # Sample ~trajectory_points evenly spaced rows (always including first and last).
    if n <= trajectory_points:
        sample_indices = list(range(n))
    else:
        sample_indices = sorted(
            {round(i * (n - 1) / (trajectory_points - 1)) for i in range(trajectory_points)}
        )
    trajectory: list[dict[str, float | int]] = []
    for idx in sample_indices:
        r = rows[idx]
        point: dict[str, float | int] = {
            "step": int(r["step"]),
            "total_tokens": int(r.get("throughput/total_tokens", 0)),
            "total_flops": float(r.get("throughput/total_flops", 0.0)),
            "optim/lr": float(r.get("optim/lr", 0.0)),
        }
        for key in TRIPWIRE_KEYS:
            if key in r and r[key] is not None:
                point[key] = float(r[key])
        trajectory.append(point)

    return {
        "num_rows": n,
        "first_step": int(rows[0]["step"]),
        "last_step": int(rows[-1]["step"]),
        "summary": summary,
        "trajectory": trajectory,
    }


def _score_local_checkpoints_per_window(
    *,
    run_spec: ProbeRunSpec,
    parallel: ParallelConfig,
    backend: BackendConfig,
    val_cfg: ValidationConfig,
    checkpoints: list[tuple[str, str, bool, float | None]],
    local_out_dir: Path,
    s3_out_prefix: str | None,
    device: torch.device,
    rank: int,
    bf16: bool = True,
) -> tuple[dict[str, dict[str, Any]], dict[str, PerWindowEvalStats]]:
    """Load local final checkpoints (full or weights-only merged) and emit exact per-window stats.

    Each entry in ``checkpoints`` is ``(label, checkpoint_uri, is_merged_weights_only, expected_phase1_loss)``.
    """
    use_cuda = device.type == "cuda"
    parallel_mesh: ParallelMesh | None = None
    if dist.is_initialized() and parallel.world_size > 1:
        parallel_mesh = build_parallel_mesh(parallel, device_type=device.type)

    val_dataset = load_decontaminated_validation_dataset(val_cfg)
    hf_config = BiMamba2MoeConfig.from_spec(run_spec.width_plan.model_spec)
    model = BiMamba2MoeForMaskedLM(hf_config).to(device=device, dtype=torch.float32)

    if parallel_mesh is not None and (parallel.world_size > 1 or parallel.ep > 1):
        param_dtype = torch.bfloat16 if (bf16 and use_cuda) else torch.float32
        apply_fsdp2(
            model,
            parallel_mesh,
            param_dtype=param_dtype,
            reduce_dtype=torch.float32,
            activation_checkpointing=False,
        )
    elif backend.activation_checkpointing:
        apply_activation_checkpointing(model)

    block_ops = TritonGroupedBlockOps(backend)
    runtime = BiMamba2MoeRuntime(
        model,
        block_ops=block_ops,
        parallel_mesh=parallel_mesh,
        activation_checkpointing=False,
    )
    optimizer = MarinHyperballOptimizer(
        model.named_parameters(),
        run_spec.optimizer,
        cp_size=parallel.cp,
        ep_size=parallel.ep,
    )
    stateful = TrainingStateful(
        model,
        optimizer,
        parallel_mesh=parallel_mesh,
        global_num_experts=run_spec.width_plan.model_spec.num_experts,
    )

    reports_out: dict[str, dict[str, Any]] = {}
    stats_out: dict[str, PerWindowEvalStats] = {}

    for label, ckpt_uri, is_merged, expected_loss in checkpoints:
        if is_merged:
            load_merged_checkpoint(
                model,
                ckpt_uri,
                parallel_mesh=parallel_mesh,
                global_num_experts=run_spec.width_plan.model_spec.num_experts,
            )
        else:
            commit = resolve_init_checkpoint(ckpt_uri)
            load_dcp_checkpoint(stateful, commit, load_merge_state=False)

        report, stats = evaluate_per_window_mlm(
            runtime,
            val_dataset,
            repeat_weight=val_cfg.repeat_weight,
            batch_size=val_cfg.batch_size,
            bf16=bf16,
            parallel_mesh=parallel_mesh,
            device=device,
        )
        if rank == 0:
            if expected_loss is not None:
                diff = abs(report.phase1_loss - expected_loss)
                if diff > 1e-4:
                    raise RuntimeError(
                        f"Per-window eval parity mismatch for {label!r}: "
                        f"per_window={report.phase1_loss:.6f} vs ref={expected_loss:.6f} "
                        f"(diff={diff:.6e})"
                    )
            npz_path = local_out_dir / f"{label}.npz"
            stats.save_npz(npz_path)
            if s3_out_prefix is not None:
                _upload_file_to_s3(npz_path, f"{s3_out_prefix.rstrip('/')}/per_window/{label}.npz")
            reports_out[label] = {
                "report": asdict(report),
                "expected_ref_loss": expected_loss,
                "abs_diff_vs_ref": (
                    abs(report.phase1_loss - expected_loss)
                    if expected_loss is not None
                    else None
                ),
            }
            stats_out[label] = stats

    if dist.is_initialized():
        dist.barrier()
    del stateful, optimizer, runtime, model
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()
    return reports_out, stats_out


def _run_size_bench(args: argparse.Namespace, *, rank: int, world_size: int, device: torch.device) -> int:
    """Short throughput + HBM sizing benchmark across requested width/parallel/GA."""
    run_spec = build_probe_run_spec(
        args.hidden_size,
        1.0,
        total_steps_override=args.total_steps_override or 25,
        num_milestones=2,
    )
    parallel = ParallelConfig(dp=world_size, cp=1, ep=args.ep)
    backend = BackendConfig(
        ssd=SsdBackendKind.TRITON,
        moe=MoeBackendKind.GROUPED_MM,
        conv=ConvBackendKind.TRITON,
        activation_checkpointing=args.activation_checkpointing,
    )
    local_dir = Path(tempfile.mkdtemp(prefix=f"size_bench_d{args.hidden_size}_"))
    metrics_path = local_dir / "metrics.jsonl"
    try:
        cfg = TrainRunConfig(
            model_spec=run_spec.width_plan.model_spec,
            data_prefix=args.data_prefix,
            metrics_path=metrics_path,
            parallel=parallel,
            backend=backend,
            optimizer=run_spec.optimizer,
            checkpoint=CheckpointConfig(),
            validation=None,
            seq_len=PINNED_SEQ_LEN,
            global_batch_size=args.global_batch_size,
            grad_accum_steps=args.grad_accum_steps,
            total_steps=args.total_steps_override or 25,
            repeat_weight=PINNED_REPEAT_WEIGHT,
            lr_schedule=run_spec.wsm_schedule,
            merge_windows=(),
            seed=PINNED_SEED,
            bf16=True,
            git_sha=os.environ.get("MARIN_GIT_SHA", "unknown"),
            gpu_type=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        )
        res = run_training(cfg)
        if rank == 0:
            summary = summarize_metrics_jsonl(metrics_path)
            steady_tps = summary["summary"].get("throughput/tokens_per_second", {}).get("steady_mean", 0.0)
            steady_mfu = summary["summary"].get("throughput/mfu", {}).get("steady_mean", 0.0)
            peak_mem = summary["summary"].get("system/peak_mem_gb", {}).get("max", 0.0)
            full_wp = build_probe_run_spec(args.hidden_size, 1.0).width_plan
            total_paired_tokens = full_wp.total_tokens * 1.2
            est_hours = (total_paired_tokens / max(steady_tps, 1.0)) / 3600.0
            out = {
                "mode": "size_bench",
                "hidden_size": args.hidden_size,
                "world_size": world_size,
                "ep": args.ep,
                "global_batch_size": args.global_batch_size,
                "grad_accum_steps": args.grad_accum_steps,
                "activation_checkpointing": args.activation_checkpointing,
                "steady_tokens_per_sec": steady_tps,
                "steady_tokens_per_sec_per_gpu": steady_tps / world_size,
                "steady_mfu_percent": steady_mfu,
                "peak_mem_gb": peak_mem,
                "est_paired_train_hours": est_hours,
                "final_step": res["final_step"],
            }
            print("SIZE_BENCH_JSON:" + json.dumps(out), flush=True)
            if args.s3_scratch_root:
                _write_json_to_uri(
                    out,
                    f"{args.s3_scratch_root.rstrip('/')}/size_bench/d{args.hidden_size}_g{world_size}_ep{args.ep}_ga{args.grad_accum_steps}.json",
                )
    finally:
        if rank == 0:
            shutil.rmtree(local_dir, ignore_errors=True)
    return 0


def _broadcast_int(value: int, *, device: torch.device) -> int:
    if not dist.is_initialized():
        return value
    t = torch.tensor([value], dtype=torch.int64, device=device)
    dist.broadcast(t, src=0)
    return int(t.item())


def run_probe_job(args: argparse.Namespace) -> int:
    t_job_start = time.perf_counter()
    use_cuda = torch.cuda.is_available()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        if use_cuda:
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl" if use_cuda else "gloo")
    rank = dist.get_rank() if dist.is_initialized() else 0
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")

    try:
        lock_sha, source_sha = _verify_staged_digests()
        if args.mode == "size_bench":
            return _run_size_bench(args, rank=rank, world_size=world_size, device=device)

        run_spec = build_probe_run_spec(
            args.hidden_size,
            args.lr_multiplier,
            total_steps_override=args.total_steps_override,
            num_milestones=args.num_milestones,
            snapshots_per_window=args.snapshots_per_window,
            tokens_per_step=args.global_batch_size * PINNED_SEQ_LEN,
        )
        wp = run_spec.width_plan
        run_key = run_spec.run_key
        parallel = ParallelConfig(dp=world_size, cp=1, ep=args.ep)
        backend = BackendConfig(
            ssd=SsdBackendKind.TRITON,
            moe=MoeBackendKind.GROUPED_MM,
            conv=ConvBackendKind.TRITON,
            activation_checkpointing=args.activation_checkpointing,
        )
        gpu_type = torch.cuda.get_device_name(device) if use_cuda else "cpu"
        git_sha = os.environ.get("MARIN_GIT_SHA", "unknown")
        wandb_api_key = _resolve_wandb_api_key(args.enable_wandb) if rank == 0 else None

        s3_run_root = f"{args.s3_scratch_root.rstrip('/')}/{run_key}"
        branch80_root = f"{s3_run_root}/branch80"
        branch_ckpt_uri = f"{branch80_root}/step_{wp.branch_step:08d}"
        wsm_tail_preempt = f"{s3_run_root}/wsm_tail_preempt"
        wsd_tail_preempt = f"{s3_run_root}/wsd_tail_preempt"
        outputs_root = f"{s3_run_root}/outputs"

        run_hash = hashlib.sha256(f"{run_key}:{args.attempt_tag}".encode()).hexdigest()[:8]
        local_work_dir = Path(tempfile.gettempdir()) / f"issue626_{run_key}_{run_hash}"
        if rank == 0:
            local_work_dir.mkdir(parents=True, exist_ok=True)
        if dist.is_initialized():
            dist.barrier()

        metrics_wsm_path = local_work_dir / "metrics_wsm.jsonl"
        metrics_wsd_path = local_work_dir / "metrics_wsd.jsonl"
        local_pw_dir = local_work_dir / "per_window"
        local_wsm_final = local_work_dir / "wsm_final"
        local_wsd_final = local_work_dir / "wsd_final"

        wandb_wsm_id = f"{args.wandb_prefix}-{run_key}-wsm-{args.attempt_tag}"
        wandb_wsd_id = f"{args.wandb_prefix}-{run_key}-wsd-{args.attempt_tag}"

        val_phase1 = ValidationConfig(
            data_prefix=args.val_prefix,
            eval_seed=PINNED_EVAL_SEED,
            mask_prob=0.15,
            repeat_weight=PINNED_REPEAT_WEIGHT,
            eval_every=0,
            eval_final=False,
            eval_merged_windows=True,
            max_windows_per_stratum=args.max_val_windows_per_stratum,
            batch_size=args.eval_batch_size,
            require_all_phase1_strata=True,
        )
        val_phase2 = ValidationConfig(
            data_prefix=args.val_prefix,
            eval_seed=PINNED_EVAL_SEED,
            mask_prob=0.15,
            repeat_weight=PINNED_REPEAT_WEIGHT,
            eval_every=0,
            eval_final=True,
            eval_merged_windows=True,
            max_windows_per_stratum=args.max_val_windows_per_stratum,
            batch_size=args.eval_batch_size,
            require_all_phase1_strata=True,
        )
        val_phase3 = ValidationConfig(
            data_prefix=args.val_prefix,
            eval_seed=PINNED_EVAL_SEED,
            mask_prob=0.15,
            repeat_weight=PINNED_REPEAT_WEIGHT,
            eval_every=0,
            eval_final=True,
            eval_merged_windows=False,
            max_windows_per_stratum=args.max_val_windows_per_stratum,
            batch_size=args.eval_batch_size,
            require_all_phase1_strata=True,
        )

        phase1_res: dict[str, Any] | None = None
        phase2_res: dict[str, Any] | None = None
        phase3_res: dict[str, Any] | None = None
        pw_reports: dict[str, dict[str, Any]] = {}
        pw_stats: dict[str, PerWindowEvalStats] = {}

        try:
            # --- Phase 1: WSM 0 -> 0.8T (in-memory m1..m4 evals, save 0.8T to S3 tmp/ttl=1d) ---
            if args.mode in ("paired", "wsm"):
                existing_step = 0
                if rank == 0:
                    latest = read_latest_checkpoint(branch80_root)
                    if latest is not None:
                        existing_step = latest.step
                existing_step = _broadcast_int(existing_step, device=device)

                if existing_step < wp.branch_step:
                    steps_remaining = wp.branch_step - existing_step
                    cfg1 = TrainRunConfig(
                        model_spec=wp.model_spec,
                        data_prefix=args.data_prefix,
                        metrics_path=metrics_wsm_path,
                        parallel=parallel,
                        backend=backend,
                        optimizer=run_spec.optimizer,
                        checkpoint=CheckpointConfig(
                            temporary_root=branch80_root,
                            temporary_every=wp.branch_step,
                            temporary_keep=2,
                        ),
                        validation=val_phase1,
                        seq_len=PINNED_SEQ_LEN,
                        global_batch_size=args.global_batch_size,
                        grad_accum_steps=args.grad_accum_steps,
                        total_steps=wp.total_steps,
                        repeat_weight=PINNED_REPEAT_WEIGHT,
                        lr_schedule=run_spec.wsm_schedule,
                        merge_windows=run_spec.phase1_merge_windows,
                        seed=PINNED_SEED,
                        bf16=True,
                        record_replay_fingerprints=args.record_replay_fingerprints,
                        require_pinned_export=args.require_pinned_export,
                        enable_wandb=args.enable_wandb,
                        wandb_run_name=wandb_wsm_id,
                        wandb_run_id=wandb_wsm_id,
                        wandb_api_key=wandb_api_key,
                        git_sha=git_sha,
                        gpu_type=gpu_type,
                        max_steps_this_invocation=steps_remaining,
                    )
                    phase1_res = run_training(cfg1)
                    if rank == 0:
                        persist_phase_artifacts(
                            outputs_root=outputs_root,
                            phase_name="phase1",
                            result=phase1_res,
                            metrics_path=metrics_wsm_path,
                            metrics_remote_name="metrics_wsm_phase1.jsonl",
                        )
                    if phase1_res["preempted"]:
                        if rank == 0:
                            print(
                                f"[{run_key}] Preempted during Phase 1 at step {phase1_res['final_step']}; exiting with code {PREEMPT_EXIT_CODE}.",
                                flush=True,
                            )
                        return PREEMPT_EXIT_CODE
                    if phase1_res["final_step"] != wp.branch_step:
                        raise RuntimeError(
                            f"Phase 1 ended at step {phase1_res['final_step']} != expected branch_step {wp.branch_step}"
                        )
                elif rank == 0:
                    phase1_res = restore_phase1_artifacts(
                        outputs_root=outputs_root,
                        metrics_wsm_path=metrics_wsm_path,
                    )

                # --- Phase 2: WSM 0.8T -> T (4-variant m5 + live evals, pod-local per-window scoring) ---
                if rank == 0:
                    shutil.rmtree(local_wsm_final, ignore_errors=True)
                if dist.is_initialized():
                    dist.barrier()

                cfg2 = TrainRunConfig(
                    model_spec=wp.model_spec,
                    data_prefix=args.data_prefix,
                    metrics_path=metrics_wsm_path,
                    parallel=parallel,
                    backend=backend,
                    optimizer=run_spec.optimizer,
                    checkpoint=CheckpointConfig(
                        temporary_root=wsm_tail_preempt,
                        temporary_every=0,
                        temporary_keep=2,
                        permanent_root=str(local_wsm_final),
                        permanent_every=0,
                        save_final=True,
                        init_from=branch_ckpt_uri,
                    ),
                    validation=val_phase2,
                    seq_len=PINNED_SEQ_LEN,
                    global_batch_size=args.global_batch_size,
                    grad_accum_steps=args.grad_accum_steps,
                    total_steps=wp.total_steps,
                    repeat_weight=PINNED_REPEAT_WEIGHT,
                    lr_schedule=run_spec.wsm_schedule,
                    merge_windows=run_spec.phase2_merge_windows,
                    seed=PINNED_SEED,
                    bf16=True,
                    record_replay_fingerprints=args.record_replay_fingerprints,
                    require_pinned_export=args.require_pinned_export,
                    enable_wandb=args.enable_wandb,
                    wandb_run_name=wandb_wsm_id,
                    wandb_run_id=wandb_wsm_id,
                    wandb_api_key=wandb_api_key,
                    git_sha=git_sha,
                    gpu_type=gpu_type,
                )
                phase2_res = run_training(cfg2)
                if rank == 0:
                    persist_phase_artifacts(
                        outputs_root=outputs_root,
                        phase_name="phase2",
                        result=phase2_res,
                        metrics_path=metrics_wsm_path,
                        metrics_remote_name="metrics_wsm.jsonl",
                    )
                if phase2_res["preempted"]:
                    if rank == 0:
                        print(
                            f"[{run_key}] Preempted during Phase 2 at step {phase2_res['final_step']}; exiting with code {PREEMPT_EXIT_CODE}.",
                            flush=True,
                        )
                    return PREEMPT_EXIT_CODE

                if not args.skip_per_window_eval:
                    merged_ref = {
                        entry["window"]: float(entry["report"]["phase1_loss"])
                        for entry in phase2_res["merged_evals"]
                    }
                    live_ref = (
                        float(phase2_res["live_evals"][-1]["report"]["phase1_loss"])
                        if phase2_res["live_evals"]
                        else None
                    )
                    m5_idx = wp.milestones[-1].index
                    ckpts_wsm: list[tuple[str, str, bool, float | None]] = [
                        (
                            "wsm_live",
                            str(local_wsm_final / f"step_{wp.total_steps:08d}"),
                            False,
                            live_ref,
                        )
                    ]
                    for tag, _curve, _reproj in ALL_WSM_VARIANTS:
                        win_name = f"m{m5_idx}_{tag}"
                        ckpts_wsm.append(
                            (
                                f"wsm_{tag}",
                                str(
                                    local_wsm_final
                                    / "merged"
                                    / f"{win_name}_step_{wp.total_steps:08d}"
                                ),
                                True,
                                merged_ref.get(win_name),
                            )
                        )
                    wsm_pw_rep, wsm_pw_st = _score_local_checkpoints_per_window(
                        run_spec=run_spec,
                        parallel=parallel,
                        backend=backend,
                        val_cfg=val_phase2,
                        checkpoints=ckpts_wsm,
                        local_out_dir=local_pw_dir,
                        s3_out_prefix=outputs_root,
                        device=device,
                        rank=rank,
                    )
                    pw_reports.update(wsm_pw_rep)
                    pw_stats.update(wsm_pw_st)

                if dist.is_initialized():
                    dist.barrier()
                if rank == 0:
                    shutil.rmtree(local_wsm_final, ignore_errors=True)

            # --- Phase 3: WSD 0.8T -> T cooldown from exact 0.8T S3 checkpoint ---
            if args.mode in ("paired", "wsd"):
                if rank == 0:
                    shutil.rmtree(local_wsd_final, ignore_errors=True)
                if dist.is_initialized():
                    dist.barrier()

                cfg3 = TrainRunConfig(
                    model_spec=wp.model_spec,
                    data_prefix=args.data_prefix,
                    metrics_path=metrics_wsd_path,
                    parallel=parallel,
                    backend=backend,
                    optimizer=run_spec.optimizer,
                    checkpoint=CheckpointConfig(
                        temporary_root=wsd_tail_preempt,
                        temporary_every=0,
                        temporary_keep=2,
                        permanent_root=str(local_wsd_final),
                        permanent_every=0,
                        save_final=True,
                        init_from=branch_ckpt_uri,
                    ),
                    validation=val_phase3,
                    seq_len=PINNED_SEQ_LEN,
                    global_batch_size=args.global_batch_size,
                    grad_accum_steps=args.grad_accum_steps,
                    total_steps=wp.total_steps,
                    repeat_weight=PINNED_REPEAT_WEIGHT,
                    lr_schedule=run_spec.wsd_schedule,
                    merge_windows=(),
                    seed=PINNED_SEED,
                    bf16=True,
                    record_replay_fingerprints=args.record_replay_fingerprints,
                    require_pinned_export=args.require_pinned_export,
                    enable_wandb=args.enable_wandb,
                    wandb_run_name=wandb_wsd_id,
                    wandb_run_id=wandb_wsd_id,
                    wandb_api_key=wandb_api_key,
                    git_sha=git_sha,
                    gpu_type=gpu_type,
                )
                phase3_res = run_training(cfg3)
                if phase3_res["preempted"]:
                    if rank == 0:
                        print(
                            f"[{run_key}] Preempted during Phase 3 at step {phase3_res['final_step']}; exiting with code {PREEMPT_EXIT_CODE}.",
                            flush=True,
                        )
                    return PREEMPT_EXIT_CODE

                if not args.skip_per_window_eval:
                    wsd_ref = (
                        float(phase3_res["live_evals"][-1]["report"]["phase1_loss"])
                        if phase3_res["live_evals"]
                        else None
                    )
                    wsd_pw_rep, wsd_pw_st = _score_local_checkpoints_per_window(
                        run_spec=run_spec,
                        parallel=parallel,
                        backend=backend,
                        val_cfg=val_phase3,
                        checkpoints=[
                            (
                                "wsd_final",
                                str(local_wsd_final / f"step_{wp.total_steps:08d}"),
                                False,
                                wsd_ref,
                            )
                        ],
                        local_out_dir=local_pw_dir,
                        s3_out_prefix=outputs_root,
                        device=device,
                        rank=rank,
                    )
                    pw_reports.update(wsd_pw_rep)
                    pw_stats.update(wsd_pw_st)

                if dist.is_initialized():
                    dist.barrier()
                if rank == 0:
                    shutil.rmtree(local_wsd_final, ignore_errors=True)

            if rank == 0:
                # Verify exact replay data-stream match between Phase 2 (WSM tail) and Phase 3 (WSD tail) when requested.
                tail_stream_match: dict[str, Any] | None = None
                if (
                    args.record_replay_fingerprints
                    and phase2_res is not None
                    and phase3_res is not None
                ):
                    fp2 = phase2_res["replay_fingerprints"]
                    fp3 = phase3_res["replay_fingerprints"]
                    exact = fp2 == fp3 and len(fp2) > 0
                    tail_stream_match = {
                        "wsm_tail_fingerprints": len(fp2),
                        "wsd_tail_fingerprints": len(fp3),
                        "exact_match": exact,
                    }
                    if not exact:
                        raise RuntimeError(
                            "Phase 2 (WSM tail) and Phase 3 (WSD tail) data stream fingerprints diverged!"
                        )

                # Compute within-run paired WSM-vs-WSD and variant-vs-live SEs.
                within_run_paired_se: dict[str, dict[str, Any]] = {}
                if "wsd_final" in pw_stats:
                    for key in ("wsm_live", *(f"wsm_{t}" for t, _, _ in ALL_WSM_VARIANTS)):
                        if key in pw_stats:
                            comp = compute_stratified_paired_se(
                                pw_stats[key], pw_stats["wsd_final"]
                            )
                            within_run_paired_se[f"{key}_vs_wsd"] = asdict(comp)
                if "wsm_live" in pw_stats:
                    for t, _, _ in ALL_WSM_VARIANTS:
                        key = f"wsm_{t}"
                        if key in pw_stats:
                            comp = compute_stratified_paired_se(
                                pw_stats[key], pw_stats["wsm_live"]
                            )
                            within_run_paired_se[f"{key}_vs_live"] = asdict(comp)

                wandb_verify: dict[str, Any] = {}
                if args.verify_wandb_history and args.enable_wandb:
                    if phase2_res and phase2_res.get("wandb_run_path"):
                        wandb_verify["wsm"] = verify_wandb_online_history(
                            run_path=str(phase2_res["wandb_run_path"]),
                            metrics_path=metrics_wsm_path,
                            api_key=wandb_api_key,
                        )
                    if phase3_res and phase3_res.get("wandb_run_path"):
                        wandb_verify["wsd"] = verify_wandb_online_history(
                            run_path=str(phase3_res["wandb_run_path"]),
                            metrics_path=metrics_wsd_path,
                            api_key=wandb_api_key,
                        )

                if args.mode in ("paired", "wsm") and phase1_res is None:
                    raise RuntimeError(
                        f"Missing phase1_wsm receipt at completion of {args.mode} run {run_key!r}"
                    )

                receipt: dict[str, Any] = {
                    "schema_version": "issue-626-v1",
                    "run_key": run_key,
                    "mode": args.mode,
                    "attempt_tag": args.attempt_tag,
                    "git_sha": git_sha,
                    "staged_lock_sha256": lock_sha,
                    "staged_source_sha256": source_sha,
                    "gpu_type": gpu_type,
                    "world_size": world_size,
                    "parallel": asdict(parallel),
                    "global_batch_size": args.global_batch_size,
                    "grad_accum_steps": args.grad_accum_steps,
                    "activation_checkpointing": args.activation_checkpointing,
                    "eval_batch_size": args.eval_batch_size,
                    "max_val_windows_per_stratum": args.max_val_windows_per_stratum,
                    "data_prefix": args.data_prefix,
                    "val_prefix": args.val_prefix,
                    "branch_ckpt_uri": branch_ckpt_uri,
                    "outputs_root": outputs_root,
                    "wall_seconds": time.perf_counter() - t_job_start,
                    "model": {
                        **asdict(wp.model_spec),
                        "active_params": wp.flop_breakdown.census.active_params,
                        "total_params": wp.flop_breakdown.census.total_params,
                        "dense_equiv_params": wp.flop_breakdown.census.dense_equiv_params,
                        "train_flops_per_token": wp.flop_breakdown.train_flops_per_token,
                        "fwd_flops_per_token": wp.flop_breakdown.fwd_flops_per_token,
                        "ssd_fraction": wp.flop_breakdown.ssd_fraction,
                    },
                    "schedule": {
                        "total_steps": wp.total_steps,
                        "branch_step": wp.branch_step,
                        "warmup_steps": wp.warmup_steps,
                        "total_tokens": wp.total_tokens,
                        "total_flops": wp.total_flops,
                        "prior_muonh_lr": wp.prior_muonh_lr,
                        "lr_multiplier": run_spec.lr_multiplier,
                        "muonh_lr": run_spec.muonh_lr,
                        "adam_lr": run_spec.adam_lr,
                        "beta1": run_spec.optimizer.beta1,
                        "beta2": run_spec.optimizer.beta2,
                        "epsilon": run_spec.optimizer.epsilon,
                        "momentum": run_spec.optimizer.momentum,
                        "max_grad_norm": run_spec.optimizer.max_grad_norm,
                        "milestones": [asdict(m) for m in wp.milestones],
                    },
                    "phase1_wsm": strip_large_run_fields(phase1_res),
                    "phase2_wsm_tail": strip_large_run_fields(phase2_res),
                    "phase3_wsd_tail": strip_large_run_fields(phase3_res),
                    "per_window_verification": pw_reports,
                    "within_run_paired_se": within_run_paired_se,
                    "tail_stream_match": tail_stream_match,
                    "wsm_telemetry": summarize_metrics_jsonl(metrics_wsm_path),
                    "wsd_telemetry": summarize_metrics_jsonl(metrics_wsd_path),
                    "wandb_verification": wandb_verify,
                }

                local_receipt = local_work_dir / "result.json"
                local_receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
                _write_json_to_uri(receipt, f"{outputs_root}/result.json")
                if metrics_wsm_path.is_file():
                    _upload_file_to_s3(metrics_wsm_path, f"{outputs_root}/metrics_wsm.jsonl")
                if metrics_wsd_path.is_file():
                    _upload_file_to_s3(metrics_wsd_path, f"{outputs_root}/metrics_wsd.jsonl")
                if args.local_receipt_out:
                    out_p = Path(args.local_receipt_out)
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(local_receipt, out_p)

                wsm_final_losses = {
                    e["window"]: round(float(e["report"]["phase1_loss"]), 5)
                    for e in (phase2_res["merged_evals"] if phase2_res else [])
                }
                wsd_final_loss = (
                    round(float(phase3_res["live_evals"][-1]["report"]["phase1_loss"]), 5)
                    if phase3_res and phase3_res["live_evals"]
                    else None
                )
                print(
                    f"PROBE_COMPLETE run={run_key} wall={receipt['wall_seconds']:.1f}s "
                    f"wsm_m5={wsm_final_losses} wsd={wsd_final_loss} outputs={outputs_root}",
                    flush=True,
                )
        finally:
            if dist.is_initialized():
                dist.barrier()
            if rank == 0:
                shutil.rmtree(local_work_dir, ignore_errors=True)
        return 0
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Issue #626 scaling probe runner")
    parser.add_argument(
        "--mode",
        choices=("paired", "wsm", "wsd", "size_bench"),
        default="paired",
    )
    parser.add_argument("--hidden-size", type=int, required=True)
    parser.add_argument("--lr-multiplier", type=float, default=1.0)
    parser.add_argument("--ep", type=int, default=1)
    parser.add_argument("--global-batch-size", type=int, default=PINNED_GLOBAL_BATCH_SIZE)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--max-val-windows-per-stratum", type=int, default=None)
    parser.add_argument("--total-steps-override", type=int, default=None)
    parser.add_argument("--num-milestones", type=int, default=5)
    parser.add_argument("--snapshots-per-window", type=int, default=20)
    parser.add_argument("--data-prefix", default=PINNED_PHASE1_DATA_PREFIX)
    parser.add_argument("--val-prefix", default=PINNED_DECONTAM_VAL_PREFIX)
    parser.add_argument(
        "--s3-scratch-root",
        default="s3://marin-us-east-08a/tmp/ttl=1d/mdna2-issue626/dev",
    )
    parser.add_argument("--enable-wandb", action="store_true")
    parser.add_argument("--wandb-prefix", default="mdna-exp626")
    parser.add_argument("--attempt-tag", default="r1")
    parser.add_argument("--record-replay-fingerprints", action="store_true")
    parser.add_argument("--require-pinned-export", action="store_true")
    parser.add_argument("--verify-wandb-history", action="store_true")
    parser.add_argument("--skip-per-window-eval", action="store_true")
    parser.add_argument("--local-receipt-out", default=None)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    raise SystemExit(run_probe_job(args))


if __name__ == "__main__":
    main()
