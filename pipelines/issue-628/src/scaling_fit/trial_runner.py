"""Single-trial training runner and pre-sweep verification checks for Issue #628."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sysconfig
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from marin_dna.backends.distributed import ParallelConfig
from marin_dna.backends.engine import BiMamba2MoeRuntime
from marin_dna.backends.ops import (
    BackendConfig,
    ConvBackendKind,
    MoeBackendKind,
    SsdBackendKind,
    TritonGroupedBlockOps,
)
from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
from marin_dna.models.bimamba_moe.flops import compute_flops
from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
from marin_dna.training.checkpoint_config import CheckpointConfig
from marin_dna.training.data import load_dataset_manifest, resolve_stratum_weights
from marin_dna.training.telemetry import build_run_metadata
from marin_dna.training.trainer import TrainRunConfig, run_training
from marin_dna.training.validation import (
    evaluate_decontaminated_mlm,
    load_decontaminated_validation_dataset,
)
from marin_dna.training.validation_config import ValidationConfig

from scaling_fit.search_space import (
    PINNED_D_REF,
    PINNED_DATA_PREFIX,
    PINNED_EVAL_SEED,
    PINNED_GBS_REF,
    PINNED_NODE_RG_CACHE_DIR,
    PINNED_REPEAT_WEIGHT,
    PINNED_SEED,
    PINNED_SEQ_LEN,
    PINNED_VAL_PREFIX,
    TrialSpec,
    build_model_spec_with_init_mult,
    build_stage1_trial_spec,
    to_merge_window_configs,
)

PREEMPT_EXIT_CODE = 75
VAL_PARITY_TOLERANCE = 1e-5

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
    """Summarize stability tripwires, throughput, and WSM validation losses from metrics.jsonl."""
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


def run_trial_spec(
    spec: TrialSpec,
    *,
    work_dir: Path,
    ep: int = 1,
    manage_process_group: bool = True,
) -> int:
    """Execute one TrialSpec using unmodified run_training(..., enable_wandb=False)."""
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
        summary_path = work_dir / "run_output.json"

        model_spec = spec.model_spec()
        optimizer_cfg = spec.optimizer_config()
        lr_schedule_cfg = spec.lr_schedule_config()
        merge_windows = (
            to_merge_window_configs(spec.horizons)
            if spec.lr_schedule_kind == "wsm"
            else ()
        )
        parallel = ParallelConfig(dp=world_size, cp=1, ep=ep)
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
            init_from=spec.init_from,
        )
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

        if rank == 0:
            flops = compute_flops(model_spec)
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
                optimizer=optimizer_cfg,
                seq_len=spec.seq_len,
                global_batch_tokens=spec.tokens_per_batch,
                total_steps=spec.total_steps,
                lr_schedule=lr_schedule_cfg,
                merge_windows=merge_windows,
                checkpoint=checkpoint_cfg,
                git_sha=git_sha,
                gpu_type=gpu_type,
                world_size=world_size,
                repeat_weight=spec.repeat_weight,
                validation=val_cfg,
                seed=spec.seed,
                grad_accum_steps=spec.grad_accum_steps,
                data_prefix=spec.data_prefix,
                stratum_weights=resolved_weights,
            )
            metadata["exp628"] = {
                "trial_id": spec.trial_id,
                "stage": spec.stage,
                "attempt": spec.attempt,
                "wandb_run_id": spec.wandb_run_id,
                "init_scale_mult": spec.init_scale_mult,
                "adam_to_muon_ratio": spec.adam_to_muon_ratio,
                "unit_coords": list(spec.unit_coords) if spec.unit_coords is not None else None,
                "tags": spec.tags,
            }
            metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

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
            git_sha=git_sha,
            gpu_type=gpu_type,
            max_steps_this_invocation=spec.max_steps_this_invocation,
        )

        t0 = time.perf_counter()
        result = run_training(train_cfg)
        wall = time.perf_counter() - t0

        if rank == 0:
            stripped = {
                k: v
                for k, v in result.items()
                if k not in ("replay_fingerprints", "post_scatter_fingerprints")
            }
            metrics_summary = summarize_metrics_jsonl(metrics_path)
            payload = {
                "trial_id": spec.trial_id,
                "stage": spec.stage,
                "attempt": spec.attempt,
                "wandb_run_id": spec.wandb_run_id,
                "wall_seconds": wall,
                "preempted": bool(result.get("preempted", False)),
                "final_step": int(result.get("final_step", 0)),
                "total_tokens": int(result.get("total_tokens", 0)),
                "total_flops": float(result.get("total_flops", 0.0)),
                "grouped_mm_calls": int(result.get("grouped_mm_calls", 0)),
                "metrics_summary": metrics_summary,
                "train_result": stripped,
            }
            summary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        if bool(result.get("preempted", False)):
            return PREEMPT_EXIT_CODE
        return 0
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


def run_val_parity_check(
    *,
    hidden_size: int = PINNED_D_REF,
    batch_a: int = 8,
    batch_b: int = 32,
    max_windows_per_stratum: int | None = None,
    val_prefix: str = PINNED_VAL_PREFIX,
    tolerance: float = VAL_PARITY_TOLERANCE,
) -> dict[str, Any]:
    """Verify ValidationConfig.batch_size=32 matches batch_size=8 within <= 1e-5."""
    ensure_python_include_path()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(PINNED_SEED)
    model_spec = build_model_spec_with_init_mult(hidden_size, init_scale_mult=1.0)
    model = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(model_spec)).to(
        device=device, dtype=torch.float32
    )
    backend = BackendConfig(
        ssd=SsdBackendKind.TRITON,
        moe=MoeBackendKind.GROUPED_MM,
        conv=ConvBackendKind.TRITON,
    )
    runtime = BiMamba2MoeRuntime(model, block_ops=TritonGroupedBlockOps(backend))
    val_cfg = ValidationConfig(
        data_prefix=val_prefix,
        eval_seed=PINNED_EVAL_SEED,
        repeat_weight=PINNED_REPEAT_WEIGHT,
        max_windows_per_stratum=max_windows_per_stratum,
        batch_size=batch_a,
    )
    dataset = load_decontaminated_validation_dataset(val_cfg)

    rep_a = evaluate_decontaminated_mlm(
        runtime,
        dataset,
        repeat_weight=PINNED_REPEAT_WEIGHT,
        batch_size=batch_a,
        bf16=True,
        device=device,
    )
    rep_b = evaluate_decontaminated_mlm(
        runtime,
        dataset,
        repeat_weight=PINNED_REPEAT_WEIGHT,
        batch_size=batch_b,
        bf16=True,
        device=device,
    )
    diff_weighted = abs(rep_a.phase1_loss - rep_b.phase1_loss)
    diff_unweighted = abs(rep_a.phase1_loss_unweighted - rep_b.phase1_loss_unweighted)
    max_stratum_diff = max(
        abs(rep_a.per_stratum_loss[s] - rep_b.per_stratum_loss[s])
        for s in rep_a.per_stratum_loss
    )
    passed = (diff_weighted <= tolerance) and (diff_unweighted <= tolerance)
    out = {
        "check": "val_batch_size_parity",
        "hidden_size": hidden_size,
        "batch_a": batch_a,
        "batch_b": batch_b,
        "num_windows": rep_a.num_windows,
        "loss_a": rep_a.phase1_loss,
        "loss_b": rep_b.phase1_loss,
        "abs_diff_weighted": diff_weighted,
        "loss_unweighted_a": rep_a.phase1_loss_unweighted,
        "loss_unweighted_b": rep_b.phase1_loss_unweighted,
        "abs_diff_unweighted": diff_unweighted,
        "max_stratum_abs_diff": max_stratum_diff,
        "duration_a_sec": rep_a.duration,
        "duration_b_sec": rep_b.duration,
        "speedup": rep_a.duration / max(rep_b.duration, 1e-6),
        "tolerance": tolerance,
        "passed": passed,
    }
    del runtime, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def run_throughput_bench(
    *,
    hidden_size: int = PINNED_D_REF,
    global_batch_size: int = PINNED_GBS_REF,
    grad_accum_options: tuple[int, ...] = (4, 2),
    steps: int = 30,
    data_prefix: str = PINNED_DATA_PREFIX,
) -> dict[str, Any]:
    """Benchmark 1x H100 throughput and peak HBM for Stage 1 (d=384, GBS=32) across GA options."""
    ensure_python_include_path()
    results: list[dict[str, Any]] = []
    for ga in grad_accum_options:
        with tempfile.TemporaryDirectory(prefix=f"exp628_bench_ga{ga}_") as tmp:
            tmp_dir = Path(tmp)
            spec = build_stage1_trial_spec(
                trial_id=f"bench_ga{ga}",
                unit_coords=[0.5] * 7,
                grad_accum_steps=ga,
                total_steps_override=steps,
                max_val_windows_per_stratum=16,
                stage="smoke",
            )
            # Run without val during pure step-time bench by overriding train_cfg directly.
            metrics_path = tmp_dir / "metrics.jsonl"
            model_spec = spec.model_spec()
            backend = BackendConfig(
                ssd=SsdBackendKind.TRITON,
                moe=MoeBackendKind.GROUPED_MM,
                conv=ConvBackendKind.TRITON,
            )
            cfg = TrainRunConfig(
                model_spec=model_spec,
                metrics_path=metrics_path,
                data_prefix=data_prefix,
                parallel=ParallelConfig(dp=1, cp=1, ep=1),
                backend=backend,
                optimizer=spec.optimizer_config(),
                checkpoint=CheckpointConfig(),
                validation=None,
                seq_len=PINNED_SEQ_LEN,
                global_batch_size=global_batch_size,
                grad_accum_steps=ga,
                total_steps=steps,
                repeat_weight=PINNED_REPEAT_WEIGHT,
                lr_schedule=spec.lr_schedule_config(),
                merge_windows=(),
                seed=PINNED_SEED,
                data_cache_dir=PINNED_NODE_RG_CACHE_DIR,
                data_cache_max_bytes=24 * 1024 * 1024 * 1024,
                bf16=True,
                enable_wandb=False,
                git_sha=os.environ.get("MARIN_GIT_SHA", "unknown"),
                gpu_type=(
                    torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
                ),
            )
            try:
                res = run_training(cfg)
                ms = summarize_metrics_jsonl(metrics_path)
                steady_dur = (
                    ms["summary"].get("throughput/duration", {}).get("steady_median", 0.0)
                )
                steady_tps = (
                    ms["summary"]
                    .get("throughput/tokens_per_second", {})
                    .get("steady_mean", 0.0)
                )
                steady_mfu = (
                    ms["summary"].get("throughput/mfu", {}).get("steady_mean", 0.0)
                )
                peak_mem = (
                    ms["summary"].get("system/peak_mem_gb", {}).get("max", 0.0)
                )
                est_hours_3p5b = (13351 * steady_dur) / 3600.0
                results.append(
                    {
                        "grad_accum_steps": ga,
                        "micro_batch_size": global_batch_size // ga,
                        "status": "ok",
                        "steady_step_sec": steady_dur,
                        "steady_tokens_per_sec": steady_tps,
                        "steady_mfu_percent": steady_mfu,
                        "peak_mem_gb": peak_mem,
                        "grouped_mm_calls": int(res.get("grouped_mm_calls", 0)),
                        "est_stage1_train_hours": est_hours_3p5b,
                    }
                )
            except torch.cuda.OutOfMemoryError as exc:
                results.append(
                    {
                        "grad_accum_steps": ga,
                        "micro_batch_size": global_batch_size // ga,
                        "status": "oom",
                        "error": str(exc),
                    }
                )
            finally:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    return {
        "check": "stage1_throughput_bench",
        "hidden_size": hidden_size,
        "global_batch_size": global_batch_size,
        "steps": steps,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Issue #628 single-trial runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("--spec-json", required=True, type=Path)
    p_run.add_argument("--work-dir", required=True, type=Path)
    p_run.add_argument("--ep", type=int, default=1)

    p_val = sub.add_parser("val-parity")
    p_val.add_argument("--hidden-size", type=int, default=PINNED_D_REF)
    p_val.add_argument("--batch-a", type=int, default=8)
    p_val.add_argument("--batch-b", type=int, default=32)
    p_val.add_argument("--max-windows-per-stratum", type=int, default=None)
    p_val.add_argument("--out-json", type=Path, default=None)

    p_bench = sub.add_parser("throughput-bench")
    p_bench.add_argument("--hidden-size", type=int, default=PINNED_D_REF)
    p_bench.add_argument("--global-batch-size", type=int, default=PINNED_GBS_REF)
    p_bench.add_argument("--grad-accum", type=int, nargs="+", default=[4, 2])
    p_bench.add_argument("--steps", type=int, default=30)
    p_bench.add_argument("--out-json", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "run":
        raw = json.loads(args.spec_json.read_text(encoding="utf-8"))
        spec = TrialSpec.from_dict(raw)
        raise SystemExit(run_trial_spec(spec, work_dir=args.work_dir, ep=args.ep))

    if args.cmd == "val-parity":
        out = run_val_parity_check(
            hidden_size=args.hidden_size,
            batch_a=args.batch_a,
            batch_b=args.batch_b,
            max_windows_per_stratum=args.max_windows_per_stratum,
        )
        print("VAL_PARITY_JSON:" + json.dumps(out), flush=True)
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        raise SystemExit(0 if out["passed"] else 1)

    if args.cmd == "throughput-bench":
        out = run_throughput_bench(
            hidden_size=args.hidden_size,
            global_batch_size=args.global_batch_size,
            grad_accum_options=tuple(args.grad_accum),
            steps=args.steps,
        )
        print("THROUGHPUT_BENCH_JSON:" + json.dumps(out), flush=True)
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        raise SystemExit(0)


if __name__ == "__main__":
    main()
