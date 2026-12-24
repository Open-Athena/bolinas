"""Stage 3 held-out larger-width transfer validation runner (d=512, 768, 1024 + WSD + ratio)."""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from scaling_fit.s3_bus import BusClient
from scaling_fit.search_space import (
    PINNED_SEQ_LEN,
    PINNED_WARMUP_FRACTION,
    PINNED_WSD_MIN_LR_RATIO,
    MergeHorizonSpec,
    Stage1Hyperparams,
    TrialSpec,
    scale_beta2,
    scale_epsilon,
)
from scaling_fit.trial_runner import (
    PREEMPT_EXIT_CODE,
    ensure_python_include_path,
    run_trial_spec,
    summarize_metrics_jsonl,
)


def build_stage3_trial_spec(
    *,
    trial_id: str,
    hidden_size: int,
    tokens: int,
    global_batch_size: int,
    muonh_lr: float,
    calibrated: Stage1Hyperparams,
    hold_epsilon_constant: bool,
    constant_epsilon: float = 1e-8,
    adam_to_muon_ratio_override: float | None = None,
    grad_accum_steps: int = 1,
    attempt: int = 1,
    lr_schedule_kind: str = "wsm",
    init_from: str | None = None,
    temporary_ckpt_root: str | None = None,
    temporary_every: int = 2000,
    max_steps_this_invocation: int | None = None,
    tags: dict[str, Any] | None = None,
) -> TrialSpec:
    """Build one Stage 3 held-out width WSM or paired WSD cooldown TrialSpec."""
    tpb = global_batch_size * PINNED_SEQ_LEN
    total_steps = max(1, round(float(tokens) / float(tpb)))
    warmup_steps = max(1, round(PINNED_WARMUP_FRACTION * total_steps))
    branch_step = round(0.80 * total_steps)
    win_steps = total_steps - branch_step
    snap_every = max(1, win_steps // 20)
    horizon_tag = f"{tokens // 1_000_000_000}p0b"
    horizon = MergeHorizonSpec(
        name=horizon_tag,
        target_step=total_steps,
        window_steps=win_steps,
        snapshot_every=snap_every,
        tokens=total_steps * tpb,
    )
    ratio = (
        float(adam_to_muon_ratio_override)
        if adam_to_muon_ratio_override is not None
        else calibrated.adam_to_muon_ratio
    )
    beta2 = scale_beta2(calibrated.beta2, tpb)
    eps = (
        constant_epsilon
        if hold_epsilon_constant
        else scale_epsilon(calibrated.epsilon, total_steps, hold_constant=False)
    )
    is_wsd = lr_schedule_kind == "wsd"
    return TrialSpec(
        trial_id=trial_id,
        stage="s3",
        attempt=attempt,
        hidden_size=hidden_size,
        global_batch_size=global_batch_size,
        grad_accum_steps=grad_accum_steps,
        seq_len=PINNED_SEQ_LEN,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        muonh_lr=muonh_lr,
        adam_to_muon_ratio=ratio,
        beta1=calibrated.beta1,
        beta2=beta2,
        epsilon=eps,
        muon_momentum=calibrated.muon_momentum,
        init_scale_mult=calibrated.init_scale_mult,
        horizons=(horizon,) if not is_wsd else (),
        primary_horizon=horizon_tag if not is_wsd else "wsd_final",
        data_cache_max_bytes=48 * 1024 * 1024 * 1024,
        lr_schedule_kind=lr_schedule_kind,
        decay_steps=win_steps if is_wsd else None,
        decay_curve="1-sqrt" if is_wsd else None,
        min_lr_ratio=PINNED_WSD_MIN_LR_RATIO if is_wsd else None,
        temporary_ckpt_root=temporary_ckpt_root,
        temporary_every=temporary_every if temporary_ckpt_root else 0,
        temporary_keep=2,
        init_from=init_from,
        max_steps_this_invocation=max_steps_this_invocation,
        eval_final_live=is_wsd,
        tags=tags,
    )


def execute_stage3_bus_job(
    *,
    bus_root: str,
    spec_rel_path: str,
    ep: int = 8,
    save_branch80_uri: str | None = None,
) -> int:
    """Run one Stage 3 multi-GPU job (optionally saving a 0.8T branch checkpoint) and publish to S3 bus."""
    ensure_python_include_path()
    bus = BusClient(bus_root)
    raw = bus.read_json(spec_rel_path)
    if raw is None:
        raise FileNotFoundError(f"Stage 3 spec not found on bus: {spec_rel_path}")
    spec = TrialSpec.from_dict(raw)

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
    work_dir = Path(tempfile.gettempdir()) / f"mdna_exp628_s3_{spec.trial_id}"
    if rank == 0:
        work_dir.mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    t0 = time.perf_counter()
    branch_ckpt_uri: str | None = None
    try:
        if save_branch80_uri is not None and spec.lr_schedule_kind == "wsm":
            # Phase 1: train 0 -> 0.8T saving disposable branch80 checkpoint on S3 (tmp/ttl=1d/).
            branch_step = round(0.80 * spec.total_steps)
            d1 = spec.to_dict()
            d1["temporary_ckpt_root"] = save_branch80_uri
            d1["temporary_every"] = branch_step
            d1["temporary_keep"] = 1
            d1["max_steps_this_invocation"] = branch_step
            d1["horizons"] = []
            spec_p1 = TrialSpec.from_dict(d1)
            rc1 = run_trial_spec(
                spec_p1, work_dir=work_dir / "phase1", ep=ep, manage_process_group=False
            )
            if rc1 != 0:
                return rc1
            branch_ckpt_uri = f"{save_branch80_uri.rstrip('/')}/step_{branch_step:08d}"
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()
            if dist.is_initialized():
                dist.barrier()

            # Phase 2: resume from 0.8T branch checkpoint -> T with 20% mean WSM merge window.
            d2 = spec.to_dict()
            d2["init_from"] = branch_ckpt_uri
            spec_p2 = TrialSpec.from_dict(d2)
            rc = run_trial_spec(
                spec_p2, work_dir=work_dir / "phase2", ep=ep, manage_process_group=False
            )
            active_dir = work_dir / "phase2"
        else:
            rc = run_trial_spec(spec, work_dir=work_dir, ep=ep, manage_process_group=False)
            active_dir = work_dir

        wall = time.perf_counter() - t0
        if rank == 0:
            # Combine phase1 + phase2 metrics.jsonl if split into 2 phases.
            metrics_path = active_dir / "metrics.jsonl"
            if save_branch80_uri is not None and (work_dir / "phase1" / "metrics.jsonl").is_file():
                merged_metrics = work_dir / "metrics_combined.jsonl"
                with merged_metrics.open("w", encoding="utf-8") as out_fh:
                    for part in (work_dir / "phase1" / "metrics.jsonl", metrics_path):
                        if part.is_file():
                            out_fh.write(part.read_text(encoding="utf-8"))
                metrics_path = merged_metrics

            metadata_path = active_dir / "metadata.json"
            metrics_summary = summarize_metrics_jsonl(metrics_path)
            metrics_uri = (
                bus.upload_file(metrics_path, f"runs/{spec.trial_id}/metrics.jsonl")
                if metrics_path.is_file()
                else None
            )
            metadata_uri = (
                bus.upload_file(metadata_path, f"runs/{spec.trial_id}/metadata.json")
                if metadata_path.is_file()
                else None
            )

            val_wsm = metrics_summary.get("val_wsm", {})
            val_live = metrics_summary.get("val_live", {})
            if spec.lr_schedule_kind == "wsd":
                p_loss = val_live.get("loss")
                p_unw = val_live.get("loss_unweighted")
            else:
                h_dict = val_wsm.get(spec.primary_horizon, {})
                p_loss = h_dict.get("loss")
                p_unw = h_dict.get("loss_unweighted")

            status = (
                "completed"
                if rc == 0
                else ("preempted" if rc == PREEMPT_EXIT_CODE else "failed")
            )
            if status == "completed" and not isinstance(p_loss, (int, float)):
                status = "failed"

            result_payload = {
                "trial_id": spec.trial_id,
                "stage": "s3",
                "attempt": spec.attempt,
                "wandb_run_id": spec.wandb_run_id,
                "status": status,
                "reason": "ok" if status == "completed" else f"rc={rc}",
                "return_code": rc,
                "wall_seconds": round(wall, 2),
                "primary_horizon": spec.primary_horizon,
                "primary_loss": p_loss,
                "primary_loss_unweighted": p_unw,
                "val_wsm": val_wsm,
                "val_live": val_live,
                "tripwire_summary": metrics_summary.get("summary", {}),
                "branch80_ckpt_uri": branch_ckpt_uri,
                "metrics_uri": metrics_uri,
                "metadata_uri": metadata_uri,
                "trial_spec": spec.to_dict(),
                "finished_at": time.time(),
            }
            bus.write_result(spec.trial_id, result_payload)
            shutil.rmtree(work_dir, ignore_errors=True)
        return rc
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 multi-GPU held-out runner")
    parser.add_argument("--bus-root", required=True)
    parser.add_argument("--spec-rel", required=True)
    parser.add_argument("--ep", type=int, default=8)
    parser.add_argument("--save-branch80-uri", default=None)
    args = parser.parse_args()
    raise SystemExit(
        execute_stage3_bus_job(
            bus_root=args.bus_root,
            spec_rel_path=args.spec_rel,
            ep=args.ep,
            save_branch80_uri=args.save_branch80_uri,
        )
    )


if __name__ == "__main__":
    main()
