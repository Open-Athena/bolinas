"""End-to-end distributed training loop for Bi-Mamba-2 MoE."""

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from marin_dna.backends.distributed import (
    ParallelConfig,
    ParallelMesh,
    build_parallel_mesh,
)
from marin_dna.backends.engine import (
    BiMamba2MoeRuntime,
    apply_activation_checkpointing,
    apply_fsdp2,
    sync_ep_cp_expert_grads,
    sync_qb_biases,
)
from marin_dna.backends.ops import (
    BackendConfig,
    BlockOps,
    ConvBackendKind,
    MoeBackendKind,
    ReferenceBlockOps,
    SsdBackendKind,
    TritonGroupedBlockOps,
)
from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
from marin_dna.models.bimamba_moe.flops import compute_flops
from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
from marin_dna.training.checkpoint_config import (
    CheckpointConfig,
    CheckpointTier,
    plan_step_checkpoint_tier,
)
from marin_dna.training.checkpointing import (
    CheckpointCommit,
    SigtermPreemptionFlag,
    StepHangWatchdog,
    TrainingStateful,
    load_dcp_checkpoint,
    save_dcp_checkpoint,
    select_resume_checkpoint,
)
from marin_dna.training.data import (
    DeterministicParquetSampler,
    load_dataset_manifest,
)
from marin_dna.training.optimizers import (
    HyperballOptimizerConfig,
    MarinHyperballOptimizer,
    clip_grad_norm_distributed,
    lr_schedule_multiplier,
)
from marin_dna.training.telemetry import (
    MetricsTracker,
    build_run_metadata,
    compute_step_metrics,
)


@dataclass(frozen=True)
class TrainRunConfig:
    """Explicit training run configuration (all runtime/parallel/IO flags live here)."""

    model_spec: BiMamba2MoeSpec
    data_prefix: str
    metrics_path: Path
    parallel: ParallelConfig = field(default_factory=ParallelConfig)
    backend: BackendConfig = field(default_factory=BackendConfig)
    optimizer: HyperballOptimizerConfig = field(
        default_factory=HyperballOptimizerConfig
    )
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)

    seq_len: int = 8192
    global_batch_size: int = 8
    total_steps: int = 100
    warmup_fraction: float = 0.01
    min_lr_ratio: float = 0.05
    lr_schedule: str = "linear"
    seed: int = 42
    steps_per_shard: int = 1
    startup_timeout_seconds: float = 600.0
    step_timeout_seconds: float = 300.0
    bf16: bool = True
    deterministic_debug: bool = False
    record_replay_fingerprints: bool = False
    validate_dataset_schema: bool = True
    require_pinned_export: bool = False

    enable_wandb: bool = False
    wandb_entity: str = "eric-czech"
    wandb_project: str = "marin-dna-2"
    wandb_run_name: str | None = None
    wandb_run_id: str | None = None
    wandb_api_key: str | None = None
    git_sha: str = "unknown"
    gpu_type: str = "unknown"
    max_steps_this_invocation: int | None = None


def _build_block_ops(cfg: BackendConfig) -> BlockOps:
    if (
        cfg.ssd == SsdBackendKind.REFERENCE
        and cfg.moe == MoeBackendKind.REFERENCE
        and cfg.conv == ConvBackendKind.REFERENCE
    ):
        return ReferenceBlockOps()
    return TritonGroupedBlockOps(cfg)


def _warmup_triton_cp_kernels(
    *,
    block_ops: BlockOps,
    cfg: TrainRunConfig,
    local_batch_size: int,
    local_seq_len: int,
    device: torch.device,
) -> None:
    """Pre-compile and autotune Triton SSD/norm/conv kernels concurrently before CP P2P."""
    from marin_dna.backends._triton_ssd.layernorm_gated import rmsnorm_fn
    from marin_dna.backends._triton_ssd.ssd_combined import mamba_chunk_scan_combined

    w_h = cfg.model_spec.num_heads
    w_p = cfg.model_spec.head_dim
    w_g = cfg.model_spec.ngroups
    w_n = cfg.model_spec.d_state
    w_q = cfg.model_spec.chunk_size
    w_d_inner = w_h * w_p
    conv_dim = w_d_inner + 2 * w_g * w_n
    d_conv = cfg.model_spec.d_conv

    for has_init, need_final_grad in ((False, True), (True, True), (True, False)):
        wx = torch.randn(
            local_batch_size,
            local_seq_len,
            w_h,
            w_p,
            device=device,
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        wdt = torch.randn(
            local_batch_size,
            local_seq_len,
            w_h,
            device=device,
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        wA = -torch.ones(w_h, device=device, dtype=torch.float32, requires_grad=True)
        wB = torch.randn(
            local_batch_size,
            local_seq_len,
            w_g,
            w_n,
            device=device,
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        wC = torch.randn(
            local_batch_size,
            local_seq_len,
            w_g,
            w_n,
            device=device,
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        wD = torch.ones(w_h, device=device, dtype=torch.bfloat16, requires_grad=True)
        wdt_bias = torch.zeros(
            w_h, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        winit = (
            torch.zeros(
                local_batch_size,
                w_h,
                w_p,
                w_n,
                device=device,
                dtype=torch.float32,
                requires_grad=True,
            )
            if has_init
            else None
        )
        wy, wf = mamba_chunk_scan_combined(
            wx,
            wdt,
            wA,
            wB,
            wC,
            chunk_size=w_q,
            D=wD,
            dt_bias=wdt_bias,
            dt_softplus=True,
            initial_states=winit,
            return_final_states=True,
        )
        loss = wy.sum() + wf.sum() if need_final_grad else wy.sum()
        loss.backward()

    wx_n = torch.randn(
        local_batch_size,
        local_seq_len,
        w_d_inner,
        device=device,
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    wz_n = torch.randn(
        local_batch_size,
        local_seq_len,
        w_d_inner,
        device=device,
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    ww_n = torch.ones(
        w_d_inner, device=device, dtype=torch.bfloat16, requires_grad=True
    )
    wy_n = rmsnorm_fn(
        wx_n,
        ww_n,
        None,
        z=wz_n,
        eps=cfg.model_spec.rms_norm_eps,
        norm_before_gate=cfg.model_spec.norm_before_gate,
    )
    wy_n.sum().backward()

    for use_halo in (False, True):
        wx_c = torch.randn(
            local_batch_size,
            local_seq_len,
            conv_dim,
            device=device,
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        ww_c = torch.randn(
            conv_dim, 1, d_conv, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        wb_c = (
            torch.zeros(
                conv_dim, device=device, dtype=torch.bfloat16, requires_grad=True
            )
            if cfg.model_spec.conv_bias
            else None
        )
        whalo = (
            torch.randn(
                local_batch_size,
                d_conv - 1,
                conv_dim,
                device=device,
                dtype=torch.bfloat16,
                requires_grad=True,
            )
            if use_halo and d_conv > 1
            else None
        )
        wy_c = block_ops.causal_conv1d(wx_c, ww_c, wb_c, d_conv=d_conv, halo=whalo)
        wy_c.sum().backward()

    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    if dist.is_initialized():
        dist.barrier()


def batch_sample_fingerprint(
    *,
    input_ids_row: np.ndarray,
    labels_row: np.ndarray,
    is_lowercase_row: np.ndarray,
    is_rc: bool,
) -> str:
    """Compute a deterministic SHA-256 fingerprint of one consumed (step, sample_idx) example."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(input_ids_row, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(labels_row, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(is_lowercase_row, dtype=np.uint8).tobytes())
    h.update(b"\x01" if is_rc else b"\x00")
    return h.hexdigest()


def run_training(cfg: TrainRunConfig) -> dict[str, Any]:
    """Execute deterministic, preemption-safe Bi-Mamba-2 MoE training."""
    if cfg.global_batch_size % cfg.parallel.dp != 0:
        raise ValueError(
            f"global_batch_size ({cfg.global_batch_size}) must be divisible by dp ({cfg.parallel.dp})"
        )
    if cfg.seq_len % cfg.parallel.cp != 0:
        raise ValueError(
            f"seq_len ({cfg.seq_len}) must be divisible by cp ({cfg.parallel.cp})"
        )

    if cfg.deterministic_debug:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

    use_cuda = torch.cuda.is_available()
    device_type = "cuda" if use_cuda else "cpu"
    device = torch.device(device_type)

    parallel_mesh: ParallelMesh | None = None
    rank = 0
    world_size = 1
    if dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        if world_size > 1 or cfg.parallel.world_size > 1:
            parallel_mesh = build_parallel_mesh(cfg.parallel, device_type=device_type)
    elif cfg.parallel.world_size != 1:
        raise RuntimeError(
            f"ParallelConfig requires world_size={cfg.parallel.world_size}, "
            "but torch.distributed is not initialized"
        )

    dp_rank = parallel_mesh.dp_rank if parallel_mesh is not None else 0
    cp_rank = parallel_mesh.cp_rank if parallel_mesh is not None else 0
    local_batch_size = cfg.global_batch_size // cfg.parallel.dp
    local_seq_len = cfg.seq_len // cfg.parallel.cp

    startup_watchdog = StepHangWatchdog(cfg.startup_timeout_seconds)
    startup_watchdog.start()
    sampler: DeterministicParquetSampler | None = None
    tracker: MetricsTracker | None = None
    loaded_commit: CheckpointCommit | None = None
    loaded_tier: CheckpointTier | None = None
    step_watchdog: StepHangWatchdog | None = None

    try:
        torch.manual_seed(cfg.seed)
        hf_config = BiMamba2MoeConfig.from_spec(cfg.model_spec)
        # Keep FP32 master parameters and QB buffers; BF16 compute runs under autocast.
        model = BiMamba2MoeForMaskedLM(hf_config).to(device=device, dtype=torch.float32)

        if parallel_mesh is not None and (
            cfg.parallel.world_size > 1 or cfg.parallel.ep > 1
        ):
            param_dtype = torch.bfloat16 if (cfg.bf16 and use_cuda) else torch.float32
            apply_fsdp2(
                model,
                parallel_mesh,
                param_dtype=param_dtype,
                reduce_dtype=torch.float32,
                activation_checkpointing=cfg.backend.activation_checkpointing,
            )
        elif cfg.backend.activation_checkpointing:
            apply_activation_checkpointing(model)

        block_ops = _build_block_ops(cfg.backend)
        runtime = BiMamba2MoeRuntime(
            model,
            block_ops=block_ops,
            parallel_mesh=parallel_mesh,
            activation_checkpointing=cfg.backend.activation_checkpointing,
        )

        optimizer = MarinHyperballOptimizer(
            model.named_parameters(),
            cfg.optimizer,
            cp_size=cfg.parallel.cp,
            ep_size=cfg.parallel.ep,
        )
        stateful = TrainingStateful(
            model,
            optimizer,
            parallel_mesh=parallel_mesh,
            global_num_experts=cfg.model_spec.num_experts,
        )

        if cfg.checkpoint.is_enabled:
            if dist.is_initialized():
                selection_box: list[tuple[CheckpointTier, CheckpointCommit] | None] = [
                    select_resume_checkpoint(cfg.checkpoint) if rank == 0 else None
                ]
                dist.broadcast_object_list(selection_box, src=0, device=device)
                selection = selection_box[0]
            else:
                selection = select_resume_checkpoint(cfg.checkpoint)
            if selection is not None:
                loaded_tier, loaded_commit = selection
                load_dcp_checkpoint(stateful, loaded_commit)
        startup_watchdog.heartbeat()

        manifest_info = load_dataset_manifest(
            cfg.data_prefix,
            require_phase1_strata=cfg.validate_dataset_schema,
            require_pinned_export=cfg.require_pinned_export,
        )
        sampler = DeterministicParquetSampler(
            manifest_info.shards,
            seed=cfg.seed,
            seq_len=cfg.seq_len,
            steps_per_shard=cfg.steps_per_shard,
            validate_schema=cfg.validate_dataset_schema,
        )
        startup_watchdog.heartbeat()

        if (
            use_cuda
            and cfg.parallel.cp > 1
            and cfg.backend.ssd == SsdBackendKind.TRITON
        ):
            _warmup_triton_cp_kernels(
                block_ops=block_ops,
                cfg=cfg,
                local_batch_size=local_batch_size,
                local_seq_len=local_seq_len,
                device=device,
            )
            startup_watchdog.heartbeat()
    finally:
        startup_watchdog.stop()

    assert sampler is not None
    flops = compute_flops(cfg.model_spec)
    global_batch_tokens = cfg.global_batch_size * cfg.seq_len

    if rank == 0:
        metadata = build_run_metadata(
            model_spec=cfg.model_spec,
            flop_breakdown=flops,
            dp=cfg.parallel.dp,
            cp=cfg.parallel.cp,
            ep=cfg.parallel.ep,
            optimizer_name=cfg.optimizer.kind.value,
            seq_len=cfg.seq_len,
            global_batch_tokens=global_batch_tokens,
            checkpoint=cfg.checkpoint,
            git_sha=cfg.git_sha,
            gpu_type=cfg.gpu_type,
            world_size=world_size,
        )
        tracker = MetricsTracker(
            cfg.metrics_path,
            metadata=metadata,
            enable_wandb=cfg.enable_wandb,
            wandb_entity=cfg.wandb_entity,
            wandb_project=cfg.wandb_project,
            wandb_run_name=cfg.wandb_run_name,
            wandb_run_id=cfg.wandb_run_id,
            wandb_api_key=cfg.wandb_api_key,
        )

    preempt = SigtermPreemptionFlag()
    preempt.install()
    step_watchdog = StepHangWatchdog(cfg.step_timeout_seconds)
    step_watchdog.start()

    start_step = stateful.step
    end_step = cfg.total_steps
    if cfg.max_steps_this_invocation is not None:
        end_step = min(end_step, start_step + cfg.max_steps_this_invocation)

    step_history: list[dict[str, Any]] = []
    replay_fingerprints: list[dict[str, Any]] = []
    preempted = False

    try:
        for step in range(start_step, end_step):
            if use_cuda:
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()

            sample_start = dp_rank * local_batch_size
            sample_indices = range(sample_start, sample_start + local_batch_size)
            batch = sampler.sample_batch(step, sample_indices)

            if cfg.record_replay_fingerprints and cp_rank == 0:
                for i, s_idx in enumerate(sample_indices):
                    replay_fingerprints.append(
                        {
                            "step": step,
                            "sample_idx": int(s_idx),
                            "sha256": batch_sample_fingerprint(
                                input_ids_row=batch.input_ids[i],
                                labels_row=batch.labels[i],
                                is_lowercase_row=batch.is_lowercase[i],
                                is_rc=bool(batch.is_rc[i]),
                            ),
                        }
                    )

            seq_start = cp_rank * local_seq_len
            seq_end = seq_start + local_seq_len
            input_ids = torch.as_tensor(
                batch.input_ids[:, seq_start:seq_end], dtype=torch.long, device=device
            )
            labels = torch.as_tensor(
                batch.labels[:, seq_start:seq_end], dtype=torch.long, device=device
            )
            attention_mask = torch.as_tensor(
                batch.attention_mask[:, seq_start:seq_end],
                dtype=torch.bool,
                device=device,
            )

            lr_mult = lr_schedule_multiplier(
                step,
                total_steps=cfg.total_steps,
                warmup_fraction=cfg.warmup_fraction,
                min_lr_ratio=cfg.min_lr_ratio,
                schedule=cfg.lr_schedule,
            )
            optimizer.set_lr_multiplier(lr_mult)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=(cfg.bf16 and use_cuda),
            ):
                out = runtime(input_ids, attention_mask=attention_mask, labels=labels)
            assert out.loss is not None
            out.loss.backward()

            sync_ep_cp_expert_grads(model, parallel_mesh)
            grad_norm = clip_grad_norm_distributed(
                model.named_parameters(),
                cfg.optimizer.max_grad_norm,
                cp_size=cfg.parallel.cp,
                ep_size=cfg.parallel.ep,
            )
            optimizer.step()

            assert out.moe_stats is not None
            load_mean, load_worst, dead_experts = sync_qb_biases(
                model,
                out.moe_stats,
                parallel_mesh,
            )
            bias_std = torch.stack([s.bias_std for s in out.moe_stats]).mean()

            with torch.no_grad():
                masked_mask = labels != -100
                local_masked = masked_mask.sum(dtype=torch.float32)
                local_correct = (
                    (out.logits.detach().argmax(dim=-1) == labels) & masked_mask
                ).sum(dtype=torch.float32)
                local_loss_sum = torch.nn.functional.cross_entropy(
                    out.logits.detach().float().reshape(-1, hf_config.vocab_size),
                    labels.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                stats_vec = torch.stack([local_loss_sum, local_correct, local_masked])
                if dist.is_initialized():
                    dist.all_reduce(stats_vec, op=dist.ReduceOp.SUM)
                g_loss = float((stats_vec[0] / stats_vec[2].clamp(min=1.0)).item())
                g_acc = float((stats_vec[1] / stats_vec[2].clamp(min=1.0)).item())
                g_frac = float(stats_vec[2].item()) / float(global_batch_tokens)

            if use_cuda:
                torch.cuda.synchronize(device)
                local_peak_gb = torch.tensor(
                    float(torch.cuda.max_memory_allocated(device)) / (1024**3),
                    dtype=torch.float32,
                    device=device,
                )
                if dist.is_initialized():
                    dist.all_reduce(local_peak_gb, op=dist.ReduceOp.MAX)
                peak_mem_gb = float(local_peak_gb.item())
            else:
                peak_mem_gb = 0.0

            duration = time.perf_counter() - t0
            step_watchdog.heartbeat()

            stateful.step = step + 1
            stateful.total_tokens += global_batch_tokens
            stateful.total_flops += float(
                global_batch_tokens * flops.train_flops_per_token
            )

            metrics = compute_step_metrics(
                loss=g_loss,
                masked_acc=g_acc,
                masked_fraction=g_frac,
                duration=duration,
                global_batch_tokens=global_batch_tokens,
                world_size=world_size,
                total_tokens=stateful.total_tokens,
                flops_per_token=flops,
                lr=cfg.optimizer.learning_rate * lr_mult,
                grad_norm=grad_norm,
                weight_norm=optimizer.last_step_norms.weight_norm,
                update_norm=optimizer.last_step_norms.update_norm,
                update_weight_ratio=optimizer.last_step_norms.update_weight_ratio,
                unconstrained_weight_norm=optimizer.last_step_norms.unconstrained_weight_norm,
                unconstrained_update_weight_ratio=(
                    optimizer.last_step_norms.unconstrained_update_weight_ratio
                ),
                moe_max_load_ratio_mean=float(load_mean.item()),
                moe_max_load_ratio_worst=float(load_worst.item()),
                moe_dead_experts=int(dead_experts.item()),
                moe_bias_std=float(bias_std.item()),
                peak_mem_gb=peak_mem_gb,
            )
            if tracker is not None:
                tracker.log(step, metrics)
            step_history.append({"step": step, **metrics})

            should_preempt = preempt.is_triggered(distributed=dist.is_initialized())
            target_tier = plan_step_checkpoint_tier(
                cfg.checkpoint,
                completed_step=step + 1,
                end_step=end_step,
                preempted=should_preempt,
            )
            if target_tier is CheckpointTier.PERMANENT:
                assert cfg.checkpoint.permanent_root is not None
                save_dcp_checkpoint(
                    stateful,
                    cfg.checkpoint.permanent_root,
                    git_sha=cfg.git_sha,
                    rank=rank,
                )
            elif target_tier is CheckpointTier.TEMPORARY:
                assert cfg.checkpoint.temporary_root is not None
                save_dcp_checkpoint(
                    stateful,
                    cfg.checkpoint.temporary_root,
                    git_sha=cfg.git_sha,
                    rank=rank,
                    max_to_keep=cfg.checkpoint.temporary_keep,
                )
            if should_preempt:
                preempted = True
                break
    finally:
        if step_watchdog is not None:
            step_watchdog.stop()
        if sampler is not None:
            sampler.close()
        if tracker is not None:
            wandb_url = tracker.wandb_url
            wandb_run_path = tracker.wandb_run_path
            tracker.close()
        else:
            wandb_url = None
            wandb_run_path = None

    return {
        "final_step": stateful.step,
        "start_step": start_step,
        "loaded_checkpoint_step": loaded_commit.step if loaded_commit else None,
        "loaded_checkpoint_uri": loaded_commit.checkpoint_uri
        if loaded_commit
        else None,
        "loaded_checkpoint_tier": loaded_tier.value if loaded_tier else None,
        "total_tokens": stateful.total_tokens,
        "total_flops": stateful.total_flops,
        "preempted": preempted,
        "wandb_url": wandb_url,
        "wandb_run_path": wandb_run_path,
        "steps_run": len(step_history),
        "last_metrics": step_history[-1] if step_history else None,
        "eligible_shards": len(manifest_info.shards),
        "eligible_strata": list(manifest_info.eligible_strata),
        "manifest_sha256": manifest_info.manifest_sha256,
        "manifest_canonical_sha256": manifest_info.manifest_canonical_sha256,
        "inventory_sha256": manifest_info.inventory_sha256,
        "total_parquet_bytes": manifest_info.total_parquet_bytes,
        "weighting_method": manifest_info.weighting_method,
        "dataset_revision": manifest_info.dataset_revision,
        "touched_shards": sorted(sampler.touched_shards),
        "touched_strata": sorted(sampler.touched_strata),
        "replay_fingerprints": replay_fingerprints,
    }
