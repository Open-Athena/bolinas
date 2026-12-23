"""End-to-end distributed training loop for Bi-Mamba-2 MoE."""

import hashlib
import time
from dataclasses import asdict, dataclass, field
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
from marin_dna.models.bimamba_moe.modeling_bimamba_moe import (
    BiMamba2MoeForMaskedLM,
    MoeLayerStats,
)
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
    resolve_init_checkpoint,
    save_dcp_checkpoint,
    select_resume_checkpoint,
)
from marin_dna.training.data import (
    PrefetchingParquetLoader,
    load_dataset_manifest,
)
from marin_dna.training.lr_schedule import (
    LrScheduleConfig,
    MergeWindowConfig,
    lr_schedule_multiplier,
    validate_schedule_and_merges,
)
from marin_dna.training.merging import WsmMergeManager
from marin_dna.training.optimizers import (
    HyperballOptimizerConfig,
    MarinHyperballOptimizer,
    clip_grad_norm_distributed,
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
    grad_accum_steps: int = 1
    total_steps: int = 100
    lr_schedule: LrScheduleConfig = field(default_factory=LrScheduleConfig)
    merge_windows: tuple[MergeWindowConfig, ...] = ()
    seed: int = 42
    steps_per_shard: int = 1
    prefetch_workers: int = 4
    prefetch_steps: int = 24
    startup_timeout_seconds: float = 600.0
    step_timeout_seconds: float = 300.0
    bf16: bool = True
    deterministic_debug: bool = False
    record_replay_fingerprints: bool = False
    collect_step_profile: bool = False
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

    def __post_init__(self) -> None:
        if not isinstance(self.merge_windows, tuple):
            object.__setattr__(self, "merge_windows", tuple(self.merge_windows))
        validate_schedule_and_merges(
            self.lr_schedule,
            self.merge_windows,
            total_steps=self.total_steps,
            permanent_root=self.checkpoint.permanent_root,
        )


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


def batch_slice_fingerprint(
    *,
    input_ids_row: np.ndarray,
    labels_row: np.ndarray,
    attention_mask_row: np.ndarray,
) -> str:
    """Compute a deterministic SHA-256 fingerprint of one post-scatter (step, sample_idx, cp_rank) slice."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(input_ids_row, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(labels_row, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(attention_mask_row, dtype=np.uint8).tobytes())
    return h.hexdigest()


def _transfer_and_scatter_batch(
    *,
    batch: Any | None,
    local_batch_size: int,
    local_seq_len: int,
    vocab_size: int,
    parallel_mesh: ParallelMesh | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transfer a prefetched batch to GPU (pinned async H2D) and scatter across CP ranks."""
    use_cuda = device.type == "cuda"
    use_compact_i8 = use_cuda and vocab_size <= 127
    pack_np_dtype = np.int8 if use_compact_i8 else np.int64
    pack_t_dtype = torch.int8 if use_compact_i8 else torch.int64

    cp_size = parallel_mesh.config.cp if parallel_mesh is not None else 1
    cp_rank = parallel_mesh.cp_rank if parallel_mesh is not None else 0

    if cp_size == 1:
        assert batch is not None
        if use_compact_i8:
            packed_np = np.stack(
                [
                    batch.input_ids.astype(pack_np_dtype, copy=False),
                    batch.labels.astype(pack_np_dtype, copy=False),
                    batch.attention_mask.astype(pack_np_dtype, copy=False),
                ],
                axis=0,
            )
            packed_cpu = torch.from_numpy(packed_np).pin_memory()
            packed_dev = packed_cpu.to(device, non_blocking=True)
            return (
                packed_dev[0].to(torch.long),
                packed_dev[1].to(torch.long),
                packed_dev[2].bool(),
            )
        return (
            torch.as_tensor(batch.input_ids, dtype=torch.long, device=device),
            torch.as_tensor(batch.labels, dtype=torch.long, device=device),
            torch.as_tensor(batch.attention_mask, dtype=torch.bool, device=device),
        )

    assert parallel_mesh is not None
    cp_group = parallel_mesh.cp_group
    cp_src = dist.get_process_group_ranks(cp_group)[0]
    local_packed = torch.empty(
        (3, local_batch_size, local_seq_len), dtype=pack_t_dtype, device=device
    )
    scatter_list: list[torch.Tensor] | None = None
    if cp_rank == 0:
        assert batch is not None
        packed_np = np.stack(
            [
                batch.input_ids.astype(pack_np_dtype, copy=False),
                batch.labels.astype(pack_np_dtype, copy=False),
                batch.attention_mask.astype(pack_np_dtype, copy=False),
            ],
            axis=0,
        )
        packed_cpu = torch.from_numpy(packed_np)
        if use_cuda:
            packed_dev = packed_cpu.pin_memory().to(device, non_blocking=True)
        else:
            packed_dev = packed_cpu.to(device)
        scatter_list = [
            packed_dev[:, :, c * local_seq_len : (c + 1) * local_seq_len].contiguous()
            for c in range(cp_size)
        ]

    dist.scatter(local_packed, scatter_list, src=cp_src, group=cp_group)
    return (
        local_packed[0].to(torch.long),
        local_packed[1].to(torch.long),
        local_packed[2].bool(),
    )


def _merge_microbatch_moe_stats(
    micro_stats: list[tuple[MoeLayerStats, ...]],
) -> tuple[MoeLayerStats, ...]:
    """Merge per-microbatch MoeLayerStats into exact step-wide routing stats."""
    if len(micro_stats) == 1:
        return micro_stats[0]
    num_layers = len(micro_stats[0])
    merged: list[MoeLayerStats] = []
    for layer_idx in range(num_layers):
        layer_entries = [ms[layer_idx] for ms in micro_stats]
        merged.append(
            MoeLayerStats(
                expert_counts=torch.stack(
                    [e.expert_counts for e in layer_entries], dim=0
                ).sum(dim=0),
                s_minus_alpha=torch.cat(
                    [e.s_minus_alpha for e in layer_entries], dim=0
                ),
                valid_flat=torch.cat([e.valid_flat for e in layer_entries], dim=0),
                qb_beta=layer_entries[-1].qb_beta,
                bias_std=layer_entries[-1].bias_std,
            )
        )
    return tuple(merged)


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
    if cfg.grad_accum_steps <= 0:
        raise ValueError(
            f"grad_accum_steps must be positive, got {cfg.grad_accum_steps}"
        )

    local_batch_size = cfg.global_batch_size // cfg.parallel.dp
    if local_batch_size % cfg.grad_accum_steps != 0:
        raise ValueError(
            f"local_batch_size ({local_batch_size}) must be divisible by "
            f"grad_accum_steps ({cfg.grad_accum_steps})"
        )
    micro_batch_size = local_batch_size // cfg.grad_accum_steps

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
    local_seq_len = cfg.seq_len // cfg.parallel.cp

    startup_watchdog = StepHangWatchdog(cfg.startup_timeout_seconds)
    startup_watchdog.start()
    loader: PrefetchingParquetLoader | None = None
    tracker: MetricsTracker | None = None
    loaded_commit: CheckpointCommit | None = None
    loaded_tier: CheckpointTier | None = None
    loaded_checkpoint_step: int | None = None
    loaded_from_init = False
    step_watchdog: StepHangWatchdog | None = None
    merge_manager = (
        WsmMergeManager(cfg.merge_windows, total_steps=cfg.total_steps)
        if cfg.merge_windows
        else None
    )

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
            merge_manager=merge_manager,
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
                load_dcp_checkpoint(stateful, loaded_commit, load_merge_state=True)
                loaded_checkpoint_step = stateful.step

        if loaded_commit is None and cfg.checkpoint.init_from is not None:
            if dist.is_initialized():
                init_box: list[CheckpointCommit | None] = [
                    resolve_init_checkpoint(cfg.checkpoint.init_from)
                    if rank == 0
                    else None
                ]
                dist.broadcast_object_list(init_box, src=0, device=device)
                init_commit = init_box[0]
            else:
                init_commit = resolve_init_checkpoint(cfg.checkpoint.init_from)
            assert init_commit is not None
            loaded_commit = init_commit
            loaded_from_init = True
            load_dcp_checkpoint(stateful, loaded_commit, load_merge_state=False)
            loaded_checkpoint_step = stateful.step
        startup_watchdog.heartbeat()

        manifest_info = load_dataset_manifest(
            cfg.data_prefix,
            require_phase1_strata=cfg.validate_dataset_schema,
            require_pinned_export=cfg.require_pinned_export,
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
                local_batch_size=micro_batch_size,
                local_seq_len=local_seq_len,
                device=device,
            )
            startup_watchdog.heartbeat()
    finally:
        startup_watchdog.stop()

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
            total_steps=cfg.total_steps,
            lr_schedule=cfg.lr_schedule,
            merge_windows=cfg.merge_windows,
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

    sample_start = dp_rank * local_batch_size
    sample_indices = range(sample_start, sample_start + local_batch_size)
    if cp_rank == 0:
        loader = PrefetchingParquetLoader(
            manifest_info.shards,
            start_step=start_step,
            end_step=end_step,
            sample_indices=sample_indices,
            seed=cfg.seed,
            seq_len=cfg.seq_len,
            steps_per_shard=cfg.steps_per_shard,
            validate_schema=cfg.validate_dataset_schema,
            num_workers=cfg.prefetch_workers,
            prefetch_steps=cfg.prefetch_steps,
            use_subprocess=use_cuda,
        )

    step_history: list[dict[str, Any]] = []
    step_profile: list[dict[str, float]] = []
    replay_fingerprints: list[dict[str, Any]] = []
    post_scatter_fingerprints: list[dict[str, Any]] = []
    merged_checkpoints: list[dict[str, Any]] = []
    preempted = False
    prof = cfg.collect_step_profile

    try:
        for step in range(start_step, end_step):
            if use_cuda:
                torch.cuda.reset_peak_memory_stats(device)
                if prof:
                    torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            batch = loader.next_batch(step) if loader is not None else None
            if cfg.record_replay_fingerprints and cp_rank == 0:
                assert batch is not None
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

            input_ids, labels, attention_mask = _transfer_and_scatter_batch(
                batch=batch,
                local_batch_size=local_batch_size,
                local_seq_len=local_seq_len,
                vocab_size=hf_config.vocab_size,
                parallel_mesh=parallel_mesh,
                device=device,
            )
            if cfg.record_replay_fingerprints:
                ids_cpu = input_ids.detach().cpu().numpy()
                lbl_cpu = labels.detach().cpu().numpy()
                att_cpu = attention_mask.detach().cpu().numpy()
                seq_start = cp_rank * local_seq_len
                seq_end = seq_start + local_seq_len
                for i, s_idx in enumerate(sample_indices):
                    post_scatter_fingerprints.append(
                        {
                            "step": step,
                            "sample_idx": int(s_idx),
                            "dp_rank": dp_rank,
                            "cp_rank": cp_rank,
                            "seq_start": seq_start,
                            "seq_end": seq_end,
                            "sha256": batch_slice_fingerprint(
                                input_ids_row=ids_cpu[i],
                                labels_row=lbl_cpu[i],
                                attention_mask_row=att_cpu[i],
                            ),
                        }
                    )
            if prof and use_cuda:
                torch.cuda.synchronize(device)
            t1 = time.perf_counter()

            lr_mult = lr_schedule_multiplier(
                step,
                total_steps=cfg.total_steps,
                config=cfg.lr_schedule,
            )
            optimizer.set_lr_multiplier(lr_mult)
            optimizer.zero_grad(set_to_none=True)

            local_masked_total = (labels != -100).sum(dtype=torch.float32)
            if parallel_mesh is not None and parallel_mesh.config.world_size > 1:
                global_masked = local_masked_total.clone()
                dist.all_reduce(
                    global_masked,
                    op=dist.ReduceOp.SUM,
                    group=parallel_mesh.dp_cp_group,
                )
            else:
                global_masked = local_masked_total

            local_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
            local_correct = torch.zeros((), dtype=torch.float32, device=device)
            micro_moe_stats: list[tuple[MoeLayerStats, ...]] = []

            fwd_elapsed = 0.0
            bwd_elapsed = 0.0

            for mb_idx in range(cfg.grad_accum_steps):
                is_last_mb = mb_idx == cfg.grad_accum_steps - 1
                if cfg.grad_accum_steps > 1 and hasattr(
                    model, "set_requires_gradient_sync"
                ):
                    model.set_requires_gradient_sync(is_last_mb)

                if cfg.grad_accum_steps == 1:
                    mb_ids, mb_labels, mb_attn = input_ids, labels, attention_mask
                else:
                    s0 = mb_idx * micro_batch_size
                    s1 = s0 + micro_batch_size
                    mb_ids = input_ids[s0:s1]
                    mb_labels = labels[s0:s1]
                    mb_attn = attention_mask[s0:s1]

                t_f0 = time.perf_counter() if prof else 0.0
                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=(cfg.bf16 and use_cuda),
                ):
                    out = runtime(
                        mb_ids,
                        attention_mask=mb_attn,
                        labels=mb_labels,
                        global_masked_override=global_masked,
                    )
                assert out.loss is not None
                assert out.moe_stats is not None
                assert runtime.last_local_loss_sum is not None
                with torch.no_grad():
                    local_loss_sum = local_loss_sum + runtime.last_local_loss_sum
                    mb_masked = mb_labels != -100
                    local_correct = local_correct + (
                        (out.logits.detach().argmax(dim=-1) == mb_labels) & mb_masked
                    ).sum(dtype=torch.float32)
                micro_moe_stats.append(out.moe_stats)
                if prof:
                    if use_cuda:
                        torch.cuda.synchronize(device)
                    fwd_elapsed += time.perf_counter() - t_f0

                t_b0 = time.perf_counter() if prof else 0.0
                out.loss.backward()
                del out
                if prof:
                    if use_cuda:
                        torch.cuda.synchronize(device)
                    bwd_elapsed += time.perf_counter() - t_b0

            if cfg.grad_accum_steps > 1 and hasattr(
                model, "set_requires_gradient_sync"
            ):
                model.set_requires_gradient_sync(True)

            t3 = time.perf_counter()
            sync_ep_cp_expert_grads(model, parallel_mesh)
            grad_norm = clip_grad_norm_distributed(
                model.named_parameters(),
                cfg.optimizer.max_grad_norm,
                cp_size=cfg.parallel.cp,
                ep_size=cfg.parallel.ep,
            )
            optimizer.step()
            if prof and use_cuda:
                torch.cuda.synchronize(device)
            t4 = time.perf_counter()

            step_moe_stats = _merge_microbatch_moe_stats(micro_moe_stats)
            load_mean, load_worst, dead_experts = sync_qb_biases(
                model,
                step_moe_stats,
                parallel_mesh,
            )
            bias_std = torch.stack([s.bias_std for s in step_moe_stats]).mean()
            if prof and use_cuda:
                torch.cuda.synchronize(device)
            t5 = time.perf_counter()

            with torch.no_grad():
                stats_vec = torch.stack(
                    [local_loss_sum, local_correct, local_masked_total]
                )
                if dist.is_initialized():
                    dist.all_reduce(stats_vec, op=dist.ReduceOp.SUM)
                packed_telemetry = torch.stack(
                    [
                        stats_vec[0],
                        stats_vec[1],
                        stats_vec[2],
                        load_mean.float(),
                        load_worst.float(),
                        dead_experts.float(),
                        bias_std.float(),
                    ]
                )
                if use_cuda:
                    torch.cuda.synchronize(device)
                    local_peak_gb = torch.tensor(
                        float(torch.cuda.max_memory_allocated(device)) / (1024**3),
                        dtype=torch.float32,
                        device=device,
                    )
                    if dist.is_initialized():
                        dist.all_reduce(local_peak_gb, op=dist.ReduceOp.MAX)
                    packed_telemetry = torch.cat(
                        [packed_telemetry, local_peak_gb.unsqueeze(0)]
                    )
                t_vals = packed_telemetry.tolist()

            denom_masked = max(float(t_vals[2]), 1.0)
            g_loss = float(t_vals[0]) / denom_masked
            g_acc = float(t_vals[1]) / denom_masked
            g_frac = float(t_vals[2]) / float(global_batch_tokens)
            load_mean_val = float(t_vals[3])
            load_worst_val = float(t_vals[4])
            dead_experts_val = round(float(t_vals[5]))
            bias_std_val = float(t_vals[6])
            peak_mem_gb = float(t_vals[7]) if use_cuda else 0.0

            t6 = time.perf_counter()
            duration = t6 - t0
            step_watchdog.heartbeat()

            if prof:
                step_profile.append(
                    {
                        "step": float(step),
                        "data_io_h2d_ms": (t1 - t0) * 1e3,
                        "forward_ms": fwd_elapsed * 1e3,
                        "backward_ms": bwd_elapsed * 1e3,
                        "grad_clip_optim_ms": (t4 - t3) * 1e3,
                        "qb_bias_sync_ms": (t5 - t4) * 1e3,
                        "telemetry_sync_ms": (t6 - t5) * 1e3,
                        "total_bucketed_ms": duration * 1e3,
                        "peak_mem_gb": peak_mem_gb,
                    }
                )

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
                moe_max_load_ratio_mean=load_mean_val,
                moe_max_load_ratio_worst=load_worst_val,
                moe_dead_experts=dead_experts_val,
                moe_bias_std=bias_std_val,
                peak_mem_gb=peak_mem_gb,
            )
            if tracker is not None:
                tracker.log(step, metrics)
            step_history.append({"step": step, **metrics})

            if merge_manager is not None:
                assert cfg.checkpoint.permanent_root is not None
                flushed_merges = merge_manager.on_step_end(
                    step + 1,
                    model=model,
                    total_tokens=stateful.total_tokens,
                    total_flops=stateful.total_flops,
                    permanent_root=cfg.checkpoint.permanent_root,
                    git_sha=cfg.git_sha,
                    rank=rank,
                    parallel_mesh=parallel_mesh,
                    global_num_experts=cfg.model_spec.num_experts,
                )
                merged_checkpoints.extend(asdict(c) for c in flushed_merges)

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
        if loader is not None:
            loader.close()
        if tracker is not None:
            wandb_url = tracker.wandb_url
            wandb_run_path = tracker.wandb_run_path
            tracker.close()
        else:
            wandb_url = None
            wandb_run_path = None

    touched_shards = sorted(loader.touched_shards) if loader is not None else []
    touched_strata = sorted(loader.touched_strata) if loader is not None else []
    grouped_mm_calls = int(getattr(block_ops, "grouped_mm_calls", 0))

    return {
        "final_step": stateful.step,
        "start_step": start_step,
        "loaded_checkpoint_step": loaded_checkpoint_step,
        "loaded_checkpoint_uri": loaded_commit.checkpoint_uri
        if loaded_commit
        else None,
        "loaded_checkpoint_tier": loaded_tier.value if loaded_tier else None,
        "loaded_from_init": loaded_from_init,
        "merged_checkpoints": merged_checkpoints,
        "total_tokens": stateful.total_tokens,
        "total_flops": stateful.total_flops,
        "preempted": preempted,
        "wandb_url": wandb_url,
        "wandb_run_path": wandb_run_path,
        "steps_run": len(step_history),
        "last_metrics": step_history[-1] if step_history else None,
        "grouped_mm_calls": grouped_mm_calls,
        "step_profile": step_profile,
        "eligible_shards": len(manifest_info.shards),
        "eligible_strata": list(manifest_info.eligible_strata),
        "manifest_sha256": manifest_info.manifest_sha256,
        "manifest_canonical_sha256": manifest_info.manifest_canonical_sha256,
        "inventory_sha256": manifest_info.inventory_sha256,
        "total_parquet_bytes": manifest_info.total_parquet_bytes,
        "weighting_method": manifest_info.weighting_method,
        "dataset_revision": manifest_info.dataset_revision,
        "touched_shards": touched_shards,
        "touched_strata": touched_strata,
        "replay_fingerprints": replay_fingerprints,
        "post_scatter_fingerprints": post_scatter_fingerprints,
    }
