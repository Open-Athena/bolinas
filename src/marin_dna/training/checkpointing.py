"""Preemption-safe PyTorch DCP checkpointing (local + CoreWeave S3), SIGTERM, and watchdog."""

import faulthandler
import hashlib
import json
import os
import re
import shutil
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_state_dict,
    set_state_dict,
)
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta

from marin_dna.backends.distributed import ParallelMesh
from marin_dna.training.checkpoint_config import (
    CheckpointConfig,
    CheckpointTier,
    normalize_checkpoint_root,
)
from marin_dna.training.optimizers import MarinHyperballOptimizer

_STREAM_CHUNK_BYTES = 8 * 1024 * 1024
_STEP_DIR_RE = re.compile(r"^step_(\d+)$")
_WSM_MERGE_META_PREFIX = "app.wsm_merges."


class MergeStateProvider(Protocol):
    """Protocol connecting active WSM CPU merge accumulators to DCP checkpointing."""

    def has_active_accumulators(self) -> bool: ...

    def active_state_dict(
        self, model_sd_template: dict[str, Any]
    ) -> dict[str, Any]: ...

    def prepare_load_state_dict(
        self,
        *,
        step: int,
        present_window_names: set[str],
        model_sd_template: dict[str, Any],
    ) -> dict[str, Any]: ...

    def load_active_state_dict(
        self, loaded_merges: dict[str, Any], *, step: int
    ) -> None: ...


@dataclass(frozen=True)
class CheckpointCommit:
    """Atomic commit marker stored at ``<checkpoint_root>/latest.json``."""

    step: int
    checkpoint_uri: str
    total_tokens: int
    total_flops: float
    git_sha: str
    timestamp_unix: float


def _row_major_stride(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides: list[int] = []
    acc = 1
    for dim in reversed(shape):
        strides.append(acc)
        acc *= dim
    return tuple(reversed(strides))


def _is_expert_key(key: str) -> bool:
    return ".moe.experts." in key


def _validate_uniform_ep_sharding(
    *, parallel_mesh: ParallelMesh, global_expert_count: int
) -> None:
    ep = parallel_mesh.config.ep
    dp_outer = parallel_mesh.config.dp_outer
    if global_expert_count % (ep * dp_outer) != 0:
        raise ValueError(
            f"Uneven EP shard mapping unsupported for DCP: num_experts={global_expert_count} "
            f"is not divisible by ep * dp_outer ({ep} * {dp_outer})"
        )


def make_cpu_dtensor(
    local_tensor: torch.Tensor,
    *,
    device_mesh: Any,
    placements: tuple[Any, ...],
    shape: tuple[int, ...],
    stride: tuple[int, ...],
) -> DTensor:
    """Wrap a local CPU tensor into a DTensor without moving it onto GPU HBM."""
    local_contig = local_tensor.contiguous()
    if local_contig.device.type == "cpu" and device_mesh.device_type != "cpu":
        # Construct CPU-offloaded DTensor directly so DCP serializes global shard
        # coordinates without allocating GPU memory (mirrors PyTorch cpu_offload).
        spec = DTensorSpec(
            mesh=device_mesh,
            placements=tuple(placements),
            tensor_meta=TensorMeta(
                shape=torch.Size(shape),
                stride=tuple(stride),
                dtype=local_contig.dtype,
            ),
        )
        return DTensor(local_contig, spec, requires_grad=False)
    return DTensor.from_local(
        local_contig,
        device_mesh,
        list(placements),
        shape=shape,
        stride=stride,
    )


def build_dcp_tensor_like(
    local_tensor: torch.Tensor, template: torch.Tensor
) -> torch.Tensor:
    """Wrap ``local_tensor`` with the same DTensor sharding metadata as ``template``."""
    if isinstance(template, DTensor):
        return make_cpu_dtensor(
            local_tensor,
            device_mesh=template.device_mesh,
            placements=template.placements,
            shape=tuple(template.shape),
            stride=tuple(template.stride()),
        )
    return local_tensor.contiguous()


def _wrap_ep_tensor_for_dcp(
    tensor: torch.Tensor,
    *,
    parallel_mesh: ParallelMesh,
    global_expert_count: int,
) -> DTensor:
    _validate_uniform_ep_sharding(
        parallel_mesh=parallel_mesh, global_expert_count=global_expert_count
    )
    local_t = tensor.to_local() if hasattr(tensor, "to_local") else tensor
    global_shape = (global_expert_count, *tensor.shape[1:])
    global_stride = _row_major_stride(global_shape)
    return make_cpu_dtensor(
        local_t,
        device_mesh=parallel_mesh.ep_dp_mesh,
        placements=(Shard(0),),
        shape=global_shape,
        stride=global_stride,
    )


def _unwrap_ep_tensor_from_dcp(
    tensor: torch.Tensor,
    *,
    parallel_mesh: ParallelMesh,
    local_ep_expert_count: int,
) -> torch.Tensor:
    local_t = tensor.to_local() if hasattr(tensor, "to_local") else tensor
    if parallel_mesh.config.dp_outer > 1:
        ep_shape = (local_ep_expert_count, *tensor.shape[1:])
        return make_cpu_dtensor(
            local_t,
            device_mesh=parallel_mesh.dp_outer_mesh,
            placements=(Shard(0),),
            shape=ep_shape,
            stride=_row_major_stride(ep_shape),
        )
    return local_t


def remap_ep_model_state_dict_for_dcp(
    model_sd: dict[str, Any],
    *,
    parallel_mesh: ParallelMesh | None,
    global_num_experts: int | None,
) -> dict[str, Any]:
    """Remap EP-sliced expert tensors onto the global ``ep_dp_mesh`` for DCP."""
    if (
        parallel_mesh is None
        or parallel_mesh.config.ep <= 1
        or global_num_experts is None
    ):
        return model_sd
    _validate_uniform_ep_sharding(
        parallel_mesh=parallel_mesh, global_expert_count=global_num_experts
    )
    return {
        k: (
            _wrap_ep_tensor_for_dcp(
                v, parallel_mesh=parallel_mesh, global_expert_count=global_num_experts
            )
            if _is_expert_key(k)
            else v
        )
        for k, v in model_sd.items()
    }


def restore_ep_model_state_dict_from_dcp(
    model_sd: dict[str, Any],
    *,
    parallel_mesh: ParallelMesh | None,
    global_num_experts: int | None,
) -> dict[str, Any]:
    """Unwrap global EP expert tensors back into rank-local EP slices after DCP load."""
    if (
        parallel_mesh is None
        or parallel_mesh.config.ep <= 1
        or global_num_experts is None
    ):
        return model_sd
    _validate_uniform_ep_sharding(
        parallel_mesh=parallel_mesh, global_expert_count=global_num_experts
    )
    local_e = global_num_experts // parallel_mesh.config.ep
    return {
        k: (
            _unwrap_ep_tensor_from_dcp(
                v, parallel_mesh=parallel_mesh, local_ep_expert_count=local_e
            )
            if _is_expert_key(k)
            else v
        )
        for k, v in model_sd.items()
    }


class TrainingStateful(Stateful):
    """DCP Stateful wrapper preserving FSDP2/EP shard identity for model, optimizer, and active WSM merges."""

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        parallel_mesh: ParallelMesh | None = None,
        global_num_experts: int | None = None,
        merge_manager: MergeStateProvider | None = None,
        step: int = 0,
        total_tokens: int = 0,
        total_flops: float = 0.0,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.parallel_mesh = parallel_mesh
        self.global_num_experts = global_num_experts
        self.merge_manager = merge_manager
        self.step = step
        self.total_tokens = total_tokens
        self.total_flops = total_flops
        self._pending_merge_load_context: tuple[int, set[str]] | None = None

    def _remap_ep_states_for_dcp(
        self, model_sd: dict[str, Any], optim_sd: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        remapped_model = remap_ep_model_state_dict_for_dcp(
            model_sd,
            parallel_mesh=self.parallel_mesh,
            global_num_experts=self.global_num_experts,
        )
        if (
            self.parallel_mesh is None
            or self.parallel_mesh.config.ep <= 1
            or self.global_num_experts is None
        ):
            return remapped_model, optim_sd

        ep_mesh = self.parallel_mesh
        g_experts = self.global_num_experts
        opt_state = optim_sd.get("state", {})
        remapped_state: dict[str, Any] = {}
        for param_key, p_state in opt_state.items():
            if not _is_expert_key(str(param_key)) or not isinstance(p_state, dict):
                remapped_state[param_key] = p_state
                continue
            remapped_p_state: dict[str, Any] = {}
            for sk, sv in p_state.items():
                if isinstance(sv, torch.Tensor) and sv.ndim >= 2:
                    remapped_p_state[sk] = _wrap_ep_tensor_for_dcp(
                        sv, parallel_mesh=ep_mesh, global_expert_count=g_experts
                    )
                else:
                    remapped_p_state[sk] = sv
            remapped_state[param_key] = remapped_p_state

        remapped_optim = dict(optim_sd)
        remapped_optim["state"] = remapped_state
        return remapped_model, remapped_optim

    def _restore_ep_states_from_dcp(
        self, model_sd: dict[str, Any], optim_sd: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        restored_model = restore_ep_model_state_dict_from_dcp(
            model_sd,
            parallel_mesh=self.parallel_mesh,
            global_num_experts=self.global_num_experts,
        )
        if (
            self.parallel_mesh is None
            or self.parallel_mesh.config.ep <= 1
            or self.global_num_experts is None
        ):
            return restored_model, optim_sd

        ep_mesh = self.parallel_mesh
        local_e = self.global_num_experts // ep_mesh.config.ep
        opt_state = optim_sd.get("state", {})
        restored_state: dict[str, Any] = {}
        for param_key, p_state in opt_state.items():
            if not _is_expert_key(str(param_key)) or not isinstance(p_state, dict):
                restored_state[param_key] = p_state
                continue
            restored_p_state: dict[str, Any] = {}
            for sk, sv in p_state.items():
                if isinstance(sv, torch.Tensor) and sv.ndim >= 2:
                    restored_p_state[sk] = _unwrap_ep_tensor_from_dcp(
                        sv, parallel_mesh=ep_mesh, local_ep_expert_count=local_e
                    )
                else:
                    restored_p_state[sk] = sv
            restored_state[param_key] = restored_p_state

        restored_optim = dict(optim_sd)
        restored_optim["state"] = restored_state
        return restored_model, restored_optim

    def state_dict(self) -> dict[str, Any]:
        if isinstance(self.optimizer, MarinHyperballOptimizer):
            self.optimizer.initialize_state()
        model_sd, optim_sd = get_state_dict(
            self.model,
            self.optimizer,
            options=StateDictOptions(full_state_dict=False, cpu_offload=True),
        )
        model_sd, optim_sd = self._remap_ep_states_for_dcp(model_sd, optim_sd)
        state: dict[str, Any] = {
            "model": model_sd,
            "optimizer": optim_sd,
            "meta": {
                "step": int(self.step),
                "total_tokens": int(self.total_tokens),
                "total_flops": float(self.total_flops),
            },
        }
        if self._pending_merge_load_context is not None:
            load_step, present_names = self._pending_merge_load_context
            assert self.merge_manager is not None
            merge_sd = self.merge_manager.prepare_load_state_dict(
                step=load_step,
                present_window_names=present_names,
                model_sd_template=model_sd,
            )
            if merge_sd:
                state["wsm_merges"] = merge_sd
        elif (
            self.merge_manager is not None
            and self.merge_manager.has_active_accumulators()
        ):
            state["wsm_merges"] = self.merge_manager.active_state_dict(model_sd)
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        model_sd, optim_sd = self._restore_ep_states_from_dcp(
            state_dict["model"], state_dict["optimizer"]
        )
        set_state_dict(
            self.model,
            self.optimizer,
            model_state_dict=model_sd,
            optim_state_dict=optim_sd,
            options=StateDictOptions(full_state_dict=False, strict=True),
        )
        meta = state_dict.get("meta", {})
        self.step = int(meta.get("step", 0))
        self.total_tokens = int(meta.get("total_tokens", 0))
        self.total_flops = float(meta.get("total_flops", 0.0))
        if self.merge_manager is not None:
            self.merge_manager.load_active_state_dict(
                state_dict.get("wsm_merges", {}),
                step=self.step,
            )


def _stream_file_to_storage(src_path: Path, dst_uri: str) -> None:
    from rigging.filesystem.storage_path import StoragePath

    with src_path.open("rb") as src_fh, StoragePath(dst_uri).open("wb") as dst_fh:
        shutil.copyfileobj(src_fh, dst_fh, length=_STREAM_CHUNK_BYTES)


def _stream_storage_to_file(src_uri: str, dst_path: Path) -> None:
    from rigging.filesystem.storage_path import StoragePath

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with StoragePath(src_uri).open("rb") as src_fh, dst_path.open("wb") as dst_fh:
        shutil.copyfileobj(src_fh, dst_fh, length=_STREAM_CHUNK_BYTES)


def write_text_to_uri(uri: str, text: str) -> None:
    """Write UTF-8 text atomically to a local path or ``s3://`` URI."""
    if uri.startswith("s3://"):
        from rigging.filesystem.storage_path import StoragePath

        StoragePath(uri).write_text(text)
        return
    target = Path(uri)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.tmp"
    tmp_path.write_text(text, encoding="utf-8")
    tmp_path.replace(target)


def read_text_from_uri(uri: str) -> str | None:
    """Read UTF-8 text from a local path or ``s3://`` URI, returning None if absent."""
    if uri.startswith("s3://"):
        from rigging.filesystem.storage_path import StoragePath

        sp = StoragePath(uri)
        if not sp.exists():
            return None
        return str(sp.read_text())
    target = Path(uri)
    if not target.exists():
        return None
    return target.read_text(encoding="utf-8")


def save_dcp_state_to_uri(
    state_dict: dict[str, Any],
    target_uri: str,
    *,
    rank: int = 0,
    process_group: dist.ProcessGroup | None = None,
) -> None:
    """Save an arbitrary DCP state dict to a local directory or ``s3://`` prefix."""
    uri = target_uri.rstrip("/")
    if uri.startswith("s3://"):
        tag = hashlib.sha256(uri.encode("utf-8")).hexdigest()[:10]
        with tempfile.TemporaryDirectory(prefix=f"dcp_{tag}_r{rank}_") as tmp_dir:
            dcp.save(
                state_dict,
                storage_writer=dcp.FileSystemWriter(tmp_dir),
                process_group=process_group,
            )
            for file_path in sorted(Path(tmp_dir).rglob("*")):
                if file_path.is_file():
                    rel = file_path.relative_to(tmp_dir).as_posix()
                    _stream_file_to_storage(file_path, f"{uri}/{rel}")
        if dist.is_initialized():
            dist.barrier(group=process_group)
        return

    Path(uri).mkdir(parents=True, exist_ok=True)
    dcp.save(
        state_dict,
        storage_writer=dcp.FileSystemWriter(uri),
        process_group=process_group,
    )
    if dist.is_initialized():
        dist.barrier(group=process_group)


def load_dcp_state_from_uri(
    state_dict: dict[str, Any],
    source_uri: str,
    *,
    process_group: dist.ProcessGroup | None = None,
    prepare_with_metadata: Callable[[Any], None] | None = None,
) -> None:
    """Load a DCP state dict from a local directory or ``s3://`` prefix (node-once staged).

    ``prepare_with_metadata`` receives the DCP ``Metadata`` before ``dcp.load`` so
    callers can validate or pre-allocate dynamic state dict entries while always
    using DCP's default strict planner.
    """
    uri = source_uri.rstrip("/")

    def _run_load(local_dir: str) -> None:
        reader = dcp.FileSystemReader(local_dir)
        if prepare_with_metadata is not None:
            prepare_with_metadata(reader.read_metadata())
        dcp.load(
            state_dict,
            storage_reader=reader,
            process_group=process_group,
        )

    if uri.startswith("s3://"):
        from rigging.filesystem.storage_path import StoragePath

        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        run_tag = hashlib.sha256(uri.encode("utf-8")).hexdigest()[:12]
        stage_dir = Path(tempfile.gettempdir()) / f"dcp_stage_{run_tag}"
        try:
            if local_rank == 0:
                shutil.rmtree(stage_dir, ignore_errors=True)
                stage_dir.mkdir(parents=True, exist_ok=True)
                src_root = StoragePath(uri)
                for dirpath, _dirnames, filenames in src_root.walk():
                    dir_str = str(dirpath).rstrip("/")
                    rel_dir = (
                        ""
                        if len(dir_str) <= len(uri)
                        else dir_str[len(uri) :].lstrip("/")
                    )
                    for fname in sorted(filenames):
                        rel = f"{rel_dir}/{fname}".lstrip("/")
                        _stream_storage_to_file(str(dirpath / fname), stage_dir / rel)
            if dist.is_initialized():
                dist.barrier(group=process_group)
            _run_load(str(stage_dir))
            if dist.is_initialized():
                dist.barrier(group=process_group)
        finally:
            if local_rank == 0:
                shutil.rmtree(stage_dir, ignore_errors=True)
        return

    _run_load(uri)


def read_latest_checkpoint(checkpoint_root: str) -> CheckpointCommit | None:
    """Read atomic ``latest.json`` commit marker from local path or CoreWeave S3."""
    root = normalize_checkpoint_root(checkpoint_root, field_name="checkpoint_root")
    raw_text = read_text_from_uri(f"{root}/latest.json")
    if raw_text is None:
        return None
    payload = json.loads(raw_text)
    return CheckpointCommit(
        step=int(payload["step"]),
        checkpoint_uri=str(payload["checkpoint_uri"]),
        total_tokens=int(payload["total_tokens"]),
        total_flops=float(payload["total_flops"]),
        git_sha=str(payload.get("git_sha", "")),
        timestamp_unix=float(payload.get("timestamp_unix", 0.0)),
    )


def resolve_init_checkpoint(init_from: str) -> CheckpointCommit:
    """Resolve an ``init_from`` checkpoint root (via ``latest.json``) or direct step dir."""
    root = normalize_checkpoint_root(init_from, field_name="init_from")
    latest = read_latest_checkpoint(root)
    if latest is not None:
        return latest

    metadata_exists = False
    if root.startswith("s3://"):
        from rigging.filesystem.storage_path import StoragePath

        metadata_exists = StoragePath(f"{root}/.metadata").exists()
    else:
        metadata_exists = (Path(root) / ".metadata").exists()

    if not metadata_exists:
        raise FileNotFoundError(
            f"No latest.json or DCP .metadata found at init_from={root!r}"
        )

    leaf_name = root.rsplit("/", 1)[-1]
    match = _STEP_DIR_RE.fullmatch(leaf_name)
    inferred_step = int(match.group(1)) if match is not None else 0
    return CheckpointCommit(
        step=inferred_step,
        checkpoint_uri=root,
        total_tokens=0,
        total_flops=0.0,
        git_sha="",
        timestamp_unix=0.0,
    )


def save_dcp_checkpoint(
    stateful: TrainingStateful,
    checkpoint_root: str,
    *,
    git_sha: str,
    rank: int = 0,
    process_group: dist.ProcessGroup | None = None,
    max_to_keep: int | None = None,
) -> CheckpointCommit:
    """Save DCP checkpoint to local or S3 prefix, commit ``latest.json``, then prune."""
    if max_to_keep is not None and max_to_keep < 1:
        raise ValueError(f"max_to_keep must be >= 1, got {max_to_keep}")
    root = normalize_checkpoint_root(checkpoint_root, field_name="checkpoint_root")
    step_name = f"step_{stateful.step:08d}"
    target_uri = f"{root}/{step_name}"

    save_dcp_state_to_uri(
        {"app": stateful},
        target_uri,
        rank=rank,
        process_group=process_group,
    )

    commit = CheckpointCommit(
        step=stateful.step,
        checkpoint_uri=target_uri,
        total_tokens=stateful.total_tokens,
        total_flops=stateful.total_flops,
        git_sha=git_sha,
        timestamp_unix=time.time(),
    )
    if rank == 0:
        commit_text = json.dumps(asdict(commit), indent=2) + "\n"
        write_text_to_uri(f"{root}/latest.json", commit_text)
        if max_to_keep is not None:
            prune_checkpoint_history(root, keep=max_to_keep, active_commit=commit)

    if dist.is_initialized():
        dist.barrier(group=process_group)
    return commit


def prune_checkpoint_history(
    checkpoint_root: str,
    *,
    keep: int,
    active_commit: CheckpointCommit,
) -> list[str]:
    """Prune older step directories while preserving ``active_commit`` and ``keep`` newest."""
    if keep < 1:
        raise ValueError(f"keep must be >= 1, got {keep}")
    root = normalize_checkpoint_root(checkpoint_root, field_name="checkpoint_root")
    active_uri = normalize_checkpoint_root(
        active_commit.checkpoint_uri, field_name="active_commit.checkpoint_uri"
    )
    older_entries: list[tuple[int, str]] = []

    if root.startswith("s3://"):
        from rigging.filesystem.storage_path import StoragePath

        sp_root = StoragePath(root)
        if not sp_root.exists():
            return []
        for child in sp_root.ls():
            match = _STEP_DIR_RE.fullmatch(child.name)
            if match is None:
                continue
            child_uri = str(child).rstrip("/")
            if child_uri == root or child_uri == active_uri:
                continue
            if not child.isdir():
                continue
            step_num = int(match.group(1))
            if step_num >= active_commit.step:
                continue
            older_entries.append((step_num, child_uri))
    else:
        root_path = Path(root)
        if not root_path.exists():
            return []
        for child_path in root_path.iterdir():
            match = _STEP_DIR_RE.fullmatch(child_path.name)
            if match is None or not child_path.is_dir():
                continue
            child_uri = normalize_checkpoint_root(str(child_path), field_name="child")
            if child_uri == root or child_uri == active_uri:
                continue
            step_num = int(match.group(1))
            if step_num >= active_commit.step:
                continue
            older_entries.append((step_num, child_uri))

    older_entries.sort(key=lambda item: item[0], reverse=True)
    to_delete = sorted(older_entries[keep - 1 :], key=lambda item: item[0])
    deleted: list[str] = []
    for _step_num, uri in to_delete:
        if root.startswith("s3://"):
            from rigging.filesystem.storage_path import StoragePath

            sp_child = StoragePath(uri)
            if sp_child.exists():
                sp_child.rmtree()
        else:
            shutil.rmtree(uri)
        deleted.append(uri)
    return deleted


def select_resume_checkpoint(
    cfg: CheckpointConfig,
) -> tuple[CheckpointTier, CheckpointCommit] | None:
    """Select the newest committed checkpoint across tiers (preferring permanent on tie)."""
    if not cfg.is_enabled:
        return None
    temp_commit = (
        read_latest_checkpoint(cfg.temporary_root)
        if cfg.temporary_root is not None
        else None
    )
    perm_commit = (
        read_latest_checkpoint(cfg.permanent_root)
        if cfg.permanent_root is not None
        else None
    )
    if temp_commit is None and perm_commit is None:
        return None
    if perm_commit is not None and (
        temp_commit is None or perm_commit.step >= temp_commit.step
    ):
        return CheckpointTier.PERMANENT, perm_commit
    assert temp_commit is not None
    return CheckpointTier.TEMPORARY, temp_commit


def _extract_present_wsm_window_names(metadata: Any) -> set[str]:
    names: set[str] = set()
    for key in getattr(metadata, "state_dict_metadata", {}):
        if key.startswith(_WSM_MERGE_META_PREFIX):
            rest = key[len(_WSM_MERGE_META_PREFIX) :]
            names.add(rest.split(".", 1)[0])
    return names


def load_dcp_checkpoint(
    stateful: TrainingStateful,
    commit: CheckpointCommit,
    *,
    process_group: dist.ProcessGroup | None = None,
    load_merge_state: bool = True,
) -> None:
    """Restore DCP checkpoint from local or CoreWeave S3 URI (node-once buffered)."""

    def _prepare(metadata: Any) -> None:
        if not load_merge_state or stateful.merge_manager is None:
            # DCP's default strict planner ignores extra app.wsm_merges.* keys absent
            # from state_dict while still failing on any missing model/optimizer keys.
            return
        present_names = _extract_present_wsm_window_names(metadata)
        stateful._pending_merge_load_context = (commit.step, present_names)

    try:
        load_dcp_state_from_uri(
            {"app": stateful},
            commit.checkpoint_uri,
            process_group=process_group,
            prepare_with_metadata=_prepare,
        )
    finally:
        stateful._pending_merge_load_context = None


class SigtermPreemptionFlag:
    """Signal flag coordinating graceful checkpoint-and-exit on SIGTERM."""

    def __init__(self) -> None:
        self._triggered = False

    def install(self) -> None:
        signal.signal(signal.SIGTERM, self._handle)
        signal.signal(signal.SIGINT, self._handle)

    def _handle(self, _signum: int, _frame: Any) -> None:
        self._triggered = True

    def is_triggered(self, *, distributed: bool = False) -> bool:
        val = 1 if self._triggered else 0
        if distributed and dist.is_initialized():
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            t = torch.tensor(val, dtype=torch.int32, device=device)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            return bool(t.item())
        return bool(val)


def _kill_current_process() -> None:
    os.kill(os.getpid(), signal.SIGKILL)


class StepHangWatchdog:
    """Background daemon dumping stack traces and terminating a stalled training rank."""

    def __init__(
        self,
        timeout_seconds: float,
        *,
        poll_seconds: float = 5.0,
        on_timeout: Callable[[], None] | None = None,
        diagnostic_grace_seconds: float = 0.5,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.poll_seconds = min(poll_seconds, max(0.02, timeout_seconds / 4.0))
        self._on_timeout = on_timeout or _kill_current_process
        self._diagnostic_grace_seconds = diagnostic_grace_seconds
        self._last_heartbeat = time.monotonic()
        self._stop_event = threading.Event()
        self._timed_out = threading.Event()
        self._thread: threading.Thread | None = None

    def heartbeat(self) -> None:
        self._last_heartbeat = time.monotonic()

    @property
    def timed_out(self) -> bool:
        return self._timed_out.is_set()

    def start(self) -> None:
        if self.timeout_seconds <= 0:
            return
        self._last_heartbeat = time.monotonic()
        self._thread = threading.Thread(
            target=self._run, name="step-hang-watchdog", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop_event.wait(self.poll_seconds):
            elapsed = time.monotonic() - self._last_heartbeat
            if elapsed > self.timeout_seconds:
                self._timed_out.set()
                # Arm hard termination BEFORE writing diagnostics so a blocked stderr
                # pipe cannot prevent rank termination.
                kill_timer = threading.Timer(
                    self._diagnostic_grace_seconds, self._on_timeout
                )
                kill_timer.daemon = True
                kill_timer.start()
                try:
                    msg = (
                        f"[step-hang-watchdog] Triggered after {elapsed:.2f}s "
                        f"(limit {self.timeout_seconds:.2f}s); aborting rank pid={os.getpid()}\n"
                    )
                    os.write(sys.stderr.fileno(), msg.encode("utf-8", errors="replace"))
                    faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
                    sys.stderr.flush()
                except OSError:
                    pass
                kill_timer.cancel()
                self._on_timeout()
                return
