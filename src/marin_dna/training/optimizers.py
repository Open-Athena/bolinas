"""Marin AdamH (hyperball Adam) and MuonH (hyperball Newton-Schulz) optimizers."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Shard, distribute_tensor
from torch.optim import Optimizer

from marin_dna.training.optimizer_config import (
    HyperballOptimizerConfig,
    OptimizerKind,
)

# Quintic Newton-Schulz coefficients from NVIDIA-NeMo/Emerging-Optimizers (matching Levanter).
QUINTIC_COEFFICIENTS: tuple[tuple[float, float, float], ...] = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)

_NORM_FLOOR = 1e-10
_NS_BATCH_CHUNK = 512


@dataclass(frozen=True)
class GradNormStats:
    """Global and unconstrained pre-clip gradient L2 norms."""

    total: float
    unconstrained: float


@dataclass(frozen=True)
class StepNormStats:
    """Global and unconstrained post-step weight/update L2 norm telemetry."""

    weight_norm: float
    update_norm: float
    update_weight_ratio: float
    unconstrained_weight_norm: float
    unconstrained_update_norm: float
    unconstrained_update_weight_ratio: float


_ZERO_STEP_NORMS = StepNormStats(
    weight_norm=0.0,
    update_norm=0.0,
    update_weight_ratio=0.0,
    unconstrained_weight_norm=0.0,
    unconstrained_update_norm=0.0,
    unconstrained_update_weight_ratio=0.0,
)


def zeropower_via_newtonschulz5(
    x: torch.Tensor,
    *,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Orthogonalize a 2D matrix via 5-step quintic Newton-Schulz iteration."""
    if x.ndim != 2:
        raise ValueError(
            f"Expected 2D matrix for Newton-Schulz, got shape={tuple(x.shape)}"
        )
    work = x.bfloat16() if x.is_cuda else x.float()
    work = work / (work.norm() + eps)
    transposed = False
    if work.shape[0] > work.shape[1]:
        work = work.T.contiguous()
        transposed = True
    for i in range(steps):
        a, b, c = QUINTIC_COEFFICIENTS[i % len(QUINTIC_COEFFICIENTS)]
        gram = work @ work.T
        poly = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        work = torch.addmm(work, poly, work, beta=a, alpha=1.0)
    if transposed:
        work = work.T.contiguous()
    return work.to(x.dtype)


def zeropower_via_newtonschulz5_batched(
    x: torch.Tensor,
    *,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Orthogonalize a 3D batch [B, M, N] of 2D matrices via fused bmm/baddbmm NS."""
    if x.ndim != 3:
        raise ValueError(
            f"Expected 3D batch of 2D matrices for batched Newton-Schulz, got shape={tuple(x.shape)}"
        )
    if x.shape[0] == 0:
        return x.clone()
    work = x.bfloat16() if x.is_cuda else x.float()
    norms = work.flatten(1).norm(dim=1).view(-1, 1, 1)
    work = work / (norms + eps)
    transposed = False
    if work.shape[1] > work.shape[2]:
        work = work.transpose(-2, -1).contiguous()
        transposed = True
    for i in range(steps):
        a, b, c = QUINTIC_COEFFICIENTS[i % len(QUINTIC_COEFFICIENTS)]
        gram = torch.bmm(work, work.transpose(-2, -1))
        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        work = torch.baddbmm(work, poly, work, beta=a, alpha=1.0)
    if transposed:
        work = work.transpose(-2, -1).contiguous()
    return work.to(x.dtype)


def _global_sum_mesh(tensor: torch.Tensor, mesh: Any | None) -> torch.Tensor:
    if mesh is not None and dist.is_initialized():
        for dim in range(mesh.ndim):
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=mesh.get_group(dim))
    return tensor


def _global_sum(tensor: torch.Tensor, dtensor_ref: Any) -> torch.Tensor:
    mesh = getattr(dtensor_ref, "device_mesh", None)
    return _global_sum_mesh(tensor, mesh)


def norm_preserving_update_inplace(
    param: torch.Tensor,
    update: torch.Tensor,
    learning_rate: float,
) -> None:
    """Apply Marin's norm-preserving hyperball step in place.

    Rank-2 tensors preserve one global Frobenius norm (collective across DTensor shards).
    Rank-3+ tensors (stacked expert matrices [E, out, in]) preserve each slice's norm.
    """
    p_local = param.to_local() if hasattr(param, "to_local") else param
    u_local = update.to_local() if hasattr(update, "to_local") else update

    if param.ndim == 2:
        p_sq = p_local.float().square().sum()
        u_sq = u_local.float().square().sum()
        _global_sum(p_sq, param)
        _global_sum(u_sq, param)
        p_norm = p_sq.sqrt()
        u_norm = u_sq.sqrt().clamp(min=_NORM_FLOOR)
        p_mid = p_local.float() - learning_rate * u_local.float() * (p_norm / u_norm)
        mid_sq = p_mid.square().sum()
        _global_sum(mid_sq, param)
        mid_norm = mid_sq.sqrt().clamp(min=_NORM_FLOOR)
        p_local.copy_((p_mid * (p_norm / mid_norm)).to(p_local.dtype))
        return

    reduce_dims = tuple(range(1, p_local.ndim))
    p_norm = p_local.float().square().sum(dim=reduce_dims, keepdim=True).sqrt()
    u_norm = (
        u_local.float()
        .square()
        .sum(dim=reduce_dims, keepdim=True)
        .sqrt()
        .clamp(min=_NORM_FLOOR)
    )
    p_mid = p_local.float() - learning_rate * u_local.float() * (p_norm / u_norm)
    mid_norm = (
        p_mid.square().sum(dim=reduce_dims, keepdim=True).sqrt().clamp(min=_NORM_FLOOR)
    )
    p_local.copy_((p_mid * (p_norm / mid_norm)).to(p_local.dtype))


def is_hyperball_constrained(name: str, param: torch.Tensor) -> bool:
    """Return True if ``param`` is sphere-norm constrained under AdamH/MuonH."""
    parts = name.split(".")
    return (
        "embed_tokens" not in name
        and "conv1d" not in name
        and "router" not in parts
        and param.ndim >= 2
    )


def classify_parameter_role(name: str, param: torch.Tensor, kind: OptimizerKind) -> str:
    """Assign Marin optimizer role ('adam', 'adamh', or 'muonh') by module path and rank."""
    if not is_hyperball_constrained(name, param):
        return "adam"
    if "lm_head" in name:
        return "adamh"
    if kind == OptimizerKind.ADAMH:
        return "adamh"
    return "muonh"


def _param_shard_weight(
    name: str, param: torch.Tensor, *, ep_size: int, world_size: int
) -> float:
    if ep_size > 1 and ".moe.experts." in name:
        # With decoupled (edp, ep) expert sharding, every rank holds a unique expert slice.
        return 1.0
    if not hasattr(param, "device_mesh") and world_size > 1:
        return 1.0 / float(world_size)
    return 1.0


@torch.no_grad()
def clip_grad_norm_with_stats_distributed(
    params: Iterable[tuple[str, torch.Tensor]],
    max_grad_norm: float | None,
    *,
    cp_size: int = 1,
    ep_size: int = 1,
) -> GradNormStats:
    """Compute global and unconstrained gradient L2 norms across FSDP2/EP/CP and clip."""
    _ = cp_size
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    g_locals: list[torch.Tensor] = []
    g_fp32s: list[torch.Tensor] = []
    weights: list[float] = []
    uncon_weights: list[float] = []

    for name, p in params:
        if p.grad is None:
            continue
        g_local = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
        g_locals.append(g_local)
        g_fp32s.append(g_local if g_local.dtype == torch.float32 else g_local.float())
        sw = _param_shard_weight(name, p, ep_size=ep_size, world_size=world_size)
        weights.append(sw)
        uncon_weights.append(sw if not is_hyperball_constrained(name, p) else 0.0)

    if not g_locals:
        return GradNormStats(total=0.0, unconstrained=0.0)

    device = g_locals[0].device
    norms = torch._foreach_norm(g_fp32s, 2.0)
    sq_vec = torch.stack(norms).float().square()
    w_vec = torch.tensor(weights, dtype=torch.float32, device=device)
    uw_vec = torch.tensor(uncon_weights, dtype=torch.float32, device=device)
    pair = torch.stack([(sq_vec * w_vec).sum(), (sq_vec * uw_vec).sum()])

    if dist.is_initialized():
        dist.all_reduce(pair, op=dist.ReduceOp.SUM)

    total_norm = float(pair[0].clamp(min=0.0).sqrt().item())
    uncon_norm = float(pair[1].clamp(min=0.0).sqrt().item())
    if max_grad_norm is not None and max_grad_norm > 0.0 and total_norm > max_grad_norm:
        scale = max_grad_norm / (total_norm + 1e-6)
        torch._foreach_mul_(g_locals, scale)
    return GradNormStats(total=total_norm, unconstrained=uncon_norm)


@torch.no_grad()
def clip_grad_norm_distributed(
    params: Iterable[tuple[str, torch.Tensor]],
    max_grad_norm: float | None,
    *,
    cp_size: int = 1,
    ep_size: int = 1,
) -> float:
    """Compute global gradient L2 norm across FSDP2/EP/CP and clip in place if enabled."""
    return clip_grad_norm_with_stats_distributed(
        params, max_grad_norm, cp_size=cp_size, ep_size=ep_size
    ).total


def _is_1d_shard0_dtensor(tensor: torch.Tensor) -> bool:
    mesh = getattr(tensor, "device_mesh", None)
    placements = getattr(tensor, "placements", None)
    return (
        mesh is not None
        and placements is not None
        and mesh.ndim == 1
        and placements == (Shard(0),)
    )


def _compute_muonh_orthogonal_updates(
    entries: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    steps: int,
    eps: float,
    out_dtype: torch.dtype | None = None,
) -> list[torch.Tensor]:
    """Compute Newton-Schulz updates for a list of (param, nesterov_local_fp32) pairs.

    - 3D tensors that are local or 1D Shard(0) (e.g. routed experts) run batched
      bmm/baddbmm NS directly on local slices with zero communication, grouped by
      canonical shape across all layers.
    - 2D tensors that are 1D Shard(0) DTensors with M % W == 0 are grouped by
      (mesh, shape) and owner-sharded via 2 all_to_all_single collectives so each
      rank runs batched NS on only 1/W of the matrices.
    """
    results: list[torch.Tensor | None] = [None] * len(entries)

    # 1. Partition entries by execution strategy.
    local_3d_groups: dict[tuple[int, int], list[tuple[int, torch.Tensor, bool]]] = (
        defaultdict(list)
    )
    local_2d_groups: dict[tuple[int, int], list[tuple[int, torch.Tensor, bool]]] = (
        defaultdict(list)
    )
    dist_2d_groups: dict[
        tuple[int, tuple[int, int]], list[tuple[int, torch.Tensor, torch.Tensor]]
    ] = defaultdict(list)
    fallback_indices: list[int] = []

    for idx, (p, nest_local) in enumerate(entries):
        has_mesh = hasattr(p, "device_mesh")
        if p.ndim == 3:
            if not has_mesh or _is_1d_shard0_dtensor(p):
                m, n = int(nest_local.shape[1]), int(nest_local.shape[2])
                trans = m > n
                canon = (n, m) if trans else (m, n)
                local_3d_groups[canon].append((idx, nest_local, trans))
            else:
                fallback_indices.append(idx)
        elif p.ndim == 2:
            if not has_mesh or (_is_1d_shard0_dtensor(p) and p.device_mesh.size() == 1):
                m, n = int(nest_local.shape[0]), int(nest_local.shape[1])
                trans = m > n
                canon = (n, m) if trans else (m, n)
                local_2d_groups[canon].append((idx, nest_local, trans))
            elif (
                _is_1d_shard0_dtensor(p)
                and dist.is_initialized()
                and p.shape[0] % p.device_mesh.size() == 0
            ):
                key = (id(p.device_mesh), (int(p.shape[0]), int(p.shape[1])))
                dist_2d_groups[key].append((idx, p, nest_local))
            else:
                fallback_indices.append(idx)
        else:
            fallback_indices.append(idx)

    # 2. Local / Shard(0) 3D batched NS across layers in bounded chunks.
    for items_3d in local_3d_groups.values():
        chunk_items: list[tuple[int, int, bool]] = []
        chunk_tensors: list[torch.Tensor] = []
        chunk_rows = 0

        def _flush_3d() -> None:
            nonlocal chunk_items, chunk_tensors, chunk_rows
            if not chunk_tensors:
                return
            stacked = torch.cat(chunk_tensors, dim=0)
            ortho = zeropower_via_newtonschulz5_batched(stacked, steps=steps, eps=eps)
            offset = 0
            for orig_idx, b_sz, was_trans in chunk_items:
                part = ortho[offset : offset + b_sz]
                if was_trans:
                    part = part.transpose(-2, -1).contiguous()
                results[orig_idx] = part
                offset += b_sz
            chunk_items = []
            chunk_tensors = []
            chunk_rows = 0

        for orig_idx, t, trans in items_3d:
            b_sz = int(t.shape[0])
            if chunk_rows > 0 and chunk_rows + b_sz > _NS_BATCH_CHUNK:
                _flush_3d()
            work_t = t.transpose(-2, -1).contiguous() if trans else t
            chunk_items.append((orig_idx, b_sz, trans))
            chunk_tensors.append(work_t)
            chunk_rows += b_sz
        _flush_3d()

    # 3. Local 2D batched NS across layers.
    for items_2d in local_2d_groups.values():
        work_list = [(t.T.contiguous() if trans else t) for _idx, t, trans in items_2d]
        stacked = torch.stack(work_list, dim=0)
        ortho = zeropower_via_newtonschulz5_batched(stacked, steps=steps, eps=eps)
        for pos, (orig_idx, _t, trans) in enumerate(items_2d):
            mat = ortho[pos]
            results[orig_idx] = mat.T.contiguous() if trans else mat

    # 4. Distributed 1D Shard(0) 2D owner-sharded batched NS via all_to_all_single.
    for (_mesh_id, (full_m, full_n)), group_items in dist_2d_groups.items():
        first_p = group_items[0][1]
        mesh = first_p.device_mesh
        w = int(mesh.size())
        pg = mesh.get_group()
        m_local = full_m // w
        device = group_items[0][2].device
        comm_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

        k = len(group_items)
        b_per_rank = (k + w - 1) // w
        k_pad = b_per_rank * w

        send_buf = torch.zeros(
            (w, b_per_rank, m_local, full_n), dtype=comm_dtype, device=device
        )
        for pos, (_orig_idx, _p, nest_local) in enumerate(group_items):
            owner_r = pos // b_per_rank
            slot_b = pos % b_per_rank
            send_buf[owner_r, slot_b].copy_(nest_local.to(comm_dtype))

        recv_buf = torch.empty_like(send_buf)
        dist.all_to_all_single(recv_buf, send_buf, group=pg)

        # recv_buf[src, b] is rank src's row slice of matrix (my_rank * b_per_rank + b).
        owned_full = (
            recv_buf.transpose(0, 1).contiguous().view(b_per_rank, full_m, full_n)
        )
        owned_ortho = zeropower_via_newtonschulz5_batched(
            owned_full, steps=steps, eps=eps
        )
        send_back = (
            owned_ortho.view(b_per_rank, w, m_local, full_n)
            .transpose(0, 1)
            .contiguous()
        )
        back_buf = torch.empty_like(send_back)
        dist.all_to_all_single(back_buf, send_back, group=pg)

        for pos, (orig_idx, _p, _nest_local) in enumerate(group_items):
            owner_r = pos // b_per_rank
            slot_b = pos % b_per_rank
            out_t = back_buf[owner_r, slot_b]
            target_dt = out_dtype if out_dtype is not None else torch.float32
            results[orig_idx] = (
                out_t if out_t.dtype == target_dt else out_t.to(target_dt)
            )
        assert k_pad >= k

    # 5. Generic fallback for uneven Shard(0) or arbitrary DTensor placements.
    for idx in fallback_indices:
        p, nest_local = entries[idx]
        target_dt = out_dtype if out_dtype is not None else torch.float32
        if hasattr(p, "device_mesh"):
            nest_dt = DTensor.from_local(
                nest_local.to(p.to_local().dtype),
                p.device_mesh,
                p.placements,
                shape=p.shape,
                stride=p.stride(),
            )
            full_g = nest_dt.full_tensor()
            if full_g.ndim == 2:
                full_u = zeropower_via_newtonschulz5(full_g, steps=steps, eps=eps)
            else:
                full_u = zeropower_via_newtonschulz5_batched(
                    full_g, steps=steps, eps=eps
                )
            u_dt = distribute_tensor(full_u, p.device_mesh, p.placements)
            results[idx] = u_dt.to_local().to(target_dt)
        elif nest_local.ndim == 2:
            results[idx] = zeropower_via_newtonschulz5(
                nest_local, steps=steps, eps=eps
            ).to(target_dt)
        else:
            results[idx] = zeropower_via_newtonschulz5_batched(
                nest_local, steps=steps, eps=eps
            ).to(target_dt)

    return [r for r in results if r is not None]


def _batched_hyperball_2d_update(
    params: list[torch.Tensor],
    p_locals: list[torch.Tensor],
    u_fp32s: list[torch.Tensor],
    lrs: list[float],
    shard_weights: list[float],
) -> torch.Tensor:
    """Apply norm-preserving 2D hyperball step with 2 batched all-reduces per mesh."""
    device = p_locals[0].device
    total_u_sq = torch.zeros((), dtype=torch.float32, device=device)

    # Group by device_mesh identity so each mesh executes only 2 batched collectives.
    by_mesh: dict[int, tuple[Any | None, list[int]]] = {}
    for idx, p in enumerate(params):
        mesh = getattr(p, "device_mesh", None)
        mid = id(mesh) if mesh is not None else 0
        if mid not in by_mesh:
            by_mesh[mid] = (mesh, [])
        by_mesh[mid][1].append(idx)

    for mesh, idxs in by_mesh.values():
        n = len(idxs)
        sub_p_locals = [p_locals[i] for i in idxs]
        sub_p_fp32 = [
            pl if pl.dtype == torch.float32 else pl.float() for pl in sub_p_locals
        ]
        sub_u_fp32 = [u_fp32s[i] for i in idxs]
        sub_lrs = torch.tensor(
            [lrs[i] for i in idxs], dtype=torch.float32, device=device
        )
        sub_sw = torch.tensor(
            [shard_weights[i] for i in idxs], dtype=torch.float32, device=device
        )

        p_norms_loc = torch._foreach_norm(sub_p_fp32, 2.0)
        u_norms_loc = torch._foreach_norm(sub_u_fp32, 2.0)
        pq_sq = torch.cat(
            [
                torch.stack(p_norms_loc).float().square(),
                torch.stack(u_norms_loc).float().square(),
            ]
        )
        _global_sum_mesh(pq_sq, mesh)

        p_norms = pq_sq[:n].sqrt()
        u_norms = pq_sq[n:].sqrt().clamp(min=_NORM_FLOOR)
        alphas = (-sub_lrs) * (p_norms / u_norms)

        scaled_u = torch._foreach_mul(sub_u_fp32, list(alphas.unbind(0)))
        p_mids = torch._foreach_add(sub_p_fp32, scaled_u)

        mid_norms_loc = torch._foreach_norm(p_mids, 2.0)
        mid_sq = torch.stack(mid_norms_loc).float().square()
        _global_sum_mesh(mid_sq, mesh)
        mid_norms = mid_sq.sqrt().clamp(min=_NORM_FLOOR)
        scales = p_norms / mid_norms

        torch._foreach_mul_(p_mids, list(scales.unbind(0)))

        # Compute realized update norm against pre-step weights (handling non-fp32 storage).
        all_fp32 = all(pl.dtype == torch.float32 for pl in sub_p_locals)
        if all_fp32:
            deltas = torch._foreach_sub(p_mids, sub_p_fp32)
            delta_norms = torch._foreach_norm(deltas, 2.0)
            total_u_sq = (
                total_u_sq + (torch.stack(delta_norms).float().square() * sub_sw).sum()
            )
            torch._foreach_copy_(sub_p_locals, p_mids)
        else:
            for j, pl in enumerate(sub_p_locals):
                p_new_cast = p_mids[j].to(pl.dtype)
                delta = p_new_cast.float() - sub_p_fp32[j]
                total_u_sq = total_u_sq + delta.square().sum() * sub_sw[j]
                pl.copy_(p_new_cast)

    return total_u_sq


def _zeros_matching_placement(param: torch.Tensor) -> torch.Tensor:
    if hasattr(param, "device_mesh"):
        p_local = param.to_local()
        return DTensor.from_local(
            torch.zeros_like(p_local, dtype=torch.float32),
            param.device_mesh,
            param.placements,
            shape=param.shape,
            stride=param.stride(),
        )
    return torch.zeros_like(param, dtype=torch.float32)


class MarinHyperballOptimizer(Optimizer):
    """Unified PyTorch implementation of Marin's AdamH and MuonH optimizers."""

    def __init__(
        self,
        named_parameters: Iterable[tuple[str, torch.Tensor]],
        config: HyperballOptimizerConfig,
        *,
        cp_size: int = 1,
        ep_size: int = 1,
    ) -> None:
        groups_by_role: dict[str, list[torch.Tensor]] = {
            "adam": [],
            "adamh": [],
            "muonh": [],
        }
        self._param_names: dict[int, str] = {}
        for name, param in named_parameters:
            if not param.requires_grad:
                continue
            role = classify_parameter_role(name, param, config.kind)
            groups_by_role[role].append(param)
            self._param_names[id(param)] = name

        param_groups = []
        for role, plist in groups_by_role.items():
            if not plist:
                continue
            lr = config.adam_lr if role == "adam" else config.learning_rate
            param_groups.append({"params": plist, "role": role, "lr": lr})

        defaults: dict[str, Any] = {
            "lr": config.learning_rate,
            "beta1": config.beta1,
            "beta2": config.beta2,
            "epsilon": config.epsilon,
            "momentum": config.momentum,
            "nesterov": config.nesterov,
            "ns_steps": config.ns_steps,
            "muon_epsilon": config.muon_epsilon,
        }
        super().__init__(param_groups, defaults)
        self.config = config
        self.base_lrs = {
            "adam": config.adam_lr,
            "adamh": config.learning_rate,
            "muonh": config.learning_rate,
        }
        self._cp_size = max(1, int(cp_size))
        self._ep_size = max(1, int(ep_size))
        self.last_step_norms: StepNormStats = _ZERO_STEP_NORMS
        self._hyperball_ref_norms: torch.Tensor | None = None
        self.capture_hyperball_reference_norms()

    @torch.no_grad()
    def _compute_constrained_norms(self) -> torch.Tensor | None:
        by_mesh_2d: dict[int, tuple[Any | None, list[torch.Tensor]]] = {}
        slices_3d: list[torch.Tensor] = []
        device: torch.device | None = None

        for group in self.param_groups:
            if str(group["role"]) == "adam":
                continue
            for p in group["params"]:
                p_local = p.to_local() if hasattr(p, "to_local") else p
                if device is None:
                    device = p_local.device
                if p.ndim == 2:
                    mesh = getattr(p, "device_mesh", None)
                    mid = id(mesh) if mesh is not None else 0
                    if mid not in by_mesh_2d:
                        by_mesh_2d[mid] = (mesh, [])
                    by_mesh_2d[mid][1].append(
                        p_local if p_local.dtype == torch.float32 else p_local.float()
                    )
                else:
                    if p_local.shape[0] == 0:
                        continue
                    reduce_dims = tuple(range(1, p_local.ndim))
                    slices_3d.append(
                        torch.linalg.vector_norm(
                            p_local, dim=reduce_dims, dtype=torch.float32
                        )
                    )

        parts: list[torch.Tensor] = []
        for mesh, sub_fp32 in by_mesh_2d.values():
            sq = torch.stack(torch._foreach_norm(sub_fp32, 2.0)).float().square()
            _global_sum_mesh(sq, mesh)
            parts.append(sq.clamp(min=0.0).sqrt())
        parts.extend(slices_3d)
        if not parts:
            return None
        return torch.cat(parts, dim=0)

    @torch.no_grad()
    def capture_hyperball_reference_norms(self) -> None:
        """Snapshot reference sphere norms ``||W_0||_F`` for Hyperball drift tracking."""
        norms = self._compute_constrained_norms()
        self._hyperball_ref_norms = (
            norms.detach().clone() if norms is not None else None
        )

    @torch.no_grad()
    def compute_hyperball_max_drift(
        self, *, reduce_distributed: bool = True
    ) -> torch.Tensor:
        """Compute max relative Frobenius deviation ``| ||W||_F / ||W_0||_F - 1 |``."""
        cur = self._compute_constrained_norms()
        if cur is None or self._hyperball_ref_norms is None:
            first_p = (
                self.param_groups[0]["params"][0]
                if self.param_groups and self.param_groups[0]["params"]
                else None
            )
            dev = (
                first_p.to_local().device
                if (first_p is not None and hasattr(first_p, "to_local"))
                else (first_p.device if first_p is not None else torch.device("cpu"))
            )
            return torch.zeros((), dtype=torch.float32, device=dev)
        drift = (
            (cur / self._hyperball_ref_norms.clamp(min=_NORM_FLOOR) - 1.0).abs().max()
        )
        if reduce_distributed and dist.is_initialized():
            dist.all_reduce(drift, op=dist.ReduceOp.MAX)
        return drift

    def initialize_state(self) -> None:
        """Eagerly allocate zero optimizer moments matching DTensor placements for DCP."""
        for group in self.param_groups:
            role = str(group["role"])
            for p in group["params"]:
                state = self.state[p]
                if len(state) > 0:
                    continue
                state["step"] = torch.zeros((), dtype=torch.float32)
                if role in ("adam", "adamh"):
                    state["exp_avg"] = _zeros_matching_placement(p)
                    state["exp_avg_sq"] = _zeros_matching_placement(p)
                else:
                    state["momentum_buffer"] = _zeros_matching_placement(p)

    def set_lr_multiplier(self, multiplier: float) -> None:
        """Scale all parameter group learning rates deterministically by schedule factor."""
        for group in self.param_groups:
            role = str(group["role"])
            group["lr"] = self.base_lrs[role] * multiplier

    def _can_use_triton_cuda(self) -> bool:
        has_cuda = False
        for group in self.param_groups:
            role = str(group["role"])
            group_step: float | None = None
            for p in group["params"]:
                p_local = p.to_local() if hasattr(p, "to_local") else p
                if not (
                    p_local.is_cuda
                    and p_local.dtype == torch.float32
                    and p_local.is_contiguous()
                ):
                    return False
                has_cuda = True
                if p.grad is None:
                    continue
                g_local = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
                if not (
                    g_local.is_cuda
                    and g_local.dtype == torch.float32
                    and g_local.is_contiguous()
                ):
                    return False
                state = self.state[p]
                step_t = state["step"]
                if step_t.device.type != "cpu":
                    step_t = step_t.cpu()
                    state["step"] = step_t
                sv = float(step_t.item())
                if group_step is None:
                    group_step = sv
                elif sv != group_step:
                    return False
                if role in ("adam", "adamh"):
                    for key in ("exp_avg", "exp_avg_sq"):
                        s_t = state[key]
                        s_loc = s_t.to_local() if hasattr(s_t, "to_local") else s_t
                        if not (
                            s_loc.is_cuda
                            and s_loc.dtype == torch.float32
                            and s_loc.is_contiguous()
                        ):
                            return False
                else:
                    s_t = state["momentum_buffer"]
                    s_loc = s_t.to_local() if hasattr(s_t, "to_local") else s_t
                    if not (
                        s_loc.is_cuda
                        and s_loc.dtype == torch.float32
                        and s_loc.is_contiguous()
                    ):
                        return False
        return has_cuda

    def _step_triton_cuda(self) -> None:
        from marin_dna.training._triton_optim import (
            compute_hyperball_alpha_scale,
            triton_adam_mt_step_inplace,
            triton_adamh_mt_pass1_buckets,
            triton_adamh_mt_pass2_buckets,
            triton_hyperball_mt_apply_bf16,
            triton_hyperball_mt_stats_bf16,
            triton_muon_momentum_mt_inplace,
        )

        world_size = dist.get_world_size() if dist.is_initialized() else 1
        first_p = self.param_groups[0]["params"][0]
        device = (
            first_p.to_local().device
            if hasattr(first_p, "to_local")
            else first_p.device
        )
        # [total_w_sq, total_u_sq, uncon_w_sq, uncon_u_sq] in FP64.
        norm_acc = torch.zeros(4, dtype=torch.float64, device=device)

        # Collect hyperball slices across adamh + muonh, grouped by mesh for contiguous reduce.
        # 2D mesh groups: mesh_id -> (mesh_obj, list of slice specs)
        # 3D local slices: list of slice specs (no collective needed)
        adamh_meta: dict[str, float] = {}
        adamh_2d_by_mesh: dict[int, tuple[Any | None, list[tuple[Any, ...]]]] = {}
        adamh_3d_slices: list[tuple[Any, ...]] = []
        muonh_2d_by_mesh: dict[int, tuple[Any | None, list[tuple[Any, ...]]]] = {}
        muonh_3d_slices: list[tuple[Any, ...]] = []
        keep_ortho_refs: list[torch.Tensor] = []

        for group in self.param_groups:
            role = str(group["role"])
            lr = float(group["lr"])
            beta1 = float(group["beta1"])
            beta2 = float(group["beta2"])
            eps = float(group["epsilon"])
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_steps = int(group["ns_steps"])
            muon_eps = float(group["muon_epsilon"])

            adam_entries: list[
                tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]
            ] = []
            muon_params: list[torch.Tensor] = []
            muon_p_locals: list[torch.Tensor] = []
            muon_g_locals: list[torch.Tensor] = []
            muon_buf_locals: list[torch.Tensor] = []
            muon_sws: list[float] = []
            step_t_val = 0

            for p in group["params"]:
                p_local = p.to_local() if hasattr(p, "to_local") else p
                name = self._param_names.get(id(p), "")
                sw = _param_shard_weight(
                    name, p, ep_size=self._ep_size, world_size=world_size
                )
                if p.grad is None:
                    w_sq = p_local.square().sum(dtype=torch.float64) * sw
                    norm_acc[0] += w_sq
                    if role == "adam":
                        norm_acc[2] += w_sq
                    continue

                g_local = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
                state = self.state[p]
                step_tensor = state["step"]
                if step_tensor.device.type != "cpu":
                    step_tensor = step_tensor.cpu()
                    state["step"] = step_tensor
                step_tensor.add_(1.0)
                step_t_val = int(step_tensor.item())

                if role == "adam":
                    m_s = state["exp_avg"]
                    v_s = state["exp_avg_sq"]
                    m_local = m_s.to_local() if hasattr(m_s, "to_local") else m_s
                    v_local = v_s.to_local() if hasattr(v_s, "to_local") else v_s
                    adam_entries.append((p_local, g_local, m_local, v_local, sw))
                elif role == "adamh":
                    m_s = state["exp_avg"]
                    v_s = state["exp_avg_sq"]
                    m_local = m_s.to_local() if hasattr(m_s, "to_local") else m_s
                    v_local = v_s.to_local() if hasattr(v_s, "to_local") else v_s
                    inv_bc1 = 1.0 / (1.0 - beta1**step_t_val)
                    inv_bc2 = 1.0 / (1.0 - beta2**step_t_val)
                    adamh_meta = {
                        "beta1": beta1,
                        "beta2": beta2,
                        "inv_bc1": inv_bc1,
                        "inv_bc2": inv_bc2,
                        "eps": eps,
                    }
                    if p.ndim == 2:
                        mesh = getattr(p, "device_mesh", None)
                        mid = id(mesh) if mesh is not None else 0
                        if mid not in adamh_2d_by_mesh:
                            adamh_2d_by_mesh[mid] = (mesh, [])
                        adamh_2d_by_mesh[mid][1].append(
                            (
                                p_local.data_ptr(),
                                g_local.data_ptr(),
                                m_local.data_ptr(),
                                v_local.data_ptr(),
                                int(p_local.numel()),
                                lr,
                                sw,
                            )
                        )
                    else:
                        num_slices = int(p_local.shape[0])
                        if num_slices == 0:
                            continue
                        slice_numel = int(p_local.numel()) // num_slices
                        stride_bytes = slice_numel * 4
                        p0 = p_local.data_ptr()
                        g0 = g_local.data_ptr()
                        m0 = m_local.data_ptr()
                        v0 = v_local.data_ptr()
                        for s_i in range(num_slices):
                            off_b = s_i * stride_bytes
                            adamh_3d_slices.append(
                                (
                                    p0 + off_b,
                                    g0 + off_b,
                                    m0 + off_b,
                                    v0 + off_b,
                                    slice_numel,
                                    lr,
                                    sw,
                                )
                            )
                else:
                    b_s = state["momentum_buffer"]
                    buf_local = b_s.to_local() if hasattr(b_s, "to_local") else b_s
                    muon_params.append(p)
                    muon_p_locals.append(p_local)
                    muon_g_locals.append(g_local)
                    muon_buf_locals.append(buf_local)
                    muon_sws.append(sw)

            if adam_entries:
                adam_stats = torch.zeros(2, dtype=torch.float64, device=device)
                triton_adam_mt_step_inplace(
                    adam_entries,
                    adam_stats,
                    lr=lr,
                    beta1=beta1,
                    beta2=beta2,
                    inv_bc1=1.0 / (1.0 - beta1**step_t_val),
                    inv_bc2=1.0 / (1.0 - beta2**step_t_val),
                    eps=eps,
                )
                norm_acc[0] += adam_stats[0]
                norm_acc[1] += adam_stats[1]
                norm_acc[2] += adam_stats[0]
                norm_acc[3] += adam_stats[1]

            if muon_params:
                nest_list = triton_muon_momentum_mt_inplace(
                    muon_g_locals,
                    muon_buf_locals,
                    momentum=momentum,
                    nesterov=nesterov,
                )
                ortho_list = _compute_muonh_orthogonal_updates(
                    list(zip(muon_params, nest_list, strict=True)),
                    steps=ns_steps,
                    eps=muon_eps,
                    out_dtype=torch.bfloat16,
                )
                # Keep ortho tensors alive across all muonh groups until Pass 2 finishes.
                group_ortho_refs = [o.contiguous() for o in ortho_list]
                keep_ortho_refs.extend(group_ortho_refs)
                for p, p_local, ortho_c, sw in zip(
                    muon_params,
                    muon_p_locals,
                    group_ortho_refs,
                    muon_sws,
                    strict=True,
                ):
                    if p.ndim == 2:
                        mesh = getattr(p, "device_mesh", None)
                        mid = id(mesh) if mesh is not None else 0
                        if mid not in muonh_2d_by_mesh:
                            muonh_2d_by_mesh[mid] = (mesh, [])
                        muonh_2d_by_mesh[mid][1].append(
                            (
                                p_local.data_ptr(),
                                ortho_c.data_ptr(),
                                int(p_local.numel()),
                                lr,
                                sw,
                            )
                        )
                    else:
                        num_slices = int(p_local.shape[0])
                        if num_slices == 0:
                            continue
                        slice_numel = int(p_local.numel()) // num_slices
                        p0 = p_local.data_ptr()
                        u0 = ortho_c.data_ptr()
                        p_stride_b = slice_numel * 4
                        u_stride_b = slice_numel * 2
                        for s_i in range(num_slices):
                            muonh_3d_slices.append(
                                (
                                    p0 + s_i * p_stride_b,
                                    u0 + s_i * u_stride_b,
                                    slice_numel,
                                    lr,
                                    sw,
                                )
                            )

        # Assign contiguous stat_ids grouped by mesh in deterministic parameter insertion order.
        all_mesh_ids = list(
            dict.fromkeys([*adamh_2d_by_mesh.keys(), *muonh_2d_by_mesh.keys()])
        )
        mesh_ranges: list[tuple[Any | None, int, int]] = []
        adamh_indexed: list[tuple[int, tuple[Any, ...]]] = []
        muonh_indexed: list[tuple[int, tuple[Any, ...]]] = []
        all_lrs: list[float] = []
        all_sws: list[float] = []
        cur_stat_id = 0

        for mid in all_mesh_ids:
            mesh_obj = (
                adamh_2d_by_mesh[mid][0]
                if mid in adamh_2d_by_mesh
                else muonh_2d_by_mesh[mid][0]
            )
            start_id = cur_stat_id
            if mid in adamh_2d_by_mesh:
                for spec in adamh_2d_by_mesh[mid][1]:
                    adamh_indexed.append((cur_stat_id, spec))
                    all_lrs.append(float(spec[5]))
                    all_sws.append(float(spec[6]))
                    cur_stat_id += 1
            if mid in muonh_2d_by_mesh:
                for spec in muonh_2d_by_mesh[mid][1]:
                    muonh_indexed.append((cur_stat_id, spec))
                    all_lrs.append(float(spec[3]))
                    all_sws.append(float(spec[4]))
                    cur_stat_id += 1
            mesh_ranges.append((mesh_obj, start_id, cur_stat_id))

        for spec in adamh_3d_slices:
            adamh_indexed.append((cur_stat_id, spec))
            all_lrs.append(float(spec[5]))
            all_sws.append(float(spec[6]))
            cur_stat_id += 1
        for spec in muonh_3d_slices:
            muonh_indexed.append((cur_stat_id, spec))
            all_lrs.append(float(spec[3]))
            all_sws.append(float(spec[4]))
            cur_stat_id += 1

        if cur_stat_id > 0:
            stats_all = torch.zeros(
                (cur_stat_id, 3), dtype=torch.float64, device=device
            )

            # Build pointer buckets grouped by slice_numel using 1 coalesced H2D transfer.
            adamh_buckets: dict[
                int,
                tuple[
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                ],
            ] = {}
            if adamh_indexed:
                raw_a: dict[int, list[tuple[int, tuple[Any, ...]]]] = defaultdict(list)
                for sid, spec in adamh_indexed:
                    raw_a[int(spec[4])].append((sid, spec))
                a_p: list[int] = []
                a_g: list[int] = []
                a_m: list[int] = []
                a_v: list[int] = []
                a_id: list[int] = []
                a_sw: list[float] = []
                a_spans: list[tuple[int, int, int]] = []
                off = 0
                for s_numel, items in raw_a.items():
                    for sid, spec in items:
                        a_p.append(spec[0])
                        a_g.append(spec[1])
                        a_m.append(spec[2])
                        a_v.append(spec[3])
                        a_id.append(sid)
                        a_sw.append(spec[6])
                    a_spans.append((s_numel, off, off + len(items)))
                    off += len(items)
                a_i64 = torch.tensor([a_p, a_g, a_m, a_v, a_id], dtype=torch.int64).to(
                    device, non_blocking=True
                )
                a_f64 = torch.tensor(a_sw, dtype=torch.float64).to(
                    device, non_blocking=True
                )
                for s_numel, s0, s1 in a_spans:
                    adamh_buckets[s_numel] = (
                        a_i64[0, s0:s1],
                        a_i64[1, s0:s1],
                        a_i64[2, s0:s1],
                        a_i64[3, s0:s1],
                        a_i64[4, s0:s1],
                        a_f64[s0:s1],
                    )
                triton_adamh_mt_pass1_buckets(
                    adamh_buckets,
                    stats_all,
                    beta1=adamh_meta["beta1"],
                    beta2=adamh_meta["beta2"],
                    inv_bc1=adamh_meta["inv_bc1"],
                    inv_bc2=adamh_meta["inv_bc2"],
                    eps=adamh_meta["eps"],
                )

            muonh_buckets: dict[
                int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            ] = {}
            if muonh_indexed:
                raw_m: dict[int, list[tuple[int, tuple[Any, ...]]]] = defaultdict(list)
                for sid, spec in muonh_indexed:
                    raw_m[int(spec[2])].append((sid, spec))
                m_p: list[int] = []
                m_u: list[int] = []
                m_id: list[int] = []
                m_sw: list[float] = []
                m_spans: list[tuple[int, int, int]] = []
                off = 0
                for s_numel, items in raw_m.items():
                    for sid, spec in items:
                        m_p.append(spec[0])
                        m_u.append(spec[1])
                        m_id.append(sid)
                        m_sw.append(spec[4])
                    m_spans.append((s_numel, off, off + len(items)))
                    off += len(items)
                m_i64 = torch.tensor([m_p, m_u, m_id], dtype=torch.int64).to(
                    device, non_blocking=True
                )
                m_f64 = torch.tensor(m_sw, dtype=torch.float64).to(
                    device, non_blocking=True
                )
                for s_numel, s0, s1 in m_spans:
                    muonh_buckets[s_numel] = (
                        m_i64[0, s0:s1],
                        m_i64[1, s0:s1],
                        m_i64[2, s0:s1],
                        m_f64[s0:s1],
                    )
                triton_hyperball_mt_stats_bf16(muonh_buckets, stats_all)

            # Record pre-step local weighted p_sq BEFORE global mesh reduction.
            meta_f64 = torch.tensor([all_sws, all_lrs], dtype=torch.float64).to(
                device, non_blocking=True
            )
            sw_vec, lr_vec = meta_f64[0], meta_f64[1]
            norm_acc[0] += (stats_all[:, 0] * sw_vec).sum()

            for mesh_obj, s0, s1 in mesh_ranges:
                if mesh_obj is not None and s1 > s0:
                    _global_sum_mesh(stats_all[s0:s1], mesh_obj)

            alpha_all, scale_all = compute_hyperball_alpha_scale(stats_all, lr_vec)

            if adamh_buckets:
                triton_adamh_mt_pass2_buckets(
                    adamh_buckets,
                    alpha_all,
                    scale_all,
                    norm_acc[1:2],
                    inv_bc1=adamh_meta["inv_bc1"],
                    inv_bc2=adamh_meta["inv_bc2"],
                    eps=adamh_meta["eps"],
                )
            if muonh_buckets:
                triton_hyperball_mt_apply_bf16(
                    muonh_buckets,
                    alpha_all,
                    scale_all,
                    norm_acc[1:2],
                )
            keep_ortho_refs.clear()

        if dist.is_initialized():
            dist.all_reduce(norm_acc, op=dist.ReduceOp.SUM)
        vals = norm_acc.clamp(min=0.0).sqrt().tolist()
        w_norm, u_norm, uw_norm, uu_norm = (
            float(vals[0]),
            float(vals[1]),
            float(vals[2]),
            float(vals[3]),
        )
        self.last_step_norms = StepNormStats(
            weight_norm=w_norm,
            update_norm=u_norm,
            update_weight_ratio=(u_norm / w_norm) if w_norm > 0.0 else 0.0,
            unconstrained_weight_norm=uw_norm,
            unconstrained_update_norm=uu_norm,
            unconstrained_update_weight_ratio=(
                (uu_norm / uw_norm) if uw_norm > 0.0 else 0.0
            ),
        )

    @torch.no_grad()
    def step(self, closure: Any = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self.initialize_state()

        if self._can_use_triton_cuda():
            self._step_triton_cuda()
            return loss

        world_size = dist.get_world_size() if dist.is_initialized() else 1

        # 1. Pre-step global and unconstrained weight L2 norms (batched via _foreach_norm).
        all_p_fp32: list[torch.Tensor] = []
        all_w_weights: list[float] = []
        uncon_p_fp32: list[torch.Tensor] = []
        uncon_w_weights: list[float] = []
        device: torch.device | None = None

        for group in self.param_groups:
            role = str(group["role"])
            for p in group["params"]:
                p_local = p.to_local() if hasattr(p, "to_local") else p
                if device is None:
                    device = p_local.device
                name = self._param_names.get(id(p), "")
                sw = _param_shard_weight(
                    name, p, ep_size=self._ep_size, world_size=world_size
                )
                pf = p_local if p_local.dtype == torch.float32 else p_local.float()
                all_p_fp32.append(pf)
                all_w_weights.append(sw)
                if role == "adam":
                    uncon_p_fp32.append(pf)
                    uncon_w_weights.append(sw)

        if device is None:
            self.last_step_norms = _ZERO_STEP_NORMS
            return loss

        all_norms = torch._foreach_norm(all_p_fp32, 2.0)
        total_w_sq = (
            torch.stack(all_norms).float().square()
            * torch.tensor(all_w_weights, dtype=torch.float32, device=device)
        ).sum()
        if uncon_p_fp32:
            uncon_norms = torch._foreach_norm(uncon_p_fp32, 2.0)
            uncon_w_sq = (
                torch.stack(uncon_norms).float().square()
                * torch.tensor(uncon_w_weights, dtype=torch.float32, device=device)
            ).sum()
        else:
            uncon_w_sq = torch.zeros((), dtype=torch.float32, device=device)

        total_u_sq = torch.zeros((), dtype=torch.float32, device=device)
        uncon_u_sq = torch.zeros((), dtype=torch.float32, device=device)

        # Accumulate 2D hyperball updates across adamh + muonh for 2 total collectives.
        hb2d_params: list[torch.Tensor] = []
        hb2d_p_locals: list[torch.Tensor] = []
        hb2d_u_fp32s: list[torch.Tensor] = []
        hb2d_lrs: list[float] = []
        hb2d_sws: list[float] = []

        # 2. Process each parameter group with vectorized multi-tensor ops.
        for group in self.param_groups:
            role = str(group["role"])
            lr = float(group["lr"])
            beta1 = float(group["beta1"])
            beta2 = float(group["beta2"])
            eps = float(group["epsilon"])
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_steps = int(group["ns_steps"])
            muon_eps = float(group["muon_epsilon"])

            active_params = [p for p in group["params"] if p.grad is not None]
            if not active_params:
                continue

            p_locals: list[torch.Tensor] = []
            g_fp32s: list[torch.Tensor] = []
            sws: list[float] = []
            steps_t: list[int] = []

            for p in active_params:
                p_local = p.to_local() if hasattr(p, "to_local") else p
                g = p.grad
                assert g is not None
                g_local = g.to_local() if hasattr(g, "to_local") else g
                state = self.state[p]
                step_tensor = state["step"]
                if step_tensor.device.type != "cpu":
                    step_tensor = step_tensor.cpu()
                    state["step"] = step_tensor
                step_tensor.add_(1.0)
                steps_t.append(int(step_tensor.item()))

                name = self._param_names.get(id(p), "")
                p_locals.append(p_local)
                g_fp32s.append(
                    g_local if g_local.dtype == torch.float32 else g_local.float()
                )
                sws.append(
                    _param_shard_weight(
                        name, p, ep_size=self._ep_size, world_size=world_size
                    )
                )

            if role in ("adam", "adamh"):
                m_locals: list[torch.Tensor] = []
                v_locals: list[torch.Tensor] = []
                for p in active_params:
                    m_s = self.state[p]["exp_avg"]
                    v_s = self.state[p]["exp_avg_sq"]
                    m_locals.append(m_s.to_local() if hasattr(m_s, "to_local") else m_s)
                    v_locals.append(v_s.to_local() if hasattr(v_s, "to_local") else v_s)

                torch._foreach_mul_(m_locals, beta1)
                torch._foreach_add_(m_locals, g_fp32s, alpha=1.0 - beta1)
                torch._foreach_mul_(v_locals, beta2)
                torch._foreach_addcmul_(v_locals, g_fp32s, g_fp32s, value=1.0 - beta2)

                same_step = len(set(steps_t)) == 1
                if same_step:
                    t = steps_t[0]
                    inv_bc1 = 1.0 / (1.0 - beta1**t)
                    inv_bc2 = 1.0 / (1.0 - beta2**t)
                    m_hats = torch._foreach_mul(m_locals, inv_bc1)
                    v_hats = torch._foreach_mul(v_locals, inv_bc2)
                else:
                    m_hats = [
                        m / (1.0 - beta1**t)
                        for m, t in zip(m_locals, steps_t, strict=True)
                    ]
                    v_hats = [
                        v / (1.0 - beta2**t)
                        for v, t in zip(v_locals, steps_t, strict=True)
                    ]

                torch._foreach_sqrt_(v_hats)
                torch._foreach_add_(v_hats, eps)
                adam_us = torch._foreach_div(m_hats, v_hats)

                if role == "adam":
                    sw_t = torch.tensor(sws, dtype=torch.float32, device=device)
                    if all(pl.dtype == torch.float32 for pl in p_locals):
                        torch._foreach_add_(p_locals, adam_us, alpha=-lr)
                        u_norms = torch._foreach_norm(adam_us, 2.0)
                        step_u_sq = (
                            (torch.stack(u_norms).float() * lr).square() * sw_t
                        ).sum()
                    else:
                        step_u_sq = torch.zeros((), dtype=torch.float32, device=device)
                        for pl, au, sw_val in zip(p_locals, adam_us, sws, strict=True):
                            p_prev_f = pl.float()
                            p_new = (p_prev_f - lr * au).to(pl.dtype)
                            step_u_sq = (
                                step_u_sq
                                + (p_new.float() - p_prev_f).square().sum() * sw_val
                            )
                            pl.copy_(p_new)
                    total_u_sq = total_u_sq + step_u_sq
                    uncon_u_sq = uncon_u_sq + step_u_sq
                else:
                    for p, pl, au, sw_val in zip(
                        active_params, p_locals, adam_us, sws, strict=True
                    ):
                        if p.ndim == 2:
                            hb2d_params.append(p)
                            hb2d_p_locals.append(pl)
                            hb2d_u_fp32s.append(au)
                            hb2d_lrs.append(lr)
                            hb2d_sws.append(sw_val)
                        else:
                            pf = pl if pl.dtype == torch.float32 else pl.float()
                            reduce_dims = tuple(range(1, pf.ndim))
                            p_norm = (
                                pf.square().sum(dim=reduce_dims, keepdim=True).sqrt()
                            )
                            u_norm = (
                                au.square()
                                .sum(dim=reduce_dims, keepdim=True)
                                .sqrt()
                                .clamp(min=_NORM_FLOOR)
                            )
                            p_mid = pf - lr * au * (p_norm / u_norm)
                            mid_norm = (
                                p_mid.square()
                                .sum(dim=reduce_dims, keepdim=True)
                                .sqrt()
                                .clamp(min=_NORM_FLOOR)
                            )
                            p_new = (p_mid * (p_norm / mid_norm)).to(pl.dtype)
                            total_u_sq = (
                                total_u_sq
                                + (p_new.float() - pf).square().sum() * sw_val
                            )
                            pl.copy_(p_new)
            else:
                buf_locals: list[torch.Tensor] = []
                for p in active_params:
                    b_s = self.state[p]["momentum_buffer"]
                    buf_locals.append(
                        b_s.to_local() if hasattr(b_s, "to_local") else b_s
                    )

                torch._foreach_mul_(buf_locals, momentum)
                torch._foreach_add_(buf_locals, g_fp32s)
                if nesterov:
                    nesterov_locals = torch._foreach_add(
                        g_fp32s, torch._foreach_mul(buf_locals, momentum)
                    )
                else:
                    nesterov_locals = buf_locals

                ortho_locals = _compute_muonh_orthogonal_updates(
                    list(zip(active_params, nesterov_locals, strict=True)),
                    steps=ns_steps,
                    eps=muon_eps,
                )

                for p, pl, ortho_u, sw_val in zip(
                    active_params, p_locals, ortho_locals, sws, strict=True
                ):
                    if p.ndim == 2:
                        hb2d_params.append(p)
                        hb2d_p_locals.append(pl)
                        hb2d_u_fp32s.append(ortho_u)
                        hb2d_lrs.append(lr)
                        hb2d_sws.append(sw_val)
                    else:
                        pf = pl if pl.dtype == torch.float32 else pl.float()
                        reduce_dims = tuple(range(1, pf.ndim))
                        p_norm = pf.square().sum(dim=reduce_dims, keepdim=True).sqrt()
                        u_norm = (
                            ortho_u.square()
                            .sum(dim=reduce_dims, keepdim=True)
                            .sqrt()
                            .clamp(min=_NORM_FLOOR)
                        )
                        p_mid = pf - lr * ortho_u * (p_norm / u_norm)
                        mid_norm = (
                            p_mid.square()
                            .sum(dim=reduce_dims, keepdim=True)
                            .sqrt()
                            .clamp(min=_NORM_FLOOR)
                        )
                        p_new = (p_mid * (p_norm / mid_norm)).to(pl.dtype)
                        total_u_sq = (
                            total_u_sq + (p_new.float() - pf).square().sum() * sw_val
                        )
                        pl.copy_(p_new)

        if hb2d_params:
            total_u_sq = total_u_sq + _batched_hyperball_2d_update(
                hb2d_params, hb2d_p_locals, hb2d_u_fp32s, hb2d_lrs, hb2d_sws
            )

        norm_vec = torch.stack([total_w_sq, total_u_sq, uncon_w_sq, uncon_u_sq])
        if dist.is_initialized():
            dist.all_reduce(norm_vec, op=dist.ReduceOp.SUM)
        vals = norm_vec.clamp(min=0.0).sqrt().tolist()
        w_norm, u_norm, uw_norm, uu_norm = (
            float(vals[0]),
            float(vals[1]),
            float(vals[2]),
            float(vals[3]),
        )
        self.last_step_norms = StepNormStats(
            weight_norm=w_norm,
            update_norm=u_norm,
            update_weight_ratio=(u_norm / w_norm) if w_norm > 0.0 else 0.0,
            unconstrained_weight_norm=uw_norm,
            unconstrained_update_norm=uu_norm,
            unconstrained_update_weight_ratio=(
                (uu_norm / uw_norm) if uw_norm > 0.0 else 0.0
            ),
        )
        return loss
