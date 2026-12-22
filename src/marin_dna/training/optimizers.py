"""Marin AdamH (hyperball Adam) and MuonH (hyperball Newton-Schulz) optimizers."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, distribute_tensor
from torch.optim import Optimizer

# Quintic Newton-Schulz coefficients from NVIDIA-NeMo/Emerging-Optimizers (matching Levanter).
QUINTIC_COEFFICIENTS: tuple[tuple[float, float, float], ...] = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)

_NORM_FLOOR = 1e-10


class OptimizerKind(StrEnum):
    """Supported optimizer families."""

    ADAMH = "adamh"
    MUONH = "muonh"


@dataclass(frozen=True)
class HyperballOptimizerConfig:
    """Configuration matching Levanter's AdamHConfig and MuonHConfig."""

    kind: OptimizerKind = OptimizerKind.ADAMH
    learning_rate: float = 1e-3
    adam_lr: float = 6e-4
    beta1: float = 0.9062
    beta2: float = 0.95
    epsilon: float = 1e-8
    momentum: float = 0.95
    nesterov: bool = True
    ns_steps: int = 5
    muon_epsilon: float = 1e-8
    max_grad_norm: float | None = 1.0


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
        work = work.T
        transposed = True
    for i in range(steps):
        a, b, c = QUINTIC_COEFFICIENTS[i % len(QUINTIC_COEFFICIENTS)]
        gram = work @ work.T
        poly = b * gram + c * (gram @ gram)
        work = a * work + poly @ work
    if transposed:
        work = work.T
    return work.to(x.dtype)


def _global_sum(tensor: torch.Tensor, dtensor_ref: Any) -> torch.Tensor:
    if hasattr(dtensor_ref, "device_mesh") and dist.is_initialized():
        mesh = dtensor_ref.device_mesh
        for dim in range(mesh.ndim):
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=mesh.get_group(dim))
    return tensor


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


def classify_parameter_role(name: str, param: torch.Tensor, kind: OptimizerKind) -> str:
    """Assign Marin optimizer role ('adam', 'adamh', or 'muonh') by module path and rank."""
    if "embed_tokens" in name or "conv1d" in name or param.ndim < 2:
        return "adam"
    if "lm_head" in name:
        return "adamh"
    if kind == OptimizerKind.ADAMH:
        return "adamh"
    return "muonh"


@torch.no_grad()
def clip_grad_norm_distributed(
    params: Iterable[tuple[str, torch.Tensor]],
    max_grad_norm: float | None,
    *,
    cp_size: int = 1,
    ep_size: int = 1,
) -> float:
    """Compute global gradient L2 norm across FSDP2/EP/CP and clip in place if enabled."""
    sq_sum: torch.Tensor | None = None
    grad_entries: list[tuple[torch.Tensor, torch.Tensor]] = []

    for name, p in params:
        if p.grad is None:
            continue
        g_local = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
        grad_entries.append((p, g_local))
        local_sq = g_local.float().square().sum()
        if ep_size > 1 and ".moe.experts." in name:
            # Expert slices are unique per EP rank and replicated across CP ranks.
            if cp_size > 1:
                local_sq = local_sq / float(cp_size)
        elif not hasattr(p, "device_mesh") and dist.is_initialized():
            local_sq = local_sq / float(dist.get_world_size())
        sq_sum = local_sq if sq_sum is None else (sq_sum + local_sq)

    if sq_sum is None:
        return 0.0

    if dist.is_initialized():
        dist.all_reduce(sq_sum, op=dist.ReduceOp.SUM)

    total_norm = float(sq_sum.sqrt().item())
    if max_grad_norm is not None and max_grad_norm > 0.0 and total_norm > max_grad_norm:
        scale = max_grad_norm / (total_norm + 1e-6)
        for _p, g_local in grad_entries:
            g_local.mul_(scale)
    return total_norm


def _newtonschulz_update(grad: torch.Tensor, *, steps: int, eps: float) -> torch.Tensor:
    if hasattr(grad, "full_tensor"):
        full_g = grad.full_tensor()
        if full_g.ndim == 2:
            full_u = zeropower_via_newtonschulz5(full_g, steps=steps, eps=eps)
        else:
            full_u = torch.stack(
                [
                    zeropower_via_newtonschulz5(full_g[i], steps=steps, eps=eps)
                    for i in range(full_g.shape[0])
                ],
                dim=0,
            )
        return distribute_tensor(full_u, grad.device_mesh, grad.placements)

    if grad.ndim == 2:
        return zeropower_via_newtonschulz5(grad, steps=steps, eps=eps)
    return torch.stack(
        [
            zeropower_via_newtonschulz5(grad[i], steps=steps, eps=eps)
            for i in range(grad.shape[0])
        ],
        dim=0,
    )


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

    @torch.no_grad()
    def step(self, closure: Any = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self.initialize_state()

        total_w_sq: torch.Tensor | None = None
        total_u_sq: torch.Tensor | None = None
        uncon_w_sq: torch.Tensor | None = None
        uncon_u_sq: torch.Tensor | None = None
        world_size = dist.get_world_size() if dist.is_initialized() else 1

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

            for p in group["params"]:
                p_local = p.to_local() if hasattr(p, "to_local") else p
                name = self._param_names.get(id(p), "")
                if self._ep_size > 1 and ".moe.experts." in name:
                    shard_weight = 1.0 / float(self._cp_size)
                elif not hasattr(p, "device_mesh") and world_size > 1:
                    shard_weight = 1.0 / float(world_size)
                else:
                    shard_weight = 1.0

                p_prev = p_local.float().clone() if p.grad is not None else None
                w_sq = (
                    p_prev.square().sum()
                    if p_prev is not None
                    else p_local.float().square().sum()
                ) * shard_weight
                total_w_sq = w_sq if total_w_sq is None else (total_w_sq + w_sq)
                if role == "adam":
                    uncon_w_sq = w_sq if uncon_w_sq is None else (uncon_w_sq + w_sq)

                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                state["step"].add_(1.0)
                t = int(state["step"].item())

                if role in ("adam", "adamh"):
                    g_local = g.to_local() if hasattr(g, "to_local") else g
                    m_state = state["exp_avg"]
                    v_state = state["exp_avg_sq"]
                    m_local: torch.Tensor = (
                        m_state.to_local() if hasattr(m_state, "to_local") else m_state
                    )
                    v_local: torch.Tensor = (
                        v_state.to_local() if hasattr(v_state, "to_local") else v_state
                    )
                    gf = g_local.float()
                    m_local.mul_(beta1).add_(gf, alpha=1.0 - beta1)
                    v_local.mul_(beta2).addcmul_(gf, gf, value=1.0 - beta2)
                    m_hat = m_local / (1.0 - beta1**t)
                    v_hat = v_local / (1.0 - beta2**t)
                    adam_u = m_hat / (v_hat.sqrt() + eps)

                    if role == "adam":
                        p_local.copy_((p_local.float() - lr * adam_u).to(p_local.dtype))
                    else:
                        norm_preserving_update_inplace(p, adam_u, lr)
                else:
                    g_local = g.to_local() if hasattr(g, "to_local") else g
                    buf_state = state["momentum_buffer"]
                    buf_local: torch.Tensor = (
                        buf_state.to_local()
                        if hasattr(buf_state, "to_local")
                        else buf_state
                    )
                    buf_local.mul_(momentum).add_(g_local.float())
                    nesterov_local = (
                        buf_local * momentum + g_local.float()
                        if nesterov
                        else buf_local
                    )
                    if hasattr(g, "device_mesh"):
                        nesterov_dt = DTensor.from_local(
                            nesterov_local.to(g_local.dtype),
                            g.device_mesh,
                            g.placements,
                            shape=g.shape,
                            stride=g.stride(),
                        )
                        ortho = _newtonschulz_update(
                            nesterov_dt, steps=ns_steps, eps=muon_eps
                        )
                    else:
                        ortho = _newtonschulz_update(
                            nesterov_local, steps=ns_steps, eps=muon_eps
                        )
                    norm_preserving_update_inplace(p, ortho, lr)

                assert p_prev is not None
                u_sq = (p_local.float() - p_prev).square().sum() * shard_weight
                total_u_sq = u_sq if total_u_sq is None else (total_u_sq + u_sq)
                if role == "adam":
                    uncon_u_sq = u_sq if uncon_u_sq is None else (uncon_u_sq + u_sq)

        if total_w_sq is None:
            self.last_step_norms = _ZERO_STEP_NORMS
        else:
            zero = torch.zeros((), dtype=torch.float32, device=total_w_sq.device)
            norm_vec = torch.stack(
                [
                    total_w_sq,
                    total_u_sq if total_u_sq is not None else zero,
                    uncon_w_sq if uncon_w_sq is not None else zero,
                    uncon_u_sq if uncon_u_sq is not None else zero,
                ]
            )
            if dist.is_initialized():
                dist.all_reduce(norm_vec, op=dist.ReduceOp.SUM)
            w_norm = float(norm_vec[0].clamp(min=0.0).sqrt().item())
            u_norm = float(norm_vec[1].clamp(min=0.0).sqrt().item())
            uw_norm = float(norm_vec[2].clamp(min=0.0).sqrt().item())
            uu_norm = float(norm_vec[3].clamp(min=0.0).sqrt().item())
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


def lr_schedule_multiplier(
    step: int,
    *,
    total_steps: int,
    warmup_fraction: float = 0.01,
    min_lr_ratio: float = 0.05,
    schedule: str = "linear",
) -> float:
    """Compute Marin warmup + linear/cosine decay LR multiplier in [min_lr_ratio, 1.0]."""
    if total_steps <= 0:
        return 1.0
    warmup_steps = (
        max(1, round(total_steps * warmup_fraction)) if warmup_fraction > 0 else 0
    )
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(decay_steps)))
    if schedule == "cosine":
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    elif schedule == "linear":
        factor = 1.0 - progress
    else:
        raise ValueError(f"Unsupported lr_schedule {schedule!r}")
    return min_lr_ratio + (1.0 - min_lr_ratio) * factor
