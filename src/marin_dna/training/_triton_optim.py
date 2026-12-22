"""Multi-tensor pointer-table Triton kernels for Marin Adam, AdamH, and MuonH."""

from collections import defaultdict
from typing import Any

import torch

_NORM_FLOOR = 1e-10
_OPTIM_KERNELS: dict[str, Any] = {}


def _get_optim_kernels() -> dict[str, Any]:
    if _OPTIM_KERNELS:
        return _OPTIM_KERNELS

    import triton
    import triton.language as tl

    @triton.jit
    def _adam_mt_kernel(
        p_ptrs_ptr,
        g_ptrs_ptr,
        m_ptrs_ptr,
        v_ptrs_ptr,
        numels_ptr,
        sws_ptr,
        stats_ptr,  # [2] float64: (w_sq, u_sq)
        lr,
        beta1,
        beta2,
        inv_bc1,
        inv_bc2,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ) -> None:
        pid_x = tl.program_id(0)
        tid = tl.program_id(1)
        numel = tl.load(numels_ptr + tid)
        block_start = pid_x * BLOCK_SIZE
        if block_start >= numel:
            return

        offs = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offs < numel

        p_ptr = tl.load(p_ptrs_ptr + tid).to(tl.pointer_type(tl.float32))
        g_ptr = tl.load(g_ptrs_ptr + tid).to(tl.pointer_type(tl.float32))
        m_ptr = tl.load(m_ptrs_ptr + tid).to(tl.pointer_type(tl.float32))
        v_ptr = tl.load(v_ptrs_ptr + tid).to(tl.pointer_type(tl.float32))
        sw = tl.load(sws_ptr + tid).to(tl.float64)

        p = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * g * g
        tl.store(m_ptr + offs, m, mask=mask)
        tl.store(v_ptr + offs, v, mask=mask)

        u = (m * inv_bc1) / (tl.sqrt(v * inv_bc2) + eps)
        p_new = p - lr * u
        tl.store(p_ptr + offs, p_new, mask=mask)

        delta = tl.where(mask, p_new - p, 0.0)
        p_m = tl.where(mask, p, 0.0)
        s_w = tl.sum((p_m * p_m).to(tl.float64)) * sw
        s_u = tl.sum((delta * delta).to(tl.float64)) * sw
        tl.atomic_add(stats_ptr + 0, s_w)
        tl.atomic_add(stats_ptr + 1, s_u)

    @triton.jit
    def _adamh_mt_pass1_kernel(
        p_ptrs_ptr,
        g_ptrs_ptr,
        m_ptrs_ptr,
        v_ptrs_ptr,
        stat_ids_ptr,
        stats_ptr,  # [total_slices, 3] float64
        slice_numel,
        beta1,
        beta2,
        inv_bc1,
        inv_bc2,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ) -> None:
        pid_x = tl.program_id(0)
        sid = tl.program_id(1)
        offs = pid_x * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < slice_numel

        p_ptr = tl.load(p_ptrs_ptr + sid).to(tl.pointer_type(tl.float32))
        g_ptr = tl.load(g_ptrs_ptr + sid).to(tl.pointer_type(tl.float32))
        m_ptr = tl.load(m_ptrs_ptr + sid).to(tl.pointer_type(tl.float32))
        v_ptr = tl.load(v_ptrs_ptr + sid).to(tl.pointer_type(tl.float32))
        stat_idx = tl.load(stat_ids_ptr + sid)

        p = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * g * g
        tl.store(m_ptr + offs, m, mask=mask)
        tl.store(v_ptr + offs, v, mask=mask)

        u = tl.where(mask, (m * inv_bc1) / (tl.sqrt(v * inv_bc2) + eps), 0.0)
        p_m = tl.where(mask, p, 0.0)
        s_p = tl.sum((p_m * p_m).to(tl.float64))
        s_u = tl.sum((u * u).to(tl.float64))
        s_pu = tl.sum((p_m * u).to(tl.float64))

        out_base = stats_ptr + stat_idx * 3
        tl.atomic_add(out_base + 0, s_p)
        tl.atomic_add(out_base + 1, s_u)
        tl.atomic_add(out_base + 2, s_pu)

    @triton.jit
    def _adamh_mt_pass2_kernel(
        p_ptrs_ptr,
        m_ptrs_ptr,
        v_ptrs_ptr,
        stat_ids_ptr,
        sws_ptr,
        alpha_ptr,  # [total_slices] float32
        scale_ptr,  # [total_slices] float32
        delta_sq_ptr,  # [1] float64
        slice_numel,
        inv_bc1,
        inv_bc2,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ) -> None:
        pid_x = tl.program_id(0)
        sid = tl.program_id(1)
        offs = pid_x * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < slice_numel

        p_ptr = tl.load(p_ptrs_ptr + sid).to(tl.pointer_type(tl.float32))
        m_ptr = tl.load(m_ptrs_ptr + sid).to(tl.pointer_type(tl.float32))
        v_ptr = tl.load(v_ptrs_ptr + sid).to(tl.pointer_type(tl.float32))
        stat_idx = tl.load(stat_ids_ptr + sid)
        sw = tl.load(sws_ptr + sid).to(tl.float64)

        alpha = tl.load(alpha_ptr + stat_idx).to(tl.float32)
        scale = tl.load(scale_ptr + stat_idx).to(tl.float32)

        p = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        u = (m * inv_bc1) / (tl.sqrt(v * inv_bc2) + eps)
        p_new = (p - alpha * u) * scale
        tl.store(p_ptr + offs, p_new, mask=mask)

        delta = tl.where(mask, p_new - p, 0.0)
        s_d = tl.sum((delta * delta).to(tl.float64)) * sw
        tl.atomic_add(delta_sq_ptr, s_d)

    @triton.jit
    def _muon_momentum_mt_kernel(
        g_ptrs_ptr,
        buf_ptrs_ptr,
        nest_ptrs_ptr,
        numel,
        momentum,
        NESTEROV: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ) -> None:
        pid_x = tl.program_id(0)
        tid = tl.program_id(1)
        offs = pid_x * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < numel

        g_ptr = tl.load(g_ptrs_ptr + tid).to(tl.pointer_type(tl.float32))
        buf_ptr = tl.load(buf_ptrs_ptr + tid).to(tl.pointer_type(tl.float32))
        nest_ptr = tl.load(nest_ptrs_ptr + tid).to(tl.pointer_type(tl.bfloat16))

        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        buf = tl.load(buf_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        buf = momentum * buf + g
        tl.store(buf_ptr + offs, buf, mask=mask)
        nest = buf * momentum + g if NESTEROV else buf
        tl.store(nest_ptr + offs, nest.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _hyperball_mt_stats_bf16_kernel(
        p_ptrs_ptr,
        u_ptrs_ptr,
        stat_ids_ptr,
        stats_ptr,
        slice_numel,
        BLOCK_SIZE: tl.constexpr,
    ) -> None:
        pid_x = tl.program_id(0)
        sid = tl.program_id(1)
        offs = pid_x * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < slice_numel

        p_ptr = tl.load(p_ptrs_ptr + sid).to(tl.pointer_type(tl.float32))
        u_ptr = tl.load(u_ptrs_ptr + sid).to(tl.pointer_type(tl.bfloat16))
        stat_idx = tl.load(stat_ids_ptr + sid)

        p = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        p_m = tl.where(mask, p, 0.0)
        u_m = tl.where(mask, u, 0.0)
        s_p = tl.sum((p_m * p_m).to(tl.float64))
        s_u = tl.sum((u_m * u_m).to(tl.float64))
        s_pu = tl.sum((p_m * u_m).to(tl.float64))

        out_base = stats_ptr + stat_idx * 3
        tl.atomic_add(out_base + 0, s_p)
        tl.atomic_add(out_base + 1, s_u)
        tl.atomic_add(out_base + 2, s_pu)

    @triton.jit
    def _hyperball_mt_apply_bf16_kernel(
        p_ptrs_ptr,
        u_ptrs_ptr,
        stat_ids_ptr,
        sws_ptr,
        alpha_ptr,
        scale_ptr,
        delta_sq_ptr,
        slice_numel,
        BLOCK_SIZE: tl.constexpr,
    ) -> None:
        pid_x = tl.program_id(0)
        sid = tl.program_id(1)
        offs = pid_x * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < slice_numel

        p_ptr = tl.load(p_ptrs_ptr + sid).to(tl.pointer_type(tl.float32))
        u_ptr = tl.load(u_ptrs_ptr + sid).to(tl.pointer_type(tl.bfloat16))
        stat_idx = tl.load(stat_ids_ptr + sid)
        sw = tl.load(sws_ptr + sid).to(tl.float64)

        alpha = tl.load(alpha_ptr + stat_idx).to(tl.float32)
        scale = tl.load(scale_ptr + stat_idx).to(tl.float32)

        p = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        p_new = (p - alpha * u) * scale
        tl.store(p_ptr + offs, p_new, mask=mask)

        delta = tl.where(mask, p_new - p, 0.0)
        s_d = tl.sum((delta * delta).to(tl.float64)) * sw
        tl.atomic_add(delta_sq_ptr, s_d)

    _OPTIM_KERNELS["adam_mt"] = _adam_mt_kernel
    _OPTIM_KERNELS["adamh_mt_p1"] = _adamh_mt_pass1_kernel
    _OPTIM_KERNELS["adamh_mt_p2"] = _adamh_mt_pass2_kernel
    _OPTIM_KERNELS["muon_mom_mt"] = _muon_momentum_mt_kernel
    _OPTIM_KERNELS["hb_mt_stats_bf16"] = _hyperball_mt_stats_bf16_kernel
    _OPTIM_KERNELS["hb_mt_apply_bf16"] = _hyperball_mt_apply_bf16_kernel
    return _OPTIM_KERNELS


def compute_hyperball_alpha_scale(
    stats_f64: torch.Tensor, lr: float | torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact (alpha, scale) in FP64 from per-slice [p_sq, u_sq, pu_dot]."""
    p_sq = stats_f64[..., 0].clamp(min=0.0)
    u_sq = stats_f64[..., 1].clamp(min=0.0)
    pu_dot = stats_f64[..., 2]
    p_norm = p_sq.sqrt()
    u_norm = u_sq.sqrt().clamp(min=_NORM_FLOOR)
    alpha = lr * (p_norm / u_norm)
    mid_sq = (p_sq + alpha * (alpha * u_sq - 2.0 * pu_dot)).clamp(min=0.0)
    mid_norm = mid_sq.sqrt().clamp(min=_NORM_FLOOR)
    scale = p_norm / mid_norm
    return alpha.to(torch.float32).contiguous(), scale.to(torch.float32).contiguous()


def triton_adam_mt_step_inplace(
    entries: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]],
    stats_out: torch.Tensor,
    *,
    lr: float,
    beta1: float,
    beta2: float,
    inv_bc1: float,
    inv_bc2: float,
    eps: float,
) -> None:
    """Single-launch multi-tensor fused Triton Adam over all unconstrained params."""
    if not entries:
        return
    import triton

    device = stats_out.device
    n = len(entries)
    numels_list = [int(e[0].numel()) for e in entries]
    max_numel = max(numels_list)
    if max_numel == 0:
        return
    meta_i64 = torch.tensor(
        [
            [e[0].data_ptr() for e in entries],
            [e[1].data_ptr() for e in entries],
            [e[2].data_ptr() for e in entries],
            [e[3].data_ptr() for e in entries],
            numels_list,
        ],
        dtype=torch.int64,
    ).to(device, non_blocking=True)
    p_ptrs, g_ptrs, m_ptrs, v_ptrs, numels = (
        meta_i64[0],
        meta_i64[1],
        meta_i64[2],
        meta_i64[3],
        meta_i64[4],
    )
    sws = torch.tensor([e[4] for e in entries], dtype=torch.float64).to(
        device, non_blocking=True
    )

    block = 2048
    kernels = _get_optim_kernels()
    kernels["adam_mt"][(triton.cdiv(max_numel, block), n)](
        p_ptrs,
        g_ptrs,
        m_ptrs,
        v_ptrs,
        numels,
        sws,
        stats_out,
        lr,
        beta1,
        beta2,
        inv_bc1,
        inv_bc2,
        eps,
        BLOCK_SIZE=block,
    )


def triton_adamh_mt_pass1_buckets(
    buckets: dict[
        int,
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
    ],
    stats_all: torch.Tensor,
    *,
    beta1: float,
    beta2: float,
    inv_bc1: float,
    inv_bc2: float,
    eps: float,
) -> None:
    """Launch Pass 1 of multi-tensor AdamH (one Triton launch per unique slice_numel)."""
    import triton

    block = 2048
    kernels = _get_optim_kernels()
    for slice_numel, (
        p_ptrs,
        g_ptrs,
        m_ptrs,
        v_ptrs,
        stat_ids,
        _sws,
    ) in buckets.items():
        if slice_numel == 0:
            continue
        kernels["adamh_mt_p1"][(triton.cdiv(slice_numel, block), p_ptrs.numel())](
            p_ptrs,
            g_ptrs,
            m_ptrs,
            v_ptrs,
            stat_ids,
            stats_all,
            slice_numel,
            beta1,
            beta2,
            inv_bc1,
            inv_bc2,
            eps,
            BLOCK_SIZE=block,
        )


def triton_adamh_mt_pass2_buckets(
    buckets: dict[
        int,
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
    ],
    alpha_all: torch.Tensor,
    scale_all: torch.Tensor,
    delta_sq_out: torch.Tensor,
    *,
    inv_bc1: float,
    inv_bc2: float,
    eps: float,
) -> None:
    """Launch Pass 2 of multi-tensor AdamH (one Triton launch per unique slice_numel)."""
    import triton

    block = 2048
    kernels = _get_optim_kernels()
    for slice_numel, (
        p_ptrs,
        _g_ptrs,
        m_ptrs,
        v_ptrs,
        stat_ids,
        sws,
    ) in buckets.items():
        if slice_numel == 0:
            continue
        kernels["adamh_mt_p2"][(triton.cdiv(slice_numel, block), p_ptrs.numel())](
            p_ptrs,
            m_ptrs,
            v_ptrs,
            stat_ids,
            sws,
            alpha_all,
            scale_all,
            delta_sq_out,
            slice_numel,
            inv_bc1,
            inv_bc2,
            eps,
            BLOCK_SIZE=block,
        )


def triton_muon_momentum_mt_inplace(
    g_locals: list[torch.Tensor],
    buf_locals: list[torch.Tensor],
    *,
    momentum: float,
    nesterov: bool,
) -> list[torch.Tensor]:
    """Multi-tensor fused Triton momentum update returning BF16 Nesterov tensors."""
    if not g_locals:
        return []
    import triton

    device = g_locals[0].device
    nests = [
        torch.empty(g.shape, dtype=torch.bfloat16, device=device) for g in g_locals
    ]
    by_numel: dict[int, list[int]] = defaultdict(list)
    for idx, g in enumerate(g_locals):
        by_numel[int(g.numel())].append(idx)

    block = 2048
    kernels = _get_optim_kernels()
    ordered_buckets = [(numel, idxs) for numel, idxs in by_numel.items() if numel > 0]
    if not ordered_buckets:
        return nests
    flat_g: list[int] = []
    flat_b: list[int] = []
    flat_n: list[int] = []
    spans: list[tuple[int, int, int]] = []
    off = 0
    for numel, idxs in ordered_buckets:
        for i in idxs:
            flat_g.append(g_locals[i].data_ptr())
            flat_b.append(buf_locals[i].data_ptr())
            flat_n.append(nests[i].data_ptr())
        spans.append((numel, off, off + len(idxs)))
        off += len(idxs)
    packed_ptrs = torch.tensor([flat_g, flat_b, flat_n], dtype=torch.int64).to(
        device, non_blocking=True
    )
    for numel, s0, s1 in spans:
        kernels["muon_mom_mt"][(triton.cdiv(numel, block), s1 - s0)](
            packed_ptrs[0, s0:s1],
            packed_ptrs[1, s0:s1],
            packed_ptrs[2, s0:s1],
            numel,
            momentum,
            NESTEROV=nesterov,
            BLOCK_SIZE=block,
        )
    return nests


def triton_hyperball_mt_stats_bf16(
    buckets: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    stats_all: torch.Tensor,
) -> None:
    """Launch Pass 1 of multi-tensor BF16-update hyperball stats."""
    import triton

    block = 2048
    kernels = _get_optim_kernels()
    for slice_numel, (p_ptrs, u_ptrs, stat_ids, _sws) in buckets.items():
        if slice_numel == 0:
            continue
        kernels["hb_mt_stats_bf16"][(triton.cdiv(slice_numel, block), p_ptrs.numel())](
            p_ptrs,
            u_ptrs,
            stat_ids,
            stats_all,
            slice_numel,
            BLOCK_SIZE=block,
        )


def triton_hyperball_mt_apply_bf16(
    buckets: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    alpha_all: torch.Tensor,
    scale_all: torch.Tensor,
    delta_sq_out: torch.Tensor,
) -> None:
    """Launch Pass 2 of multi-tensor BF16-update hyperball apply."""
    import triton

    block = 2048
    kernels = _get_optim_kernels()
    for slice_numel, (p_ptrs, u_ptrs, stat_ids, sws) in buckets.items():
        if slice_numel == 0:
            continue
        kernels["hb_mt_apply_bf16"][(triton.cdiv(slice_numel, block), p_ptrs.numel())](
            p_ptrs,
            u_ptrs,
            stat_ids,
            sws,
            alpha_all,
            scale_all,
            delta_sq_out,
            slice_numel,
            BLOCK_SIZE=block,
        )
