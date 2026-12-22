"""Exact 4-pass 8-bit Triton radix-histogram kernel for distributed QB quantiles."""

from typing import Any

import torch
import torch.distributed as dist

_TRITON_HIST_KERNEL: Any = None


def _get_triton_hist_kernel() -> Any:
    global _TRITON_HIST_KERNEL
    if _TRITON_HIST_KERNEL is not None:
        return _TRITON_HIST_KERNEL

    import triton
    import triton.language as tl

    @triton.jit
    def _qb_radix_hist_kernel(
        scores_ptr,
        valid_ptr,
        prefix_ptr,
        hist_ptr,
        T,
        shift: tl.constexpr,
        prefix_mask: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0).to(tl.int64)
        target_prefix = tl.load(prefix_ptr + pid).to(tl.uint32, bitcast=True)
        base_ptr = scores_ptr + pid * T

        acc = tl.zeros((256,), dtype=tl.int32)
        for t0 in range(0, T, BLOCK_T):
            offs_t = t0 + tl.arange(0, BLOCK_T).to(tl.int64)
            in_bounds = offs_t < T
            v = tl.load(valid_ptr + offs_t, mask=in_bounds, other=0) != 0
            mask = in_bounds & v
            vals = tl.load(base_ptr + offs_t, mask=mask, other=0.0).to(tl.float32)
            clean = vals + 0.0
            bits = clean.to(tl.uint32, bitcast=True)
            is_neg = (bits & 0x80000000) != 0
            xor_mask = tl.where(
                is_neg,
                tl.full((BLOCK_T,), 0xFFFFFFFF, tl.uint32),
                tl.full((BLOCK_T,), 0x80000000, tl.uint32),
            )
            keys = bits ^ xor_mask
            if prefix_mask != 0:
                match = mask & ((keys & prefix_mask) == target_prefix)
            else:
                match = mask
            byte_vals = ((keys >> shift) & 0xFF).to(tl.int32)
            acc += tl.histogram(byte_vals, 256, mask=match)

        out_offs = tl.arange(0, 256).to(tl.int64)
        tl.store(hist_ptr + pid * 256 + out_offs, acc)

    _TRITON_HIST_KERNEL = _qb_radix_hist_kernel
    return _TRITON_HIST_KERNEL


@torch.no_grad()
def exact_global_qb_beta_cuda_radix(
    scores_local: torch.Tensor,
    valid_local: torch.Tensor,
    *,
    num_experts_per_token: int,
    num_experts: int,
    group: dist.ProcessGroup | None,
) -> torch.Tensor:
    """Exact step-wide k-th largest margin via 4-pass 8-bit Triton radix selection.

    Reduces 33 sequential bit-level binary-search all-reduces + 33 host syncs to
    4 histogram all-reduces with zero in-loop host synchronization while preserving
    bit-for-bit exact float32 order-statistic selection and discrete rank verification.
    """
    num_layers, t_local, num_e = scores_local.shape
    device = scores_local.device
    valid_u8 = valid_local.bool().to(dtype=torch.uint8).contiguous()

    # [L, E, T] contiguous layout makes inner token loads unit-stride coalesced.
    scores_let = scores_local.float().permute(0, 2, 1).contiguous()
    if t_local > 0:
        bad_mask = (~torch.isfinite(scores_let)) & (valid_u8.view(1, 1, t_local) != 0)
        has_nonfinite = bad_mask.any().to(torch.int64)
        local_valid = valid_u8.sum(dtype=torch.int64)
    else:
        has_nonfinite = torch.zeros((), dtype=torch.int64, device=device)
        local_valid = torch.zeros((), dtype=torch.int64, device=device)

    is_dist = (
        group is not None and dist.is_initialized() and dist.get_world_size(group) > 1
    )
    meta = torch.stack([local_valid, has_nonfinite])
    if is_dist:
        dist.all_reduce(meta, op=dist.ReduceOp.SUM, group=group)
    t_global, nonfinite_sum = (int(v) for v in meta.tolist())
    if nonfinite_sum != 0:
        raise ValueError("Non-finite QB margins encountered in exact_global_qb_beta")
    if t_global == 0:
        return torch.zeros((num_layers, num_e), dtype=torch.float32, device=device)

    k_global = max(1, min(t_global, t_global * num_experts_per_token // num_experts))
    use_int32_reduce = t_global < (1 << 30)

    kernel = _get_triton_hist_kernel()
    total_rows = num_layers * num_e
    prefix_i64 = torch.zeros((num_layers, num_e), dtype=torch.int64, device=device)
    rem_k = torch.full((num_layers, num_e), k_global, dtype=torch.int64, device=device)
    hist_i32 = torch.empty((num_layers, num_e, 256), dtype=torch.int32, device=device)
    zero_like_k = torch.zeros_like(rem_k)

    chosen_byte = torch.zeros((num_layers, num_e), dtype=torch.int64, device=device)
    last_hist: torch.Tensor | None = None

    for shift, prefix_mask in (
        (24, 0),
        (16, 0xFF000000),
        (8, 0xFFFF0000),
        (0, 0xFFFFFF00),
    ):
        if t_local > 0:
            prefix_i32 = prefix_i64.to(torch.int32).contiguous()
            kernel[(total_rows,)](
                scores_let,
                valid_u8,
                prefix_i32,
                hist_i32,
                t_local,
                shift=shift,
                prefix_mask=prefix_mask,
                BLOCK_T=1024,
            )
        else:
            hist_i32.zero_()

        hist = hist_i32 if use_int32_reduce else hist_i32.to(torch.int64)
        if is_dist:
            dist.all_reduce(hist, op=dist.ReduceOp.SUM, group=group)

        # Cumulative counts from MSB (byte 255) downward to locate the exact byte bucket.
        rev_cs = torch.cumsum(hist.flip(-1), dim=-1, dtype=torch.int64)
        chosen_rev = (rev_cs < rem_k.unsqueeze(-1)).sum(dim=-1)
        chosen_byte = 255 - chosen_rev
        prev_rev = (chosen_rev - 1).clamp(min=0).unsqueeze(-1)
        above = torch.where(
            chosen_rev > 0, rev_cs.gather(-1, prev_rev).squeeze(-1), zero_like_k
        )
        rem_k = rem_k - above
        prefix_i64 = prefix_i64 | (chosen_byte << shift)
        last_hist = hist

    assert last_hist is not None
    chosen_count = (
        last_hist.to(torch.int64).gather(-1, chosen_byte.unsqueeze(-1)).squeeze(-1)
    )
    if not bool(((rem_k >= 1) & (rem_k <= chosen_count)).all().item()):
        raise RuntimeError(
            f"Discrete QB rank verification failed for k_global={k_global}"
        )

    is_pos = (prefix_i64 & 0x80000000) != 0
    raw_u32 = torch.where(is_pos, prefix_i64 ^ 0x80000000, prefix_i64 ^ 0xFFFFFFFF)
    return raw_u32.to(torch.int32).view(torch.float32)
