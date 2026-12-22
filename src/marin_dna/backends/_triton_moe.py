"""Fused zero-atomic Triton kernels for MoE weighted unpermute and EP block transpose."""

from typing import Any

import torch

_MOE_KERNELS: dict[str, Any] = {}


def _get_moe_kernels() -> dict[str, Any]:
    if _MOE_KERNELS:
        return _MOE_KERNELS

    import triton
    import triton.language as tl

    @triton.jit
    def _moe_unpermute_fwd_kernel(
        src_ptr,  # [N * top_k, D]
        inv_order_ptr,  # [N, top_k] int32
        weights_ptr,  # [N, top_k]
        out_ptr,  # [N, D]
        D,
        TOP_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        tok = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        mask_d = offs_d < D

        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for j in tl.static_range(TOP_K):
            row_idx = tl.load(inv_order_ptr + tok * TOP_K + j).to(tl.int64)
            w = tl.load(weights_ptr + tok * TOP_K + j).to(tl.float32)
            v = tl.load(src_ptr + row_idx * D + offs_d, mask=mask_d, other=0.0).to(
                tl.float32
            )
            acc += w * v

        tl.store(out_ptr + tok * D + offs_d, acc, mask=mask_d)

    @triton.jit
    def _moe_unpermute_bwd_kernel(
        dout_ptr,  # [N, D]
        src_ptr,  # [N * top_k, D]
        inv_order_ptr,  # [N, top_k] int32
        weights_ptr,  # [N, top_k]
        dsrc_ptr,  # [N * top_k, D]
        dweights_ptr,  # [N, top_k]
        D,
        TOP_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        tok = tl.program_id(0).to(tl.int64)
        for j in tl.static_range(TOP_K):
            row_idx = tl.load(inv_order_ptr + tok * TOP_K + j).to(tl.int64)
            w = tl.load(weights_ptr + tok * TOP_K + j).to(tl.float32)
            dw_acc = tl.zeros((), dtype=tl.float32)
            for d0 in range(0, D, BLOCK_D):
                offs_d = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                mask_d = offs_d < D
                do = tl.load(dout_ptr + tok * D + offs_d, mask=mask_d, other=0.0).to(
                    tl.float32
                )
                v = tl.load(src_ptr + row_idx * D + offs_d, mask=mask_d, other=0.0).to(
                    tl.float32
                )
                tl.store(dsrc_ptr + row_idx * D + offs_d, do * w, mask=mask_d)
                dw_acc += tl.sum(do * v)
            tl.store(dweights_ptr + tok * TOP_K + j, dw_acc)

    @triton.jit
    def _ep_block_permute_kernel(
        src_ptr,  # [total_rows, D]
        dst_ptr,  # [total_rows, D]
        counts_ptr,  # [num_blocks] int32
        src_offs_ptr,  # [num_blocks] int32
        dst_offs_ptr,  # [num_blocks] int32
        D,
        BLOCK_R: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        blk = tl.program_id(0).to(tl.int64)
        r_tile = tl.program_id(1).to(tl.int64)
        count = tl.load(counts_ptr + blk).to(tl.int64)
        r_start = r_tile * BLOCK_R
        if r_start >= count:
            return
        src_base = tl.load(src_offs_ptr + blk).to(tl.int64)
        dst_base = tl.load(dst_offs_ptr + blk).to(tl.int64)

        offs_r = r_start + tl.arange(0, BLOCK_R).to(tl.int64)
        mask_r = offs_r < count
        for d0 in range(0, D, BLOCK_D):
            offs_d = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
            mask_d = offs_d < D
            mask = mask_r[:, None] & mask_d[None, :]
            src_idx = (src_base + offs_r[:, None]) * D + offs_d[None, :]
            dst_idx = (dst_base + offs_r[:, None]) * D + offs_d[None, :]
            vals = tl.load(src_ptr + src_idx, mask=mask, other=0.0)
            tl.store(dst_ptr + dst_idx, vals, mask=mask)

    _MOE_KERNELS["unperm_fwd"] = _moe_unpermute_fwd_kernel
    _MOE_KERNELS["unperm_bwd"] = _moe_unpermute_bwd_kernel
    _MOE_KERNELS["ep_perm"] = _ep_block_permute_kernel
    return _MOE_KERNELS


class _TritonMoeWeightedUnpermuteFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        src: torch.Tensor,
        inv_order: torch.Tensor,
        combine_weights: torch.Tensor,
    ) -> torch.Tensor:
        src_c = src.contiguous()
        inv_c = inv_order.to(torch.int32).contiguous()
        w_c = combine_weights.contiguous()
        num_tokens, top_k = inv_c.shape
        hidden_size = src_c.shape[-1]
        out = torch.empty(
            (num_tokens, hidden_size), dtype=src_c.dtype, device=src_c.device
        )

        if num_tokens > 0 and hidden_size > 0:
            import triton

            kernels = _get_moe_kernels()
            block_d = 256 if hidden_size >= 256 else triton.next_power_of_2(hidden_size)
            kernels["unperm_fwd"][(num_tokens, triton.cdiv(hidden_size, block_d))](
                src_c,
                inv_c,
                w_c,
                out,
                hidden_size,
                TOP_K=top_k,
                BLOCK_D=block_d,
            )

        ctx.save_for_backward(src_c, inv_c, w_c)
        ctx.top_k = top_k
        ctx.weights_dtype = combine_weights.dtype
        return out

    @staticmethod
    def backward(
        ctx: Any, dout: torch.Tensor
    ) -> tuple[torch.Tensor, None, torch.Tensor]:
        src_c, inv_c, w_c = ctx.saved_tensors
        dout_c = dout.contiguous()
        num_tokens, top_k = inv_c.shape
        hidden_size = src_c.shape[-1]

        dsrc = torch.empty_like(src_c)
        dw = torch.empty((num_tokens, top_k), dtype=torch.float32, device=src_c.device)

        if num_tokens > 0 and hidden_size > 0:
            import triton

            kernels = _get_moe_kernels()
            block_d = min(1024, triton.next_power_of_2(hidden_size))
            kernels["unperm_bwd"][(num_tokens,)](
                dout_c,
                src_c,
                inv_c,
                w_c,
                dsrc,
                dw,
                hidden_size,
                TOP_K=top_k,
                BLOCK_D=block_d,
            )
        return dsrc, None, dw.to(ctx.weights_dtype)


def triton_moe_weighted_unpermute(
    src: torch.Tensor,
    order: torch.Tensor,
    combine_weights: torch.Tensor,
) -> torch.Tensor:
    """Zero-atomic fused weighted unpermute/combine from sorted MoE outputs."""
    num_tokens, top_k = combine_weights.shape
    total = num_tokens * top_k
    inv_order = torch.empty(total, dtype=torch.int32, device=order.device)
    inv_order[order] = torch.arange(total, dtype=torch.int32, device=order.device)
    return _TritonMoeWeightedUnpermuteFn.apply(
        src, inv_order.view(num_tokens, top_k), combine_weights
    )


class _TritonEpBlockPermuteFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        src: torch.Tensor,
        counts_flat: torch.Tensor,
        src_offs_flat: torch.Tensor,
        dst_offs_flat: torch.Tensor,
        max_block_rows: int,
    ) -> torch.Tensor:
        src_c = src.contiguous()
        dst = torch.empty_like(src_c)
        num_blocks = counts_flat.numel()
        hidden_size = src_c.shape[-1]
        if max_block_rows > 0 and num_blocks > 0 and hidden_size > 0:
            import triton

            kernels = _get_moe_kernels()
            block_r = 32
            block_d = min(512, triton.next_power_of_2(hidden_size))
            grid = (num_blocks, triton.cdiv(max_block_rows, block_r))
            kernels["ep_perm"][grid](
                src_c,
                dst,
                counts_flat,
                src_offs_flat,
                dst_offs_flat,
                hidden_size,
                BLOCK_R=block_r,
                BLOCK_D=block_d,
            )
        ctx.save_for_backward(counts_flat, src_offs_flat, dst_offs_flat)
        ctx.max_block_rows = max_block_rows
        return dst

    @staticmethod
    def backward(
        ctx: Any, grad_dst: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None, None]:
        counts_flat, src_offs_flat, dst_offs_flat = ctx.saved_tensors
        grad_c = grad_dst.contiguous()
        grad_src = torch.empty_like(grad_c)
        num_blocks = counts_flat.numel()
        hidden_size = grad_c.shape[-1]
        if ctx.max_block_rows > 0 and num_blocks > 0 and hidden_size > 0:
            import triton

            kernels = _get_moe_kernels()
            block_r = 32
            block_d = min(512, triton.next_power_of_2(hidden_size))
            grid = (num_blocks, triton.cdiv(ctx.max_block_rows, block_r))
            kernels["ep_perm"][grid](
                grad_c,
                grad_src,
                counts_flat,
                dst_offs_flat,
                src_offs_flat,
                hidden_size,
                BLOCK_R=block_r,
                BLOCK_D=block_d,
            )
        return grad_src, None, None, None, None


def triton_ep_block_permute(
    src: torch.Tensor,
    counts_flat: torch.Tensor,
    src_offs_flat: torch.Tensor,
    dst_offs_flat: torch.Tensor,
    max_block_rows: int,
) -> torch.Tensor:
    """Differentiable Triton block transpose between (src_rank, expert) and (expert, src_rank)."""
    return _TritonEpBlockPermuteFn.apply(
        src, counts_flat, src_offs_flat, dst_offs_flat, max_block_rows
    )
