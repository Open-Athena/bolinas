"""Fused Triton causal depthwise conv1d + SiLU and SwiGLU kernels in [B, S, C] layout."""

from typing import Any

import torch

_CONV_KERNELS: dict[str, Any] = {}


def _get_conv_kernels() -> dict[str, Any]:
    if _CONV_KERNELS:
        return _CONV_KERNELS

    import triton
    import triton.language as tl

    @triton.jit
    def _causal_conv1d_silu_fwd_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        halo_ptr,
        out_ptr,
        S,
        C,
        stride_xb,
        stride_xs,
        stride_hb,
        stride_hs,
        stride_ob,
        stride_os,
        D_CONV: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_HALO: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ) -> None:
        pid_s = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        pid_b = tl.program_id(2).to(tl.int64)

        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        mask_s = offs_s < S
        mask_c = offs_c < C
        mask_sc = mask_s[:, None] & mask_c[None, :]

        if HAS_BIAS:
            bias = tl.load(b_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
            acc = tl.broadcast_to(bias[None, :], (BLOCK_S, BLOCK_C))
        else:
            acc = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)

        x_base = x_ptr + pid_b * stride_xb
        halo_base = halo_ptr + pid_b * stride_hb

        for k in tl.static_range(D_CONV):
            w_k = tl.load(w_ptr + offs_c * D_CONV + k, mask=mask_c, other=0.0).to(
                tl.float32
            )
            t = offs_s - (D_CONV - 1 - k)
            valid_x = (t >= 0) & mask_s
            x_k = tl.load(
                x_base + tl.maximum(t, 0)[:, None] * stride_xs + offs_c[None, :],
                mask=valid_x[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            if HAS_HALO:
                h_idx = t + (D_CONV - 1)
                valid_h = (t < 0) & mask_s
                h_k = tl.load(
                    halo_base
                    + tl.maximum(h_idx, 0)[:, None] * stride_hs
                    + offs_c[None, :],
                    mask=valid_h[:, None] & mask_c[None, :],
                    other=0.0,
                ).to(tl.float32)
                x_k = tl.where(valid_h[:, None], h_k, x_k)
            acc += x_k * w_k[None, :]

        out = acc * tl.sigmoid(acc)
        tl.store(
            out_ptr + pid_b * stride_ob + offs_s[:, None] * stride_os + offs_c[None, :],
            out,
            mask=mask_sc,
        )

    @triton.jit
    def _causal_conv1d_silu_bwd_dpre_kernel(
        dout_ptr,
        x_ptr,
        w_ptr,
        b_ptr,
        halo_ptr,
        dpre_ptr,
        dw_part_ptr,
        db_part_ptr,
        S,
        C,
        stride_dob,
        stride_dos,
        stride_xb,
        stride_xs,
        stride_hb,
        stride_hs,
        stride_dpb,
        stride_dps,
        num_s_blocks,
        D_CONV: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_HALO: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ) -> None:
        pid_s = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        pid_b = tl.program_id(2).to(tl.int64)

        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        mask_s = offs_s < S
        mask_c = offs_c < C
        mask_sc = mask_s[:, None] & mask_c[None, :]

        if HAS_BIAS:
            bias = tl.load(b_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
            pre = tl.broadcast_to(bias[None, :], (BLOCK_S, BLOCK_C))
        else:
            pre = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)

        x_base = x_ptr + pid_b * stride_xb
        halo_base = halo_ptr + pid_b * stride_hb

        # Recompute pre-SiLU activation and accumulate dw in a single x load pass for D_CONV==4.
        if D_CONV == 4:
            w0 = tl.load(w_ptr + offs_c * 4 + 0, mask=mask_c, other=0.0).to(tl.float32)
            w1 = tl.load(w_ptr + offs_c * 4 + 1, mask=mask_c, other=0.0).to(tl.float32)
            w2 = tl.load(w_ptr + offs_c * 4 + 2, mask=mask_c, other=0.0).to(tl.float32)
            w3 = tl.load(w_ptr + offs_c * 4 + 3, mask=mask_c, other=0.0).to(tl.float32)

            t0 = offs_s - 3
            t1 = offs_s - 2
            t2 = offs_s - 1
            t3 = offs_s

            x0 = tl.load(
                x_base + tl.maximum(t0, 0)[:, None] * stride_xs + offs_c[None, :],
                mask=((t0 >= 0) & mask_s)[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            x1 = tl.load(
                x_base + tl.maximum(t1, 0)[:, None] * stride_xs + offs_c[None, :],
                mask=((t1 >= 0) & mask_s)[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            x2 = tl.load(
                x_base + tl.maximum(t2, 0)[:, None] * stride_xs + offs_c[None, :],
                mask=((t2 >= 0) & mask_s)[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            x3 = tl.load(
                x_base + tl.maximum(t3, 0)[:, None] * stride_xs + offs_c[None, :],
                mask=mask_sc,
                other=0.0,
            ).to(tl.float32)

            if HAS_HALO:
                h0 = tl.load(
                    halo_base
                    + tl.maximum(t0 + 3, 0)[:, None] * stride_hs
                    + offs_c[None, :],
                    mask=((t0 < 0) & mask_s)[:, None] & mask_c[None, :],
                    other=0.0,
                ).to(tl.float32)
                h1 = tl.load(
                    halo_base
                    + tl.maximum(t1 + 3, 0)[:, None] * stride_hs
                    + offs_c[None, :],
                    mask=((t1 < 0) & mask_s)[:, None] & mask_c[None, :],
                    other=0.0,
                ).to(tl.float32)
                h2 = tl.load(
                    halo_base
                    + tl.maximum(t2 + 3, 0)[:, None] * stride_hs
                    + offs_c[None, :],
                    mask=((t2 < 0) & mask_s)[:, None] & mask_c[None, :],
                    other=0.0,
                ).to(tl.float32)
                x0 = tl.where(((t0 < 0) & mask_s)[:, None], h0, x0)
                x1 = tl.where(((t1 < 0) & mask_s)[:, None], h1, x1)
                x2 = tl.where(((t2 < 0) & mask_s)[:, None], h2, x2)

            pre += (
                x0 * w0[None, :]
                + x1 * w1[None, :]
                + x2 * w2[None, :]
                + x3 * w3[None, :]
            )
            dout = tl.load(
                dout_ptr
                + pid_b * stride_dob
                + offs_s[:, None] * stride_dos
                + offs_c[None, :],
                mask=mask_sc,
                other=0.0,
            ).to(tl.float32)
            sig = tl.sigmoid(pre)
            dpre = tl.where(mask_sc, dout * sig * (1.0 + pre * (1.0 - sig)), 0.0)
            tl.store(
                dpre_ptr
                + pid_b * stride_dpb
                + offs_s[:, None] * stride_dps
                + offs_c[None, :],
                dpre,
                mask=mask_sc,
            )
            part_idx = pid_b * num_s_blocks + pid_s
            if HAS_BIAS:
                tl.store(
                    db_part_ptr + part_idx * C + offs_c,
                    tl.sum(dpre, axis=0),
                    mask=mask_c,
                )
            dw_base = dw_part_ptr + (part_idx * C + offs_c) * 4
            tl.store(dw_base + 0, tl.sum(dpre * x0, axis=0), mask=mask_c)
            tl.store(dw_base + 1, tl.sum(dpre * x1, axis=0), mask=mask_c)
            tl.store(dw_base + 2, tl.sum(dpre * x2, axis=0), mask=mask_c)
            tl.store(dw_base + 3, tl.sum(dpre * x3, axis=0), mask=mask_c)
            return

        for k in tl.static_range(D_CONV):
            w_k = tl.load(w_ptr + offs_c * D_CONV + k, mask=mask_c, other=0.0).to(
                tl.float32
            )
            t = offs_s - (D_CONV - 1 - k)
            valid_x = (t >= 0) & mask_s
            x_k = tl.load(
                x_base + tl.maximum(t, 0)[:, None] * stride_xs + offs_c[None, :],
                mask=valid_x[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            if HAS_HALO:
                h_idx = t + (D_CONV - 1)
                valid_h = (t < 0) & mask_s
                h_k = tl.load(
                    halo_base
                    + tl.maximum(h_idx, 0)[:, None] * stride_hs
                    + offs_c[None, :],
                    mask=valid_h[:, None] & mask_c[None, :],
                    other=0.0,
                ).to(tl.float32)
                x_k = tl.where(valid_h[:, None], h_k, x_k)
            pre += x_k * w_k[None, :]

        dout = tl.load(
            dout_ptr
            + pid_b * stride_dob
            + offs_s[:, None] * stride_dos
            + offs_c[None, :],
            mask=mask_sc,
            other=0.0,
        ).to(tl.float32)
        sig = tl.sigmoid(pre)
        dpre = dout * sig * (1.0 + pre * (1.0 - sig))
        dpre = tl.where(mask_sc, dpre, 0.0)

        tl.store(
            dpre_ptr
            + pid_b * stride_dpb
            + offs_s[:, None] * stride_dps
            + offs_c[None, :],
            dpre,
            mask=mask_sc,
        )

        part_idx = pid_b * num_s_blocks + pid_s
        if HAS_BIAS:
            db_val = tl.sum(dpre, axis=0)
            tl.store(db_part_ptr + part_idx * C + offs_c, db_val, mask=mask_c)

        for k in tl.static_range(D_CONV):
            t = offs_s - (D_CONV - 1 - k)
            valid_x = (t >= 0) & mask_s
            x_k = tl.load(
                x_base + tl.maximum(t, 0)[:, None] * stride_xs + offs_c[None, :],
                mask=valid_x[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            if HAS_HALO:
                h_idx = t + (D_CONV - 1)
                valid_h = (t < 0) & mask_s
                h_k = tl.load(
                    halo_base
                    + tl.maximum(h_idx, 0)[:, None] * stride_hs
                    + offs_c[None, :],
                    mask=valid_h[:, None] & mask_c[None, :],
                    other=0.0,
                ).to(tl.float32)
                x_k = tl.where(valid_h[:, None], h_k, x_k)
            dw_val = tl.sum(dpre * x_k, axis=0)
            tl.store(
                dw_part_ptr + (part_idx * C + offs_c) * D_CONV + k,
                dw_val,
                mask=mask_c,
            )

    @triton.jit
    def _causal_conv1d_bwd_dx_kernel(
        dpre_ptr,
        w_ptr,
        dx_ptr,
        S,
        C,
        stride_dpb,
        stride_dps,
        stride_dxb,
        stride_dxs,
        D_CONV: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ) -> None:
        pid_s = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        pid_b = tl.program_id(2).to(tl.int64)

        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        mask_s = offs_s < S
        mask_c = offs_c < C
        mask_sc = mask_s[:, None] & mask_c[None, :]

        acc = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        dpre_base = dpre_ptr + pid_b * stride_dpb
        for k in tl.static_range(D_CONV):
            w_k = tl.load(w_ptr + offs_c * D_CONV + k, mask=mask_c, other=0.0).to(
                tl.float32
            )
            t = offs_s + (D_CONV - 1 - k)
            valid_dp = (t < S) & mask_s
            dp_k = tl.load(
                dpre_base
                + tl.minimum(t, S - 1)[:, None] * stride_dps
                + offs_c[None, :],
                mask=valid_dp[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += dp_k * w_k[None, :]

        tl.store(
            dx_ptr
            + pid_b * stride_dxb
            + offs_s[:, None] * stride_dxs
            + offs_c[None, :],
            acc,
            mask=mask_sc,
        )

    @triton.jit
    def _swiglu_pair_fwd_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = offs < n_elements
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = g * tl.sigmoid(g) * u
        tl.store(out_ptr + offs, y, mask=mask)

    @triton.jit
    def _swiglu_pair_bwd_kernel(
        dout_ptr,
        gate_ptr,
        up_ptr,
        dgate_ptr,
        dup_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = offs < n_elements
        do = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu_g = g * sig
        dup = do * silu_g
        dgate = do * u * sig * (1.0 + g * (1.0 - sig))
        tl.store(dgate_ptr + offs, dgate, mask=mask)
        tl.store(dup_ptr + offs, dup, mask=mask)

    _CONV_KERNELS["fwd"] = _causal_conv1d_silu_fwd_kernel
    _CONV_KERNELS["bwd_dpre"] = _causal_conv1d_silu_bwd_dpre_kernel
    _CONV_KERNELS["bwd_dx"] = _causal_conv1d_bwd_dx_kernel
    _CONV_KERNELS["swiglu_fwd"] = _swiglu_pair_fwd_kernel
    _CONV_KERNELS["swiglu_bwd"] = _swiglu_pair_bwd_kernel
    return _CONV_KERNELS


class _TritonCausalConv1dSiLUFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        xBC: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        d_conv: int,
        halo: torch.Tensor | None,
    ) -> torch.Tensor:
        if xBC.stride(-1) != 1:
            xBC = xBC.contiguous()
        B, S, C = xBC.shape
        w2d = weight.reshape(C, d_conv).contiguous()
        b1d = bias.contiguous() if bias is not None else None
        halo_c = halo.contiguous() if halo is not None else None
        out = torch.empty((B, S, C), dtype=xBC.dtype, device=xBC.device)

        import triton

        kernels = _get_conv_kernels()
        block_s = 64
        block_c = 64
        grid = (triton.cdiv(S, block_s), triton.cdiv(C, block_c), B)
        dummy_ptr = xBC
        kernels["fwd"][grid](
            xBC,
            w2d,
            b1d if b1d is not None else dummy_ptr,
            halo_c if halo_c is not None else dummy_ptr,
            out,
            S,
            C,
            xBC.stride(0),
            xBC.stride(1),
            halo_c.stride(0) if halo_c is not None else 0,
            halo_c.stride(1) if halo_c is not None else 0,
            out.stride(0),
            out.stride(1),
            D_CONV=d_conv,
            HAS_BIAS=b1d is not None,
            HAS_HALO=halo_c is not None,
            BLOCK_S=block_s,
            BLOCK_C=block_c,
        )
        ctx.save_for_backward(xBC, w2d, b1d, halo_c)
        ctx.d_conv = d_conv
        ctx.weight_shape = tuple(weight.shape)
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.halo_dtype = halo.dtype if halo is not None else None
        return out

    @staticmethod
    def backward(
        ctx: Any, dout: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        None,
        torch.Tensor | None,
    ]:
        xBC, w2d, b1d, halo_c = ctx.saved_tensors
        d_conv: int = ctx.d_conv
        if dout.stride(-1) != 1:
            dout = dout.contiguous()
        B, S, C = xBC.shape

        import triton

        kernels = _get_conv_kernels()
        block_s = 32 if d_conv == 4 else 64
        block_c = 64
        num_s_blocks = triton.cdiv(S, block_s)
        grid = (num_s_blocks, triton.cdiv(C, block_c), B)

        dpre = torch.empty((B, S, C), dtype=torch.float32, device=xBC.device)
        dw_part = torch.empty(
            (B * num_s_blocks, C, d_conv), dtype=torch.float32, device=xBC.device
        )
        db_part = (
            torch.empty((B * num_s_blocks, C), dtype=torch.float32, device=xBC.device)
            if b1d is not None
            else xBC
        )
        dummy_ptr = xBC

        kernels["bwd_dpre"][grid](
            dout,
            xBC,
            w2d,
            b1d if b1d is not None else dummy_ptr,
            halo_c if halo_c is not None else dummy_ptr,
            dpre,
            dw_part,
            db_part,
            S,
            C,
            dout.stride(0),
            dout.stride(1),
            xBC.stride(0),
            xBC.stride(1),
            halo_c.stride(0) if halo_c is not None else 0,
            halo_c.stride(1) if halo_c is not None else 0,
            dpre.stride(0),
            dpre.stride(1),
            num_s_blocks,
            D_CONV=d_conv,
            HAS_BIAS=b1d is not None,
            HAS_HALO=halo_c is not None,
            BLOCK_S=block_s,
            BLOCK_C=block_c,
        )

        dx = torch.empty((B, S, C), dtype=xBC.dtype, device=xBC.device)
        kernels["bwd_dx"][grid](
            dpre,
            w2d,
            dx,
            S,
            C,
            dpre.stride(0),
            dpre.stride(1),
            dx.stride(0),
            dx.stride(1),
            D_CONV=d_conv,
            BLOCK_S=block_s,
            BLOCK_C=block_c,
        )

        dw = dw_part.sum(dim=0).view(ctx.weight_shape).to(ctx.weight_dtype)
        db = db_part.sum(dim=0).to(ctx.bias_dtype) if b1d is not None else None

        d_halo: torch.Tensor | None = None
        if halo_c is not None:
            h_len = d_conv - 1
            d_halo_f = torch.zeros(
                (B, h_len, C), dtype=torch.float32, device=xBC.device
            )
            w_f = w2d.float()
            for h in range(h_len):
                acc_h = torch.zeros((B, C), dtype=torch.float32, device=xBC.device)
                for k in range(h + 1):
                    t = h - k
                    if t < S:
                        acc_h = acc_h + dpre[:, t, :] * w_f[:, k]
                d_halo_f[:, h, :] = acc_h
            d_halo = d_halo_f.to(ctx.halo_dtype)

        return dx, dw, db, None, d_halo


def triton_causal_conv1d_silu(
    xBC: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    d_conv: int,
    halo: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused Triton depthwise causal conv1d + SiLU in native [B, S, C] layout."""
    return _TritonCausalConv1dSiLUFn.apply(xBC, weight, bias, d_conv, halo)


class _TritonSwiGLUPairFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        gate_c = gate.contiguous()
        up_c = up.contiguous()
        out = torch.empty_like(gate_c)
        n = gate_c.numel()
        if n > 0:
            import triton

            kernels = _get_conv_kernels()
            block = 1024
            kernels["swiglu_fwd"][(triton.cdiv(n, block),)](
                gate_c, up_c, out, n, BLOCK_SIZE=block
            )
        ctx.save_for_backward(gate_c, up_c)
        return out

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gate_c, up_c = ctx.saved_tensors
        dout_c = dout.contiguous()
        dgate = torch.empty_like(gate_c)
        dup = torch.empty_like(up_c)
        n = gate_c.numel()
        if n > 0:
            import triton

            kernels = _get_conv_kernels()
            block = 1024
            kernels["swiglu_bwd"][(triton.cdiv(n, block),)](
                dout_c, gate_c, up_c, dgate, dup, n, BLOCK_SIZE=block
            )
        return dgate, dup


def triton_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused Triton SwiGLU activation silu(gate) * up with recomputed backward."""
    return _TritonSwiGLUPairFn.apply(gate, up)
