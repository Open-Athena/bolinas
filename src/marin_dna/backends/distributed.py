"""DeviceMesh parallelism: FSDP2 (DP) x Mamba-2 CP x optional intra-node EP."""

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh


@dataclass(frozen=True)
class ParallelConfig:
    """3D parallel topology: FSDP2 (dp_outer * ep) x CP x intra-node EP (no TP)."""

    dp: int = 1
    cp: int = 1
    ep: int = 1

    def __post_init__(self) -> None:
        if self.dp <= 0 or self.cp <= 0 or self.ep <= 0:
            raise ValueError(
                f"dp, cp, ep must be positive, got dp={self.dp}, cp={self.cp}, ep={self.ep}"
            )
        if self.dp % self.ep != 0:
            raise ValueError(f"dp ({self.dp}) must be divisible by ep ({self.ep})")

    @property
    def dp_outer(self) -> int:
        return self.dp // self.ep

    @property
    def world_size(self) -> int:
        return self.dp * self.cp


@dataclass
class ParallelMesh:
    """Resolved DeviceMesh and process groups for DP, CP, EP, and DCP."""

    config: ParallelConfig
    root_mesh: DeviceMesh
    dp_cp_mesh: DeviceMesh
    dp_outer_mesh: DeviceMesh
    ep_mesh: DeviceMesh
    cp_mesh: DeviceMesh
    ep_dp_mesh: DeviceMesh
    ep_dp_cp_mesh: DeviceMesh

    @property
    def dp_cp_group(self) -> dist.ProcessGroup:
        return self.dp_cp_mesh.get_group()

    @property
    def cp_group(self) -> dist.ProcessGroup:
        return self.cp_mesh.get_group()

    @property
    def ep_group(self) -> dist.ProcessGroup:
        return self.ep_mesh.get_group()

    @property
    def cp_rank(self) -> int:
        return int(self.cp_mesh.get_local_rank())

    @property
    def ep_rank(self) -> int:
        return int(self.ep_mesh.get_local_rank())

    @property
    def dp_rank(self) -> int:
        dp_outer_rank = int(self.dp_outer_mesh.get_local_rank())
        return dp_outer_rank * self.config.ep + self.ep_rank


def build_parallel_mesh(
    parallel: ParallelConfig,
    *,
    device_type: str = "cuda",
) -> ParallelMesh:
    """Initialize 3D (dp_outer, ep, cp) DeviceMesh matching the global world size."""
    if not dist.is_initialized():
        raise RuntimeError(
            "torch.distributed must be initialized before building ParallelMesh"
        )
    actual_world = dist.get_world_size()
    if actual_world != parallel.world_size:
        raise ValueError(
            f"ParallelConfig world_size ({parallel.world_size}) != dist world_size ({actual_world})"
        )
    root_mesh = init_device_mesh(
        device_type,
        (parallel.dp_outer, parallel.ep, parallel.cp),
        mesh_dim_names=("dp_outer", "ep", "cp"),
    )
    dp_cp_mesh = root_mesh[("dp_outer", "ep", "cp")]._flatten("dp_cp")

    # Build (ep, dp_outer, cp) rank ordering so flattening (ep, dp_outer) gives
    # contiguous Shard(0) expert slices across ep ranks first, dp_outer second.
    dp_outer = parallel.dp_outer
    ep = parallel.ep
    cp = parallel.cp
    ep_dp_cp_ranks = [
        [[((r * ep + e) * cp + c) for c in range(cp)] for r in range(dp_outer)]
        for e in range(ep)
    ]
    ep_dp_cp_3d = DeviceMesh(
        device_type, ep_dp_cp_ranks, mesh_dim_names=("ep_outer", "dp_inner", "cp")
    )
    ep_dp_cp_mesh = ep_dp_cp_3d[("ep_outer", "dp_inner")]._flatten("ep_dp")
    # Also construct 2D (ep_dp, cp) mesh for DCP when both EP and CP are active.
    ep_dp_flat_ranks = [
        [((r * ep + e) * cp + c) for c in range(cp)]
        for e in range(ep)
        for r in range(dp_outer)
    ]
    ep_dp_cp_2d = DeviceMesh(
        device_type, ep_dp_flat_ranks, mesh_dim_names=("ep_dp", "cp")
    )

    return ParallelMesh(
        config=parallel,
        root_mesh=root_mesh,
        dp_cp_mesh=dp_cp_mesh,
        dp_outer_mesh=root_mesh["dp_outer"],
        ep_mesh=root_mesh["ep"],
        cp_mesh=root_mesh["cp"],
        ep_dp_mesh=ep_dp_cp_mesh,
        ep_dp_cp_mesh=ep_dp_cp_2d,
    )


class _CpShiftHaloFn(torch.autograd.Function):
    """Differentiable P2P halo exchange along the CP axis for causal conv1d."""

    @staticmethod
    def forward(
        ctx: Any,
        halo_out: torch.Tensor,
        cp_group: dist.ProcessGroup,
        cp_rank: int,
        cp_size: int,
        reverse: bool,
    ) -> torch.Tensor:
        ctx.cp_group = cp_group
        ctx.cp_rank = cp_rank
        ctx.cp_size = cp_size
        ctx.reverse = reverse
        ranks = dist.get_process_group_ranks(cp_group)

        src_idx = cp_rank + 1 if reverse else cp_rank - 1
        dst_idx = cp_rank - 1 if reverse else cp_rank + 1
        has_src = 0 <= src_idx < cp_size
        has_dst = 0 <= dst_idx < cp_size

        recv_buf = torch.zeros(
            halo_out.shape, dtype=halo_out.dtype, device=halo_out.device
        )
        ops: list[dist.P2POp] = []
        if has_dst:
            ops.append(
                dist.P2POp(
                    dist.isend, halo_out.contiguous(), ranks[dst_idx], group=cp_group
                )
            )
        if has_src:
            ops.append(dist.P2POp(dist.irecv, recv_buf, ranks[src_idx], group=cp_group))
        if ops:
            for req in dist.batch_isend_irecv(ops):
                req.wait()
        return recv_buf

    @staticmethod
    def backward(
        ctx: Any, grad_recv: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None, None]:
        cp_group = ctx.cp_group
        cp_rank = ctx.cp_rank
        cp_size = ctx.cp_size
        reverse = ctx.reverse
        ranks = dist.get_process_group_ranks(cp_group)

        src_idx = cp_rank - 1 if reverse else cp_rank + 1
        dst_idx = cp_rank + 1 if reverse else cp_rank - 1
        has_src = 0 <= src_idx < cp_size
        has_dst = 0 <= dst_idx < cp_size

        grad_out = torch.zeros(
            grad_recv.shape, dtype=grad_recv.dtype, device=grad_recv.device
        )
        ops: list[dist.P2POp] = []
        if has_dst:
            ops.append(
                dist.P2POp(
                    dist.isend, grad_recv.contiguous(), ranks[dst_idx], group=cp_group
                )
            )
        if has_src:
            ops.append(dist.P2POp(dist.irecv, grad_out, ranks[src_idx], group=cp_group))
        if ops:
            for req in dist.batch_isend_irecv(ops):
                req.wait()
        return grad_out, None, None, None, None


class _CpRecvStateFn(torch.autograd.Function):
    """Receive initial SSD state from upstream CP rank in fwd; send grad_init_state in bwd."""

    @staticmethod
    def forward(
        ctx: Any,
        grad_trigger: torch.Tensor,
        src_global_rank: int,
        cp_group: dist.ProcessGroup,
        state_shape: tuple[int, ...],
        state_dtype: torch.dtype,
    ) -> torch.Tensor:
        ctx.src_global_rank = src_global_rank
        ctx.cp_group = cp_group
        recv_state = torch.empty(
            state_shape, dtype=state_dtype, device=grad_trigger.device
        )
        dist.recv(recv_state, src=src_global_rank, group=cp_group)
        return recv_state

    @staticmethod
    def backward(
        ctx: Any, grad_init_state: torch.Tensor
    ) -> tuple[None, None, None, None, None]:
        dist.send(
            grad_init_state.float().contiguous(),
            dst=ctx.src_global_rank,
            group=ctx.cp_group,
        )
        return None, None, None, None, None


class _CpSendStateFn(torch.autograd.Function):
    """Send final SSD state to downstream CP rank in fwd; recv grad_final_state in bwd."""

    @staticmethod
    def forward(
        ctx: Any,
        y_local: torch.Tensor,
        final_state: torch.Tensor,
        dst_global_rank: int,
        cp_group: dist.ProcessGroup,
    ) -> torch.Tensor:
        state_fp32 = final_state.float().contiguous()
        ctx.dst_global_rank = dst_global_rank
        ctx.cp_group = cp_group
        ctx.state_shape = tuple(state_fp32.shape)
        ctx.state_dtype = torch.float32
        dist.send(state_fp32, dst=dst_global_rank, group=cp_group)
        return y_local

    @staticmethod
    def backward(
        ctx: Any, grad_y_local: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None, None]:
        grad_final_state = torch.empty(
            ctx.state_shape, dtype=ctx.state_dtype, device=grad_y_local.device
        )
        dist.recv(grad_final_state, src=ctx.dst_global_rank, group=ctx.cp_group)
        return grad_y_local, grad_final_state, None, None


def cp_exchange_conv_halo(
    xBC: torch.Tensor,
    *,
    d_conv: int,
    cp_mesh: DeviceMesh,
    reverse: bool,
) -> torch.Tensor | None:
    """Exchange causal conv1d boundary halo (d_conv - 1 tokens) across CP ranks."""
    cp_size = cp_mesh.size()
    if cp_size <= 1 or d_conv <= 1:
        return None
    cp_rank = int(cp_mesh.get_local_rank())
    halo_out = xBC[:, -(d_conv - 1) :, :]
    return _CpShiftHaloFn.apply(
        halo_out, cp_mesh.get_group(), cp_rank, cp_size, reverse
    )


def cp_recv_initial_state(
    trigger: torch.Tensor,
    *,
    state_shape: tuple[int, ...],
    state_dtype: torch.dtype,
    cp_mesh: DeviceMesh,
    reverse: bool,
) -> torch.Tensor | None:
    """Receive initial SSD state from the upstream CP rank if not first in scan order."""
    cp_size = cp_mesh.size()
    if cp_size <= 1:
        return None
    cp_rank = int(cp_mesh.get_local_rank())
    src_idx = cp_rank + 1 if reverse else cp_rank - 1
    if not (0 <= src_idx < cp_size):
        return None
    cp_group = cp_mesh.get_group()
    ranks = dist.get_process_group_ranks(cp_group)
    return _CpRecvStateFn.apply(
        trigger, ranks[src_idx], cp_group, state_shape, state_dtype
    )


def cp_send_final_state(
    y_local: torch.Tensor,
    final_state: torch.Tensor,
    *,
    cp_mesh: DeviceMesh,
    reverse: bool,
) -> torch.Tensor:
    """Send final SSD state to the downstream CP rank if not last in scan order."""
    cp_size = cp_mesh.size()
    if cp_size <= 1:
        return y_local
    cp_rank = int(cp_mesh.get_local_rank())
    dst_idx = cp_rank - 1 if reverse else cp_rank + 1
    if not (0 <= dst_idx < cp_size):
        return y_local
    cp_group = cp_mesh.get_group()
    ranks = dist.get_process_group_ranks(cp_group)
    return _CpSendStateFn.apply(y_local, final_state, ranks[dst_idx], cp_group)


class _AllToAllSingleFn(torch.autograd.Function):
    """Differentiable variable-split all_to_all_single across EP ranks."""

    @staticmethod
    def forward(
        ctx: Any,
        input_tensor: torch.Tensor,
        output_split_sizes: list[int],
        input_split_sizes: list[int],
        group: dist.ProcessGroup,
    ) -> torch.Tensor:
        ctx.output_split_sizes = output_split_sizes
        ctx.input_split_sizes = input_split_sizes
        ctx.group = group
        total_out = sum(output_split_sizes)
        output_tensor = torch.empty(
            (total_out, *input_tensor.shape[1:]),
            dtype=input_tensor.dtype,
            device=input_tensor.device,
        )
        dist.all_to_all_single(
            output_tensor,
            input_tensor.contiguous(),
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=group,
        )
        return output_tensor

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None]:
        total_in = sum(ctx.input_split_sizes)
        grad_input = torch.empty(
            (total_in, *grad_output.shape[1:]),
            dtype=grad_output.dtype,
            device=grad_output.device,
        )
        dist.all_to_all_single(
            grad_input,
            grad_output.contiguous(),
            output_split_sizes=ctx.input_split_sizes,
            input_split_sizes=ctx.output_split_sizes,
            group=ctx.group,
        )
        return grad_input, None, None, None


def ep_all_to_all_routed_moe(
    x_flat: torch.Tensor,
    selected_experts: torch.Tensor,
    combine_weights: torch.Tensor,
    gate_proj: torch.Tensor,
    up_proj: torch.Tensor,
    down_proj: torch.Tensor,
    *,
    num_experts: int,
    ep_mesh: DeviceMesh,
    routed_moe_fn: Any,
) -> torch.Tensor:
    """Dispatch routed tokens across intra-node EP ranks via all_to_all_single."""
    ep_size = ep_mesh.size()
    local_experts = num_experts // ep_size
    if ep_size == 1:
        return routed_moe_fn(
            x_flat,
            selected_experts,
            combine_weights,
            gate_proj,
            up_proj,
            down_proj,
            num_local_experts=local_experts,
        )

    ep_group = ep_mesh.get_group()
    num_tokens = x_flat.shape[0]
    top_k = selected_experts.shape[1]

    flat_experts = selected_experts.reshape(-1)
    flat_weights = combine_weights.reshape(-1)
    token_indices = (
        torch.arange(num_tokens, device=x_flat.device)
        .unsqueeze(1)
        .expand(num_tokens, top_k)
        .reshape(-1)
    )
    dest_ranks = torch.div(flat_experts, local_experts, rounding_mode="floor")
    order = torch.argsort(dest_ranks, stable=True)

    sorted_dest_ranks = dest_ranks[order]
    sorted_local_experts = (flat_experts[order] % local_experts).to(torch.int64)
    sorted_tokens = token_indices[order]
    sorted_weights = flat_weights[order]

    send_counts = torch.bincount(sorted_dest_ranks, minlength=ep_size).to(torch.int64)
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts, group=ep_group)

    send_splits = send_counts.tolist()
    recv_splits = recv_counts.tolist()

    send_x = x_flat[sorted_tokens]
    recv_x = _AllToAllSingleFn.apply(send_x, recv_splits, send_splits, ep_group)

    total_recv = sum(recv_splits)
    recv_local_experts = torch.empty(
        total_recv, dtype=torch.int64, device=x_flat.device
    )
    dist.all_to_all_single(
        recv_local_experts,
        sorted_local_experts.contiguous(),
        output_split_sizes=recv_splits,
        input_split_sizes=send_splits,
        group=ep_group,
    )

    if total_recv > 0:
        unit_weights = torch.ones(
            (total_recv, 1), dtype=recv_x.dtype, device=recv_x.device
        )
        recv_out = routed_moe_fn(
            recv_x,
            recv_local_experts.unsqueeze(1),
            unit_weights,
            gate_proj,
            up_proj,
            down_proj,
            num_local_experts=local_experts,
        )
    else:
        # Keep autograd graph connected across the first all_to_all_single and expert
        # parameters even when zero tokens route to this rank.
        zero_expert = 0.0 * (gate_proj.sum() + up_proj.sum() + down_proj.sum()).to(
            recv_x.dtype
        )
        recv_out = recv_x * 0.0 + zero_expert

    returned_out = _AllToAllSingleFn.apply(recv_out, send_splits, recv_splits, ep_group)
    weighted_out = returned_out * sorted_weights.to(returned_out.dtype).unsqueeze(-1)
    out = torch.zeros_like(x_flat)
    out.index_add_(0, sorted_tokens, weighted_out.to(out.dtype))
    return out


def _float32_to_ordered_int64(values: torch.Tensor) -> torch.Tensor:
    """Biject finite float32 tensors to order-preserving signed int64 keys."""
    clean = values.float() + 0.0
    bits = clean.view(torch.int32).to(torch.int64)
    return torch.where(bits >= 0, bits, -(bits & 0x7FFFFFFF))


def _ordered_int64_to_float32(ordered: torch.Tensor) -> torch.Tensor:
    """Invert _float32_to_ordered_int64 back to float32."""
    raw_bits = torch.where(ordered >= 0, ordered, (-ordered) - 0x80000000).to(
        torch.int32
    )
    return raw_bits.view(torch.float32)


@torch.no_grad()
def exact_global_qb_beta(
    scores_local: torch.Tensor,
    valid_local: torch.Tensor,
    *,
    num_experts_per_token: int,
    num_experts: int,
    group: dist.ProcessGroup | None,
) -> torch.Tensor:
    """Compute exact step-wide (T_global * k // E)-th largest margin per layer & expert.

    Uses exact 32-bit integer binary search over order-preserving float32 bit keys
    (no pivot grid approximation) followed by discrete rank verification, failing on
    any non-finite margin across ranks.
    """
    num_layers, _num_tokens, num_e = scores_local.shape
    device = scores_local.device
    valid_scores = scores_local[:, valid_local.bool(), :].float()

    has_nonfinite = torch.tensor(
        0 if torch.isfinite(valid_scores).all() else 1,
        dtype=torch.int64,
        device=device,
    )
    if group is not None and dist.is_initialized() and dist.get_world_size(group) > 1:
        dist.all_reduce(has_nonfinite, op=dist.ReduceOp.MAX, group=group)
    if int(has_nonfinite.item()) != 0:
        raise ValueError("Non-finite QB margins encountered in exact_global_qb_beta")

    if group is None or not dist.is_initialized() or dist.get_world_size(group) <= 1:
        t_valid = valid_scores.shape[1]
        if t_valid == 0:
            return torch.zeros((num_layers, num_e), dtype=torch.float32, device=device)
        k_rank = max(1, min(t_valid, t_valid * num_experts_per_token // num_experts))
        return torch.kthvalue(valid_scores, k=t_valid - k_rank + 1, dim=1).values

    local_valid = torch.tensor(
        [valid_scores.shape[1]], dtype=torch.int64, device=device
    )
    global_valid = local_valid.clone()
    dist.all_reduce(global_valid, op=dist.ReduceOp.SUM, group=group)
    t_global = int(global_valid.item())
    if t_global == 0:
        return torch.zeros((num_layers, num_e), dtype=torch.float32, device=device)
    k_global = max(1, min(t_global, t_global * num_experts_per_token // num_experts))

    ordered = _float32_to_ordered_int64(valid_scores)
    max_ord_mag = 0x7FFFFFFF
    if ordered.shape[1] > 0:
        lo = ordered.min(dim=1).values
        hi = ordered.max(dim=1).values
    else:
        lo = torch.full(
            (num_layers, num_e), max_ord_mag, dtype=torch.int64, device=device
        )
        hi = torch.full(
            (num_layers, num_e), -max_ord_mag, dtype=torch.int64, device=device
        )

    dist.all_reduce(lo, op=dist.ReduceOp.MIN, group=group)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX, group=group)

    for _ in range(33):
        if torch.equal(lo, hi):
            break
        mid = torch.div(lo + hi + 1, 2, rounding_mode="floor")
        if ordered.shape[1] > 0:
            counts = (ordered >= mid.unsqueeze(1)).sum(dim=1, dtype=torch.int64)
        else:
            counts = torch.zeros((num_layers, num_e), dtype=torch.int64, device=device)
        dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=group)
        ge = counts >= k_global
        lo = torch.where(ge, mid, lo)
        hi = torch.where(ge, hi, mid - 1)

    if ordered.shape[1] > 0:
        cnt_ge = (ordered >= lo.unsqueeze(1)).sum(dim=1, dtype=torch.int64)
        cnt_gt = (ordered > lo.unsqueeze(1)).sum(dim=1, dtype=torch.int64)
    else:
        cnt_ge = torch.zeros((num_layers, num_e), dtype=torch.int64, device=device)
        cnt_gt = torch.zeros((num_layers, num_e), dtype=torch.int64, device=device)
    dist.all_reduce(cnt_ge, op=dist.ReduceOp.SUM, group=group)
    dist.all_reduce(cnt_gt, op=dist.ReduceOp.SUM, group=group)
    if not bool(((cnt_ge >= k_global) & (cnt_gt < k_global)).all().item()):
        raise RuntimeError(
            f"Discrete QB rank verification failed for k_global={k_global}"
        )

    return _ordered_int64_to_float32(lo)
