"""DeviceMesh parallelism: FSDP2 (DP) x Mamba-2 CP x optional intra-node EP."""

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

from marin_dna.backends.ops import run_grouped_mm_presorted, use_bf16_grouped_mm


@dataclass(frozen=True)
class ParallelConfig:
    """3D parallel topology: FSDP2 (dp * cp) x intra-node CP x decoupled intra-node EP."""

    dp: int = 1
    cp: int = 1
    ep: int = 1

    def __post_init__(self) -> None:
        if self.dp <= 0 or self.cp <= 0 or self.ep <= 0:
            raise ValueError(
                f"dp, cp, ep must be positive, got dp={self.dp}, cp={self.cp}, ep={self.ep}"
            )
        if (self.dp * self.cp) % self.ep != 0:
            raise ValueError(
                f"world_size dp * cp ({self.dp * self.cp}) must be divisible by ep ({self.ep})"
            )

    @property
    def dp_outer(self) -> int:
        """Expert data-parallel replication factor (world_size // ep)."""
        return (self.dp * self.cp) // self.ep

    @property
    def world_size(self) -> int:
        return self.dp * self.cp


@dataclass
class ParallelMesh:
    """Resolved DeviceMeshes and process groups for DP, CP, EP, and DCP."""

    config: ParallelConfig
    root_mesh: DeviceMesh
    dp_cp_mesh: DeviceMesh
    dp_mesh: DeviceMesh
    dp_outer_mesh: DeviceMesh
    ep_mesh: DeviceMesh
    cp_mesh: DeviceMesh
    ep_dp_mesh: DeviceMesh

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
        return int(self.dp_mesh.get_local_rank())


def build_parallel_mesh(
    parallel: ParallelConfig,
    *,
    device_type: str = "cuda",
) -> ParallelMesh:
    """Initialize decoupled (dp, cp) and (edp, ep) DeviceMeshes matching world_size."""
    if not dist.is_initialized():
        raise RuntimeError(
            "torch.distributed must be initialized before building ParallelMesh"
        )
    actual_world = dist.get_world_size()
    if actual_world != parallel.world_size:
        raise ValueError(
            f"ParallelConfig world_size ({parallel.world_size}) != dist world_size ({actual_world})"
        )

    # (dp, cp) keeps CP ranks contiguous (intra-node NVLink when cp <= 8).
    dp_cp_2d = init_device_mesh(
        device_type,
        (parallel.dp, parallel.cp),
        mesh_dim_names=("dp", "cp"),
    )
    dp_cp_mesh = dp_cp_2d[("dp", "cp")]._flatten("dp_cp")

    # (edp, ep) keeps EP ranks contiguous (intra-node NVLink when ep <= 8) and
    # decouples EP from DP so long-context CP > 1 runs can still use EP = 8.
    edp = parallel.dp_outer
    ep = parallel.ep
    edp_ep_2d = init_device_mesh(
        device_type,
        (edp, ep),
        mesh_dim_names=("dp_outer", "ep"),
    )

    # Flattened (ep, edp) rank order gives contiguous Shard(0) expert slices across
    # all world_size ranks for uniform DCP save/load with zero replication.
    ep_dp_ranks = [r * ep + e for e in range(ep) for r in range(edp)]
    ep_dp_mesh = DeviceMesh(device_type, ep_dp_ranks, mesh_dim_names=("ep_dp",))

    return ParallelMesh(
        config=parallel,
        root_mesh=dp_cp_2d,
        dp_cp_mesh=dp_cp_mesh,
        dp_mesh=dp_cp_2d["dp"],
        dp_outer_mesh=edp_ep_2d["dp_outer"],
        ep_mesh=edp_ep_2d["ep"],
        cp_mesh=dp_cp_2d["cp"],
        ep_dp_mesh=ep_dp_mesh,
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


def _run_cp_involution_all_to_all(
    x: torch.Tensor,
    send_gather: torch.Tensor,
    unpack_gather: torch.Tensor,
    splits: list[int],
    cp_group: dist.ProcessGroup,
) -> torch.Tensor:
    orig_shape = x.shape
    batch_size, local_seq_len = orig_shape[0], orig_shape[1]
    tail_shape = orig_shape[2:]
    x_flat = x.reshape(batch_size * local_seq_len, *tail_shape)
    send_buf = x_flat.index_select(0, send_gather).contiguous()
    recv_buf = torch.empty_like(send_buf)
    dist.all_to_all_single(
        recv_buf,
        send_buf,
        output_split_sizes=splits,
        input_split_sizes=splits,
        group=cp_group,
    )
    out_flat = recv_buf.index_select(0, unpack_gather)
    return out_flat.reshape(orig_shape)


class _CpInvolutionAllToAllFn(torch.autograd.Function):
    """Self-adjoint differentiable CP involution via gather -> all_to_all -> gather."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        send_gather: torch.Tensor,
        unpack_gather: torch.Tensor,
        splits: list[int],
        cp_group: dist.ProcessGroup,
    ) -> torch.Tensor:
        ctx.save_for_backward(send_gather, unpack_gather)
        ctx.splits = splits
        ctx.cp_group = cp_group
        return _run_cp_involution_all_to_all(
            x, send_gather, unpack_gather, splits, cp_group
        )

    @staticmethod
    def backward(
        ctx: Any, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None, None]:
        send_gather, unpack_gather = ctx.saved_tensors
        grad_in = _run_cp_involution_all_to_all(
            grad_out, send_gather, unpack_gather, ctx.splits, ctx.cp_group
        )
        return grad_in, None, None, None, None


@dataclass(frozen=True)
class CpValidPrefixPlan:
    """Precomputed CP-sharded valid-prefix involution reused across all layers."""

    send_gather: torch.Tensor
    unpack_gather: torch.Tensor
    splits: list[int]
    cp_group: dist.ProcessGroup

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        return _CpInvolutionAllToAllFn.apply(
            x, self.send_gather, self.unpack_gather, self.splits, self.cp_group
        )


def build_cp_valid_prefix_plan(
    attention_mask: torch.Tensor,
    *,
    cp_mesh: DeviceMesh,
) -> CpValidPrefixPlan | None:
    """Validate global right-padding across CP ranks and build involution plan.

    Returns ``None`` when all tokens across all CP ranks are valid so callers take
    the zero-communication unpadded fast path.
    """
    if attention_mask.ndim != 2:
        raise ValueError(
            "attention_mask must be 2D [batch, local_seq_len], "
            f"got shape {tuple(attention_mask.shape)}"
        )
    batch_size, local_seq_len = attention_mask.shape
    if batch_size == 0 or local_seq_len == 0:
        return None

    cp_size = cp_mesh.size()
    cp_rank = int(cp_mesh.get_local_rank())
    cp_group = cp_mesh.get_group()
    device = attention_mask.device

    if attention_mask.dtype == torch.bool:
        token_valid = attention_mask
        bad_vals_row = torch.zeros(batch_size, dtype=torch.int64, device=device)
    else:
        bad_vals_row = (
            ((attention_mask != 0) & (attention_mask != 1)).any(dim=1).to(torch.int64)
        )
        token_valid = attention_mask != 0

    local_counts = token_valid.sum(dim=1, dtype=torch.int64)
    first_valid = token_valid[:, 0].to(torch.int64)
    last_valid = token_valid[:, -1].to(torch.int64)
    if local_seq_len > 1:
        bad_order_row = (
            (~token_valid[:, :-1] & token_valid[:, 1:]).any(dim=1).to(torch.int64)
        )
    else:
        bad_order_row = torch.zeros(batch_size, dtype=torch.int64, device=device)

    local_summary = torch.stack(
        [local_counts, first_valid, last_valid, bad_order_row, bad_vals_row],
        dim=1,
    ).contiguous()
    gathered_list = [torch.empty_like(local_summary) for _ in range(cp_size)]
    dist.all_gather(gathered_list, local_summary, group=cp_group)
    gathered = torch.stack(gathered_list, dim=0)  # [cp_size, batch_size, 5]

    any_bad_vals = gathered[:, :, 4].any()
    any_local_bad_order = gathered[:, :, 3].any()
    # Cross-rank boundary check: rank r ends with 0 and rank r+1 starts with 1.
    any_boundary_bad_order = (
        (gathered[:-1, :, 2] == 0) & (gathered[1:, :, 1] == 1)
    ).any()
    global_valid_lengths = gathered[:, :, 0].sum(dim=0)
    global_seq_len = cp_size * local_seq_len
    has_pad = (global_valid_lengths < global_seq_len).any()

    bad_vals_b, local_bad_b, boundary_bad_b, has_pad_b = torch.stack(
        [any_bad_vals, any_local_bad_order, any_boundary_bad_order, has_pad]
    ).tolist()
    if bad_vals_b:
        raise ValueError("attention_mask must contain only boolean or 0/1 values")
    if local_bad_b or boundary_bad_b:
        raise ValueError(
            "attention_mask must use contiguous right-padding (1...1 0...0 per sample); "
            "left-padded or non-contiguous masks are not supported"
        )
    if not has_pad_b:
        return None

    local_total = batch_size * local_seq_len
    batch_idx = (
        torch.arange(batch_size, device=device, dtype=torch.long)
        .unsqueeze(1)
        .expand(batch_size, local_seq_len)
    )
    local_pos = (
        torch.arange(local_seq_len, device=device, dtype=torch.long)
        .unsqueeze(0)
        .expand(batch_size, local_seq_len)
    )
    global_pos = cp_rank * local_seq_len + local_pos
    n_b = global_valid_lengths.unsqueeze(1)
    dst_global = torch.where(global_pos < n_b, n_b - 1 - global_pos, global_pos)
    dst_rank = torch.div(dst_global, local_seq_len, rounding_mode="floor")
    dst_local_pos = dst_global - dst_rank * local_seq_len

    flat_dst_rank = dst_rank.reshape(-1)
    flat_dst_slot = (batch_idx * local_seq_len + dst_local_pos).reshape(-1)
    send_key = flat_dst_rank * local_total + flat_dst_slot
    send_gather = torch.argsort(send_key, stable=True)

    # Because f_b is a symmetric involution, rank r receives from rank q at the exact
    # local slots where flat_dst_rank == q, in strictly increasing local-slot order.
    recv_order = torch.argsort(flat_dst_rank, stable=True)
    unpack_gather = torch.argsort(recv_order, stable=True)

    sorted_dst_ranks = flat_dst_rank.index_select(0, recv_order)
    boundaries = torch.arange(cp_size + 1, device=device, dtype=sorted_dst_ranks.dtype)
    offs = torch.searchsorted(sorted_dst_ranks, boundaries, side="left")
    counts = offs[1:] - offs[:-1]
    splits: list[int] = [int(v) for v in counts.tolist()]

    return CpValidPrefixPlan(
        send_gather=send_gather,
        unpack_gather=unpack_gather,
        splits=splits,
        cp_group=cp_group,
    )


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
    use_presorted_grouped_mm: bool = False,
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
    top_k = selected_experts.shape[1]
    flat_experts = selected_experts.reshape(-1)

    if use_presorted_grouped_mm and use_bf16_grouped_mm(x_flat):
        from marin_dna.backends._triton_moe import (
            triton_ep_block_permute,
            triton_moe_weighted_unpermute,
        )

        # Single sort by global expert id groups by both dest_rank and local_expert,
        # eliminating the 3rd all_to_all_single (expert ids) and the 2nd argsort.
        order = torch.argsort(flat_experts.to(torch.int32), stable=False)
        sorted_tokens = torch.div(order, top_k, rounding_mode="floor")

        send_ec = torch.zeros(num_experts, dtype=torch.int32, device=x_flat.device)
        ones = torch.ones(1, dtype=torch.int32, device=x_flat.device).expand_as(
            flat_experts
        )
        send_ec.scatter_add_(0, flat_experts, ones)
        send_ec_2d = send_ec.view(ep_size, local_experts)
        recv_ec_2d = torch.empty_like(send_ec_2d)
        dist.all_to_all_single(recv_ec_2d, send_ec_2d, group=ep_group)

        send_splits_t = send_ec_2d.sum(dim=1, dtype=torch.int64)
        recv_splits_t = recv_ec_2d.sum(dim=1, dtype=torch.int64)
        max_blk_t = recv_ec_2d.max().to(torch.int64).unsqueeze(0)
        host_vals = torch.cat([send_splits_t, recv_splits_t, max_blk_t]).tolist()
        send_splits = host_vals[:ep_size]
        recv_splits = host_vals[ep_size : 2 * ep_size]
        max_block_rows = int(host_vals[2 * ep_size])

        x_comm = x_flat.to(torch.bfloat16)
        send_x = x_comm[sorted_tokens]
        recv_x = _AllToAllSingleFn.apply(send_x, recv_splits, send_splits, ep_group)

        total_recv = sum(recv_splits)
        if total_recv > 0:
            counts_flat = recv_ec_2d.reshape(-1)
            src_offs_flat = (
                torch.cumsum(counts_flat, dim=0, dtype=torch.int32) - counts_flat
            )
            counts_trans = recv_ec_2d.t().contiguous().reshape(-1)
            dst_offs_trans = (
                torch.cumsum(counts_trans, dim=0, dtype=torch.int32) - counts_trans
            )
            dst_offs_flat = (
                dst_offs_trans.view(local_experts, ep_size).t().contiguous().reshape(-1)
            )
            offs = torch.cumsum(
                recv_ec_2d.sum(dim=0, dtype=torch.int32), dim=0, dtype=torch.int32
            )

            x_grouped = triton_ep_block_permute(
                recv_x, counts_flat, src_offs_flat, dst_offs_flat, max_block_rows
            )
            y_grouped = run_grouped_mm_presorted(
                x_grouped, offs, gate_proj, up_proj, down_proj
            )
            recv_out = triton_ep_block_permute(
                y_grouped, counts_flat, dst_offs_flat, src_offs_flat, max_block_rows
            )
        else:
            zero_expert = 0.0 * (gate_proj.sum() + up_proj.sum() + down_proj.sum()).to(
                recv_x.dtype
            )
            recv_out = recv_x * 0.0 + zero_expert

        returned_out = _AllToAllSingleFn.apply(
            recv_out, send_splits, recv_splits, ep_group
        )
        out = triton_moe_weighted_unpermute(returned_out, order, combine_weights)
        return out.to(x_flat.dtype)

    flat_weights = combine_weights.reshape(-1)
    dest_ranks = torch.div(flat_experts, local_experts, rounding_mode="floor")
    order = torch.argsort(dest_ranks.to(torch.int32), stable=False)

    sorted_dest_ranks = dest_ranks[order]
    sorted_local_experts = (flat_experts[order] % local_experts).to(torch.int64)
    sorted_tokens = torch.div(order, top_k, rounding_mode="floor")
    sorted_weights = flat_weights[order]

    send_counts = torch.zeros(ep_size, dtype=torch.int64, device=x_flat.device)
    ones = torch.ones(1, dtype=torch.int64, device=x_flat.device).expand_as(
        sorted_dest_ranks
    )
    send_counts.scatter_add_(0, sorted_dest_ranks, ones)
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts, group=ep_group)

    # Coalesce both split vectors into one GPU-to-CPU sync per MoE layer.
    splits_host = torch.cat([send_counts, recv_counts]).tolist()
    send_splits = splits_host[:ep_size]
    recv_splits = splits_host[ep_size:]

    x_comm = x_flat.to(torch.bfloat16) if use_bf16_grouped_mm(x_flat) else x_flat
    send_x = x_comm[sorted_tokens]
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
        recv_out = routed_moe_fn(
            recv_x,
            recv_local_experts.unsqueeze(1),
            None,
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
    out = torch.zeros_like(x_comm)
    out.index_add_(0, sorted_tokens, weighted_out.to(out.dtype))
    return out.to(x_flat.dtype)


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

    Uses exact 4-pass 8-bit Triton radix-histogram selection on CUDA (5 collectives,
    zero in-loop host syncs) and exact 32-bit integer binary search on CPU, with
    discrete rank verification and fail-closed non-finite rejection.
    """
    if scores_local.is_cuda:
        from marin_dna.backends._qb_radix import exact_global_qb_beta_cuda_radix

        return exact_global_qb_beta_cuda_radix(
            scores_local,
            valid_local,
            num_experts_per_token=num_experts_per_token,
            num_experts=num_experts,
            group=group,
        )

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
