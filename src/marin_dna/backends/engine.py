"""Tier 1 runtime wrapper applying BlockOps, DeviceMesh FSDP2/CP/EP, and activation ckpt."""

import math
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
)
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from marin_dna.backends.distributed import (
    ParallelMesh,
    build_cp_valid_prefix_plan,
    cp_exchange_conv_halo,
    cp_recv_initial_state,
    cp_send_final_state,
    ep_all_to_all_routed_moe,
    exact_global_qb_beta,
)
from marin_dna.backends.ops import (
    BlockOps,
    MoeBackendKind,
    ReferenceBlockOps,
    TritonGroupedBlockOps,
    use_bf16_grouped_mm,
)
from marin_dna.models.bimamba_moe.modeling_bimamba_moe import (
    BiMamba2MoeBlock,
    BiMamba2MoeForMaskedLM,
    BiMamba2MoeOutput,
    BiMamba2RoutedExperts,
    ExecutionHooks,
    MoeLayerStats,
    ValidPrefixPlan,
    validate_and_build_local_valid_prefix_plan,
)


def _unwrap_block(module: nn.Module) -> BiMamba2MoeBlock:
    inner = getattr(module, "_checkpoint_wrapped_module", module)
    assert isinstance(inner, BiMamba2MoeBlock)
    return inner


class BackendExecutionHooks:
    """Tier 1 ExecutionHooks adapter connecting BlockOps + ParallelMesh to HF modules."""

    def __init__(
        self,
        block_ops: BlockOps,
        parallel_mesh: ParallelMesh | None = None,
    ) -> None:
        self.block_ops = block_ops
        self.parallel_mesh = parallel_mesh

    @property
    def cp_size(self) -> int:
        return self.parallel_mesh.config.cp if self.parallel_mesh is not None else 1

    @property
    def ep_size(self) -> int:
        return self.parallel_mesh.config.ep if self.parallel_mesh is not None else 1

    @property
    def compute_local_qb(self) -> bool:
        return False

    def build_valid_prefix_plan(
        self, attention_mask: torch.Tensor
    ) -> ValidPrefixPlan | None:
        if self.parallel_mesh is None or self.cp_size <= 1:
            return validate_and_build_local_valid_prefix_plan(attention_mask)
        return build_cp_valid_prefix_plan(
            attention_mask, cp_mesh=self.parallel_mesh.cp_mesh
        )

    def serialize_reverse_branch(
        self, u_rev: torch.Tensor, fwd_out: torch.Tensor
    ) -> torch.Tensor:
        if self.cp_size > 1 and torch.is_grad_enabled() and fwd_out.requires_grad:
            return u_rev + 0.0 * fwd_out.sum()
        return u_rev

    def conv_halo(
        self, xBC: torch.Tensor, *, d_conv: int, reverse: bool
    ) -> torch.Tensor | None:
        if self.parallel_mesh is None or self.cp_size <= 1:
            return None
        return cp_exchange_conv_halo(
            xBC, d_conv=d_conv, cp_mesh=self.parallel_mesh.cp_mesh, reverse=reverse
        )

    def causal_conv1d(
        self,
        xBC: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        *,
        d_conv: int,
        halo: torch.Tensor | None,
    ) -> torch.Tensor:
        return self.block_ops.causal_conv1d(xBC, weight, bias, d_conv=d_conv, halo=halo)

    def recv_initial_state(
        self,
        trigger: torch.Tensor,
        *,
        state_shape: tuple[int, ...],
        state_dtype: torch.dtype,
        reverse: bool,
    ) -> torch.Tensor | None:
        if self.parallel_mesh is None or self.cp_size <= 1:
            return None
        return cp_recv_initial_state(
            trigger,
            state_shape=state_shape,
            state_dtype=state_dtype,
            cp_mesh=self.parallel_mesh.cp_mesh,
            reverse=reverse,
        )

    def send_final_state(
        self,
        y_local: torch.Tensor,
        final_state: torch.Tensor,
        *,
        reverse: bool,
    ) -> torch.Tensor:
        if self.parallel_mesh is None or self.cp_size <= 1:
            return y_local
        return cp_send_final_state(
            y_local,
            final_state,
            cp_mesh=self.parallel_mesh.cp_mesh,
            reverse=reverse,
        )

    def ssd_scan(
        self,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        *,
        chunk_size: int,
        dt_bias: torch.Tensor,
        D: torch.Tensor,
        initial_states: torch.Tensor | None,
        return_final_states: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if return_final_states and x.shape[1] % chunk_size != 0:
            # Both reference and Triton chunked SSD zero-pad trailing partial chunks
            # before applying softplus(dt + dt_bias), which decays final_states across
            # phantom padded positions and corrupts inter-rank CP state handoff.
            raise ValueError(
                f"ssd_scan with return_final_states=True requires local sequence length "
                f"({x.shape[1]}) to be divisible by chunk_size ({chunk_size})"
            )
        return self.block_ops.ssd_scan(
            x,
            dt,
            A,
            B,
            C,
            chunk_size=chunk_size,
            dt_bias=dt_bias,
            D=D,
            initial_states=initial_states,
            return_final_states=return_final_states,
        )

    def swiglu(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return self.block_ops.swiglu(gate, up)

    def rms_norm_gated(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        *,
        eps: float,
        norm_before_gate: bool,
    ) -> torch.Tensor:
        return self.block_ops.rms_norm_gated(
            x, z, weight, eps=eps, norm_before_gate=norm_before_gate
        )

    def select_experts(
        self, layer_idx: int, selected_experts: torch.Tensor
    ) -> torch.Tensor:
        return selected_experts

    def routed_moe(
        self,
        x_flat: torch.Tensor,
        selected_experts: torch.Tensor,
        combine_weights: torch.Tensor,
        gate_proj: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        *,
        num_experts: int,
    ) -> torch.Tensor:
        if self.parallel_mesh is not None and self.ep_size > 1:
            use_presorted = (
                isinstance(self.block_ops, TritonGroupedBlockOps)
                and self.block_ops.config.moe == MoeBackendKind.GROUPED_MM
                and use_bf16_grouped_mm(x_flat)
            )
            if use_presorted:
                assert isinstance(self.block_ops, TritonGroupedBlockOps)
                self.block_ops.grouped_mm_calls += 1
            return ep_all_to_all_routed_moe(
                x_flat,
                selected_experts,
                combine_weights,
                gate_proj,
                up_proj,
                down_proj,
                num_experts=num_experts,
                ep_mesh=self.parallel_mesh.ep_mesh,
                routed_moe_fn=self.block_ops.routed_moe,
                use_presorted_grouped_mm=use_presorted,
            )
        return self.block_ops.routed_moe(
            x_flat,
            selected_experts,
            combine_weights,
            gate_proj,
            up_proj,
            down_proj,
            num_local_experts=num_experts,
        )


def shard_experts_for_ep(
    model: BiMamba2MoeForMaskedLM, parallel_mesh: ParallelMesh
) -> None:
    """Slice routed expert weights [E, ...] -> [E // EP, ...] in place on each EP rank."""
    ep_size = parallel_mesh.config.ep
    if ep_size <= 1:
        return
    dp_outer = parallel_mesh.config.dp_outer
    ep_rank = parallel_mesh.ep_rank
    num_experts = model.config.num_experts
    if num_experts % (ep_size * dp_outer) != 0:
        raise ValueError(
            f"num_experts ({num_experts}) must be divisible by ep * dp_outer "
            f"({ep_size * dp_outer}) for uniform DCP expert sharding"
        )
    local_e = num_experts // ep_size
    start = ep_rank * local_e
    end = start + local_e
    for layer_mod in model.model.layers:
        layer = _unwrap_block(layer_mod)
        experts: BiMamba2RoutedExperts = layer.moe.experts
        experts.global_num_experts = num_experts
        if experts.num_experts == local_e:
            continue
        experts.gate_proj = nn.Parameter(experts.gate_proj.data[start:end].clone())
        experts.up_proj = nn.Parameter(experts.up_proj.data[start:end].clone())
        experts.down_proj = nn.Parameter(experts.down_proj.data[start:end].clone())
        experts.num_experts = local_e


def apply_activation_checkpointing(model: BiMamba2MoeForMaskedLM) -> None:
    """Wrap each BiMamba2MoeBlock with checkpoint_wrapper before FSDP2 sharding."""
    for i, layer in enumerate(model.model.layers):
        if not hasattr(layer, "_checkpoint_wrapped_module"):
            model.model.layers[i] = checkpoint_wrapper(layer, preserve_rng_state=False)


def apply_fsdp2(
    model: BiMamba2MoeForMaskedLM,
    parallel_mesh: ParallelMesh,
    *,
    param_dtype: torch.dtype = torch.bfloat16,
    reduce_dtype: torch.dtype = torch.float32,
    activation_checkpointing: bool = False,
) -> None:
    """Apply EP expert slicing, optional activation checkpointing, and FSDP2 sharding."""
    mp_policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=reduce_dtype)
    ep_size = parallel_mesh.config.ep
    dp_outer = parallel_mesh.config.dp_outer
    dp_cp_size = parallel_mesh.dp_cp_mesh.size()

    if ep_size > 1:
        shard_experts_for_ep(model, parallel_mesh)

    if activation_checkpointing:
        apply_activation_checkpointing(model)

    for layer_mod in model.model.layers:
        layer = _unwrap_block(layer_mod)
        if ep_size > 1:
            if dp_outer > 1:
                fully_shard(
                    layer.moe.experts,
                    mesh=parallel_mesh.dp_outer_mesh,
                    mp_policy=mp_policy,
                )
            if dp_cp_size > 1:
                fully_shard(
                    layer_mod,
                    mesh=parallel_mesh.dp_cp_mesh,
                    mp_policy=mp_policy,
                    ignored_params=set(layer.moe.experts.parameters()),
                )
        elif dp_cp_size > 1:
            fully_shard(layer_mod, mesh=parallel_mesh.dp_cp_mesh, mp_policy=mp_policy)

    if dp_cp_size > 1:
        ignored = (
            {
                p
                for layer_mod in model.model.layers
                for p in _unwrap_block(layer_mod).moe.experts.parameters()
            }
            if ep_size > 1
            else None
        )
        fully_shard(
            model,
            mesh=parallel_mesh.dp_cp_mesh,
            mp_policy=mp_policy,
            ignored_params=ignored,
        )

    # Overlap layer i+1 AllGather with layer i compute in fwd, and layer i-1 in bwd.
    fsdp_layers = [
        m for m in model.model.layers if hasattr(m, "set_modules_to_forward_prefetch")
    ]
    for i, layer_mod in enumerate(fsdp_layers):
        if i + 1 < len(fsdp_layers):
            layer_mod.set_modules_to_forward_prefetch([fsdp_layers[i + 1]])  # type: ignore[operator]
        if i > 0:
            layer_mod.set_modules_to_backward_prefetch([fsdp_layers[i - 1]])  # type: ignore[operator]

    if ep_size > 1 and dp_outer > 1:
        fsdp_experts = [
            _unwrap_block(m).moe.experts
            for m in model.model.layers
            if hasattr(_unwrap_block(m).moe.experts, "set_modules_to_forward_prefetch")
        ]
        for i, exp_mod in enumerate(fsdp_experts):
            if i + 1 < len(fsdp_experts):
                exp_mod.set_modules_to_forward_prefetch([fsdp_experts[i + 1]])  # type: ignore[operator]
            if i > 0:
                exp_mod.set_modules_to_backward_prefetch([fsdp_experts[i - 1]])  # type: ignore[operator]


def _gather_tensor_or_dtensor(tensor: torch.Tensor) -> torch.Tensor:
    if hasattr(tensor, "full_tensor"):
        return tensor.full_tensor().detach().cpu()  # type: ignore[no-any-return]
    return tensor.detach().cpu()


def export_canonical_state_dict(
    model: BiMamba2MoeForMaskedLM,
    parallel_mesh: ParallelMesh | None = None,
) -> dict[str, torch.Tensor]:
    """Gather a distributed/EP/AC-wrapped model back into canonical HF state_dict keys."""
    raw_state = model.state_dict()
    ep_size = parallel_mesh.config.ep if parallel_mesh is not None else 1
    ep_group = parallel_mesh.ep_group if parallel_mesh is not None else None

    canonical: dict[str, torch.Tensor] = {}
    for raw_key, val in raw_state.items():
        clean_key = raw_key.replace("._checkpoint_wrapped_module.", ".")
        full_val = _gather_tensor_or_dtensor(val)
        if ep_size > 1 and ".moe.experts." in clean_key:
            assert ep_group is not None
            dev_val = (
                val.full_tensor().detach()
                if hasattr(val, "full_tensor")
                else val.detach()
            )
            dev_list = [torch.empty_like(dev_val) for _ in range(ep_size)]
            dist.all_gather(dev_list, dev_val.contiguous(), group=ep_group)
            canonical[clean_key] = torch.cat([t.cpu() for t in dev_list], dim=0)
        else:
            canonical[clean_key] = full_val.clone()
    return canonical


@torch.no_grad()
def sync_ep_cp_expert_grads(
    model: BiMamba2MoeForMaskedLM, parallel_mesh: ParallelMesh | None
) -> None:
    """Normalize EP expert gradients by ep after all-to-all (sum) and edp FSDP2 (avg)."""
    if parallel_mesh is None or parallel_mesh.config.ep <= 1:
        return
    ep_size = parallel_mesh.config.ep
    inv_ep = 1.0 / float(ep_size)
    grads: list[torch.Tensor] = []
    for layer_mod in model.model.layers:
        layer = _unwrap_block(layer_mod)
        for p in layer.moe.experts.parameters():
            if p.grad is None:
                continue
            g_local = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
            grads.append(g_local)
    if grads:
        torch._foreach_mul_(grads, inv_ep)


@dataclass(frozen=True)
class QbSyncStats:
    """Global routing load-balance diagnostics returned by ``sync_qb_biases``."""

    load_mean: torch.Tensor
    load_worst: torch.Tensor
    dead_experts: torch.Tensor
    routing_entropy_norm: torch.Tensor
    global_counts: torch.Tensor


@torch.no_grad()
def compute_routing_entropy_norm(counts: torch.Tensor) -> torch.Tensor:
    """Compute mean normalized routing entropy ``H / ln(E)`` across layers."""
    num_experts = int(counts.shape[-1])
    if num_experts <= 1:
        return torch.ones((), dtype=torch.float32, device=counts.device)
    counts_f = counts.float()
    totals = counts_f.sum(dim=-1, keepdim=True)
    probs = torch.where(
        totals > 0.0,
        counts_f / totals.clamp(min=1.0),
        torch.zeros_like(counts_f),
    )
    log_probs = torch.where(
        probs > 0.0,
        torch.log(probs.clamp(min=1e-30)),
        torch.zeros_like(probs),
    )
    entropy = -(probs * log_probs).sum(dim=-1)
    return (entropy / math.log(float(num_experts))).mean()


@torch.no_grad()
def sync_qb_biases(
    model: BiMamba2MoeForMaskedLM,
    moe_stats: tuple[MoeLayerStats, ...],
    parallel_mesh: ParallelMesh | None,
) -> QbSyncStats:
    """Compute exact step-wide global QB thresholds across DP x CP and update router_bias."""
    num_layers = len(moe_stats)
    scores_all = torch.stack([s.s_minus_alpha for s in moe_stats], dim=0)  # [L, T, E]
    valid_flat = moe_stats[0].valid_flat
    counts = torch.stack([s.expert_counts for s in moe_stats], dim=0).float()

    dp_cp_group = (
        parallel_mesh.dp_cp_group
        if parallel_mesh is not None and parallel_mesh.config.world_size > 1
        else None
    )
    betas = exact_global_qb_beta(
        scores_all,
        valid_flat,
        num_experts_per_token=model.config.num_experts_per_token,
        num_experts=model.config.num_experts,
        group=dp_cp_group,
    )

    if dp_cp_group is not None:
        dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=dp_cp_group)

    model.apply_qb_bias_updates([betas[i] for i in range(num_layers)])

    mean_loads = counts.mean(dim=-1).clamp(min=1e-9)
    ratios = counts.max(dim=-1).values / mean_loads
    dead = (counts == 0).sum()
    routing_entropy_norm = compute_routing_entropy_norm(counts)
    return QbSyncStats(
        load_mean=ratios.mean(),
        load_worst=ratios.max(),
        dead_experts=dead,
        routing_entropy_norm=routing_entropy_norm,
        global_counts=counts,
    )


class BiMamba2MoeRuntime(nn.Module):
    """Execution runtime routing forwards through FSDP2-wrapped HF model hooks."""

    def __init__(
        self,
        model: BiMamba2MoeForMaskedLM,
        *,
        block_ops: BlockOps | None = None,
        parallel_mesh: ParallelMesh | None = None,
        activation_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.model = model
        self.block_ops: BlockOps = block_ops or ReferenceBlockOps()
        self.parallel_mesh = parallel_mesh
        self.activation_checkpointing = activation_checkpointing
        self._exec_hooks: ExecutionHooks = BackendExecutionHooks(
            self.block_ops, parallel_mesh=parallel_mesh
        )
        self.last_local_loss_sum: torch.Tensor | None = None
        self.last_local_weight_sum: torch.Tensor | None = None
        self.last_local_unweighted_loss_sum: torch.Tensor | None = None
        self.last_local_masked: torch.Tensor | None = None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        *,
        is_lowercase: torch.Tensor | None = None,
        repeat_weight: float = 1.0,
        global_masked_override: torch.Tensor | None = None,
        global_loss_weight_override: torch.Tensor | None = None,
    ) -> BiMamba2MoeOutput:
        # Execute through self.model(...) so FSDP2 root, block, and expert hooks all fire.
        out = self.model(
            input_ids,
            attention_mask=attention_mask,
            labels=None,
            return_dict=True,
            exec_hooks=self._exec_hooks,
        )
        assert isinstance(out, BiMamba2MoeOutput)

        loss: torch.Tensor | None = None
        self.last_local_loss_sum = None
        self.last_local_weight_sum = None
        self.last_local_unweighted_loss_sum = None
        self.last_local_masked = None
        if labels is not None:
            logits_f = out.logits.float().reshape(-1, self.model.config.vocab_size)
            flat_labels = labels.reshape(-1)
            flat_masked = flat_labels != -100
            local_masked = flat_masked.sum(dtype=torch.float32)

            if is_lowercase is not None and repeat_weight != 1.0:
                ce_per_tok = F.cross_entropy(
                    logits_f,
                    flat_labels,
                    ignore_index=-100,
                    reduction="none",
                )
                flat_lower = is_lowercase.reshape(-1).bool()
                tok_weights = torch.where(
                    flat_lower,
                    ce_per_tok.new_full((), float(repeat_weight)),
                    ce_per_tok.new_ones(()),
                ) * flat_masked.to(ce_per_tok.dtype)
                local_loss_sum = (ce_per_tok * tok_weights).sum(dtype=torch.float32)
                local_unweighted_loss_sum = ce_per_tok.detach().sum(dtype=torch.float32)
                local_weight_sum = tok_weights.sum(dtype=torch.float32)
            else:
                local_loss_sum = F.cross_entropy(
                    logits_f,
                    flat_labels,
                    ignore_index=-100,
                    reduction="sum",
                )
                local_unweighted_loss_sum = local_loss_sum.detach()
                local_weight_sum = local_masked

            self.last_local_loss_sum = local_loss_sum.detach()
            self.last_local_weight_sum = local_weight_sum.detach()
            self.last_local_unweighted_loss_sum = local_unweighted_loss_sum
            self.last_local_masked = local_masked.detach()

            denom_override = (
                global_loss_weight_override
                if global_loss_weight_override is not None
                else global_masked_override
            )
            if (
                self.parallel_mesh is not None
                and self.parallel_mesh.config.world_size > 1
            ):
                # Global weight denominator across DP x CP so FSDP2 dp_cp AVG yields
                # exact global weighted MLM cross-entropy gradients.
                if denom_override is not None:
                    global_denom = denom_override
                else:
                    global_denom = local_weight_sum.clone()
                    dist.all_reduce(
                        global_denom,
                        op=dist.ReduceOp.SUM,
                        group=self.parallel_mesh.dp_cp_group,
                    )
                dp_cp_size = float(self.parallel_mesh.config.world_size)
                loss = local_loss_sum * (dp_cp_size / global_denom.clamp(min=1e-9))
            else:
                denom = (
                    denom_override if denom_override is not None else local_weight_sum
                )
                loss = local_loss_sum / denom.clamp(min=1e-9)

        return BiMamba2MoeOutput(
            loss=loss,
            logits=out.logits,
            hidden_states=None,
            attentions=None,
            moe_stats=out.moe_stats,
        )
