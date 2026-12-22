"""Tests for Tier 1 BlockOps, DeviceMesh FSDP2/CP/EP, QB quantiles, and state export."""

import os
import socket
from pathlib import Path

import pytest


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _cp_worker(
    rank: int,
    world_size: int,
    port: int,
    init_state_dict: dict[str, object],
    input_ids_cpu: object,
    labels_cpu: object,
    activation_checkpointing: bool,
    out_file: str,
) -> None:
    import torch
    import torch.distributed as dist

    from marin_dna.backends.distributed import ParallelConfig, build_parallel_mesh
    from marin_dna.backends.engine import (
        BiMamba2MoeRuntime,
        apply_activation_checkpointing,
    )
    from marin_dna.backends.ops import ReferenceBlockOps
    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        spec = BiMamba2MoeSpec(
            vocab_size=64,
            hidden_size=64,
            num_hidden_layers=1,
            num_heads=2,
            head_dim=64,
            expand=2,
            d_state=16,
            ngroups=1,
            d_conv=4,
            chunk_size=8,
            num_experts=4,
            num_experts_per_token=2,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
        )
        model = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
        model.load_state_dict(init_state_dict)  # type: ignore[arg-type]
        if activation_checkpointing:
            apply_activation_checkpointing(model)
        mesh = build_parallel_mesh(
            ParallelConfig(dp=1, cp=world_size, ep=1), device_type="cpu"
        )
        runtime = BiMamba2MoeRuntime(
            model,
            block_ops=ReferenceBlockOps(),
            parallel_mesh=mesh,
            activation_checkpointing=activation_checkpointing,
        )
        ids = input_ids_cpu  # type: ignore[assignment]
        lbl = labels_cpu  # type: ignore[assignment]
        local_seq = ids.shape[1] // world_size
        s0 = rank * local_seq
        s1 = s0 + local_seq
        out = runtime(ids[:, s0:s1], labels=lbl[:, s0:s1])
        assert out.loss is not None
        (out.loss / float(world_size)).backward()
        grads: dict[str, torch.Tensor] = {}
        for name, p in model.named_parameters():
            clean_name = name.replace("._checkpoint_wrapped_module.", ".")
            assert p.grad is not None
            g = p.grad.clone()
            dist.all_reduce(g, op=dist.ReduceOp.SUM)
            grads[clean_name] = g
        if rank == 0:
            torch.save(
                {"logits_0": out.logits.detach(), "grads": grads},
                out_file,
            )
    finally:
        dist.destroy_process_group()


def _ep_worker(
    rank: int,
    world_size: int,
    port: int,
    init_state_dict: dict[str, object],
    input_ids_cpu: object,
    labels_cpu: object,
    out_file: str,
) -> None:
    import torch
    import torch.distributed as dist

    from marin_dna.backends.distributed import ParallelConfig, build_parallel_mesh
    from marin_dna.backends.engine import (
        BiMamba2MoeRuntime,
        apply_fsdp2,
        export_canonical_state_dict,
        sync_ep_cp_expert_grads,
    )
    from marin_dna.backends.ops import ReferenceBlockOps
    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        spec = BiMamba2MoeSpec(
            vocab_size=64,
            hidden_size=64,
            num_hidden_layers=1,
            num_heads=2,
            head_dim=64,
            expand=2,
            d_state=16,
            ngroups=1,
            d_conv=4,
            chunk_size=8,
            num_experts=4,
            num_experts_per_token=2,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
        )
        model = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
        model.load_state_dict(init_state_dict)  # type: ignore[arg-type]
        mesh = build_parallel_mesh(
            ParallelConfig(dp=world_size, cp=1, ep=world_size), device_type="cpu"
        )
        apply_fsdp2(model, mesh, param_dtype=torch.float32, reduce_dtype=torch.float32)
        runtime = BiMamba2MoeRuntime(
            model, block_ops=ReferenceBlockOps(), parallel_mesh=mesh
        )
        ids = input_ids_cpu[rank : rank + 1]  # type: ignore[index]
        lbl = labels_cpu[rank : rank + 1]  # type: ignore[index]
        out = runtime(ids, labels=lbl)
        assert out.loss is not None
        out.loss.backward()
        sync_ep_cp_expert_grads(model, mesh)

        grads: dict[str, torch.Tensor] = {}
        for name, p in model.named_parameters():
            assert p.grad is not None
            g_full = (
                p.grad.full_tensor().detach().clone()
                if hasattr(p.grad, "full_tensor")
                else p.grad.detach().clone()
            )
            if ".moe.experts." in name:
                gathered = [torch.empty_like(g_full) for _ in range(world_size)]
                dist.all_gather(gathered, g_full.contiguous(), group=mesh.ep_group)
                grads[name] = torch.cat(gathered, dim=0)
            else:
                grads[name] = g_full

        exported = export_canonical_state_dict(model, mesh)
        logits_all = [torch.empty_like(out.logits.detach()) for _ in range(world_size)]
        dist.all_gather(logits_all, out.logits.detach().contiguous())
        if rank == 0:
            torch.save(
                {
                    "logits": torch.cat(logits_all, dim=0),
                    "grads": grads,
                    "exported_state": exported,
                },
                out_file,
            )
    finally:
        dist.destroy_process_group()


def _dp_cp_ep_4rank_worker(
    rank: int,
    port: int,
    init_state_dict: dict[str, object],
    input_ids_cpu: object,
    labels_cpu: object,
    out_file: str,
) -> None:
    import torch
    import torch.distributed as dist

    from marin_dna.backends.distributed import ParallelConfig, build_parallel_mesh
    from marin_dna.backends.engine import (
        BiMamba2MoeRuntime,
        apply_fsdp2,
        sync_ep_cp_expert_grads,
    )
    from marin_dna.backends.ops import ReferenceBlockOps
    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=4)
    try:
        spec = BiMamba2MoeSpec(
            vocab_size=64,
            hidden_size=64,
            num_hidden_layers=1,
            num_heads=2,
            head_dim=64,
            expand=2,
            d_state=16,
            ngroups=1,
            d_conv=4,
            chunk_size=8,
            num_experts=4,
            num_experts_per_token=2,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
        )
        model = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
        model.load_state_dict(init_state_dict)  # type: ignore[arg-type]
        mesh = build_parallel_mesh(ParallelConfig(dp=2, cp=2, ep=2), device_type="cpu")
        apply_fsdp2(
            model,
            mesh,
            param_dtype=torch.float32,
            reduce_dtype=torch.float32,
            activation_checkpointing=True,
        )
        runtime = BiMamba2MoeRuntime(
            model,
            block_ops=ReferenceBlockOps(),
            parallel_mesh=mesh,
            activation_checkpointing=True,
        )
        dp_rank = mesh.dp_rank
        cp_rank = mesh.cp_rank
        ids = input_ids_cpu[dp_rank : dp_rank + 1, cp_rank * 8 : (cp_rank + 1) * 8]  # type: ignore[index]
        lbl = labels_cpu[dp_rank : dp_rank + 1, cp_rank * 8 : (cp_rank + 1) * 8]  # type: ignore[index]
        out = runtime(ids, labels=lbl)
        assert out.loss is not None
        out.loss.backward()
        sync_ep_cp_expert_grads(model, mesh)

        grads: dict[str, torch.Tensor] = {}
        for name, p in model.named_parameters():
            clean_name = name.replace("._checkpoint_wrapped_module.", ".")
            assert p.grad is not None
            g_full = (
                p.grad.full_tensor().detach().clone()
                if hasattr(p.grad, "full_tensor")
                else p.grad.detach().clone()
            )
            if ".moe.experts." in clean_name:
                gathered = [torch.empty_like(g_full) for _ in range(2)]
                dist.all_gather(gathered, g_full.contiguous(), group=mesh.ep_group)
                grads[clean_name] = torch.cat(gathered, dim=0)
            else:
                grads[clean_name] = g_full

        if rank == 0:
            torch.save({"logits_00": out.logits.detach(), "grads": grads}, out_file)
    finally:
        dist.destroy_process_group()


def _qb_worker(rank: int, port: int, out_file: str) -> None:
    import torch
    import torch.distributed as dist

    from marin_dna.backends.distributed import exact_global_qb_beta

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2)
    try:
        # Case 1: [100, 1e-12, 0, -100], k=3 => 0.0
        s1 = (
            torch.tensor([[[100.0], [1e-12]]])
            if rank == 0
            else torch.tensor([[[0.0], [-100.0]]])
        )
        v1 = torch.ones(2, dtype=torch.bool)
        b1 = exact_global_qb_beta(
            s1, v1, num_experts_per_token=3, num_experts=4, group=dist.group.WORLD
        )

        # Case 2: [0, 0, 1e-20, 1e-20, 2e-20, 1], k/E=1/2 => float32(1e-20)
        s2 = (
            torch.tensor([[[0.0], [0.0], [1e-20]]])
            if rank == 0
            else torch.tensor([[[1e-20], [2e-20], [1.0]]])
        )
        v2 = torch.ones(3, dtype=torch.bool)
        b2 = exact_global_qb_beta(
            s2, v2, num_experts_per_token=1, num_experts=2, group=dist.group.WORLD
        )

        # Case 3: Medium k/E=4/256 (127 zeros + one 1e-17 => k_global=2 => 0.0)
        if rank == 0:
            s3 = torch.zeros(1, 64, 1)
        else:
            s3 = torch.cat([torch.zeros(1, 63, 1), torch.tensor([[[1e-17]]])], dim=1)
        v3 = torch.ones(64, dtype=torch.bool)
        b3 = exact_global_qb_beta(
            s3, v3, num_experts_per_token=4, num_experts=256, group=dist.group.WORLD
        )

        # Case 4: Non-finite values must fail closed across all ranks.
        s_bad = (
            torch.tensor([[[float("nan")]]]) if rank == 1 else torch.tensor([[[1.0]]])
        )
        v_bad = torch.ones(1, dtype=torch.bool)
        nonfinite_rejected = False
        try:
            exact_global_qb_beta(
                s_bad,
                v_bad,
                num_experts_per_token=1,
                num_experts=1,
                group=dist.group.WORLD,
            )
        except ValueError:
            nonfinite_rejected = True

        if rank == 0:
            torch.save(
                {
                    "b1": b1,
                    "b2": b2,
                    "b3": b3,
                    "nonfinite_rejected": nonfinite_rejected,
                },
                out_file,
            )
    finally:
        dist.destroy_process_group()


def _ep_cp_ckpt_optim_qb_worker(
    rank: int,
    port: int,
    init_state_dict: dict[str, object],
    input_ids_cpu: object,
    labels_cpu: object,
    out_file: str,
) -> None:
    import torch
    import torch.distributed as dist

    from marin_dna.backends.distributed import ParallelConfig, build_parallel_mesh
    from marin_dna.backends.engine import (
        BiMamba2MoeRuntime,
        apply_fsdp2,
        export_canonical_state_dict,
        sync_ep_cp_expert_grads,
        sync_qb_biases,
    )
    from marin_dna.backends.ops import ReferenceBlockOps
    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
    from marin_dna.training.optimizers import (
        HyperballOptimizerConfig,
        MarinHyperballOptimizer,
        OptimizerKind,
    )

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=4)
    try:
        spec = BiMamba2MoeSpec(
            vocab_size=64,
            hidden_size=64,
            num_hidden_layers=1,
            num_heads=2,
            head_dim=64,
            expand=2,
            d_state=16,
            ngroups=1,
            d_conv=4,
            chunk_size=8,
            num_experts=4,
            num_experts_per_token=2,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
        )
        model = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
        model.load_state_dict(init_state_dict)  # type: ignore[arg-type]
        mesh = build_parallel_mesh(ParallelConfig(dp=2, cp=2, ep=2), device_type="cpu")
        apply_fsdp2(
            model,
            mesh,
            param_dtype=torch.float32,
            reduce_dtype=torch.float32,
            activation_checkpointing=True,
        )
        runtime = BiMamba2MoeRuntime(
            model,
            block_ops=ReferenceBlockOps(),
            parallel_mesh=mesh,
            activation_checkpointing=True,
        )
        opt = MarinHyperballOptimizer(
            model.named_parameters(),
            HyperballOptimizerConfig(kind=OptimizerKind.ADAMH, learning_rate=1e-2),
        )
        dp_rank = mesh.dp_rank
        cp_rank = mesh.cp_rank
        ids = input_ids_cpu[
            dp_rank * 2 : (dp_rank + 1) * 2, cp_rank * 8 : (cp_rank + 1) * 8
        ]  # type: ignore[index]
        lbl = labels_cpu[
            dp_rank * 2 : (dp_rank + 1) * 2, cp_rank * 8 : (cp_rank + 1) * 8
        ]  # type: ignore[index]
        assert not lbl.is_contiguous()
        opt.zero_grad()
        out = runtime(ids, labels=lbl)
        assert out.loss is not None and out.moe_stats is not None
        out.loss.backward()
        sync_ep_cp_expert_grads(model, mesh)
        opt.step()
        sync_qb_biases(model, out.moe_stats, mesh)

        exported = export_canonical_state_dict(model, mesh)
        if rank == 0:
            torch.save({"exported": exported}, out_file)
    finally:
        dist.destroy_process_group()


def test_runtime_matches_reference_model_fwd_and_bwd() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from marin_dna.backends.engine import BiMamba2MoeRuntime
    from marin_dna.backends.ops import ReferenceBlockOps
    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec

    spec = BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=2,
        num_heads=2,
        head_dim=64,
        expand=2,
        d_state=16,
        ngroups=1,
        d_conv=4,
        chunk_size=8,
        num_experts=4,
        num_experts_per_token=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    torch.manual_seed(21)
    model_ref = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
    model_rt = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
    model_rt.load_state_dict(model_ref.state_dict())

    runtime = BiMamba2MoeRuntime(model_rt, block_ops=ReferenceBlockOps())
    input_ids = torch.randint(5, 10, (2, 16))
    labels = torch.randint(5, 10, (2, 16))

    out_ref = model_ref(input_ids=input_ids, labels=labels)
    out_rt = runtime(input_ids=input_ids, labels=labels)
    torch.testing.assert_close(out_ref.logits, out_rt.logits, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_ref.loss, out_rt.loss, atol=1e-6, rtol=1e-6)

    assert out_ref.loss is not None and out_rt.loss is not None
    out_ref.loss.backward()
    out_rt.loss.backward()
    for (name, p_ref), (_, p_rt) in zip(
        model_ref.named_parameters(), model_rt.named_parameters(), strict=True
    ):
        assert p_ref.grad is not None and p_rt.grad is not None, name
        torch.testing.assert_close(p_ref.grad, p_rt.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("activation_checkpointing", [False, True])
def test_mamba2_cp2_matches_cp1_fwd_and_bwd_gradients(
    tmp_path: Path, activation_checkpointing: bool
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch.multiprocessing as mp

    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec

    spec = BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=1,
        num_heads=2,
        head_dim=64,
        expand=2,
        d_state=16,
        ngroups=1,
        d_conv=4,
        chunk_size=8,
        num_experts=4,
        num_experts_per_token=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    torch.manual_seed(31)
    model_ref = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
    init_sd = {k: v.detach().clone() for k, v in model_ref.state_dict().items()}
    input_ids = torch.randint(5, 10, (1, 16))
    labels = torch.randint(5, 10, (1, 16))

    out_ref = model_ref(input_ids=input_ids, labels=labels)
    assert out_ref.loss is not None
    out_ref.loss.backward()

    out_file = str(tmp_path / f"cp_out_{activation_checkpointing}.pt")
    mp.spawn(
        _cp_worker,
        args=(
            2,
            _free_tcp_port(),
            init_sd,
            input_ids,
            labels,
            activation_checkpointing,
            out_file,
        ),
        nprocs=2,
        join=True,
    )
    res = torch.load(out_file, weights_only=True)
    torch.testing.assert_close(
        out_ref.logits[:, :8], res["logits_0"], atol=1e-5, rtol=1e-5
    )
    for name, p_ref in model_ref.named_parameters():
        assert p_ref.grad is not None
        torch.testing.assert_close(p_ref.grad, res["grads"][name], atol=1e-4, rtol=1e-4)


def test_ep2_all_to_all_matches_ep1_gradients_and_state_export(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch.multiprocessing as mp

    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec

    spec = BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=1,
        num_heads=2,
        head_dim=64,
        expand=2,
        d_state=16,
        ngroups=1,
        d_conv=4,
        chunk_size=8,
        num_experts=4,
        num_experts_per_token=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    torch.manual_seed(41)
    model_ref = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
    init_sd = {k: v.detach().clone() for k, v in model_ref.state_dict().items()}
    input_ids = torch.randint(5, 10, (2, 16))
    labels = torch.randint(5, 10, (2, 16))
    # Uneven masked token counts across DP replicas (1 vs 5) test global denominator.
    labels[0, 1:] = -100
    labels[1, 5:] = -100

    out_ref = model_ref(input_ids=input_ids, labels=labels)
    assert out_ref.loss is not None
    out_ref.loss.backward()

    out_file = str(tmp_path / "ep_out.pt")
    mp.spawn(
        _ep_worker,
        args=(2, _free_tcp_port(), init_sd, input_ids, labels, out_file),
        nprocs=2,
        join=True,
    )
    res = torch.load(out_file, weights_only=True)
    torch.testing.assert_close(out_ref.logits, res["logits"], atol=1e-5, rtol=1e-5)
    for name, p_ref in model_ref.named_parameters():
        assert p_ref.grad is not None
        torch.testing.assert_close(p_ref.grad, res["grads"][name], atol=1e-5, rtol=1e-5)
    for key, tensor in init_sd.items():
        torch.testing.assert_close(
            tensor, res["exported_state"][key], atol=0.0, rtol=0.0
        )


def test_ep2_zero_routed_destination_does_not_hang_and_matches_reference(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch.multiprocessing as mp

    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec

    spec = BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=1,
        num_heads=2,
        head_dim=64,
        expand=2,
        d_state=16,
        ngroups=1,
        d_conv=4,
        chunk_size=8,
        num_experts=4,
        num_experts_per_token=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    torch.manual_seed(51)
    model_ref = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
    # Force all tokens on both ranks to route strictly to experts {0, 1} on EP rank 0,
    # leaving EP rank 1 with zero routed tokens (total_recv == 0).
    with torch.no_grad():
        model_ref.model.layers[0].moe.router.weight.zero_()
        model_ref.model.layers[0].moe.router_bias.copy_(
            torch.tensor([100.0, 100.0, -100.0, -100.0])
        )
    init_sd = {k: v.detach().clone() for k, v in model_ref.state_dict().items()}
    input_ids = torch.randint(5, 10, (2, 16))
    labels = torch.randint(5, 10, (2, 16))

    out_ref = model_ref(input_ids=input_ids, labels=labels)
    assert out_ref.loss is not None
    out_ref.loss.backward()

    out_file = str(tmp_path / "ep_zero_out.pt")
    mp.spawn(
        _ep_worker,
        args=(2, _free_tcp_port(), init_sd, input_ids, labels, out_file),
        nprocs=2,
        join=True,
    )
    res = torch.load(out_file, weights_only=True)
    torch.testing.assert_close(out_ref.logits, res["logits"], atol=1e-5, rtol=1e-5)
    for name, p_ref in model_ref.named_parameters():
        assert p_ref.grad is not None
        torch.testing.assert_close(p_ref.grad, res["grads"][name], atol=1e-5, rtol=1e-5)


def test_combined_dp2_cp2_ep2_4rank_fsdp2_matches_reference(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch.multiprocessing as mp

    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec

    spec = BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=1,
        num_heads=2,
        head_dim=64,
        expand=2,
        d_state=16,
        ngroups=1,
        d_conv=4,
        chunk_size=8,
        num_experts=4,
        num_experts_per_token=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    torch.manual_seed(61)
    model_ref = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
    init_sd = {k: v.detach().clone() for k, v in model_ref.state_dict().items()}
    input_ids = torch.randint(5, 10, (2, 16))
    labels = torch.randint(5, 10, (2, 16))
    labels[0, 3:] = -100
    labels[1, :7] = -100

    out_ref = model_ref(input_ids=input_ids, labels=labels)
    assert out_ref.loss is not None
    out_ref.loss.backward()

    out_file = str(tmp_path / "dp_cp_ep_out.pt")
    mp.spawn(
        _dp_cp_ep_4rank_worker,
        args=(_free_tcp_port(), init_sd, input_ids, labels, out_file),
        nprocs=4,
        join=True,
    )
    res = torch.load(out_file, weights_only=True)
    torch.testing.assert_close(
        out_ref.logits[:1, :8], res["logits_00"], atol=1e-5, rtol=1e-5
    )
    for name, p_ref in model_ref.named_parameters():
        assert p_ref.grad is not None
        torch.testing.assert_close(p_ref.grad, res["grads"][name], atol=1e-4, rtol=1e-4)


def test_global_qb_beta_exact_order_statistic_under_disjoint_ranks(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    import torch.multiprocessing as mp

    out_file = str(tmp_path / "qb_out.pt")
    mp.spawn(
        _qb_worker,
        args=(_free_tcp_port(), out_file),
        nprocs=2,
        join=True,
    )
    res = torch.load(out_file, weights_only=True)
    torch.testing.assert_close(res["b1"], torch.tensor([[0.0]]), atol=0.0, rtol=0.0)
    torch.testing.assert_close(
        res["b2"],
        torch.tensor([[float(torch.tensor(1e-20, dtype=torch.float32).item())]]),
        atol=0.0,
        rtol=0.0,
    )
    torch.testing.assert_close(res["b3"], torch.tensor([[0.0]]), atol=0.0, rtol=0.0)
    assert res["nonfinite_rejected"] is True


def test_checkpointed_ep_cp_strided_labels_optimizer_and_qb_step_matches_reference(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch.multiprocessing as mp

    from marin_dna.backends.engine import BiMamba2MoeRuntime, sync_qb_biases
    from marin_dna.backends.ops import ReferenceBlockOps
    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
    from marin_dna.training.optimizers import (
        HyperballOptimizerConfig,
        MarinHyperballOptimizer,
        OptimizerKind,
    )

    spec = BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=1,
        num_heads=2,
        head_dim=64,
        expand=2,
        d_state=16,
        ngroups=1,
        d_conv=4,
        chunk_size=8,
        num_experts=4,
        num_experts_per_token=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    torch.manual_seed(71)
    model_ref = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
    init_sd = {k: v.detach().clone() for k, v in model_ref.state_dict().items()}
    input_ids = torch.randint(5, 10, (4, 16))
    labels = torch.randint(5, 10, (4, 16))
    labels[:, ::5] = -100

    rt_ref = BiMamba2MoeRuntime(model_ref, block_ops=ReferenceBlockOps())
    opt_ref = MarinHyperballOptimizer(
        model_ref.named_parameters(),
        HyperballOptimizerConfig(kind=OptimizerKind.ADAMH, learning_rate=1e-2),
    )
    opt_ref.zero_grad()
    out_ref = rt_ref(input_ids, labels=labels)
    assert out_ref.loss is not None and out_ref.moe_stats is not None
    out_ref.loss.backward()
    opt_ref.step()
    sync_qb_biases(model_ref, out_ref.moe_stats, None)
    sd_ref = model_ref.state_dict()

    out_file = str(tmp_path / "ep_cp_ckpt_optim_qb.pt")
    mp.spawn(
        _ep_cp_ckpt_optim_qb_worker,
        args=(_free_tcp_port(), init_sd, input_ids, labels, out_file),
        nprocs=4,
        join=True,
    )
    sd_dist = torch.load(out_file, weights_only=True)["exported"]
    for key, ref_val in sd_ref.items():
        torch.testing.assert_close(ref_val, sd_dist[key], atol=1e-4, rtol=1e-4)
