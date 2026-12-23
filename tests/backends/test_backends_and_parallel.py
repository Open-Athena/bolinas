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


def _decoupled_cp2_ep4_worker(
    rank: int,
    port: int,
    init_state_dict: dict[str, object],
    input_ids_cpu: object,
    labels_cpu: object,
    opt_kind_str: str,
    ckpt_root: str,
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
    from marin_dna.training.checkpointing import (
        TrainingStateful,
        load_dcp_checkpoint,
        read_latest_checkpoint,
        save_dcp_checkpoint,
    )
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
        mesh = build_parallel_mesh(ParallelConfig(dp=2, cp=2, ep=4), device_type="cpu")

        def build_stack(load_init: bool):
            torch.manual_seed(999)
            m = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
            if load_init:
                m.load_state_dict(init_state_dict)  # type: ignore[arg-type]
            apply_fsdp2(
                m,
                mesh,
                param_dtype=torch.float32,
                reduce_dtype=torch.float32,
                activation_checkpointing=True,
            )
            rt = BiMamba2MoeRuntime(
                m,
                block_ops=ReferenceBlockOps(),
                parallel_mesh=mesh,
                activation_checkpointing=True,
            )
            opt = MarinHyperballOptimizer(
                m.named_parameters(),
                HyperballOptimizerConfig(
                    kind=OptimizerKind(opt_kind_str), learning_rate=1e-2
                ),
                cp_size=2,
                ep_size=4,
            )
            st = TrainingStateful(
                m, opt, parallel_mesh=mesh, global_num_experts=spec.num_experts
            )
            return m, rt, opt, st

        m, rt, opt, st = build_stack(load_init=True)
        dp_rank = mesh.dp_rank
        cp_rank = mesh.cp_rank
        ids = input_ids_cpu[dp_rank : dp_rank + 1, cp_rank * 8 : (cp_rank + 1) * 8]  # type: ignore[index]
        lbl = labels_cpu[dp_rank : dp_rank + 1, cp_rank * 8 : (cp_rank + 1) * 8]  # type: ignore[index]

        opt.zero_grad()
        out = rt(ids, labels=lbl)
        assert out.loss is not None and out.moe_stats is not None
        out.loss.backward()
        sync_ep_cp_expert_grads(m, mesh)
        opt.step()
        sync_qb_biases(m, out.moe_stats, mesh)
        st.step = 1
        save_dcp_checkpoint(st, ckpt_root, git_sha="testsha", rank=rank)

        m_res, _rt_res, _opt_res, st_res = build_stack(load_init=False)
        commit = read_latest_checkpoint(ckpt_root)
        assert commit is not None
        load_dcp_checkpoint(st_res, commit)

        exported = export_canonical_state_dict(m, mesh)
        exported_resumed = export_canonical_state_dict(m_res, mesh)
        if rank == 0:
            torch.save(
                {"exported": exported, "exported_resumed": exported_resumed}, out_file
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("opt_kind", ["adamh", "muonh"])
def test_decoupled_dp2_cp2_ep4_matches_reference_and_dcp_roundtrip(
    tmp_path: Path, opt_kind: str
) -> None:
    """EP > DP (DP=2, CP=2, EP=4) matches single-rank reference across AdamH/MuonH + DCP."""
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
    torch.manual_seed(83)
    model_ref = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
    init_sd = {k: v.detach().clone() for k, v in model_ref.state_dict().items()}
    input_ids = torch.randint(5, 10, (2, 16))
    labels = torch.randint(5, 10, (2, 16))
    labels[0, 3:] = -100
    labels[1, :5] = -100

    rt_ref = BiMamba2MoeRuntime(model_ref, block_ops=ReferenceBlockOps())
    opt_ref = MarinHyperballOptimizer(
        model_ref.named_parameters(),
        HyperballOptimizerConfig(kind=OptimizerKind(opt_kind), learning_rate=1e-2),
    )
    opt_ref.zero_grad()
    out_ref = rt_ref(input_ids, labels=labels)
    assert out_ref.loss is not None and out_ref.moe_stats is not None
    out_ref.loss.backward()
    opt_ref.step()
    sync_qb_biases(model_ref, out_ref.moe_stats, None)
    sd_ref = model_ref.state_dict()

    out_file = str(tmp_path / f"decoupled_cp2_ep4_{opt_kind}.pt")
    ckpt_root = str(tmp_path / f"ckpt_cp2_ep4_{opt_kind}")
    mp.spawn(
        _decoupled_cp2_ep4_worker,
        args=(
            _free_tcp_port(),
            init_sd,
            input_ids,
            labels,
            opt_kind,
            ckpt_root,
            out_file,
        ),
        nprocs=4,
        join=True,
    )
    res = torch.load(out_file, weights_only=True)
    for key, ref_val in sd_ref.items():
        torch.testing.assert_close(ref_val, res["exported"][key], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(
            res["exported"][key], res["exported_resumed"][key], atol=0.0, rtol=0.0
        )


def test_cuda_radix_qb_matches_cpu_exact_including_ties_signed_zero_int_valid_and_nan() -> (
    None
):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton radix QB kernel test")

    from marin_dna.backends.distributed import exact_global_qb_beta

    device = torch.device("cuda")
    torch.manual_seed(123)
    scores = torch.randn(3, 1024, 64, dtype=torch.float32)
    scores[0, :200, 0] = -0.0
    scores[0, 200:400, 0] = 0.0
    scores[1, :50, 1] = -1e-20
    scores[1, 50:100, 1] = 1e-20
    scores[2, :, 2] = 0.25  # exact all-tie column
    # Non-boolean truthy int valid_local must behave identically to valid_local.bool().
    valid_int = torch.zeros(1024, dtype=torch.int32)
    valid_int[::2] = 2
    valid_int[1::6] = 5

    beta_cpu = exact_global_qb_beta(
        scores, valid_int, num_experts_per_token=4, num_experts=64, group=None
    )
    beta_cuda = exact_global_qb_beta(
        scores.to(device),
        valid_int.to(device),
        num_experts_per_token=4,
        num_experts=64,
        group=None,
    ).cpu()
    torch.testing.assert_close(beta_cuda, beta_cpu, atol=0.0, rtol=0.0)

    # All-invalid mask returns exact zeros.
    beta_zero = exact_global_qb_beta(
        scores[:1, :32, :8].to(device),
        torch.zeros(32, dtype=torch.bool, device=device),
        num_experts_per_token=2,
        num_experts=8,
        group=None,
    ).cpu()
    torch.testing.assert_close(beta_zero, torch.zeros(1, 8), atol=0.0, rtol=0.0)

    # Non-finite values on valid tokens fail closed.
    bad_scores = scores[:1, :64, :16].clone().to(device)
    bad_scores[0, 4, 3] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        exact_global_qb_beta(
            bad_scores,
            torch.ones(64, dtype=torch.bool, device=device),
            num_experts_per_token=4,
            num_experts=16,
            group=None,
        )


@pytest.mark.parametrize("d_conv", [3, 4])
@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("use_halo", [False, True])
@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_triton_causal_conv1d_silu_and_swiglu_match_reference_fwd_and_bwd(
    d_conv: int, use_bias: bool, use_halo: bool, dtype_name: str
) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton causal_conv1d_silu and SwiGLU tests")

    from marin_dna.backends._triton_conv1d import (
        triton_causal_conv1d_silu,
        triton_swiglu,
    )
    from marin_dna.backends.ops import _causal_conv1d_impl

    device = torch.device("cuda")
    dtype = torch.float32 if dtype_name == "float32" else torch.bfloat16
    tol = 1e-4 if dtype == torch.float32 else 2e-2
    grad_w_tol = 1e-3 if dtype == torch.float32 else 5e-2

    torch.manual_seed(77)
    # Non-power-of-2 sequence and channel dimensions exercise boundary masks.
    batch, seq_len, channels = 2, 137, 195
    x_in = torch.randn(batch, seq_len, channels, device=device, dtype=dtype)
    w_in = torch.randn(channels, 1, d_conv, device=device, dtype=dtype) * 0.5
    b_in = torch.randn(channels, device=device, dtype=dtype) * 0.5 if use_bias else None
    h_in = (
        torch.randn(batch, d_conv - 1, channels, device=device, dtype=dtype)
        if use_halo
        else None
    )

    # Compare against exact FP32 mathematical oracle on identical input values so BF16
    # Triton FP32-internal accumulation is not penalized against BF16 conv1d truncation.
    x_ref = x_in.float().detach().requires_grad_(True)
    w_ref = w_in.float().detach().requires_grad_(True)
    b_ref = b_in.float().detach().requires_grad_(True) if b_in is not None else None
    h_ref = h_in.float().detach().requires_grad_(True) if h_in is not None else None

    x_tri = x_in.detach().clone().requires_grad_(True)
    w_tri = w_in.detach().clone().requires_grad_(True)
    b_tri = b_in.detach().clone().requires_grad_(True) if b_in is not None else None
    h_tri = h_in.detach().clone().requires_grad_(True) if h_in is not None else None
    dout = torch.randn(batch, seq_len, channels, device=device, dtype=dtype)

    y_ref = _causal_conv1d_impl(x_ref, w_ref, b_ref, d_conv, h_ref)
    y_tri = triton_causal_conv1d_silu(x_tri, w_tri, b_tri, d_conv=d_conv, halo=h_tri)
    torch.testing.assert_close(y_tri.float(), y_ref, atol=tol, rtol=tol)

    y_ref.backward(dout.float())
    y_tri.backward(dout)
    assert x_tri.grad is not None and x_ref.grad is not None
    assert w_tri.grad is not None and w_ref.grad is not None
    torch.testing.assert_close(x_tri.grad.float(), x_ref.grad, atol=tol, rtol=tol)
    torch.testing.assert_close(
        w_tri.grad.float(), w_ref.grad, atol=grad_w_tol, rtol=grad_w_tol
    )
    if b_ref is not None and b_tri is not None:
        assert b_tri.grad is not None and b_ref.grad is not None
        torch.testing.assert_close(
            b_tri.grad.float(), b_ref.grad, atol=grad_w_tol, rtol=grad_w_tol
        )
    if h_ref is not None and h_tri is not None:
        assert h_tri.grad is not None and h_ref.grad is not None
        torch.testing.assert_close(h_tri.grad.float(), h_ref.grad, atol=tol, rtol=tol)

    if d_conv == 4 and not use_bias and not use_halo:
        g_r = torch.randn(137, 195, device=device, dtype=dtype, requires_grad=True)
        u_r = torch.randn(137, 195, device=device, dtype=dtype, requires_grad=True)
        g_t = g_r.detach().clone().requires_grad_(True)
        u_t = u_r.detach().clone().requires_grad_(True)
        do_s = torch.randn(137, 195, device=device, dtype=dtype)
        y_sr = torch.nn.functional.silu(g_r) * u_r
        y_st = triton_swiglu(g_t, u_t)
        torch.testing.assert_close(y_st, y_sr, atol=tol, rtol=tol)
        y_sr.backward(do_s)
        y_st.backward(do_s)
        assert g_t.grad is not None and g_r.grad is not None
        assert u_t.grad is not None and u_r.grad is not None
        torch.testing.assert_close(g_t.grad, g_r.grad, atol=tol, rtol=tol)
        torch.testing.assert_close(u_t.grad, u_r.grad, atol=tol, rtol=tol)


def test_triton_moe_grouped_mm_and_unpermute_cover_topk_empty_and_none_weights() -> (
    None
):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton MoE grouped_mm and unpermute tests")

    from marin_dna.backends._triton_moe import (
        triton_ep_block_permute,
        triton_moe_weighted_unpermute,
    )
    from marin_dna.backends.ops import _routed_moe_grouped_mm, _routed_moe_reference

    device = torch.device("cuda")
    num_experts, hidden_size, inter_size = 8, 128, 64

    # 1. Empty token batch (num_tokens == 0) returns exact empty zero tensor.
    empty_x = torch.empty((0, hidden_size), device=device, dtype=torch.bfloat16)
    empty_sel = torch.empty((0, 2), device=device, dtype=torch.int64)
    empty_w = torch.empty((0, 2), device=device, dtype=torch.bfloat16)
    w_scale = hidden_size**-0.5
    g_p = (
        torch.randn(
            num_experts, inter_size, hidden_size, device=device, dtype=torch.bfloat16
        )
        * w_scale
    )
    u_p = (
        torch.randn(
            num_experts, inter_size, hidden_size, device=device, dtype=torch.bfloat16
        )
        * w_scale
    )
    d_p = (
        torch.randn(
            num_experts, hidden_size, inter_size, device=device, dtype=torch.bfloat16
        )
        * w_scale
    )
    empty_out = _routed_moe_grouped_mm(
        empty_x, empty_sel, empty_w, g_p, u_p, d_p, num_local_experts=num_experts
    )
    assert empty_out.shape == (0, hidden_size)

    # 2. top_k == 1, top_k == 2 with combine_weights=None (must sum all top_k experts!), and top_k == 4.
    for top_k, use_weights in ((1, False), (2, False), (4, True)):
        torch.manual_seed(200 + top_k)
        num_tokens = 64
        x_ref = torch.randn(
            num_tokens,
            hidden_size,
            device=device,
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        sel = torch.randint(0, num_experts, (num_tokens, top_k), device=device)
        w_ref = (
            torch.rand(
                num_tokens,
                top_k,
                device=device,
                dtype=torch.bfloat16,
                requires_grad=True,
            )
            if use_weights
            else None
        )
        x_opt = x_ref.detach().clone().requires_grad_(True)
        w_opt = (
            w_ref.detach().clone().requires_grad_(True) if w_ref is not None else None
        )
        g_r = g_p.detach().clone().requires_grad_(True)
        u_r = u_p.detach().clone().requires_grad_(True)
        d_r = d_p.detach().clone().requires_grad_(True)
        g_o = g_p.detach().clone().requires_grad_(True)
        u_o = u_p.detach().clone().requires_grad_(True)
        d_o = d_p.detach().clone().requires_grad_(True)
        dout = torch.randn(num_tokens, hidden_size, device=device, dtype=torch.bfloat16)

        y_ref = _routed_moe_reference(
            x_ref, sel, w_ref, g_r, u_r, d_r, num_local_experts=num_experts
        )
        y_opt = _routed_moe_grouped_mm(
            x_opt, sel, w_opt, g_o, u_o, d_o, num_local_experts=num_experts
        )
        torch.testing.assert_close(y_opt, y_ref, atol=5e-2, rtol=5e-2)
        y_ref.backward(dout)
        y_opt.backward(dout)
        assert x_opt.grad is not None and x_ref.grad is not None
        torch.testing.assert_close(x_opt.grad, x_ref.grad, atol=5e-2, rtol=5e-2)

    # 3. Direct triton_moe_weighted_unpermute + triton_ep_block_permute round-trip parity.
    torch.manual_seed(305)
    n_tok, tk, d_h = 128, 4, 256
    perm = torch.randperm(n_tok * tk, device=device)
    src_r = torch.randn(
        n_tok * tk, d_h, device=device, dtype=torch.bfloat16, requires_grad=True
    )
    wt_r = torch.randn(
        n_tok, tk, device=device, dtype=torch.bfloat16, requires_grad=True
    )
    src_t = src_r.detach().clone().requires_grad_(True)
    wt_t = wt_r.detach().clone().requires_grad_(True)
    do = torch.randn(n_tok, d_h, device=device, dtype=torch.bfloat16)

    sorted_toks = torch.div(perm, tk, rounding_mode="floor")
    out_r = torch.zeros(n_tok, d_h, device=device, dtype=torch.float32)
    out_r.index_add_(
        0, sorted_toks, src_r.float() * wt_r.float().reshape(-1)[perm].unsqueeze(-1)
    )
    out_r_bf16 = out_r.to(torch.bfloat16)
    out_t = triton_moe_weighted_unpermute(src_t, perm, wt_t)
    torch.testing.assert_close(out_t, out_r_bf16, atol=2e-2, rtol=2e-2)
    out_r_bf16.backward(do)
    out_t.backward(do)
    assert src_t.grad is not None and src_r.grad is not None
    assert wt_t.grad is not None and wt_r.grad is not None
    torch.testing.assert_close(src_t.grad, src_r.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(wt_t.grad, wt_r.grad, atol=5e-2, rtol=2e-2)

    ec = torch.randint(0, 16, (4, 8), dtype=torch.int32, device=device)
    total_ep = int(ec.sum().item())
    c_flat = ec.reshape(-1)
    s_offs = torch.cumsum(c_flat, dim=0, dtype=torch.int32) - c_flat
    c_tr = ec.t().contiguous().reshape(-1)
    d_offs = (
        (torch.cumsum(c_tr, dim=0, dtype=torch.int32) - c_tr)
        .view(8, 4)
        .t()
        .contiguous()
        .reshape(-1)
    )
    ep_x = torch.randn(
        total_ep, 128, device=device, dtype=torch.bfloat16, requires_grad=True
    )
    ep_max = int(ec.max().item())
    ep_back = triton_ep_block_permute(
        triton_ep_block_permute(ep_x, c_flat, s_offs, d_offs, ep_max),
        c_flat,
        d_offs,
        s_offs,
        ep_max,
    )
    torch.testing.assert_close(ep_back, ep_x, atol=0.0, rtol=0.0)
    do_ep = torch.randn_like(ep_x)
    ep_back.backward(do_ep)
    assert ep_x.grad is not None
    torch.testing.assert_close(ep_x.grad, do_ep, atol=0.0, rtol=0.0)


def _cp_involution_and_validation_worker(
    rank: int,
    world_size: int,
    port: int,
    x_global: object,
    grad_global: object,
    valid_lengths: list[int],
    out_file: str,
) -> None:
    import torch
    import torch.distributed as dist

    from marin_dna.backends.distributed import (
        ParallelConfig,
        build_cp_valid_prefix_plan,
        build_parallel_mesh,
    )

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        mesh = build_parallel_mesh(
            ParallelConfig(dp=1, cp=world_size, ep=1), device_type="cpu"
        )
        x_full: torch.Tensor = x_global  # type: ignore[assignment]
        g_full: torch.Tensor = grad_global  # type: ignore[assignment]
        batch_size, global_seq, _hidden = x_full.shape
        local_seq = global_seq // world_size
        s0 = rank * local_seq
        s1 = s0 + local_seq

        # 1. All-ones returns None (zero-comm unpadded fast path).
        all_ones = torch.ones((batch_size, local_seq), dtype=torch.bool)
        assert build_cp_valid_prefix_plan(all_ones, cp_mesh=mesh.cp_mesh) is None

        # 2. Mixed valid lengths: exact involution forward & bitwise round-trip fwd+bwd.
        mask_full = torch.zeros((batch_size, global_seq), dtype=torch.bool)
        for b, n_b in enumerate(valid_lengths):
            mask_full[b, :n_b] = True
        local_mask = mask_full[:, s0:s1].contiguous()
        plan = build_cp_valid_prefix_plan(local_mask, cp_mesh=mesh.cp_mesh)
        assert plan is not None

        x_local = x_full[:, s0:s1].clone().requires_grad_(True)
        y_local = plan.apply(x_local)
        rt_local = plan.apply(y_local)
        assert torch.equal(rt_local.detach(), x_local.detach())
        g_local = g_full[:, s0:s1].clone()
        rt_local.backward(g_local)
        assert x_local.grad is not None
        assert torch.equal(x_local.grad, g_local)

        y_gathered = [torch.empty_like(y_local.detach()) for _ in range(world_size)]
        dist.all_gather(y_gathered, y_local.detach().contiguous(), group=mesh.cp_group)
        y_all = torch.cat(y_gathered, dim=1)

        # 3. Fail-fast mask validation across CP ranks (cross-rank boundary, intra-rank, non-binary).
        # 3a. Cross-rank boundary left-padding: rank 0 all zeros, rank >= 1 all ones.
        cross_bad = torch.full((1, local_seq), rank > 0, dtype=torch.bool)
        raised_cross = False
        try:
            build_cp_valid_prefix_plan(cross_bad, cp_mesh=mesh.cp_mesh)
        except ValueError as exc:
            raised_cross = "contiguous right-padding" in str(exc)
        assert raised_cross

        # 3b. Intra-rank non-contiguous mask on the last rank only.
        intra_bad = torch.ones((1, local_seq), dtype=torch.bool)
        if rank == world_size - 1:
            intra_bad[0, 1] = False
        raised_intra = False
        try:
            build_cp_valid_prefix_plan(intra_bad, cp_mesh=mesh.cp_mesh)
        except ValueError as exc:
            raised_intra = "contiguous right-padding" in str(exc)
        assert raised_intra

        # 3c. Non-binary value on one rank only must raise on ALL ranks without hanging.
        val_bad = torch.ones((1, local_seq), dtype=torch.long)
        if rank == world_size - 1:
            val_bad[0, 0] = 2
        raised_val = False
        try:
            build_cp_valid_prefix_plan(val_bad, cp_mesh=mesh.cp_mesh)
        except ValueError as exc:
            raised_val = "boolean or 0/1" in str(exc)
        assert raised_val

        if rank == 0:
            torch.save({"y_all": y_all}, out_file)
    finally:
        dist.destroy_process_group()


def test_cp_valid_prefix_involution_roundtrip_and_mask_validation(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    import torch.multiprocessing as mp

    for cp_size in (2, 3):
        local_seq = 8
        global_seq = cp_size * local_seq
        valid_lengths = [
            0,
            1,
            local_seq - 1,
            local_seq,
            local_seq + 1,
            global_seq - 2,
            global_seq,
        ]
        torch.manual_seed(50 + cp_size)
        x_full = torch.randn(len(valid_lengths), global_seq, 10)
        g_full = torch.randn_like(x_full)
        out_file = tmp_path / f"cp_inv_{cp_size}.pt"

        mp.spawn(
            _cp_involution_and_validation_worker,
            args=(
                cp_size,
                _free_tcp_port(),
                x_full,
                g_full,
                valid_lengths,
                str(out_file),
            ),
            nprocs=cp_size,
            join=True,
        )
        res = torch.load(out_file, weights_only=False)
        expected = x_full.clone()
        for b, n_b in enumerate(valid_lengths):
            if n_b > 0:
                expected[b, :n_b] = torch.flip(x_full[b, :n_b], dims=(0,))
        assert torch.equal(res["y_all"], expected)


def _cp_padded_model_worker(
    rank: int,
    world_size: int,
    port: int,
    init_state_dict: dict[str, object],
    input_ids_cpu: object,
    attention_mask_cpu: object | None,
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

    torch.use_deterministic_algorithms(True)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        spec = BiMamba2MoeSpec(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=2,
            num_heads=2,
            head_dim=32,
            expand=2,
            d_state=8,
            ngroups=1,
            d_conv=4,
            chunk_size=4,
            num_experts=4,
            num_experts_per_token=2,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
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
        ids: torch.Tensor = input_ids_cpu  # type: ignore[assignment]
        lbl: torch.Tensor = labels_cpu  # type: ignore[assignment]
        local_seq = ids.shape[1] // world_size
        s0 = rank * local_seq
        s1 = s0 + local_seq
        local_mask = (
            attention_mask_cpu[:, s0:s1]  # type: ignore[index]
            if attention_mask_cpu is not None
            else None
        )
        out = runtime(ids[:, s0:s1], attention_mask=local_mask, labels=lbl[:, s0:s1])
        assert out.loss is not None
        (out.loss / float(world_size)).backward()

        grads: dict[str, torch.Tensor] = {}
        for name, p in model.named_parameters():
            clean_name = name.replace("._checkpoint_wrapped_module.", ".")
            assert p.grad is not None
            g = p.grad.detach().clone()
            dist.all_reduce(g, op=dist.ReduceOp.SUM, group=mesh.cp_group)
            grads[clean_name] = g

        logits_gathered = [
            torch.empty_like(out.logits.detach()) for _ in range(world_size)
        ]
        dist.all_gather(
            logits_gathered, out.logits.detach().contiguous(), group=mesh.cp_group
        )
        local_loss_sum = runtime.last_local_loss_sum
        local_weight_sum = runtime.last_local_weight_sum
        assert local_loss_sum is not None and local_weight_sum is not None
        loss_pair = torch.stack([local_loss_sum, local_weight_sum])
        dist.all_reduce(loss_pair, op=dist.ReduceOp.SUM, group=mesh.cp_group)
        global_loss = loss_pair[0] / loss_pair[1].clamp(min=1e-9)

        if rank == 0:
            torch.save(
                {
                    "logits": torch.cat(logits_gathered, dim=1),
                    "loss": global_loss,
                    "grads": grads,
                },
                out_file,
            )
    finally:
        dist.destroy_process_group()


def test_cp_padded_parity_unpadded_fast_path_and_right_pad_isolation(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch.multiprocessing as mp
    import torch.nn.functional as F

    from marin_dna.backends.engine import BiMamba2MoeRuntime
    from marin_dna.backends.ops import ReferenceBlockOps
    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
    from marin_dna.models.bimamba_moe.tokenization import MLM_IGNORE_INDEX, PAD_TOKEN_ID

    spec = BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_heads=2,
        head_dim=32,
        expand=2,
        d_state=8,
        ngroups=1,
        d_conv=4,
        chunk_size=4,
        num_experts=4,
        num_experts_per_token=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    torch.manual_seed(77)
    ref_model = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
    with torch.no_grad():
        for layer in ref_model.model.layers:
            assert layer.mamba_fwd.conv1d.bias is not None
            assert layer.mamba_rev.conv1d.bias is not None
            layer.mamba_fwd.conv1d.bias.normal_(mean=0.0, std=0.25)
            layer.mamba_rev.conv1d.bias.normal_(mean=0.0, std=0.25)
    init_state = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}

    # 1. Cross-CP parity (cp=1 vs cp in {2, 3, 4}, plus AC at cp in {2, 3}) on mixed-length padded batch.
    # P=48 is divisible by chunk_size * cp for cp in {1, 2, 3, 4} (local_seq in {48, 24, 16, 12}).
    seq_len = 48
    valid_lengths = [0, 7, 16, 29, seq_len]
    ids = torch.full((len(valid_lengths), seq_len), PAD_TOKEN_ID, dtype=torch.long)
    mask = torch.zeros((len(valid_lengths), seq_len), dtype=torch.bool)
    labels = torch.full(
        (len(valid_lengths), seq_len), MLM_IGNORE_INDEX, dtype=torch.long
    )
    for b, n_b in enumerate(valid_lengths):
        if n_b > 0:
            ids[b, :n_b] = torch.randint(5, 10, (n_b,), dtype=torch.long)
            mask[b, :n_b] = True
            labels[b, :n_b:2] = ids[b, :n_b:2]

    ref_rt = BiMamba2MoeRuntime(ref_model, block_ops=ReferenceBlockOps())
    ref_out = ref_rt(ids, attention_mask=mask, labels=labels)
    assert ref_out.loss is not None
    ref_out.loss.backward()
    ref_logits = ref_out.logits.detach().clone()
    ref_loss = ref_out.loss.detach().clone()
    ref_grads = {
        n: p.grad.detach().clone()
        for n, p in ref_model.named_parameters()
        if p.grad is not None
    }

    for cp_size, use_ac in ((2, False), (3, False), (4, False), (2, True), (3, True)):
        out_file = tmp_path / f"cp{cp_size}_ac{int(use_ac)}.pt"
        mp.spawn(
            _cp_padded_model_worker,
            args=(
                cp_size,
                _free_tcp_port(),
                init_state,
                ids,
                mask,
                labels,
                use_ac,
                str(out_file),
            ),
            nprocs=cp_size,
            join=True,
        )
        res = torch.load(out_file, weights_only=False)
        for b, n_b in enumerate(valid_lengths):
            if n_b > 0:
                torch.testing.assert_close(
                    res["logits"][b, :n_b], ref_logits[b, :n_b], atol=1e-5, rtol=1e-5
                )
        torch.testing.assert_close(res["loss"], ref_loss, atol=1e-5, rtol=1e-5)
        for name, g_ref in ref_grads.items():
            torch.testing.assert_close(
                res["grads"][name],
                g_ref,
                atol=1e-5,
                rtol=1e-5,
                msg=f"CP={cp_size} AC={use_ac} grad mismatch on {name}",
            )

    # 2. Unpadded fast path at cp=2: attention_mask=None vs all-ones is bitwise identical.
    full_ids = torch.randint(5, 10, (2, 24), dtype=torch.long)
    full_lbl = torch.full_like(full_ids, MLM_IGNORE_INDEX)
    full_lbl[:, ::3] = full_ids[:, ::3]
    out_none = tmp_path / "cp2_unpadded_none.pt"
    out_ones = tmp_path / "cp2_unpadded_ones.pt"
    mp.spawn(
        _cp_padded_model_worker,
        args=(
            2,
            _free_tcp_port(),
            init_state,
            full_ids,
            None,
            full_lbl,
            False,
            str(out_none),
        ),
        nprocs=2,
        join=True,
    )
    mp.spawn(
        _cp_padded_model_worker,
        args=(
            2,
            _free_tcp_port(),
            init_state,
            full_ids,
            torch.ones_like(full_ids, dtype=torch.bool),
            full_lbl,
            False,
            str(out_ones),
        ),
        nprocs=2,
        join=True,
    )
    res_none = torch.load(out_none, weights_only=False)
    res_ones = torch.load(out_ones, weights_only=False)
    assert torch.equal(res_ones["logits"], res_none["logits"])
    assert torch.equal(res_ones["loss"], res_none["loss"])
    for name, g_ref in res_none["grads"].items():
        assert torch.equal(res_ones["grads"][name], g_ref), f"cp=2 unpadded {name}"

    # 3. Fixed-shape right-pad isolation at cp=2: changing pad IDs and other samples' lengths
    # leaves sample 0's valid logits, per-token losses, and gradients bitwise identical.
    n0 = 15
    ids_iso_a = torch.full((3, 24), PAD_TOKEN_ID, dtype=torch.long)
    ids_iso_a[0, :n0] = torch.randint(5, 10, (n0,), dtype=torch.long)
    ids_iso_a[1, :18] = torch.randint(5, 10, (18,), dtype=torch.long)
    mask_iso_a = torch.zeros((3, 24), dtype=torch.bool)
    mask_iso_a[0, :n0] = True
    mask_iso_a[1, :18] = True

    ids_iso_b = ids_iso_a.clone()
    ids_iso_b[0, n0:] = torch.randint(5, 10, (24 - n0,), dtype=torch.long)
    ids_iso_b[1, :] = torch.randint(5, 10, (24,), dtype=torch.long)
    ids_iso_b[2, :] = torch.randint(5, 10, (24,), dtype=torch.long)
    mask_iso_b = torch.zeros((3, 24), dtype=torch.bool)
    mask_iso_b[0, :n0] = True
    mask_iso_b[1, :5] = True
    mask_iso_b[2, :] = True

    lbl_iso = torch.full((3, 24), MLM_IGNORE_INDEX, dtype=torch.long)
    lbl_iso[0, :n0] = ids_iso_a[0, :n0]

    out_iso_a = tmp_path / "cp2_iso_a.pt"
    out_iso_b = tmp_path / "cp2_iso_b.pt"
    mp.spawn(
        _cp_padded_model_worker,
        args=(
            2,
            _free_tcp_port(),
            init_state,
            ids_iso_a,
            mask_iso_a,
            lbl_iso,
            False,
            str(out_iso_a),
        ),
        nprocs=2,
        join=True,
    )
    mp.spawn(
        _cp_padded_model_worker,
        args=(
            2,
            _free_tcp_port(),
            init_state,
            ids_iso_b,
            mask_iso_b,
            lbl_iso,
            False,
            str(out_iso_b),
        ),
        nprocs=2,
        join=True,
    )
    res_a = torch.load(out_iso_a, weights_only=False)
    res_b = torch.load(out_iso_b, weights_only=False)
    assert torch.equal(res_a["logits"][0, :n0], res_b["logits"][0, :n0])
    ce_a = F.cross_entropy(
        res_a["logits"][0, :n0].float(), lbl_iso[0, :n0], reduction="none"
    )
    ce_b = F.cross_entropy(
        res_b["logits"][0, :n0].float(), lbl_iso[0, :n0], reduction="none"
    )
    assert torch.equal(ce_a, ce_b)
    assert torch.equal(res_a["loss"], res_b["loss"])
    for name, g_a in res_a["grads"].items():
        assert torch.equal(res_b["grads"][name], g_a), f"cp=2 isolation {name}"
