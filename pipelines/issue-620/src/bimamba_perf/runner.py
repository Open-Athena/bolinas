"""Iris H100 profiler, benchmark runner, and verification gates for issue #620."""

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from marin_dna.backends.distributed import (
    ParallelConfig,
    exact_global_qb_beta,
)
from marin_dna.backends.engine import BackendExecutionHooks
from marin_dna.backends.ops import (
    BackendConfig,
    ConvBackendKind,
    MoeBackendKind,
    ReferenceBlockOps,
    SsdBackendKind,
    TritonGroupedBlockOps,
)
from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
from marin_dna.models.bimamba_moe.flops import (
    H100_BF16_PEAK_FLOPS_PER_SEC,
    compute_flops,
)
from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
from marin_dna.models.bimamba_moe.spec import (
    BiMamba2MoeSpec,
    default_moe_intermediate_size,
    default_num_layers,
    medium_bimamba_moe_spec,
)
from marin_dna.training.checkpoint_config import CheckpointConfig
from marin_dna.training.checkpointing import read_latest_checkpoint
from marin_dna.training.data import (
    DeterministicParquetSampler,
    PrefetchingParquetLoader,
    load_dataset_manifest,
)
from marin_dna.training.optimizers import (
    HyperballOptimizerConfig,
    OptimizerKind,
)
from marin_dna.training.telemetry import verify_wandb_online_history
from marin_dna.training.trainer import (
    TrainRunConfig,
    batch_sample_fingerprint,
    batch_slice_fingerprint,
    run_training,
)
from torch.utils.flop_counter import FlopCounterMode, conv_flop_count, get_shape
from transformers import AutoModelForMaskedLM

from bimamba_perf.submit import (
    _ensure_python_include_path,
    compute_lock_sha256,
    compute_staged_source_sha256,
)

DEFAULT_DATA_PREFIX = "s3://marin-us-east-02a/MarinDNA/data/opengenome2/phase1-300b-v1"

# Fail-closed BF16 parity thresholds matching #612 (ReferenceBlockOps vs TritonGroupedBlockOps).
MAX_LOGITS_ABS_DIFF = 0.1
MAX_LOGITS_MEAN_ABS_DIFF = 0.015
MAX_LOSS_ABS_DIFF = 0.02
MAX_GRAD_ABS_DIFF = 0.1
MIN_GRAD_COSINE_SIM = 0.999

_REQUIRED_FINITE_METRIC_KEYS = (
    "train/loss",
    "train/bpb",
    "train/masked_acc",
    "train/masked_fraction",
    "throughput/duration",
    "throughput/tokens_per_second",
    "throughput/tokens_per_second_per_gpu",
    "throughput/mfu",
    "optim/lr",
    "optim/grad_norm",
    "moe/max_load_ratio",
    "moe/max_load_ratio_worst_layer",
    "moe/bias_std",
    "system/peak_mem_gb",
)


def small_bimamba_moe_spec() -> BiMamba2MoeSpec:
    """Return Small (d=512, L=6) Bi-Mamba-2 MoE specification (36M active / 0.63B total)."""
    d = 512
    return BiMamba2MoeSpec(
        hidden_size=d,
        num_hidden_layers=default_num_layers(d),
        num_heads=(d * 2) // 64,
        head_dim=64,
        moe_intermediate_size=default_moe_intermediate_size(d),
        shared_expert_intermediate_size=d,
    )


def resolve_model_spec(scale: str) -> BiMamba2MoeSpec:
    if scale == "medium":
        return medium_bimamba_moe_spec()
    if scale == "small":
        return small_bimamba_moe_spec()
    raise ValueError(f"Unsupported model scale {scale!r}; expected 'small' or 'medium'")


def _resolve_wandb_api_key() -> str:
    """Resolve WANDB_API_KEY strictly from mounted OpenBao/Rigging secrets."""
    from rigging.secrets import require_secret

    return require_secret("WANDB_API_KEY")


def _git_sha() -> str:
    if os.environ.get("MARIN_GIT_SHA"):
        return os.environ["MARIN_GIT_SHA"]
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def verify_staged_lock_and_sources() -> dict[str, str]:
    """Verify staged uv.lock and source tree digests against expected Iris launch vars."""
    repo_root = Path(__file__).resolve().parents[4]
    lock_path = repo_root / "pipelines" / "issue-620" / "uv.lock"
    actual_lock = compute_lock_sha256(lock_path)
    actual_source = compute_staged_source_sha256(repo_root)

    require_digest = os.environ.get("MARIN_REQUIRE_STAGED_DIGEST", "") == "1"
    expected_lock = os.environ.get("MARIN_EXPECTED_LOCK_SHA256", "").strip()
    expected_source = os.environ.get("MARIN_EXPECTED_SOURCE_SHA256", "").strip()

    if require_digest and (not expected_lock or not expected_source):
        raise RuntimeError(
            "MARIN_REQUIRE_STAGED_DIGEST=1 requires MARIN_EXPECTED_LOCK_SHA256 and MARIN_EXPECTED_SOURCE_SHA256"
        )
    if expected_lock and actual_lock != expected_lock:
        raise RuntimeError(f"Staged uv.lock digest mismatch: {actual_lock} != {expected_lock}")
    if expected_source and actual_source != expected_source:
        raise RuntimeError(f"Staged source digest mismatch: {actual_source} != {expected_source}")
    return {
        "git_sha": _git_sha(),
        "staged_lock_sha256": actual_lock,
        "staged_source_sha256": actual_source,
    }


def _fixed_conv_backward_flop(
    grad_out_shape: list[int],
    x_shape: list[int],
    w_shape: list[int],
    _bias: object,
    _stride: object,
    _padding: object,
    _dilation: object,
    transposed: bool,
    _output_padding: object,
    groups: int,
    output_mask: list[bool],
    out_shape: list[object],
    **_kwargs: object,
) -> int:
    def transpose_nc(shape: list[int]) -> list[int]:
        return [shape[1], shape[0]] + list(shape[2:])

    flop_count = 0
    if output_mask[0]:
        grad_input_shape = get_shape(out_shape[0])
        flop_count += conv_flop_count(grad_out_shape, w_shape, grad_input_shape, not transposed)
    if output_mask[1]:
        grad_weight_shape = get_shape(out_shape[1])
        if transposed:
            gw_flops = conv_flop_count(
                transpose_nc(grad_out_shape),
                transpose_nc(x_shape),
                transpose_nc(grad_weight_shape),
            )
        else:
            gw_flops = conv_flop_count(
                transpose_nc(x_shape),
                transpose_nc(grad_out_shape),
                transpose_nc(grad_weight_shape),
            )
        flop_count += gw_flops // groups
    return flop_count


def _verify_medium_hf_roundtrip_and_flops(
    device: torch.device,
    *,
    real_input_ids: torch.Tensor,
    real_labels: torch.Tensor,
) -> dict[str, Any]:
    """Verify exact Medium HF reload and FlopCounterMode 1.000x/3.000x over >=2 chunks."""
    spec = medium_bimamba_moe_spec()
    flops = compute_flops(spec)
    seq_fc = 2 * spec.chunk_size
    if real_input_ids.shape[1] < seq_fc:
        raise ValueError(
            f"Real input sequence length {real_input_ids.shape[1]} < 2 * chunk_size ({seq_fc})"
        )
    ids_2c = real_input_ids[:1, :seq_fc]
    lbl_2c = real_labels[:1, :seq_fc]

    cfg = BiMamba2MoeConfig.from_spec(spec)
    torch.manual_seed(11)
    model = BiMamba2MoeForMaskedLM(cfg).to(dtype=torch.bfloat16)
    model.eval()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.moe.router_bias = layer.moe.router_bias.float()
        model.model.layers[0].moe.update_qb_bias(torch.linspace(-0.5, 0.5, spec.num_experts))

    with tempfile.TemporaryDirectory(prefix="medium_hf_") as tmp_dir:
        save_dir = Path(tmp_dir) / "hf_medium"
        model.save_pretrained(save_dir)
        cfg_json = json.loads((save_dir / "config.json").read_text(encoding="utf-8"))
        forbidden = {
            "device",
            "backend",
            "kernel",
            "use_triton",
            "dp",
            "cp",
            "ep",
            "fsdp",
            "compile",
        }
        if not forbidden.isdisjoint(cfg_json.keys()):
            raise RuntimeError(
                f"config.json contains forbidden runtime keys: {set(cfg_json) & forbidden}"
            )
        reloaded = AutoModelForMaskedLM.from_pretrained(save_dir, dtype="auto")
        reloaded.eval()
        if type(reloaded) is not BiMamba2MoeForMaskedLM:
            raise RuntimeError(f"Unexpected AutoModel class: {type(reloaded)}")

        sd_orig = model.state_dict()
        sd_rel = reloaded.state_dict()
        if set(sd_orig.keys()) != set(sd_rel.keys()):
            raise RuntimeError("Medium HF state_dict keys differ on reload")
        for k in sd_orig:
            torch.testing.assert_close(sd_orig[k], sd_rel[k], atol=0.0, rtol=0.0)

        ids_cpu = ids_2c.cpu()
        lbl_cpu = lbl_2c.cpu()
        with torch.no_grad():
            o1 = model(input_ids=ids_cpu, labels=lbl_cpu)
            o2 = reloaded(input_ids=ids_cpu, labels=lbl_cpu)
        torch.testing.assert_close(o1.logits, o2.logits, atol=0.0, rtol=0.0)
        torch.testing.assert_close(o1.loss, o2.loss, atol=0.0, rtol=0.0)

    del model, reloaded
    model_fc = BiMamba2MoeForMaskedLM(cfg).to(device=device, dtype=torch.bfloat16)
    model_fc.eval()

    with FlopCounterMode(display=False) as fc_fwd:
        out_fc = model_fc(input_ids=ids_2c, labels=lbl_2c)
        assert out_fc.loss is not None
    measured_fwd = int(fc_fwd.get_total_flops())
    expected_fwd = seq_fc * flops.fwd_flops_per_token
    if measured_fwd != expected_fwd:
        raise RuntimeError(f"Medium FlopCounterMode fwd mismatch: {measured_fwd} != {expected_fwd}")

    model_fc.zero_grad(set_to_none=True)
    custom_map = {torch.ops.aten.convolution_backward: _fixed_conv_backward_flop}
    with FlopCounterMode(display=False, custom_mapping=custom_map) as fc_train:
        out_fc2 = model_fc(input_ids=ids_2c, labels=lbl_2c)
        assert out_fc2.loss is not None
        out_fc2.loss.backward()
    measured_train = int(fc_train.get_total_flops())
    expected_train = seq_fc * flops.train_flops_per_token
    if measured_train != expected_train:
        raise RuntimeError(
            f"Medium FlopCounterMode train mismatch: {measured_train} != {expected_train}"
        )
    del model_fc
    torch.cuda.empty_cache()

    return {
        "hf_roundtrip_exact": True,
        "flop_counter_seq_len": seq_fc,
        "flop_counter_chunks": 2,
        "medium_total_params": flops.census.total_params,
        "medium_active_params": flops.census.active_params,
        "medium_flops_fwd_measured": measured_fwd,
        "medium_flops_fwd_expected": expected_fwd,
        "medium_flops_train_measured": measured_train,
        "medium_flops_train_expected": expected_train,
        "fwd_ratio": measured_fwd / expected_fwd,
        "train_ratio": measured_train / expected_fwd,
    }


class _RecordingRoutingHooks(BackendExecutionHooks):
    def __init__(self, block_ops: ReferenceBlockOps | TritonGroupedBlockOps) -> None:
        super().__init__(block_ops)
        self.recorded_experts: list[tuple[int, torch.Tensor]] = []

    def select_experts(self, layer_idx: int, selected_experts: torch.Tensor) -> torch.Tensor:
        self.recorded_experts.append((layer_idx, selected_experts.detach().cpu()))
        return selected_experts


class _ReplayRoutingHooks(BackendExecutionHooks):
    def __init__(
        self,
        block_ops: TritonGroupedBlockOps,
        recorded_experts: list[tuple[int, torch.Tensor]],
    ) -> None:
        super().__init__(block_ops)
        self._recorded = recorded_experts
        self._idx = 0

    def select_experts(self, layer_idx: int, selected_experts: torch.Tensor) -> torch.Tensor:
        expected_layer, sel_cpu = self._recorded[self._idx]
        if expected_layer != layer_idx:
            raise RuntimeError(f"Replay layer mismatch: expected {expected_layer}, got {layer_idx}")
        self._idx += 1
        return sel_cpu.to(selected_experts.device)


def compute_route_agreement(
    ref_recorded: list[tuple[int, torch.Tensor]],
    free_recorded: list[tuple[int, torch.Tensor]],
) -> dict[str, Any]:
    """Compute exact per-assignment top-k route agreement with explicit denominator."""
    if len(ref_recorded) != len(free_recorded):
        raise ValueError(f"Layer count mismatch: {len(ref_recorded)} != {len(free_recorded)}")
    matched = 0
    total = 0
    per_layer_rates: list[float] = []
    for (l_ref, t_ref), (l_free, t_free) in zip(ref_recorded, free_recorded, strict=True):
        assert l_ref == l_free
        t_ref_exp = t_ref.unsqueeze(-1)
        t_free_exp = t_free.unsqueeze(-2)
        set_match = int((t_ref_exp == t_free_exp).any(dim=-1).sum().item())
        layer_total = int(t_ref.numel())
        matched += set_match
        total += layer_total
        per_layer_rates.append(float(set_match) / float(max(1, layer_total)))
    return {
        "matched_route_assignments": matched,
        "total_route_assignments": total,
        "route_agreement_rate": float(matched) / float(max(1, total)),
        "per_layer_route_agreement_rate": per_layer_rates,
    }


def _compare_fwd_bwd_against_reference(
    *,
    ref_logits_cpu: torch.Tensor,
    ref_loss_val: float,
    ref_grads_cpu: dict[str, torch.Tensor],
    model_opt: BiMamba2MoeForMaskedLM,
    out_opt: Any,
) -> dict[str, Any]:
    if not torch.isfinite(out_opt.logits).all() or not torch.isfinite(out_opt.loss):
        raise RuntimeError("Non-finite logits/loss detected in optimized forward pass")

    logits_diff = (ref_logits_cpu - out_opt.logits.detach().float().cpu()).abs()
    logits_max_diff = float(logits_diff.max().item())
    logits_mean_diff = float(logits_diff.mean().item())
    loss_diff = abs(ref_loss_val - float(out_opt.loss.detach().float().item()))

    out_opt.loss.backward()

    max_grad_diff = 0.0
    worst_grad_name = ""
    dot_sum = 0.0
    ref_sq_sum = 0.0
    opt_sq_sum = 0.0
    for name, p_opt in model_opt.named_parameters():
        if p_opt.grad is None:
            raise RuntimeError(f"Missing optimized gradient on parameter {name}")
        gr = ref_grads_cpu[name]
        go = p_opt.grad.detach().float().cpu()
        if not torch.isfinite(go).all():
            raise RuntimeError(f"Non-finite optimized gradient detected on {name}")
        g_diff = float((gr - go).abs().max().item())
        if g_diff > max_grad_diff:
            max_grad_diff = g_diff
            worst_grad_name = name
        dot_sum += float((gr * go).sum().item())
        ref_sq_sum += float(gr.square().sum().item())
        opt_sq_sum += float(go.square().sum().item())

    grad_cosine = dot_sum / max(1e-12, (ref_sq_sum * opt_sq_sum) ** 0.5)
    return {
        "logits_max_abs_diff": logits_max_diff,
        "logits_mean_abs_diff": logits_mean_diff,
        "loss_abs_diff": loss_diff,
        "grad_max_abs_diff": max_grad_diff,
        "grad_cosine_similarity": grad_cosine,
        "worst_grad_param": worst_grad_name,
    }


def _run_gate_parity(
    out_path: Path,
    *,
    data_prefix: str,
    use_autocast: bool,
    run_pytest: bool,
    provenance: dict[str, str],
) -> dict[str, Any]:
    """Run full Medium real-input BF16 parity (direct BF16 AND FP32+autocast BF16) + FlopCounterMode."""
    if not torch.cuda.is_available():
        raise RuntimeError("gate_parity requires CUDA H100 GPU")
    device = torch.device("cuda")

    spec = medium_bimamba_moe_spec()
    manifest = load_dataset_manifest(
        data_prefix, require_phase1_strata=True, require_pinned_export=True
    )
    sampler = DeterministicParquetSampler(
        manifest.shards,
        seed=42,
        seq_len=8192,
        steps_per_shard=1,
        validate_schema=True,
    )
    try:
        batch = sampler.sample_batch(0, range(1))
        touched_shards = sorted(sampler.touched_shards)
        touched_strata = sorted(sampler.touched_strata)
    finally:
        sampler.close()
    input_ids = torch.as_tensor(batch.input_ids, dtype=torch.long, device=device)
    labels = torch.as_tensor(batch.labels, dtype=torch.long, device=device)

    torch.manual_seed(42)
    cfg = BiMamba2MoeConfig.from_spec(spec)
    model_dtype = torch.float32 if use_autocast else torch.bfloat16
    model_ref = BiMamba2MoeForMaskedLM(cfg).to(device=device, dtype=model_dtype)
    init_sd_cpu = {k: v.detach().cpu() for k, v in model_ref.state_dict().items()}

    rec_hooks = _RecordingRoutingHooks(ReferenceBlockOps())
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_autocast):
        out_ref = model_ref(
            input_ids=input_ids, labels=labels, return_dict=True, exec_hooks=rec_hooks
        )
    assert out_ref.loss is not None
    if not torch.isfinite(out_ref.logits).all() or not torch.isfinite(out_ref.loss):
        raise RuntimeError("Non-finite logits/loss detected in reference forward pass")
    ref_logits_cpu = out_ref.logits.detach().float().cpu()
    ref_loss_val = float(out_ref.loss.detach().float().item())
    out_ref.loss.backward()
    ref_grads_cpu: dict[str, torch.Tensor] = {}
    for name, p_ref in model_ref.named_parameters():
        if p_ref.grad is None:
            raise RuntimeError(f"Missing reference gradient on parameter {name}")
        gr = p_ref.grad.detach().float()
        if not torch.isfinite(gr).all():
            raise RuntimeError(f"Non-finite reference gradient detected on {name}")
        ref_grads_cpu[name] = gr.cpu()
    del out_ref, model_ref
    torch.cuda.empty_cache()

    opt_ops = TritonGroupedBlockOps(
        BackendConfig(
            ssd=SsdBackendKind.TRITON,
            moe=MoeBackendKind.GROUPED_MM,
            conv=ConvBackendKind.TRITON,
        )
    )
    model_opt = BiMamba2MoeForMaskedLM(cfg).to(device=device, dtype=model_dtype)
    model_opt.load_state_dict({k: v.to(device) for k, v in init_sd_cpu.items()})

    replay_hooks = _ReplayRoutingHooks(opt_ops, rec_hooks.recorded_experts)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_autocast):
        out_opt_matched = model_opt(
            input_ids=input_ids, labels=labels, return_dict=True, exec_hooks=replay_hooks
        )
    if opt_ops.grouped_mm_calls <= 0:
        raise RuntimeError("Expected stock F.grouped_mm to execute in BF16 CUDA forward")
    matched_metrics = _compare_fwd_bwd_against_reference(
        ref_logits_cpu=ref_logits_cpu,
        ref_loss_val=ref_loss_val,
        ref_grads_cpu=ref_grads_cpu,
        model_opt=model_opt,
        out_opt=out_opt_matched,
    )
    del out_opt_matched

    if (
        matched_metrics["logits_max_abs_diff"] > MAX_LOGITS_ABS_DIFF
        or matched_metrics["logits_mean_abs_diff"] > MAX_LOGITS_MEAN_ABS_DIFF
    ):
        raise RuntimeError(f"Matched-routing logits parity exceeded tolerance: {matched_metrics}")
    if matched_metrics["loss_abs_diff"] > MAX_LOSS_ABS_DIFF:
        raise RuntimeError(f"Matched-routing loss parity exceeded tolerance: {matched_metrics}")
    if (
        matched_metrics["grad_max_abs_diff"] > MAX_GRAD_ABS_DIFF
        or matched_metrics["grad_cosine_similarity"] < MIN_GRAD_COSINE_SIM
    ):
        raise RuntimeError(f"Matched-routing gradient parity failed: {matched_metrics}")

    model_opt.zero_grad(set_to_none=True)
    free_hooks = _RecordingRoutingHooks(opt_ops)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_autocast):
        out_opt_free = model_opt(
            input_ids=input_ids, labels=labels, return_dict=True, exec_hooks=free_hooks
        )
    free_metrics = _compare_fwd_bwd_against_reference(
        ref_logits_cpu=ref_logits_cpu,
        ref_loss_val=ref_loss_val,
        ref_grads_cpu=ref_grads_cpu,
        model_opt=model_opt,
        out_opt=out_opt_free,
    )
    free_metrics.update(
        compute_route_agreement(rec_hooks.recorded_experts, free_hooks.recorded_experts)
    )
    del out_opt_free
    if free_metrics["loss_abs_diff"] > 0.05 or free_metrics["grad_cosine_similarity"] < 0.98:
        raise RuntimeError(f"Free-routing Medium BF16 divergence exceeded bound: {free_metrics}")

    del model_opt, ref_grads_cpu, ref_logits_cpu, init_sd_cpu
    torch.cuda.empty_cache()

    medium_evidence = _verify_medium_hf_roundtrip_and_flops(
        device, real_input_ids=input_ids, real_labels=labels
    )

    # Verify CUDA 4-pass Triton radix QB selection matches CPU reference bit-for-bit.
    torch.manual_seed(123)
    qb_scores_cpu = torch.randn(4, 2048, 256, dtype=torch.float32)
    qb_scores_cpu[0, :100, 0] = -0.0
    qb_scores_cpu[0, 100:200, 0] = 0.0
    qb_scores_cpu[1, :50, 1] = -1e-20
    qb_scores_cpu[1, 50:100, 1] = 1e-20
    qb_valid_cpu = torch.ones(2048, dtype=torch.bool)
    qb_valid_cpu[::11] = False
    beta_cpu = exact_global_qb_beta(
        qb_scores_cpu, qb_valid_cpu, num_experts_per_token=4, num_experts=256, group=None
    )
    beta_cuda = exact_global_qb_beta(
        qb_scores_cpu.to(device),
        qb_valid_cpu.to(device),
        num_experts_per_token=4,
        num_experts=256,
        group=None,
    ).cpu()
    torch.testing.assert_close(beta_cuda, beta_cpu, atol=0.0, rtol=0.0)
    # Verify CUDA radix QB rejects non-finite margins fail-closed.
    qb_nan = qb_scores_cpu[:1, :64, :16].clone().to(device)
    qb_nan[0, 5, 3] = float("nan")
    try:
        exact_global_qb_beta(
            qb_nan,
            torch.ones(64, dtype=torch.bool, device=device),
            num_experts_per_token=4,
            num_experts=16,
            group=None,
        )
    except ValueError:
        pass
    else:
        raise RuntimeError("CUDA radix QB failed to reject NaN margin")

    # Verify fused Triton causal_conv1d_silu (with and without halo), triton_swiglu,
    # triton_moe_weighted_unpermute, and triton_ep_block_permute parity.
    from marin_dna.backends._triton_conv1d import triton_causal_conv1d_silu, triton_swiglu
    from marin_dna.backends._triton_moe import (
        triton_ep_block_permute,
        triton_moe_weighted_unpermute,
    )
    from marin_dna.backends.ops import _causal_conv1d_impl
    from marin_dna.training.optimizers import MarinHyperballOptimizer

    for use_halo in (False, True):
        torch.manual_seed(77)
        x_ref = torch.randn(2, 256, 512, device=device, dtype=torch.float32, requires_grad=True)
        w_ref = torch.randn(512, 1, 4, device=device, dtype=torch.float32, requires_grad=True)
        b_ref = torch.randn(512, device=device, dtype=torch.float32, requires_grad=True)
        h_ref = (
            torch.randn(2, 3, 512, device=device, dtype=torch.float32, requires_grad=True)
            if use_halo
            else None
        )
        x_tri = x_ref.detach().clone().requires_grad_(True)
        w_tri = w_ref.detach().clone().requires_grad_(True)
        b_tri = b_ref.detach().clone().requires_grad_(True)
        h_tri = h_ref.detach().clone().requires_grad_(True) if h_ref is not None else None
        dout = torch.randn(2, 256, 512, device=device, dtype=torch.float32)

        y_ref = _causal_conv1d_impl(x_ref, w_ref, b_ref, 4, h_ref)
        y_tri = triton_causal_conv1d_silu(x_tri, w_tri, b_tri, d_conv=4, halo=h_tri)
        torch.testing.assert_close(y_tri, y_ref, atol=1e-4, rtol=1e-4)
        y_ref.backward(dout)
        y_tri.backward(dout)
        torch.testing.assert_close(x_tri.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(w_tri.grad, w_ref.grad, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(b_tri.grad, b_ref.grad, atol=1e-3, rtol=1e-3)
        if h_ref is not None and h_tri is not None:
            torch.testing.assert_close(h_tri.grad, h_ref.grad, atol=1e-4, rtol=1e-4)

    g_r = torch.randn(1024, 512, device=device, dtype=torch.float32, requires_grad=True)
    u_r = torch.randn(1024, 512, device=device, dtype=torch.float32, requires_grad=True)
    g_t = g_r.detach().clone().requires_grad_(True)
    u_t = u_r.detach().clone().requires_grad_(True)
    do_s = torch.randn(1024, 512, device=device, dtype=torch.float32)
    (torch.nn.functional.silu(g_r) * u_r).backward(do_s)
    triton_swiglu(g_t, u_t).backward(do_s)
    torch.testing.assert_close(g_t.grad, g_r.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(u_t.grad, u_r.grad, atol=1e-4, rtol=1e-4)

    # Verify triton_moe_weighted_unpermute fwd + bwd against FP32 reference.
    torch.manual_seed(105)
    n_tok, top_k, d_hid = 256, 4, 1024
    perm_idx = torch.randperm(n_tok * top_k, device=device)
    src_r = torch.randn(
        n_tok * top_k, d_hid, device=device, dtype=torch.bfloat16, requires_grad=True
    )
    w_r = torch.randn(n_tok, top_k, device=device, dtype=torch.bfloat16, requires_grad=True)
    src_t = src_r.detach().clone().requires_grad_(True)
    w_t = w_r.detach().clone().requires_grad_(True)
    do_m = torch.randn(n_tok, d_hid, device=device, dtype=torch.bfloat16)

    sorted_toks = torch.div(perm_idx, top_k, rounding_mode="floor")
    out_r = torch.zeros(n_tok, d_hid, device=device, dtype=torch.float32)
    out_r.index_add_(
        0, sorted_toks, src_r.float() * w_r.float().reshape(-1)[perm_idx].unsqueeze(-1)
    )
    out_r_bf16 = out_r.to(torch.bfloat16)
    out_t = triton_moe_weighted_unpermute(src_t, perm_idx, w_t)
    torch.testing.assert_close(out_t, out_r_bf16, atol=2e-2, rtol=2e-2)
    out_r_bf16.backward(do_m)
    out_t.backward(do_m)
    torch.testing.assert_close(src_t.grad, src_r.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(w_t.grad, w_r.grad, atol=5e-2, rtol=2e-2)

    # Verify triton_ep_block_permute round-trip fwd + bwd.
    ec = torch.randint(0, 20, (4, 8), dtype=torch.int32, device=device)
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
    ep_x = torch.randn(total_ep, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    ep_max = int(ec.max().item())
    ep_mid = triton_ep_block_permute(ep_x, c_flat, s_offs, d_offs, ep_max)
    ep_back = triton_ep_block_permute(ep_mid, c_flat, d_offs, s_offs, ep_max)
    torch.testing.assert_close(ep_back, ep_x, atol=0.0, rtol=0.0)
    do_ep = torch.randn_like(ep_x)
    ep_back.backward(do_ep)
    torch.testing.assert_close(ep_x.grad, do_ep, atol=0.0, rtol=0.0)

    # Verify fused Triton AdamH & MuonH match pure-PyTorch path on 1D/2D/3D params + StepNormStats.
    for opt_kind in (OptimizerKind.ADAMH, OptimizerKind.MUONH):
        torch.manual_seed(91)
        m_tri = torch.nn.Module()
        m_tri.embed_tokens = torch.nn.Parameter(torch.randn(32, 64, device=device))
        m_tri.norm = torch.nn.Parameter(torch.ones(64, device=device))
        m_tri.proj = torch.nn.Parameter(torch.randn(128, 64, device=device))
        m_tri.experts = torch.nn.Parameter(torch.randn(8, 64, 128, device=device))
        m_tri.lm_head = torch.nn.Parameter(torch.randn(64, 64, device=device))

        m_ref_opt = torch.nn.Module()
        for k_name, p_val in m_tri.named_parameters():
            setattr(m_ref_opt, k_name, torch.nn.Parameter(p_val.detach().clone()))

        cfg_opt = HyperballOptimizerConfig(kind=opt_kind, learning_rate=1e-2, adam_lr=5e-3)
        o_tri = MarinHyperballOptimizer(m_tri.named_parameters(), cfg_opt)
        o_ref = MarinHyperballOptimizer(m_ref_opt.named_parameters(), cfg_opt)
        o_ref._can_use_triton_cuda = lambda: False  # type: ignore[method-assign]

        for _step_i in range(3):
            for k_name, p_t in m_tri.named_parameters():
                g_val = torch.randn_like(p_t)
                p_t.grad = g_val.clone()
                getattr(m_ref_opt, k_name).grad = g_val.clone()
            o_tri.step()
            o_ref.step()

        tol = 1e-3 if opt_kind == OptimizerKind.MUONH else 5e-5
        for k_name, p_t in m_tri.named_parameters():
            torch.testing.assert_close(p_t, getattr(m_ref_opt, k_name), atol=tol, rtol=tol)
        if abs(o_tri.last_step_norms.weight_norm - o_ref.last_step_norms.weight_norm) > 1e-3:
            raise RuntimeError(f"Triton {opt_kind} weight_norm mismatch")
        if abs(o_tri.last_step_norms.update_norm - o_ref.last_step_norms.update_norm) > 1e-3:
            raise RuntimeError(f"Triton {opt_kind} update_norm mismatch")

    # Verify PrefetchingParquetLoader matches DeterministicParquetSampler bitwise on Phase 1 data.
    det_sampler = DeterministicParquetSampler(
        manifest.shards, seed=42, seq_len=8192, steps_per_shard=1, validate_schema=True
    )
    pre_loader = PrefetchingParquetLoader(
        manifest.shards,
        start_step=0,
        end_step=4,
        sample_indices=range(2),
        seed=42,
        seq_len=8192,
        steps_per_shard=1,
        validate_schema=True,
        num_workers=2,
        prefetch_steps=4,
    )
    try:
        for s in range(4):
            b_det = det_sampler.sample_batch(s, range(2))
            b_pre = pre_loader.next_batch(s)
            for idx in range(2):
                fp_det = batch_sample_fingerprint(
                    input_ids_row=b_det.input_ids[idx],
                    labels_row=b_det.labels[idx],
                    is_lowercase_row=b_det.is_lowercase[idx],
                    is_rc=bool(b_det.is_rc[idx]),
                )
                fp_pre = batch_sample_fingerprint(
                    input_ids_row=b_pre.input_ids[idx],
                    labels_row=b_pre.labels[idx],
                    is_lowercase_row=b_pre.is_lowercase[idx],
                    is_rc=bool(b_pre.is_rc[idx]),
                )
                if fp_det != fp_pre:
                    raise RuntimeError(
                        f"Prefetch replay mismatch at step={s}, sample={idx}: {fp_det} != {fp_pre}"
                    )
        if sorted(det_sampler.touched_shards) != sorted(pre_loader.touched_shards):
            raise RuntimeError("Prefetch touched_shards mismatch")
    finally:
        det_sampler.close()
        pre_loader.close()

    receipt: dict[str, Any] = {
        "gate": "parity_roundtrip_flops",
        "use_autocast": use_autocast,
        "eligible_for_acceptance": True,
        **provenance,
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "grouped_mm_calls": opt_ops.grouped_mm_calls,
        "cuda_radix_qb_bit_exact": True,
        "cuda_radix_qb_rejects_nonfinite": True,
        "prefetch_phase1_bit_exact": True,
        "data_prefix": data_prefix,
        "manifest_sha256": manifest.manifest_sha256,
        "manifest_canonical_sha256": manifest.manifest_canonical_sha256,
        "inventory_sha256": manifest.inventory_sha256,
        "total_parquet_bytes": manifest.total_parquet_bytes,
        "weighting_method": manifest.weighting_method,
        "eligible_shards": len(manifest.shards),
        "eligible_strata": list(manifest.eligible_strata),
        "touched_shards": touched_shards,
        "touched_strata": touched_strata,
        **matched_metrics,
        "matched_routing": matched_metrics,
        "free_routing": free_metrics,
        "medium_evidence": medium_evidence,
    }

    if run_pytest:
        repo_root = Path(__file__).resolve().parents[4]
        pytest_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "--noconftest",
                str(repo_root / "tests" / "models" / "test_bimamba_moe.py"),
                str(repo_root / "tests" / "backends" / "test_backends_and_parallel.py"),
                str(repo_root / "tests" / "training" / "test_training_runtime.py"),
                "-v",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        receipt["pytest_returncode"] = pytest_proc.returncode
        receipt["pytest_stdout_tail"] = pytest_proc.stdout.splitlines()[-30:]
        receipt["pytest_stderr_tail"] = pytest_proc.stderr.splitlines()[-15:]
        if pytest_proc.returncode != 0:
            raise RuntimeError(f"GPU pytest failed:\n{pytest_proc.stdout}\n{pytest_proc.stderr}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def _init_dist_if_needed() -> tuple[int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _summarize_steady_state(
    metrics_path: Path,
    *,
    warmup_steps: int,
    expected_measure_steps: int,
    global_batch_tokens: int,
    world_size: int,
    flops_per_token: int,
) -> dict[str, Any]:
    rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    steady = [r for r in rows if int(r["step"]) >= warmup_steps]
    expected_steps = list(range(warmup_steps, warmup_steps + expected_measure_steps))
    actual_steps = [int(r["step"]) for r in steady]
    if actual_steps != expected_steps:
        raise ValueError(
            f"Expected exact contiguous post-warmup steps {expected_steps[0]}..{expected_steps[-1]} "
            f"(count={expected_measure_steps}), got {len(actual_steps)} steps"
        )

    prev_tokens = -1
    prev_flops = -1.0
    for row in steady:
        for key in _REQUIRED_FINITE_METRIC_KEYS:
            val = float(row[key])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite metric {key}={val!r} at step {row['step']}")
        dur = float(row["throughput/duration"])
        tps_global = float(row["throughput/tokens_per_second"])
        tps_gpu = float(row["throughput/tokens_per_second_per_gpu"])
        mfu = float(row["throughput/mfu"])
        tot_tok = int(row["throughput/total_tokens"])
        tot_flops = float(row["throughput/total_flops"])

        expected_tps_global = float(global_batch_tokens) / max(dur, 1e-9)
        expected_tps_gpu = expected_tps_global / float(max(1, world_size))
        expected_mfu = (flops_per_token * expected_tps_gpu / H100_BF16_PEAK_FLOPS_PER_SEC) * 100.0
        if not math.isclose(tps_global, expected_tps_global, rel_tol=1e-4, abs_tol=1e-4):
            raise ValueError(f"throughput/tokens_per_second mismatch at step {row['step']}")
        if not math.isclose(tps_gpu, expected_tps_gpu, rel_tol=1e-4, abs_tol=1e-4):
            raise ValueError(f"throughput/tokens_per_second_per_gpu mismatch at step {row['step']}")
        if not math.isclose(mfu, expected_mfu, rel_tol=1e-4, abs_tol=1e-5):
            raise ValueError(f"throughput/mfu mismatch at step {row['step']}")
        if tot_tok <= prev_tokens or tot_flops <= prev_flops:
            raise ValueError(f"Non-monotonic cumulative totals at step {row['step']}")
        expected_tot_flops = float(tot_tok) * float(flops_per_token)
        if not math.isclose(tot_flops, expected_tot_flops, rel_tol=1e-6):
            raise ValueError(f"throughput/total_flops mismatch at step {row['step']}")
        prev_tokens = tot_tok
        prev_flops = tot_flops

    durations = [float(r["throughput/duration"]) for r in steady]
    tps_gpu_vals = [float(r["throughput/tokens_per_second_per_gpu"]) for r in steady]
    mfus = [float(r["throughput/mfu"]) for r in steady]
    mem = [float(r["system/peak_mem_gb"]) for r in steady]
    mean_dur = sum(durations) / len(durations)
    mean_tps_gpu = sum(tps_gpu_vals) / len(tps_gpu_vals)
    mean_mfu = sum(mfus) / len(mfus)
    return {
        "warmup_steps": warmup_steps,
        "measured_steps": len(steady),
        "first_measured_step": actual_steps[0],
        "last_measured_step": actual_steps[-1],
        "mean_step_duration_sec": mean_dur,
        "mean_tokens_per_sec_per_gpu": mean_tps_gpu,
        "mean_mfu_percent": mean_mfu,
        "recomputed_mfu_from_mean_tps": (
            flops_per_token * mean_tps_gpu / H100_BF16_PEAK_FLOPS_PER_SEC
        )
        * 100.0,
        "peak_mem_gb": max(mem),
        "final_loss": float(steady[-1]["train/loss"]),
        "final_bpb": float(steady[-1]["train/bpb"]),
        "total_tokens": int(steady[-1]["throughput/total_tokens"]),
        "total_flops": float(steady[-1]["throughput/total_flops"]),
    }


def _publish_receipt_files(
    *,
    receipt_path: Path,
    extra_files: list[Path],
    s3_receipt_dir: str | None,
) -> None:
    files = [receipt_path, *[p for p in extra_files if p.is_file()]]
    iris_out = os.environ.get("IRIS_OUTPUT_DIR")
    if iris_out:
        out_dir = Path(iris_out)
        out_dir.mkdir(parents=True, exist_ok=True)
        for src in files:
            (out_dir / src.name).write_bytes(src.read_bytes())
    if s3_receipt_dir:
        from rigging.filesystem.storage_path import StoragePath

        prefix = s3_receipt_dir.rstrip("/")
        for src in files:
            StoragePath(f"{prefix}/{src.name}").write_text(src.read_text(encoding="utf-8"))


def _run_profile_mode(
    args: argparse.Namespace,
    *,
    rank: int,
    world_size: int,
    provenance: dict[str, str],
) -> None:
    """Measure exact per-phase step breakdown through the production run_training loop."""
    spec = resolve_model_spec(args.model_scale)
    flops = compute_flops(spec)
    use_cuda = torch.cuda.is_available()
    total_steps = args.warmup_steps + args.measure_steps
    metrics_path = Path(args.metrics_path)
    if rank == 0 and metrics_path.exists():
        metrics_path.unlink()
    if dist.is_initialized():
        dist.barrier()

    prof_cfg = TrainRunConfig(
        model_spec=spec,
        data_prefix=args.data_prefix,
        metrics_path=metrics_path,
        parallel=ParallelConfig(dp=args.dp, cp=args.cp, ep=args.ep),
        backend=BackendConfig(
            ssd=SsdBackendKind.TRITON,
            moe=MoeBackendKind.GROUPED_MM,
            conv=ConvBackendKind.TRITON,
            activation_checkpointing=args.activation_checkpointing,
        ),
        optimizer=HyperballOptimizerConfig(
            kind=OptimizerKind(args.optimizer),
            learning_rate=args.lr,
            adam_lr=args.adam_lr,
        ),
        checkpoint=CheckpointConfig(),
        seq_len=args.seq_len,
        global_batch_size=args.global_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        total_steps=total_steps,
        steps_per_shard=args.steps_per_shard,
        prefetch_workers=args.prefetch_workers,
        prefetch_steps=args.prefetch_steps,
        bf16=True,
        collect_step_profile=True,
        validate_dataset_schema=True,
        require_pinned_export=True,
        git_sha=provenance["git_sha"],
        gpu_type=torch.cuda.get_device_name(0) if use_cuda else "cpu",
    )

    torch_prof_summary = ""
    result = run_training(prof_cfg)

    if args.torch_profile:
        # Run a tiny 3-step operator trace with torch.profiler on rank 0 (all ranks participate).
        trace_metrics = metrics_path.parent / f"{metrics_path.stem}_trace.jsonl"
        if rank == 0 and trace_metrics.exists():
            trace_metrics.unlink()
        trace_cfg = TrainRunConfig(
            model_spec=spec,
            data_prefix=args.data_prefix,
            metrics_path=trace_metrics,
            parallel=ParallelConfig(dp=args.dp, cp=args.cp, ep=args.ep),
            backend=BackendConfig(
                ssd=SsdBackendKind.TRITON,
                moe=MoeBackendKind.GROUPED_MM,
                conv=ConvBackendKind.TRITON,
                activation_checkpointing=args.activation_checkpointing,
            ),
            optimizer=HyperballOptimizerConfig(
                kind=OptimizerKind(args.optimizer),
                learning_rate=args.lr,
                adam_lr=args.adam_lr,
            ),
            checkpoint=CheckpointConfig(),
            seq_len=args.seq_len,
            global_batch_size=args.global_batch_size,
            grad_accum_steps=args.grad_accum_steps,
            total_steps=3,
            steps_per_shard=args.steps_per_shard,
            prefetch_workers=args.prefetch_workers,
            prefetch_steps=args.prefetch_steps,
            bf16=True,
            collect_step_profile=False,
            validate_dataset_schema=True,
            require_pinned_export=True,
            git_sha=provenance["git_sha"],
            gpu_type=torch.cuda.get_device_name(0) if use_cuda else "cpu",
        )
        if rank == 0:
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=False,
                profile_memory=False,
            ) as p_ctx:
                run_training(trace_cfg)
            torch_prof_summary = p_ctx.key_averages().table(
                sort_by="self_cuda_time_total", row_limit=30
            )
        else:
            run_training(trace_cfg)

    phase_names = (
        "data_io_h2d_ms",
        "forward_ms",
        "backward_ms",
        "grad_clip_optim_ms",
        "qb_bias_sync_ms",
        "telemetry_sync_ms",
        "total_bucketed_ms",
    )
    if rank == 0:
        step_timings = [
            row for row in result["step_profile"] if int(row["step"]) >= args.warmup_steps
        ]
        avg = {k: sum(r[k] for r in step_timings) / len(step_timings) for k in phase_names}
        peak_mem_gb = max(r["peak_mem_gb"] for r in step_timings)
        mean_sec = avg["total_bucketed_ms"] / 1e3
        global_batch_tokens = args.global_batch_size * args.seq_len
        tps_gpu = (global_batch_tokens / mean_sec) / float(max(1, world_size))
        mfu = flops.mfu_percent(tps_gpu)
        receipt = {
            "mode": "profile",
            "model_scale": args.model_scale,
            **provenance,
            "parallel": {"dp": args.dp, "cp": args.cp, "ep": args.ep},
            "seq_len": args.seq_len,
            "global_batch_size": args.global_batch_size,
            "grad_accum_steps": args.grad_accum_steps,
            "activation_checkpointing": bool(args.activation_checkpointing),
            "optimizer": args.optimizer,
            "world_size": world_size,
            "gpu_type": torch.cuda.get_device_name(0) if use_cuda else "cpu",
            "grouped_mm_calls": result["grouped_mm_calls"],
            "warmup_steps": args.warmup_steps,
            "measured_steps": len(step_timings),
            "phase_means_ms": avg,
            "peak_mem_gb": peak_mem_gb,
            "mean_tokens_per_sec_per_gpu": tps_gpu,
            "mean_mfu_percent": mfu,
            "flops_per_token": flops.train_flops_per_token,
            "final_loss": result["last_metrics"]["train/loss"] if result["last_metrics"] else None,
            "step_timings": step_timings,
            "torch_profiler_top_cuda": torch_prof_summary,
        }
        receipt_path = Path(args.receipt_path)
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        _publish_receipt_files(
            receipt_path=receipt_path,
            extra_files=[],
            s3_receipt_dir=args.s3_receipt_dir,
        )
        print(json.dumps({k: v for k, v in receipt.items() if k != "step_timings"}, indent=2))


def _run_profile_suite_8h100(
    args: argparse.Namespace,
    *,
    rank: int,
    world_size: int,
    provenance: dict[str, str],
) -> None:
    """Run all 8xH100 Medium phase profiles back-to-back in one gang allocation."""
    if world_size != 8:
        raise ValueError(f"profile_suite requires world_size=8, got {world_size}")
    configs = [
        ("ep1_adamh", 8, 1, 1, 8192, 16, 1, False, "adamh", True),
        ("ep8_adamh", 8, 1, 8, 8192, 16, 1, False, "adamh", True),
        ("ep8_muonh", 8, 1, 8, 8192, 16, 1, False, "muonh", True),
        ("cp4_ep8_adamh_noac", 2, 4, 8, 65536, 2, 1, False, "adamh", False),
        ("cp4_ep8_adamh_ac", 2, 4, 8, 65536, 2, 1, True, "adamh", False),
        ("ep8_adamh_32k_ga1", 8, 1, 8, 8192, 32, 1, False, "adamh", False),
        ("ep8_adamh_64k_ga2", 8, 1, 8, 8192, 64, 2, False, "adamh", False),
    ]
    out_dir = Path(args.receipt_path).parent
    summary_all: dict[str, Any] = {"provenance": provenance, "configs": {}}
    for (
        tag,
        dp,
        cp,
        ep,
        seq_len,
        gbs,
        ga,
        ac,
        opt,
        do_tprof,
    ) in configs:
        sub_args = argparse.Namespace(**vars(args))
        sub_args.model_scale = "medium"
        sub_args.dp = dp
        sub_args.cp = cp
        sub_args.ep = ep
        sub_args.seq_len = seq_len
        sub_args.global_batch_size = gbs
        sub_args.grad_accum_steps = ga
        sub_args.activation_checkpointing = ac
        sub_args.optimizer = opt
        sub_args.torch_profile = bool(do_tprof and args.torch_profile)
        sub_args.metrics_path = str(out_dir / f"metrics_{tag}.jsonl")
        sub_args.receipt_path = str(out_dir / f"profile_{tag}.json")
        if rank == 0:
            print(f"\n===== PROFILE SUITE: {tag} =====", flush=True)
        _run_profile_mode(sub_args, rank=rank, world_size=world_size, provenance=provenance)
        torch.cuda.empty_cache()
        if dist.is_initialized():
            dist.barrier()
        if rank == 0:
            rec = json.loads(Path(sub_args.receipt_path).read_text(encoding="utf-8"))
            summary_all["configs"][tag] = {
                "parallel": rec["parallel"],
                "seq_len": rec["seq_len"],
                "global_batch_size": rec["global_batch_size"],
                "grad_accum_steps": rec["grad_accum_steps"],
                "activation_checkpointing": rec["activation_checkpointing"],
                "optimizer": rec["optimizer"],
                "grouped_mm_calls": rec["grouped_mm_calls"],
                "phase_means_ms": rec["phase_means_ms"],
                "peak_mem_gb": rec["peak_mem_gb"],
                "mean_mfu_percent": rec["mean_mfu_percent"],
                "final_loss": rec["final_loss"],
            }
    if rank == 0:
        receipt_path = Path(args.receipt_path)
        receipt_path.write_text(json.dumps(summary_all, indent=2) + "\n", encoding="utf-8")
        _publish_receipt_files(
            receipt_path=receipt_path,
            extra_files=[],
            s3_receipt_dir=args.s3_receipt_dir,
        )


def verify_resume_window_fingerprints(
    fingerprints_path: Path,
    *,
    data_prefix: str,
    seq_len: int,
    seed: int,
    steps_per_shard: int,
    expected_steps: range,
    global_batch_size: int,
    require_phase1_strata: bool = True,
    require_pinned_export: bool = False,
) -> tuple[bool, int]:
    """Verify every expected (step, sample_idx) appears exactly once and matches replay."""
    records = [
        json.loads(line)
        for line in fingerprints_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seen_pairs: list[tuple[int, int]] = [(int(r["step"]), int(r["sample_idx"])) for r in records]
    expected_pairs = {
        (step, s_idx) for step in expected_steps for s_idx in range(global_batch_size)
    }
    if len(seen_pairs) != len(expected_pairs) or set(seen_pairs) != expected_pairs:
        return False, len(seen_pairs)

    manifest = load_dataset_manifest(
        data_prefix,
        require_phase1_strata=require_phase1_strata,
        require_pinned_export=require_pinned_export,
    )
    sampler = DeterministicParquetSampler(
        manifest.shards,
        seed=seed,
        seq_len=seq_len,
        steps_per_shard=steps_per_shard,
        validate_schema=require_phase1_strata,
    )
    try:
        for rec in records:
            step = int(rec["step"])
            sample_idx = int(rec["sample_idx"])
            expected_batch = sampler.sample_batch(step, [sample_idx])
            expected_sha = batch_sample_fingerprint(
                input_ids_row=expected_batch.input_ids[0],
                labels_row=expected_batch.labels[0],
                is_lowercase_row=expected_batch.is_lowercase[0],
                is_rc=bool(expected_batch.is_rc[0]),
            )
            if rec["sha256"] != expected_sha:
                return False, len(seen_pairs)
    finally:
        sampler.close()
    return True, len(seen_pairs)


def _direct_child_pids(parent_pid: int) -> list[int]:
    children: list[int] = []
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return children
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            for line in (entry / "status").read_text(encoding="utf-8").splitlines():
                if line.startswith("PPid:"):
                    if int(line.split(":", 1)[1].strip()) == parent_pid:
                        children.append(int(entry.name))
                    break
        except OSError:
            continue
    return sorted(children)


def _run_resume_orchestrator(args: argparse.Namespace, provenance: dict[str, str]) -> None:
    """Spawn two genuine separate torchrun invocations for SIGTERM S3 DCP resume test."""
    if not args.checkpoint_root:
        raise ValueError("resume_test requires --checkpoint-root")
    if not args.checkpoint_root.startswith("s3://") and not args.allow_local_resume:
        raise ValueError("resume_test requires fresh CoreWeave s3:// tmp/ttl=1d/ checkpoint_root")
    if args.checkpoint_root.startswith("s3://") and "/tmp/ttl=1d/" not in args.checkpoint_root:
        raise ValueError(
            f"resume_test S3 checkpoint_root must live under tmp/ttl=1d/, got {args.checkpoint_root}"
        )
    if read_latest_checkpoint(args.checkpoint_root) is not None:
        raise RuntimeError(f"resume_test requires fresh checkpoint_root: {args.checkpoint_root}")

    metrics_path = Path(args.metrics_path)
    receipt_path = Path(args.receipt_path)
    fp_path = receipt_path.parent / "resume_phase2_fingerprints.jsonl"
    p1_meta_path = receipt_path.parent / "resume_phase1_meta.json"
    p2_meta_path = receipt_path.parent / "resume_phase2_meta.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    for p in (metrics_path, fp_path, p1_meta_path, p2_meta_path):
        if p.exists():
            p.unlink()

    common_flags = [
        "--model-scale",
        args.model_scale,
        "--dp",
        str(args.dp),
        "--cp",
        str(args.cp),
        "--ep",
        str(args.ep),
        "--seq-len",
        str(args.seq_len),
        "--global-batch-size",
        str(args.global_batch_size),
        "--grad-accum-steps",
        str(args.grad_accum_steps),
        "--optimizer",
        args.optimizer,
        "--lr",
        str(args.lr),
        "--adam-lr",
        str(args.adam_lr),
        "--data-prefix",
        args.data_prefix,
        "--checkpoint-root",
        args.checkpoint_root,
        "--metrics-path",
        str(metrics_path),
        "--steps-per-shard",
        str(args.steps_per_shard),
        "--prefetch-workers",
        str(args.prefetch_workers),
        "--prefetch-steps",
        str(args.prefetch_steps),
        "--resume-target-steps",
        str(args.resume_target_steps),
    ]
    if args.activation_checkpointing:
        common_flags.append("--activation-checkpointing")
    if args.allow_local_resume:
        common_flags.append("--allow-local-resume")
    if args.enable_wandb:
        common_flags.append("--enable-wandb")
        if args.wandb_run_name:
            common_flags.extend(["--wandb-run-name", args.wandb_run_name])
        if args.wandb_run_id:
            common_flags.extend(["--wandb-run-id", args.wandb_run_id])

    torchrun_base = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--max_restarts=0",
        f"--nproc_per_node={args.nproc_per_node}",
        "-m",
        "bimamba_perf.runner",
    ]
    p1_cmd = [
        *torchrun_base,
        "--mode",
        "resume_phase1",
        "--receipt-path",
        str(p1_meta_path),
        *common_flags,
    ]
    p2_cmd = [
        *torchrun_base,
        "--mode",
        "resume_phase2",
        "--receipt-path",
        str(p2_meta_path),
        "--fingerprints-path",
        str(fp_path),
        *common_flags,
    ]

    sigterm_after = args.resume_sigterm_step
    p1_proc = subprocess.Popen(p1_cmd)
    sigterm_sent = False
    deadline = time.monotonic() + 2400.0
    while time.monotonic() < deadline:
        rc = p1_proc.poll()
        if rc is not None:
            break
        if metrics_path.is_file():
            logged = sum(
                1 for ln in metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()
            )
            if logged >= sigterm_after and not sigterm_sent:
                worker_pids = _direct_child_pids(p1_proc.pid)
                if worker_pids:
                    for cpid in worker_pids:
                        try:
                            os.kill(cpid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                else:
                    p1_proc.send_signal(signal.SIGTERM)
                sigterm_sent = True
        time.sleep(0.5)
    rc1 = p1_proc.wait(timeout=300.0)
    if rc1 != 0:
        raise RuntimeError(f"Resume Phase 1 subprocess failed with {rc1}")

    p1_meta = json.loads(p1_meta_path.read_text(encoding="utf-8"))
    if not sigterm_sent or not p1_meta.get("preempted"):
        raise RuntimeError(f"Phase 1 did not exit via SIGTERM preemption: {p1_meta}")

    commit = read_latest_checkpoint(args.checkpoint_root)
    if commit is None or commit.step < sigterm_after:
        raise RuntimeError(
            f"Expected committed DCP marker at step >= {sigterm_after}, got {commit}"
        )
    resume_step = int(commit.step)

    p2 = subprocess.run(p2_cmd, check=False)
    if p2.returncode != 0:
        raise RuntimeError(f"Resume Phase 2 subprocess failed with {p2.returncode}")

    p2_meta = json.loads(p2_meta_path.read_text(encoding="utf-8"))
    if p2_meta.get("loaded_checkpoint_step") != resume_step:
        raise RuntimeError(f"Phase 2 did not load step {resume_step}: {p2_meta}")

    final_step = int(p2_meta["final_step"])
    rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    steps = [int(r["step"]) for r in rows]
    if steps != list(range(final_step)):
        raise RuntimeError(f"Expected continuous steps 0..{final_step - 1}, got count={len(steps)}")
    for row in rows:
        if not math.isfinite(float(row["train/loss"])):
            raise RuntimeError(f"Non-finite loss at step {row['step']}")

    replay_exact, fp_count = verify_resume_window_fingerprints(
        fp_path,
        data_prefix=args.data_prefix,
        seq_len=args.seq_len,
        seed=42,
        steps_per_shard=args.steps_per_shard,
        expected_steps=range(resume_step, final_step),
        global_batch_size=args.global_batch_size,
        require_phase1_strata=True,
        require_pinned_export=not args.allow_local_resume,
    )
    if not replay_exact:
        raise RuntimeError(
            f"Consumed Phase 2 replay fingerprints failed full-window check (count={fp_count})"
        )

    loss_before = float(rows[resume_step - 1]["train/loss"])
    loss_after = float(rows[resume_step]["train/loss"])
    boundary_jump = abs(loss_after - loss_before)
    pre_window = [
        abs(float(rows[i]["train/loss"]) - float(rows[i - 1]["train/loss"]))
        for i in range(max(1, resume_step - 20), resume_step)
    ]
    max_pre_step_delta = max(pre_window) if pre_window else 1.0
    smooth_loss = boundary_jump <= max(0.5, 3.0 * max_pre_step_delta)
    if not smooth_loss:
        raise RuntimeError(f"Discontinuous loss jump at resume step {resume_step}: {boundary_jump}")

    wandb_check: dict[str, Any] | None = None
    wandb_url: str | None = p2_meta.get("wandb_url")
    if args.enable_wandb:
        p1_path = p1_meta.get("wandb_run_path")
        p2_path = p2_meta.get("wandb_run_path")
        if not p1_path or not p2_path:
            raise RuntimeError(f"Missing W&B run path across resume: p1={p1_path}, p2={p2_path}")
        if args.wandb_run_id and p1_path != p2_path:
            raise RuntimeError(f"Resume did not continue same W&B run: {p1_path} != {p2_path}")
        api_key = _resolve_wandb_api_key()
        wandb_check = verify_wandb_online_history(
            run_path=p2_path, metrics_path=metrics_path, api_key=api_key
        )

    receipt = {
        "mode": "resume_test",
        "eligible_for_acceptance": True,
        **provenance,
        "data_prefix": args.data_prefix,
        "checkpoint_root": args.checkpoint_root,
        "wandb_url": wandb_url,
        "wandb_verification": wandb_check,
        "sigterm_preempted": True,
        "committed_marker_step": resume_step,
        "committed_marker_uri": commit.checkpoint_uri,
        "loaded_checkpoint_step": p2_meta["loaded_checkpoint_step"],
        "loaded_checkpoint_uri": p2_meta["loaded_checkpoint_uri"],
        "phase1_final_step": p1_meta["final_step"],
        "phase2_final_step": final_step,
        "total_steps_logged": len(rows),
        "loss_before_resume": loss_before,
        "loss_after_resume": loss_after,
        "boundary_jump": boundary_jump,
        "max_pre_step_delta": max_pre_step_delta,
        "smooth_loss_continuity": smooth_loss,
        "replay_fingerprints_exact": replay_exact,
        "replay_fingerprints_verified": fp_count,
        "boundary_trace": [
            {
                "step": int(r["step"]),
                "loss": float(r["train/loss"]),
                "bpb": float(r["train/bpb"]),
            }
            for r in rows[max(0, resume_step - 5) : min(len(rows), resume_step + 5)]
        ],
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    _publish_receipt_files(
        receipt_path=receipt_path,
        extra_files=[metrics_path],
        s3_receipt_dir=args.s3_receipt_dir,
    )
    print(json.dumps(receipt, indent=2))


def _run_gate_determinism(
    args: argparse.Namespace,
    *,
    rank: int,
    world_size: int,
    provenance: dict[str, str],
) -> None:
    """Verify bitwise-identical (seed, global_step, sample_idx) replay across prefetch, world_size, and CP."""
    manifest = load_dataset_manifest(
        args.data_prefix, require_phase1_strata=True, require_pinned_export=True
    )
    seq_len = args.seq_len
    gbs = args.global_batch_size
    local_seq_len = seq_len // args.cp
    steps_to_check = 6

    if rank == 0:
        ref_sampler = DeterministicParquetSampler(
            manifest.shards,
            seed=42,
            seq_len=seq_len,
            steps_per_shard=args.steps_per_shard,
            validate_schema=True,
        )
        pref_loader = PrefetchingParquetLoader(
            manifest.shards,
            start_step=0,
            end_step=steps_to_check,
            sample_indices=range(gbs),
            seed=42,
            seq_len=seq_len,
            steps_per_shard=args.steps_per_shard,
            validate_schema=True,
            num_workers=4,
            prefetch_steps=6,
        )
        ref_fps: dict[tuple[int, int], str] = {}
        ref_slice_fps: dict[tuple[int, int, int], str] = {}
        try:
            for step in range(steps_to_check):
                b_ref = ref_sampler.sample_batch(step, range(gbs))
                b_pre = pref_loader.next_batch(step)
                for s_idx in range(gbs):
                    fp_r = batch_sample_fingerprint(
                        input_ids_row=b_ref.input_ids[s_idx],
                        labels_row=b_ref.labels[s_idx],
                        is_lowercase_row=b_ref.is_lowercase[s_idx],
                        is_rc=bool(b_ref.is_rc[s_idx]),
                    )
                    fp_p = batch_sample_fingerprint(
                        input_ids_row=b_pre.input_ids[s_idx],
                        labels_row=b_pre.labels[s_idx],
                        is_lowercase_row=b_pre.is_lowercase[s_idx],
                        is_rc=bool(b_pre.is_rc[s_idx]),
                    )
                    if fp_r != fp_p:
                        raise RuntimeError(f"Prefetch mismatch at ({step}, {s_idx})")
                    ref_fps[(step, s_idx)] = fp_r
                    for c_rank in range(args.cp):
                        s0 = c_rank * local_seq_len
                        s1 = s0 + local_seq_len
                        ref_slice_fps[(step, s_idx, c_rank)] = batch_slice_fingerprint(
                            input_ids_row=b_ref.input_ids[s_idx, s0:s1],
                            labels_row=b_ref.labels[s_idx, s0:s1],
                            attention_mask_row=b_ref.attention_mask[s_idx, s0:s1],
                        )
            if sorted(ref_sampler.touched_shards) != sorted(pref_loader.touched_shards):
                raise RuntimeError("Prefetch touched_shards mismatch")
        finally:
            ref_sampler.close()
            pref_loader.close()
    else:
        ref_fps = {}
        ref_slice_fps = {}

    # Verify distributed training replay under DP=world_size//cp, CP=cp (including CP>1 scatter).
    spec = small_bimamba_moe_spec()
    metrics_p = Path(args.metrics_path)
    if rank == 0 and metrics_p.exists():
        metrics_p.unlink()
    if dist.is_initialized():
        dist.barrier()

    res = run_training(
        TrainRunConfig(
            model_spec=spec,
            data_prefix=args.data_prefix,
            metrics_path=metrics_p,
            parallel=ParallelConfig(dp=args.dp, cp=args.cp, ep=args.ep),
            backend=BackendConfig(
                ssd=SsdBackendKind.TRITON,
                moe=MoeBackendKind.GROUPED_MM,
                conv=ConvBackendKind.TRITON,
            ),
            optimizer=HyperballOptimizerConfig(kind=OptimizerKind.ADAMH),
            checkpoint=CheckpointConfig(),
            seq_len=seq_len,
            global_batch_size=gbs,
            total_steps=steps_to_check,
            steps_per_shard=args.steps_per_shard,
            prefetch_workers=4,
            prefetch_steps=6,
            bf16=True,
            record_replay_fingerprints=True,
            validate_dataset_schema=True,
            require_pinned_export=True,
            git_sha=provenance["git_sha"],
        )
    )
    gathered: list[list[dict[str, Any]] | None] = [None] * world_size
    gathered_slices: list[list[dict[str, Any]] | None] = [None] * world_size
    if dist.is_initialized():
        dist.all_gather_object(gathered, res["replay_fingerprints"])
        dist.all_gather_object(gathered_slices, res["post_scatter_fingerprints"])
    else:
        gathered = [res["replay_fingerprints"]]
        gathered_slices = [res["post_scatter_fingerprints"]]

    if rank == 0:
        dist_fps: dict[tuple[int, int], str] = {}
        for part in gathered:
            if not part:
                continue
            for rec in part:
                key = (int(rec["step"]), int(rec["sample_idx"]))
                if key in dist_fps:
                    raise RuntimeError(f"Duplicate replay fingerprint for {key}")
                dist_fps[key] = str(rec["sha256"])
        if dist_fps != ref_fps:
            raise RuntimeError(
                f"Distributed CP={args.cp} DP={args.dp} replay mismatch: "
                f"count {len(dist_fps)} vs {len(ref_fps)}"
            )

        dist_slice_fps: dict[tuple[int, int, int], str] = {}
        for part in gathered_slices:
            if not part:
                continue
            for rec in part:
                s_key = (int(rec["step"]), int(rec["sample_idx"]), int(rec["cp_rank"]))
                if s_key in dist_slice_fps:
                    raise RuntimeError(f"Duplicate post-scatter slice fingerprint for {s_key}")
                dist_slice_fps[s_key] = str(rec["sha256"])
        if dist_slice_fps != ref_slice_fps:
            raise RuntimeError(
                f"Post-scatter CP={args.cp} DP={args.dp} slice replay mismatch: "
                f"count {len(dist_slice_fps)} vs {len(ref_slice_fps)}"
            )
        receipt = {
            "gate": "deterministic_replay",
            "eligible_for_acceptance": True,
            **provenance,
            "data_prefix": args.data_prefix,
            "parallel": {"dp": args.dp, "cp": args.cp, "ep": args.ep},
            "seq_len": seq_len,
            "global_batch_size": gbs,
            "steps_checked": steps_to_check,
            "samples_verified": len(ref_fps),
            "post_scatter_slices_verified": len(ref_slice_fps),
            "prefetch_vs_baseline_exact": True,
            "distributed_vs_single_rank_exact": True,
            "post_scatter_all_cp_ranks_exact": True,
        }
        receipt_path = Path(args.receipt_path)
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        _publish_receipt_files(
            receipt_path=receipt_path,
            extra_files=[],
            s3_receipt_dir=args.s3_receipt_dir,
        )
        print(json.dumps(receipt, indent=2))


def main() -> None:
    _ensure_python_include_path()
    parser = argparse.ArgumentParser(
        description="Bi-Mamba-2 MoE H100 profiler and benchmark runner"
    )
    parser.add_argument(
        "--mode",
        choices=[
            "gate_parity",
            "gate_determinism",
            "bench",
            "profile",
            "profile_suite",
            "resume_test",
            "resume_phase1",
            "resume_phase2",
        ],
        required=True,
    )
    parser.add_argument("--model-scale", choices=["small", "medium"], default="medium")
    parser.add_argument("--dp", type=int, default=8)
    parser.add_argument("--cp", type=int, default=1)
    parser.add_argument("--ep", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=8192)
    parser.add_argument("--global-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--measure-steps", type=int, default=60)
    parser.add_argument("--optimizer", choices=["adamh", "muonh"], default="adamh")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--adam-lr", type=float, default=6e-4)
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--steps-per-shard", type=int, default=1)
    parser.add_argument("--prefetch-workers", type=int, default=4)
    parser.add_argument("--prefetch-steps", type=int, default=24)
    parser.add_argument("--data-prefix", default=DEFAULT_DATA_PREFIX)
    parser.add_argument("--checkpoint-root", default=None)
    parser.add_argument("--metrics-path", default="/tmp/bimamba_perf/metrics.jsonl")
    parser.add_argument("--receipt-path", default="/tmp/bimamba_perf/receipt.json")
    parser.add_argument("--fingerprints-path", default=None)
    parser.add_argument("--s3-receipt-dir", default=None)
    parser.add_argument("--enable-wandb", action="store_true")
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument("--wandb-run-id", default=None)
    parser.add_argument("--nproc-per-node", type=int, default=8)
    parser.add_argument("--use-autocast", action="store_true")
    parser.add_argument("--skip-pytest", action="store_true")
    parser.add_argument("--torch-profile", action="store_true")
    parser.add_argument("--allow-local-resume", action="store_true")
    parser.add_argument("--resume-sigterm-step", type=int, default=60)
    parser.add_argument("--resume-target-steps", type=int, default=120)
    args = parser.parse_args()

    provenance = verify_staged_lock_and_sources()

    if args.mode == "gate_parity":
        receipt = _run_gate_parity(
            Path(args.receipt_path),
            data_prefix=args.data_prefix,
            use_autocast=bool(args.use_autocast),
            run_pytest=not bool(args.skip_pytest),
            provenance=provenance,
        )
        _publish_receipt_files(
            receipt_path=Path(args.receipt_path),
            extra_files=[],
            s3_receipt_dir=args.s3_receipt_dir,
        )
        print(json.dumps(receipt, indent=2))
        return

    if args.mode == "resume_test":
        _run_resume_orchestrator(args, provenance)
        return

    rank, world_size = _init_dist_if_needed()
    try:
        if args.mode == "gate_determinism":
            _run_gate_determinism(args, rank=rank, world_size=world_size, provenance=provenance)
            return
        if args.mode == "profile":
            _run_profile_mode(args, rank=rank, world_size=world_size, provenance=provenance)
            return
        if args.mode == "profile_suite":
            _run_profile_suite_8h100(args, rank=rank, world_size=world_size, provenance=provenance)
            return

        spec = resolve_model_spec(args.model_scale)
        flops = compute_flops(spec)
        metrics_path = Path(args.metrics_path)
        if rank == 0 and args.mode == "bench" and metrics_path.exists():
            metrics_path.unlink()
        if dist.is_initialized():
            dist.barrier()

        wandb_api_key = _resolve_wandb_api_key() if (args.enable_wandb and rank == 0) else None
        gpu_type = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

        if args.mode in ("resume_phase1", "resume_phase2"):
            assert args.checkpoint_root is not None
            ckpt_cfg = CheckpointConfig(
                temporary_root=args.checkpoint_root,
                temporary_every=args.resume_target_steps + 1000,
                temporary_keep=2,
            )
            total_steps = args.resume_target_steps
            record_fp = args.mode == "resume_phase2"
        else:
            ckpt_cfg = CheckpointConfig()
            total_steps = args.warmup_steps + args.measure_steps
            record_fp = False

        run_kwargs: dict[str, Any] = {
            "model_spec": spec,
            "data_prefix": args.data_prefix,
            "metrics_path": metrics_path,
            "parallel": ParallelConfig(dp=args.dp, cp=args.cp, ep=args.ep),
            "backend": BackendConfig(
                ssd=SsdBackendKind.TRITON,
                moe=MoeBackendKind.GROUPED_MM,
                conv=ConvBackendKind.TRITON,
                activation_checkpointing=args.activation_checkpointing,
            ),
            "optimizer": HyperballOptimizerConfig(
                kind=OptimizerKind(args.optimizer),
                learning_rate=args.lr,
                adam_lr=args.adam_lr,
            ),
            "checkpoint": ckpt_cfg,
            "seq_len": args.seq_len,
            "global_batch_size": args.global_batch_size,
            "total_steps": total_steps,
            "steps_per_shard": args.steps_per_shard,
            "prefetch_workers": args.prefetch_workers,
            "prefetch_steps": args.prefetch_steps,
            "bf16": True,
            "record_replay_fingerprints": record_fp,
            "validate_dataset_schema": True,
            "require_pinned_export": not bool(args.allow_local_resume),
            "enable_wandb": bool(args.enable_wandb),
            "wandb_run_name": args.wandb_run_name,
            "wandb_run_id": args.wandb_run_id,
            "wandb_api_key": wandb_api_key,
            "git_sha": provenance["git_sha"],
            "gpu_type": gpu_type,
        }
        if args.grad_accum_steps != 1:
            run_kwargs["grad_accum_steps"] = args.grad_accum_steps

        result = run_training(TrainRunConfig(**run_kwargs))

        if record_fp and args.fingerprints_path:
            gathered: list[list[dict[str, Any]] | None] = [None] * world_size
            if dist.is_initialized():
                dist.all_gather_object(gathered, result["replay_fingerprints"])
            else:
                gathered = [result["replay_fingerprints"]]
            if rank == 0:
                fp_file = Path(args.fingerprints_path)
                fp_file.parent.mkdir(parents=True, exist_ok=True)
                with fp_file.open("w", encoding="utf-8") as fh:
                    for part in gathered:
                        if not part:
                            continue
                        for rec in part:
                            fh.write(json.dumps(rec) + "\n")

        if rank == 0:
            receipt_path = Path(args.receipt_path)
            receipt_path.parent.mkdir(parents=True, exist_ok=True)
            if args.mode in ("resume_phase1", "resume_phase2"):
                receipt_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                return

            wandb_check: dict[str, Any] | None = None
            if args.enable_wandb:
                run_path = result.get("wandb_run_path")
                if not run_path:
                    raise RuntimeError("enable_wandb=True but no wandb_run_path returned")
                wandb_check = verify_wandb_online_history(
                    run_path=run_path, metrics_path=metrics_path, api_key=wandb_api_key
                )

            summary = _summarize_steady_state(
                metrics_path,
                warmup_steps=args.warmup_steps,
                expected_measure_steps=args.measure_steps,
                global_batch_tokens=args.global_batch_size * args.seq_len,
                world_size=world_size,
                flops_per_token=flops.train_flops_per_token,
            )
            receipt = {
                "mode": "bench",
                "model_scale": args.model_scale,
                "eligible_for_acceptance": True,
                **provenance,
                "data_prefix": args.data_prefix,
                "dataset_revision": result["dataset_revision"],
                "manifest_sha256": result["manifest_sha256"],
                "manifest_canonical_sha256": result["manifest_canonical_sha256"],
                "inventory_sha256": result["inventory_sha256"],
                "total_parquet_bytes": result["total_parquet_bytes"],
                "weighting_method": result["weighting_method"],
                "eligible_shards": result["eligible_shards"],
                "eligible_strata": result["eligible_strata"],
                "touched_shards": result["touched_shards"],
                "touched_strata": result["touched_strata"],
                "parallel": {"dp": args.dp, "cp": args.cp, "ep": args.ep},
                "seq_len": args.seq_len,
                "global_batch_size": args.global_batch_size,
                "grad_accum_steps": args.grad_accum_steps,
                "activation_checkpointing": bool(args.activation_checkpointing),
                "optimizer": args.optimizer,
                "gpu_type": gpu_type,
                "world_size": world_size,
                "wandb_url": result["wandb_url"],
                "wandb_verification": wandb_check,
                "summary": summary,
                "flops_per_token": flops.train_flops_per_token,
                "peak_h100_bf16_flops": H100_BF16_PEAK_FLOPS_PER_SEC,
            }
            receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            _publish_receipt_files(
                receipt_path=receipt_path,
                extra_files=[metrics_path],
                s3_receipt_dir=args.s3_receipt_dir,
            )
            print(json.dumps(receipt, indent=2))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
