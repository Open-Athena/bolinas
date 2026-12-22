"""Iris GPU runner and fail-closed verification gates for Medium Bi-Mamba-2 MoE."""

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
from marin_dna.backends.distributed import ParallelConfig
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
from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec, medium_bimamba_moe_spec
from marin_dna.training.checkpointing import read_latest_checkpoint
from marin_dna.training.data import (
    DeterministicParquetSampler,
    load_dataset_manifest,
)
from marin_dna.training.optimizers import HyperballOptimizerConfig, OptimizerKind
from marin_dna.training.telemetry import MetricsTracker, verify_wandb_online_history
from marin_dna.training.trainer import (
    TrainRunConfig,
    batch_sample_fingerprint,
    run_training,
)
from torch.utils.flop_counter import FlopCounterMode, conv_flop_count, get_shape
from transformers import AutoModelForMaskedLM

from bimamba_bench.submit import (
    _ensure_python_include_path,
    compute_lock_sha256,
    compute_staged_source_sha256,
)

DEFAULT_DATA_PREFIX = "s3://marin-us-east-02a/MarinDNA/data/opengenome2/phase1-300b-v1"

# Fail-closed BF16 parity thresholds (ReferenceBlockOps vs TritonGroupedBlockOps).
MAX_LOGITS_ABS_DIFF = 0.1
# Allow normal BF16 ULP accumulation across 11 untied Bi-Mamba-2 MoE layers at seq_len=8192.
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
    lock_path = repo_root / "pipelines" / "issue-611" / "uv.lock"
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


def _run_smoke_io(
    out_path: Path,
    *,
    data_prefix: str,
    enable_wandb: bool,
    wandb_run_name: str | None,
    provenance: dict[str, str],
) -> dict[str, Any]:
    """Bounded live preflight: pinned S3 Parquet open + optional live W&B logging."""
    manifest = load_dataset_manifest(
        data_prefix, require_phase1_strata=True, require_pinned_export=True
    )
    sampler = DeterministicParquetSampler(
        manifest.shards,
        seed=42,
        seq_len=256,
        steps_per_shard=1,
        validate_schema=True,
    )
    try:
        batch = sampler.sample_batch(0, range(1))
        touched_shards = sorted(sampler.touched_shards)
        touched_strata = sorted(sampler.touched_strata)
    finally:
        sampler.close()

    batch_sha = batch_sample_fingerprint(
        input_ids_row=batch.input_ids[0],
        labels_row=batch.labels[0],
        is_lowercase_row=batch.is_lowercase[0],
        is_rc=bool(batch.is_rc[0]),
    )

    wandb_check: dict[str, Any] | None = None
    wandb_url: str | None = None
    if enable_wandb:
        api_key = _resolve_wandb_api_key()
        tmp_metrics = out_path.parent / "smoke_io_metrics.jsonl"
        if tmp_metrics.exists():
            tmp_metrics.unlink()
        tracker = MetricsTracker(
            tmp_metrics,
            metadata={"mode": "smoke_io", **provenance},
            enable_wandb=True,
            wandb_run_name=wandb_run_name or f"smoke-io-{provenance['git_sha'][:8]}",
            wandb_api_key=api_key,
        )
        tracker.log(0, {"train/loss": 4.0, "train/bpb": 4.0 / math.log(2.0)})
        wandb_url = tracker.wandb_url
        run_path = tracker.wandb_run_path
        tracker.close()
        if not wandb_url or not run_path:
            raise RuntimeError("smoke_io failed to obtain online W&B URL/run_path")
        wandb_check = verify_wandb_online_history(
            run_path=run_path, metrics_path=tmp_metrics, api_key=api_key
        )

    receipt = {
        "mode": "smoke_io",
        "preflight_smoke_only": True,
        "eligible_for_acceptance": False,
        **provenance,
        "data_prefix": data_prefix,
        "manifest_sha256": manifest.manifest_sha256,
        "manifest_canonical_sha256": manifest.manifest_canonical_sha256,
        "inventory_sha256": manifest.inventory_sha256,
        "eligible_shards": len(manifest.shards),
        "touched_shards": touched_shards,
        "touched_strata": touched_strata,
        "sample_batch_shape": list(batch.input_ids.shape),
        "sample_batch_sha256": batch_sha,
        "wandb_url": wandb_url,
        "wandb_verification": wandb_check,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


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
    parity_scale: str,
    data_prefix: str,
    provenance: dict[str, str],
) -> dict[str, Any]:
    """Run BF16 parity smoke OR full Medium real-input Gate 1 (fail closed)."""
    if not torch.cuda.is_available():
        raise RuntimeError("gate_parity requires CUDA H100 GPU")
    device = torch.device("cuda")

    is_medium = parity_scale == "medium"
    if is_medium:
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
        data_meta: dict[str, Any] = {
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
        }
    else:
        spec = BiMamba2MoeSpec(
            vocab_size=64,
            hidden_size=256,
            num_hidden_layers=2,
            num_heads=8,
            head_dim=64,
            expand=2,
            d_state=64,
            ngroups=1,
            d_conv=4,
            chunk_size=128,
            num_experts=16,
            num_experts_per_token=4,
            moe_intermediate_size=128,
            shared_expert_intermediate_size=256,
        )
        torch.manual_seed(42)
        input_ids = torch.randint(5, 10, (2, 256), device=device)
        labels = torch.randint(5, 10, (2, 256), device=device)
        labels[:, ::7] = -100
        data_meta = {"data_prefix": "synthetic_smoke"}

    torch.manual_seed(42)
    cfg = BiMamba2MoeConfig.from_spec(spec)
    model_ref = BiMamba2MoeForMaskedLM(cfg).to(device=device, dtype=torch.bfloat16)
    init_sd_cpu = {k: v.detach().cpu() for k, v in model_ref.state_dict().items()}

    rec_hooks = _RecordingRoutingHooks(ReferenceBlockOps())
    out_ref = model_ref(input_ids=input_ids, labels=labels, return_dict=True, exec_hooks=rec_hooks)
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
            conv=ConvBackendKind.COMPILED,
        )
    )
    model_opt = BiMamba2MoeForMaskedLM(cfg).to(device=device, dtype=torch.bfloat16)
    model_opt.load_state_dict({k: v.to(device) for k, v in init_sd_cpu.items()})

    # Strict kernel/graph parity with matched router selections (eliminates discrete top-k flips).
    replay_hooks = _ReplayRoutingHooks(opt_ops, rec_hooks.recorded_experts)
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

    free_metrics: dict[str, Any] | None = None
    if is_medium:
        model_opt.zero_grad(set_to_none=True)
        free_hooks = _RecordingRoutingHooks(opt_ops)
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
            raise RuntimeError(
                f"Free-routing Medium BF16 divergence exceeded bound: {free_metrics}"
            )

    del model_opt, ref_grads_cpu, ref_logits_cpu, init_sd_cpu
    torch.cuda.empty_cache()

    receipt: dict[str, Any] = {
        "gate": "parity_smoke" if not is_medium else "parity_roundtrip_flops",
        "parity_scale": parity_scale,
        "preflight_smoke_only": not is_medium,
        "eligible_for_acceptance": is_medium,
        **provenance,
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "grouped_mm_calls": opt_ops.grouped_mm_calls,
        **data_meta,
        **matched_metrics,
        "matched_routing": matched_metrics,
        "free_routing": free_metrics,
        "thresholds": {
            "matched_max_logits_abs_diff": MAX_LOGITS_ABS_DIFF,
            "matched_max_logits_mean_abs_diff": MAX_LOGITS_MEAN_ABS_DIFF,
            "matched_max_loss_abs_diff": MAX_LOSS_ABS_DIFF,
            "matched_max_grad_abs_diff": MAX_GRAD_ABS_DIFF,
            "matched_min_grad_cosine_similarity": MIN_GRAD_COSINE_SIM,
            "free_max_loss_abs_diff": 0.05,
            "free_min_grad_cosine_similarity": 0.98,
        },
    }

    if is_medium:
        medium_evidence = _verify_medium_hf_roundtrip_and_flops(
            device, real_input_ids=input_ids, real_labels=labels
        )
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
        receipt["medium_evidence"] = medium_evidence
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
    enforce_spec_window: bool = True,
) -> dict[str, Any]:
    if enforce_spec_window and not (50 <= expected_measure_steps <= 100):
        raise ValueError(
            f"Spec requires 50-100 steady-state steps after warmup, got {expected_measure_steps}"
        )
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
    """Return direct child PIDs of ``parent_pid`` via /proc/<pid>/status."""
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
    """Spawn two genuine separate torchrun invocations for ~200+200 S3 DCP resume test."""
    is_local_test = bool(args.allow_local_resume)
    if not args.checkpoint_root.startswith("s3://") and not is_local_test:
        raise ValueError(
            "resume_test requires fresh CoreWeave s3:// checkpoint_root (or --allow-local-resume for local tests)"
        )
    if read_latest_checkpoint(args.checkpoint_root) is not None:
        raise RuntimeError(
            f"resume_test requires a fresh checkpoint_root without existing latest.json: {args.checkpoint_root}"
        )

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
    ]
    if args.activation_checkpointing:
        common_flags.append("--activation-checkpointing")
    if args.enable_wandb:
        common_flags.append("--enable-wandb")
        if args.wandb_run_name:
            common_flags.extend(["--wandb-run-name", args.wandb_run_name])

    torchrun_base = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--max_restarts=0",
        f"--nproc_per_node={args.nproc_per_node}",
        "-m",
        "bimamba_bench.runner",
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

    # Exercise actual SIGTERM preemption after >= 200 steps are logged.
    p1_proc = subprocess.Popen(p1_cmd)
    sigterm_sent = False
    deadline = time.monotonic() + 3000.0
    while time.monotonic() < deadline:
        rc = p1_proc.poll()
        if rc is not None:
            break
        if metrics_path.is_file():
            logged = sum(
                1 for ln in metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()
            )
            if logged >= 202 and not sigterm_sent:
                # Signal torchrun worker ranks directly so SigtermPreemptionFlag saves DCP
                # and exits 0 without torch.distributed.elastic re-raising SignalException.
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
        time.sleep(1.0)
    rc1 = p1_proc.wait(timeout=300.0)
    if rc1 != 0:
        raise RuntimeError(f"Resume Phase 1 subprocess failed with {rc1}")

    p1_meta = json.loads(p1_meta_path.read_text(encoding="utf-8"))
    if not sigterm_sent or not p1_meta.get("preempted"):
        raise RuntimeError(f"Phase 1 did not exit via SIGTERM preemption: {p1_meta}")

    commit = read_latest_checkpoint(args.checkpoint_root)
    if commit is None or commit.step < 200:
        raise RuntimeError(f"Expected committed DCP marker at step >= 200, got {commit}")
    resume_step = int(commit.step)

    p2 = subprocess.run(p2_cmd, check=False)
    if p2.returncode != 0:
        raise RuntimeError(f"Resume Phase 2 subprocess failed with {p2.returncode}")

    p2_meta = json.loads(p2_meta_path.read_text(encoding="utf-8"))
    if p2_meta.get("loaded_checkpoint_step") != resume_step:
        raise RuntimeError(f"Phase 2 did not load step {resume_step}: {p2_meta}")
    if p2_meta.get("loaded_checkpoint_uri") != commit.checkpoint_uri:
        raise RuntimeError(
            f"Phase 2 loaded {p2_meta.get('loaded_checkpoint_uri')} != {commit.checkpoint_uri}"
        )

    final_step = int(p2_meta["final_step"])
    if final_step < resume_step + 190:
        raise RuntimeError(f"Phase 2 ran too few steps after resume: {resume_step} -> {final_step}")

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
        require_pinned_export=not is_local_test,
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
        raise RuntimeError(
            f"Discontinuous loss jump at resume step {resume_step}: "
            f"|{loss_after} - {loss_before}| = {boundary_jump}"
        )

    boundary_trace = [
        {
            "step": int(r["step"]),
            "loss": float(r["train/loss"]),
            "bpb": float(r["train/bpb"]),
        }
        for r in rows[max(0, resume_step - 5) : min(len(rows), resume_step + 6)]
    ]
    receipt = {
        "mode": "resume_test",
        "eligible_for_acceptance": not is_local_test,
        **provenance,
        "data_prefix": args.data_prefix,
        "checkpoint_root": args.checkpoint_root,
        "sigterm_preempted": True,
        "committed_marker_step": commit.step,
        "committed_marker_uri": commit.checkpoint_uri,
        "loaded_checkpoint_step": p2_meta["loaded_checkpoint_step"],
        "loaded_checkpoint_uri": p2_meta["loaded_checkpoint_uri"],
        "phase1_final_step": resume_step,
        "phase2_final_step": final_step,
        "total_steps_logged": len(rows),
        "loss_before_resume": loss_before,
        "loss_after_resume": loss_after,
        "boundary_jump": boundary_jump,
        "max_pre_step_delta": max_pre_step_delta,
        "smooth_loss_continuity": smooth_loss,
        "boundary_trace": boundary_trace,
        "replay_exact": replay_exact,
        "verified_replay_samples": fp_count,
        "wandb_url": p2_meta.get("wandb_url"),
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    _publish_receipt_files(
        receipt_path=receipt_path,
        extra_files=[metrics_path, fp_path],
        s3_receipt_dir=args.s3_receipt_dir,
    )
    print(json.dumps(receipt, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Bi-Mamba-2 MoE Iris GPU runner")
    parser.add_argument(
        "--mode",
        required=True,
        choices=[
            "gate_parity",
            "smoke_io",
            "bench",
            "resume_test",
            "resume_phase1",
            "resume_phase2",
            "wandb_smoke",
        ],
    )
    parser.add_argument("--parity-scale", choices=["medium", "smoke"], default="medium")
    parser.add_argument("--dp", type=int, default=8)
    parser.add_argument("--cp", type=int, default=1)
    parser.add_argument("--ep", type=int, default=1)
    parser.add_argument("--nproc-per-node", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=8192)
    parser.add_argument("--global-batch-size", type=int, default=16)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--measure-steps", type=int, default=60)
    parser.add_argument("--steps-per-shard", type=int, default=1)
    parser.add_argument("--optimizer", choices=["adamh", "muonh"], default="adamh")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--adam-lr", type=float, default=3e-4)
    parser.add_argument("--data-prefix", default=DEFAULT_DATA_PREFIX)
    parser.add_argument("--checkpoint-root", required=True)
    parser.add_argument("--receipt-path", required=True)
    parser.add_argument("--metrics-path", required=True)
    parser.add_argument("--fingerprints-path", default=None)
    parser.add_argument("--s3-receipt-dir", default=None)
    parser.add_argument("--enable-wandb", action="store_true")
    parser.add_argument("--allow-offline-bench", action="store_true")
    parser.add_argument("--allow-short-bench", action="store_true")
    parser.add_argument("--allow-local-resume", action="store_true")
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument("--activation-checkpointing", action="store_true")
    args = parser.parse_args()

    provenance = verify_staged_lock_and_sources()
    _ensure_python_include_path()
    os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")

    if args.mode == "smoke_io":
        receipt = _run_smoke_io(
            Path(args.receipt_path),
            data_prefix=args.data_prefix,
            enable_wandb=args.enable_wandb,
            wandb_run_name=args.wandb_run_name,
            provenance=provenance,
        )
        _publish_receipt_files(
            receipt_path=Path(args.receipt_path),
            extra_files=[],
            s3_receipt_dir=args.s3_receipt_dir,
        )
        print(json.dumps(receipt, indent=2))
        return

    if args.mode == "gate_parity":
        receipt = _run_gate_parity(
            Path(args.receipt_path),
            parity_scale=args.parity_scale,
            data_prefix=args.data_prefix,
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

    wandb_api_key: str | None = None
    if args.mode in ("bench", "wandb_smoke") and not args.allow_offline_bench:
        if not args.enable_wandb:
            raise ValueError(f"{args.mode} requires --enable-wandb (online W&B)")
        wandb_api_key = _resolve_wandb_api_key()
    elif args.enable_wandb:
        wandb_api_key = _resolve_wandb_api_key()

    rank, world_size = _init_dist_if_needed()
    try:
        spec = medium_bimamba_moe_spec()
        parallel = ParallelConfig(dp=args.dp, cp=args.cp, ep=args.ep)
        backend = BackendConfig(
            ssd=SsdBackendKind.TRITON,
            moe=MoeBackendKind.GROUPED_MM,
            conv=ConvBackendKind.COMPILED,
            activation_checkpointing=args.activation_checkpointing,
        )
        opt_cfg = HyperballOptimizerConfig(
            kind=OptimizerKind(args.optimizer),
            learning_rate=args.lr,
            adam_lr=args.adam_lr,
        )
        gpu_type = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        metrics_path = Path(args.metrics_path)
        receipt_path = Path(args.receipt_path)

        if args.mode in ("bench", "wandb_smoke"):
            total_steps = args.warmup_steps + args.measure_steps
            is_offline_debug = bool(args.allow_offline_bench)
            run_res = run_training(
                TrainRunConfig(
                    model_spec=spec,
                    data_prefix=args.data_prefix,
                    checkpoint_root=args.checkpoint_root,
                    metrics_path=metrics_path,
                    parallel=parallel,
                    backend=backend,
                    optimizer=opt_cfg,
                    seq_len=args.seq_len,
                    global_batch_size=args.global_batch_size,
                    total_steps=total_steps,
                    steps_per_shard=args.steps_per_shard,
                    checkpoint_every=0,
                    save_final_checkpoint=False,
                    disable_checkpoint_writes=True,
                    require_pinned_export=not is_offline_debug,
                    enable_wandb=args.enable_wandb,
                    wandb_run_name=args.wandb_run_name,
                    wandb_api_key=wandb_api_key if rank == 0 else None,
                    git_sha=provenance["git_sha"],
                    gpu_type=gpu_type,
                )
            )
            if rank == 0:
                wandb_check: dict[str, Any] | None = None
                if not is_offline_debug:
                    if not run_res.get("wandb_url") or not run_res.get("wandb_run_path"):
                        raise RuntimeError(
                            f"{args.mode} failed to produce online wandb_url/run_path"
                        )
                    wandb_check = verify_wandb_online_history(
                        run_path=run_res["wandb_run_path"],
                        metrics_path=metrics_path,
                        api_key=wandb_api_key,
                    )

                flops = compute_flops(spec)
                summary = _summarize_steady_state(
                    metrics_path,
                    warmup_steps=args.warmup_steps,
                    expected_measure_steps=args.measure_steps,
                    global_batch_tokens=args.global_batch_size * args.seq_len,
                    world_size=world_size,
                    flops_per_token=flops.train_flops_per_token,
                    enforce_spec_window=(
                        args.mode == "bench" and not is_offline_debug and not args.allow_short_bench
                    ),
                )
                receipt = {
                    "mode": "bench_offline_debug" if is_offline_debug else args.mode,
                    "eligible_for_acceptance": not is_offline_debug and not args.allow_short_bench,
                    **provenance,
                    "data_prefix": args.data_prefix,
                    "dataset_revision": run_res["dataset_revision"],
                    "manifest_sha256": run_res["manifest_sha256"],
                    "manifest_canonical_sha256": run_res["manifest_canonical_sha256"],
                    "inventory_sha256": run_res["inventory_sha256"],
                    "total_parquet_bytes": run_res["total_parquet_bytes"],
                    "weighting_method": run_res["weighting_method"],
                    "eligible_shards": run_res["eligible_shards"],
                    "eligible_strata": run_res["eligible_strata"],
                    "touched_shards": run_res["touched_shards"],
                    "touched_strata": run_res["touched_strata"],
                    "parallel": {"dp": args.dp, "cp": args.cp, "ep": args.ep},
                    "seq_len": args.seq_len,
                    "global_batch_size": args.global_batch_size,
                    "activation_checkpointing": args.activation_checkpointing,
                    "optimizer": args.optimizer,
                    "gpu_type": gpu_type,
                    "world_size": world_size,
                    "wandb_url": run_res.get("wandb_url"),
                    "wandb_verification": wandb_check,
                    "summary": summary,
                    "flops_per_token": flops.train_flops_per_token,
                    "peak_h100_bf16_flops": H100_BF16_PEAK_FLOPS_PER_SEC,
                }
                receipt_path.parent.mkdir(parents=True, exist_ok=True)
                receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
                _publish_receipt_files(
                    receipt_path=receipt_path,
                    extra_files=[metrics_path],
                    s3_receipt_dir=args.s3_receipt_dir,
                )
                print(json.dumps(receipt, indent=2))
            return

        if args.mode in ("resume_phase1", "resume_phase2"):
            is_p2 = args.mode == "resume_phase2"
            is_local = bool(args.allow_local_resume)
            run_res = run_training(
                TrainRunConfig(
                    model_spec=spec,
                    data_prefix=args.data_prefix,
                    checkpoint_root=args.checkpoint_root,
                    metrics_path=metrics_path,
                    parallel=parallel,
                    backend=backend,
                    optimizer=opt_cfg,
                    seq_len=args.seq_len,
                    global_batch_size=args.global_batch_size,
                    total_steps=400,
                    steps_per_shard=args.steps_per_shard,
                    checkpoint_every=200,
                    save_final_checkpoint=True,
                    max_steps_this_invocation=400 if not is_p2 else 250,
                    record_replay_fingerprints=is_p2,
                    require_pinned_export=not is_local,
                    enable_wandb=args.enable_wandb,
                    wandb_run_name=args.wandb_run_name,
                    wandb_api_key=wandb_api_key if rank == 0 else None,
                    git_sha=provenance["git_sha"],
                    gpu_type=gpu_type,
                )
            )
            if not is_p2 and rank == 0:
                receipt_path.write_text(
                    json.dumps(
                        {
                            "preempted": run_res["preempted"],
                            "final_step": run_res["final_step"],
                        }
                    ),
                    encoding="utf-8",
                )
            if is_p2 and args.fingerprints_path:
                fp_entries = run_res["replay_fingerprints"]
                gathered_fps: list[list[dict[str, Any]]] | None = (
                    [[] for _ in range(world_size)] if rank == 0 else None
                )
                if dist.is_initialized():
                    dist.gather_object(fp_entries, gathered_fps, dst=0)
                else:
                    gathered_fps = [fp_entries]
                if rank == 0:
                    assert gathered_fps is not None
                    flat_fps = [item for sublist in gathered_fps for item in sublist]
                    Path(args.fingerprints_path).write_text(
                        "\n".join(json.dumps(r) for r in flat_fps) + "\n",
                        encoding="utf-8",
                    )
                    receipt_path.write_text(
                        json.dumps(
                            {
                                "wandb_url": run_res.get("wandb_url"),
                                "loaded_checkpoint_step": run_res["loaded_checkpoint_step"],
                                "loaded_checkpoint_uri": run_res["loaded_checkpoint_uri"],
                                "start_step": run_res["start_step"],
                                "final_step": run_res["final_step"],
                            }
                        ),
                        encoding="utf-8",
                    )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
