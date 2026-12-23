"""1,000-step d=384 real-DNA reference runs and MoE QB health check (3.1, 3.2)."""

import math
import time
from typing import Any

import torch
from marin_dna.backends.engine import BiMamba2MoeRuntime, sync_qb_biases
from marin_dna.models.bimamba_moe.modeling_bimamba_moe import (
    BiMamba2MoeBlock,
    BiMamba2MoeForMaskedLM,
    MoeLayerStats,
)
from marin_dna.training.data import (
    PrefetchingParquetLoader,
    load_dataset_manifest,
)
from marin_dna.training.lr_schedule import lr_schedule_multiplier
from marin_dna.training.optimizers import (
    MarinHyperballOptimizer,
    clip_grad_norm_with_stats_distributed,
)
from marin_dna.training.validation import (
    DecontamValidationDataset,
    ValidationReport,
)

from sanity_checks.config import (
    PINNED_GLOBAL_BATCH_SIZE,
    PINNED_MASK_PROB,
    PINNED_RC_PROB,
    PINNED_REPEAT_WEIGHT,
    PINNED_SEED,
    PINNED_SEQ_LEN,
    PINNED_TOKENS_PER_STEP,
    PINNED_TOTAL_STEPS,
    PINNED_TRAIN_PREFIX,
    PINNED_WARMUP_STEPS,
    QB_BIAS_STD_MAX,
    QB_DEAD_EXPERTS_MAX,
    QB_ENTROPY_NORM_MIN,
    QB_HYPERBALL_DRIFT_MAX,
    QB_MAX_LOAD_RATIO_MAX,
    QB_TAIL_STEPS,
    REF_HIDDEN_SIZE,
    CheckReceipt,
    build_adamh_config,
    build_muonh_config,
    build_wsm_schedule,
)
from sanity_checks.runtime_helpers import (
    build_gpu_model_and_runtime,
    evaluate_decontam_with_mask_split,
    layer_qb_diagnostics,
)


def _merge_microbatch_moe_stats(
    micro_stats: list[tuple[MoeLayerStats, ...]],
) -> tuple[MoeLayerStats, ...]:
    """Merge per-microbatch MoeLayerStats matching src/marin_dna/training/trainer.py."""
    if len(micro_stats) == 1:
        return micro_stats[0]
    num_layers = len(micro_stats[0])
    merged: list[MoeLayerStats] = []
    for layer_idx in range(num_layers):
        layer_entries = [ms[layer_idx] for ms in micro_stats]
        merged.append(
            MoeLayerStats(
                expert_counts=torch.stack(
                    [e.expert_counts for e in layer_entries], dim=0
                ).sum(dim=0),
                s_minus_alpha=torch.cat(
                    [e.s_minus_alpha for e in layer_entries], dim=0
                ),
                valid_flat=torch.cat([e.valid_flat for e in layer_entries], dim=0),
                qb_beta=layer_entries[-1].qb_beta,
                bias_std=layer_entries[-1].bias_std,
            )
        )
    return tuple(merged)


def summarize_qb_tail(
    step_records: list[dict[str, Any]],
    *,
    tail_steps: int = QB_TAIL_STEPS,
    num_layers: int = 4,
) -> dict[str, Any]:
    """Summarize MoE QB health metrics over the final `tail_steps` steps across all layers."""
    tail = step_records[-tail_steps:] if len(step_records) >= tail_steps else step_records
    per_layer: dict[str, dict[str, Any]] = {}
    worst_dead = 0
    worst_max_load = 0.0
    min_entropy = float("inf")
    worst_bias_std = 0.0
    all_router_grads_finite = True
    any_zero_router_grad = False
    min_router_grad_norm = float("inf")

    for layer_idx in range(num_layers):
        dead_vals = [int(r["layers"][layer_idx]["dead_experts"]) for r in tail]
        load_vals = [float(r["layers"][layer_idx]["max_load_ratio"]) for r in tail]
        ent_vals = [float(r["layers"][layer_idx]["entropy_norm"]) for r in tail]
        bstd_vals = [float(r["layers"][layer_idx]["bias_std"]) for r in tail]
        rgn_vals = [float(r["layers"][layer_idx]["router_grad_norm"]) for r in tail]
        rgf_vals = [bool(r["layers"][layer_idx]["router_grad_finite"] == 1.0) for r in tail]

        l_max_dead = max(dead_vals)
        l_max_load = max(load_vals)
        l_mean_load = sum(load_vals) / float(len(load_vals))
        l_min_ent = min(ent_vals)
        l_mean_ent = sum(ent_vals) / float(len(ent_vals))
        l_max_bstd = max(bstd_vals)
        l_mean_bstd = sum(bstd_vals) / float(len(bstd_vals))
        l_min_rgn = min(rgn_vals)
        l_mean_rgn = sum(rgn_vals) / float(len(rgn_vals))
        l_all_fin = all(rgf_vals)

        worst_dead = max(worst_dead, l_max_dead)
        worst_max_load = max(worst_max_load, l_max_load)
        min_entropy = min(min_entropy, l_min_ent)
        worst_bias_std = max(worst_bias_std, l_max_bstd)
        all_router_grads_finite = all_router_grads_finite and l_all_fin
        if l_min_rgn <= 0.0:
            any_zero_router_grad = True
        min_router_grad_norm = min(min_router_grad_norm, l_min_rgn)

        per_layer[str(layer_idx)] = {
            "dead_experts_max": l_max_dead,
            "dead_experts_mean": sum(dead_vals) / float(len(dead_vals)),
            "dead_experts_steps_gt0": sum(1 for v in dead_vals if v > 0),
            "max_load_ratio_max": l_max_load,
            "max_load_ratio_mean": l_mean_load,
            "max_load_ratio_steps_gt2": sum(1 for v in load_vals if v > QB_MAX_LOAD_RATIO_MAX),
            "entropy_norm_min": l_min_ent,
            "entropy_norm_mean": l_mean_ent,
            "bias_std_max": l_max_bstd,
            "bias_std_mean": l_mean_bstd,
            "bias_std_steps_gt1": sum(1 for v in bstd_vals if v > QB_BIAS_STD_MAX),
            "router_grad_norm_min": l_min_rgn,
            "router_grad_norm_mean": l_mean_rgn,
            "router_grad_all_finite": l_all_fin,
        }

    drift_vals = [float(r["hyperball_max_drift"]) for r in tail]
    max_drift = max(drift_vals)
    all_drift_vals = [float(r["hyperball_max_drift"]) for r in step_records]
    all_max_drift = max(all_drift_vals)

    checks = {
        "zero_dead_experts": worst_dead <= QB_DEAD_EXPERTS_MAX,
        "max_load_ratio_ok": worst_max_load <= QB_MAX_LOAD_RATIO_MAX,
        "entropy_norm_ok": min_entropy >= QB_ENTROPY_NORM_MIN,
        "bias_std_ok": worst_bias_std <= QB_BIAS_STD_MAX,
        "router_grads_finite_active": all_router_grads_finite and (not any_zero_router_grad),
        "hyperball_drift_ok": max_drift <= QB_HYPERBALL_DRIFT_MAX,
    }
    return {
        "tail_steps": len(tail),
        "worst_dead_experts": worst_dead,
        "worst_max_load_ratio": worst_max_load,
        "min_entropy_norm": min_entropy,
        "worst_bias_std": worst_bias_std,
        "min_router_grad_norm": min_router_grad_norm,
        "all_router_grads_finite": all_router_grads_finite,
        "tail_max_hyperball_drift": max_drift,
        "overall_max_hyperball_drift": all_max_drift,
        "per_layer": per_layer,
        "checks": checks,
        "passed": all(checks.values()),
    }


def compute_check_3_1_receipt(
    muonh_qb: dict[str, Any],
    adamh_qb: dict[str, Any],
) -> CheckReceipt:
    """Build Check 3.1 receipt from both MuonH and AdamH QB health summaries."""
    passed = bool(muonh_qb["passed"]) and bool(adamh_qb["passed"])
    summary = (
        f"MuonH(pass={muonh_qb['passed']}): dead={muonh_qb['worst_dead_experts']}, "
        f"load={muonh_qb['worst_max_load_ratio']:.3f}, H={muonh_qb['min_entropy_norm']:.4f}, "
        f"bstd={muonh_qb['worst_bias_std']:.3f}, drift={muonh_qb['tail_max_hyperball_drift']:.2e}; "
        f"AdamH(pass={adamh_qb['passed']}): dead={adamh_qb['worst_dead_experts']}, "
        f"load={adamh_qb['worst_max_load_ratio']:.3f}, H={adamh_qb['min_entropy_norm']:.4f}, "
        f"bstd={adamh_qb['worst_bias_std']:.3f}, drift={adamh_qb['tail_max_hyperball_drift']:.2e}"
    )
    return CheckReceipt(
        check_id="3.1",
        title="QB routing health (MuonH / AdamH)",
        passed=passed,
        summary=summary,
        thresholds={
            "tail_steps": QB_TAIL_STEPS,
            "dead_experts_max": QB_DEAD_EXPERTS_MAX,
            "max_load_ratio_max": QB_MAX_LOAD_RATIO_MAX,
            "entropy_norm_min": QB_ENTROPY_NORM_MIN,
            "bias_std_max": QB_BIAS_STD_MAX,
            "hyperball_drift_max": QB_HYPERBALL_DRIFT_MAX,
        },
        metrics={"muonh": muonh_qb, "adamh": adamh_qb},
    )


def run_reference_training(
    *,
    run_name: str,
    total_steps: int = PINNED_TOTAL_STEPS,
    grad_accum_steps: int = 2,
    train_prefix: str = PINNED_TRAIN_PREFIX,
    val_dataset: DecontamValidationDataset | None = None,
    cache_dir: str | None = None,
    eval_batch_size: int = 16,
) -> tuple[BiMamba2MoeForMaskedLM, BiMamba2MoeRuntime, dict[str, Any], ValidationReport | None]:
    """Run one single-H100 d=384 GBS=32 real-DNA reference run ('muonh', 'adamh', 'muonh_frozen')."""
    if run_name not in ("muonh", "adamh", "muonh_frozen"):
        raise ValueError(f"Unsupported run_name {run_name!r}")

    device = torch.device("cuda")
    global_batch_size = PINNED_GLOBAL_BATCH_SIZE
    micro_batch_size = global_batch_size // grad_accum_steps
    if global_batch_size % grad_accum_steps != 0:
        raise ValueError("global_batch_size must be divisible by grad_accum_steps")

    manifest = load_dataset_manifest(
        train_prefix,
        require_phase1_strata=True,
        require_pinned_export=(train_prefix == PINNED_TRAIN_PREFIX),
    )
    model, runtime, hf_cfg = build_gpu_model_and_runtime(
        hidden_size=REF_HIDDEN_SIZE, seed=PINNED_SEED, device=device
    )

    if run_name == "muonh_frozen":
        for layer_mod in model.model.layers:
            assert isinstance(layer_mod, BiMamba2MoeBlock)
            layer_mod.moe.router.weight.requires_grad_(False)

    opt_cfg = build_adamh_config() if run_name == "adamh" else build_muonh_config()
    sched_cfg = build_wsm_schedule(warmup_steps=max(1, round(0.01 * total_steps)) if total_steps != PINNED_TOTAL_STEPS else PINNED_WARMUP_STEPS)
    optimizer = MarinHyperballOptimizer(model.named_parameters(), opt_cfg)

    loader = PrefetchingParquetLoader(
        manifest.shards,
        start_step=0,
        end_step=total_steps,
        global_batch_size=global_batch_size,
        sample_indices=range(global_batch_size),
        seed=PINNED_SEED,
        seq_len=PINNED_SEQ_LEN,
        mask_prob=PINNED_MASK_PROB,
        rc_prob=PINNED_RC_PROB,
        validate_schema=True,
        num_workers=4,
        prefetch_steps=24,
        local_cache_dir=cache_dir,
        use_subprocess=True,
    )

    step_records: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    num_layers = int(hf_cfg.num_hidden_layers)
    num_experts = int(hf_cfg.num_experts)
    top_k = int(hf_cfg.num_experts_per_token)
    nonfinite_loss_steps = 0

    try:
        model.train()
        for step in range(total_steps):
            t0 = time.perf_counter()
            batch = loader.next_batch(step)

            packed_ids = torch.as_tensor(batch.input_ids, dtype=torch.long, device=device)
            packed_lbl = torch.as_tensor(batch.labels, dtype=torch.long, device=device)
            packed_lower = torch.as_tensor(batch.is_lowercase, dtype=torch.bool, device=device)

            masked_mask = packed_lbl != -100
            global_masked = masked_mask.sum(dtype=torch.float32)
            tok_weights = torch.where(
                packed_lower,
                torch.full_like(packed_lbl, PINNED_REPEAT_WEIGHT, dtype=torch.float32),
                torch.ones_like(packed_lbl, dtype=torch.float32),
            ) * masked_mask.to(torch.float32)
            global_weight_total = tok_weights.sum(dtype=torch.float32)

            lr_mult = lr_schedule_multiplier(step, total_steps=total_steps, config=sched_cfg)
            optimizer.set_lr_multiplier(lr_mult)
            optimizer.zero_grad(set_to_none=True)

            loss_sum = torch.zeros((), dtype=torch.float32, device=device)
            unw_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
            micro_moe_stats: list[tuple[MoeLayerStats, ...]] = []

            for mb_idx in range(grad_accum_steps):
                s0 = mb_idx * micro_batch_size
                s1 = s0 + micro_batch_size
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = runtime(
                        packed_ids[s0:s1],
                        attention_mask=None,
                        labels=packed_lbl[s0:s1],
                        is_lowercase=packed_lower[s0:s1],
                        repeat_weight=PINNED_REPEAT_WEIGHT,
                        global_masked_override=global_masked,
                        global_loss_weight_override=global_weight_total,
                    )
                assert out.loss is not None and out.moe_stats is not None
                assert runtime.last_local_loss_sum is not None
                assert runtime.last_local_unweighted_loss_sum is not None
                loss_sum = loss_sum + runtime.last_local_loss_sum.detach()
                unw_loss_sum = unw_loss_sum + runtime.last_local_unweighted_loss_sum.detach()
                micro_moe_stats.append(out.moe_stats)
                out.loss.backward()
                del out

            grad_stats = clip_grad_norm_with_stats_distributed(
                model.named_parameters(), opt_cfg.max_grad_norm
            )
            step_moe_stats = _merge_microbatch_moe_stats(micro_moe_stats)
            layer_diags = layer_qb_diagnostics(
                step_moe_stats,
                num_experts=num_experts,
                num_experts_per_token=top_k,
                model=model,
            )

            optimizer.step()
            sync_qb_biases(model, step_moe_stats, None)
            hb_drift = float(optimizer.compute_hyperball_max_drift(reduce_distributed=False).item())

            step_loss_10_1 = float((loss_sum / global_weight_total.clamp(min=1.0)).item())
            step_loss_1_1 = float((unw_loss_sum / global_masked.clamp(min=1.0)).item())
            if not math.isfinite(step_loss_10_1):
                nonfinite_loss_steps += 1
            dt = time.perf_counter() - t0
            step_records.append(
                {
                    "step": step,
                    "loss_10_1": step_loss_10_1,
                    "loss_1_1": step_loss_1_1,
                    "grad_norm": float(grad_stats.total),
                    "lr_mult": float(lr_mult),
                    "hyperball_max_drift": hb_drift,
                    "tokens_per_s": float(PINNED_TOKENS_PER_STEP) / max(1e-9, dt),
                    "layers": layer_diags,
                }
            )
            if (step + 1) % 100 == 0 or step == 0 or step == total_steps - 1:
                print(
                    f"[{run_name}] step={step+1}/{total_steps} loss10={step_loss_10_1:.4f} "
                    f"loss1={step_loss_1_1:.4f} gnorm={grad_stats.total:.3f} "
                    f"drift={hb_drift:.2e} tok/s={step_records[-1]['tokens_per_s']:.0f}",
                    flush=True,
                )
    finally:
        loader.close()

    wall_seconds = time.perf_counter() - t_start
    qb_tail = summarize_qb_tail(step_records, tail_steps=QB_TAIL_STEPS, num_layers=num_layers)

    val_report: ValidationReport | None = None
    val_dict: dict[str, Any] | None = None
    val_mask_split: dict[str, float] | None = None
    if val_dataset is not None:
        val_report, val_mask_split = evaluate_decontam_with_mask_split(
            runtime,
            val_dataset,
            repeat_weight=PINNED_REPEAT_WEIGHT,
            batch_size=eval_batch_size,
            bf16=True,
        )
        val_dict = {
            "phase1_loss": float(val_report.phase1_loss),
            "phase1_loss_unweighted": float(val_report.phase1_loss_unweighted),
            "macro_loss": float(val_report.macro_loss),
            "macro_loss_unweighted": float(val_report.macro_loss_unweighted),
            "per_stratum_loss": dict(val_report.per_stratum_loss),
            "per_stratum_loss_unweighted": dict(val_report.per_stratum_loss_unweighted),
            "tier_loss": dict(val_report.tier_loss),
            "tier_loss_unweighted": dict(val_report.tier_loss_unweighted),
            "num_windows": int(val_report.num_windows),
            "num_masked_tokens": int(val_report.num_masked_tokens),
            "duration": float(val_report.duration),
        }

    # Save concise sampled trajectory (every 10 steps + full tail 100 steps) to keep JSON clean.
    sampled_traj = [
        {
            "step": r["step"],
            "loss_10_1": r["loss_10_1"],
            "loss_1_1": r["loss_1_1"],
            "grad_norm": r["grad_norm"],
            "lr_mult": r["lr_mult"],
            "hyperball_max_drift": r["hyperball_max_drift"],
            "tokens_per_s": r["tokens_per_s"],
            "max_load_ratio_worst": max(ld["max_load_ratio"] for ld in r["layers"]),
            "dead_experts_total": sum(int(ld["dead_experts"]) for ld in r["layers"]),
            "entropy_norm_min": min(ld["entropy_norm"] for ld in r["layers"]),
            "bias_std_max": max(ld["bias_std"] for ld in r["layers"]),
        }
        for i, r in enumerate(step_records)
        if i % 10 == 0 or i >= total_steps - QB_TAIL_STEPS
    ]

    summary: dict[str, Any] = {
        "run_name": run_name,
        "hidden_size": REF_HIDDEN_SIZE,
        "num_layers": num_layers,
        "global_batch_size": global_batch_size,
        "grad_accum_steps": grad_accum_steps,
        "total_steps": total_steps,
        "total_tokens": total_steps * PINNED_TOKENS_PER_STEP,
        "seed": PINNED_SEED,
        "optimizer_kind": opt_cfg.kind.value,
        "learning_rate": float(opt_cfg.learning_rate),
        "adam_lr": float(opt_cfg.adam_lr),
        "beta1": float(opt_cfg.beta1),
        "beta2": float(opt_cfg.beta2),
        "max_grad_norm": float(opt_cfg.max_grad_norm) if opt_cfg.max_grad_norm is not None else None,
        "router_frozen": run_name == "muonh_frozen",
        "nonfinite_loss_steps": nonfinite_loss_steps,
        "wall_seconds": wall_seconds,
        "mean_tokens_per_s": float(total_steps * PINNED_TOKENS_PER_STEP) / max(1e-9, wall_seconds),
        "train_loss_step0": step_records[0]["loss_10_1"],
        "train_loss_final": step_records[-1]["loss_10_1"],
        "train_loss_final_1_1": step_records[-1]["loss_1_1"],
        "qb_tail_health": qb_tail,
        "val_report": val_dict,
        "val_mask_split": val_mask_split,
        "trajectory_sampled": sampled_traj,
    }
    return model, runtime, summary, val_report
