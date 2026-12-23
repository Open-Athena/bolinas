"""Mamba-2 and bidirectional SSM sanity checks (2.1, 2.2, 2.3)."""

from dataclasses import replace
from typing import Any

import numpy as np
import torch
from marin_dna.backends.engine import BiMamba2MoeRuntime
from marin_dna.models.bimamba_moe.modeling_bimamba_moe import (
    BiMamba2MoeBlock,
    BiMamba2MoeForMaskedLM,
)
from marin_dna.models.bimamba_moe.tokenization import (
    BASE_A_ID,
    BASE_N_ID,
    BASE_T_ID,
    MASK_TOKEN_ID,
    MLM_IGNORE_INDEX,
)
from marin_dna.training.optimizers import (
    MarinHyperballOptimizer,
    clip_grad_norm_with_stats_distributed,
)
from marin_dna.training.validation import (
    DecontamValidationDataset,
    ValidationReport,
)

from sanity_checks.config import (
    DIR_PROBE_ABLATED_ACC_MAX,
    DIR_PROBE_ABLATED_ACC_MIN,
    DIR_PROBE_ACC_MIN,
    DIR_PROBE_CE_MAX,
    DIR_PROBE_GRAD_RATIO_MAX,
    DIR_PROBE_GRAD_RATIO_MIN,
    DIR_PROBE_INTACT_ACC_MIN,
    DIR_PROBE_MAX_STEPS,
    DIR_PROBE_SEPARATION,
    DIR_PROBE_SEQ_LEN,
    INTERCHUNK_ACC_MIN,
    INTERCHUNK_CE_MAX,
    INTERCHUNK_SEPARATION,
    PINNED_REPEAT_WEIGHT,
    PINNED_SEED,
    REAL_ABLATION_ASYMMETRY_MAX,
    REAL_ABLATION_DEGRADATION_MIN,
    REF_HIDDEN_SIZE,
    CheckReceipt,
    build_model_spec,
    build_muonh_config,
)
from sanity_checks.runtime_helpers import (
    apply_qb_from_stats,
    build_gpu_model_and_runtime,
    compute_masked_ce_and_acc,
    evaluate_decontam_with_mask_split,
    zero_branch_hook,
)


def generate_directional_cue_batch(
    *,
    rng: np.random.Generator,
    batch_size: int,
    seq_len: int,
    separation: int,
    direction: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate unpadded synthetic DNA with a mirror-symmetric N-beacon cue strictly `separation` bp away.

    - ``left``:  ``N`` at ``pos - separation - 1``, cue base at ``pos - separation``, ``<mask>`` at ``pos``.
    - ``right``: cue base at ``pos + separation``, ``N`` at ``pos + separation + 1``, ``<mask>`` at ``pos``.
    """
    if direction not in ("left", "right"):
        raise ValueError(f"direction must be 'left' or 'right', got {direction!r}")
    if seq_len <= 2 * (separation + 2):
        raise ValueError(
            f"seq_len ({seq_len}) must be > 2 * (separation + 2) ({2 * (separation + 2)})"
        )

    ids = rng.integers(BASE_A_ID, BASE_T_ID + 1, size=(batch_size, seq_len), dtype=np.int64)
    labels = np.full((batch_size, seq_len), MLM_IGNORE_INDEX, dtype=np.int64)
    target_positions = rng.integers(separation + 2, seq_len - separation - 2, size=batch_size)
    for b, pos_raw in enumerate(target_positions):
        pos = int(pos_raw)
        if direction == "left":
            cue_pos = pos - separation
            beacon_pos = cue_pos - 1
        else:
            cue_pos = pos + separation
            beacon_pos = cue_pos + 1
        labels[b, pos] = ids[b, cue_pos]
        ids[b, beacon_pos] = BASE_N_ID
        ids[b, pos] = MASK_TOKEN_ID
    return ids, labels


def _branch_grad_norm(model: BiMamba2MoeForMaskedLM, branch: str) -> float:
    sq = 0.0
    for layer_mod in model.model.layers:
        assert isinstance(layer_mod, BiMamba2MoeBlock)
        mixer = layer_mod.mamba_fwd if branch == "fwd" else layer_mod.mamba_rev
        for p in mixer.parameters():
            if p.grad is not None:
                g = p.grad.detach().float()
                sq += float(g.square().sum().item())
    return sq**0.5


@torch.no_grad()
def _eval_directional_model(
    model: BiMamba2MoeForMaskedLM,
    runtime: BiMamba2MoeRuntime,
    *,
    eval_batches: list[tuple[torch.Tensor, torch.Tensor]],
    zero_branch: str | None = None,
) -> tuple[float, float]:
    handles = []
    if zero_branch is not None:
        for layer_mod in model.model.layers:
            assert isinstance(layer_mod, BiMamba2MoeBlock)
            mixer = layer_mod.mamba_fwd if zero_branch == "fwd" else layer_mod.mamba_rev
            handles.append(mixer.register_forward_hook(zero_branch_hook))
    model.eval()
    try:
        ce_sum = 0.0
        acc_sum = 0.0
        tot = 0
        for ids, lbl in eval_batches:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = runtime(ids, attention_mask=None, labels=None)
            ce, acc, cnt = compute_masked_ce_and_acc(out.logits, lbl)
            ce_sum += ce * cnt
            acc_sum += acc * cnt
            tot += cnt
        return ce_sum / float(tot), acc_sum / float(tot)
    finally:
        for h in handles:
            h.remove()


def _train_directional_task(
    *,
    direction: str,
    separation: int,
    max_steps: int,
    target_acc: float,
    target_ce: float,
    seed: int,
    num_layers: int | None = None,
    batch_size: int = 32,
    muonh_lr: float = 0.005,
    adam_lr: float = 0.003,
) -> dict[str, Any]:
    device = torch.device("cuda")
    bsz = batch_size
    eval_rng = np.random.default_rng(seed + 1000 + separation + (0 if direction == "left" else 1))
    eval_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    eval_batch_size = 32
    for _ in range(16):
        e_ids, e_lbl = generate_directional_cue_batch(
            rng=eval_rng,
            batch_size=eval_batch_size,
            seq_len=DIR_PROBE_SEQ_LEN,
            separation=separation,
            direction=direction,
        )
        eval_batches.append(
            (
                torch.as_tensor(e_ids, dtype=torch.long, device=device),
                torch.as_tensor(e_lbl, dtype=torch.long, device=device),
            )
        )

    train_rng = np.random.default_rng(seed + 2000 + separation + (0 if direction == "left" else 1))
    spec = (
        replace(build_model_spec(REF_HIDDEN_SIZE), num_hidden_layers=num_layers)
        if num_layers is not None
        else None
    )
    model, runtime, hf_cfg = build_gpu_model_and_runtime(
        hidden_size=REF_HIDDEN_SIZE, seed=seed, spec=spec
    )
    opt_cfg = replace(
        build_muonh_config(muonh_lr=muonh_lr, tokens_per_batch=bsz * DIR_PROBE_SEQ_LEN),
        adam_lr=adam_lr,
    )
    opt = MarinHyperballOptimizer(model.named_parameters(), opt_cfg)

    fwd_grad_norms: list[float] = []
    rev_grad_norms: list[float] = []
    curve: list[dict[str, float]] = []
    reached_step: int | None = None

    for step in range(1, max_steps + 1):
        model.train()
        t_ids, t_lbl = generate_directional_cue_batch(
            rng=train_rng,
            batch_size=bsz,
            seq_len=DIR_PROBE_SEQ_LEN,
            separation=separation,
            direction=direction,
        )
        ids = torch.as_tensor(t_ids, dtype=torch.long, device=device)
        lbl = torch.as_tensor(t_lbl, dtype=torch.long, device=device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = runtime(ids, attention_mask=None, labels=lbl)
        assert out.loss is not None and out.moe_stats is not None
        out.loss.backward()
        fwd_grad_norms.append(_branch_grad_norm(model, "fwd"))
        rev_grad_norms.append(_branch_grad_norm(model, "rev"))
        clip_grad_norm_with_stats_distributed(model.named_parameters(), opt_cfg.max_grad_norm)
        opt.step()
        apply_qb_from_stats(model, out.moe_stats)

        if step == 1 or step % 50 == 0 or step == max_steps:
            ev_ce, ev_acc = _eval_directional_model(model, runtime, eval_batches=eval_batches)
            curve.append({"step": float(step), "eval_ce": ev_ce, "eval_acc": ev_acc})
            if ev_acc >= target_acc and ev_ce <= target_ce:
                reached_step = step
                break

    full_ce, full_acc = _eval_directional_model(model, runtime, eval_batches=eval_batches)
    no_fwd_ce, no_fwd_acc = _eval_directional_model(
        model, runtime, eval_batches=eval_batches, zero_branch="fwd"
    )
    no_rev_ce, no_rev_acc = _eval_directional_model(
        model, runtime, eval_batches=eval_batches, zero_branch="rev"
    )

    resolved_layers = int(hf_cfg.num_hidden_layers)
    del model, runtime, opt
    torch.cuda.empty_cache()

    mean_fwd_grad = float(np.mean(fwd_grad_norms))
    mean_rev_grad = float(np.mean(rev_grad_norms))
    # First 50 steps capture early matched-branch signal before saturation.
    early_fwd_grad = float(np.mean(fwd_grad_norms[:50]))
    early_rev_grad = float(np.mean(rev_grad_norms[:50]))
    return {
        "direction": direction,
        "num_layers": resolved_layers,
        "batch_size": bsz,
        "muonh_lr": muonh_lr,
        "adam_lr": adam_lr,
        "separation": separation,
        "max_steps": max_steps,
        "reached_step": reached_step,
        "steps_run": len(fwd_grad_norms),
        "full_ce": full_ce,
        "full_acc": full_acc,
        "no_fwd_ce": no_fwd_ce,
        "no_fwd_acc": no_fwd_acc,
        "no_rev_ce": no_rev_ce,
        "no_rev_acc": no_rev_acc,
        "mean_fwd_grad_norm": mean_fwd_grad,
        "mean_rev_grad_norm": mean_rev_grad,
        "early50_fwd_grad_norm": early_fwd_grad,
        "early50_rev_grad_norm": early_rev_grad,
        "curve": curve,
    }


def run_check_2_1() -> CheckReceipt:
    """2.1 Left-only vs. right-only directional probe (d=32 bp, L=1) and branch ablation."""
    left = _train_directional_task(
        direction="left",
        separation=DIR_PROBE_SEPARATION,
        max_steps=DIR_PROBE_MAX_STEPS,
        target_acc=DIR_PROBE_ACC_MIN,
        target_ce=DIR_PROBE_CE_MAX,
        seed=PINNED_SEED + 21,
        num_layers=1,
        batch_size=64,
        muonh_lr=0.005,
        adam_lr=0.003,
    )
    right = _train_directional_task(
        direction="right",
        separation=DIR_PROBE_SEPARATION,
        max_steps=DIR_PROBE_MAX_STEPS,
        target_acc=DIR_PROBE_ACC_MIN,
        target_ce=DIR_PROBE_CE_MAX,
        seed=PINNED_SEED + 21,
        num_layers=1,
        batch_size=64,
        muonh_lr=0.005,
        adam_lr=0.003,
    )
    grad_ratio = (
        left["mean_fwd_grad_norm"] / right["mean_rev_grad_norm"]
        if right["mean_rev_grad_norm"] > 0.0
        else float("inf")
    )
    subchecks = {
        "left_acc_ok": left["full_acc"] >= DIR_PROBE_ACC_MIN,
        "left_ce_ok": left["full_ce"] <= DIR_PROBE_CE_MAX,
        "right_acc_ok": right["full_acc"] >= DIR_PROBE_ACC_MIN,
        "right_ce_ok": right["full_ce"] <= DIR_PROBE_CE_MAX,
        "grad_ratio_ok": DIR_PROBE_GRAD_RATIO_MIN <= grad_ratio <= DIR_PROBE_GRAD_RATIO_MAX,
        "left_no_fwd_drops_to_chance": (
            DIR_PROBE_ABLATED_ACC_MIN <= left["no_fwd_acc"] <= DIR_PROBE_ABLATED_ACC_MAX
        ),
        "left_no_rev_intact": left["no_rev_acc"] >= DIR_PROBE_INTACT_ACC_MIN,
        "right_no_rev_drops_to_chance": (
            DIR_PROBE_ABLATED_ACC_MIN <= right["no_rev_acc"] <= DIR_PROBE_ABLATED_ACC_MAX
        ),
        "right_no_fwd_intact": right["no_fwd_acc"] >= DIR_PROBE_INTACT_ACC_MIN,
    }
    passed = all(subchecks.values())
    return CheckReceipt(
        check_id="2.1",
        title="Left vs. right directional probe + ablation",
        passed=passed,
        summary=(
            f"L={left['full_acc']*100:.2f}% (no_fwd={left['no_fwd_acc']*100:.2f}%, "
            f"no_rev={left['no_rev_acc']*100:.2f}%); "
            f"R={right['full_acc']*100:.2f}% (no_rev={right['no_rev_acc']*100:.2f}%, "
            f"no_fwd={right['no_fwd_acc']*100:.2f}%); grad_ratio={grad_ratio:.3f}"
        ),
        thresholds={
            "separation_bp": DIR_PROBE_SEPARATION,
            "acc_min": DIR_PROBE_ACC_MIN,
            "ce_max": DIR_PROBE_CE_MAX,
            "grad_ratio_min": DIR_PROBE_GRAD_RATIO_MIN,
            "grad_ratio_max": DIR_PROBE_GRAD_RATIO_MAX,
            "ablated_acc_min": DIR_PROBE_ABLATED_ACC_MIN,
            "ablated_acc_max": DIR_PROBE_ABLATED_ACC_MAX,
            "intact_acc_min": DIR_PROBE_INTACT_ACC_MIN,
        },
        metrics={
            "num_layers": 1,
            "hidden_size": REF_HIDDEN_SIZE,
            "diagnostic_note": (
                "Single-layer (L=1) probe isolates single-branch routing without cross-layer "
                "relay; see baseline_v2/diag_2_1_ablation.json for the L=4 cross-layer "
                "ping-pong ablation diagnostic."
            ),
            "left": left,
            "right": right,
            "matched_grad_norm_ratio_fwd_over_rev": grad_ratio,
            "subchecks": subchecks,
        },
    )


def run_check_2_2() -> CheckReceipt:
    """2.2 Inter-chunk state-passing check (separation = 192 bp > chunk_size = 128)."""
    left = _train_directional_task(
        direction="left",
        separation=INTERCHUNK_SEPARATION,
        max_steps=DIR_PROBE_MAX_STEPS,
        target_acc=INTERCHUNK_ACC_MIN,
        target_ce=INTERCHUNK_CE_MAX,
        seed=PINNED_SEED + 22,
    )
    right = _train_directional_task(
        direction="right",
        separation=INTERCHUNK_SEPARATION,
        max_steps=DIR_PROBE_MAX_STEPS,
        target_acc=INTERCHUNK_ACC_MIN,
        target_ce=INTERCHUNK_CE_MAX,
        seed=PINNED_SEED + 22,
    )
    passed = (
        left["full_acc"] >= INTERCHUNK_ACC_MIN
        and left["full_ce"] <= INTERCHUNK_CE_MAX
        and right["full_acc"] >= INTERCHUNK_ACC_MIN
        and right["full_ce"] <= INTERCHUNK_CE_MAX
    )
    return CheckReceipt(
        check_id="2.2",
        title="Inter-chunk state passing (d = 192)",
        passed=passed,
        summary=(
            f"L={left['full_acc']*100:.2f}% (ce={left['full_ce']:.4f}, step={left['reached_step']}); "
            f"R={right['full_acc']*100:.2f}% (ce={right['full_ce']:.4f}, step={right['reached_step']})"
        ),
        thresholds={
            "separation_bp": INTERCHUNK_SEPARATION,
            "acc_min": INTERCHUNK_ACC_MIN,
            "ce_max": INTERCHUNK_CE_MAX,
            "max_steps": DIR_PROBE_MAX_STEPS,
        },
        metrics={"left": left, "right": right},
    )


def _report_to_dict(
    report: ValidationReport,
    mask_split: dict[str, float] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "phase1_loss": float(report.phase1_loss),
        "phase1_loss_unweighted": float(report.phase1_loss_unweighted),
        "macro_loss": float(report.macro_loss),
        "macro_loss_unweighted": float(report.macro_loss_unweighted),
        "per_stratum_loss": dict(report.per_stratum_loss),
        "per_stratum_loss_unweighted": dict(report.per_stratum_loss_unweighted),
        "tier_loss": dict(report.tier_loss),
        "tier_loss_unweighted": dict(report.tier_loss_unweighted),
        "num_windows": int(report.num_windows),
        "num_masked_tokens": int(report.num_masked_tokens),
        "duration": float(report.duration),
    }
    if mask_split is not None:
        out["mask_only_10_1"] = float(mask_split["mask_only_10_1"])
        out["mask_only_1_1"] = float(mask_split["mask_only_1_1"])
    return out


def run_check_2_3(
    model: BiMamba2MoeForMaskedLM,
    runtime: BiMamba2MoeRuntime,
    val_dataset: DecontamValidationDataset,
    *,
    full_report: ValidationReport | None = None,
    full_mask_split: dict[str, float] | None = None,
    eval_batch_size: int = 16,
) -> CheckReceipt:
    """2.3 Directional ablation on real DNA (opengenome2-phase1-decontam-v1)."""
    if full_report is None or full_mask_split is None:
        full_report, full_mask_split = evaluate_decontam_with_mask_split(
            runtime,
            val_dataset,
            repeat_weight=PINNED_REPEAT_WEIGHT,
            batch_size=eval_batch_size,
            bf16=True,
        )

    def _eval_zeroed(branch: str) -> tuple[ValidationReport, dict[str, float]]:
        handles = []
        for layer_mod in model.model.layers:
            assert isinstance(layer_mod, BiMamba2MoeBlock)
            mixer = layer_mod.mamba_fwd if branch == "fwd" else layer_mod.mamba_rev
            handles.append(mixer.register_forward_hook(zero_branch_hook))
        try:
            return evaluate_decontam_with_mask_split(
                runtime,
                val_dataset,
                repeat_weight=PINNED_REPEAT_WEIGHT,
                batch_size=eval_batch_size,
                bf16=True,
            )
        finally:
            for h in handles:
                h.remove()

    no_fwd_report, no_fwd_split = _eval_zeroed("fwd")
    no_rev_report, no_rev_split = _eval_zeroed("rev")

    degrad_no_fwd = no_fwd_report.phase1_loss - full_report.phase1_loss
    degrad_no_rev = no_rev_report.phase1_loss - full_report.phase1_loss
    asymmetry = abs(no_fwd_report.phase1_loss - no_rev_report.phase1_loss)
    passed = (
        degrad_no_fwd >= REAL_ABLATION_DEGRADATION_MIN
        and degrad_no_rev >= REAL_ABLATION_DEGRADATION_MIN
        and asymmetry <= REAL_ABLATION_ASYMMETRY_MAX
    )
    return CheckReceipt(
        check_id="2.3",
        title="Real-DNA directional ablation",
        passed=passed,
        summary=(
            f"full={full_report.phase1_loss:.4f}, no_fwd={no_fwd_report.phase1_loss:.4f} "
            f"(+{degrad_no_fwd:.4f}), no_rev={no_rev_report.phase1_loss:.4f} "
            f"(+{degrad_no_rev:.4f}), abs_diff={asymmetry:.4f}"
        ),
        thresholds={
            "degradation_min_nats": REAL_ABLATION_DEGRADATION_MIN,
            "asymmetry_max_nats": REAL_ABLATION_ASYMMETRY_MAX,
        },
        metrics={
            "full": _report_to_dict(full_report, full_mask_split),
            "no_fwd": _report_to_dict(no_fwd_report, no_fwd_split),
            "no_rev": _report_to_dict(no_rev_report, no_rev_split),
            "degradation_no_fwd_10_1": degrad_no_fwd,
            "degradation_no_rev_10_1": degrad_no_rev,
            "asymmetry_10_1": asymmetry,
            "degradation_no_fwd_1_1": no_fwd_report.phase1_loss_unweighted
            - full_report.phase1_loss_unweighted,
            "degradation_no_rev_1_1": no_rev_report.phase1_loss_unweighted
            - full_report.phase1_loss_unweighted,
        },
    )
