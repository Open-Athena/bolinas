"""Shared GPU model, Triton backend, and loss helpers for Issue #633 sanity checks."""

import math
import time
from collections import defaultdict
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from marin_dna.backends.engine import BiMamba2MoeRuntime, sync_qb_biases
from marin_dna.backends.ops import (
    BackendConfig,
    ConvBackendKind,
    MoeBackendKind,
    SsdBackendKind,
    TritonGroupedBlockOps,
)
from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
from marin_dna.models.bimamba_moe.modeling_bimamba_moe import (
    BiMamba2MoeBlock,
    BiMamba2MoeForMaskedLM,
    MoeLayerStats,
)
from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
from marin_dna.models.bimamba_moe.tokenization import (
    MASK_TOKEN_ID,
    MLM_IGNORE_INDEX,
    PAD_TOKEN_ID,
)
from marin_dna.training.validation import (
    DecontamValidationDataset,
    MaskedValidationWindow,
    ValidationReport,
    eval_alignment_for_model,
    padded_length_for_window,
)
from marin_dna.training.validation_config import (
    HOMOLOGY_TIERS,
    PHASE1_STRATA_TOKEN_SHARES,
)

from sanity_checks.config import PINNED_REPEAT_WEIGHT, REF_HIDDEN_SIZE, build_model_spec


def triton_backend_config() -> BackendConfig:
    """Explicit production H100 Triton + grouped_mm backend config."""
    return BackendConfig(
        ssd=SsdBackendKind.TRITON,
        moe=MoeBackendKind.GROUPED_MM,
        conv=ConvBackendKind.TRITON,
    )


def build_gpu_model_and_runtime(
    *,
    hidden_size: int = REF_HIDDEN_SIZE,
    seed: int = 42,
    device: torch.device | None = None,
    spec: BiMamba2MoeSpec | None = None,
) -> tuple[BiMamba2MoeForMaskedLM, BiMamba2MoeRuntime, BiMamba2MoeConfig]:
    """Construct canonical Bi-Mamba-2 MoE model + TritonGroupedBlockOps runtime on CUDA."""
    dev = device or torch.device("cuda")
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    resolved_spec = spec or build_model_spec(hidden_size)
    hf_cfg = BiMamba2MoeConfig.from_spec(resolved_spec)
    model = BiMamba2MoeForMaskedLM(hf_cfg).to(device=dev, dtype=torch.float32)
    backend_cfg = triton_backend_config()
    block_ops = TritonGroupedBlockOps(backend_cfg)
    runtime = BiMamba2MoeRuntime(model, block_ops=block_ops)
    return model, runtime, hf_cfg


def compute_masked_ce_and_acc(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    mask_subset: torch.Tensor | None = None,
) -> tuple[float, float, int]:
    """Compute exact FP64 mean masked CE and token accuracy over valid masked positions."""
    logits_f = logits.detach().float()
    valid = labels != MLM_IGNORE_INDEX
    if mask_subset is not None:
        valid = valid & mask_subset
    count = int(valid.sum().item())
    if count == 0:
        return float("nan"), float("nan"), 0
    ce = F.cross_entropy(
        logits_f.reshape(-1, logits_f.shape[-1]),
        labels.reshape(-1),
        ignore_index=MLM_IGNORE_INDEX,
        reduction="none",
    ).reshape(labels.shape)
    mean_ce = float(ce[valid].to(torch.float64).mean().item())
    acc = float((logits_f.argmax(dim=-1)[valid] == labels[valid]).to(torch.float64).mean().item())
    return mean_ce, acc, count


def apply_qb_from_stats(
    model: BiMamba2MoeForMaskedLM,
    moe_stats: tuple[MoeLayerStats, ...],
) -> None:
    """Apply single-GPU QB bias updates via exact Triton radix sync_qb_biases."""
    sync_qb_biases(model, moe_stats, None)


def layer_qb_diagnostics(
    moe_stats: tuple[MoeLayerStats, ...],
    *,
    num_experts: int,
    num_experts_per_token: int,
    model: BiMamba2MoeForMaskedLM,
) -> list[dict[str, float]]:
    """Compute per-layer MoE QB diagnostics for a single step."""
    log_e = math.log(float(num_experts))
    rows: list[dict[str, float]] = []
    for layer_idx, (layer_mod, st) in enumerate(zip(model.model.layers, moe_stats, strict=True)):
        assert isinstance(layer_mod, BiMamba2MoeBlock)
        counts = st.expert_counts.detach().to(torch.float64)
        total = float(counts.sum().item())
        mean_load = total / float(num_experts) if num_experts > 0 else 0.0
        dead = int((counts == 0).sum().item())
        max_load_ratio = float(counts.max().item()) / mean_load if mean_load > 0.0 else float("inf")
        if total > 0.0:
            probs = counts / total
            nonzero = probs > 0
            entropy = float((-(probs[nonzero] * probs[nonzero].log()).sum()).item())
            entropy_norm = entropy / log_e if log_e > 0.0 else 0.0
        else:
            entropy_norm = 0.0
        bias_std = float(st.bias_std.detach().float().item())
        r_grad = layer_mod.moe.router.weight.grad
        if r_grad is not None:
            r_grad_norm = float(r_grad.detach().float().norm().item())
            r_grad_finite = bool(torch.isfinite(r_grad).all().item())
        else:
            r_grad_norm = 0.0
            r_grad_finite = True
        rows.append(
            {
                "layer": float(layer_idx),
                "dead_experts": float(dead),
                "max_load_ratio": max_load_ratio,
                "entropy_norm": entropy_norm,
                "bias_std": bias_std,
                "router_grad_norm": r_grad_norm,
                "router_grad_finite": 1.0 if r_grad_finite else 0.0,
                "total_routed_assignments": total,
                "expected_per_token": float(num_experts_per_token),
            }
        )
    return rows


def zero_branch_hook(
    _module: torch.nn.Module,
    _inputs: tuple[Any, ...],
    output: torch.Tensor | tuple[torch.Tensor, ...],
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Forward hook returning zeros matching the mixer output shape and dtype."""
    if isinstance(output, tuple):
        return (torch.zeros_like(output[0]), *output[1:])
    return torch.zeros_like(output)


@torch.no_grad()
def evaluate_decontam_with_mask_split(
    runtime: BiMamba2MoeRuntime,
    dataset: DecontamValidationDataset,
    *,
    repeat_weight: float = PINNED_REPEAT_WEIGHT,
    batch_size: int = 16,
    bf16: bool = True,
) -> tuple[ValidationReport, dict[str, float]]:
    """Evaluate decontam-v1 returning both ValidationReport and <mask>-only split in one pass."""
    t0 = time.perf_counter()
    model = runtime.model
    first_p = next(model.parameters())
    device = first_p.to_local().device if hasattr(first_p, "to_local") else first_p.device
    use_cuda = device.type == "cuda"

    was_training = model.training
    cpu_rng_state = torch.random.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state(device) if use_cuda else None

    chunk_size = int(model.config.chunk_size)
    align = eval_alignment_for_model(chunk_size=chunk_size, cp_size=1)
    vocab_size = int(model.config.vocab_size)
    strata = dataset.strata
    s_to_idx = {s: idx for idx, s in enumerate(strata)}
    tier_to_idx = {t: idx for idx, t in enumerate(HOMOLOGY_TIERS)}
    num_strata = len(strata)
    # Columns: [all_w_loss, all_w_sum, all_u_loss, all_m_sum, mask_w_loss, mask_w_sum, mask_u_loss, mask_m_sum]
    stratum_acc = torch.zeros((num_strata, 8), dtype=torch.float64, device=device)
    tier_acc = torch.zeros((len(HOMOLOGY_TIERS), 4), dtype=torch.float64, device=device)

    buckets: dict[int, list[MaskedValidationWindow]] = defaultdict(list)
    for win in dataset.windows:
        buckets[padded_length_for_window(win.bp, align=align)].append(win)

    model.eval()
    try:
        for padded_len in sorted(buckets):
            wins = sorted(buckets[padded_len], key=lambda w: (w.stratum, w.window_id))
            for start in range(0, len(wins), batch_size):
                chunk = wins[start : start + batch_size]
                bsz = len(chunk)
                ids_np = np.full((bsz, padded_len), PAD_TOKEN_ID, dtype=np.int64)
                lbl_np = np.full((bsz, padded_len), MLM_IGNORE_INDEX, dtype=np.int64)
                low_np = np.zeros((bsz, padded_len), dtype=bool)
                attn_np = np.zeros((bsz, padded_len), dtype=bool)
                for b, w in enumerate(chunk):
                    ids_np[b, : w.bp] = w.input_ids
                    lbl_np[b, : w.bp] = w.labels
                    low_np[b, : w.bp] = w.is_lowercase
                    attn_np[b, : w.bp] = True

                ids = torch.as_tensor(ids_np, dtype=torch.long, device=device)
                lbl = torch.as_tensor(lbl_np, dtype=torch.long, device=device)
                low = torch.as_tensor(low_np, dtype=torch.bool, device=device)
                attn = torch.as_tensor(attn_np, dtype=torch.bool, device=device)
                with torch.amp.autocast(
                    device_type="cuda", dtype=torch.bfloat16, enabled=(bf16 and use_cuda)
                ):
                    out = runtime(ids, attention_mask=attn, labels=None)

                ce = F.cross_entropy(
                    out.logits.float().reshape(-1, vocab_size),
                    lbl.reshape(-1),
                    ignore_index=MLM_IGNORE_INDEX,
                    reduction="none",
                ).reshape(bsz, padded_len).to(torch.float64)
                masked = (lbl != MLM_IGNORE_INDEX).to(torch.float64)
                only_mask = ((ids == MASK_TOKEN_ID) & (lbl != MLM_IGNORE_INDEX)).to(torch.float64)
                wt = torch.where(
                    low,
                    masked.new_full((), float(repeat_weight)),
                    masked.new_ones(()),
                )
                all_wt = wt * masked
                mask_wt = wt * only_mask
                ex_stratum = torch.stack(
                    [
                        (ce * all_wt).sum(dim=1),
                        all_wt.sum(dim=1),
                        (ce * masked).sum(dim=1),
                        masked.sum(dim=1),
                        (ce * mask_wt).sum(dim=1),
                        mask_wt.sum(dim=1),
                        (ce * only_mask).sum(dim=1),
                        only_mask.sum(dim=1),
                    ],
                    dim=1,
                )
                s_idx = torch.tensor(
                    [s_to_idx[w.stratum] for w in chunk], dtype=torch.long, device=device
                )
                t_idx = torch.tensor(
                    [tier_to_idx[w.homology_tier] for w in chunk],
                    dtype=torch.long,
                    device=device,
                )
                stratum_acc.index_add_(0, s_idx, ex_stratum)
                tier_acc.index_add_(0, t_idx, ex_stratum[:, :4])
        stratum_rows = stratum_acc.cpu().tolist()
        tier_rows = tier_acc.cpu().tolist()
    finally:
        model.train(was_training)
        torch.random.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state(cuda_rng_state, device)

    raw_weights = {
        s: float(PHASE1_STRATA_TOKEN_SHARES[s])
        for s in strata
        if s in PHASE1_STRATA_TOKEN_SHARES and PHASE1_STRATA_TOKEN_SHARES[s] > 0.0
    }
    if len(raw_weights) != num_strata:
        raw_weights = {s: 1.0 / float(num_strata) for s in strata}
    weight_norm = sum(raw_weights.values())
    norm_shares = {s: w / weight_norm for s, w in raw_weights.items()}

    per_stratum_loss: dict[str, float] = {}
    per_stratum_loss_unweighted: dict[str, float] = {}
    total_masked_tokens = 0
    for idx, s in enumerate(strata):
        w_l, w_s, u_l, m_s = stratum_rows[idx][:4]
        total_masked_tokens += round(m_s)
        per_stratum_loss[s] = w_l / w_s if w_s > 0.0 else float("nan")
        per_stratum_loss_unweighted[s] = u_l / m_s if m_s > 0.0 else float("nan")

    phase1_loss = sum(norm_shares[s] * per_stratum_loss[s] for s in strata)
    phase1_loss_unweighted = sum(
        norm_shares[s] * per_stratum_loss_unweighted[s] for s in strata
    )
    macro_loss = sum(per_stratum_loss[s] for s in strata) / float(num_strata)
    macro_loss_unweighted = sum(per_stratum_loss_unweighted[s] for s in strata) / float(num_strata)

    tier_loss: dict[str, float] = {}
    tier_loss_unweighted: dict[str, float] = {}
    for idx, tier in enumerate(HOMOLOGY_TIERS):
        w_l, w_s, u_l, m_s = tier_rows[idx]
        if w_s > 0.0:
            tier_loss[tier] = w_l / w_s
        if m_s > 0.0:
            tier_loss_unweighted[tier] = u_l / m_s

    def _weighted_col(num_i: int, den_i: int) -> float:
        tot = 0.0
        wn = 0.0
        for idx, s in enumerate(strata):
            if stratum_rows[idx][den_i] > 0.0:
                w = norm_shares[s]
                tot += w * (stratum_rows[idx][num_i] / stratum_rows[idx][den_i])
                wn += w
        return tot / wn if wn > 0.0 else float("nan")

    report = ValidationReport(
        phase1_loss=phase1_loss,
        phase1_loss_unweighted=phase1_loss_unweighted,
        macro_loss=macro_loss,
        macro_loss_unweighted=macro_loss_unweighted,
        per_stratum_loss=per_stratum_loss,
        per_stratum_loss_unweighted=per_stratum_loss_unweighted,
        tier_loss=tier_loss,
        tier_loss_unweighted=tier_loss_unweighted,
        num_windows=len(dataset.windows),
        num_masked_tokens=total_masked_tokens,
        duration=time.perf_counter() - t0,
        repeat_weight=float(repeat_weight),
    )
    mask_split = {
        "all_10_1": _weighted_col(0, 1),
        "all_1_1": _weighted_col(2, 3),
        "mask_only_10_1": _weighted_col(4, 5),
        "mask_only_1_1": _weighted_col(6, 7),
    }
    return report, mask_split
