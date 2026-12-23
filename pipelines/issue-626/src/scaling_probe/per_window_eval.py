"""Per-window decontaminated MLM evaluation and exact stratified paired standard errors."""

import math
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from marin_dna.backends.distributed import ParallelMesh
from marin_dna.backends.engine import BiMamba2MoeRuntime
from marin_dna.models.bimamba_moe.tokenization import MLM_IGNORE_INDEX
from marin_dna.training.validation import (
    DecontamValidationDataset,
    MaskedValidationWindow,
    ValidationReport,
    _collate_padded_eval_batch,
    eval_alignment_for_model,
    padded_length_for_window,
)
from marin_dna.training.validation_config import (
    HOMOLOGY_TIERS,
    PHASE1_STRATA_TOKEN_SHARES,
)

_TIER_TO_IDX = {tier: idx for idx, tier in enumerate(HOMOLOGY_TIERS)}


@dataclass(frozen=True)
class PerWindowEvalStats:
    """Compact per-window MLM loss numerators and denominators for exact paired SE."""

    window_ids: np.ndarray  # int64 [N]
    stratum_indices: np.ndarray  # int16 [N]
    strata: tuple[str, ...]
    weighted_loss_sum: np.ndarray  # float64 [N]
    weight_sum: np.ndarray  # float64 [N]
    unweighted_loss_sum: np.ndarray  # float64 [N]
    masked_count: np.ndarray  # float64 [N]
    repeat_weight: float

    def save_npz(self, path: Path) -> None:
        """Persist compact float32/int64 arrays to a compressed .npz file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            window_ids=self.window_ids.astype(np.int64, copy=False),
            stratum_indices=self.stratum_indices.astype(np.int16, copy=False),
            strata=np.asarray(self.strata, dtype=str),
            weighted_loss_sum=self.weighted_loss_sum.astype(np.float32, copy=False),
            weight_sum=self.weight_sum.astype(np.float32, copy=False),
            unweighted_loss_sum=self.unweighted_loss_sum.astype(np.float32, copy=False),
            masked_count=self.masked_count.astype(np.int32, copy=False),
            repeat_weight=np.asarray([self.repeat_weight], dtype=np.float64),
        )

    @classmethod
    def load_npz(cls, path: Path) -> "PerWindowEvalStats":
        """Load per-window loss vectors from .npz."""
        with np.load(path, allow_pickle=False) as data:
            return cls(
                window_ids=np.asarray(data["window_ids"], dtype=np.int64),
                stratum_indices=np.asarray(data["stratum_indices"], dtype=np.int16),
                strata=tuple(str(s) for s in data["strata"].tolist()),
                weighted_loss_sum=np.asarray(data["weighted_loss_sum"], dtype=np.float64),
                weight_sum=np.asarray(data["weight_sum"], dtype=np.float64),
                unweighted_loss_sum=np.asarray(
                    data["unweighted_loss_sum"], dtype=np.float64
                ),
                masked_count=np.asarray(data["masked_count"], dtype=np.float64),
                repeat_weight=float(data["repeat_weight"][0]),
            )


@dataclass(frozen=True)
class PairedComparison:
    """Exact stratified paired difference (loss_a - loss_b) and paired standard error."""

    loss_a: float
    loss_b: float
    delta: float  # loss_a - loss_b
    se: float
    z_score: float
    num_windows: int
    per_stratum_delta: dict[str, float]
    per_stratum_se: dict[str, float]


def _resolve_norm_shares(
    strata: tuple[str, ...],
    stratum_token_shares: dict[str, float] | None = None,
) -> dict[str, float]:
    shares_source = (
        stratum_token_shares
        if stratum_token_shares is not None
        else PHASE1_STRATA_TOKEN_SHARES
    )
    raw: dict[str, float] = {}
    for stratum in strata:
        if stratum in shares_source and shares_source[stratum] > 0.0:
            raw[stratum] = float(shares_source[stratum])
    if len(raw) != len(strata):
        raw = {s: 1.0 / float(len(strata)) for s in strata}
    norm = sum(raw.values())
    return {s: w / norm for s, w in raw.items()}


def compute_stratified_paired_se(
    stats_a: PerWindowEvalStats,
    stats_b: PerWindowEvalStats,
    *,
    unweighted: bool = False,
    stratum_token_shares: dict[str, float] | None = None,
) -> PairedComparison:
    """Compute exact stratified ratio-estimator paired SE across fixed-mask windows.

    For each stratum ``s`` with ``n_s`` windows, fixed window weights ``W_i``,
    and per-window paired loss differences ``dL_i = L_i(A) - L_i(B)``:
        Delta_s = sum(dL_i) / sum(W_i)
        Var(Delta_s) = (n_s / (n_s - 1)) * sum((dL_i - Delta_s * W_i)^2) / (sum(W_i)^2)
    And across independent strata weighted by Phase 1 token shares ``p_s``:
        Delta = sum_s p_s * Delta_s
        SE(Delta) = sqrt(sum_s p_s^2 * Var(Delta_s)).
    """
    if stats_a.strata != stats_b.strata:
        raise ValueError(
            f"Strata mismatch in paired SE: {stats_a.strata} != {stats_b.strata}"
        )
    if not np.array_equal(stats_a.window_ids, stats_b.window_ids):
        raise ValueError("window_ids mismatch between paired evaluation vectors")
    if not np.array_equal(stats_a.stratum_indices, stats_b.stratum_indices):
        raise ValueError("stratum_indices mismatch between paired evaluation vectors")

    loss_a_vec = stats_a.unweighted_loss_sum if unweighted else stats_a.weighted_loss_sum
    loss_b_vec = stats_b.unweighted_loss_sum if unweighted else stats_b.weighted_loss_sum
    weight_a = stats_a.masked_count if unweighted else stats_a.weight_sum
    weight_b = stats_b.masked_count if unweighted else stats_b.weight_sum

    if not np.allclose(weight_a, weight_b, rtol=1e-4, atol=1e-5):
        raise ValueError("Paired evaluation weights differ (masks are not aligned)")

    norm_shares = _resolve_norm_shares(stats_a.strata, stratum_token_shares)
    total_loss_a = 0.0
    total_loss_b = 0.0
    total_delta = 0.0
    total_var = 0.0
    per_stratum_delta: dict[str, float] = {}
    per_stratum_se: dict[str, float] = {}

    for s_idx, stratum in enumerate(stats_a.strata):
        mask = stats_a.stratum_indices == s_idx
        w = weight_a[mask]
        la = loss_a_vec[mask]
        lb = loss_b_vec[mask]
        w_sum = float(w.sum())
        if w_sum <= 0.0:
            raise ValueError(f"Stratum {stratum!r} has zero total evaluation weight")
        dl = la - lb
        mu_a = float(la.sum()) / w_sum
        mu_b = float(lb.sum()) / w_sum
        delta_s = float(dl.sum()) / w_sum

        n_s = int(mask.sum())
        if n_s > 1:
            resid = dl - delta_s * w
            var_s = (float(n_s) / float(n_s - 1)) * float(np.dot(resid, resid)) / (
                w_sum * w_sum
            )
        else:
            var_s = 0.0

        p_s = norm_shares[stratum]
        total_loss_a += p_s * mu_a
        total_loss_b += p_s * mu_b
        total_delta += p_s * delta_s
        total_var += (p_s * p_s) * var_s
        per_stratum_delta[stratum] = delta_s
        per_stratum_se[stratum] = math.sqrt(max(var_s, 0.0))

    se = math.sqrt(max(total_var, 0.0))
    if se > 0.0:
        z_score = abs(total_delta) / se
    elif total_delta == 0.0:
        z_score = 0.0
    else:
        z_score = float("inf")
    return PairedComparison(
        loss_a=total_loss_a,
        loss_b=total_loss_b,
        delta=total_delta,
        se=se,
        z_score=z_score,
        num_windows=len(stats_a.window_ids),
        per_stratum_delta=per_stratum_delta,
        per_stratum_se=per_stratum_se,
    )


@torch.no_grad()
def evaluate_per_window_mlm(
    runtime: BiMamba2MoeRuntime,
    dataset: DecontamValidationDataset,
    *,
    repeat_weight: float = 0.1,
    batch_size: int = 16,
    bf16: bool = True,
    parallel_mesh: ParallelMesh | None = None,
    device: torch.device | None = None,
    stratum_token_shares: dict[str, float] | None = None,
    on_progress: Callable[[], None] | None = None,
) -> tuple[ValidationReport, PerWindowEvalStats]:
    """Evaluate fixed-mask MLM losses and return exact per-window statistics across all windows."""
    t0 = time.perf_counter()
    model = runtime.model
    if device is None:
        first_p = next(model.parameters())
        device = (
            first_p.to_local().device if hasattr(first_p, "to_local") else first_p.device
        )
    use_cuda = device.type == "cuda"

    was_training = model.training
    cpu_rng_state = torch.random.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state(device) if use_cuda else None

    dp_size = parallel_mesh.config.dp if parallel_mesh is not None else 1
    dp_rank = parallel_mesh.dp_rank if parallel_mesh is not None else 0
    cp_size = parallel_mesh.config.cp if parallel_mesh is not None else 1
    cp_rank = parallel_mesh.cp_rank if parallel_mesh is not None else 0
    chunk_size = int(model.config.chunk_size)
    align = eval_alignment_for_model(chunk_size=chunk_size, cp_size=cp_size)
    vocab_size = int(model.config.vocab_size)

    ordered_windows = sorted(dataset.windows, key=lambda w: (w.stratum, w.window_id))
    num_windows = len(ordered_windows)
    wid_to_pos: dict[tuple[str, int], int] = {}
    for pos, w in enumerate(ordered_windows):
        key = (w.stratum, w.window_id)
        if key in wid_to_pos:
            raise ValueError(f"Duplicate validation window key {key!r}")
        wid_to_pos[key] = pos
    strata = dataset.strata
    stratum_to_idx = {s: idx for idx, s in enumerate(strata)}

    # Per-window stats: [weighted_loss_sum, weight_sum, unweighted_loss_sum, masked_count]
    win_acc = torch.zeros((num_windows, 4), dtype=torch.float64, device=device)
    tier_acc = torch.zeros((len(HOMOLOGY_TIERS), 4), dtype=torch.float64, device=device)

    buckets: dict[int, list[MaskedValidationWindow]] = defaultdict(list)
    for win in ordered_windows:
        buckets[padded_length_for_window(win.bp, align=align)].append(win)

    model.eval()
    try:
        for padded_len in sorted(buckets.keys()):
            bucket_windows = buckets[padded_len]
            per_step_global = dp_size * batch_size
            num_steps = math.ceil(len(bucket_windows) / per_step_global)
            total_slots = num_steps * per_step_global

            padded_items: list[tuple[MaskedValidationWindow, bool]] = [
                (w, True) for w in bucket_windows
            ]
            while len(padded_items) < total_slots:
                padded_items.append((bucket_windows[-1], False))

            local_seq = padded_len // cp_size
            s0 = cp_rank * local_seq
            s1 = s0 + local_seq

            for step_idx in range(num_steps):
                base = step_idx * per_step_global + dp_rank * batch_size
                rank_items = padded_items[base : base + batch_size]
                ids_np, lbl_np, lower_np, attn_np, real_np = _collate_padded_eval_batch(
                    rank_items, padded_len=padded_len
                )
                local_ids = torch.as_tensor(
                    ids_np[:, s0:s1], dtype=torch.long, device=device
                )
                local_lbl = torch.as_tensor(
                    lbl_np[:, s0:s1], dtype=torch.long, device=device
                )
                local_lower = torch.as_tensor(
                    lower_np[:, s0:s1], dtype=torch.bool, device=device
                )
                local_attn = torch.as_tensor(
                    attn_np[:, s0:s1], dtype=torch.bool, device=device
                )
                real_t = torch.as_tensor(real_np, dtype=torch.float64, device=device)

                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=(bf16 and use_cuda),
                ):
                    out = runtime(local_ids, attention_mask=local_attn, labels=None)

                ce = F.cross_entropy(
                    out.logits.float().reshape(-1, vocab_size),
                    local_lbl.reshape(-1),
                    ignore_index=MLM_IGNORE_INDEX,
                    reduction="none",
                ).reshape(batch_size, local_seq)

                masked = (local_lbl != MLM_IGNORE_INDEX).to(torch.float64)
                weights = (
                    torch.where(
                        local_lower,
                        masked.new_full((), float(repeat_weight)),
                        masked.new_ones(()),
                    )
                    * masked
                )
                ce_f64 = ce.to(torch.float64)

                ex_stats = torch.stack(
                    [
                        (ce_f64 * weights).sum(dim=1) * real_t,
                        weights.sum(dim=1) * real_t,
                        (ce_f64 * masked).sum(dim=1) * real_t,
                        masked.sum(dim=1) * real_t,
                    ],
                    dim=1,
                )

                w_indices = torch.tensor(
                    [wid_to_pos[(w.stratum, w.window_id)] for w, _ in rank_items],
                    dtype=torch.long,
                    device=device,
                )
                t_indices = torch.tensor(
                    [_TIER_TO_IDX[w.homology_tier] for w, _ in rank_items],
                    dtype=torch.long,
                    device=device,
                )
                win_acc.index_add_(0, w_indices, ex_stats)
                tier_acc.index_add_(0, t_indices, ex_stats)
                if on_progress is not None:
                    on_progress()

        if parallel_mesh is not None and parallel_mesh.config.world_size > 1:
            dist.all_reduce(win_acc, op=dist.ReduceOp.SUM, group=parallel_mesh.dp_cp_group)
            dist.all_reduce(tier_acc, op=dist.ReduceOp.SUM, group=parallel_mesh.dp_cp_group)

        win_np = win_acc.cpu().numpy()
        tier_rows = tier_acc.cpu().tolist()
    finally:
        for mod in model.modules():
            reshard_fn = getattr(mod, "reshard", None)
            if callable(reshard_fn):
                reshard_fn()
        model.train(was_training)
        torch.random.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state(cuda_rng_state, device)

    window_ids = np.asarray([w.window_id for w in ordered_windows], dtype=np.int64)
    stratum_indices = np.asarray(
        [stratum_to_idx[w.stratum] for w in ordered_windows], dtype=np.int16
    )

    per_stratum_loss: dict[str, float] = {}
    per_stratum_loss_unweighted: dict[str, float] = {}
    total_masked_tokens = 0
    for s_idx, stratum in enumerate(strata):
        mask = stratum_indices == s_idx
        w_loss = float(win_np[mask, 0].sum())
        w_sum = float(win_np[mask, 1].sum())
        u_loss = float(win_np[mask, 2].sum())
        m_sum = float(win_np[mask, 3].sum())
        total_masked_tokens += round(m_sum)
        per_stratum_loss[stratum] = w_loss / w_sum if w_sum > 0.0 else float("nan")
        per_stratum_loss_unweighted[stratum] = (
            u_loss / m_sum if m_sum > 0.0 else float("nan")
        )

    norm_shares = _resolve_norm_shares(strata, stratum_token_shares)
    phase1_loss = sum(norm_shares[s] * per_stratum_loss[s] for s in strata)
    phase1_loss_unweighted = sum(
        norm_shares[s] * per_stratum_loss_unweighted[s] for s in strata
    )
    macro_loss = sum(per_stratum_loss[s] for s in strata) / float(len(strata))
    macro_loss_unweighted = sum(per_stratum_loss_unweighted[s] for s in strata) / float(
        len(strata)
    )

    tier_loss: dict[str, float] = {}
    tier_loss_unweighted: dict[str, float] = {}
    for idx, tier in enumerate(HOMOLOGY_TIERS):
        w_loss, w_sum, u_loss, m_sum = tier_rows[idx]
        if w_sum > 0.0:
            tier_loss[tier] = w_loss / w_sum
        if m_sum > 0.0:
            tier_loss_unweighted[tier] = u_loss / m_sum

    report = ValidationReport(
        phase1_loss=phase1_loss,
        phase1_loss_unweighted=phase1_loss_unweighted,
        macro_loss=macro_loss,
        macro_loss_unweighted=macro_loss_unweighted,
        per_stratum_loss=per_stratum_loss,
        per_stratum_loss_unweighted=per_stratum_loss_unweighted,
        tier_loss=tier_loss,
        tier_loss_unweighted=tier_loss_unweighted,
        num_windows=num_windows,
        num_masked_tokens=total_masked_tokens,
        duration=time.perf_counter() - t0,
        repeat_weight=float(repeat_weight),
    )
    stats = PerWindowEvalStats(
        window_ids=window_ids,
        stratum_indices=stratum_indices,
        strata=strata,
        weighted_loss_sum=win_np[:, 0].copy(),
        weight_sum=win_np[:, 1].copy(),
        unweighted_loss_sum=win_np[:, 2].copy(),
        masked_count=win_np[:, 3].copy(),
        repeat_weight=float(repeat_weight),
    )
    return report, stats
