"""DNA and genomics-specific sanity checks (4.1 through 4.4)."""

import math
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from marin_dna.backends.engine import BiMamba2MoeRuntime
from marin_dna.models.bimamba_moe.tokenization import (
    BASE_A_ID,
    BASE_C_ID,
    BASE_G_ID,
    BASE_N_ID,
    BASE_T_ID,
    EOS_TOKEN_ID,
    MASK_TOKEN_ID,
    MLM_IGNORE_INDEX,
    PAD_TOKEN_ID,
    STITCH_TOKEN_ID,
    VOCAB_SIZE,
    apply_bert_mlm_mask,
)
from marin_dna.training.data import SequentialParquetSampler
from marin_dna.training.optimizers import (
    MarinHyperballOptimizer,
    clip_grad_norm_with_stats_distributed,
)
from marin_dna.training.validation import (
    DecontamValidationDataset,
    MaskedValidationWindow,
    eval_alignment_for_model,
    padded_length_for_window,
)

from sanity_checks.config import (
    BOUNDARY_LOGIT_RATIO_MAX,
    BOUNDARY_SPECIAL_PROB_MAX,
    BOUNDARY_WINDOW_BP,
    PHASE1_WEIGHTS,
    PINNED_REPEAT_WEIGHT,
    PINNED_SEED,
    PINNED_SEQ_LEN,
    RC_NEAR_FULL_MIN_BP,
    RC_SHORT_PADDED_STRATA,
    RC_SYM_AGG_DIFF_MAX,
    RC_SYM_PROB_CORR_MIN,
    RC_SYM_SLICE_DIFF_MAX,
    REF_HIDDEN_SIZE,
    SOFTMASK_0P1_GAP_MIN,
    SOFTMASK_1P0_GAP_ABS_MAX,
    SOFTMASK_LOG_MATCH_TOL,
    SOFTMASK_UPPER_CROSS_CE,
    CheckReceipt,
    build_muonh_config,
)
from sanity_checks.runtime_helpers import (
    apply_qb_from_stats,
    build_gpu_model_and_runtime,
)
from sanity_checks.scorecard import compute_check_4_1_receipt

# Complement lookup table on token IDs (preserves special tokens and N).
_COMPLEMENT_ID = np.arange(VOCAB_SIZE, dtype=np.int64)
_COMPLEMENT_ID[BASE_A_ID] = BASE_T_ID
_COMPLEMENT_ID[BASE_T_ID] = BASE_A_ID
_COMPLEMENT_ID[BASE_C_ID] = BASE_G_ID
_COMPLEMENT_ID[BASE_G_ID] = BASE_C_ID


def mirror_masked_window_rc(
    input_ids: np.ndarray,
    labels: np.ndarray,
    is_lowercase: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mirror a masked window to its reverse-complement with aligned masked positions."""
    rev_ids = _COMPLEMENT_ID[input_ids[::-1].astype(np.int64)].copy()
    rev_lower = is_lowercase[::-1].copy()
    raw_rev_lbl = labels[::-1].astype(np.int64)
    active = raw_rev_lbl != MLM_IGNORE_INDEX
    rev_lbl = np.full(raw_rev_lbl.shape, MLM_IGNORE_INDEX, dtype=np.int64)
    rev_lbl[active] = _COMPLEMENT_ID[raw_rev_lbl[active]]
    return rev_ids, rev_lbl, rev_lower


def _token_ids_to_acgt_idx(ids: np.ndarray) -> np.ndarray:
    """Map A/C/G/T token IDs (5..8) to 0..3 and everything else to -1."""
    out = np.full(ids.shape, -1, dtype=np.int8)
    valid = (ids >= BASE_A_ID) & (ids <= BASE_T_ID)
    out[valid] = (ids[valid] - BASE_A_ID).astype(np.int8)
    return out


class EmpiricalKmerMarkov:
    """Vectorized empirical left-context Markov model for orders 0 (1-mer), 2 (3-mer), 5 (6-mer)."""

    def __init__(self, *, order: int, alpha: float = 0.5) -> None:
        if order < 0 or order > 7:
            raise ValueError(f"order must be in [0, 7], got {order}")
        self.order = order
        self.alpha = float(alpha)
        self.counts = np.zeros((4**order, 4), dtype=np.float64)
        self.n_count = 0.0
        self.total_nuc_count = 0.0
        self._probs: np.ndarray | None = None
        self._p_n: float = 1e-6

    def update(self, seq_ids: np.ndarray) -> None:
        """Accumulate counts from a 1D or 2D array of token IDs (forward strand)."""
        arr = seq_ids[None, :] if seq_ids.ndim == 1 else seq_ids
        acgt = _token_ids_to_acgt_idx(arr)
        is_n = arr == BASE_N_ID
        self.n_count += float(is_n.sum())
        self.total_nuc_count += float(((arr >= BASE_A_ID) & (arr <= BASE_N_ID)).sum())

        bsz, seq_len = acgt.shape
        if self.order == 0:
            valid = acgt >= 0
            vals = acgt[valid].astype(np.int64)
            if vals.size:
                self.counts[0] += np.bincount(vals, minlength=4)
            return

        if seq_len <= self.order:
            return
        # Build rolling base-4 context index and validity mask across sequence positions.
        k = self.order
        ctx = np.zeros((bsz, seq_len - k), dtype=np.int64)
        valid = acgt[:, k:] >= 0
        for offset in range(k):
            col = acgt[:, offset : seq_len - k + offset]
            valid &= col >= 0
            ctx = (ctx << 2) | np.where(col >= 0, col.astype(np.int64), 0)
        targets = acgt[:, k:]
        if not np.any(valid):
            return
        flat_idx = (ctx[valid] << 2) | targets[valid].astype(np.int64)
        self.counts += np.bincount(flat_idx, minlength=(4**k) * 4).reshape(4**k, 4)

    def finalize(self) -> None:
        """Convert raw counts into smoothed conditional probabilities."""
        smoothed = self.counts + self.alpha
        row_sums = smoothed.sum(axis=1, keepdims=True)
        self._probs = smoothed / row_sums
        if self.total_nuc_count > 0.0:
            self._p_n = max(1e-6, min(0.5, (self.n_count + self.alpha) / (self.total_nuc_count + 5.0 * self.alpha)))

    def score_window(
        self,
        orig_ids: np.ndarray,
        input_ids: np.ndarray,
        labels: np.ndarray,
        is_lowercase: np.ndarray,
        *,
        repeat_weight: float,
        unigram_fallback: "EmpiricalKmerMarkov | None" = None,
    ) -> tuple[float, float, float, float, float, float, float, float]:
        """Return (all_w_loss, all_w_sum, all_u_loss, all_m_sum, mask_w_loss, mask_w_sum, mask_u_loss, mask_m_sum)."""
        assert self._probs is not None
        active_pos = np.nonzero(labels != MLM_IGNORE_INDEX)[0]
        if active_pos.size == 0:
            return (0.0,) * 8

        acgt = _token_ids_to_acgt_idx(orig_ids)
        lbl_acgt = _token_ids_to_acgt_idx(labels[active_pos])
        k = self.order
        log_p_acgt_scale = math.log(max(1e-9, 1.0 - self._p_n))
        log_p_n = math.log(self._p_n)

        all_w_loss = all_w_sum = all_u_loss = all_m_sum = 0.0
        mask_w_loss = mask_w_sum = mask_u_loss = mask_m_sum = 0.0

        for idx_i, pos in enumerate(active_pos):
            tgt = int(lbl_acgt[idx_i])
            if tgt < 0:
                nll = -log_p_n
            else:
                prob_row: np.ndarray
                if k == 0:
                    prob_row = self._probs[0]
                elif pos < k:
                    prob_row = (
                        unigram_fallback._probs[0]
                        if (unigram_fallback is not None and unigram_fallback._probs is not None)
                        else np.full(4, 0.25)
                    )
                else:
                    ctx_slice = acgt[pos - k : pos]
                    if np.any(ctx_slice < 0):
                        prob_row = (
                            unigram_fallback._probs[0]
                            if (unigram_fallback is not None and unigram_fallback._probs is not None)
                            else np.full(4, 0.25)
                        )
                    else:
                        ctx_code = 0
                        for c_val in ctx_slice:
                            ctx_code = (ctx_code << 2) | int(c_val)
                        prob_row = self._probs[ctx_code]
                nll = -(math.log(max(1e-12, float(prob_row[tgt]))) + log_p_acgt_scale)

            w = float(repeat_weight) if bool(is_lowercase[pos]) else 1.0
            all_w_loss += nll * w
            all_w_sum += w
            all_u_loss += nll
            all_m_sum += 1.0
            if int(input_ids[pos]) == MASK_TOKEN_ID:
                mask_w_loss += nll * w
                mask_w_sum += w
                mask_u_loss += nll
                mask_m_sum += 1.0

        return (
            all_w_loss,
            all_w_sum,
            all_u_loss,
            all_m_sum,
            mask_w_loss,
            mask_w_sum,
            mask_u_loss,
            mask_m_sum,
        )


def fit_kmer_baselines(
    *,
    sampler: SequentialParquetSampler,
    num_steps: int,
    batch_size: int,
) -> dict[str, EmpiricalKmerMarkov]:
    """Fit 1-mer, 3-mer, and 6-mer empirical Markov models on forward+RC training windows."""
    models = {
        "1mer": EmpiricalKmerMarkov(order=0, alpha=0.5),
        "3mer": EmpiricalKmerMarkov(order=2, alpha=0.5),
        "6mer": EmpiricalKmerMarkov(order=5, alpha=0.5),
    }
    # Sample raw unmasked windows (rc_prob=0, mask_prob=0) and accumulate both strands explicitly.
    for step in range(num_steps):
        batch = sampler.sample_batch(step, range(batch_size))
        fwd = batch.input_ids
        rc = _COMPLEMENT_ID[fwd[:, ::-1]]
        for m in models.values():
            m.update(fwd)
            m.update(rc)
    for m in models.values():
        m.finalize()
    return models


def evaluate_kmer_baselines_on_val(
    models: dict[str, EmpiricalKmerMarkov],
    val_dataset: DecontamValidationDataset,
    *,
    repeat_weight: float = PINNED_REPEAT_WEIGHT,
) -> dict[str, dict[str, float]]:
    """Evaluate 1/3/6-mer baselines on exact fixed masked positions of decontam-v1."""
    unigram = models["1mer"]
    results: dict[str, dict[str, float]] = {}
    for name, model in models.items():
        # [all_w_loss, all_w_sum, all_u_loss, all_m_sum, mask_w_loss, mask_w_sum, mask_u_loss, mask_m_sum]
        by_stratum: dict[str, np.ndarray] = {s: np.zeros(8, dtype=np.float64) for s in val_dataset.strata}
        for win in val_dataset.windows:
            orig_ids = np.where(win.labels != MLM_IGNORE_INDEX, win.labels, win.input_ids).astype(np.int64)
            stats = model.score_window(
                orig_ids,
                win.input_ids.astype(np.int64),
                win.labels.astype(np.int64),
                win.is_lowercase,
                repeat_weight=repeat_weight,
                unigram_fallback=unigram,
            )
            by_stratum[win.stratum] += np.asarray(stats, dtype=np.float64)

        def _weighted_metric(
            num_idx: int,
            den_idx: int,
            *,
            strata_acc: dict[str, np.ndarray] = by_stratum,
        ) -> float:
            acc = 0.0
            norm = 0.0
            for s in val_dataset.strata:
                arr = strata_acc[s]
                if arr[den_idx] > 0.0:
                    w = PHASE1_WEIGHTS[s]
                    acc += w * (arr[num_idx] / arr[den_idx])
                    norm += w
            return acc / norm if norm > 0.0 else float("nan")

        results[name] = {
            "all_10_1": _weighted_metric(0, 1),
            "all_1_1": _weighted_metric(2, 3),
            "mask_only_10_1": _weighted_metric(4, 5),
            "mask_only_1_1": _weighted_metric(6, 7),
        }
    return results


@torch.no_grad()
def evaluate_model_mask_split_on_val(
    runtime: BiMamba2MoeRuntime,
    val_dataset: DecontamValidationDataset,
    *,
    repeat_weight: float = PINNED_REPEAT_WEIGHT,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate model on decontam-v1 separating <mask>-only vs full 80/10/10 and 10:1 vs 1:1."""
    device = torch.device("cuda")
    model = runtime.model
    align = eval_alignment_for_model(chunk_size=int(model.config.chunk_size), cp_size=1)
    vocab_size = int(model.config.vocab_size)
    strata = val_dataset.strata
    s_to_idx = {s: i for i, s in enumerate(strata)}
    # [all_w_l, all_w_s, all_u_l, all_m_s, mask_w_l, mask_w_s, mask_u_l, mask_m_s]
    acc = torch.zeros((len(strata), 8), dtype=torch.float64, device=device)

    buckets: dict[int, list[MaskedValidationWindow]] = defaultdict(list)
    for win in val_dataset.windows:
        buckets[padded_length_for_window(win.bp, align=align)].append(win)

    model.eval()
    for padded_len in sorted(buckets):
        wins = buckets[padded_len]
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
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = runtime(ids, attention_mask=attn, labels=None)
            ce = F.cross_entropy(
                out.logits.float().reshape(-1, vocab_size),
                lbl.reshape(-1),
                ignore_index=MLM_IGNORE_INDEX,
                reduction="none",
            ).reshape(bsz, padded_len).to(torch.float64)
            masked = (lbl != MLM_IGNORE_INDEX).to(torch.float64)
            only_mask = ((ids == MASK_TOKEN_ID) & (lbl != MLM_IGNORE_INDEX)).to(torch.float64)
            wt = torch.where(low, torch.full_like(masked, float(repeat_weight)), torch.ones_like(masked))
            ex_stats = torch.stack(
                [
                    (ce * wt * masked).sum(dim=1),
                    (wt * masked).sum(dim=1),
                    (ce * masked).sum(dim=1),
                    masked.sum(dim=1),
                    (ce * wt * only_mask).sum(dim=1),
                    (wt * only_mask).sum(dim=1),
                    (ce * only_mask).sum(dim=1),
                    only_mask.sum(dim=1),
                ],
                dim=1,
            )
            s_idx = torch.tensor([s_to_idx[w.stratum] for w in chunk], dtype=torch.long, device=device)
            acc.index_add_(0, s_idx, ex_stats)

    rows = acc.cpu().tolist()
    def _w(num_i: int, den_i: int) -> float:
        tot = 0.0
        wn = 0.0
        for i, s in enumerate(strata):
            if rows[i][den_i] > 0.0:
                w = PHASE1_WEIGHTS[s]
                tot += w * (rows[i][num_i] / rows[i][den_i])
                wn += w
        return tot / wn if wn > 0.0 else float("nan")

    return {
        "all_10_1": _w(0, 1),
        "all_1_1": _w(2, 3),
        "mask_only_10_1": _w(4, 5),
        "mask_only_1_1": _w(6, 7),
    }


def run_check_4_1(
    runtime: BiMamba2MoeRuntime,
    val_dataset: DecontamValidationDataset,
    *,
    train_prefix: str,
    fit_steps: int = 1000,
    fit_batch_size: int = 32,
    cache_dir: str | None = None,
    model_eval: dict[str, Any] | None = None,
) -> CheckReceipt:
    """4.1 Dumb biological Markov baselines (1/3/6-mer) vs. short real-DNA run."""
    from marin_dna.training.data import PrefetchingParquetLoader, load_dataset_manifest

    manifest = load_dataset_manifest(
        train_prefix, require_phase1_strata=True, require_pinned_export=False
    )
    kmer_models = {
        "1mer": EmpiricalKmerMarkov(order=0, alpha=0.5),
        "3mer": EmpiricalKmerMarkov(order=2, alpha=0.5),
        "6mer": EmpiricalKmerMarkov(order=5, alpha=0.5),
    }
    loader = PrefetchingParquetLoader(
        manifest.shards,
        start_step=0,
        end_step=fit_steps,
        global_batch_size=fit_batch_size,
        sample_indices=range(fit_batch_size),
        seed=PINNED_SEED,
        seq_len=PINNED_SEQ_LEN,
        mask_prob=0.0,
        rc_prob=0.0,
        validate_schema=True,
        num_workers=4,
        prefetch_steps=16,
        local_cache_dir=cache_dir,
        use_subprocess=True,
    )
    try:
        for step in range(fit_steps):
            batch = loader.next_batch(step)
            fwd = batch.input_ids
            rc = _COMPLEMENT_ID[fwd[:, ::-1]]
            for m in kmer_models.values():
                m.update(fwd)
                m.update(rc)
    finally:
        loader.close()
    for m in kmer_models.values():
        m.finalize()

    kmer_eval = evaluate_kmer_baselines_on_val(kmer_models, val_dataset)
    resolved_model_eval = (
        model_eval
        if model_eval is not None
        else evaluate_model_mask_split_on_val(runtime, val_dataset)
    )
    receipt = compute_check_4_1_receipt(resolved_model_eval, kmer_eval)
    receipt.metrics["fit_windows"] = fit_steps * fit_batch_size
    receipt.metrics["fit_bp"] = fit_steps * fit_batch_size * PINNED_SEQ_LEN
    return receipt


@dataclass
class StreamingPearson:
    """Streaming exact Pearson correlation accumulator in float64."""

    n: float = 0.0
    sx: float = 0.0
    sy: float = 0.0
    sxx: float = 0.0
    syy: float = 0.0
    sxy: float = 0.0

    def update(self, px: torch.Tensor, py: torch.Tensor) -> None:
        """Accumulate paired 1D tensors of matching length."""
        xf = px.to(torch.float64)
        yf = py.to(torch.float64)
        self.n += float(xf.numel())
        self.sx += float(xf.sum().item())
        self.sy += float(yf.sum().item())
        self.sxx += float((xf * xf).sum().item())
        self.syy += float((yf * yf).sum().item())
        self.sxy += float((xf * yf).sum().item())

    def value(self) -> float:
        """Return Pearson r, or 0.0 when either input has zero variance."""
        num = self.n * self.sxy - self.sx * self.sy
        den = math.sqrt(
            max(0.0, self.n * self.sxx - self.sx * self.sx)
            * max(0.0, self.n * self.syy - self.sy * self.sy)
        )
        return num / den if den > 0.0 else 0.0


@torch.no_grad()
def run_check_4_2(
    runtime: BiMamba2MoeRuntime,
    val_dataset: DecontamValidationDataset,
    *,
    batch_size: int = 16,
) -> CheckReceipt:
    """4.2 Reverse-complement symmetry on decontam-v1 with exact mirrored masked positions."""
    device = torch.device("cuda")
    model = runtime.model
    align = eval_alignment_for_model(chunk_size=int(model.config.chunk_size), cp_size=1)
    vocab_size = int(model.config.vocab_size)
    strata = val_dataset.strata
    s_to_idx = {s: i for i, s in enumerate(strata)}
    # [fwd_w_loss, fwd_w_sum, rc_w_loss, rc_w_sum, fwd_u_loss, rc_u_loss, m_count]
    stratum_acc = torch.zeros((len(strata), 7), dtype=torch.float64, device=device)
    # Streaming Pearson correlation accumulators on {A,C,G,T} probabilities per slice.
    corr_all = StreamingPearson()
    corr_short = StreamingPearson()
    corr_nf = StreamingPearson()

    # Near-full (~8 kb) slice accumulator.
    nf_acc = torch.zeros(7, dtype=torch.float64, device=device)

    buckets: dict[int, list[MaskedValidationWindow]] = defaultdict(list)
    for win in val_dataset.windows:
        buckets[padded_length_for_window(win.bp, align=align)].append(win)

    acgt_fwd_idx = torch.tensor([BASE_A_ID, BASE_C_ID, BASE_G_ID, BASE_T_ID], device=device)
    acgt_rc_idx = torch.tensor([BASE_T_ID, BASE_G_ID, BASE_C_ID, BASE_A_ID], device=device)

    model.eval()
    for padded_len in sorted(buckets):
        wins = buckets[padded_len]
        for start in range(0, len(wins), batch_size):
            chunk = wins[start : start + batch_size]
            bsz = len(chunk)
            f_ids = np.full((bsz, padded_len), PAD_TOKEN_ID, dtype=np.int64)
            f_lbl = np.full((bsz, padded_len), MLM_IGNORE_INDEX, dtype=np.int64)
            f_low = np.zeros((bsz, padded_len), dtype=bool)
            r_ids = np.full((bsz, padded_len), PAD_TOKEN_ID, dtype=np.int64)
            r_lbl = np.full((bsz, padded_len), MLM_IGNORE_INDEX, dtype=np.int64)
            r_low = np.zeros((bsz, padded_len), dtype=bool)
            attn = np.zeros((bsz, padded_len), dtype=bool)
            is_nf = np.zeros(bsz, dtype=bool)

            for b, w in enumerate(chunk):
                ri, rl, rw = mirror_masked_window_rc(w.input_ids, w.labels, w.is_lowercase)
                f_ids[b, : w.bp] = w.input_ids
                f_lbl[b, : w.bp] = w.labels
                f_low[b, : w.bp] = w.is_lowercase
                r_ids[b, : w.bp] = ri
                r_lbl[b, : w.bp] = rl
                r_low[b, : w.bp] = rw
                attn[b, : w.bp] = True
                is_nf[b] = w.bp >= RC_NEAR_FULL_MIN_BP

            f_ids_t = torch.as_tensor(f_ids, dtype=torch.long, device=device)
            f_lbl_t = torch.as_tensor(f_lbl, dtype=torch.long, device=device)
            f_low_t = torch.as_tensor(f_low, dtype=torch.bool, device=device)
            r_ids_t = torch.as_tensor(r_ids, dtype=torch.long, device=device)
            r_lbl_t = torch.as_tensor(r_lbl, dtype=torch.long, device=device)
            r_low_t = torch.as_tensor(r_low, dtype=torch.bool, device=device)
            attn_t = torch.as_tensor(attn, dtype=torch.bool, device=device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                f_out = runtime(f_ids_t, attention_mask=attn_t, labels=None)
                r_out = runtime(r_ids_t, attention_mask=attn_t, labels=None)

            f_logits = f_out.logits.float()
            r_logits = r_out.logits.float()
            f_ce = F.cross_entropy(
                f_logits.reshape(-1, vocab_size),
                f_lbl_t.reshape(-1),
                ignore_index=MLM_IGNORE_INDEX,
                reduction="none",
            ).reshape(bsz, padded_len).to(torch.float64)
            r_ce = F.cross_entropy(
                r_logits.reshape(-1, vocab_size),
                r_lbl_t.reshape(-1),
                ignore_index=MLM_IGNORE_INDEX,
                reduction="none",
            ).reshape(bsz, padded_len).to(torch.float64)

            f_mask = (f_lbl_t != MLM_IGNORE_INDEX).to(torch.float64)
            r_mask = (r_lbl_t != MLM_IGNORE_INDEX).to(torch.float64)
            f_wt = torch.where(f_low_t, torch.full_like(f_mask, PINNED_REPEAT_WEIGHT), torch.ones_like(f_mask)) * f_mask
            r_wt = torch.where(r_low_t, torch.full_like(r_mask, PINNED_REPEAT_WEIGHT), torch.ones_like(r_mask)) * r_mask

            ex = torch.stack(
                [
                    (f_ce * f_wt).sum(dim=1),
                    f_wt.sum(dim=1),
                    (r_ce * r_wt).sum(dim=1),
                    r_wt.sum(dim=1),
                    (f_ce * f_mask).sum(dim=1),
                    (r_ce * r_mask).sum(dim=1),
                    f_mask.sum(dim=1),
                ],
                dim=1,
            )
            s_idx = torch.tensor([s_to_idx[w.stratum] for w in chunk], dtype=torch.long, device=device)
            stratum_acc.index_add_(0, s_idx, ex)
            nf_t = torch.as_tensor(is_nf, dtype=torch.bool, device=device)
            if bool(nf_t.any().item()):
                nf_acc += ex[nf_t].sum(dim=0)

            # Align masked forward probabilities with mirrored RC complement probabilities.
            f_probs = torch.softmax(f_logits, dim=-1)
            r_probs = torch.softmax(r_logits, dim=-1)
            for b, w in enumerate(chunk):
                pos = torch.nonzero(f_lbl_t[b, : w.bp] != MLM_IGNORE_INDEX, as_tuple=False).squeeze(-1)
                if pos.numel() == 0:
                    continue
                rc_pos = (w.bp - 1) - pos
                px = f_probs[b, pos][:, acgt_fwd_idx].reshape(-1)
                py = r_probs[b, rc_pos][:, acgt_rc_idx].reshape(-1)
                corr_all.update(px, py)
                if w.stratum in RC_SHORT_PADDED_STRATA:
                    corr_short.update(px, py)
                if bool(is_nf[b]):
                    corr_nf.update(px, py)

    pearson_r = corr_all.value()
    short_pearson_r = corr_short.value()
    nf_pearson_r = corr_nf.value()

    rows = stratum_acc.cpu().tolist()
    per_stratum: dict[str, dict[str, float]] = {}
    agg_fwd = agg_rc = agg_w = 0.0
    short_fwd_num = short_fwd_den = short_rc_num = short_rc_den = 0.0
    for i, s in enumerate(strata):
        fw_l, fw_s, rc_l, rc_s, fu_l, ru_l, m_s = rows[i]
        ce_f = fw_l / fw_s if fw_s > 0.0 else float("nan")
        ce_r = rc_l / rc_s if rc_s > 0.0 else float("nan")
        per_stratum[s] = {
            "fwd_ce_10_1": ce_f,
            "rc_ce_10_1": ce_r,
            "abs_diff_10_1": abs(ce_f - ce_r),
            "fwd_ce_1_1": fu_l / m_s if m_s > 0.0 else float("nan"),
            "rc_ce_1_1": ru_l / m_s if m_s > 0.0 else float("nan"),
            "masked_tokens": round(m_s),
        }
        w_s = PHASE1_WEIGHTS[s]
        agg_fwd += w_s * ce_f
        agg_rc += w_s * ce_r
        agg_w += w_s
        if s in RC_SHORT_PADDED_STRATA:
            short_fwd_num += w_s * ce_f
            short_fwd_den += w_s
            short_rc_num += w_s * ce_r
            short_rc_den += w_s

    agg_fwd /= agg_w
    agg_rc /= agg_w
    agg_diff = abs(agg_fwd - agg_rc)

    short_fwd = short_fwd_num / short_fwd_den if short_fwd_den > 0.0 else float("nan")
    short_rc = short_rc_num / short_rc_den if short_rc_den > 0.0 else float("nan")
    short_diff = abs(short_fwd - short_rc)

    nf_cpu = nf_acc.cpu().tolist()
    nf_fwd = nf_cpu[0] / nf_cpu[1] if nf_cpu[1] > 0.0 else float("nan")
    nf_rc = nf_cpu[2] / nf_cpu[3] if nf_cpu[3] > 0.0 else float("nan")
    nf_diff = abs(nf_fwd - nf_rc)

    passed = (
        agg_diff <= RC_SYM_AGG_DIFF_MAX
        and short_diff <= RC_SYM_SLICE_DIFF_MAX
        and nf_diff <= RC_SYM_SLICE_DIFF_MAX
        and pearson_r >= RC_SYM_PROB_CORR_MIN
    )
    return CheckReceipt(
        check_id="4.2",
        title="RC symmetry (decontam-v1)",
        passed=passed,
        summary=(
            f"all: {agg_fwd:.5f}/{agg_rc:.5f} (|Δ|={agg_diff:.5f}, r={pearson_r:.5f}); "
            f"short: |Δ|={short_diff:.5f} (r={short_pearson_r:.5f}); "
            f"near8k: |Δ|={nf_diff:.5f} (r={nf_pearson_r:.5f})"
        ),
        thresholds={
            "agg_abs_diff_max": RC_SYM_AGG_DIFF_MAX,
            "slice_abs_diff_max": RC_SYM_SLICE_DIFF_MAX,
            "prob_pearson_r_min": RC_SYM_PROB_CORR_MIN,
            "short_padded_strata": ",".join(RC_SHORT_PADDED_STRATA),
            "near_full_min_bp": RC_NEAR_FULL_MIN_BP,
        },
        metrics={
            "all_phase1_weighted": {
                "fwd_ce": agg_fwd,
                "rc_ce": agg_rc,
                "abs_diff": agg_diff,
                "prob_pearson_r": pearson_r,
            },
            "short_padded": {
                "fwd_ce": short_fwd,
                "rc_ce": short_rc,
                "abs_diff": short_diff,
                "prob_pearson_r": short_pearson_r,
            },
            "near_full_8k": {
                "fwd_ce": nf_fwd,
                "rc_ce": nf_rc,
                "abs_diff": nf_diff,
                "masked_tokens": round(nf_cpu[6]),
                "prob_pearson_r": nf_pearson_r,
            },
            "prob_pearson_r": pearson_r,
            "per_stratum": per_stratum,
        },
    )


def run_check_4_3() -> CheckReceipt:
    """4.3 Softmask (10:1) optimization effect on a controlled mixed-case single batch."""
    device = torch.device("cuda")
    bsz = 4
    seq_len = PINNED_SEQ_LEN
    rng = np.random.default_rng(PINNED_SEED + 43)
    raw_ids = rng.integers(BASE_A_ID, BASE_T_ID + 1, size=(bsz, seq_len), dtype=np.int64)
    # Exact 50/50 split: first half of each sequence uppercase, second half lowercase.
    is_lower = np.zeros((bsz, seq_len), dtype=bool)
    is_lower[:, seq_len // 2 :] = True
    masked = apply_bert_mlm_mask(raw_ids, is_lower, rng=rng, mask_prob=0.15, rc_prob=0.0)

    ids_t = torch.as_tensor(masked.input_ids, dtype=torch.long, device=device)
    lbl_t = torch.as_tensor(masked.labels, dtype=torch.long, device=device)
    low_t = torch.as_tensor(masked.is_lowercase, dtype=torch.bool, device=device)

    def _run_rw(rw: float, *, max_steps: int) -> list[dict[str, float]]:
        model, runtime, _cfg = build_gpu_model_and_runtime(hidden_size=REF_HIDDEN_SIZE, seed=PINNED_SEED + 43)
        opt_cfg = replace(
            build_muonh_config(muonh_lr=0.005, tokens_per_batch=bsz * seq_len),
            adam_lr=0.003,
        )
        opt = MarinHyperballOptimizer(model.named_parameters(), opt_cfg)
        traj: list[dict[str, float]] = []
        model.train()
        for step in range(1, max_steps + 1):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = runtime(
                    ids_t,
                    attention_mask=None,
                    labels=lbl_t,
                    is_lowercase=low_t,
                    repeat_weight=rw,
                )
            assert out.loss is not None and out.moe_stats is not None
            assert runtime.last_local_loss_sum is not None
            assert runtime.last_local_unweighted_loss_sum is not None
            with torch.no_grad():
                logits_f = out.logits.detach().float()
                ce = F.cross_entropy(
                    logits_f.reshape(-1, VOCAB_SIZE),
                    lbl_t.reshape(-1),
                    ignore_index=MLM_IGNORE_INDEX,
                    reduction="none",
                ).reshape(bsz, seq_len).to(torch.float64)
                m = lbl_t != MLM_IGNORE_INDEX
                upper_m = m & (~low_t)
                lower_m = m & low_t
                ce_u = float(ce[upper_m].mean().item())
                ce_l = float(ce[lower_m].mean().item())
                wt = torch.where(low_t, torch.full_like(ce, rw), torch.ones_like(ce)) * m.to(torch.float64)
                exact_w = float((ce * wt).sum().item() / wt.sum().item())
                exact_1 = float(ce[m].mean().item())
                logged_w = float(runtime.last_local_loss_sum.item() / wt.sum().item())
                logged_1 = float(runtime.last_local_unweighted_loss_sum.item() / m.sum().item())
                traj.append(
                    {
                        "step": float(step),
                        "ce_upper": ce_u,
                        "ce_lower": ce_l,
                        "gap_lower_minus_upper": ce_l - ce_u,
                        "logged_weighted_err": abs(logged_w - exact_w),
                        "logged_unweighted_err": abs(logged_1 - exact_1),
                    }
                )
            out.loss.backward()
            clip_grad_norm_with_stats_distributed(model.named_parameters(), opt_cfg.max_grad_norm)
            opt.step()
            apply_qb_from_stats(model, out.moe_stats)
        del model, runtime, opt
        torch.cuda.empty_cache()
        return traj

    max_steps = 300
    traj_01 = _run_rw(0.1, max_steps=max_steps)
    cross_idx = next(
        (i for i, row in enumerate(traj_01) if row["ce_upper"] <= SOFTMASK_UPPER_CROSS_CE),
        None,
    )
    if cross_idx is None:
        cross_idx = len(traj_01) - 1
        crossed = False
    else:
        crossed = True
    cross_step = int(traj_01[cross_idx]["step"])
    traj_10 = _run_rw(1.0, max_steps=cross_step)

    row_01 = traj_01[cross_idx]
    row_10 = traj_10[cross_idx]
    max_log_err = max(
        max(r["logged_weighted_err"] for r in traj_01),
        max(r["logged_unweighted_err"] for r in traj_01),
        max(r["logged_weighted_err"] for r in traj_10),
        max(r["logged_unweighted_err"] for r in traj_10),
    )
    passed = (
        crossed
        and row_01["gap_lower_minus_upper"] >= SOFTMASK_0P1_GAP_MIN
        and abs(row_10["gap_lower_minus_upper"]) <= SOFTMASK_1P0_GAP_ABS_MAX
        and max_log_err <= SOFTMASK_LOG_MATCH_TOL
    )
    return CheckReceipt(
        check_id="4.3",
        title="Softmask 10:1 mixed-case effect",
        passed=passed,
        summary=(
            f"t*={cross_step} (crossed={crossed}): rw=0.1 gap={row_01['gap_lower_minus_upper']:+.4f} "
            f"(U={row_01['ce_upper']:.4f}, L={row_01['ce_lower']:.4f}); "
            f"rw=1.0 gap={row_10['gap_lower_minus_upper']:+.4f}; max_log_err={max_log_err:.2e}"
        ),
        thresholds={
            "upper_cross_ce": SOFTMASK_UPPER_CROSS_CE,
            "gap_0p1_min": SOFTMASK_0P1_GAP_MIN,
            "gap_1p0_abs_max": SOFTMASK_1P0_GAP_ABS_MAX,
            "log_match_tol": SOFTMASK_LOG_MATCH_TOL,
        },
        metrics={
            "cross_step": cross_step,
            "crossed": crossed,
            "at_cross_rw_0p1": row_01,
            "at_cross_rw_1p0": row_10,
            "max_log_match_err": max_log_err,
            "traj_0p1_sampled": [r for i, r in enumerate(traj_01) if i % 10 == 0 or i == cross_idx],
            "traj_1p0_sampled": [r for i, r in enumerate(traj_10) if i % 10 == 0 or i == cross_idx],
        },
    )


def _dilate_mask_1d(mask: np.ndarray, radius: int) -> np.ndarray:
    """Return boolean mask True at positions within ±radius (inclusive) of any True in mask."""
    bsz, seq_len = mask.shape
    out = np.zeros_like(mask, dtype=bool)
    if not np.any(mask):
        return out
    cs = np.zeros((bsz, seq_len + 1), dtype=np.int32)
    cs[:, 1:] = np.cumsum(mask.astype(np.int32), axis=1)
    idx = np.arange(seq_len)
    lo = np.maximum(0, idx - radius)
    hi = np.minimum(seq_len, idx + radius + 1)
    out = (cs[:, hi] - cs[:, lo]) > 0
    return out


def evaluate_check_4_4_pass(
    *,
    nan_inf_count: int,
    near_stitch_count: int,
    near_eos_count: int,
    stitch_ratio: float,
    eos_ratio: float,
    mean_special_prob: float,
) -> bool:
    """Return True iff boundary check 4.4 passes non-vacuously against frozen thresholds."""
    return (
        nan_inf_count == 0
        and near_stitch_count > 0
        and near_eos_count > 0
        and stitch_ratio <= BOUNDARY_LOGIT_RATIO_MAX
        and eos_ratio <= BOUNDARY_LOGIT_RATIO_MAX
        and mean_special_prob <= BOUNDARY_SPECIAL_PROB_MAX
    )


@torch.no_grad()
def run_check_4_4(
    runtime: BiMamba2MoeRuntime,
    val_dataset: DecontamValidationDataset,
    *,
    train_prefix: str,
    scan_batches: int = 32,
    batch_size: int = 16,
    cache_dir: str | None = None,
) -> CheckReceipt:
    """4.4 <stitch>, <eos>, and N boundary sanity + special-token probability mass on decontam-v1."""
    from marin_dna.training.data import load_dataset_manifest

    device = torch.device("cuda")
    model = runtime.model
    model.eval()
    manifest = load_dataset_manifest(
        train_prefix, require_phase1_strata=True, require_pinned_export=False
    )
    sampler = SequentialParquetSampler(
        manifest.shards,
        global_batch_size=batch_size,
        seed=PINNED_SEED + 44,
        seq_len=PINNED_SEQ_LEN,
        mask_prob=0.15,
        rc_prob=0.5,
        validate_schema=True,
        local_cache_dir=cache_dir,
    )

    buckets = ("near_stitch", "near_eos", "near_n", "interior")
    ce_sum = {b: 0.0 for b in buckets}
    ce_cnt = {b: 0 for b in buckets}
    max_abs_logit = {b: 0.0 for b in buckets}
    tok_cnt = {b: 0 for b in buckets}
    nan_inf_count = 0

    try:
        for step in range(scan_batches):
            batch = sampler.sample_batch(step, range(batch_size))
            orig = np.where(batch.labels != MLM_IGNORE_INDEX, batch.labels, batch.input_ids)
            is_stitch = orig == STITCH_TOKEN_ID
            is_eos = orig == EOS_TOKEN_ID
            is_n = orig == BASE_N_ID
            near_stitch = _dilate_mask_1d(is_stitch, BOUNDARY_WINDOW_BP) & (~is_stitch)
            near_eos = _dilate_mask_1d(is_eos, BOUNDARY_WINDOW_BP) & (~is_eos)
            near_n = _dilate_mask_1d(is_n, BOUNDARY_WINDOW_BP) & (~is_n)
            interior = ~(
                _dilate_mask_1d(is_stitch | is_eos | is_n, BOUNDARY_WINDOW_BP)
            )
            masks_np = {
                "near_stitch": near_stitch,
                "near_eos": near_eos,
                "near_n": near_n,
                "interior": interior,
            }

            ids = torch.as_tensor(batch.input_ids, dtype=torch.long, device=device)
            lbl = torch.as_tensor(batch.labels, dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = runtime(ids, attention_mask=None, labels=None)
            logits = out.logits.detach().float()
            nan_inf_count += int((~torch.isfinite(logits)).sum().item())
            ce = F.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE),
                lbl.reshape(-1),
                ignore_index=MLM_IGNORE_INDEX,
                reduction="none",
            ).reshape(batch_size, PINNED_SEQ_LEN)
            pos_max_abs = logits.abs().amax(dim=-1)
            lbl_valid = lbl != MLM_IGNORE_INDEX

            for name in buckets:
                m_t = torch.as_tensor(masks_np[name], dtype=torch.bool, device=device)
                n_pos = int(m_t.sum().item())
                if n_pos > 0:
                    tok_cnt[name] += n_pos
                    max_abs_logit[name] = max(
                        max_abs_logit[name], float(pos_max_abs[m_t].max().item())
                    )
                mm = m_t & lbl_valid
                n_m = int(mm.sum().item())
                if n_m > 0:
                    ce_sum[name] += float(ce[mm].to(torch.float64).sum().item())
                    ce_cnt[name] += n_m
    finally:
        sampler.close()

    # Check mean predicted probability mass on <stitch>, <eos>, and reserved (>=10)
    # across ALL delimiter-free decontam-v1 windows.
    clean_wins = [
        w
        for w in val_dataset.windows
        if not np.any((w.input_ids == STITCH_TOKEN_ID) | (w.input_ids == EOS_TOKEN_ID))
    ]
    align = eval_alignment_for_model(chunk_size=int(model.config.chunk_size), cp_size=1)
    by_len: dict[int, list[MaskedValidationWindow]] = defaultdict(list)
    for w in clean_wins:
        by_len[padded_length_for_window(w.bp, align=align)].append(w)

    special_prob_sum = 0.0
    special_tok_cnt = 0
    for padded_len in sorted(by_len):
        wins = by_len[padded_len]
        for start in range(0, len(wins), batch_size):
            chunk = wins[start : start + batch_size]
            bsz = len(chunk)
            ids_np = np.full((bsz, padded_len), PAD_TOKEN_ID, dtype=np.int64)
            lbl_np = np.full((bsz, padded_len), MLM_IGNORE_INDEX, dtype=np.int64)
            attn_np = np.zeros((bsz, padded_len), dtype=bool)
            for b, w in enumerate(chunk):
                ids_np[b, : w.bp] = w.input_ids
                lbl_np[b, : w.bp] = w.labels
                attn_np[b, : w.bp] = True
            ids = torch.as_tensor(ids_np, dtype=torch.long, device=device)
            lbl = torch.as_tensor(lbl_np, dtype=torch.long, device=device)
            attn = torch.as_tensor(attn_np, dtype=torch.bool, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = runtime(ids, attention_mask=attn, labels=None)
            logits = out.logits.detach().float()
            nan_inf_count += int((~torch.isfinite(logits)).sum().item())
            probs = torch.softmax(logits, dim=-1)
            bad_mass = probs[..., STITCH_TOKEN_ID] + probs[..., EOS_TOKEN_ID] + probs[..., 10:].sum(dim=-1)
            masked = lbl != MLM_IGNORE_INDEX
            special_prob_sum += float(bad_mass[masked].to(torch.float64).sum().item())
            special_tok_cnt += int(masked.sum().item())

    mean_special_prob = special_prob_sum / float(special_tok_cnt) if special_tok_cnt > 0 else float("nan")
    interior_max = max_abs_logit["interior"]
    stitch_ratio = max_abs_logit["near_stitch"] / interior_max if interior_max > 0.0 else float("inf")
    eos_ratio = max_abs_logit["near_eos"] / interior_max if interior_max > 0.0 else float("inf")
    n_ratio = max_abs_logit["near_n"] / interior_max if interior_max > 0.0 else float("inf")

    bucket_metrics = {
        name: {
            "masked_ce": (ce_sum[name] / float(ce_cnt[name])) if ce_cnt[name] > 0 else None,
            "masked_tokens": ce_cnt[name],
            "total_positions": tok_cnt[name],
            "max_abs_logit": max_abs_logit[name],
            "logit_ratio_vs_interior": (
                max_abs_logit[name] / interior_max if interior_max > 0.0 else None
            ),
        }
        for name in buckets
    }
    passed = evaluate_check_4_4_pass(
        nan_inf_count=nan_inf_count,
        near_stitch_count=tok_cnt["near_stitch"],
        near_eos_count=tok_cnt["near_eos"],
        stitch_ratio=stitch_ratio,
        eos_ratio=eos_ratio,
        mean_special_prob=mean_special_prob,
    )
    return CheckReceipt(
        check_id="4.4",
        title="<stitch>, <eos>, and N boundary sanity",
        passed=passed,
        summary=(
            f"stitch_ratio={stitch_ratio:.3f}x, eos_ratio={eos_ratio:.3f}x, "
            f"n_ratio={n_ratio:.3f}x, special_prob={mean_special_prob:.2e}, nan_inf={nan_inf_count}"
        ),
        thresholds={
            "boundary_window_bp": BOUNDARY_WINDOW_BP,
            "logit_ratio_max": BOUNDARY_LOGIT_RATIO_MAX,
            "special_prob_max": BOUNDARY_SPECIAL_PROB_MAX,
            "nan_inf_max": 0,
        },
        metrics={
            "nan_inf_count": nan_inf_count,
            "clean_val_windows_checked": len(clean_wins),
            "clean_val_masked_tokens": special_tok_cnt,
            "mean_special_prob_mass": mean_special_prob,
            "buckets": bucket_metrics,
        },
    )
