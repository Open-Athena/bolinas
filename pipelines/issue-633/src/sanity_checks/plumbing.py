"""Core training and plumbing sanity checks (1.1 through 1.5)."""

from collections import Counter
from typing import Any

import numpy as np
import torch
from marin_dna.models.bimamba_moe.modeling_bimamba_moe import (
    BiMamba2MoeBlock,
    BiMamba2MoeForMaskedLM,
)
from marin_dna.models.bimamba_moe.tokenization import (
    BASE_A_ID,
    BASE_T_ID,
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    MASK_TOKEN_ID,
    MLM_IGNORE_INDEX,
    PAD_TOKEN_ID,
    STITCH_TOKEN_ID,
    apply_bert_mlm_mask,
)
from marin_dna.training.data import (
    SequentialParquetSampler,
    load_dataset_manifest,
)
from marin_dna.training.optimizers import (
    MarinHyperballOptimizer,
    clip_grad_norm_with_stats_distributed,
)
from marin_dna.training.validation import load_decontaminated_validation_dataset
from marin_dna.training.validation_config import ValidationConfig

from sanity_checks.config import (
    AUDIT_ACTION_MASK_TARGET,
    AUDIT_ACTION_RANDOM_TARGET,
    AUDIT_ACTION_TOL,
    AUDIT_ACTION_UNCHANGED_TARGET,
    AUDIT_MASK_RATE_TARGET,
    AUDIT_MASK_RATE_TOL,
    AUDIT_NUM_BATCHES,
    AUDIT_RC_TARGET,
    AUDIT_RC_TOL,
    AUDIT_STRATUM_SHARE_TOL,
    CALIBRATED_MUONH_LR,
    CONST_INPUT_MARGIN,
    CROSS_EXAMPLE_GRAD_MAX,
    IID_ALL_CE_MIN,
    IID_MASK_CE_MIN,
    IID_NONMASK_CE_MIN,
    INIT_CE_MAX,
    INIT_CE_MIN,
    INIT_CE_WIDTH_DIFF_MAX,
    LARGE_INIT_HIDDEN_SIZE,
    LIVENESS_STEPS,
    NOISE_FLOOR_STEPS,
    OVERFIT_801010_ACC_MIN,
    OVERFIT_801010_CE_MAX,
    OVERFIT_801010_MAX_STEPS,
    OVERFIT_FULL_MASK_ACC_MIN,
    OVERFIT_FULL_MASK_CE_MAX,
    OVERFIT_FULL_MASK_MAX_STEPS,
    PHASE1_WEIGHTS,
    PINNED_EVAL_SEED,
    PINNED_GLOBAL_BATCH_SIZE,
    PINNED_MASK_PROB,
    PINNED_RC_PROB,
    PINNED_SEED,
    PINNED_SEQ_LEN,
    PINNED_TRAIN_PREFIX,
    PINNED_VAL_PREFIX,
    REF_HIDDEN_SIZE,
    STRATUM_EXPECTS_LOWERCASE,
    CheckReceipt,
    build_adamh_config,
    build_muonh_config,
    theoretical_step0_ce,
)
from sanity_checks.runtime_helpers import (
    apply_qb_from_stats,
    build_gpu_model_and_runtime,
    compute_masked_ce_and_acc,
)


def compute_unigram_entropy_nats(labels: np.ndarray) -> tuple[float, dict[int, float]]:
    """Compute empirical unigram Shannon entropy H(labels) in nats on active masked tokens."""
    active = labels[labels != MLM_IGNORE_INDEX]
    if active.size == 0:
        return 0.0, {}
    vals, counts = np.unique(active, return_counts=True)
    probs = counts.astype(np.float64) / float(active.size)
    entropy = float(-(probs * np.log(probs)).sum())
    dist = {int(v): float(p) for v, p in zip(vals, probs, strict=True)}
    return entropy, dist


def audit_batch_statistics(
    *,
    input_ids_list: list[np.ndarray],
    labels_list: list[np.ndarray],
    is_lowercase_list: list[np.ndarray],
    is_rc_list: list[np.ndarray],
    stratum_list: list[str],
    window_id_list: list[int],
    expected_stratum_shares: dict[str, float],
) -> dict[str, Any]:
    """Pure-NumPy audit of pre-model MLM batches against all frozen Check 1.5 rules."""
    total_samples = 0
    total_rc = 0
    seen_keys: set[tuple[str, int]] = set()
    duplicate_count = 0
    bad_special_in_labels = 0
    reserved_in_inputs = 0
    reserved_in_labels = 0

    eligible_total = 0
    masked_total = 0
    action_mask_count = 0
    action_random_count = 0
    action_unchanged_count = 0

    stratum_sample_counts: Counter[str] = Counter()
    stratum_tok_counts: Counter[str] = Counter()
    stratum_lower_counts: Counter[str] = Counter()

    special_label_ids = {PAD_TOKEN_ID, MASK_TOKEN_ID, BOS_TOKEN_ID, EOS_TOKEN_ID, STITCH_TOKEN_ID}

    for ids, lbl, lower, rc_arr in zip(
        input_ids_list, labels_list, is_lowercase_list, is_rc_list, strict=True
    ):
        bsz = ids.shape[0]
        total_samples += bsz
        total_rc += int(rc_arr.sum())

        active = lbl != MLM_IGNORE_INDEX
        orig_seq = np.where(active, lbl, ids)
        eligible = orig_seq >= BASE_A_ID
        eligible_total += int(eligible.sum())
        masked_total += int(active.sum())

        active_labels = lbl[active]
        if active_labels.size > 0:
            for sid in special_label_ids:
                bad_special_in_labels += int((active_labels == sid).sum())
            reserved_in_labels += int((active_labels >= 10).sum())

            active_inputs = ids[active]
            is_mask_act = active_inputs == MASK_TOKEN_ID
            is_unchanged_act = (~is_mask_act) & (active_inputs == active_labels)
            is_random_act = (~is_mask_act) & (~is_unchanged_act)
            action_mask_count += int(is_mask_act.sum())
            action_unchanged_count += int(is_unchanged_act.sum())
            action_random_count += int(is_random_act.sum())

        reserved_in_inputs += int((ids >= 10).sum())

        # Per-sample lowercase tracking uses flat stratum/window list appended below.
        _ = lower

    if len(stratum_list) != total_samples or len(window_id_list) != total_samples:
        raise ValueError("stratum_list and window_id_list must match total_samples")

    sample_offset = 0
    for ids, lower in zip(input_ids_list, is_lowercase_list, strict=True):
        for b in range(ids.shape[0]):
            s = stratum_list[sample_offset]
            w = window_id_list[sample_offset]
            sample_offset += 1
            key = (s, w)
            if key in seen_keys:
                duplicate_count += 1
            else:
                seen_keys.add(key)
            stratum_sample_counts[s] += 1
            stratum_tok_counts[s] += int(lower[b].size)
            stratum_lower_counts[s] += int(lower[b].sum())

    mask_rate = float(masked_total) / float(eligible_total) if eligible_total > 0 else 0.0
    action_mask_rate = float(action_mask_count) / float(masked_total) if masked_total > 0 else 0.0
    action_random_rate = (
        float(action_random_count) / float(masked_total) if masked_total > 0 else 0.0
    )
    action_unchanged_rate = (
        float(action_unchanged_count) / float(masked_total) if masked_total > 0 else 0.0
    )
    # Note: 10% random draws uniformly from {A, C, G, T}, so 25% of random replacements collide
    # with the original base (appearing "unchanged" in input==label comparison!).
    # Adjust expected observable unchanged/random shares accordingly!
    # E[obs_random] = 0.10 * 0.75 = 0.075, E[obs_unchanged] = 0.10 + 0.10 * 0.25 = 0.125
    # Wait: verify against N tokens too (if label==N, random A/C/G/T never equals N).
    # We compute the exact collision rate from labels==A/C/G/T directly!
    acgt_masked = 0
    for lbl in labels_list:
        act = lbl[lbl != MLM_IGNORE_INDEX]
        acgt_masked += int(((act >= BASE_A_ID) & (act <= BASE_T_ID)).sum())
    acgt_frac = float(acgt_masked) / float(masked_total) if masked_total > 0 else 1.0
    collision_rate = 0.25 * acgt_frac  # fraction of random replacements that equal original base
    debiased_random_rate = (
        action_random_rate / (1.0 - collision_rate) if collision_rate < 1.0 else 0.0
    )
    debiased_unchanged_rate = action_unchanged_rate - debiased_random_rate * collision_rate

    rc_rate = float(total_rc) / float(total_samples) if total_samples > 0 else 0.0
    total_toks = sum(stratum_tok_counts.values())
    stratum_shares = {
        s: float(stratum_tok_counts[s]) / float(total_toks)
        for s in sorted(expected_stratum_shares)
    }
    stratum_share_diffs = {
        s: stratum_shares[s] - float(expected_stratum_shares[s])
        for s in sorted(expected_stratum_shares)
    }
    max_stratum_share_abs_diff = max(abs(v) for v in stratum_share_diffs.values())
    per_stratum_lowercase_rate = {
        s: (
            float(stratum_lower_counts[s]) / float(stratum_tok_counts[s])
            if stratum_tok_counts[s] > 0
            else 0.0
        )
        for s in sorted(expected_stratum_shares)
    }

    return {
        "total_samples": total_samples,
        "eligible_tokens": eligible_total,
        "masked_tokens": masked_total,
        "bad_special_in_labels": bad_special_in_labels,
        "reserved_in_inputs": reserved_in_inputs,
        "reserved_in_labels": reserved_in_labels,
        "duplicate_stratum_window_keys": duplicate_count,
        "mask_rate": mask_rate,
        "action_mask_rate": action_mask_rate,
        "action_random_rate_raw": action_random_rate,
        "action_unchanged_rate_raw": action_unchanged_rate,
        "action_random_rate_debiased": debiased_random_rate,
        "action_unchanged_rate_debiased": debiased_unchanged_rate,
        "acgt_fraction_of_masked": acgt_frac,
        "rc_rate": rc_rate,
        "stratum_sample_counts": dict(sorted(stratum_sample_counts.items())),
        "stratum_shares": stratum_shares,
        "stratum_share_diffs": stratum_share_diffs,
        "max_stratum_share_abs_diff": max_stratum_share_abs_diff,
        "per_stratum_lowercase_rate": per_stratum_lowercase_rate,
    }


def _load_real_train_sampler(
    *,
    data_prefix: str = PINNED_TRAIN_PREFIX,
    global_batch_size: int = PINNED_GLOBAL_BATCH_SIZE,
    seed: int = PINNED_SEED,
    rc_prob: float = PINNED_RC_PROB,
    mask_prob: float = PINNED_MASK_PROB,
    cache_dir: str | None = None,
) -> SequentialParquetSampler:
    manifest = load_dataset_manifest(
        data_prefix,
        require_phase1_strata=True,
        require_pinned_export=(data_prefix == PINNED_TRAIN_PREFIX),
    )
    return SequentialParquetSampler(
        manifest.shards,
        global_batch_size=global_batch_size,
        seed=seed,
        seq_len=PINNED_SEQ_LEN,
        mask_prob=mask_prob,
        rc_prob=rc_prob,
        validate_schema=True,
        local_cache_dir=cache_dir,
    )


def run_check_1_1(*, cache_dir: str | None = None) -> CheckReceipt:
    """1.1 Loss at initialization at d=384 and d=1024 on a real phase1-300b-8k-v1 batch."""
    sampler = _load_real_train_sampler(global_batch_size=8, cache_dir=cache_dir)
    try:
        batch = sampler.sample_batch(0, range(8))
    finally:
        sampler.close()

    device = torch.device("cuda")
    ids = torch.as_tensor(batch.input_ids, dtype=torch.long, device=device)
    lbl = torch.as_tensor(batch.labels, dtype=torch.long, device=device)

    results: dict[str, Any] = {}
    for d in (REF_HIDDEN_SIZE, LARGE_INIT_HIDDEN_SIZE):
        model, runtime, hf_cfg = build_gpu_model_and_runtime(hidden_size=d, seed=PINNED_SEED)
        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = runtime(ids, attention_mask=None, labels=None)
        logits = out.logits.detach().float()
        finite = bool(torch.isfinite(logits).all().item())
        nan_count = int(torch.isnan(logits).sum().item())
        inf_count = int(torch.isinf(logits).sum().item())
        ce, acc, count = compute_masked_ce_and_acc(logits, lbl)
        logit_var = float(logits[lbl != MLM_IGNORE_INDEX].var(unbiased=False).item())
        results[str(d)] = {
            "hidden_size": d,
            "num_layers": int(hf_cfg.num_hidden_layers),
            "initializer_range": float(hf_cfg.initializer_range),
            "masked_ce": ce,
            "masked_acc": acc,
            "masked_tokens": count,
            "logit_var": logit_var,
            "logit_max_abs": float(logits.abs().max().item()),
            "finite": finite,
            "nan_count": nan_count,
            "inf_count": inf_count,
        }
        del model, runtime, out, logits
        torch.cuda.empty_cache()

    ce_384 = float(results[str(REF_HIDDEN_SIZE)]["masked_ce"])
    ce_1024 = float(results[str(LARGE_INIT_HIDDEN_SIZE)]["masked_ce"])
    width_diff = abs(ce_384 - ce_1024)
    all_finite = bool(results[str(REF_HIDDEN_SIZE)]["finite"]) and bool(
        results[str(LARGE_INIT_HIDDEN_SIZE)]["finite"]
    )
    passed = (
        all_finite
        and (INIT_CE_MIN <= ce_384 <= INIT_CE_MAX)
        and (INIT_CE_MIN <= ce_1024 <= INIT_CE_MAX)
        and (width_diff <= INIT_CE_WIDTH_DIFF_MAX)
    )
    return CheckReceipt(
        check_id="1.1",
        title="Loss at initialization",
        passed=passed,
        summary=(
            f"d384={ce_384:.4f}, d1024={ce_1024:.4f}, abs_diff={width_diff:.4f} "
            f"(theory={theoretical_step0_ce():.4f}), finite={all_finite}"
        ),
        thresholds={
            "ce_min": INIT_CE_MIN,
            "ce_max": INIT_CE_MAX,
            "width_diff_max": INIT_CE_WIDTH_DIFF_MAX,
            "theoretical_ce": theoretical_step0_ce(),
        },
        metrics={"by_width": results, "width_abs_diff": width_diff, "all_finite": all_finite},
    )


def run_check_1_2(*, cache_dir: str | None = None) -> CheckReceipt:
    """1.2 Input-independent (constant <mask>) and i.i.d. uniform noise floor checks."""
    device = torch.device("cuda")
    bsz = 8
    eval_batches = 16
    sampler = _load_real_train_sampler(
        global_batch_size=bsz, seed=PINNED_SEED + 12, cache_dir=cache_dir
    )
    try:
        # Mode (a): constant <mask> input with real phase1-300b-8k-v1 labels.
        model_a, runtime_a, _cfg_a = build_gpu_model_and_runtime(
            hidden_size=REF_HIDDEN_SIZE, seed=PINNED_SEED
        )
        opt_cfg_a = build_muonh_config(tokens_per_batch=bsz * PINNED_SEQ_LEN)
        opt_a = MarinHyperballOptimizer(model_a.named_parameters(), opt_cfg_a)
        const_ids = torch.full((bsz, PINNED_SEQ_LEN), MASK_TOKEN_ID, dtype=torch.long, device=device)

        model_a.train()
        train_losses_a: list[float] = []
        for step in range(NOISE_FLOOR_STEPS):
            batch = sampler.sample_batch(step, range(bsz))
            lbl = torch.as_tensor(batch.labels, dtype=torch.long, device=device)
            opt_a.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = runtime_a(const_ids, attention_mask=None, labels=lbl)
            assert out.loss is not None and out.moe_stats is not None
            out.loss.backward()
            clip_grad_norm_with_stats_distributed(model_a.named_parameters(), opt_cfg_a.max_grad_norm)
            opt_a.step()
            apply_qb_from_stats(model_a, out.moe_stats)
            train_losses_a.append(float(out.loss.detach().float().item()))

        model_a.eval()
        eval_labels_all: list[np.ndarray] = []
        ce_sum_a = 0.0
        tok_cnt_a = 0
        with torch.no_grad():
            for e_idx in range(eval_batches):
                batch = sampler.sample_batch(NOISE_FLOOR_STEPS + e_idx, range(bsz))
                eval_labels_all.append(batch.labels)
                lbl = torch.as_tensor(batch.labels, dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = runtime_a(const_ids, attention_mask=None, labels=None)
                ce, _acc, cnt = compute_masked_ce_and_acc(out.logits, lbl)
                ce_sum_a += ce * cnt
                tok_cnt_a += cnt
        eval_ce_a = ce_sum_a / float(tok_cnt_a)
        h_unigram, label_dist = compute_unigram_entropy_nats(np.concatenate(eval_labels_all, axis=0))
        del model_a, runtime_a, opt_a
        torch.cuda.empty_cache()
    finally:
        sampler.close()

    # Mode (b): pure i.i.d. uniform {A, C, G, T} under live 15% BERT 80/10/10 masking.
    rng = np.random.default_rng(PINNED_EVAL_SEED + 12)
    model_b, runtime_b, _cfg_b = build_gpu_model_and_runtime(
        hidden_size=REF_HIDDEN_SIZE, seed=PINNED_SEED + 1
    )
    opt_cfg_b = build_muonh_config(tokens_per_batch=bsz * PINNED_SEQ_LEN)
    opt_b = MarinHyperballOptimizer(model_b.named_parameters(), opt_cfg_b)

    model_b.train()
    train_losses_b: list[float] = []
    for _step in range(NOISE_FLOOR_STEPS):
        raw_ids = rng.integers(BASE_A_ID, BASE_T_ID + 1, size=(bsz, PINNED_SEQ_LEN), dtype=np.int64)
        raw_lower = np.zeros_like(raw_ids, dtype=bool)
        masked = apply_bert_mlm_mask(raw_ids, raw_lower, rng=rng, mask_prob=PINNED_MASK_PROB, rc_prob=0.5)
        ids = torch.as_tensor(masked.input_ids, dtype=torch.long, device=device)
        lbl = torch.as_tensor(masked.labels, dtype=torch.long, device=device)
        opt_b.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = runtime_b(ids, attention_mask=None, labels=lbl)
        assert out.loss is not None and out.moe_stats is not None
        out.loss.backward()
        clip_grad_norm_with_stats_distributed(model_b.named_parameters(), opt_cfg_b.max_grad_norm)
        opt_b.step()
        apply_qb_from_stats(model_b, out.moe_stats)
        train_losses_b.append(float(out.loss.detach().float().item()))

    model_b.eval()
    mask_ce_sum = 0.0
    mask_cnt = 0
    nonmask_ce_sum = 0.0
    nonmask_cnt = 0
    all_ce_sum = 0.0
    all_cnt = 0
    with torch.no_grad():
        for _ in range(eval_batches):
            raw_ids = rng.integers(BASE_A_ID, BASE_T_ID + 1, size=(bsz, PINNED_SEQ_LEN), dtype=np.int64)
            raw_lower = np.zeros_like(raw_ids, dtype=bool)
            masked = apply_bert_mlm_mask(raw_ids, raw_lower, rng=rng, mask_prob=PINNED_MASK_PROB, rc_prob=0.5)
            ids = torch.as_tensor(masked.input_ids, dtype=torch.long, device=device)
            lbl = torch.as_tensor(masked.labels, dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = runtime_b(ids, attention_mask=None, labels=None)
            is_mask_tok = ids == MASK_TOKEN_ID
            ce_m, _acc_m, cnt_m = compute_masked_ce_and_acc(out.logits, lbl, mask_subset=is_mask_tok)
            ce_nm, _acc_nm, cnt_nm = compute_masked_ce_and_acc(out.logits, lbl, mask_subset=~is_mask_tok)
            ce_all, _acc_a, cnt_a = compute_masked_ce_and_acc(out.logits, lbl)
            mask_ce_sum += ce_m * cnt_m
            mask_cnt += cnt_m
            nonmask_ce_sum += ce_nm * cnt_nm
            nonmask_cnt += cnt_nm
            all_ce_sum += ce_all * cnt_a
            all_cnt += cnt_a

    iid_mask_ce = mask_ce_sum / float(mask_cnt)
    iid_nonmask_ce = nonmask_ce_sum / float(nonmask_cnt)
    iid_all_ce = all_ce_sum / float(all_cnt)
    del model_b, runtime_b, opt_b
    torch.cuda.empty_cache()

    pass_const = eval_ce_a >= (h_unigram - CONST_INPUT_MARGIN)
    pass_iid_mask = iid_mask_ce >= IID_MASK_CE_MIN
    pass_iid_nonmask = iid_nonmask_ce >= IID_NONMASK_CE_MIN
    pass_iid_all = iid_all_ce >= IID_ALL_CE_MIN
    passed = pass_const and pass_iid_mask and pass_iid_nonmask and pass_iid_all

    return CheckReceipt(
        check_id="1.2",
        title="Input-independent & i.i.d. noise floor",
        passed=passed,
        summary=(
            f"const={eval_ce_a:.4f} (H={h_unigram:.4f}); "
            f"iid_mask={iid_mask_ce:.4f}, iid_nonmask={iid_nonmask_ce:.4f}, iid_all={iid_all_ce:.4f}"
        ),
        thresholds={
            "const_margin_below_h": CONST_INPUT_MARGIN,
            "iid_mask_ce_min": IID_MASK_CE_MIN,
            "iid_nonmask_ce_min": IID_NONMASK_CE_MIN,
            "iid_all_ce_min": IID_ALL_CE_MIN,
        },
        metrics={
            "constant_input": {
                "eval_ce": eval_ce_a,
                "h_unigram_nats": h_unigram,
                "margin_vs_h": eval_ce_a - h_unigram,
                "eval_masked_tokens": tok_cnt_a,
                "label_distribution": {str(k): v for k, v in label_dist.items()},
                "train_loss_start": train_losses_a[0],
                "train_loss_final": train_losses_a[-1],
                "passed": pass_const,
            },
            "iid_uniform": {
                "eval_mask_ce": iid_mask_ce,
                "eval_mask_tokens": mask_cnt,
                "eval_nonmask_ce": iid_nonmask_ce,
                "eval_nonmask_tokens": nonmask_cnt,
                "eval_all_ce": iid_all_ce,
                "eval_all_tokens": all_cnt,
                "train_loss_start": train_losses_b[0],
                "train_loss_final": train_losses_b[-1],
                "passed_mask": pass_iid_mask,
                "passed_nonmask": pass_iid_nonmask,
                "passed_all": pass_iid_all,
            },
        },
    )


def _run_single_overfit(
    *,
    ids: torch.Tensor,
    lbl: torch.Tensor,
    opt_kind: str,
    max_steps: int,
    target_ce: float,
    target_acc: float,
    seed: int,
) -> dict[str, Any]:
    model, runtime, _cfg = build_gpu_model_and_runtime(hidden_size=REF_HIDDEN_SIZE, seed=seed)
    if opt_kind == "muonh":
        opt_cfg = build_muonh_config(muonh_lr=0.005, tokens_per_batch=int(ids.numel()))
        # Give unconstrained embeddings/norms a responsive overfit step size too.
        opt_cfg = build_muonh_config(muonh_lr=0.005, tokens_per_batch=int(ids.numel()))
        from dataclasses import replace

        opt_cfg = replace(opt_cfg, adam_lr=0.003)
    else:
        opt_cfg = build_adamh_config(adamh_lr=0.003, tokens_per_batch=int(ids.numel()))
    opt = MarinHyperballOptimizer(model.named_parameters(), opt_cfg)

    model.train()
    best_ce = float("inf")
    best_acc = 0.0
    reached_step: int | None = None
    final_ce = float("inf")
    final_acc = 0.0
    curve: list[dict[str, float]] = []

    for step in range(1, max_steps + 1):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = runtime(ids, attention_mask=None, labels=lbl)
        assert out.loss is not None and out.moe_stats is not None
        ce, acc, _cnt = compute_masked_ce_and_acc(out.logits, lbl)
        final_ce = ce
        final_acc = acc
        best_ce = min(best_ce, ce)
        best_acc = max(best_acc, acc)
        if step == 1 or step % 25 == 0 or (ce <= target_ce and acc >= target_acc):
            curve.append({"step": float(step), "ce": ce, "acc": acc})
        if ce <= target_ce and acc >= target_acc:
            reached_step = step
            break
        out.loss.backward()
        clip_grad_norm_with_stats_distributed(model.named_parameters(), opt_cfg.max_grad_norm)
        opt.step()
        apply_qb_from_stats(model, out.moe_stats)

    del model, runtime, opt
    torch.cuda.empty_cache()
    return {
        "optimizer": opt_kind,
        "lr": float(opt_cfg.learning_rate),
        "adam_lr": float(opt_cfg.adam_lr),
        "max_steps": max_steps,
        "reached_step": reached_step,
        "final_ce": final_ce,
        "final_acc": final_acc,
        "best_ce": best_ce,
        "best_acc": best_acc,
        "passed": reached_step is not None,
        "curve": curve,
    }


def run_check_1_3(*, cache_dir: str | None = None) -> CheckReceipt:
    """1.3 Single-batch overfit for MuonH and AdamH (100% <mask> and 80/10/10)."""
    bsz = 4
    sampler = _load_real_train_sampler(
        global_batch_size=bsz, seed=PINNED_SEED + 13, rc_prob=0.0, cache_dir=cache_dir
    )
    try:
        batch_801010 = sampler.sample_batch(0, range(bsz))
    finally:
        sampler.close()

    # Build exact 100% <mask> variant on the same underlying bases and masked positions.
    full_mask_ids = np.array(batch_801010.input_ids, copy=True)
    full_mask_ids[batch_801010.labels != MLM_IGNORE_INDEX] = MASK_TOKEN_ID

    device = torch.device("cuda")
    ids_full = torch.as_tensor(full_mask_ids, dtype=torch.long, device=device)
    ids_8010 = torch.as_tensor(batch_801010.input_ids, dtype=torch.long, device=device)
    lbl = torch.as_tensor(batch_801010.labels, dtype=torch.long, device=device)

    runs = {
        "full_mask_muonh": _run_single_overfit(
            ids=ids_full,
            lbl=lbl,
            opt_kind="muonh",
            max_steps=OVERFIT_FULL_MASK_MAX_STEPS,
            target_ce=OVERFIT_FULL_MASK_CE_MAX,
            target_acc=OVERFIT_FULL_MASK_ACC_MIN,
            seed=PINNED_SEED,
        ),
        "full_mask_adamh": _run_single_overfit(
            ids=ids_full,
            lbl=lbl,
            opt_kind="adamh",
            max_steps=OVERFIT_FULL_MASK_MAX_STEPS,
            target_ce=OVERFIT_FULL_MASK_CE_MAX,
            target_acc=OVERFIT_FULL_MASK_ACC_MIN,
            seed=PINNED_SEED,
        ),
        "bert801010_muonh": _run_single_overfit(
            ids=ids_8010,
            lbl=lbl,
            opt_kind="muonh",
            max_steps=OVERFIT_801010_MAX_STEPS,
            target_ce=OVERFIT_801010_CE_MAX,
            target_acc=OVERFIT_801010_ACC_MIN,
            seed=PINNED_SEED,
        ),
        "bert801010_adamh": _run_single_overfit(
            ids=ids_8010,
            lbl=lbl,
            opt_kind="adamh",
            max_steps=OVERFIT_801010_MAX_STEPS,
            target_ce=OVERFIT_801010_CE_MAX,
            target_acc=OVERFIT_801010_ACC_MIN,
            seed=PINNED_SEED,
        ),
    }
    passed = all(bool(r["passed"]) for r in runs.values())
    parts = [
        f"{k}:step={r['reached_step']}/ce={r['final_ce']:.4f}/acc={r['final_acc']*100:.2f}%"
        for k, r in runs.items()
    ]
    return CheckReceipt(
        check_id="1.3",
        title="Single-batch overfit (MuonH / AdamH)",
        passed=passed,
        summary="; ".join(parts),
        thresholds={
            "full_mask_ce_max": OVERFIT_FULL_MASK_CE_MAX,
            "full_mask_acc_min": OVERFIT_FULL_MASK_ACC_MIN,
            "full_mask_max_steps": OVERFIT_FULL_MASK_MAX_STEPS,
            "bert801010_ce_max": OVERFIT_801010_CE_MAX,
            "bert801010_acc_min": OVERFIT_801010_ACC_MIN,
            "bert801010_max_steps": OVERFIT_801010_MAX_STEPS,
        },
        metrics={"batch_size": bsz, "seq_len": PINNED_SEQ_LEN, "runs": runs},
    )


def _check_cross_example_isolation(
    model: BiMamba2MoeForMaskedLM,
    runtime: Any,
    *,
    padded: bool,
    device: torch.device,
) -> dict[str, Any]:
    bsz = 4
    seq_len = 512
    rng = np.random.default_rng(PINNED_SEED + (140 if padded else 141))
    ids_np = rng.integers(BASE_A_ID, BASE_T_ID + 1, size=(bsz, seq_len), dtype=np.int64)
    attn_np = np.ones((bsz, seq_len), dtype=bool)
    lengths = [192, 320, 512, 256] if padded else [seq_len] * bsz
    if padded:
        for b, length in enumerate(lengths):
            if length < seq_len:
                ids_np[b, length:] = PAD_TOKEN_ID
                attn_np[b, length:] = False
    ids = torch.as_tensor(ids_np, dtype=torch.long, device=device)
    attn = torch.as_tensor(attn_np, dtype=torch.bool, device=device) if padded else None

    max_cross_grad = 0.0
    per_sample: list[dict[str, float]] = []
    model.train()
    for target_b in range(bsz):
        model.zero_grad(set_to_none=True)
        captured: dict[str, torch.Tensor] = {}

        def _hook(
            _mod: Any,
            _inp: Any,
            out: torch.Tensor,
            *,
            slot: dict[str, torch.Tensor] = captured,
        ) -> torch.Tensor:
            out.retain_grad()
            slot["embeds"] = out
            return out

        handle = model.model.embed_tokens.register_forward_hook(_hook)
        try:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = runtime(ids, attention_mask=attn, labels=None)
            valid_len = lengths[target_b]
            sample_loss = out.logits[target_b, :valid_len].float().square().mean()
            sample_loss.backward()
        finally:
            handle.remove()

        grad = captured["embeds"].grad
        assert grad is not None
        grad_norms = [float(grad[b].detach().float().abs().max().item()) for b in range(bsz)]
        self_max = grad_norms[target_b]
        other_max = max(grad_norms[b] for b in range(bsz) if b != target_b)
        max_cross_grad = max(max_cross_grad, other_max)
        per_sample.append(
            {
                "target_b": float(target_b),
                "self_max_abs_grad": self_max,
                "other_max_abs_grad": other_max,
                "grad_finite": 1.0 if bool(torch.isfinite(grad).all().item()) else 0.0,
            }
        )

    return {
        "mode": "right_padded" if padded else "packed_unpadded",
        "lengths": lengths,
        "max_cross_example_abs_grad": max_cross_grad,
        "per_sample": per_sample,
        "passed": max_cross_grad <= CROSS_EXAMPLE_GRAD_MAX
        and all(s["self_max_abs_grad"] > 0.0 and s["grad_finite"] == 1.0 for s in per_sample),
    }


def _check_parameter_liveness(
    *,
    opt_kind: str,
    sampler: SequentialParquetSampler,
    device: torch.device,
) -> dict[str, Any]:
    model, runtime, _cfg = build_gpu_model_and_runtime(hidden_size=REF_HIDDEN_SIZE, seed=PINNED_SEED)
    opt_cfg = (
        build_muonh_config(muonh_lr=CALIBRATED_MUONH_LR)
        if opt_kind == "muonh"
        else build_adamh_config()
    )
    opt = MarinHyperballOptimizer(model.named_parameters(), opt_cfg)

    w0: dict[str, torch.Tensor] = {
        name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad
    }
    ever_nonzero_grad: set[str] = set()
    nonfinite_grad_tensors: set[str] = set()
    ever_nonzero_expert_slices: dict[str, np.ndarray] = {}
    for layer_idx, layer_mod in enumerate(model.model.layers):
        assert isinstance(layer_mod, BiMamba2MoeBlock)
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            key = f"layer{layer_idx}.{proj_name}"
            ever_nonzero_expert_slices[key] = np.zeros(layer_mod.moe.num_experts, dtype=bool)

    model.train()
    grad_accum = 2
    micro_bsz = PINNED_GLOBAL_BATCH_SIZE // grad_accum
    for step in range(LIVENESS_STEPS):
        batch = sampler.sample_batch(step, range(PINNED_GLOBAL_BATCH_SIZE))
        opt.zero_grad(set_to_none=True)
        last_moe_stats = None
        for mb in range(grad_accum):
            s0 = mb * micro_bsz
            s1 = s0 + micro_bsz
            ids = torch.as_tensor(batch.input_ids[s0:s1], dtype=torch.long, device=device)
            lbl = torch.as_tensor(batch.labels[s0:s1], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = runtime(ids, attention_mask=None, labels=lbl)
            assert out.loss is not None and out.moe_stats is not None
            (out.loss / float(grad_accum)).backward()
            last_moe_stats = out.moe_stats

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.grad is None:
                continue
            if not bool(torch.isfinite(p.grad).all().item()):
                nonfinite_grad_tensors.add(name)
            if float(p.grad.detach().float().abs().max().item()) > 0.0:
                ever_nonzero_grad.add(name)

        for layer_idx, layer_mod in enumerate(model.model.layers):
            assert isinstance(layer_mod, BiMamba2MoeBlock)
            for proj_name in ("gate_proj", "up_proj", "down_proj"):
                param = getattr(layer_mod.moe.experts, proj_name)
                if param.grad is not None:
                    slice_max = param.grad.detach().float().abs().amax(dim=(1, 2)).cpu().numpy()
                    ever_nonzero_expert_slices[f"layer{layer_idx}.{proj_name}"] |= slice_max > 0.0

        clip_grad_norm_with_stats_distributed(model.named_parameters(), opt_cfg.max_grad_norm)
        opt.step()
        assert last_moe_stats is not None
        apply_qb_from_stats(model, last_moe_stats)

    unchanged_tensors: list[str] = []
    dead_grad_tensors: list[str] = []
    total_tensors = len(w0)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name not in ever_nonzero_grad:
            dead_grad_tensors.append(name)
        delta_norm = float((p.detach().float() - w0[name].float()).norm().item())
        if delta_norm <= 0.0:
            unchanged_tensors.append(name)

    total_expert_slices = sum(int(arr.size) for arr in ever_nonzero_expert_slices.values())
    live_expert_slices = sum(int(arr.sum()) for arr in ever_nonzero_expert_slices.values())
    dead_expert_slices = total_expert_slices - live_expert_slices

    changed_expert_slices = 0
    for layer_idx, layer_mod in enumerate(model.model.layers):
        assert isinstance(layer_mod, BiMamba2MoeBlock)
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            param_name = f"model.layers.{layer_idx}.moe.experts.{proj_name}"
            param = getattr(layer_mod.moe.experts, proj_name)
            slice_delta_norms = (
                (param.detach().float() - w0[param_name].float()).flatten(1).norm(dim=1)
            )
            changed_expert_slices += int((slice_delta_norms > 0.0).sum().item())
    unchanged_expert_slices = total_expert_slices - changed_expert_slices

    del model, runtime, opt, w0
    torch.cuda.empty_cache()

    passed = (
        len(dead_grad_tensors) == 0
        and len(unchanged_tensors) == 0
        and len(nonfinite_grad_tensors) == 0
        and dead_expert_slices == 0
        and unchanged_expert_slices == 0
    )
    return {
        "optimizer": opt_kind,
        "steps": LIVENESS_STEPS,
        "total_trainable_tensors": total_tensors,
        "live_grad_tensors": len(ever_nonzero_grad),
        "dead_grad_tensors": dead_grad_tensors,
        "unchanged_tensors": unchanged_tensors,
        "nonfinite_grad_tensors": sorted(nonfinite_grad_tensors),
        "total_expert_slices": total_expert_slices,
        "live_expert_slices": live_expert_slices,
        "dead_expert_slices": dead_expert_slices,
        "changed_expert_slices": changed_expert_slices,
        "unchanged_expert_slices": unchanged_expert_slices,
        "passed": passed,
    }


def run_check_1_4(*, cache_dir: str | None = None) -> CheckReceipt:
    """1.4 Backprop cross-example isolation and 5-step parameter/expert liveness."""
    device = torch.device("cuda")
    model, runtime, _cfg = build_gpu_model_and_runtime(hidden_size=REF_HIDDEN_SIZE, seed=PINNED_SEED)
    iso_unpadded = _check_cross_example_isolation(model, runtime, padded=False, device=device)
    iso_padded = _check_cross_example_isolation(model, runtime, padded=True, device=device)
    del model, runtime
    torch.cuda.empty_cache()

    sampler = _load_real_train_sampler(
        global_batch_size=PINNED_GLOBAL_BATCH_SIZE,
        seed=PINNED_SEED + 14,
        cache_dir=cache_dir,
    )
    try:
        live_muonh = _check_parameter_liveness(opt_kind="muonh", sampler=sampler, device=device)
        live_adamh = _check_parameter_liveness(opt_kind="adamh", sampler=sampler, device=device)
    finally:
        sampler.close()

    passed = (
        bool(iso_unpadded["passed"])
        and bool(iso_padded["passed"])
        and bool(live_muonh["passed"])
        and bool(live_adamh["passed"])
    )
    return CheckReceipt(
        check_id="1.4",
        title="Backprop isolation & param liveness",
        passed=passed,
        summary=(
            f"iso_unpad={iso_unpadded['max_cross_example_abs_grad']:.1e}, "
            f"iso_pad={iso_padded['max_cross_example_abs_grad']:.1e}, "
            f"muonh_live={live_muonh['live_grad_tensors']}/{live_muonh['total_trainable_tensors']} "
            f"(exp_grad={live_muonh['live_expert_slices']}/{live_muonh['total_expert_slices']}, "
            f"exp_chg={live_muonh['changed_expert_slices']}/{live_muonh['total_expert_slices']}), "
            f"adamh_live={live_adamh['live_grad_tensors']}/{live_adamh['total_trainable_tensors']} "
            f"(exp_grad={live_adamh['live_expert_slices']}/{live_adamh['total_expert_slices']}, "
            f"exp_chg={live_adamh['changed_expert_slices']}/{live_adamh['total_expert_slices']})"
        ),
        thresholds={
            "cross_example_grad_max": CROSS_EXAMPLE_GRAD_MAX,
            "liveness_steps": LIVENESS_STEPS,
            "required_live_fraction": 1.0,
        },
        metrics={
            "isolation_unpadded": iso_unpadded,
            "isolation_right_padded": iso_padded,
            "liveness_muonh": live_muonh,
            "liveness_adamh": live_adamh,
        },
    )


def check_stratum_lowercase_split(
    rates: dict[str, float],
    expected: dict[str, bool],
) -> bool:
    """Return True iff every stratum matches expected lowercase (>0%) vs 0% repeat status."""
    return all(
        (rates[s] > 0.0) if expects_lower else (rates[s] == 0.0)
        for s, expects_lower in expected.items()
    )


def run_check_1_5(*, cache_dir: str | None = None) -> CheckReceipt:
    """1.5 Pre-model batch audit over 100 consecutive training batches + stratified decontam-v1."""
    sampler = _load_real_train_sampler(
        global_batch_size=PINNED_GLOBAL_BATCH_SIZE,
        seed=PINNED_SEED,
        cache_dir=cache_dir,
    )
    input_ids_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    is_lower_list: list[np.ndarray] = []
    is_rc_list: list[np.ndarray] = []
    stratum_list: list[str] = []
    window_id_list: list[int] = []
    try:
        for step in range(AUDIT_NUM_BATCHES):
            batch, _shards, _strata, asgns = sampler.sample_batch_with_meta(
                step, range(PINNED_GLOBAL_BATCH_SIZE)
            )
            input_ids_list.append(batch.input_ids)
            labels_list.append(batch.labels)
            is_lower_list.append(batch.is_lowercase)
            is_rc_list.append(batch.is_rc)
            for asgn in asgns:
                stratum_list.append(asgn.stratum)
                window_id_list.append(int(asgn.window_id))
    finally:
        sampler.close()

    train_audit = audit_batch_statistics(
        input_ids_list=input_ids_list,
        labels_list=labels_list,
        is_lowercase_list=is_lower_list,
        is_rc_list=is_rc_list,
        stratum_list=stratum_list,
        window_id_list=window_id_list,
        expected_stratum_shares=PHASE1_WEIGHTS,
    )

    # Audit stratified slice of decontam-v1.
    val_ds = load_decontaminated_validation_dataset(
        ValidationConfig(
            data_prefix=PINNED_VAL_PREFIX,
            eval_seed=PINNED_EVAL_SEED,
            max_windows_per_stratum=200,
        )
    )
    val_bad_special = 0
    val_reserved_in = 0
    val_reserved_lbl = 0
    val_lower_sum: Counter[str] = Counter()
    val_tok_sum: Counter[str] = Counter()
    special_ids = {PAD_TOKEN_ID, MASK_TOKEN_ID, BOS_TOKEN_ID, EOS_TOKEN_ID, STITCH_TOKEN_ID}
    for win in val_ds.windows:
        active = win.labels != MLM_IGNORE_INDEX
        al = win.labels[active]
        for sid in special_ids:
            val_bad_special += int((al == sid).sum())
        val_reserved_in += int((win.input_ids >= 10).sum())
        val_reserved_lbl += int((al >= 10).sum())
        val_lower_sum[win.stratum] += int(win.is_lowercase.sum())
        val_tok_sum[win.stratum] += int(win.is_lowercase.size)
    val_lowercase_rates = {
        s: float(val_lower_sum[s]) / float(val_tok_sum[s]) if val_tok_sum[s] > 0 else 0.0
        for s in sorted(val_tok_sum)
    }

    train_lowercase_ok = check_stratum_lowercase_split(
        train_audit["per_stratum_lowercase_rate"], STRATUM_EXPECTS_LOWERCASE
    )
    val_lowercase_ok = check_stratum_lowercase_split(
        val_lowercase_rates, STRATUM_EXPECTS_LOWERCASE
    )

    checks = {
        "zero_bad_special_labels": train_audit["bad_special_in_labels"] == 0,
        "zero_reserved_inputs": train_audit["reserved_in_inputs"] == 0,
        "zero_reserved_labels": train_audit["reserved_in_labels"] == 0,
        "zero_duplicates": train_audit["duplicate_stratum_window_keys"] == 0,
        "mask_rate_ok": abs(train_audit["mask_rate"] - AUDIT_MASK_RATE_TARGET) <= AUDIT_MASK_RATE_TOL,
        "action_mask_ok": abs(train_audit["action_mask_rate"] - AUDIT_ACTION_MASK_TARGET) <= AUDIT_ACTION_TOL,
        "action_random_ok": (
            abs(train_audit["action_random_rate_debiased"] - AUDIT_ACTION_RANDOM_TARGET) <= AUDIT_ACTION_TOL
        ),
        "action_unchanged_ok": (
            abs(train_audit["action_unchanged_rate_debiased"] - AUDIT_ACTION_UNCHANGED_TARGET) <= AUDIT_ACTION_TOL
        ),
        "rc_rate_ok": abs(train_audit["rc_rate"] - AUDIT_RC_TARGET) <= AUDIT_RC_TOL,
        "stratum_shares_ok": train_audit["max_stratum_share_abs_diff"] <= AUDIT_STRATUM_SHARE_TOL,
        "train_lowercase_split_ok": train_lowercase_ok,
        "val_zero_bad_special": val_bad_special == 0,
        "val_zero_reserved": val_reserved_in == 0 and val_reserved_lbl == 0,
        "val_lowercase_split_ok": val_lowercase_ok,
    }
    passed = all(checks.values())
    return CheckReceipt(
        check_id="1.5",
        title="Pre-model batch audit",
        passed=passed,
        summary=(
            f"mask={train_audit['mask_rate']*100:.2f}%, "
            f"80/10/10={train_audit['action_mask_rate']*100:.2f}/"
            f"{train_audit['action_random_rate_debiased']*100:.2f}/"
            f"{train_audit['action_unchanged_rate_debiased']*100:.2f}%, "
            f"rc={train_audit['rc_rate']*100:.2f}%, "
            f"max_stratum_diff={train_audit['max_stratum_share_abs_diff']*100:.2f}pp, "
            f"dupes={train_audit['duplicate_stratum_window_keys']}"
        ),
        thresholds={
            "mask_rate_target": AUDIT_MASK_RATE_TARGET,
            "mask_rate_tol": AUDIT_MASK_RATE_TOL,
            "action_tol": AUDIT_ACTION_TOL,
            "rc_target": AUDIT_RC_TARGET,
            "rc_tol": AUDIT_RC_TOL,
            "stratum_share_tol": AUDIT_STRATUM_SHARE_TOL,
        },
        metrics={
            "train_audit": train_audit,
            "val_audit": {
                "num_windows": len(val_ds.windows),
                "bad_special_in_labels": val_bad_special,
                "reserved_in_inputs": val_reserved_in,
                "reserved_in_labels": val_reserved_lbl,
                "per_stratum_lowercase_rate": val_lowercase_rates,
            },
            "subchecks": checks,
        },
    )
