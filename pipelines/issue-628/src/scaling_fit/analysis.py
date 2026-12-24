"""Statistical analysis, LR scaling-law fitting, and Stage 1/2/3 decision logic for Issue #628."""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from scaling_fit.bo import (
    extract_stage1_optimum,
    fit_decoupled_gps,
    summarize_gp_optimum_dict,
)
from scaling_fit.search_space import (
    PINNED_D_MAX_TOKENS,
    PINNED_D_REF,
    PINNED_SEQ_LEN,
    PINNED_TPB_REF,
    STAGE1_HORIZONS_TOKENS,
    Stage1Hyperparams,
    scale_beta2,
)

STAGE2_GBS_GRID: tuple[int, ...] = (16, 32, 64)
STAGE2_LR_STEP_RATIO = 1.30
STAGE2_NUM_LRS = 9
STAGE2_CENTER_FACTOR = (3.5 / 6.5) ** 0.4  # ~0.7805 per EXECUTION_PLAN.md
STAGE1_BASIN_CAP_MARGIN = 0.025

STAGE3_HELD_OUT_CONFIGS: tuple[dict[str, Any], ...] = (
    {"hidden_size": 512, "num_layers": 6, "tokens": 4_000_000_000, "gbs": 32},
    {"hidden_size": 768, "num_layers": 8, "tokens": 8_000_000_000, "gbs": 32},
    {"hidden_size": 1024, "num_layers": 11, "tokens": 12_000_000_000, "gbs": 64},
)


@dataclass(frozen=True)
class LocalQuadraticBowl:
    """Local log(lr) quadratic fit a*x^2 + b*x + c around an empirical bowl minimum."""

    lr_opt: float
    loss_opt: float
    curvature_a: float
    lr_empirical_best: float
    loss_empirical_best: float
    is_interior: bool
    is_convex: bool
    num_points_total: int
    num_points_fit: int
    coeffs: tuple[float, float, float]
    lr_min_grid: float
    lr_max_grid: float

    def eval_loss(self, lr: float) -> float:
        x = math.log(float(lr))
        a, b, c = self.coeffs
        return float(a * x * x + b * x + c)


def fit_local_log_lr_quadratic(
    lrs: list[float] | np.ndarray,
    losses: list[float] | np.ndarray,
    *,
    max_window_points: int = 5,
) -> LocalQuadraticBowl:
    """Fit a local quadratic in log(lr) around the empirical best point."""
    lr_arr = np.asarray(lrs, dtype=np.float64)
    loss_arr = np.asarray(losses, dtype=np.float64)
    mask = np.isfinite(lr_arr) & (lr_arr > 0.0) & np.isfinite(loss_arr)
    lr_arr = lr_arr[mask]
    loss_arr = loss_arr[mask]
    if len(lr_arr) < 3:
        raise ValueError(f"Need >= 3 finite (lr, loss) points for quadratic fit, got {len(lr_arr)}")

    order = np.argsort(lr_arr)
    lr_arr = lr_arr[order]
    loss_arr = loss_arr[order]
    x_arr = np.log(lr_arr)

    best_idx = int(np.argmin(loss_arr))
    is_interior = 0 < best_idx < (len(lr_arr) - 1)

    # Choose symmetric local window around best_idx (3 to max_window_points).
    half = max_window_points // 2
    lo = max(0, best_idx - half)
    hi = min(len(lr_arr), lo + max_window_points)
    lo = max(0, hi - max_window_points)
    x_win = x_arr[lo:hi]
    y_win = loss_arr[lo:hi]

    # Prefer 3-point exact bracket if 5-point fit is distorted by steep asymmetric high-LR wall.
    a, b, c = np.polyfit(x_win, y_win, deg=2)
    if (a <= 0.0 or not math.isfinite(a)) and is_interior and len(x_win) > 3:
        x_win = x_arr[best_idx - 1 : best_idx + 2]
        y_win = loss_arr[best_idx - 1 : best_idx + 2]
        a, b, c = np.polyfit(x_win, y_win, deg=2)

    is_convex = bool(math.isfinite(a) and a > 0.0)
    if is_convex:
        x_opt = -b / (2.0 * a)
        # Clamp fitted optimum to tested grid bracket to prevent wild extrapolation.
        x_opt_clamped = float(np.clip(x_opt, x_arr[0], x_arr[-1]))
        lr_opt = float(math.exp(x_opt_clamped))
        loss_opt = float(a * x_opt_clamped * x_opt_clamped + b * x_opt_clamped + c)
    else:
        lr_opt = float(lr_arr[best_idx])
        loss_opt = float(loss_arr[best_idx])

    return LocalQuadraticBowl(
        lr_opt=lr_opt,
        loss_opt=loss_opt,
        curvature_a=float(a),
        lr_empirical_best=float(lr_arr[best_idx]),
        loss_empirical_best=float(loss_arr[best_idx]),
        is_interior=is_interior,
        is_convex=is_convex,
        num_points_total=len(lr_arr),
        num_points_fit=len(x_win),
        coeffs=(float(a), float(b), float(c)),
        lr_min_grid=float(lr_arr[0]),
        lr_max_grid=float(lr_arr[-1]),
    )


STAGE1_HORIZON_NAMES: tuple[str, ...] = tuple(h for h, _ in STAGE1_HORIZONS_TOKENS)


def compute_horizon_rank_stability(
    trial_records: list[dict[str, Any]],
    *,
    horizons: tuple[str, ...] = STAGE1_HORIZON_NAMES,
) -> dict[str, Any]:
    """Compute pairwise Spearman/Kendall correlations and top-k overlap across Stage 1 horizons."""
    by_h: dict[str, dict[str, float]] = {h: {} for h in horizons}
    for rec in trial_records:
        if rec.get("status") != "completed":
            continue
        tid = str(rec["trial_id"])
        val_wsm = rec.get("val_wsm") or {}
        for h in horizons:
            entry = val_wsm.get(h)
            if isinstance(entry, dict) and isinstance(entry.get("loss"), (int, float)):
                val = float(entry["loss"])
                if math.isfinite(val):
                    by_h[h][tid] = val

    final_h = horizons[-1]
    pairwise: dict[str, dict[str, Any]] = {}
    for h in horizons[:-1]:
        common = sorted(set(by_h[h].keys()) & set(by_h[final_h].keys()))
        if len(common) < 5:
            continue
        v_h = np.asarray([by_h[h][tid] for tid in common], dtype=np.float64)
        v_f = np.asarray([by_h[final_h][tid] for tid in common], dtype=np.float64)
        sp_r, sp_p = stats.spearmanr(v_h, v_f)
        kd_t, kd_p = stats.kendalltau(v_h, v_f)

        top10_h = set(sorted(common, key=lambda t: by_h[h][t])[:10])
        top10_f = set(sorted(common, key=lambda t: by_h[final_h][t])[:10])
        top20_h = set(sorted(common, key=lambda t: by_h[h][t])[:20])
        top20_f = set(sorted(common, key=lambda t: by_h[final_h][t])[:20])

        best_at_h = min(common, key=lambda t: by_h[h][t])
        best_at_f = min(common, key=lambda t: by_h[final_h][t])
        regret_at_final = by_h[final_h][best_at_h] - by_h[final_h][best_at_f]
        pairwise[f"{h}_vs_{final_h}"] = {
            "n_common": len(common),
            "spearman_rho": float(sp_r),
            "spearman_p": float(sp_p),
            "kendall_tau": float(kd_t),
            "kendall_p": float(kd_p),
            "top10_overlap": len(top10_h & top10_f),
            "top20_overlap": len(top20_h & top20_f),
            "best_at_horizon_trial": best_at_h,
            "best_at_final_trial": best_at_f,
            "best_at_horizon_final_regret_nats": float(regret_at_final),
        }
    return {
        "counts_by_horizon": {h: len(by_h[h]) for h in horizons},
        "pairwise_vs_final": pairwise,
    }


def plan_stage2_lr_grids(
    stage1_lr_opt: float,
    *,
    gbs_values: tuple[int, ...] = STAGE2_GBS_GRID,
    num_lrs: int = STAGE2_NUM_LRS,
    step_ratio: float = STAGE2_LR_STEP_RATIO,
    gbs_ref: int = 32,
    center_factor: float = STAGE2_CENTER_FACTOR,
) -> dict[int, list[float]]:
    """Build 9-point 1.30x-spaced GBS-centered muonh_lr grids for Stage 2."""
    half = num_lrs // 2
    offsets = list(range(-half, -half + num_lrs))
    grids: dict[int, list[float]] = {}
    for gbs in gbs_values:
        # Center on Stage 1 LR scaled by sqrt(gbs / gbs_ref) * (3.5/6.5)^0.4 (~0.7805)
        # so both 2.7B and 14.0B optima sit comfortably interior across candidate exponents.
        center = float(stage1_lr_opt) * math.sqrt(float(gbs) / float(gbs_ref)) * float(center_factor)
        grids[gbs] = [float(center * (step_ratio**k)) for k in offsets]
    return grids


def analyze_stage1_ledger(
    ledger_db: Path,
    *,
    min_feas_prob: float = 0.90,
    cap_margin: float = STAGE1_BASIN_CAP_MARGIN,
) -> dict[str, Any]:
    """Run full Stage 1 GP optimum extraction, CV cap diagnostic, sensitivities, and Stage 2 plan."""
    conn = sqlite3.connect(str(ledger_db))
    conn.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in conn.execute("SELECT * FROM trials ORDER BY assigned_at ASC")]
    finally:
        conn.close()

    X_obs: list[list[float]] = []
    Y_raw: list[float] = []
    is_fail: list[bool] = []
    trial_ids: list[str] = []
    full_records: list[dict[str, Any]] = []
    status_counts: dict[str, int] = {}

    for r in rows:
        st = str(r["status"])
        status_counts[st] = status_counts.get(st, 0) + 1
        res_payload = json.loads(r["result_json"]) if r.get("result_json") else {}
        if st == "completed" and r["primary_loss"] is not None and r["unit_coords_json"]:
            X_obs.append(json.loads(r["unit_coords_json"]))
            Y_raw.append(float(r["primary_loss"]))
            is_fail.append(False)
            trial_ids.append(str(r["trial_id"]))
            full_records.append(res_payload)
        elif st == "diverged" and r["unit_coords_json"]:
            X_obs.append(json.loads(r["unit_coords_json"]))
            Y_raw.append(float("nan"))
            is_fail.append(True)
            trial_ids.append(str(r["trial_id"]))
            full_records.append(res_payload)

    x_np = np.asarray(X_obs, dtype=np.float64)
    y_np = np.asarray(Y_raw, dtype=np.float64)
    f_np = np.asarray(is_fail, dtype=bool)

    fit = fit_decoupled_gps(x_np, y_np, f_np, cap_margin=cap_margin)
    opt = extract_stage1_optimum(fit, x_np, y_np, min_feas_prob=min_feas_prob)
    opt_dict = summarize_gp_optimum_dict(opt)
    opt_dict["cap_margin"] = float(cap_margin)
    opt_dict["denoised_obs_trial_id"] = trial_ids[opt.denoised_obs_index]
    opt_dict["raw_obs_trial_id"] = trial_ids[opt.raw_obs_index]

    # Diagnostic cross-check across cap margins (including +0.080 tail-outlier comparison) + 5-fold CV.
    rng_cv = np.random.default_rng(42)
    folds = np.array_split(rng_cv.permutation(len(x_np)), 5)
    cap_diagnostics: dict[str, Any] = {}
    for cm in (0.015, 0.025, 0.040, 0.080):
        c_fit = fit_decoupled_gps(x_np, y_np, f_np, cap_margin=cm)
        c_opt = extract_stage1_optimum(c_fit, x_np, y_np, min_feas_prob=min_feas_prob)
        errs_basin: list[float] = []
        errs_all: list[float] = []
        for k in range(5):
            te = folds[k]
            tr = np.concatenate([folds[j] for j in range(5) if j != k])
            cv_fit = fit_decoupled_gps(x_np[tr], y_np[tr], f_np[tr], cap_margin=cm)
            te_valid = [int(i) for i in te if not f_np[i]]
            pm_cv, _, _ = cv_fit.predict_loss_and_feas(x_np[te_valid])
            for i_te, pred_v in zip(te_valid, pm_cv, strict=True):
                err = float(pred_v - y_np[i_te])
                errs_all.append(err)
                if y_np[i_te] < 1.20:
                    errs_basin.append(err)
        cap_diagnostics[f"cap_{cm:.3f}"] = {
            "cap_margin": cm,
            "capped_count": int(np.sum(y_np[~f_np] > c_fit.cap_loss)),
            "cv5_basin_rmse_nats": float(math.sqrt(np.mean(np.square(errs_basin)))),
            "cv5_all_rmse_nats": float(math.sqrt(np.mean(np.square(errs_all)))),
            "gp_optimum_pred_loss": c_opt.gp_optimum_pred_loss,
            "gp_optimum_pred_std": c_opt.gp_optimum_pred_std,
            "gp_optimum_params": asdict(c_opt.gp_optimum_params),
            "denoised_obs_trial_id": trial_ids[c_opt.denoised_obs_index],
            "epsilon_slice_range_nats": c_opt.epsilon_slice_range_nats,
            "lengthscales": c_opt.lengthscales,
        }

    # Top-10 valid observed trials ranked by raw 3.5B loss.
    valid_pairs = [
        (i, float(y_np[i]), trial_ids[i])
        for i in fit.valid_indices
    ]
    valid_pairs.sort(key=lambda item: item[1])
    top10 = []
    for idx, loss_val, tid in valid_pairs[:10]:
        pred_m, pred_s, feas_p = fit.predict_loss_and_feas(x_np[idx])
        rec = full_records[idx]
        top10.append(
            {
                "trial_id": tid,
                "raw_loss_3p5b": loss_val,
                "raw_loss_unweighted_3p5b": rec.get("primary_loss_unweighted"),
                "gp_pred_loss": float(pred_m[0]),
                "gp_pred_std": float(pred_s[0]),
                "gp_feas_prob": float(feas_p[0]),
                "params": asdict(
                    Stage1Hyperparams(
                        muonh_lr=rec["trial_spec"]["muonh_lr"],
                        adam_to_muon_ratio=rec["trial_spec"]["adam_to_muon_ratio"],
                        beta1=rec["trial_spec"]["beta1"],
                        beta2=rec["trial_spec"]["beta2"],
                        epsilon=rec["trial_spec"]["epsilon"],
                        muon_momentum=rec["trial_spec"]["muon_momentum"],
                        init_scale_mult=rec["trial_spec"]["init_scale_mult"],
                    )
                ),
            }
        )

    horizon_stability = compute_horizon_rank_stability(full_records)
    stage2_grids = plan_stage2_lr_grids(opt.gp_optimum_params.muonh_lr)
    stage2_beta2 = {
        gbs: scale_beta2(opt.gp_optimum_params.beta2, gbs * PINNED_SEQ_LEN)
        for gbs in STAGE2_GBS_GRID
    }

    return {
        "counts": {
            "total_rows": len(rows),
            "status_counts": status_counts,
            "gp_valid": len(fit.valid_indices),
            "gp_diverged": int(np.sum(f_np)),
        },
        "optimum": opt_dict,
        "gp_cap_diagnostics": cap_diagnostics,
        "top10_valid_trials": top10,
        "horizon_rank_stability": horizon_stability,
        "stage2_plan": {
            "hold_epsilon_constant": opt.epsilon_is_flat,
            "epsilon_value": 1e-8 if opt.epsilon_is_flat else opt.gp_optimum_params.epsilon,
            "lr_grids_by_gbs": {str(k): v for k, v in stage2_grids.items()},
            "beta2_by_gbs": {str(k): v for k, v in stage2_beta2.items()},
        },
    }


@dataclass(frozen=True)
class CandidateLrRule:
    """One LR transfer rule of the form A * D^p * tpb^r * d^q."""

    name: str
    A: float
    p: float
    r: float
    q: float = 0.0
    p_se: float | None = None
    r_se: float | None = None
    q_se: float | None = None
    anchored: bool = False
    description: str = ""

    def predict_lr(self, *, tokens: float, tpb: float, hidden_size: float = PINNED_D_REF) -> float:
        return float(
            self.A * (float(tokens) ** self.p) * (float(tpb) ** self.r) * (float(hidden_size) ** self.q)
        )


def fit_stage2_candidate_rules(
    *,
    stage1_lr_opt: float,
    stage2_optima: list[dict[str, Any]],
    d_ref_tokens: float = float(PINNED_D_MAX_TOKENS),
    tpb_ref: float = float(PINNED_TPB_REF),
) -> dict[str, Any]:
    """Fit all 4 Stage 2 candidate LR transfer rules (+ diagnostic intercept refits) from (D, tpb) optima.

    Each entry in `stage2_optima` must have keys: `tokens`, `tpb`, `lr_opt`, `is_interior`, `is_convex`.
    """
    usable = [
        row
        for row in stage2_optima
        if row.get("is_interior", True)
        and row.get("is_convex", True)
        and math.isfinite(float(row["lr_opt"]))
        and float(row["lr_opt"]) > 0.0
    ]
    if len(usable) < 4:
        raise ValueError(f"Need >= 4 interior convex Stage 2 optima, got {len(usable)}")

    log_d = np.asarray([math.log(float(r["tokens"])) for r in usable], dtype=np.float64)
    log_tpb = np.asarray([math.log(float(r["tpb"])) for r in usable], dtype=np.float64)
    log_lr = np.asarray([math.log(float(r["lr_opt"])) for r in usable], dtype=np.float64)
    n = len(usable)

    # 1. Delphi Complete(d): p=-0.30, r=0.50 strictly anchored at Stage 1 (LR_0*, 3.5B, 262k).
    a_delphi_anc = float(stage1_lr_opt) / ((d_ref_tokens**-0.30) * (tpb_ref**0.50))
    rule_delphi = CandidateLrRule(
        name="delphi_completed",
        A=a_delphi_anc,
        p=-0.30,
        r=0.50,
        anchored=True,
        description="Delphi Complete(d) (p=-0.30, r=0.50, anchored at Stage 1 optimum)",
    )
    # Diagnostic intercept-only refit on Stage 2 optima.
    log_a_delphi_diag = float(np.mean(log_lr - (-0.30 * log_d + 0.50 * log_tpb)))
    rule_delphi_diag = CandidateLrRule(
        name="delphi_completed_refit_intercept",
        A=math.exp(log_a_delphi_diag),
        p=-0.30,
        r=0.50,
        anchored=False,
        description="Diagnostic intercept-refit Delphi Complete(d)",
    )

    # 2. Theoretical Complete(d): p=-0.50, r=0.50 strictly anchored at Stage 1.
    a_theo_anc = float(stage1_lr_opt) / ((d_ref_tokens**-0.50) * (tpb_ref**0.50))
    rule_theo = CandidateLrRule(
        name="theoretical_completed",
        A=a_theo_anc,
        p=-0.50,
        r=0.50,
        anchored=True,
        description="Theoretical Complete(d) (p=-0.50, r=0.50, anchored at Stage 1 optimum)",
    )
    log_a_theo_diag = float(np.mean(log_lr - (-0.50 * log_d + 0.50 * log_tpb)))
    rule_theo_diag = CandidateLrRule(
        name="theoretical_completed_refit_intercept",
        A=math.exp(log_a_theo_diag),
        p=-0.50,
        r=0.50,
        anchored=False,
        description="Diagnostic intercept-refit Theoretical Complete(d)",
    )

    # 3. Single-width WSM refit (r=0.50 fixed): log(lr / sqrt(tpb)) = log(A) + p * log(D).
    y_rfixed = log_lr - 0.50 * log_tpb
    X_rfixed = np.column_stack([np.ones(n), log_d])
    beta_rf, _, _, _ = np.linalg.lstsq(X_rfixed, y_rfixed, rcond=None)
    resid_rf = y_rfixed - X_rfixed @ beta_rf
    s2_rf = float(np.sum(resid_rf**2) / max(1, n - 2))
    cov_rf = s2_rf * np.linalg.inv(X_rfixed.T @ X_rfixed)
    p_se_rf = math.sqrt(max(0.0, float(cov_rf[1, 1])))
    rule_rfixed = CandidateLrRule(
        name="wsm_refit_r_fixed",
        A=math.exp(float(beta_rf[0])),
        p=float(beta_rf[1]),
        r=0.50,
        p_se=p_se_rf,
        anchored=False,
        description="Single-width WSM refit (r=0.50 fixed, fit A and p)",
    )

    # 4. Single-width WSM refit (free p, r): log(lr) = log(A) + p * log(D) + r * log(tpb).
    X_free = np.column_stack([np.ones(n), log_d, log_tpb])
    beta_fr, _, _, _ = np.linalg.lstsq(X_free, log_lr, rcond=None)
    resid_fr = log_lr - X_free @ beta_fr
    s2_fr = float(np.sum(resid_fr**2) / max(1, n - 3))
    cov_fr = s2_fr * np.linalg.inv(X_free.T @ X_free)
    p_se_fr = math.sqrt(max(0.0, float(cov_fr[1, 1])))
    r_se_fr = math.sqrt(max(0.0, float(cov_fr[2, 2])))
    rule_free = CandidateLrRule(
        name="wsm_refit_free_pr",
        A=math.exp(float(beta_fr[0])),
        p=float(beta_fr[1]),
        r=float(beta_fr[2]),
        p_se=p_se_fr,
        r_se=r_se_fr,
        anchored=False,
        description="Single-width WSM refit (free A, p, r)",
    )

    primary_rules = [rule_delphi, rule_theo, rule_rfixed, rule_free]
    all_rules = [*primary_rules, rule_delphi_diag, rule_theo_diag]

    # Score in-sample Stage 2 log-LR fit error and R^2 for every rule.
    ss_tot = float(np.sum((log_lr - np.mean(log_lr)) ** 2))
    stage2_scores: dict[str, dict[str, float]] = {}
    for rule in all_rules:
        errs = [
            math.log(rule.predict_lr(tokens=float(r["tokens"]), tpb=float(r["tpb"])) / float(r["lr_opt"]))
            for r in usable
        ]
        arr_e = np.asarray(errs, dtype=np.float64)
        ss_res = float(np.sum(arr_e**2))
        r_sq = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 1.0
        stage2_scores[rule.name] = {
            "r_squared": float(r_sq),
            "rms_log_err": float(np.sqrt(np.mean(arr_e**2))),
            "mean_log_bias": float(np.mean(arr_e)),
            "max_abs_log_err": float(np.max(np.abs(arr_e))),
            "max_ratio_err": float(math.exp(float(np.max(np.abs(arr_e))))),
        }

    # Generate Stage 3 predictions & 5-point bowl grids spanning all 4 primary candidate rules.
    stage3_predictions: dict[str, Any] = {}
    for cfg in STAGE3_HELD_OUT_CONFIGS:
        d = int(cfg["hidden_size"])
        tok = float(cfg["tokens"])
        tpb = float(cfg["gbs"] * PINNED_SEQ_LEN)
        preds = {
            rule.name: rule.predict_lr(tokens=tok, tpb=tpb, hidden_size=float(d))
            for rule in all_rules
        }
        primary_vals = [preds[rule.name] for rule in primary_rules]
        lo_pred = min(primary_vals)
        hi_pred = max(primary_vals)
        center = math.sqrt(lo_pred * hi_pred)
        # Span >= 1.35x outside both min and max candidate predictions with 5 log-spaced points.
        half_span = max(math.log(1.60**2), math.log(hi_pred / center) + math.log(1.35))
        grid = [
            float(center * math.exp(half_span * (2.0 * i / 4.0 - 1.0)))
            for i in range(5)
        ]
        stage3_predictions[f"d{d}"] = {
            "hidden_size": d,
            "num_layers": int(cfg["num_layers"]),
            "tokens": int(cfg["tokens"]),
            "gbs": int(cfg["gbs"]),
            "tpb": int(tpb),
            "predictions": preds,
            "recommended_5pt_grid": grid,
        }

    return {
        "num_stage2_optima_used": n,
        "rules": {r.name: asdict(r) for r in all_rules},
        "primary_rule_names": [r.name for r in primary_rules],
        "stage2_fit_scores": stage2_scores,
        "stage3_predictions": stage3_predictions,
    }


def evaluate_stage3_transfer_and_width_drift(
    *,
    rules: list[CandidateLrRule],
    stage2_ref_rule: CandidateLrRule,
    held_out_bowls: dict[int, tuple[dict[str, Any], LocalQuadraticBowl]],
    d_ref_anchor: dict[str, Any],
) -> dict[str, Any]:
    """Score candidate rules on held-out Stage 3 bowls and test de-confounded d^q width drift.

    `held_out_bowls` maps hidden_size d -> (meta_dict with tokens/tpb, LocalQuadraticBowl).
    `d_ref_anchor` contains `{hidden_size: 384, tokens: 3.5e9, tpb: 262144, lr_opt: ...}`.
    """
    rule_evals: dict[str, Any] = {}
    for rule in rules:
        per_width: dict[str, Any] = {}
        log_errs: list[float] = []
        regrets: list[float] = []
        for d in sorted(held_out_bowls):
            meta, bowl = held_out_bowls[d]
            lr_pred = rule.predict_lr(
                tokens=float(meta["tokens"]),
                tpb=float(meta["tpb"]),
                hidden_size=float(d),
            )
            log_err = math.log(lr_pred / bowl.lr_opt)
            ratio = lr_pred / bowl.lr_opt
            regret_nats = max(0.0, bowl.eval_loss(lr_pred) - bowl.loss_opt)
            log_errs.append(log_err)
            regrets.append(regret_nats)
            per_width[f"d{d}"] = {
                "lr_pred": lr_pred,
                "lr_emp_opt": bowl.lr_opt,
                "ratio_pred_to_emp": ratio,
                "log_err": log_err,
                "bowl_loss_opt": bowl.loss_opt,
                "bowl_loss_at_pred": bowl.eval_loss(lr_pred),
                "loss_regret_nats": regret_nats,
                "is_interior": bowl.is_interior,
            }
        arr_e = np.asarray(log_errs, dtype=np.float64)
        arr_r = np.asarray(regrets, dtype=np.float64)
        rule_evals[rule.name] = {
            "per_width": per_width,
            "rms_log_err": float(np.sqrt(np.mean(arr_e**2))),
            "max_abs_log_err": float(np.max(np.abs(arr_e))),
            "max_ratio_err": float(math.exp(float(np.max(np.abs(arr_e))))),
            "mean_loss_regret_nats": float(np.mean(arr_r)),
            "max_loss_regret_nats": float(np.max(arr_r)),
        }

    # De-confounded residual width drift test d^q holding Stage 2's fitted (p, r) fixed.
    points: list[tuple[int, float]] = []
    ref_d = int(d_ref_anchor["hidden_size"])
    ref_pred = stage2_ref_rule.predict_lr(
        tokens=float(d_ref_anchor["tokens"]),
        tpb=float(d_ref_anchor["tpb"]),
        hidden_size=float(ref_d),
    )
    points.append((ref_d, math.log(float(d_ref_anchor["lr_opt"]) / ref_pred)))
    for d in sorted(held_out_bowls):
        meta, bowl = held_out_bowls[d]
        s2_pred = stage2_ref_rule.predict_lr(
            tokens=float(meta["tokens"]),
            tpb=float(meta["tpb"]),
            hidden_size=float(d),
        )
        points.append((d, math.log(bowl.lr_opt / s2_pred)))

    widths = np.asarray([float(p[0]) for p in points], dtype=np.float64)
    resids = np.asarray([float(p[1]) for p in points], dtype=np.float64)
    X_q = np.column_stack([np.ones(len(widths)), np.log(widths)])
    beta_q, _, _, _ = np.linalg.lstsq(X_q, resids, rcond=None)
    fit_resid = resids - X_q @ beta_q
    s2_q = float(np.sum(fit_resid**2) / max(1, len(widths) - 2))
    cov_q = s2_q * np.linalg.inv(X_q.T @ X_q)
    q_hat = float(beta_q[1])
    q_se = math.sqrt(max(0.0, float(cov_q[1, 1])))
    diffs = np.diff(resids)
    is_monotonic = bool(np.all(diffs > 0.0) or np.all(diffs < 0.0))
    significant = bool(q_se > 0.0 and abs(q_hat) > 2.0 * q_se)
    adopt_nonzero_q = is_monotonic and significant

    return {
        "rule_evaluations": rule_evals,
        "deconfounded_width_drift": {
            "reference_stage2_rule": stage2_ref_rule.name,
            "widths": [int(p[0]) for p in points],
            "log_residuals_vs_stage2": [float(p[1]) for p in points],
            "q_hat": q_hat,
            "q_se": q_se,
            "intercept_shift": float(beta_q[0]),
            "is_monotonic": is_monotonic,
            "exceeds_2se": significant,
            "adopt_nonzero_q": adopt_nonzero_q,
        },
    }
