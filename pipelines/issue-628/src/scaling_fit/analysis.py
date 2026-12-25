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
        center = (
            float(stage1_lr_opt) * math.sqrt(float(gbs) / float(gbs_ref)) * float(center_factor)
        )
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
    valid_pairs = [(i, float(y_np[i]), trial_ids[i]) for i in fit.valid_indices]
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
            self.A
            * (float(tokens) ** self.p)
            * (float(tpb) ** self.r)
            * (float(hidden_size) ** self.q)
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
            math.log(
                rule.predict_lr(tokens=float(r["tokens"]), tpb=float(r["tpb"])) / float(r["lr_opt"])
            )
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
        grid = [float(center * math.exp(half_span * (2.0 * i / 4.0 - 1.0))) for i in range(5)]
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


def _interp_log_lr_loss(
    lr_pred: float, lrs: list[float] | np.ndarray, losses: list[float] | np.ndarray
) -> float:
    """Piecewise-linear interpolation of loss in log(lr) space (clamped to grid endpoints)."""
    lr_arr = np.asarray(lrs, dtype=np.float64)
    loss_arr = np.asarray(losses, dtype=np.float64)
    order = np.argsort(lr_arr)
    return float(np.interp(math.log(float(lr_pred)), np.log(lr_arr[order]), loss_arr[order]))


def _compute_width_drift_for_ref(
    *,
    stage2_ref_rule: CandidateLrRule,
    held_out_bowls: dict[int, tuple[dict[str, Any], LocalQuadraticBowl]],
    d_ref_anchor: dict[str, Any],
) -> dict[str, Any]:
    """Compute de-confounded residual width drift d^q against one Stage 2 reference rule.

    Computes both:
    - `q_free` (`q_hat` / `q_se`): OLS slope of `log(lr_emp / lr_pred) = c + q * log(d)` across
      `d = 384` and all Stage 3 held-out widths.
    - `q_anchored` (`q_anchored_se`): OLS slope through the `d = d_ref` anchor
      (`log(lr_emp / lr_pred) - resid_ref = q * log(d / d_ref)`).
    """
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

    # Free-intercept OLS across all widths (including d_ref).
    X_q = np.column_stack([np.ones(len(widths)), np.log(widths)])
    beta_q, _, _, _ = np.linalg.lstsq(X_q, resids, rcond=None)
    fit_resid = resids - X_q @ beta_q
    s2_q = float(np.sum(fit_resid**2) / max(1, len(widths) - 2))
    cov_q = s2_q * np.linalg.inv(X_q.T @ X_q)
    q_free = float(beta_q[1])
    q_free_se = math.sqrt(max(0.0, float(cov_q[1, 1])))

    # Anchored-at-d_ref OLS: y_shift = q * log(d / d_ref) over held-out widths.
    x_anc = np.log(widths[1:] / float(ref_d))
    y_anc = resids[1:] - resids[0]
    denom_anc = float(np.sum(x_anc**2))
    q_anchored = float(np.sum(x_anc * y_anc) / denom_anc) if denom_anc > 0.0 else 0.0
    resid_anc = y_anc - q_anchored * x_anc
    s2_anc = float(np.sum(resid_anc**2) / max(1, len(x_anc) - 1))
    q_anchored_se = math.sqrt(max(0.0, s2_anc / denom_anc)) if denom_anc > 0.0 else 0.0

    diffs = np.diff(resids)
    is_monotonic = bool(np.all(diffs > 0.0) or np.all(diffs < 0.0))
    significant_free = bool(q_free_se > 0.0 and abs(q_free) > 2.0 * q_free_se)
    significant_anchored = bool(q_anchored_se > 0.0 and abs(q_anchored) > 2.0 * q_anchored_se)
    adopt_nonzero_q = is_monotonic and significant_free

    return {
        "reference_stage2_rule": stage2_ref_rule.name,
        "widths": [int(p[0]) for p in points],
        "log_residuals_vs_stage2": [float(p[1]) for p in points],
        "q_hat": q_free,
        "q_se": q_free_se,
        "q_free": q_free,
        "q_free_se": q_free_se,
        "q_anchored": q_anchored,
        "q_anchored_se": q_anchored_se,
        "intercept_shift": float(beta_q[0]),
        "is_monotonic": is_monotonic,
        "exceeds_2se": significant_free,
        "exceeds_2se_free": significant_free,
        "exceeds_2se_anchored": significant_anchored,
        "adopt_nonzero_q": adopt_nonzero_q,
    }


def evaluate_stage3_transfer_and_width_drift(
    *,
    rules: list[CandidateLrRule],
    stage2_ref_rule: CandidateLrRule,
    held_out_bowls: dict[int, tuple[dict[str, Any], LocalQuadraticBowl]],
    d_ref_anchor: dict[str, Any],
    held_out_bowls_unweighted: dict[int, tuple[dict[str, Any], LocalQuadraticBowl]] | None = None,
    raw_grids: dict[int, dict[str, list[float]]] | None = None,
) -> dict[str, Any]:
    """Score candidate rules on held-out Stage 3 bowls and test de-confounded d^q width drift.

    `held_out_bowls` maps hidden_size d -> (meta_dict with tokens/tpb, LocalQuadraticBowl).
    `d_ref_anchor` contains `{hidden_size: 384, tokens: 3.5e9, tpb: 262144, lr_opt: ...}`.
    Optional `held_out_bowls_unweighted` and `raw_grids` (`{d: {"lrs": [...], "loss_10_1": [...], "loss_1_1": [...]}}`)
    enable 1:1 unweighted regrets and piecewise-linear interpolated regrets in millinats.
    """
    rule_evals: dict[str, Any] = {}
    for rule in rules:
        per_width: dict[str, Any] = {}
        log_errs: list[float] = []
        regrets_q10: list[float] = []
        regrets_q1: list[float] = []
        regrets_lin10: list[float] = []
        regrets_lin1: list[float] = []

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
            regrets_q10.append(regret_nats)

            pw_entry: dict[str, Any] = {
                "lr_pred": lr_pred,
                "lr_emp_opt": bowl.lr_opt,
                "ratio_pred_to_emp": ratio,
                "log_err": log_err,
                "bowl_loss_opt": bowl.loss_opt,
                "bowl_loss_at_pred": bowl.eval_loss(lr_pred),
                "loss_regret_nats": regret_nats,
                "quad_regret_10_1_mnats": regret_nats * 1000.0,
                "is_interior": bowl.is_interior,
            }

            if held_out_bowls_unweighted is not None and d in held_out_bowls_unweighted:
                _, bowl_u = held_out_bowls_unweighted[d]
                regret_u_nats = max(0.0, bowl_u.eval_loss(lr_pred) - bowl_u.loss_opt)
                regrets_q1.append(regret_u_nats)
                pw_entry["lr_emp_opt_1_1"] = bowl_u.lr_opt
                pw_entry["quad_regret_1_1_mnats"] = regret_u_nats * 1000.0

            if raw_grids is not None and d in raw_grids:
                g = raw_grids[d]
                l10_interp = _interp_log_lr_loss(lr_pred, g["lrs"], g["loss_10_1"])
                lin10_nats = max(0.0, l10_interp - min(g["loss_10_1"]))
                regrets_lin10.append(lin10_nats)
                pw_entry["lin_interp_loss_10_1"] = l10_interp
                pw_entry["lin_regret_10_1_mnats"] = lin10_nats * 1000.0

                if "loss_1_1" in g:
                    l1_interp = _interp_log_lr_loss(lr_pred, g["lrs"], g["loss_1_1"])
                    lin1_nats = max(0.0, l1_interp - min(g["loss_1_1"]))
                    regrets_lin1.append(lin1_nats)
                    pw_entry["lin_interp_loss_1_1"] = l1_interp
                    pw_entry["lin_regret_1_1_mnats"] = lin1_nats * 1000.0

            per_width[f"d{d}"] = pw_entry

        arr_e = np.asarray(log_errs, dtype=np.float64)
        arr_r = np.asarray(regrets_q10, dtype=np.float64)
        summary_entry: dict[str, Any] = {
            "per_width": per_width,
            "rms_log_err": float(np.sqrt(np.mean(arr_e**2))),
            "max_abs_log_err": float(np.max(np.abs(arr_e))),
            "max_ratio_err": float(math.exp(float(np.max(np.abs(arr_e))))),
            "mean_loss_regret_nats": float(np.mean(arr_r)),
            "max_loss_regret_nats": float(np.max(arr_r)),
            "mean_quad_regret_10_1_mnats": float(np.mean(arr_r) * 1000.0),
            "max_quad_regret_10_1_mnats": float(np.max(arr_r) * 1000.0),
        }
        if regrets_q1:
            arr_u = np.asarray(regrets_q1, dtype=np.float64)
            summary_entry["mean_quad_regret_1_1_mnats"] = float(np.mean(arr_u) * 1000.0)
            summary_entry["max_quad_regret_1_1_mnats"] = float(np.max(arr_u) * 1000.0)
        if regrets_lin10:
            arr_l10 = np.asarray(regrets_lin10, dtype=np.float64)
            summary_entry["mean_lin_regret_10_1_mnats"] = float(np.mean(arr_l10) * 1000.0)
            summary_entry["max_lin_regret_10_1_mnats"] = float(np.max(arr_l10) * 1000.0)
        if regrets_lin1:
            arr_l1 = np.asarray(regrets_lin1, dtype=np.float64)
            summary_entry["mean_lin_regret_1_1_mnats"] = float(np.mean(arr_l1) * 1000.0)
            summary_entry["max_lin_regret_1_1_mnats"] = float(np.max(arr_l1) * 1000.0)
        rule_evals[rule.name] = summary_entry

    width_drift = _compute_width_drift_for_ref(
        stage2_ref_rule=stage2_ref_rule,
        held_out_bowls=held_out_bowls,
        d_ref_anchor=d_ref_anchor,
    )

    return {
        "rule_evaluations": rule_evals,
        "deconfounded_width_drift": width_drift,
    }


def _fit_steps_power_law(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Fit lr_opt = A * S^alpha (free slope) and lr_opt = A_fix * S^(-0.5) on a list of bowl dicts."""
    n = len(rows)
    log_s = np.asarray([math.log(float(r["steps_S"])) for r in rows], dtype=np.float64)
    log_lr = np.asarray([math.log(float(r["lr_opt"])) for r in rows], dtype=np.float64)
    ss_tot = float(np.sum((log_lr - np.mean(log_lr)) ** 2))

    # Free-slope OLS
    X = np.column_stack([np.ones(n), log_s])
    beta, _, _, _ = np.linalg.lstsq(X, log_lr, rcond=None)
    resid = log_lr - X @ beta
    s2_v = float(np.sum(resid**2) / max(1, n - 2))
    cov = s2_v * np.linalg.inv(X.T @ X)
    r2_free = 1.0 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0.0 else 1.0

    # Fixed alpha = -0.5 OLS
    log_a_fix = float(np.mean(log_lr + 0.5 * log_s))
    resid_fix = log_lr - (log_a_fix - 0.5 * log_s)
    r2_fix = 1.0 - float(np.sum(resid_fix**2)) / ss_tot if ss_tot > 0.0 else 1.0

    return {
        "n_bowls": n,
        "free_slope": {
            "A": float(math.exp(float(beta[0]))),
            "alpha": float(beta[1]),
            "alpha_se": math.sqrt(max(0.0, float(cov[1, 1]))),
            "r_squared": float(r2_free),
            "rms_log_err": float(np.sqrt(np.mean(resid**2))),
            "max_ratio_err": float(math.exp(float(np.max(np.abs(resid))))),
        },
        "fixed_minus_half": {
            "A": float(math.exp(log_a_fix)),
            "alpha": -0.5,
            "r_squared": float(r2_fix),
            "rms_log_err": float(np.sqrt(np.mean(resid_fix**2))),
            "max_ratio_err": float(math.exp(float(np.max(np.abs(resid_fix))))),
        },
    }


def _extract_tripwire_row(
    *,
    label: str,
    stage: str,
    trial_id: str,
    hidden_size: int,
    num_gpus: int,
    gbs: int,
    muonh_lr: float,
    role: str,
    wall_seconds: float | None,
    tw: dict[str, Any],
) -> dict[str, Any]:
    """Extract compact stability tripwire & throughput/MFU summary for one run."""

    def _g(metric: str, stat: str) -> float | None:
        m = tw.get(metric)
        if not isinstance(m, dict):
            return None
        v = m.get(stat)
        return float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else None

    return {
        "label": label,
        "stage": stage,
        "trial_id": trial_id,
        "hidden_size": hidden_size,
        "num_gpus": num_gpus,
        "gbs": gbs,
        "muonh_lr": muonh_lr,
        "role": role,
        "wall_seconds": float(wall_seconds) if wall_seconds is not None else None,
        "mfu_pct_steady_median": _g("throughput/mfu", "steady_median"),
        "tok_s_per_gpu_steady_median": _g("throughput/tokens_per_second_per_gpu", "steady_median"),
        "tok_s_total_steady_median": _g("throughput/tokens_per_second", "steady_median"),
        "peak_mem_gb_max": _g("system/peak_mem_gb", "max"),
        "grad_norm_p95": _g("optim/grad_norm", "p95"),
        "grad_norm_max": _g("optim/grad_norm", "max"),
        "hyperball_max_drift_max": _g("optim/hyperball_max_drift", "max"),
        "update_weight_ratio_steady_median": _g("optim/update_weight_ratio", "steady_median"),
        "logits_max_abs_max": _g("logits/max_abs", "max"),
        "residual_rms_last10pct_mean": _g("activations/residual_rms", "last_10pct_mean"),
        "residual_rms_p95": _g("activations/residual_rms", "p95"),
        "residual_rms_max": _g("activations/residual_rms", "max"),
        "moe_dead_experts_max": _g("moe/dead_experts", "max"),
        "moe_dead_experts_last10pct_mean": _g("moe/dead_experts", "last_10pct_mean"),
        "moe_max_load_ratio_steady_median": _g("moe/max_load_ratio", "steady_median"),
        "moe_max_load_ratio_worst_layer_steady_median": _g(
            "moe/max_load_ratio_worst_layer", "steady_median"
        ),
        "moe_routing_entropy_norm_steady_median": _g("moe/routing_entropy_norm", "steady_median"),
        "mamba_decay_rate_max": _g("mamba/decay_rate_max", "max"),
    }


def analyze_stage3_results(
    *,
    stage1_analysis_path: Path,
    stage2_analysis_path: Path,
    stage3_results_dir: Path,
    stage1_ledger_db: Path | None = None,
) -> dict[str, Any]:
    """Run complete Stage 3 analysis across all 20 held-out runs + Stage 1/2 reconciliation."""
    s1 = json.loads(stage1_analysis_path.read_text())
    s2 = json.loads(stage2_analysis_path.read_text())

    results: dict[str, dict[str, Any]] = {}
    for p in sorted(stage3_results_dir.glob("*.json")):
        rec = json.loads(p.read_text())
        results[str(rec["trial_id"])] = rec

    completed_count = sum(1 for r in results.values() if r.get("status") == "completed")

    # 1. Fit local log-LR quadratic bowls for d=512, 768, 1024 on both 10:1 and 1:1 losses.
    bowls_10_1: dict[int, tuple[dict[str, Any], LocalQuadraticBowl]] = {}
    bowls_1_1: dict[int, tuple[dict[str, Any], LocalQuadraticBowl]] = {}
    bowls_summary: dict[str, Any] = {}
    raw_grids: dict[int, dict[str, list[float]]] = {}

    for cfg in STAGE3_HELD_OUT_CONFIGS:
        d = int(cfg["hidden_size"])
        tpb = int(cfg["gbs"]) * PINNED_SEQ_LEN
        meta = dict(cfg)
        meta["tpb"] = tpb
        meta["steps_S"] = float(cfg["tokens"]) / float(tpb)

        lrs: list[float] = []
        losses_10: list[float] = []
        losses_1: list[float] = []
        points_table: list[dict[str, Any]] = []
        for i in range(5):
            tid = f"s3-d{d}-lr0{i}"
            rec = results[tid]
            lr_v = float(rec["trial_spec"]["muonh_lr"])
            l10_v = float(rec["primary_loss"])
            l1_v = float(rec["primary_loss_unweighted"])
            lrs.append(lr_v)
            losses_10.append(l10_v)
            losses_1.append(l1_v)
            points_table.append(
                {
                    "trial_id": tid,
                    "muonh_lr": lr_v,
                    "loss_10_1": l10_v,
                    "loss_1_1": l1_v,
                    "wall_seconds": float(rec["wall_seconds"]),
                    "wandb_run_id": rec.get("wandb_run_id"),
                }
            )

        b10_5 = fit_local_log_lr_quadratic(lrs, losses_10, max_window_points=5)
        b10_3 = fit_local_log_lr_quadratic(lrs, losses_10, max_window_points=3)
        b1_5 = fit_local_log_lr_quadratic(lrs, losses_1, max_window_points=5)
        b1_3 = fit_local_log_lr_quadratic(lrs, losses_1, max_window_points=3)

        bowls_10_1[d] = (meta, b10_5)
        bowls_1_1[d] = (meta, b1_5)
        raw_grids[d] = {"lrs": lrs, "loss_10_1": losses_10, "loss_1_1": losses_1}
        bowls_summary[f"d{d}"] = {
            "meta": meta,
            "grid_points": points_table,
            "loss_10_1_quad_5pt": asdict(b10_5),
            "loss_10_1_quad_3pt_crosscheck": asdict(b10_3),
            "loss_1_1_quad_5pt": asdict(b1_5),
            "loss_1_1_quad_3pt_crosscheck": asdict(b1_3),
        }

    # 2. Score all 6 Stage 2 candidate rules + de-confounded width drift test.
    rules = [CandidateLrRule(**rd) for rd in s2["rule_fits"]["rules"].values()]
    rule_map = {r.name: r for r in rules}
    s1_opt_params = s1["optimum"]["gp_optimum_params"]
    d_ref_anchor = {
        "hidden_size": PINNED_D_REF,
        "tokens": PINNED_D_MAX_TOKENS,
        "tpb": PINNED_TPB_REF,
        "lr_opt": float(s1_opt_params["muonh_lr"]),
    }

    transfer_eval = evaluate_stage3_transfer_and_width_drift(
        rules=rules,
        stage2_ref_rule=rule_map["wsm_refit_r_fixed"],
        held_out_bowls=bowls_10_1,
        d_ref_anchor=d_ref_anchor,
        held_out_bowls_unweighted=bowls_1_1,
        raw_grids=raw_grids,
    )

    # Sensitivity of de-confounded d^q across alternative Stage 2 reference rules.
    width_drift_sensitivity = {
        ref_name: _compute_width_drift_for_ref(
            stage2_ref_rule=rule_map[ref_name],
            held_out_bowls=bowls_10_1,
            d_ref_anchor=d_ref_anchor,
        )
        for ref_name in (
            "wsm_refit_r_fixed",
            "wsm_refit_free_pr",
            "theoretical_completed",
            "theoretical_completed_refit_intercept",
        )
    }

    # Also compute Stage 2 in-sample quadratic loss regrets (mnats) for all 6 rules.
    stage2_regrets: dict[str, dict[str, float]] = {}
    for rule in rules:
        regs = []
        for opt in s2["stage2_optima"]:
            b = s2["bowls_by_gbs_horizon"][opt["cell"]]
            a, bb, c = b["coeffs"]
            lr_p = rule.predict_lr(tokens=float(opt["tokens"]), tpb=float(opt["tpb"]))
            x = math.log(lr_p)
            loss_p = a * x * x + bb * x + c
            regs.append(max(0.0, loss_p - float(b["loss_opt"])) * 1000.0)
        stage2_regrets[rule.name] = {
            "mean_quad_regret_10_1_mnats": float(np.mean(regs)),
            "max_quad_regret_10_1_mnats": float(np.max(regs)),
        }

    # 3. Unified lr_opt vs total training steps S = D / tpb across all 19 empirical bowls.
    bowls_19: list[dict[str, Any]] = [
        {
            "stage": "s1",
            "label": "s1_d384_g32_3p5b",
            "hidden_size": PINNED_D_REF,
            "gbs": 32,
            "tpb": PINNED_TPB_REF,
            "tokens": PINNED_D_MAX_TOKENS,
            "steps_S": float(PINNED_D_MAX_TOKENS) / float(PINNED_TPB_REF),
            "lr_opt": float(s1_opt_params["muonh_lr"]),
            "implied_A_sqrt_S": float(s1_opt_params["muonh_lr"])
            * math.sqrt(float(PINNED_D_MAX_TOKENS) / float(PINNED_TPB_REF)),
        }
    ]
    for opt in s2["stage2_optima"]:
        s_val = float(opt["tokens"]) / float(opt["tpb"])
        lr_v = float(opt["lr_opt"])
        bowls_19.append(
            {
                "stage": "s2",
                "label": f"s2_{opt['cell']}",
                "hidden_size": PINNED_D_REF,
                "gbs": int(opt["gbs"]),
                "tpb": int(opt["tpb"]),
                "tokens": int(opt["tokens"]),
                "steps_S": s_val,
                "lr_opt": lr_v,
                "implied_A_sqrt_S": lr_v * math.sqrt(s_val),
            }
        )
    for d in sorted(bowls_10_1):
        meta, bowl = bowls_10_1[d]
        s_val = float(meta["steps_S"])
        bowls_19.append(
            {
                "stage": "s3",
                "label": f"s3_d{d}_g{meta['gbs']}_{int(meta['tokens']) // 1_000_000_000}b",
                "hidden_size": d,
                "gbs": int(meta["gbs"]),
                "tpb": int(meta["tpb"]),
                "tokens": int(meta["tokens"]),
                "steps_S": s_val,
                "lr_opt": bowl.lr_opt,
                "implied_A_sqrt_S": bowl.lr_opt * math.sqrt(s_val),
            }
        )

    # Joint (D, tpb, d) OLS diagnostic across all 19 bowls.
    log_D = np.asarray([math.log(float(r["tokens"])) for r in bowls_19], dtype=np.float64)
    log_T = np.asarray([math.log(float(r["tpb"])) for r in bowls_19], dtype=np.float64)
    log_d = np.asarray([math.log(float(r["hidden_size"])) for r in bowls_19], dtype=np.float64)
    log_lr = np.asarray([math.log(float(r["lr_opt"])) for r in bowls_19], dtype=np.float64)
    X19 = np.column_stack([np.ones(len(bowls_19)), log_D, log_T, log_d])
    b19, _, _, _ = np.linalg.lstsq(X19, log_lr, rcond=None)
    r19 = log_lr - X19 @ b19
    cov19 = (float(np.sum(r19**2)) / max(1, len(bowls_19) - 4)) * np.linalg.inv(X19.T @ X19)
    ss_tot19 = float(np.sum((log_lr - np.mean(log_lr)) ** 2))

    unified_steps_fit = {
        "bowls_19": sorted(bowls_19, key=lambda x: x["steps_S"]),
        "all_19_bowls": _fit_steps_power_law(bowls_19),
        "stage2_only_15": _fit_steps_power_law([r for r in bowls_19 if r["stage"] == "s2"]),
        "stage1_and_stage3_4": _fit_steps_power_law(
            [r for r in bowls_19 if r["stage"] in ("s1", "s3")]
        ),
        "stage3_only_3": _fit_steps_power_law([r for r in bowls_19 if r["stage"] == "s3"]),
        "all_19_joint_D_tpb_d_diagnostic": {
            "A": float(math.exp(float(b19[0]))),
            "p": float(b19[1]),
            "p_se": math.sqrt(max(0.0, float(cov19[1, 1]))),
            "r": float(b19[2]),
            "r_se": math.sqrt(max(0.0, float(cov19[2, 2]))),
            "q": float(b19[3]),
            "q_se": math.sqrt(max(0.0, float(cov19[3, 3]))),
            "r_squared": float(1.0 - float(np.sum(r19**2)) / ss_tot19),
            "rms_log_err": float(np.sqrt(np.mean(r19**2))),
        },
        "stage2_in_sample_regrets": stage2_regrets,
    }

    # 4. d=768 paired WSM vs WSD cooldown comparison (lr00, lr01, lr02).
    wsd_pairs: list[dict[str, Any]] = []
    for k in ("lr00", "lr01", "lr02"):
        wsm = results[f"s3-d768-{k}"]
        wsd = results[f"s3-d768-wsd-{k}"]
        wsm_m = wsm["val_wsm"]["8p0b"]
        wsd_m = wsd["val_live"]
        wsd_pairs.append(
            {
                "lr_slot": k,
                "muonh_lr": float(wsm["trial_spec"]["muonh_lr"]),
                "wsm_trial_id": wsm["trial_id"],
                "wsd_trial_id": wsd["trial_id"],
                "wsm_loss_10_1": float(wsm["primary_loss"]),
                "wsd_loss_10_1": float(wsd["primary_loss"]),
                "delta_wsd_minus_wsm_10_1_mnats": (
                    float(wsd["primary_loss"]) - float(wsm["primary_loss"])
                )
                * 1000.0,
                "wsm_loss_1_1": float(wsm["primary_loss_unweighted"]),
                "wsd_loss_1_1": float(wsd["primary_loss_unweighted"]),
                "delta_wsd_minus_wsm_1_1_mnats": (
                    float(wsd["primary_loss_unweighted"]) - float(wsm["primary_loss_unweighted"])
                )
                * 1000.0,
                "wsm_novel_loss_10_1": float(wsm_m["tier/novel/loss"]),
                "wsd_novel_loss_10_1": float(wsd_m["tier/novel/loss"]),
                "wsm_homologous_loss_10_1": float(wsm_m["tier/homologous/loss"]),
                "wsd_homologous_loss_10_1": float(wsd_m["tier/homologous/loss"]),
            }
        )
    wsd_vs_wsm = {
        "hidden_size": 768,
        "tokens": 8_000_000_000,
        "gbs": 32,
        "branch_fraction": 0.80,
        "decay_curve": "1-sqrt",
        "min_lr_ratio": 0.05,
        "pairs": wsd_pairs,
        "best_wsm_slot": min(wsd_pairs, key=lambda x: x["wsm_loss_10_1"])["lr_slot"],
        "best_wsd_slot": min(wsd_pairs, key=lambda x: x["wsd_loss_10_1"])["lr_slot"],
        "best_wsd_minus_best_wsm_10_1_mnats": (
            min(x["wsd_loss_10_1"] for x in wsd_pairs) - min(x["wsm_loss_10_1"] for x in wsd_pairs)
        )
        * 1000.0,
    }

    # 5. d=768 adam_to_muon_ratio flanking check (0.33x / 1.0x / 3.0x).
    base_rat = results["s3-d768-lr01"]
    ratio_rows: list[dict[str, Any]] = []
    for mult_label, mult_val, tid in (
        ("0.33x", 1.0 / 3.0, "s3-d768-rat-0p33x"),
        ("1.00x", 1.0, "s3-d768-lr01"),
        ("3.00x", 3.0, "s3-d768-rat-3p0x"),
    ):
        r = results[tid]
        ratio_rows.append(
            {
                "multiplier_label": mult_label,
                "multiplier": mult_val,
                "trial_id": tid,
                "muonh_lr": float(r["trial_spec"]["muonh_lr"]),
                "adam_to_muon_ratio": float(r["trial_spec"]["adam_to_muon_ratio"]),
                "adam_lr": float(r["trial_spec"]["muonh_lr"])
                * float(r["trial_spec"]["adam_to_muon_ratio"]),
                "loss_10_1": float(r["primary_loss"]),
                "delta_vs_1x_10_1_mnats": (
                    float(r["primary_loss"]) - float(base_rat["primary_loss"])
                )
                * 1000.0,
                "loss_1_1": float(r["primary_loss_unweighted"]),
                "delta_vs_1x_1_1_mnats": (
                    float(r["primary_loss_unweighted"]) - float(base_rat["primary_loss_unweighted"])
                )
                * 1000.0,
            }
        )
    adam_to_muon_ratio_check = {
        "hidden_size": 768,
        "muonh_lr": float(base_rat["trial_spec"]["muonh_lr"]),
        "calibrated_ratio": float(base_rat["trial_spec"]["adam_to_muon_ratio"]),
        "rows": ratio_rows,
        "calibrated_1x_is_best": bool(
            min(ratio_rows, key=lambda x: x["loss_10_1"])["multiplier_label"] == "1.00x"
        ),
    }

    # 6. Scale stability tripwires & throughput/MFU summary across d=384, 512, 768, 1024.
    tripwire_rows: list[dict[str, Any]] = []
    if stage1_ledger_db is not None and stage1_ledger_db.exists():
        conn = sqlite3.connect(str(stage1_ledger_db))
        conn.row_factory = sqlite3.Row
        try:
            row_s1 = conn.execute(
                "SELECT result_json FROM trials WHERE trial_id = 's1-t0393'"
            ).fetchone()
            if row_s1 and row_s1["result_json"]:
                r_s1 = json.loads(row_s1["result_json"])
                tripwire_rows.append(
                    _extract_tripwire_row(
                        label="d384_s1_opt",
                        stage="s1",
                        trial_id="s1-t0393",
                        hidden_size=384,
                        num_gpus=1,
                        gbs=32,
                        muonh_lr=float(r_s1["trial_spec"]["muonh_lr"]),
                        role="optimal_lr",
                        wall_seconds=r_s1.get("wall_seconds"),
                        tw=r_s1.get("tripwire_summary") or {},
                    )
                )
        finally:
            conn.close()

    s2_by_id = {r["trial_id"]: r for r in s2["runs"]}
    for label, tid, role in (
        ("d384_s2_g32_opt", "s2-g32-lr04", "optimal_lr"),
        ("d384_s2_g32_hi", "s2-g32-lr08", "high_lr_wall"),
        ("d384_s2_g64_hi", "s2-g64-lr08", "high_lr_wall"),
    ):
        if tid in s2_by_id:
            r_s2 = s2_by_id[tid]
            tripwire_rows.append(
                _extract_tripwire_row(
                    label=label,
                    stage="s2",
                    trial_id=tid,
                    hidden_size=384,
                    num_gpus=1,
                    gbs=int(r_s2["gbs"]),
                    muonh_lr=float(r_s2["muonh_lr"]),
                    role=role,
                    wall_seconds=r_s2.get("wall_seconds"),
                    tw=r_s2.get("tripwire_summary") or {},
                )
            )

    s3_tripwire_targets = (
        ("d512_s3_opt", "s3-d512-lr02", 4, "optimal_lr"),
        ("d512_s3_hi", "s3-d512-lr04", 4, "high_lr_wall"),
        ("d768_s3_opt", "s3-d768-lr01", 8, "optimal_lr"),
        ("d768_s3_hi", "s3-d768-lr04", 8, "high_lr_wall"),
        ("d768_s3_wsd_best", "s3-d768-wsd-lr02", 8, "wsd_best"),
        ("d1024_s3_opt", "s3-d1024-lr02", 8, "optimal_lr"),
        ("d1024_s3_hi", "s3-d1024-lr04", 8, "high_lr_wall"),
    )
    for label, tid, n_gpus, role in s3_tripwire_targets:
        r = results[tid]
        ts = r["trial_spec"]
        tripwire_rows.append(
            _extract_tripwire_row(
                label=label,
                stage="s3",
                trial_id=tid,
                hidden_size=int(ts["hidden_size"]),
                num_gpus=n_gpus,
                gbs=int(ts["global_batch_size"]),
                muonh_lr=float(ts["muonh_lr"]),
                role=role,
                wall_seconds=r.get("wall_seconds"),
                tw=r.get("tripwire_summary") or {},
            )
        )

    # 7. Winning rule selection (ranked by held-out rms_log_err and 10:1 regret).
    ranked_rules = sorted(
        transfer_eval["rule_evaluations"].items(),
        key=lambda kv: (kv[1]["rms_log_err"], kv[1]["mean_quad_regret_10_1_mnats"]),
    )
    winner_name = ranked_rules[0][0]
    winner_rule = rule_map[winner_name]

    return {
        "counts": {
            "total_stage3_runs": len(results),
            "completed_stage3_runs": completed_count,
            "diverged_stage3_runs": sum(
                1 for r in results.values() if r.get("status") == "diverged"
            ),
            "all_bowls_interior_10_1": all(b.is_interior for _, b in bowls_10_1.values()),
            "all_bowls_interior_1_1": all(b.is_interior for _, b in bowls_1_1.values()),
        },
        "held_out_bowls": bowls_summary,
        "rule_evaluations": transfer_eval["rule_evaluations"],
        "rule_ranking": [name for name, _ in ranked_rules],
        "selected_rule": asdict(winner_rule),
        "deconfounded_width_drift": transfer_eval["deconfounded_width_drift"],
        "deconfounded_width_drift_sensitivity": width_drift_sensitivity,
        "unified_steps_power_law": unified_steps_fit,
        "d768_wsd_vs_wsm": wsd_vs_wsm,
        "d768_adam_to_muon_ratio_check": adam_to_muon_ratio_check,
        "tripwires_and_throughput": tripwire_rows,
    }
