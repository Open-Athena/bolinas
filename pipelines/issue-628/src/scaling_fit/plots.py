"""Deterministic publication-grade SVG figures for Issue #628."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scaling_fit.bo import fit_decoupled_gps
from scaling_fit.search_space import (
    SEARCH_DIM_NAMES,
    STAGE1_SEARCH_DIMS,
)

matplotlib.rcParams.update(
    {
        "svg.fonttype": "none",
        "svg.hashsalt": "issue-628-mdna2-scaling-v1",
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.0,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    }
)

RULE_COLORS: dict[str, str] = {
    "delphi_completed": "#1f77b4",
    "theoretical_completed": "#ff7f0e",
    "wsm_refit_r_fixed": "#2ca02c",
    "wsm_refit_free_pr": "#d62728",
}

RULE_LABELS: dict[str, str] = {
    "delphi_completed": "Delphi Complete(d) (p=-0.30, r=0.50)",
    "theoretical_completed": "Theoretical Complete(d) (p=-0.50, r=0.50)",
    "wsm_refit_r_fixed": "WSM refit (r=0.50 fixed)",
    "wsm_refit_free_pr": "WSM refit (free p, r)",
}


def _save_deterministic_svg(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_path,
        format="svg",
        bbox_inches="tight",
        metadata={"Date": None, "Creator": "scaling_fit.plots"},
    )
    plt.close(fig)


def plot_fig1_stage1_bo_landscape(
    *,
    stage1_ledger_db: Path,
    stage1_analysis: dict[str, Any],
    out_path: Path,
) -> None:
    """Figure 1: Stage 1 7D BoTorch convergence, 1D GP slices, and 4-horizon stability."""
    conn = sqlite3.connect(str(stage1_ledger_db))
    conn.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in conn.execute("SELECT * FROM trials ORDER BY finished_at ASC")]
    finally:
        conn.close()

    X_obs, Y_raw, is_fail = [], [], []
    seq_valid_idx, seq_valid_loss = [], []
    seq_div_idx = []
    obs_counter = 0
    for r in rows:
        st = str(r["status"])
        if st == "completed" and r["primary_loss"] is not None and r["unit_coords_json"]:
            obs_counter += 1
            X_obs.append(json.loads(r["unit_coords_json"]))
            lv = float(r["primary_loss"])
            Y_raw.append(lv)
            is_fail.append(False)
            seq_valid_idx.append(obs_counter)
            seq_valid_loss.append(lv)
        elif st == "diverged" and r["unit_coords_json"]:
            obs_counter += 1
            X_obs.append(json.loads(r["unit_coords_json"]))
            Y_raw.append(float("nan"))
            is_fail.append(True)
            seq_div_idx.append(obs_counter)

    x_np = np.asarray(X_obs, dtype=np.float64)
    y_np = np.asarray(Y_raw, dtype=np.float64)
    f_np = np.asarray(is_fail, dtype=bool)
    cap_margin = float(stage1_analysis["optimum"].get("cap_margin", 0.025))
    fit = fit_decoupled_gps(x_np, y_np, f_np, cap_margin=cap_margin)
    u_opt = np.asarray(stage1_analysis["optimum"]["gp_optimum_u"], dtype=np.float64)

    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.2))
    ax_conv = axes[0, 0]
    best_so_far = np.minimum.accumulate(seq_valid_loss) if seq_valid_loss else np.array([])
    y_cap = float(np.min(seq_valid_loss)) + 0.08 if seq_valid_loss else 1.5
    ax_conv.scatter(
        seq_valid_idx,
        np.minimum(seq_valid_loss, y_cap),
        s=10,
        alpha=0.45,
        color="#4c78a8",
        label="Valid trials (capped)",
    )
    if len(best_so_far) > 0:
        ax_conv.plot(seq_valid_idx, best_so_far, color="#d62728", lw=2.0, label="Best observed")
    if seq_div_idx:
        ax_conv.scatter(
            seq_div_idx,
            [y_cap + 0.004] * len(seq_div_idx),
            s=14,
            marker="x",
            color="#e45756",
            alpha=0.7,
            label=f"Diverged (n={len(seq_div_idx)})",
        )
    ax_conv.set_title("Stage 1 BO Convergence (3.5B 10:1 Val)")
    ax_conv.set_xlabel("Completed trial #")
    ax_conv.set_ylabel("10:1 WSM val loss (nats)")
    ax_conv.legend(loc="upper right", frameon=True)

    # 7D GP posterior 1D slices through u_opt.
    grid = np.linspace(0.0, 1.0, 101, dtype=np.float64)
    slice_axes = [axes[0, 1], axes[0, 2], axes[0, 3], axes[1, 0], axes[1, 1], axes[1, 2], axes[1, 3]]
    sens = stage1_analysis["optimum"]["slice_sensitivity_nats"]
    for dim_idx, (dim, ax) in enumerate(zip(STAGE1_SEARCH_DIMS, slice_axes, strict=True)):
        pts = np.repeat(u_opt[None, :], len(grid), axis=0)
        pts[:, dim_idx] = grid
        mean_l, std_l, feas_p = fit.predict_loss_and_feas(pts)
        phys_x = np.asarray([dim.from_unit(float(g)) for g in grid], dtype=np.float64)
        opt_x = dim.from_unit(float(u_opt[dim_idx]))

        ax.plot(phys_x, mean_l, color="#1f77b4", lw=1.8, label="GP mean")
        ax.fill_between(
            phys_x, mean_l - 2.0 * std_l, mean_l + 2.0 * std_l, color="#1f77b4", alpha=0.18
        )
        ax.axvline(opt_x, color="#d62728", ls="--", lw=1.3)
        if dim.transform == "log":
            ax.set_xscale("log")
        infeas = feas_p < 0.90
        if np.any(infeas):
            ax.fill_between(
                phys_x,
                ax.get_ylim()[0],
                ax.get_ylim()[1],
                where=infeas,
                color="#e45756",
                alpha=0.12,
            )
        ax.set_title(f"{dim.name} (Δ={sens[dim.name]:.4f} nats)")
        ax.set_xlabel(f"opt={opt_x:.4g}")
        ax.set_ylabel("GP loss (nats)")

    fig.suptitle(
        f"Stage 1 Async BoTorch Sweep at d_ref=384, D=3.5B, GBS=32 "
        f"(valid={len(seq_valid_idx)}, diverged={len(seq_div_idx)})",
        fontsize=12,
        y=1.01,
    )
    fig.tight_layout()
    _save_deterministic_svg(fig, out_path)


def plot_fig2_stage2_dtpb_scaling(
    *,
    stage2_analysis: dict[str, Any],
    out_path: Path,
) -> None:
    """Figure 2: Stage 2 (GBS, D) 9-point LR bowls and 4-rule (D, tpb) scaling fit."""
    bowls = stage2_analysis["bowls_by_gbs_horizon"]
    rule_fits = stage2_analysis["rule_fits"]
    rules = rule_fits["rules"]

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.2))
    gbs_list = (16, 32, 64)
    horizon_colors = {
        "2p7b": "#1f77b4",
        "4p2b": "#ff7f0e",
        "6p5b": "#2ca02c",
        "9p8b": "#9467bd",
        "14p0b": "#d62728",
    }

    for ax, gbs in zip(axes[:3], gbs_list, strict=True):
        for h_name, col in horizon_colors.items():
            cell = bowls.get(f"g{gbs}_{h_name}")
            if not cell or "lrs" not in cell:
                continue
            lrs = np.asarray(cell["lrs"], dtype=np.float64)
            losses = np.asarray(cell["losses"], dtype=np.float64)
            ax.plot(lrs, losses, "o-", color=col, ms=4, lw=1.4, label=h_name)
            ax.axvline(float(cell["lr_opt"]), color=col, ls=":", lw=1.0, alpha=0.7)
        ax.set_xscale("log")
        ax.set_title(f"GBS={gbs} ({gbs * 8192 // 1024}k tok/step)")
        ax.set_xlabel("muonh_lr")
        ax.set_ylabel("10:1 WSM val loss (nats)")
        ax.legend(loc="upper right", fontsize=7.5)

    # Panel 4: log-log LR*(D) normalized by sqrt(tpb / tpb_ref) vs D with all 4 rules overlaid.
    ax_fit = axes[3]
    tpb_ref = 262144.0
    markers = {16: "s", 32: "o", 64: "^"}
    for gbs in gbs_list:
        pts_d, pts_lr = [], []
        for opt in stage2_analysis["stage2_optima"]:
            if int(opt["gbs"]) == gbs and opt.get("is_interior", True):
                pts_d.append(float(opt["tokens"]))
                pts_lr.append(float(opt["lr_opt"]) / math.sqrt(float(opt["tpb"]) / tpb_ref))
        if pts_d:
            ax_fit.scatter(
                pts_d,
                pts_lr,
                marker=markers[gbs],
                s=36,
                label=f"Empirical GBS={gbs}",
                zorder=5,
            )

    d_grid = np.geomspace(2.5e9, 1.5e10, 80)
    for rname in rule_fits["primary_rule_names"]:
        r = rules[rname]
        y_pred = [
            float(r["A"]) * (d_val ** float(r["p"])) * (tpb_ref ** float(r["r"]))
            for d_val in d_grid
        ]
        ax_fit.plot(
            d_grid,
            y_pred,
            color=RULE_COLORS.get(rname, "#333333"),
            lw=1.8,
            label=f"{rname} (p={r['p']:.2f}, r={r['r']:.2f})",
        )
    ax_fit.set_xscale("log")
    ax_fit.set_yscale("log")
    ax_fit.set_title("Normalized LR* vs Tokens D (tpb=262k)")
    ax_fit.set_xlabel("Training tokens D")
    ax_fit.set_ylabel("LR* / sqrt(tpb / 262k)")
    ax_fit.legend(loc="best", fontsize=7.0)

    fig.suptitle("Stage 2 Single-Width (D, tpb) WSM Learning-Rate Fit at d_ref=384", fontsize=11.5)
    fig.tight_layout()
    _save_deterministic_svg(fig, out_path)


def plot_fig3_stage3_heldout_transfer(
    *,
    stage3_analysis: dict[str, Any],
    out_path: Path,
) -> None:
    """Figure 3: Stage 3 held-out width bowls, 4-rule comparison, d^q drift, and WSD/ratio checks."""
    bowls = stage3_analysis["held_out_bowls"]
    evals = stage3_analysis["transfer"]["rule_evaluations"]
    drift = stage3_analysis["transfer"]["deconfounded_width_drift"]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 7.6))
    widths = (512, 768, 1024)

    for ax, d in zip(axes[0], widths, strict=True):
        b = bowls[f"d{d}"]
        lrs = np.asarray(b["lrs"], dtype=np.float64)
        losses = np.asarray(b["losses"], dtype=np.float64)
        ax.plot(lrs, losses, "ko-", ms=5, lw=1.8, label="WSM 10:1 val")
        x_dense = np.geomspace(float(lrs.min()), float(lrs.max()), 100)
        a_c, b_c, c_c = b["coeffs"]
        y_quad = [a_c * math.log(x) ** 2 + b_c * math.log(x) + c_c for x in x_dense]
        ax.plot(x_dense, y_quad, "k--", lw=1.0, alpha=0.6, label="Local quadratic")
        ax.axvline(float(b["lr_opt"]), color="black", ls=":", lw=1.3, label=f"Emp opt={b['lr_opt']:.4g}")
        for rname, col in RULE_COLORS.items():
            if rname in evals and f"d{d}" in evals[rname]["per_width"]:
                pred_lr = float(evals[rname]["per_width"][f"d{d}"]["lr_pred"])
                ax.axvline(pred_lr, color=col, lw=1.5, alpha=0.85, label=rname)
        ax.set_xscale("log")
        ax.set_title(f"Held-out d={d} (D={b['tokens']/1e9:.0f}B, GBS={b['gbs']})")
        ax.set_xlabel("muonh_lr")
        ax.set_ylabel("10:1 WSM val loss (nats)")
        ax.legend(loc="best", fontsize=7.0)

    # Bottom-left: Rule comparison (max ratio error & mean regret).
    ax_bar = axes[1, 0]
    rnames = [r for r in RULE_COLORS if r in evals]
    x_pos = np.arange(len(rnames))
    regrets_mnat = [float(evals[r]["mean_loss_regret_nats"]) * 1e3 for r in rnames]
    bars = ax_bar.bar(
        x_pos, regrets_mnat, color=[RULE_COLORS[r] for r in rnames], alpha=0.85
    )
    for bar, r in zip(bars, rnames, strict=True):
        err_pct = (float(evals[r]["max_ratio_err"]) - 1.0) * 100.0
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.05,
            f"max LR err\n{err_pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels([r.replace("_", "\n") for r in rnames], fontsize=7.5)
    ax_bar.set_ylabel("Mean held-out regret (mnats)")
    ax_bar.set_title("Head-to-Head Held-Out Rule Regret")

    # Bottom-middle: De-confounded d^q residual test.
    ax_q = axes[1, 1]
    w_arr = np.asarray(drift["widths"], dtype=np.float64)
    res_arr = np.asarray(drift["log_residuals_vs_stage2"], dtype=np.float64)
    ax_q.scatter(w_arr, res_arr, s=45, color="#1f77b4", zorder=5)
    w_line = np.geomspace(float(w_arr.min()) * 0.9, float(w_arr.max()) * 1.1, 50)
    y_line = float(drift["intercept_shift"]) + float(drift["q_hat"]) * np.log(w_line)
    ax_q.plot(w_line, y_line, color="#d62728", lw=1.6, label=f"q={drift['q_hat']:.3f} ± {drift['q_se']:.3f}")
    ax_q.axhline(0.0, color="gray", ls="--", lw=1.0)
    ax_q.set_xscale("log")
    ax_q.set_title(
        f"De-confounded Width Drift d^q (adopt={drift['adopt_nonzero_q']})"
    )
    ax_q.set_xlabel("Hidden size d")
    ax_q.set_ylabel("log(LR_emp / LR_stage2_pred)")
    ax_q.legend(loc="best")

    # Bottom-right: WSM vs WSD 1-sqrt cooldown & adam_to_muon_ratio check.
    ax_aux = axes[1, 2]
    wsd_rows = stage3_analysis.get("wsd_cooldown_comparison", [])
    if wsd_rows:
        w_lrs = [float(r["muonh_lr"]) for r in wsd_rows]
        wsm_l = [float(r["wsm_loss"]) for r in wsd_rows]
        wsd_l = [float(r["wsd_loss"]) for r in wsd_rows]
        ax_aux.plot(w_lrs, wsm_l, "o-", color="#1f77b4", lw=1.6, label="WSM mean (noreproj)")
        ax_aux.plot(w_lrs, wsd_l, "s--", color="#ff7f0e", lw=1.6, label="WSD 1-sqrt (0.8T->T)")
        ax_aux.set_xscale("log")
        ax_aux.set_xlabel("muonh_lr (d=768, 8B)")
        ax_aux.set_ylabel("10:1 val loss (nats)")
        ax_aux.set_title("d=768 WSM vs WSD 1-sqrt Cooldown")
        ax_aux.legend(loc="best")
    else:
        ax_aux.text(0.5, 0.5, "No WSD branch data", ha="center", va="center")

    fig.suptitle("Stage 3 Held-Out Larger-Width Transfer Validation (d=512, 768, 1024)", fontsize=12)
    fig.tight_layout()
    _save_deterministic_svg(fig, out_path)


def plot_fig4_stability_tripwires(
    *,
    tripwire_records: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Figure 4: Stability tripwires across widths d=384, 512, 768, 1024."""
    metrics = (
        ("optim/hyperball_max_drift", "max", "Hyperball max drift"),
        ("moe/routing_entropy_norm", "last_10pct_mean", "MoE routing entropy (tail)"),
        ("moe/max_load_ratio", "last_10pct_mean", "MoE max load ratio (tail)"),
        ("moe/bias_std", "final", "MoE QB bias std (final)"),
        ("logits/max_abs", "max", "Logits max abs (peak)"),
        ("activations/residual_rms", "last_10pct_mean", "Residual RMS (tail)"),
        ("mamba/decay_rate_max", "max", "Mamba decay rate max"),
        ("optim/grad_norm", "p95", "Grad norm (p95)"),
    )
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 6.8))
    widths_sorted = sorted({int(r["hidden_size"]) for r in tripwire_records})
    x_map = {d: i for i, d in enumerate(widths_sorted)}

    for ax, (mkey, stat, title) in zip(axes.flat, metrics, strict=True):
        xs, ys = [], []
        for rec in tripwire_records:
            s_dict = (rec.get("tripwire_summary") or {}).get(mkey)
            if isinstance(s_dict, dict) and stat in s_dict:
                val = float(s_dict[stat])
                if math.isfinite(val):
                    xs.append(x_map[int(rec["hidden_size"])])
                    ys.append(val)
        if xs:
            ax.scatter(xs, ys, s=26, alpha=0.75, color="#1f77b4")
            med_x, med_y = [], []
            for d in widths_sorted:
                vals = [y for x, y in zip(xs, ys, strict=True) if x == x_map[d]]
                if vals:
                    med_x.append(x_map[d])
                    med_y.append(float(np.median(vals)))
            ax.plot(med_x, med_y, "r-o", lw=1.6, ms=5, label="Median")
        ax.set_xticks(list(range(len(widths_sorted))))
        ax.set_xticklabels([f"d={d}" for d in widths_sorted])
        ax.set_title(title)
        if mkey == "optim/hyperball_max_drift":
            ax.set_yscale("log")

    fig.suptitle("Cross-Scale Stability Tripwires (d=384, 512, 768, 1024)", fontsize=12)
    fig.tight_layout()
    _save_deterministic_svg(fig, out_path)


def verify_search_dims_consistent() -> bool:
    return tuple(d.name for d in STAGE1_SEARCH_DIMS) == SEARCH_DIM_NAMES
