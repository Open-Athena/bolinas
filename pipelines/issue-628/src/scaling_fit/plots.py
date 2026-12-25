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
from matplotlib import gridspec, ticker

from scaling_fit.analysis import CandidateLrRule
from scaling_fit.bo import fit_decoupled_gps
from scaling_fit.search_space import (
    SEARCH_DIM_NAMES,
    STAGE1_SEARCH_DIMS,
)

matplotlib.rcParams.update(
    {
        "svg.fonttype": "none",
        "svg.hashsalt": "issue-628-mdna2-scaling-v2",
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#cbd5e1",
        "grid.alpha": 0.45,
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

# Colorblind-safe publication palette
TEAL = "#0f766e"
TEAL_LIGHT = "#99f6e4"
TEAL_SHADE = "#ccfbf1"
ORANGE = "#d97706"
RED = "#dc2626"
BLUE = "#2563eb"
PURPLE = "#7c3aed"
SLATE = "#64748b"
DARK = "#0f172a"
LIGHT_GRAY = "#94a3b8"


def _save_figure(fig: plt.Figure, out_svg: Path, preview_png: Path | None = None) -> None:
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_svg,
        format="svg",
        bbox_inches="tight",
        pad_inches=0.14,
        metadata={"Date": None, "Creator": "scaling_fit.plots"},
    )
    if preview_png is not None:
        preview_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_png, format="png", dpi=180, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def _load_stage1_rows(stage1_ledger_db: Path) -> list[dict[str, Any]]:
    conn = sqlite3.connect(str(stage1_ledger_db))
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute("SELECT * FROM trials ORDER BY finished_at ASC")]
    finally:
        conn.close()


def _format_lr_tick(val: float, _pos: Any = None) -> str:
    if val >= 0.01:
        return f"{val:.3f}".rstrip("0").rstrip(".")
    return f"{val:.4f}".rstrip("0").rstrip(".")


def _clean_log_axis(ax: plt.Axes, axis: str, ticks: list[float], labels: list[str]) -> None:
    if axis == "x":
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(ticker.FixedLocator(ticks))
        ax.xaxis.set_major_formatter(ticker.FixedFormatter(labels))
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax.xaxis.set_minor_locator(ticker.NullLocator())
    else:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(ticker.FixedLocator(ticks))
        ax.yaxis.set_major_formatter(ticker.FixedFormatter(labels))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        ax.yaxis.set_minor_locator(ticker.NullLocator())


# ---------------------------------------------------------------------------
# Figure 1: Stage 1 7D BoTorch sweep progress
# ---------------------------------------------------------------------------
def plot_fig1_stage1_sweep_progress(
    *,
    stage1_ledger_db: Path,
    out_path: Path,
    preview_png: Path | None = None,
) -> None:
    """Figure 1: Stage 1 512-trial sweep progress over wall time and trial count."""
    rows = _load_stage1_rows(stage1_ledger_db)
    t0 = min(float(r["assigned_at"]) for r in rows if r.get("assigned_at") is not None)
    t_end = max(float(r["finished_at"]) for r in rows if r.get("finished_at") is not None)
    total_mins = round((t_end - t0) / 60.0)
    hh, mm = divmod(total_mins, 60)

    sobol_t, sobol_y = [], []
    bo_t, bo_y = [], []
    div_t = []
    all_t, all_valid_t, all_valid_y = [], [], []

    for r in rows:
        tf = (float(r["finished_at"]) - t0) / 3600.0
        all_t.append(tf)
        src = str(r.get("source") or "")
        st = str(r.get("status") or "")
        if st == "diverged":
            div_t.append(tf)
            continue
        if st == "completed" and r.get("primary_loss") is not None:
            lv = float(r["primary_loss"])
            all_valid_t.append(tf)
            all_valid_y.append(lv)
            if src.startswith("sobol"):
                sobol_t.append(tf)
                sobol_y.append(lv)
            else:
                bo_t.append(tf)
                bo_y.append(lv)

    sobol_best = min(sobol_y)
    bo_best = min(bo_y)
    best_idx = int(np.argmin(all_valid_y))
    best_t = all_valid_t[best_idx]
    delta_mnats = (bo_best - sobol_best) * 1000.0

    y_clip = 1.242
    n_clipped = sum(1 for y in all_valid_y if y > y_clip)

    fig, ax = plt.subplots(figsize=(11.2, 5.2))
    ax.scatter(
        sobol_t,
        np.minimum(sobol_y, y_clip),
        s=22,
        alpha=0.55,
        color=BLUE,
        edgecolors="none",
        label=f"Sobol warmup (n={len(sobol_y)}, best {sobol_best:.5f})",
        zorder=3,
    )
    ax.scatter(
        bo_t,
        np.minimum(bo_y, y_clip),
        s=24,
        alpha=0.62,
        color=TEAL,
        edgecolors="none",
        label=f"BoTorch Kriging-Believer (n={len(bo_y)}, best {bo_best:.5f})",
        zorder=4,
    )
    if div_t:
        ax.scatter(
            div_t,
            [y_clip + 0.0022] * len(div_t),
            s=70,
            marker="X",
            color=RED,
            label=f"Diverged trial (n={len(div_t)}, clipped at top)",
            zorder=6,
        )

    frontier = np.minimum.accumulate(np.asarray(all_valid_y, dtype=np.float64))
    ax.step(
        all_valid_t,
        frontier,
        where="post",
        color=DARK,
        lw=2.2,
        label="Running best frontier",
        zorder=5,
    )

    ax.axhline(sobol_best, color=BLUE, ls=":", lw=1.2, alpha=0.85, zorder=2)
    ax.axhline(y_clip, color=LIGHT_GRAY, ls="-", lw=0.8, alpha=0.6, zorder=1)
    ax.text(
        5.68,
        y_clip + 0.0008,
        f"Clipped > {y_clip:.3f} (n={n_clipped})",
        ha="right",
        va="bottom",
        fontsize=8.0,
        color=SLATE,
    )

    # Highlight Sobol best & BoTorch best without overlapping points
    ax.scatter([best_t], [bo_best], s=85, color=DARK, marker="*", zorder=7)
    ax.annotate(
        f"Sobol best: {sobol_best:.5f}",
        xy=(1.55, sobol_best),
        xytext=(0.15, 1.1955),
        fontsize=8.5,
        color=BLUE,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": BLUE, "alpha": 0.92},
    )
    ax.annotate(
        f"BoTorch best: {bo_best:.5f}\n({delta_mnats:.2f} mnats vs. Sobol)",
        xy=(best_t, bo_best),
        xytext=(best_t - 1.35, 1.213),
        fontsize=8.5,
        color=DARK,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": DARK, "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.3", "fc": "#f8fafc", "ec": DARK, "alpha": 0.95},
    )
    if div_t:
        ax.annotate(
            "s1-t0232 diverged\n(lr=0.0089, ratio=3.0)",
            xy=(div_t[0], y_clip + 0.0022),
            xytext=(div_t[0] + 0.45, y_clip - 0.0065),
            fontsize=8.0,
            color=RED,
            arrowprops={"arrowstyle": "->", "color": RED, "lw": 1.0},
            bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": RED, "alpha": 0.92},
        )

    ax.set_xlim(-0.05, max(all_t) + 0.15)
    ax.set_ylim(1.1845, y_clip + 0.0055)
    ax.set_xlabel("Elapsed wall time (hours)")
    ax.set_ylabel("3.5B 10:1 decontaminated val loss (nats)")
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(0.99, 0.89),
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
    )

    # Top secondary axis mapping elapsed wall time -> completed trial rank
    ax_top = ax.twiny()
    ax_top.spines["top"].set_visible(True)
    ax_top.spines["top"].set_color("#94a3b8")
    ax_top.spines["right"].set_visible(False)
    ax_top.set_xlim(ax.get_xlim())
    rank_marks = [128, 256, 384, 512]
    rank_times = [all_t[min(len(all_t) - 1, r - 1)] for r in rank_marks]
    ax_top.set_xticks(rank_times)
    ax_top.set_xticklabels([f"#{r}" for r in rank_marks], fontsize=8.0, color=SLATE)
    ax_top.set_xlabel("Completed trial count (1 to 512)", fontsize=8.5, color=SLATE, labelpad=6)
    ax_top.grid(False)

    fig.suptitle(
        f"Stage 1 7D BoTorch Sweep Reaches {bo_best:.5f} ({delta_mnats:.2f} mnats vs. Sobol) in {hh}h {mm}m",
        fontsize=11.5,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    _save_figure(fig, out_path, preview_png)


# ---------------------------------------------------------------------------
# Figure 2: Stage 1 DNA optimizer shifts & multi-horizon lock-in
# ---------------------------------------------------------------------------
def plot_fig2_stage1_optimizer_shifts(
    *,
    stage1_ledger_db: Path,
    stage1_analysis: dict[str, Any],
    out_path: Path,
    preview_png: Path | None = None,
) -> None:
    """Figure 2: 4 active GP slices vs. Marin priors, 7D sensitivity rank, and horizon lock-in."""
    rows = _load_stage1_rows(stage1_ledger_db)
    X_obs, Y_raw, is_fail = [], [], []
    for r in rows:
        st = str(r["status"])
        if st == "completed" and r["primary_loss"] is not None and r["unit_coords_json"]:
            X_obs.append(json.loads(r["unit_coords_json"]))
            Y_raw.append(float(r["primary_loss"]))
            is_fail.append(False)
        elif st == "diverged" and r["unit_coords_json"]:
            X_obs.append(json.loads(r["unit_coords_json"]))
            Y_raw.append(float("nan"))
            is_fail.append(True)

    x_np = np.asarray(X_obs, dtype=np.float64)
    y_np = np.asarray(Y_raw, dtype=np.float64)
    f_np = np.asarray(is_fail, dtype=bool)
    cap_margin = float(stage1_analysis["optimum"].get("cap_margin", 0.025))
    fit = fit_decoupled_gps(x_np, y_np, f_np, cap_margin=cap_margin)

    u_opt = np.asarray(stage1_analysis["optimum"]["gp_optimum_u"], dtype=np.float64)
    opt_loss = float(stage1_analysis["optimum"]["gp_optimum_pred_loss"])
    opt_params = stage1_analysis["optimum"]["gp_optimum_params"]

    valid_mask = ~f_np
    x_val = x_np[valid_mask]
    y_val = y_np[valid_mask]
    y_min_emp = float(np.min(y_val))
    top20_idx = np.argsort(y_val)[:20]
    env_mask = y_val <= (y_min_emp + 0.025)

    dim_by_name = {d.name: (i, d) for i, d in enumerate(STAGE1_SEARCH_DIMS)}
    active_specs = [
        (
            "muonh_lr",
            "MuonH learning rate",
            0.0092,
            "0.0092",
            f"{opt_params['muonh_lr']:.5f}",
            [0.0005, 0.001, 0.002, 0.005, 0.01],
            ["0.0005", "0.001", "0.002", "0.005", "0.01"],
            "left",
        ),
        (
            "adam_to_muon_ratio",
            "Adam / MuonH LR ratio",
            3.0 / 13.0,
            "0.231",
            f"{opt_params['adam_to_muon_ratio']:.2f}",
            [0.03, 0.1, 0.3, 1.0, 3.0],
            ["0.03", "0.1", "0.3", "1.0", "3.0"],
            "left",
        ),
        (
            "init_scale_mult",
            "Init scale multiplier (x 0.5/sqrt(d))",
            1.0,
            "1.0",
            f"{opt_params['init_scale_mult']:.2f}",
            [0.25, 0.5, 1.0, 2.0, 4.0],
            ["0.25", "0.5", "1.0", "2.0", "4.0"],
            "left",
        ),
        (
            "muon_momentum",
            "MuonH momentum",
            0.95,
            "0.95",
            f"{opt_params['muon_momentum']:.3f}",
            [0.85, 0.90, 0.94, 0.97, 0.98],
            ["0.85", "0.90", "0.94", "0.97", "0.98"],
            "right",
        ),
    ]

    fig = plt.figure(figsize=(15.0, 8.2))
    gs = gridspec.GridSpec(2, 3, width_ratios=[1.05, 1.05, 1.05], wspace=0.33, hspace=0.40)

    grid_u = np.linspace(0.0, 1.0, 121, dtype=np.float64)
    legend_handles: list[Any] = []

    for panel_idx, (
        name,
        title,
        prior_val,
        prior_lbl,
        opt_lbl,
        tick_vals,
        tick_lbls,
        box_side,
    ) in enumerate(active_specs):
        r_idx, c_idx = divmod(panel_idx, 2)
        ax = fig.add_subplot(gs[r_idx, c_idx])
        dim_idx, dim = dim_by_name[name]

        # Predict 1D GP slice in unit coordinates
        pts = np.tile(u_opt, (len(grid_u), 1))
        pts[:, dim_idx] = grid_u
        pm, ps, _ = fit.predict_loss_and_feas(pts)

        # Evaluate penalty at Marin prior
        u_prior = u_opt.copy()
        u_prior[dim_idx] = dim.to_unit(prior_val)
        pm_prior, _, _ = fit.predict_loss_and_feas(u_prior[None, :])
        pen_mnats = (float(pm_prior[0]) - opt_loss) * 1000.0

        # Plot in unit space so log and log(1-x) transforms display uniformly, with true value ticks
        h_env = ax.scatter(
            x_val[env_mask, dim_idx],
            y_val[env_mask],
            s=11,
            alpha=0.25,
            color=LIGHT_GRAY,
            edgecolors="none",
            zorder=2,
            label="Basin trials (within +25 mnats)",
        )
        h_top = ax.scatter(
            x_val[top20_idx, dim_idx],
            y_val[top20_idx],
            s=20,
            alpha=0.85,
            color=BLUE,
            edgecolors="white",
            linewidths=0.4,
            zorder=4,
            label="Top-20 trials",
        )
        (h_gp,) = ax.plot(grid_u, pm, color=TEAL, lw=2.2, zorder=5, label="GP posterior mean (±2σ)")
        ax.fill_between(grid_u, pm - 2.0 * ps, pm + 2.0 * ps, color=TEAL, alpha=0.18, zorder=3)
        h_opt = ax.axvline(
            u_opt[dim_idx], color=TEAL, ls="--", lw=1.4, zorder=5, label="DNA GP optimum"
        )
        h_pri = ax.axvline(
            u_prior[dim_idx], color=RED, ls="--", lw=1.4, zorder=5, label="Marin text prior"
        )

        if panel_idx == 0:
            legend_handles = [h_gp, h_opt, h_pri, h_top, h_env]

        tick_u = [dim.to_unit(v) for v in tick_vals]
        ax.set_xticks(tick_u)
        ax.set_xticklabels(tick_lbls, fontsize=8.0)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(1.1862, 1.2145)
        ax.set_title(title)
        if c_idx == 0:
            ax.set_ylabel("3.5B 10:1 val loss (nats)")

        box_x = 0.04 if box_side == "left" else 0.96
        ha = "left" if box_side == "left" else "right"
        ax.text(
            box_x,
            0.94,
            f"DNA opt: {opt_lbl}\nMarin prior: {prior_lbl} (+{pen_mnats:.1f} mnats)",
            transform=ax.transAxes,
            ha=ha,
            va="top",
            fontsize=8.0,
            zorder=8,
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#cbd5e1", "alpha": 0.98},
        )

    # Top-right: Ranked 1D GP loss span across all 7 params
    ax_bar = fig.add_subplot(gs[0, 2])
    sens = stage1_analysis["optimum"]["slice_sensitivity_nats"]
    pretty_names = {
        "muonh_lr": "muonh_lr",
        "adam_to_muon_ratio": "adam / muon ratio",
        "init_scale_mult": "init_scale_mult",
        "muon_momentum": "muon_momentum",
        "beta2": "beta2",
        "epsilon": "epsilon",
        "beta1": "beta1",
    }
    ordered = sorted(sens.items(), key=lambda kv: kv[1], reverse=False)
    labels_b = [pretty_names[k] for k, _ in ordered]
    vals_b = [float(v) * 1000.0 for _, v in ordered]
    colors_b = [TEAL if v >= 5.0 else SLATE for v in vals_b]
    y_pos = np.arange(len(ordered))
    bars = ax_bar.barh(y_pos, vals_b, color=colors_b, height=0.62, alpha=0.90)
    for bar, val in zip(bars, vals_b, strict=True):
        ax_bar.text(
            val + 0.45,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f} mnats",
            va="center",
            ha="left",
            fontsize=8.2,
            color=DARK if val >= 5.0 else SLATE,
            fontweight="bold" if val >= 5.0 else "normal",
        )
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(labels_b, fontsize=8.5)
    ax_bar.set_xlim(0.0, 27.5)
    ax_bar.set_xlabel("1D GP loss span across search box (mnats)")
    ax_bar.set_title("4 Active Levers vs. 3 Flat Adam Params")
    ax_bar.grid(axis="y", visible=False)

    # Bottom-right: Multi-horizon rank lock-in (1.2B -> 3.5B)
    ax_hor = fig.add_subplot(gs[1, 2])
    pw = stage1_analysis["horizon_rank_stability"]["pairwise_vs_final"]
    h_tok = [1.2, 1.8, 2.7, 3.5]
    rhos = [
        float(pw["1p2b_vs_3p5b"]["spearman_rho"]),
        float(pw["1p8b_vs_3p5b"]["spearman_rho"]),
        float(pw["2p7b_vs_3p5b"]["spearman_rho"]),
        1.0,
    ]
    top10 = [
        int(pw["1p2b_vs_3p5b"]["top10_overlap"]),
        int(pw["1p8b_vs_3p5b"]["top10_overlap"]),
        int(pw["2p7b_vs_3p5b"]["top10_overlap"]),
        10,
    ]
    regret_1p2 = float(pw["1p2b_vs_3p5b"]["best_at_horizon_final_regret_nats"]) * 1000.0

    ax_hor2 = ax_hor.twinx()
    ax_hor2.spines["right"].set_visible(True)
    ax_hor2.spines["right"].set_color(BLUE)
    ax_hor2.spines["top"].set_visible(False)

    b_ov = ax_hor2.bar(
        h_tok,
        top10,
        width=0.26,
        color=BLUE,
        alpha=0.22,
        edgecolor=BLUE,
        lw=0.9,
        label="Top-10 overlap (/10)",
    )
    (l_rho,) = ax_hor.plot(
        h_tok, rhos, "o-", color=TEAL, lw=2.3, ms=6.5, zorder=5, label="Spearman ρ vs. 3.5B"
    )
    ax_hor.set_zorder(ax_hor2.get_zorder() + 1)
    ax_hor.patch.set_visible(False)

    ax_hor.axvline(2.7, color=TEAL, ls=":", lw=1.2, alpha=0.8)
    ax_hor.annotate(
        f"1.2B top-1 regret:\n+{regret_1p2:.1f} mnats",
        xy=(1.2, rhos[0]),
        xytext=(1.35, 0.865),
        fontsize=8.0,
        color=RED,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": RED, "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": RED, "alpha": 0.92},
    )
    ax_hor.annotate(
        "2.7B floor (#627):\nρ=0.977, 7/10 overlap\n0.0 mnat top-1 regret",
        xy=(2.7, rhos[2]),
        xytext=(1.04, 0.972),
        fontsize=7.9,
        color=TEAL,
        fontweight="bold",
        zorder=8,
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.24", "fc": "white", "ec": TEAL, "alpha": 0.97},
    )

    ax_hor.set_xticks(h_tok)
    ax_hor.set_xticklabels(["1.2B", "1.8B", "2.7B", "3.5B"])
    ax_hor.set_xlim(0.95, 3.80)
    ax_hor.set_ylim(0.84, 1.02)
    ax_hor2.set_ylim(0, 11.5)
    ax_hor.set_xlabel("Evaluation token horizon")
    ax_hor.set_ylabel("Spearman ρ vs. 3.5B", color=TEAL)
    ax_hor2.set_ylabel("Top-10 trial overlap (/10)", color=BLUE)
    ax_hor.tick_params(axis="y", colors=TEAL)
    ax_hor2.tick_params(axis="y", colors=BLUE)
    ax_hor2.grid(False)
    ax_hor.set_title("Multi-Horizon Rank Lock-In (1.2B to 3.5B)")
    ax_hor.legend(
        handles=[l_rho, b_ov],
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        fontsize=8.0,
    )

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.38, 0.955),
        ncol=5,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        fontsize=8.3,
    )
    fig.suptitle(
        "Stage 1 (d=384): Four Active Optimizer Levers Shift From Marin Text Priors; Rankings Lock In by 2.7B",
        fontsize=12.0,
        fontweight="bold",
        y=1.005,
    )
    fig.subplots_adjust(top=0.88)
    _save_figure(fig, out_path, preview_png)


# ---------------------------------------------------------------------------
# Figure 3: Stage 2 (D, tpb) scaling at d=384
# ---------------------------------------------------------------------------
def plot_fig3_stage2_dtpb_scaling(
    *,
    stage1_analysis: dict[str, Any],
    stage2_analysis: dict[str, Any],
    out_path: Path,
    preview_png: Path | None = None,
) -> None:
    """Figure 3: Stage 2 (GBS, D) power-law scaling and 14.0B validation bowls."""
    optima = stage2_analysis["stage2_optima"]
    rules = {k: CandidateLrRule(**v) for k, v in stage2_analysis["rule_fits"]["rules"].items()}
    s1_lr = float(stage1_analysis["optimum"]["gp_optimum_params"]["muonh_lr"])

    gbs_styles = {
        16: (SLATE, "o", "GBS=16 (131k tok/step)"),
        32: (BLUE, "s", "GBS=32 (262k tok/step)"),
        64: (PURPLE, "^", "GBS=64 (524k tok/step)"),
    }

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.6, 5.6))

    # Panel A: 15/15 empirical optima vs tokens D on log-log axes
    d_line = np.geomspace(2.5e9, 15.0e9, 80)
    r_free = rules["wsm_refit_free_pr"]
    r_theo = rules["theoretical_completed"]
    r_delphi = rules["delphi_completed"]

    for gbs, (col, mk, lbl) in gbs_styles.items():
        tpb = gbs * 8192
        sub = [o for o in optima if int(o["gbs"]) == gbs]
        ds = [float(o["tokens"]) / 1e9 for o in sub]
        lrs = [float(o["lr_opt"]) for o in sub]
        ax_a.scatter(ds, lrs, s=54, color=col, marker=mk, zorder=5, label=lbl)
        ax_a.plot(
            d_line / 1e9,
            [r_free.predict_lr(tokens=d, tpb=tpb) for d in d_line],
            color=col,
            lw=1.9,
            alpha=0.9,
            zorder=4,
        )
        ax_a.plot(
            d_line / 1e9,
            [r_theo.predict_lr(tokens=d, tpb=tpb) for d in d_line],
            color=col,
            lw=1.3,
            ls="--",
            alpha=0.75,
            zorder=3,
        )

    # Show Delphi slope clearly on GBS=32 reference track
    ax_a.plot(
        d_line / 1e9,
        [r_delphi.predict_lr(tokens=d, tpb=32 * 8192) for d in d_line],
        color=RED,
        lw=1.7,
        ls=":",
        zorder=4,
        label="Delphi WSD (p=-0.30, GBS=32)",
    )
    # Stage 1 anchor star
    ax_a.scatter(
        [3.5],
        [s1_lr],
        s=155,
        marker="*",
        color=DARK,
        zorder=7,
        label=f"Stage 1 anchor (3.5B, GBS=32: {s1_lr:.4f})",
    )
    # Proxy legend lines for fit styles
    ax_a.plot(
        [],
        [],
        color=DARK,
        lw=1.9,
        ls="-",
        label=f"WSM refit (p={r_free.p:.3f}, r=+{r_free.r:.3f}, R²=0.993)",
    )
    ax_a.plot([], [], color=DARK, lw=1.3, ls="--", label="Complete(d) theory (p=-0.50, r=+0.50)")

    _clean_log_axis(ax_a, "x", [2.7, 4.2, 6.5, 9.8, 14.0], ["2.7B", "4.2B", "6.5B", "9.8B", "14B"])
    _clean_log_axis(
        ax_a,
        "y",
        [0.002, 0.003, 0.004, 0.006, 0.008],
        ["0.002", "0.003", "0.004", "0.006", "0.008"],
    )
    ax_a.set_xlim(2.4, 15.5)
    ax_a.set_ylim(0.00125, 0.0102)
    ax_a.set_xlabel("Training tokens D (d = 384)")
    ax_a.set_ylabel("Empirical optimal MuonH LR")
    ax_a.set_title("A. All 15/15 Stage 2 (GBS, D) Optima vs. Power-Law Fits")
    ax_a.legend(
        loc="lower left",
        fontsize=7.7,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        ncol=1,
    )

    # Panel B: Actual 14.0B bowls across GBS=16, 32, 64
    runs_by_gbs: dict[int, list[tuple[float, float]]] = {16: [], 32: [], 64: []}
    for r in stage2_analysis["runs"]:
        gbs = int(r["gbs"])
        wsm14 = r["val_wsm"].get("14p0b")
        if wsm14 and math.isfinite(float(wsm14["loss"])):
            runs_by_gbs[gbs].append((float(r["muonh_lr"]), float(wsm14["loss"])))

    min_14: dict[int, float] = {}
    for gbs, (col, mk, _) in gbs_styles.items():
        pts = sorted(runs_by_gbs[gbs])
        xs = np.array([p[0] for p in pts])
        ys = np.array([p[1] for p in pts])
        min_14[gbs] = float(np.min(ys))
        ax_b.plot(
            xs, ys, f"{mk}-", color=col, lw=1.9, ms=5.2, label=f"GBS={gbs} (min {min_14[gbs]:.4f})"
        )

        # Mark predictions interpolated onto the curve
        tpb = gbs * 8192
        p_theo = r_theo.predict_lr(tokens=14e9, tpb=tpb)
        p_refit = r_free.predict_lr(tokens=14e9, tpb=tpb)
        p_delphi = r_delphi.predict_lr(tokens=14e9, tpb=tpb)
        y_theo = float(np.interp(math.log(p_theo), np.log(xs), ys))
        y_refit = float(np.interp(math.log(p_refit), np.log(xs), ys))
        y_delphi = float(np.interp(math.log(p_delphi), np.log(xs), ys))

        ax_b.scatter(
            [p_theo], [y_theo], s=68, marker="D", color=TEAL, edgecolors="white", lw=0.7, zorder=6
        )
        ax_b.scatter(
            [p_refit],
            [y_refit],
            s=68,
            marker="^",
            color=ORANGE,
            edgecolors="white",
            lw=0.7,
            zorder=6,
        )
        ax_b.scatter(
            [p_delphi],
            [y_delphi],
            s=74,
            marker="X",
            color=RED,
            edgecolors="white",
            lw=0.5,
            zorder=7,
        )

    # Proxy markers for rule predictions
    ax_b.scatter([], [], s=62, marker="D", color=TEAL, label="Complete(d) (-0.50) pred")
    ax_b.scatter([], [], s=62, marker="^", color=ORANGE, label="WSM refit (-0.467) pred")
    ax_b.scatter([], [], s=66, marker="X", color=RED, label="Delphi (-0.30) pred")

    gain_64_vs_16 = (min_14[64] - min_14[16]) * 1000.0
    ax_b.annotate(
        f"GBS=64 wins at 14B\n({gain_64_vs_16:.1f} mnats vs. GBS=16)",
        xy=(0.0039, min_14[64]),
        xytext=(0.0046, 1.1707),
        fontsize=8.2,
        color=PURPLE,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": PURPLE, "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": PURPLE, "alpha": 0.94},
    )
    ax_b.annotate(
        "Delphi (-0.30) overshoots\nonto steep right wall",
        xy=(r_delphi.predict_lr(tokens=14e9, tpb=64 * 8192), 1.1730),
        xytext=(0.0063, 1.1815),
        fontsize=8.2,
        color=RED,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": RED, "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": RED, "alpha": 0.94},
    )

    _clean_log_axis(
        ax_b,
        "x",
        [0.001, 0.002, 0.003, 0.005, 0.008, 0.014],
        ["0.001", "0.002", "0.003", "0.005", "0.008", "0.014"],
    )
    ax_b.set_xlim(0.0008, 0.0165)
    ax_b.set_ylim(1.1695, 1.1915)
    ax_b.set_xlabel("MuonH learning rate")
    ax_b.set_ylabel("14.0B 10:1 WSM val loss (nats)")
    ax_b.set_title("B. 14.0B Validation Bowls Across Batch Sizes (GBS = 16, 32, 64)")
    ax_b.legend(
        loc="upper left",
        fontsize=7.7,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        ncol=1,
    )

    fig.suptitle(
        "Stage 2 (d=384): Optimal MuonH LR Follows D^(-0.47) * tpb^(+0.54) and GBS=64 Wins at 14.0B",
        fontsize=11.8,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    _save_figure(fig, out_path, preview_png)


# ---------------------------------------------------------------------------
# Figure 4: Dedicated Stage 1/2/3 Unified 1/sqrt(steps) Reconciliation
# ---------------------------------------------------------------------------
def plot_fig4_unified_steps_reconciliation(
    *,
    stage2_analysis: dict[str, Any],
    stage3_analysis: dict[str, Any],
    out_path: Path,
    preview_png: Path | None = None,
) -> None:
    """Figure 4: All 19 bowls on one lr_opt vs S plot + collapsed asymmetric Stage 3 bowls."""
    u = stage3_analysis["unified_steps_power_law"]
    bowls_19 = u["bowls_19"]
    all19_free = u["all_19_bowls"]["free_slope"]
    s2_fix = u["stage2_only_15"]["fixed_minus_half"]

    rules = {k: CandidateLrRule(**v) for k, v in stage2_analysis["rule_fits"]["rules"].items()}
    a_theo = float(rules["theoretical_completed"].A)  # 0.532888
    a_s2 = float(s2_fix["A"])  # 0.57759

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.8, 5.7))

    # Panel A: Unified lr_opt vs total training steps S = D / tpb
    s2_pts = [b for b in bowls_19 if b["stage"] == "s2"]
    s1_pt = next(b for b in bowls_19 if b["stage"] == "s1")
    s3_pts = [b for b in bowls_19 if b["stage"] == "s3"]

    s_grid = np.geomspace(4500.0, 120000.0, 120)
    # Theoretical Complete(d): 0.533 / sqrt(S)
    ax_a.plot(
        s_grid,
        a_theo / np.sqrt(s_grid),
        color=TEAL,
        lw=2.4,
        label=f"Complete(d) theory: {a_theo:.3f} / sqrt(S)",
        zorder=4,
    )
    # Stage 2 1/sqrt(S) line: 0.578 / sqrt(S)
    ax_a.plot(
        s_grid,
        a_s2 / np.sqrt(s_grid),
        color=ORANGE,
        lw=1.9,
        ls="--",
        label=f"Stage 2 1/sqrt(S): {a_s2:.3f} / sqrt(S) (+8% offset)",
        zorder=4,
    )
    # Delphi (-0.30, anchored at Stage 1 S_ref = 13351.4)
    s1_s = float(s1_pt["steps_S"])
    s1_lr = float(s1_pt["lr_opt"])
    ax_a.plot(
        s_grid,
        s1_lr * ((s_grid / s1_s) ** (-0.30)),
        color=RED,
        lw=1.8,
        ls=":",
        label="Delphi (-0.30, GBS=32, anchored at S1)",
        zorder=3,
    )

    ax_a.scatter(
        [b["steps_S"] for b in s2_pts],
        [b["lr_opt"] for b in s2_pts],
        s=52,
        color="#f59e0b",
        edgecolors="#92400e",
        lw=0.8,
        alpha=0.88,
        label="Stage 2 (d=384, 15 multi-horizon bowls)",
        zorder=5,
    )
    ax_a.scatter(
        [s1_s],
        [s1_lr],
        s=170,
        marker="*",
        color=DARK,
        edgecolors="white",
        lw=0.6,
        label="Stage 1 standalone anchor (d=384)",
        zorder=7,
    )

    s3_colors = {512: BLUE, 768: TEAL, 1024: PURPLE}
    s3_offsets = {
        512: (-14, -18),
        768: (0, -20),
        1024: (-8, -20),
    }
    for b in s3_pts:
        d = int(b["hidden_size"])
        ax_a.scatter(
            [b["steps_S"]],
            [b["lr_opt"]],
            s=95,
            marker="D",
            color=s3_colors[d],
            edgecolors="white",
            lw=0.9,
            zorder=8,
        )
        dx, dy = s3_offsets[d]
        ax_a.annotate(
            f"d={d}",
            xy=(b["steps_S"], b["lr_opt"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold",
            color=s3_colors[d],
            ha="center",
        )
    # Single proxy entry for Stage 3 diamonds
    ax_a.scatter(
        [],
        [],
        s=80,
        marker="D",
        color=TEAL,
        edgecolors="white",
        lw=0.8,
        label="Stage 3 held-out bowls (d=512, 768, 1024)",
    )

    ax_a.text(
        0.04,
        0.05,
        f"All 19 bowls: slope = {all19_free['alpha']:.3f} ± {all19_free['alpha_se']:.3f} (R² = {all19_free['r_squared']:.3f})\n"
        f"Stage 2 (15): slope = -0.500 ± 0.015 (R² = 0.989)",
        transform=ax_a.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.3,
        fontweight="bold",
        color=DARK,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#f8fafc", "ec": "#cbd5e1", "alpha": 0.96},
    )

    _clean_log_axis(
        ax_a, "x", [5000, 10000, 20000, 50000, 100000], ["5k", "10k", "20k", "50k", "100k"]
    )
    _clean_log_axis(ax_a, "y", [0.002, 0.003, 0.005, 0.008], ["0.002", "0.003", "0.005", "0.008"])
    ax_a.set_xlim(4400, 125000)
    ax_a.set_ylim(0.0016, 0.0108)
    ax_a.set_xlabel("Total training steps S = D / tpb")
    ax_a.set_ylabel("Empirical optimal MuonH LR")
    ax_a.set_title("A. All 19 Empirical Bowls Across Stages 1, 2, and 3")
    ax_a.legend(
        loc="upper right",
        fontsize=7.6,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
    )

    # Panel B: Collapsed asymmetric held-out Stage 3 bowls centered at LR / LR_opt = 1.0
    ax_b.axvspan(
        0.85,
        1.15,
        color=TEAL_SHADE,
        alpha=0.65,
        zorder=1,
        label="±15% flat-bottom zone (<0.5 mnat)",
    )
    ax_b.axvline(1.0, color=SLATE, ls=":", lw=1.1, zorder=2)

    bowls_s3 = stage3_analysis["held_out_bowls"]
    width_styles = {
        512: (BLUE, "o", "d=512 (4B, GBS=32)"),
        768: (TEAL, "s", "d=768 (8B, GBS=32)"),
        1024: (PURPLE, "^", "d=1024 (12B, GBS=64)"),
    }
    for d, (col, mk, lbl) in width_styles.items():
        b_info = bowls_s3[f"d{d}"]
        lr_opt = float(b_info["loss_10_1_quad_5pt"]["lr_opt"])
        grid_pts = b_info["grid_points"]
        xs = np.array([p["muonh_lr"] / lr_opt for p in grid_pts])
        ys_raw = np.array([p["loss_10_1"] for p in grid_pts])
        ys_mnat = (ys_raw - float(np.min(ys_raw))) * 1000.0
        ax_b.plot(xs, ys_mnat, f"{mk}-", color=col, lw=2.0, ms=5.8, label=lbl, zorder=4)

    # Show where the 3 candidate rules land with left-aligned labels in open left whitespace
    revals = stage3_analysis["rule_evaluations"]
    rule_bands = [
        ("theoretical_completed", "Complete(d) (-0.50)", TEAL, "D", 13.8),
        ("wsm_refit_r_fixed", "WSM refit (-0.467)", ORANGE, "^", 16.4),
        ("delphi_completed", "Delphi (-0.30)", RED, "X", 19.0),
    ]
    for rkey, rlabel, col, mk, y_lvl in rule_bands:
        ratios = [
            float(revals[rkey]["per_width"][f"d{d}"]["ratio_pred_to_emp"]) for d in (512, 768, 1024)
        ]
        mean_reg = float(revals[rkey]["mean_quad_regret_10_1_mnats"])
        ax_b.plot(
            [min(ratios), max(ratios)], [y_lvl, y_lvl], color=col, lw=2.8, alpha=0.88, zorder=5
        )
        ax_b.scatter(
            ratios, [y_lvl] * 3, s=48, marker=mk, color=col, edgecolors="white", lw=0.6, zorder=6
        )
        ax_b.text(
            0.97,
            y_lvl,
            f"{rlabel}\n{min(ratios):.2f}x–{max(ratios):.2f}x ({mean_reg:.2f} mnat avg)",
            va="center",
            ha="right",
            fontsize=7.7,
            color=col,
            fontweight="bold",
            zorder=8,
            bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": "none", "alpha": 0.90},
        )

    ax_b.annotate(
        "Steep right wall:\n-0.50 is safer to extrapolate",
        xy=(2.20, 9.2),
        xytext=(1.76, 1.5),
        fontsize=8.1,
        color=RED,
        fontweight="bold",
        zorder=8,
        arrowprops={"arrowstyle": "->", "color": RED, "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": RED, "alpha": 0.96},
    )

    _clean_log_axis(
        ax_b,
        "x",
        [0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
        ["0.5x", "0.75x", "1.0x", "1.5x", "2.0x", "3.0x"],
    )
    ax_b.set_xlim(0.42, 3.15)
    ax_b.set_ylim(-0.6, 20.8)
    ax_b.set_xlabel("Learning rate relative to empirical optimum (LR / LR*)")
    ax_b.set_ylabel("Δ 10:1 val loss above bowl minimum (mnats)")
    ax_b.set_title("B. Collapsed Held-Out Bowls Show Asymmetric Steep Right Wall")
    ax_b.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 0.56),
        fontsize=7.8,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
    )

    fig.suptitle(
        "Stages 1, 2, and 3 Reconcile onto One 1/sqrt(steps) Law; Complete(d) (-0.50) Stays Inside the Flat Bottom",
        fontsize=11.8,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    _save_figure(fig, out_path, preview_png)


# ---------------------------------------------------------------------------
# Figure 5: Stage 3 held-out transfer, WSD cooldown, q=0, and adam/muon ratio
# ---------------------------------------------------------------------------
def plot_fig5_stage3_heldout_transfer(
    *,
    stage3_analysis: dict[str, Any],
    out_path: Path,
    preview_png: Path | None = None,
) -> None:
    """Figure 5: Stage 3 held-out bowls (d=512, 768+WSD, 1024), width-drift check, and ratio check."""
    bowls = stage3_analysis["held_out_bowls"]
    revals = stage3_analysis["rule_evaluations"]
    wsd = stage3_analysis["d768_wsd_vs_wsm"]
    rat = stage3_analysis["d768_adam_to_muon_ratio_check"]
    drift = stage3_analysis["deconfounded_width_drift"]

    fig = plt.figure(figsize=(14.4, 8.3))
    gs_top = gridspec.GridSpec(1, 3, left=0.06, right=0.98, top=0.86, bottom=0.52, wspace=0.26)
    gs_bot = gridspec.GridSpec(1, 2, left=0.06, right=0.98, top=0.40, bottom=0.08, wspace=0.26)

    top_configs = [
        (512, "A1. d=512 (L=6, 4B, GBS=32)", [0.002, 0.003, 0.005, 0.007, 0.010]),
        (768, "A2. d=768 (L=8, 8B, GBS=32) + WSD", [0.0015, 0.0022, 0.0033, 0.005, 0.0075]),
        (1024, "A3. d=1024 (L=11, 12B, GBS=64)", [0.0018, 0.0027, 0.004, 0.006, 0.009]),
    ]

    top_handles: list[Any] = []
    for idx, (d, title, xticks) in enumerate(top_configs):
        ax = fig.add_subplot(gs_top[0, idx])
        b = bowls[f"d{d}"]
        q5 = b["loss_10_1_quad_5pt"]
        gpts = b["grid_points"]
        xs = np.array([p["muonh_lr"] for p in gpts])
        ys = np.array([p["loss_10_1"] for p in gpts])

        (h_emp,) = ax.plot(
            xs, ys, "o-", color=DARK, lw=1.9, ms=5.5, label="WSM empirical bowl", zorder=5
        )
        x_dense = np.geomspace(xs.min(), xs.max(), 80)
        a_c, b_c, c_c = q5["coeffs"]
        lx = np.log(x_dense)
        (h_q,) = ax.plot(
            x_dense,
            a_c * lx * lx + b_c * lx + c_c,
            color=SLATE,
            ls="--",
            lw=1.2,
            alpha=0.8,
            label="Quadratic fit",
            zorder=3,
        )

        p_theo = float(revals["theoretical_completed"]["per_width"][f"d{d}"]["lr_pred"])
        p_wsm = float(revals["wsm_refit_r_fixed"]["per_width"][f"d{d}"]["lr_pred"])
        p_del = float(revals["delphi_completed"]["per_width"][f"d{d}"]["lr_pred"])

        h_t = ax.axvline(p_theo, color=TEAL, lw=2.0, ls="-", label="Complete(d) (-0.50)", zorder=4)
        h_w = ax.axvline(p_wsm, color=ORANGE, lw=1.6, ls="--", label="WSM refit (-0.467)", zorder=4)
        h_d = ax.axvline(p_del, color=RED, lw=1.6, ls=":", label="Delphi (-0.30)", zorder=4)

        if d == 768:
            wsd_xs = [float(p["muonh_lr"]) for p in wsd["pairs"]]
            wsd_ys = [float(p["wsd_loss_10_1"]) for p in wsd["pairs"]]
            (h_wsd,) = ax.plot(
                wsd_xs,
                wsd_ys,
                "D-",
                color=PURPLE,
                lw=2.1,
                ms=6.0,
                label="WSD 1-sqrt cooldown (0.8T to T)",
                zorder=6,
            )
            ax.annotate(
                "-5.1 mnats\nat lr=0.00331",
                xy=(wsd_xs[-1], wsd_ys[-1]),
                xytext=(0.0041, 1.1592),
                fontsize=8.0,
                color=PURPLE,
                fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": PURPLE, "lw": 1.1},
                bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": PURPLE, "alpha": 0.94},
            )
            top_handles = [h_emp, h_q, h_wsd, h_t, h_w, h_d]

        y_lo = min(ys.min(), (min(wsd_ys) if d == 768 else ys.min()))
        y_hi = ys.max()
        pad = (y_hi - y_lo) * 0.16
        ax.set_ylim(y_lo - pad * 0.65, y_hi + pad * 1.15)
        ax.text(
            0.04,
            0.94,
            f"emp opt: {q5['lr_opt']:.5f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.0,
            color=DARK,
            bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#cbd5e1", "alpha": 0.92},
        )
        _clean_log_axis(ax, "x", xticks, [_format_lr_tick(t) for t in xticks])
        ax.set_xlabel("MuonH learning rate")
        if idx == 0:
            ax.set_ylabel("10:1 val loss (nats)")
        ax.set_title(title)

    # Bottom-left (B1): Pred / Empirical Optimal LR across d=384 -> 512 -> 768 -> 1024
    ax_b1 = fig.add_subplot(gs_bot[0, 0])
    x_cats = np.array([0, 1, 2, 3], dtype=float)
    ax_b1.axhspan(
        0.85, 1.15, color=TEAL_SHADE, alpha=0.65, zorder=1, label="±15% target transfer band"
    )
    ax_b1.axhline(1.0, color=SLATE, ls=":", lw=1.1, zorder=2)

    # Stage 1 d=384 anchor ratios vs each rule
    # theoretical_completed & delphi_completed are anchored at 1.000; wsm_refit_r_fixed has log resid -0.0609 -> pred/emp = exp(+0.0609)=1.0628
    series_b1 = [
        (
            "theoretical_completed",
            "Complete(d) (-0.50, q=0)",
            TEAL,
            "o-",
            [
                1.000,
                float(revals["theoretical_completed"]["per_width"]["d512"]["ratio_pred_to_emp"]),
                float(revals["theoretical_completed"]["per_width"]["d768"]["ratio_pred_to_emp"]),
                float(revals["theoretical_completed"]["per_width"]["d1024"]["ratio_pred_to_emp"]),
            ],
        ),
        (
            "wsm_refit_r_fixed",
            "WSM refit (-0.467, r=0.50)",
            ORANGE,
            "s--",
            [
                math.exp(-float(drift["log_residuals_vs_stage2"][0])),
                float(revals["wsm_refit_r_fixed"]["per_width"]["d512"]["ratio_pred_to_emp"]),
                float(revals["wsm_refit_r_fixed"]["per_width"]["d768"]["ratio_pred_to_emp"]),
                float(revals["wsm_refit_r_fixed"]["per_width"]["d1024"]["ratio_pred_to_emp"]),
            ],
        ),
        (
            "delphi_completed",
            "Delphi (-0.30, r=0.50)",
            RED,
            "^:",
            [
                1.000,
                float(revals["delphi_completed"]["per_width"]["d512"]["ratio_pred_to_emp"]),
                float(revals["delphi_completed"]["per_width"]["d768"]["ratio_pred_to_emp"]),
                float(revals["delphi_completed"]["per_width"]["d1024"]["ratio_pred_to_emp"]),
            ],
        ),
    ]
    label_offsets_end = {
        "theoretical_completed": (8, -2),
        "wsm_refit_r_fixed": (8, 0),
        "delphi_completed": (8, 2),
    }
    for rkey, lbl, col, fmt, vals in series_b1:
        ax_b1.plot(x_cats, vals, fmt, color=col, lw=2.1, ms=6.2, label=lbl, zorder=5)
        dx, dy = label_offsets_end[rkey]
        ax_b1.annotate(
            f"{vals[-1]:.2f}x",
            xy=(x_cats[-1], vals[-1]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold",
            color=col,
            va="center",
        )

    ax_b1.text(
        0.03,
        0.95,
        f"De-confounded width drift: q = {drift['q_free']:.3f} ± {drift['q_free_se']:.3f} (< 2 SE)\n"
        "Non-monotonic (d=1024 returns toward 1.0) -> retain q = 0",
        transform=ax_b1.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        color=DARK,
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#cbd5e1", "alpha": 0.94},
    )
    ax_b1.set_xticks(x_cats)
    ax_b1.set_xticklabels(["d=384\n(Stage 1)", "d=512\n(4B)", "d=768\n(8B)", "d=1024\n(12B)"])
    ax_b1.set_xlim(-0.25, 3.48)
    ax_b1.set_ylim(0.75, 1.49)
    ax_b1.set_ylabel("Predicted LR / empirical optimal LR")
    ax_b1.set_title("B1. Cross-Width LR Transfer Ratio (q = 0 Confirmed)")
    ax_b1.legend(
        loc="lower left", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#cbd5e1"
    )

    # Bottom-right (B2): d=768 adam/muon LR ratio check
    ax_b2 = fig.add_subplot(gs_bot[0, 1])
    r_rows = rat["rows"]
    r_xs = [float(r["adam_to_muon_ratio"]) for r in r_rows]
    r_ys = [float(r["loss_10_1"]) for r in r_rows]
    ax_b2.plot(
        r_xs, r_ys, "o-", color=TEAL, lw=2.2, ms=7.2, zorder=5, label="d=768 empirical (lr=0.00221)"
    )
    ax_b2.scatter([r_xs[1]], [r_ys[1]], s=115, marker="*", color=DARK, zorder=6)
    ax_b2.axvline(
        3.0 / 13.0, color=RED, ls="--", lw=1.6, label="Marin text prior (0.231)", zorder=4
    )

    ax_b2.annotate(
        f"0.33x ({r_xs[0]:.2f})\n+{r_rows[0]['delta_vs_1x_10_1_mnats']:.2f} mnats",
        xy=(r_xs[0], r_ys[0]),
        xytext=(0.45, 1.1688),
        fontsize=8.2,
        color=DARK,
        arrowprops={"arrowstyle": "->", "color": SLATE, "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#cbd5e1", "alpha": 0.94},
    )
    ax_b2.annotate(
        f"1.0x calibrated ({r_xs[1]:.2f})\nwinner (0.00 mnats)",
        xy=(r_xs[1], r_ys[1]),
        xytext=(1.75, 1.1636),
        fontsize=8.2,
        color=TEAL,
        fontweight="bold",
        zorder=8,
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.24", "fc": "white", "ec": TEAL, "alpha": 0.96},
    )
    ax_b2.annotate(
        f"3.0x ({r_xs[2]:.2f})\n+{r_rows[2]['delta_vs_1x_10_1_mnats']:.1f} mnats",
        xy=(r_xs[2], r_ys[2]),
        xytext=(1.95, 1.1748),
        fontsize=8.2,
        color=RED,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": RED, "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": RED, "alpha": 0.94},
    )

    _clean_log_axis(ax_b2, "x", [0.25, 0.5, 1.0, 2.0, 4.0], ["0.25", "0.5", "1.0", "2.0", "4.0"])
    ax_b2.set_xlim(0.18, 4.8)
    ax_b2.set_ylim(1.1608, 1.1785)
    ax_b2.set_xlabel("Adam / MuonH learning rate ratio")
    ax_b2.set_ylabel("d=768 10:1 val loss (nats)")
    ax_b2.set_title("B2. Adam / MuonH LR Ratio Transfers Cleanly to d=768")
    ax_b2.legend(
        loc="upper left", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#cbd5e1"
    )

    fig.legend(
        handles=top_handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.935),
        ncol=6,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        fontsize=8.2,
    )
    fig.suptitle(
        "Stage 3 Held-Out Validation: Complete(d) (-0.50) Transfers Across d=512 to 1024; WSD Gains -5.1 mnats",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    _save_figure(fig, out_path, preview_png)


# ---------------------------------------------------------------------------
# Figure 6: Scale stability tripwires & throughput/MFU across d=384..1024
# ---------------------------------------------------------------------------
def plot_fig6_stability_and_throughput(
    *,
    stage3_analysis: dict[str, Any],
    out_path: Path,
    preview_png: Path | None = None,
) -> None:
    """Figure 6: MFU/HBM scaling, MoE routing health (opt vs high-LR wall), and stability watch-items."""
    by_lbl = {r["label"]: r for r in stage3_analysis["tripwires_and_throughput"]}
    widths = [384, 512, 768, 1024]
    opt_rows = [
        by_lbl["d384_s1_opt"],
        by_lbl["d512_s3_opt"],
        by_lbl["d768_s3_opt"],
        by_lbl["d1024_s3_opt"],
    ]
    hi_rows = [
        by_lbl["d384_s2_g32_hi"],
        by_lbl["d512_s3_hi"],
        by_lbl["d768_s3_hi"],
        by_lbl["d1024_s3_hi"],
    ]

    x = np.arange(len(widths), dtype=float)
    x_lbls = ["d=384\n(1x H100)", "d=512\n(4x H100)", "d=768\n(8x H100)", "d=1024\n(8x H100)"]

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(14.8, 5.1))

    # Panel A: MFU scaling & Peak HBM
    mfus = [float(r["mfu_pct_steady_median"]) for r in opt_rows]
    mems = [float(r["peak_mem_gb_max"]) for r in opt_rows]
    bars_a = ax_a.bar(x, mfus, width=0.56, color=TEAL, alpha=0.88, edgecolor=DARK, lw=0.7)
    for bar, mfu, mem in zip(bars_a, mfus, mems, strict=True):
        ax_a.text(
            bar.get_x() + bar.get_width() / 2.0,
            mfu + 0.45,
            f"{mfu:.1f}%\n({mem:.0f} GB)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=DARK,
        )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(x_lbls, fontsize=8.3)
    ax_a.set_ylim(0.0, 20.5)
    ax_a.set_ylabel("Steady-state MFU (%)")
    ax_a.set_title("A. MFU Scales 7.5% to 16.1% (Peak HBM 26–51 GB)")
    ax_a.grid(axis="x", visible=False)

    # Panel B: MoE routing health (opt LR vs high-LR wall)
    w_bar = 0.34
    load_opt = [float(r["moe_max_load_ratio_worst_layer_steady_median"]) for r in opt_rows]
    load_hi = [float(r["moe_max_load_ratio_worst_layer_steady_median"]) for r in hi_rows]
    dead_opt_late = [float(r["moe_dead_experts_last10pct_mean"]) for r in opt_rows]
    dead_hi_peak = [round(float(r["moe_dead_experts_max"])) for r in hi_rows]
    dead_hi_late = [float(r["moe_dead_experts_last10pct_mean"]) for r in hi_rows]

    ax_b.bar(x - w_bar / 2.0, load_opt, width=w_bar, color=TEAL, alpha=0.88, label="Optimal LR")
    ax_b.bar(
        x + w_bar / 2.0,
        load_hi,
        width=w_bar,
        color=RED,
        alpha=0.82,
        label="High-LR wall (lr04 / lr08)",
    )
    ax_b.axhline(3.0, color=SLATE, ls="--", lw=1.1, alpha=0.8)

    for i in range(len(widths)):
        ax_b.text(
            x[i] - w_bar / 2.0,
            load_opt[i] + 0.08,
            f"{load_opt[i]:.2f}x",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=TEAL,
            fontweight="bold",
        )
        ax_b.text(
            x[i] + w_bar / 2.0,
            load_hi[i] + 0.08,
            f"{load_hi[i]:.2f}x",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=RED,
            fontweight="bold",
        )

    ax_b.annotate(
        f"d=1024 high-LR wall:\n{dead_hi_peak[-1]} peak / {dead_hi_late[-1]:.1f} late dead",
        xy=(x[-1] + w_bar / 2.0, load_hi[-1]),
        xytext=(1.42, 5.20),
        fontsize=7.9,
        color=RED,
        fontweight="bold",
        zorder=8,
        arrowprops={"arrowstyle": "->", "color": RED, "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.24", "fc": "white", "ec": RED, "alpha": 0.96},
    )
    ax_b.text(
        0.03,
        0.78,
        f"Optimal LR across all widths:\nlate dead experts ≤ {max(dead_opt_late):.2f} / 256\nworst load ≤ {max(load_opt):.2f}x",
        transform=ax_b.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        color=TEAL,
        fontweight="bold",
        zorder=8,
        bbox={"boxstyle": "round,pad=0.24", "fc": "white", "ec": TEAL, "alpha": 0.96},
    )
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([f"d={d}" for d in widths], fontsize=8.5)
    ax_b.set_ylim(0.0, 6.15)
    ax_b.set_ylabel("Worst-layer MoE max load ratio")
    ax_b.set_title("B. MoE Routing: Clean at Optimal LR, Wall at d=1024")
    ax_b.legend(
        loc="upper left", fontsize=7.9, frameon=True, facecolor="white", edgecolor="#cbd5e1"
    )
    ax_b.grid(axis="x", visible=False)

    # Panel C: Stability watch-items across width (optimal LR, log y-axis)
    res_tail = [float(r["residual_rms_last10pct_mean"]) for r in opt_rows]
    logits_max = [float(r["logits_max_abs_max"]) for r in opt_rows]
    grad_p95 = [float(r["grad_norm_p95"]) for r in opt_rows]
    drift_max = [
        float(r["hyperball_max_drift_max"])
        for r in stage3_analysis["tripwires_and_throughput"]
        if r.get("hyperball_max_drift_max") is not None
    ]

    ax_c.plot(x, res_tail, "o-", color=ORANGE, lw=2.2, ms=6.2, label="Residual RMS (tail 10% mean)")
    ax_c.plot(x, logits_max, "s-", color=BLUE, lw=2.0, ms=5.8, label="Max |logits| (≤ 41.5)")
    ax_c.plot(x, grad_p95, "^-", color=TEAL, lw=2.0, ms=6.0, label="Grad norm p95 (≤ 0.46)")

    for i, val in enumerate(res_tail):
        lbl = f"{val:.0f}" if val < 500 else f"{val / 1000.0:.2f}k"
        dy = 9 if i != 2 else 8
        ax_c.annotate(
            lbl,
            xy=(x[i], val),
            xytext=(0, dy),
            textcoords="offset points",
            ha="center",
            fontsize=8.0,
            fontweight="bold",
            color=ORANGE,
        )

    ax_c.text(
        0.04,
        0.05,
        f"Hyperball max drift ≤ {max(drift_max):.1e} (all stages)\n0 NaN/Inf divergences in Stage 2 (27/27) & Stage 3 (20/20)",
        transform=ax_c.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.8,
        color=DARK,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#f8fafc", "ec": "#cbd5e1", "alpha": 0.95},
    )

    _clean_log_axis(ax_c, "y", [0.1, 1.0, 10.0, 100.0, 1000.0], ["0.1", "1", "10", "100", "1k"])
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([f"d={d}" for d in widths], fontsize=8.5)
    ax_c.set_xlim(-0.3, 3.35)
    ax_c.set_ylim(0.05, 8500.0)
    ax_c.set_ylabel("Metric magnitude (log scale)")
    ax_c.set_title("C. Optimal-LR Watch-Items (Residual RMS Grows With Depth)")
    ax_c.legend(
        loc="upper left", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#cbd5e1"
    )

    fig.suptitle(
        "Cross-Scale Health (d=384 to 1024): Clean Optimal-LR Scaling to 16.1% MFU; High-LR Wall Breaks Routing",
        fontsize=11.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    _save_figure(fig, out_path, preview_png)


def generate_all_figures(
    *,
    evidence_dir: Path,
    assets_dir: Path,
    preview_dir: Path | None = None,
) -> list[Path]:
    """Generate all 6 canonical Issue #628 SVG figures (and optional 180-DPI PNG previews)."""
    stage1_analysis = json.loads((evidence_dir / "stage1_analysis.json").read_text())
    stage2_analysis = json.loads((evidence_dir / "stage2_analysis.json").read_text())
    stage3_analysis = json.loads((evidence_dir / "stage3_analysis.json").read_text())
    stage1_db = evidence_dir / "stage1_ledger.sqlite"

    # Remove obsolete superseded SVGs from earlier intermediate drafts
    for stale in ("fig1_stage1_bo_landscape.svg", "fig2_stage2_dtpb_scaling.svg"):
        stale_p = assets_dir / stale
        if stale_p.exists():
            stale_p.unlink()

    outputs: list[Path] = []
    specs = [
        (
            "fig1_stage1_sweep_progress",
            lambda svg, png: plot_fig1_stage1_sweep_progress(
                stage1_ledger_db=stage1_db, out_path=svg, preview_png=png
            ),
        ),
        (
            "fig2_stage1_optimizer_shifts",
            lambda svg, png: plot_fig2_stage1_optimizer_shifts(
                stage1_ledger_db=stage1_db,
                stage1_analysis=stage1_analysis,
                out_path=svg,
                preview_png=png,
            ),
        ),
        (
            "fig3_stage2_dtpb_scaling",
            lambda svg, png: plot_fig3_stage2_dtpb_scaling(
                stage1_analysis=stage1_analysis,
                stage2_analysis=stage2_analysis,
                out_path=svg,
                preview_png=png,
            ),
        ),
        (
            "fig4_unified_steps_reconciliation",
            lambda svg, png: plot_fig4_unified_steps_reconciliation(
                stage2_analysis=stage2_analysis,
                stage3_analysis=stage3_analysis,
                out_path=svg,
                preview_png=png,
            ),
        ),
        (
            "fig5_stage3_heldout_transfer",
            lambda svg, png: plot_fig5_stage3_heldout_transfer(
                stage3_analysis=stage3_analysis, out_path=svg, preview_png=png
            ),
        ),
        (
            "fig6_stability_and_throughput",
            lambda svg, png: plot_fig6_stability_and_throughput(
                stage3_analysis=stage3_analysis, out_path=svg, preview_png=png
            ),
        ),
    ]
    for stem, fn in specs:
        svg_path = assets_dir / f"{stem}.svg"
        png_path = (preview_dir / f"{stem}.png") if preview_dir is not None else None
        fn(svg_path, png_path)
        outputs.append(svg_path)
    return outputs


def verify_search_dims_consistent() -> bool:
    return tuple(d.name for d in STAGE1_SEARCH_DIMS) == SEARCH_DIM_NAMES


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    generated = generate_all_figures(
        evidence_dir=root / "evidence",
        assets_dir=root / "assets",
        preview_dir=Path("/tmp/exp628_fig_previews"),
    )
    for p in generated:
        print(f"Generated {p} ({p.stat().st_size} bytes)")
