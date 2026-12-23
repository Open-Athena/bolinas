"""Generate publication-grade SVG figures for Issue #638 (BoTorch parameter recovery)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
ASSETS = ROOT / "assets"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "path",
    }
)


def make_fig1(power: list[dict], out_svg: Path, out_png: Path | None = None) -> None:
    by_name = {r["scenario"]: r for r in power}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.35), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.subplots_adjust(wspace=0.28, top=0.86, bottom=0.17, left=0.08, right=0.98)

    # Panel A: Regret vs trial budget (64 slots vs 128 slots vs Sobol 384)
    n64 = [192, 256, 384, 512]
    r64_gp = [by_name[f"ideal_N{n}"]["regret_gp_med"] for n in n64]
    r64_obs = [by_name[f"ideal_N{n}"]["regret_obs_med"] for n in n64]
    lr64_gp = [by_name[f"ideal_N{n}"]["lr_err_gp_med_pct"] for n in n64]

    n128 = [384, 512, 640]
    r128_gp = [by_name[f"slots128_N{n}"]["regret_gp_med"] for n in n128]
    r128_obs = [by_name[f"slots128_N{n}"]["regret_obs_med"] for n in n128]
    lr128_gp = [by_name[f"slots128_N{n}"]["lr_err_gp_med_pct"] for n in n128]

    sobol = by_name["sobol_384"]

    ax1.plot(n64, r64_gp, "-o", color="#1f77b4", lw=2.0, ms=6.5, label="64 slots (GP min)")
    ax1.plot(n64, r64_obs, "--o", color="#1f77b4", lw=1.2, ms=5.2, mfc="white", alpha=0.8, label="64 slots (best obs)")
    ax1.plot(n128, r128_gp, "-s", color="#d95f02", lw=2.0, ms=6.5, label="128 slots (GP min)")
    ax1.plot(n128, r128_obs, "--s", color="#d95f02", lw=1.2, ms=5.2, mfc="white", alpha=0.8, label="128 slots (best obs)")
    ax1.scatter([384], [sobol["regret_obs_med"]], marker="X", s=78, color="#666666", zorder=6, label="Sobol 384 (best obs)")

    # Annotate LR error on key points (placed cleanly in open space)
    ax1.annotate("Sobol: 23.4% LR err", (384, sobol["regret_obs_med"]), xytext=(-10, 10),
                 textcoords="offset points", fontsize=8.0, color="#444444", ha="center")
    ax1.annotate(f"{lr64_gp[2]:.1f}% LR err", (384, r64_gp[2]), xytext=(0, -16),
                 textcoords="offset points", fontsize=8.0, color="#1f77b4", fontweight="bold", ha="center")
    ax1.annotate(f"{lr128_gp[1]:.1f}% LR err", (512, r128_gp[1]), xytext=(8, 6),
                 textcoords="offset points", fontsize=8.0, color="#d95f02", fontweight="bold")
    ax1.annotate(f"{lr128_gp[2]:.1f}% LR err", (640, r128_gp[2]), xytext=(-14, -14),
                 textcoords="offset points", fontsize=8.0, color="#d95f02", ha="right")

    ax1.axhline(0.0003, color="#999999", ls=":", lw=1.0)
    ax1.text(170, 0.00034, "run noise floor (0.0003 nats)", fontsize=7.6, color="#666666")
    ax1.set_yscale("log")
    ax1.set_ylim(1e-5, 0.012)
    ax1.set_xlim(160, 680)
    ax1.set_xticks([192, 256, 384, 512, 640])
    ax1.set_xlabel("Completed trials (N)")
    ax1.set_ylabel("Median true loss regret (nats)")
    ax1.set_title("A. Loss regret vs. trial budget & concurrency")
    ax1.grid(axis="y", alpha=0.22, ls="--")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, ncol=1)

    # Panel B: Per-dimension coordinate recovery error (unit cube [0, 1])
    dims = ["lr", "ratio", "b1", "b2", "mom", "init", "eps"]
    labels = ["muonh\nlr", "adam/\nmuon", "beta1", "beta2", "muon\nmom", "init\nmult", "epsilon\n(flat)"]
    x = np.arange(len(dims))
    w = 0.25

    v_sobol = [by_name["sobol_384"]["dim_err_gp_med"][d] for d in dims]
    v_64 = [by_name["ideal_N384"]["dim_err_gp_med"][d] for d in dims]
    v_128 = [by_name["slots128_N512"]["dim_err_gp_med"][d] for d in dims]

    ax2.bar(x - w, v_sobol, width=w, color="#9e9e9e", label="Sobol 384 (64 slots)")
    ax2.bar(x, v_64, width=w, color="#1f77b4", label="BO 384 (64 slots)")
    ax2.bar(x + w, v_128, width=w, color="#d95f02", label="BO 512 (128 slots)")

    ax2.axvline(5.5, color="#bbbbbb", ls="--", lw=1.0)
    ax2.text(2.5, 0.382, "Active dims: <1.6% box error under BO", ha="center", fontsize=8.2, color="#1f77b4", fontweight="bold")
    ax2.text(6.0, 0.382, "Flat", ha="center", fontsize=8.2, color="#666666")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylim(0, 0.42)
    ax2.set_ylabel("Median |u_hat - u*| (fraction of [0,1] range)")
    ax2.set_title("B. Per-parameter coordinate error (GP min)")
    ax2.grid(axis="y", alpha=0.22, ls="--")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.61, 0.87), frameon=True, facecolor="white", framealpha=0.95)

    fig.savefig(out_svg, format="svg")
    if out_png is not None:
        fig.savefig(out_png, format="png", dpi=180)
    plt.close(fig)


def make_fig2(power: list[dict], fix: list[dict], out_svg: Path, out_png: Path | None = None) -> None:
    by_p = {r["scenario"]: r for r in power}
    by_f = {(r["landscape"], r["method"]): r for r in fix}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.55), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.subplots_adjust(wspace=0.32, top=0.86, bottom=0.16, left=0.18, right=0.97)

    # Panel A: Stress-test degradation ladder (using decoupled GP for hard landscapes)
    rows = [
        ("Ideal (σ=0.0003)", by_p["ideal_N384"]["regret_obs_med"], by_p["ideal_N384"]["regret_gp_med"]),
        ("3x flatter bowls", by_p["shallow_dims"]["regret_obs_med"], by_p["shallow_dims"]["regret_gp_med"]),
        ("Boundary optimum", by_p["edge_opt"]["regret_obs_med"], by_p["edge_opt"]["regret_gp_med"]),
        ("Noise σ=0.0010", by_p["noise_0.0010"]["regret_obs_med"], by_p["noise_0.0010"]["regret_gp_med"]),
        ("Noise σ=0.0025", by_p["noise_0.0025"]["regret_obs_med"], by_p["noise_0.0025"]["regret_gp_med"]),
        ("Noise σ=0.0050", by_p["noise_0.0050"]["regret_obs_med"], by_p["noise_0.0050"]["regret_gp_med"]),
        ("Diagonal ridge*", by_f[("strong_ridge", "decoupled")]["obs_regret"], by_f[("strong_ridge", "decoupled")]["gp_regret"]),
        ("Bimodal basin*", by_f[("bimodal", "decoupled")]["obs_regret"], by_f[("bimodal", "decoupled")]["gp_regret"]),
        ("35% div. cliff*", by_f[("heavy_fail", "decoupled")]["obs_regret"], by_f[("heavy_fail", "decoupled")]["gp_regret"]),
    ]
    y = np.arange(len(rows))[::-1]
    for yi, (lbl, r_obs, r_gp) in zip(y, rows):
        ax1.plot([r_gp, r_obs], [yi, yi], color="#888888", lw=1.4, zorder=2)
    ax1.scatter([r[1] for r in rows], y, marker="o", s=52, facecolors="white", edgecolors="#d95f02", lw=1.6, zorder=4, label="Best observed trial")
    ax1.scatter([r[2] for r in rows], y, marker="o", s=56, color="#1f77b4", zorder=5, label="GP posterior min")

    ax1.axvline(0.0005, color="#2ca02c", ls=":", lw=1.1)
    ax1.text(0.00053, 8.35, "0.0005", fontsize=7.6, color="#2ca02c")
    ax1.axvline(0.0020, color="#d62728", ls=":", lw=1.1)
    ax1.text(0.00215, 8.35, "0.0020", fontsize=7.6, color="#d62728")

    ax1.set_xscale("log")
    ax1.set_xlim(2e-5, 0.015)
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=8.4)
    ax1.set_xlabel("Median true loss regret (nats, log scale)\n(*with decoupled Outcome + Feasibility GP)")
    ax1.set_title("A. Recovery across degraded regimes (N = 384)")
    ax1.grid(axis="x", alpha=0.22, ls="--")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: Failure-handling comparison (Single GP +0.15 vs +0.05 vs Decoupled)
    lands = [
        ("ideal", "ideal_N384", "Ideal"),
        ("bimodal", "bimodal", "Bimodal\nbasin"),
        ("strong_ridge", "strong_ridge", "Diagonal\nridge"),
        ("heavy_fail", "heavy_fail_35pct", "35% div.\ncliff"),
    ]
    x = np.arange(len(lands))
    w = 0.25
    v_old = [by_p[p_key]["regret_gp_med"] for _, p_key, _ in lands]
    v_c05 = [by_f[(f_key, "cap_0.05")]["gp_regret"] for f_key, _, _ in lands]
    v_dec = [by_f[(f_key, "decoupled")]["gp_regret"] for f_key, _, _ in lands]

    ax2.bar(x - w, v_old, width=w, color="#d62728", alpha=0.85, label="Single GP (cap +0.15)")
    ax2.bar(x, v_c05, width=w, color="#ff9800", alpha=0.90, label="Single GP (cap +0.05)")
    ax2.bar(x + w, v_dec, width=w, color="#2ca02c", alpha=0.92, label="Decoupled Outcome + Feas GP")

    ax2.annotate("145x lower\nregret", xy=(3 + w, v_dec[3] * 1.18), xytext=(2.05, 0.0026),
                 arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.4),
                 fontsize=8.3, color="#1b7a1b", fontweight="bold", ha="center")

    ax2.set_yscale("log")
    ax2.set_ylim(2e-5, 0.045)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, _, lbl in lands], fontsize=8.4)
    ax2.set_ylabel("Median GP-min true loss regret (nats)")
    ax2.set_title("B. Decoupling failures fixes cliff overshoot")
    ax2.grid(axis="y", alpha=0.22, ls="--")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95)

    fig.savefig(out_svg, format="svg")
    if out_png is not None:
        fig.savefig(out_png, format="png", dpi=180)
    plt.close(fig)


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    power = json.loads((EVIDENCE / "cw_power_summary.json").read_text())
    fix = json.loads((EVIDENCE / "cw_fix_summary.json").read_text())
    preview = ROOT / "_preview"
    preview.mkdir(exist_ok=True)
    make_fig1(power, ASSETS / "fig1_power_and_recovery.svg", preview / "fig1_power_and_recovery.png")
    make_fig2(power, fix, ASSETS / "fig2_stress_and_feasibility_fix.svg", preview / "fig2_stress_and_feasibility_fix.png")
    print("Generated SVGs and preview PNGs cleanly.")


if __name__ == "__main__":
    main()
