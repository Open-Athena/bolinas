"""Deterministic analysis summary and publication-grade SVG/PNG figure generator (Issue #640)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

import isoflops_pilot.analysis as an

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#6B7280"
C_DARK = "#1F2937"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.labelweight": "normal",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.0,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#E2E8F0",
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.7,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.fonttype": "none",
        }
    )


def load_stage(evidence_dir: Path, stage: str) -> dict[str, dict[str, Any]]:
    d = evidence_dir / stage
    if not d.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(d.glob("*.json")):
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and "run_id" in obj:
            out[str(obj["run_id"])] = obj
    return out


def to_record(
    d: dict[str, Any],
    *,
    budget_flops: float | None = None,
    loss_override: float | None = None,
    loss_1_1_override: float | None = None,
    tokens_override: float | None = None,
    label_override: str | None = None,
) -> an.IsoFlopRecord:
    ms = d.get("metrics_summary", {}).get("summary", {})
    bf = float(budget_flops if budget_flops is not None else d["spec"]["budget_flops"])
    toks = float(tokens_override if tokens_override is not None else d["total_tokens"])
    ftok = round(float(d["total_flops"]) / float(d["total_tokens"]))
    return an.IsoFlopRecord(
        run_id=str(d["run_id"]),
        budget_flops=bf,
        realized_flops=toks * float(ftok),
        hidden_size=int(d["spec"]["hidden_size"]),
        num_layers=int(d["spec"]["tags"]["num_layers"]),
        active_params=int(d["census"]["active_params"]),
        total_params=int(d["census"]["total_params"]),
        dense_equiv_params=int(d["census"]["dense_equiv_params"]),
        train_flops_per_token=ftok,
        tokens=toks,
        loss_10_1=float(loss_override if loss_override is not None else d["primary_loss"]),
        loss_1_1=float(
            loss_1_1_override
            if loss_1_1_override is not None
            else d["primary_loss_unweighted"]
        ),
        global_batch_size=int(d["spec"]["global_batch_size"]),
        wall_seconds=float(d["wall_seconds"]),
        mfu_percent=float(ms.get("throughput/mfu", {}).get("steady_median", 0.0)),
        peak_mem_gb=float(ms.get("system/peak_mem_gb", {}).get("max", 0.0)),
        label=label_override or str(d.get("label", "")),
    )


def _save_fig(fig: plt.Figure, svg_dir: Path, png_dir: Path, name: str) -> None:
    svg_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_dir / f"{name}.svg", format="svg", bbox_inches="tight")
    fig.savefig(png_dir / f"{name}.png", format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def compute_all_metrics(evidence_dir: Path) -> dict[str, Any]:
    r1a = load_stage(evidence_dir, "r1a")
    r1b = load_stage(evidence_dir, "r1b")
    r2 = load_stage(evidence_dir, "r2")
    r2b = load_stage(evidence_dir, "r2_bench")
    r3 = load_stage(evidence_dir, "r3_c1e19")
    r4 = load_stage(evidence_dir, "r4_c3e19")
    r5 = load_stage(evidence_dir, "r5_c1e20")

    recs_3e17_clean = [to_record(r1b[f"r1b-c3e17-d{d}"]) for d in (256, 384, 512, 640)]
    recs_3e17_all = [to_record(r1b[f"r1b-c3e17-d{d}"]) for d in (256, 320, 384, 448, 512, 640)]

    recs_1e18_r2 = [to_record(r2[f"r2-c1e18-d{d}"]) for d in (256, 384, 512, 640, 768)]
    recs_1e18_r2_no256 = recs_1e18_r2[1:]
    recs_1e18_r1b_clean = [to_record(r1b[f"r1b-c1e18-d{d}"]) for d in (384, 512, 640, 768)]
    recs_1e18_r1b_all = [to_record(r1b[f"r1b-c1e18-d{d}"]) for d in (320, 384, 448, 512, 640, 768)]

    recs_3e18 = [to_record(r2[f"r2-c3e18-d{d}"]) for d in (384, 512, 640, 768, 896)]

    recs_1e19_def = [to_record(r3[f"r3-c1e19-d{d}"]) for d in (384, 512, 640, 768, 896, 1024)]
    recs_1e19_b256 = [
        to_record(r3[rid])
        for rid in (
            "r3-c1e19-d384-b256",
            "r3-c1e19-d512-b256",
            "r3-c1e19-d640",
            "r3-c1e19-d768",
            "r3-c1e19-d896",
            "r3-c1e19-d1024",
        )
    ]

    has_d1024_b128 = (
        "r4-c3e19-d1024-b128" in r4
        and r4["r4-c3e19-d1024-b128"].get("status") == "completed"
    )
    recs_3e19_raw = [
        to_record(r4[f"r4-c3e19-d{d}"]) for d in (384, 512, 640, 768, 896, 1024, 1152)
    ]
    recs_3e19_clean = [
        to_record(
            r4["r4-c3e19-d1024-b128"]
            if (d == 1024 and has_d1024_b128)
            else r4[f"r4-c3e19-d{d}"]
        )
        for d in (384, 512, 640, 768, 896, 1024, 1152)
    ]

    recs_1e20: list[an.IsoFlopRecord] = []
    for d in (640, 768, 896):
        rid = f"r5-c1e20-d{d}"
        if rid in r5 and r5[rid].get("status") == "completed":
            recs_1e20.append(to_record(r5[rid]))

    recs_mh_1e18 = []
    for d in (384, 512, 640, 768):
        obj = r2[f"r2-c3e18-d{d}"]
        vw = obj["metrics_summary"]["val_wsm"]["mh_c1e18"]
        hspec = next(h for h in obj["spec"]["horizons"] if h["name"] == "mh_c1e18")
        recs_mh_1e18.append(
            to_record(
                obj,
                budget_flops=1e18,
                loss_override=vw["loss"],
                loss_1_1_override=vw.get("loss_unweighted", vw["loss"]),
                tokens_override=hspec["tokens"],
                label_override="mh_c1e18",
            )
        )

    recs_mh_3e18 = []
    for d in (384, 512, 640, 768, 896):
        obj = r3[f"r3-c1e19-d{d}"]
        vw = obj["metrics_summary"]["val_wsm"]["mh_c3e18"]
        hspec = next(h for h in obj["spec"]["horizons"] if h["name"] == "mh_c3e18")
        recs_mh_3e18.append(
            to_record(
                obj,
                budget_flops=3e18,
                loss_override=vw["loss"],
                loss_1_1_override=vw.get("loss_unweighted", vw["loss"]),
                tokens_override=hspec["tokens"],
                label_override="mh_c3e18",
            )
        )

    fits = {
        "c3e17_clean": an.fit_isoflop_parabola(recs_3e17_clean),
        "c1e18_r2": an.fit_isoflop_parabola(recs_1e18_r2),
        "c1e18_r2_no256": an.fit_isoflop_parabola(recs_1e18_r2_no256),
        "c1e18_r1b_clean": an.fit_isoflop_parabola(recs_1e18_r1b_clean),
        "c1e18_r1b_all": an.fit_isoflop_parabola(recs_1e18_r1b_all),
        "c3e18": an.fit_isoflop_parabola(recs_3e18),
        "c1e19_def": an.fit_isoflop_parabola(recs_1e19_def),
        "c1e19_b256": an.fit_isoflop_parabola(recs_1e19_b256),
        "c3e19_raw": an.fit_isoflop_parabola(recs_3e19_raw),
        "c3e19_clean": an.fit_isoflop_parabola(recs_3e19_clean),
        "mh_c1e18": an.fit_isoflop_parabola(recs_mh_1e18),
        "mh_c3e18": an.fit_isoflop_parabola(recs_mh_3e18),
    }
    if len(recs_1e20) >= 3:
        fits["c1e20_confirm"] = an.fit_isoflop_parabola(recs_1e20)
    fits_1_1 = {
        "c1e18_r2": an.fit_isoflop_parabola(recs_1e18_r2, y_field="loss_1_1"),
        "c3e18": an.fit_isoflop_parabola(recs_3e18, y_field="loss_1_1"),
        "c1e19_b256": an.fit_isoflop_parabola(recs_1e19_b256, y_field="loss_1_1"),
        "c3e19_clean": an.fit_isoflop_parabola(recs_3e19_clean, y_field="loss_1_1"),
    }
    if len(recs_1e20) >= 3:
        fits_1_1["c1e20_confirm"] = an.fit_isoflop_parabola(recs_1e20, y_field="loss_1_1")

    def _pl_bundle(flist: list[an.ParabolaFit]) -> dict[str, Any]:
        cs = [f.budget_flops for f in flist]
        pl_d = an.fit_power_law(cs, [f.x_opt for f in flist], y_name="D_opt")
        pl_f = an.fit_power_law(cs, [f.f_train_opt for f in flist], y_name="F_train_opt")
        pl_na = an.fit_power_law(cs, [f.n_active_opt_interp for f in flist], y_name="N_active_opt")
        pl_nt = an.fit_power_law(cs, [f.n_total_opt_interp for f in flist], y_name="N_total_opt")
        pl_l = an.fit_power_law(cs, [f.loss_opt for f in flist], y_name="L_opt")
        preds: dict[str, Any] = {}
        for c_t in (1e19, 3e19, 1e20, 1e21, 1e22):
            dp = pl_d.predict(c_t)
            fp = pl_f.predict(c_t)
            lp = pl_l.predict(c_t)
            hs, na, nt = an.interpolate_model_for_flops_per_token(fp)
            preds[f"{c_t:.0e}"] = {
                "D_opt": dp,
                "F_train_opt": fp,
                "d_opt_interp": hs,
                "N_active_opt": na,
                "N_total_opt": nt,
                "L_opt": lp,
            }
        return {
            "budgets": cs,
            "D_opt": dataclasses.asdict(pl_d),
            "F_train_opt": dataclasses.asdict(pl_f),
            "N_active_opt": dataclasses.asdict(pl_na),
            "N_total_opt": dataclasses.asdict(pl_nt),
            "L_opt": dataclasses.asdict(pl_l),
            "predictions": preds,
        }

    power_laws = {
        "four_budget_clean": _pl_bundle(
            [fits["c1e18_r2"], fits["c3e18"], fits["c1e19_b256"], fits["c3e19_clean"]]
        ),
        "four_budget_def19": _pl_bundle(
            [fits["c1e18_r2"], fits["c3e18"], fits["c1e19_def"], fits["c3e19_clean"]]
        ),
        "low2_1e18_3e18": _pl_bundle([fits["c1e18_r2"], fits["c3e18"]]),
        "low3_clean": _pl_bundle([fits["c1e18_r2"], fits["c3e18"], fits["c1e19_b256"]]),
        "low3_def19": _pl_bundle([fits["c1e18_r2"], fits["c3e18"], fits["c1e19_def"]]),
        "high3_3e18_3e19_clean": _pl_bundle(
            [fits["c3e18"], fits["c1e19_b256"], fits["c3e19_clean"]]
        ),
        "high3_3e18_3e19_def19": _pl_bundle(
            [fits["c3e18"], fits["c1e19_def"], fits["c3e19_clean"]]
        ),
        "four_budget_1_1": _pl_bundle(
            [fits_1_1["c1e18_r2"], fits_1_1["c3e18"], fits_1_1["c1e19_b256"], fits_1_1["c3e19_clean"]]
        ),
    }
    if "c1e20_confirm" in fits:
        power_laws["five_budget_clean"] = _pl_bundle(
            [
                fits["c1e18_r2"],
                fits["c3e18"],
                fits["c1e19_b256"],
                fits["c3e19_clean"],
                fits["c1e20_confirm"],
            ]
        )
        power_laws["five_budget_def19"] = _pl_bundle(
            [
                fits["c1e18_r2"],
                fits["c3e18"],
                fits["c1e19_def"],
                fits["c3e19_clean"],
                fits["c1e20_confirm"],
            ]
        )
        power_laws["high3_1e19_1e20_clean"] = _pl_bundle(
            [fits["c1e19_b256"], fits["c3e19_clean"], fits["c1e20_confirm"]]
        )
        power_laws["high2_3e19_1e20"] = _pl_bundle(
            [fits["c3e19_clean"], fits["c1e20_confirm"]]
        )

    return {
        "has_d1024_b128": has_d1024_b128,
        "c1e20_completed": [r.run_id for r in recs_1e20],
        "records": {
            "c3e17_clean": [dataclasses.asdict(r) for r in recs_3e17_clean],
            "c3e17_all": [dataclasses.asdict(r) for r in recs_3e17_all],
            "c1e18_r2": [dataclasses.asdict(r) for r in recs_1e18_r2],
            "c1e18_r1b_all": [dataclasses.asdict(r) for r in recs_1e18_r1b_all],
            "c3e18": [dataclasses.asdict(r) for r in recs_3e18],
            "c1e19_def": [dataclasses.asdict(r) for r in recs_1e19_def],
            "c1e19_b256": [dataclasses.asdict(r) for r in recs_1e19_b256],
            "c3e19_raw": [dataclasses.asdict(r) for r in recs_3e19_raw],
            "c3e19_clean": [dataclasses.asdict(r) for r in recs_3e19_clean],
            "c1e20": [dataclasses.asdict(r) for r in recs_1e20],
            "mh_c1e18": [dataclasses.asdict(r) for r in recs_mh_1e18],
            "mh_c3e18": [dataclasses.asdict(r) for r in recs_mh_3e18],
        },
        "fits": {k: dataclasses.asdict(v) for k, v in fits.items()},
        "fits_1_1": {k: dataclasses.asdict(v) for k, v in fits_1_1.items()},
        "power_laws": power_laws,
        "raw": {"r1a": r1a, "r1b": r1b, "r2": r2, "r2b": r2b, "r3": r3, "r4": r4, "r5": r5},
    }


def plot_fig1_isoflop_parabolas(summary: dict[str, Any], svg_dir: Path, png_dir: Path) -> None:
    """Figure 1: IsoFLOP parabolas across 3e17..1e20 + odd-64 sawtooth inset."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.4, 5.2), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )

    curves = [
        ("3e17", summary["records"]["c3e17_clean"], summary["fits"]["c3e17_clean"], C_GRAY, "o"),
        ("1e18", summary["records"]["c1e18_r2"], summary["fits"]["c1e18_r2"], C_BLUE, "s"),
        ("3e18", summary["records"]["c3e18"], summary["fits"]["c3e18"], C_GREEN, "^"),
        ("1e19 (GBS<=256)", summary["records"]["c1e19_b256"], summary["fits"]["c1e19_b256"], C_ORANGE, "D"),
        ("3e19 (GBS<=256)", summary["records"]["c3e19_clean"], summary["fits"]["c3e19_clean"], C_VERM, "P"),
    ]

    for lbl, recs, fit, col, mk in curves:
        xs = np.array([r["tokens"] for r in recs])
        ys = np.array([r["loss_10_1"] for r in recs])
        ax1.scatter(
            xs, ys, color=col, marker=mk, s=56, zorder=4, label=lbl,
            edgecolors="white", linewidth=0.7,
        )
        lgrid = np.linspace(math.log10(xs.min()) - 0.06, math.log10(xs.max()) + 0.06, 160)
        ygrid = fit["a"] * lgrid * lgrid + fit["b"] * lgrid + fit["c"]
        ax1.plot(10.0**lgrid, ygrid, color=col, linewidth=2.0, alpha=0.88, zorder=3)
        if fit["is_interior"] and lbl != "3e17":
            ax1.scatter(
                [fit["x_opt"]], [fit["loss_opt"]], color=col, marker="*", s=180,
                edgecolors=C_DARK, linewidth=0.9, zorder=5,
            )
        if lbl in ("1e18", "3e19 (GBS<=256)"):
            for r in recs:
                dm = r["hidden_size"]
                offset_y = 8 if lbl == "1e18" else -13
                offset_x = 0
                if lbl == "1e18" and dm == 768:
                    offset_x, offset_y = -6, -13
                elif lbl == "1e18" and dm == 256:
                    offset_x, offset_y = 0, -13
                elif lbl == "3e19 (GBS<=256)" and dm == 1152:
                    offset_x, offset_y = -20, -4
                elif lbl == "3e19 (GBS<=256)" and dm == 1024:
                    offset_x, offset_y = 20, 4
                elif lbl == "3e19 (GBS<=256)" and dm == 896:
                    offset_x, offset_y = 18, 4
                ax1.annotate(
                    f"d={dm}",
                    (r["tokens"], r["loss_10_1"]),
                    textcoords="offset points",
                    xytext=(offset_x, offset_y),
                    ha="center",
                    fontsize=7.8,
                    color=col,
                    fontweight="bold" if dm in (384, 512) else "normal",
                )

    c20 = summary["records"]["c1e20"]
    if c20:
        xs20 = np.array([r["tokens"] for r in c20])
        ys20 = np.array([r["loss_10_1"] for r in c20])
        ax1.scatter(
            xs20, ys20, color=C_PURPLE, marker="X", s=80, zorder=5,
            edgecolors=C_DARK, linewidth=0.8, label="1e20 confirm (n=3)",
        )
        c20_offsets = {896: (-14, 6), 768: (-18, -14), 640: (14, -13)}
        for r in c20:
            dm = r["hidden_size"]
            ox, oy = c20_offsets.get(dm, (0, -13))
            ax1.annotate(
                f"d={dm}",
                (r["tokens"], r["loss_10_1"]),
                textcoords="offset points",
                xytext=(ox, oy),
                ha="center",
                fontsize=8.1,
                color=C_PURPLE,
                fontweight="bold",
            )
        if "c1e20_confirm" in summary["fits"]:
            f20 = summary["fits"]["c1e20_confirm"]
            lg20 = np.linspace(math.log10(xs20.min()) - 0.05, math.log10(xs20.max()) + 0.05, 100)
            ax1.plot(10.0**lg20, f20["a"] * lg20 * lg20 + f20["b"] * lg20 + f20["c"], color=C_PURPLE, linewidth=2.0, alpha=0.9, zorder=3)
            ax1.scatter([f20["x_opt"]], [f20["loss_opt"]], color=C_PURPLE, marker="*", s=185, edgecolors=C_DARK, linewidth=0.9, zorder=6)

    ax1.scatter([], [], color="white", marker="*", s=160, edgecolors=C_DARK, linewidth=0.9, label="Parabola min (D*, L*)")
    ax1.set_xscale("log")
    ax1.set_ylim(1.066, 1.206)
    ax1.set_xlabel("Realized Training Tokens D (log scale)")
    ax1.set_ylabel("10:1 Repeat-Weighted Val Loss (nats)")
    ax1.set_title("A. Clean d % 128 == 0 IsoFLOP Parabolas (3e17 to 1e20)")
    ax1.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _: f"{x/1e9:.0f}B" if x >= 1e9 else f"{x/1e6:.0f}M")
    )
    ax1.grid(True, which="major", alpha=0.6)
    ax1.legend(loc="upper right", ncol=2, fontsize=8.0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Odd-64 d_ff rounding sawtooth at C = 3e17 and C = 1e18
    for bf_lbl, recs_all, col in [
        ("C = 3e17", summary["records"]["c3e17_all"], C_GRAY),
        ("C = 1e18", summary["records"]["c1e18_r1b_all"], C_BLUE),
    ]:
        recs_s = sorted(recs_all, key=lambda r: r["hidden_size"])
        ds = [r["hidden_size"] for r in recs_s]
        ls = [r["loss_10_1"] for r in recs_s]
        ax2.plot(ds, ls, color=col, linewidth=1.4, alpha=0.6, linestyle="--", zorder=2)
        for r in recs_s:
            dm = r["hidden_size"]
            is_odd64 = (dm % 128) != 0
            ax2.scatter(
                [dm], [r["loss_10_1"]],
                color=C_VERM if is_odd64 else col,
                marker="D" if is_odd64 else "o",
                s=75 if is_odd64 else 55,
                edgecolors=C_DARK if is_odd64 else "white",
                linewidth=0.9,
                zorder=4,
            )
            if is_odd64:
                ax2.annotate(
                    f"d={dm}\n(+32 d_ff)",
                    (dm, r["loss_10_1"]),
                    textcoords="offset points",
                    xytext=(0, -24),
                    ha="center",
                    fontsize=7.8,
                    color=C_VERM,
                    fontweight="bold",
                )
        ax2.annotate(
            bf_lbl, (ds[-1], ls[-1]), textcoords="offset points",
            xytext=(-6, -15 if "3e17" in bf_lbl else 7), ha="right", fontsize=8.8, color=col, fontweight="bold",
        )

    ax2.scatter(
        [], [], color=C_VERM, marker="D", s=65, edgecolors=C_DARK,
        label="Odd-64 (d_ff/d = 0.57-0.60, sawtooth)",
    )
    ax2.scatter([], [], color=C_BLUE, marker="o", s=55, label="Clean d % 128 == 0 (d_ff/d = 0.50)")
    ax2.set_xlabel("Model Width d_model")
    ax2.set_ylabel("10:1 Repeat-Weighted Val Loss (nats)")
    ax2.set_title("B. Odd-64 d_ff Rounding Sawtooth (-1.1 to -2.7 mnat dip)")
    ax2.set_ylim(1.168, 1.203)
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="upper left", fontsize=8.2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    _save_fig(fig, svg_dir, png_dir, "fig1_isoflop_parabolas")


def plot_fig2_power_laws(summary: dict[str, Any], svg_dir: Path, png_dir: Path) -> None:
    """Figure 2: Direct power-law fits through minima & out-of-sample extrapolation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2))
    fits = summary["fits"]

    cs_4 = np.array([1e18, 3e18, 1e19, 3e19])
    d_clean = np.array(
        [
            fits["c1e18_r2"]["x_opt"],
            fits["c3e18"]["x_opt"],
            fits["c1e19_b256"]["x_opt"],
            fits["c3e19_clean"]["x_opt"],
        ]
    )

    c_grid = np.logspace(17.8, 20.2, 200)
    c_post = np.logspace(18.9, 20.2, 120)
    pl_clean = summary["power_laws"]["four_budget_clean"]["D_opt"]
    pl_def19 = summary["power_laws"]["four_budget_def19"]["D_opt"]
    pl_post = summary["power_laws"].get("high3_1e19_1e20_clean", {}).get("D_opt")

    y_clean = pl_clean["A"] * (c_grid ** pl_clean["alpha"])
    y_def19 = pl_def19["A"] * (c_grid ** pl_def19["alpha"])

    a_cl, r2_cl = pl_clean["alpha"], pl_clean["r2"]
    a_df, r2_df = pl_def19["alpha"], pl_def19["r2"]
    ax1.plot(
        c_grid, y_clean, color=C_BLUE, linewidth=2.1,
        label=f"Lower budgets 1e18-3e19 (GBS<=256): C^{a_cl:.3f} (R^2={r2_cl:.3f})",
    )
    ax1.plot(
        c_grid, y_def19, color=C_ORANGE, linewidth=1.7, linestyle="--",
        label=f"1e18-3e19 (1e19 uncapped GBS): C^{a_df:.3f} (R^2={r2_df:.4f})",
    )
    if pl_post is not None:
        a_po, r2_po = pl_post["alpha"], pl_post["r2"]
        ax1.plot(
            c_post, pl_post["A"] * (c_post ** a_po), color=C_PURPLE, linewidth=2.4, linestyle="-",
            label=f"Upper budgets 1e19-1e20 (GBS<=256): C^{a_po:.3f} (R^2={r2_po:.4f})",
        )

    ax1.scatter(cs_4, d_clean, color=C_BLUE, s=80, zorder=5, edgecolors="white", linewidth=0.9)
    ax1.scatter(
        [1e19], [fits["c1e19_def"]["x_opt"]], color=C_ORANGE, marker="s", s=65,
        zorder=5, edgecolors=C_DARK, linewidth=0.7,
    )

    for c_v, d_v, ox, dy in [
        (1e18, d_clean[0], -4, 11),
        (3e18, d_clean[1], -10, 11),
        (1e19, d_clean[2], -6, 12),
        (3e19, d_clean[3], 4, -19),
    ]:
        ax1.annotate(
            f"{d_v/1e9:.1f}B", (c_v, d_v), textcoords="offset points",
            xytext=(ox, dy), ha="center", fontsize=8.6, fontweight="bold", color=C_BLUE,
        )
    ax1.annotate(
        f"{fits['c1e19_def']['x_opt']/1e9:.1f}B\n(uncapped GBS:\n-27% bias)",
        (1e19, fits["c1e19_def"]["x_opt"]),
        textcoords="offset points",
        xytext=(14, -28),
        ha="left",
        fontsize=7.8,
        color=C_ORANGE,
        fontweight="bold",
    )

    if "c1e20_confirm" in fits:
        f20 = fits["c1e20_confirm"]
        d20_b = f20["x_opt"] / 1e9
        ax1.scatter(
            [1e20], [f20["x_opt"]], color=C_PURPLE, marker="*", s=220,
            edgecolors=C_DARK, zorder=6,
            label=f"1e20 confirm (n=3: D*={d20_b:.0f}B, d*={f20['d_opt_interp']:.0f})",
        )
        ax1.annotate(
            f"{d20_b:.0f}B\n(1e20 confirm)",
            (1e20, f20["x_opt"]),
            textcoords="offset points",
            xytext=(0, -25),
            ha="center",
            fontsize=8.4,
            fontweight="bold",
            color=C_PURPLE,
        )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Compute Budget C (Exact Analytic FLOPs)")
    ax1.set_ylabel("Compute-Optimal Tokens D*(C)")
    ax1.set_title("A. Direct Power-Law Fit Through IsoFLOP Minima")
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1e9:.0f}B"))
    ax1.grid(True, which="major", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=8.0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Optimal Loss L*(C) direct power law + 1e20 confirmation check
    l_clean = np.array(
        [
            fits["c1e18_r2"]["loss_opt"],
            fits["c3e18"]["loss_opt"],
            fits["c1e19_b256"]["loss_opt"],
            fits["c3e19_clean"]["loss_opt"],
        ]
    )
    pl_l = summary["power_laws"]["four_budget_clean"]["L_opt"]
    a_l, r2_l = pl_l["alpha"], pl_l["r2"]
    l_grid = pl_l["A"] * (c_grid ** a_l)
    ax2.plot(
        c_grid, l_grid, color=C_VERM, linewidth=2.2,
        label=f"4-budget L*(C) ~ C^{a_l:.4f} (R^2={r2_l:.4f})",
    )
    ax2.scatter(
        cs_4, l_clean, color=C_VERM, s=80, zorder=5,
        edgecolors="white", linewidth=0.9, label="Measured parabola L*(C)",
    )
    for c_v, l_v in zip(cs_4, l_clean):
        dy_l = -15 if c_v in (1e18, 3e19) else 9
        ax2.annotate(
            f"{l_v:.4f}", (c_v, l_v), textcoords="offset points",
            xytext=(0, dy_l), ha="center", fontsize=8.6, color=C_VERM, fontweight="bold",
        )

    l20_pred = pl_l["A"] * (1e20 ** a_l)
    ax2.scatter(
        [1e20], [l20_pred], color=C_VERM, facecolors="white", edgecolors=C_VERM,
        linewidth=2.0, s=90, zorder=5, label=f"Pred L*(1e20) = {l20_pred:.4f}",
    )
    if "c1e20_confirm" in fits:
        f20 = fits["c1e20_confirm"]
        l20_act = f20["loss_opt"]
        gap_mnat = (l20_act - l20_pred) * 1000.0
        ax2.scatter(
            [1e20], [l20_act], color=C_PURPLE, marker="*", s=210, edgecolors=C_DARK,
            zorder=6, label=f"Actual 1e20 L* = {l20_act:.4f} (n=3)",
        )
        ax2.annotate(
            "", xy=(1e20, l20_act), xytext=(1e20, l20_pred),
            arrowprops={"arrowstyle": "<->", "color": C_PURPLE, "lw": 1.6},
        )
        ax2.annotate(
            f"{gap_mnat:+.1f} mnat\n(L* steepening)",
            xy=(1e20, 0.5 * (l20_act + l20_pred)),
            textcoords="offset points",
            xytext=(-12, 0),
            ha="right",
            va="center",
            fontsize=8.3,
            color=C_PURPLE,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FAF5FF", "edgecolor": C_PURPLE, "alpha": 0.92},
        )
        ax2.annotate(
            "d=768: 1.0770 | d=640: 1.0785 | d=896: 1.0825",
            xy=(1e20, l20_act),
            textcoords="offset points",
            xytext=(-6, -16),
            ha="right",
            fontsize=7.6,
            color=C_PURPLE,
        )
    ax2.set_ylim(1.064, 1.193)

    ax2.set_xscale("log")
    ax2.set_xlabel("Compute Budget C (Exact Analytic FLOPs)")
    ax2.set_ylabel("Optimal Validation Loss L*(C) (nats)")
    ax2.set_title("B. Compute-Optimal Loss Envelope & 1e20 Out-of-Sample Check")
    ax2.grid(True, which="major", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=8.3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    _save_fig(fig, svg_dir, png_dir, "fig2_power_law_extrapolation")


def plot_fig3_calibration_traps(summary: dict[str, Any], svg_dir: Path, png_dir: Path) -> None:
    """Figure 3: Three IsoFLOP calibration traps (GBS cliff & step trough, WSM reuse, left bracketing)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.2, 4.8))
    r1b = summary["raw"]["r1b"]
    r3 = summary["raw"]["r3"]
    r4 = summary["raw"]["r4"]
    fits = summary["fits"]

    # Panel A: GBS critical-batch-size cliff & <10k-step trough
    gbs_18 = [32, 64, 128, 256]
    l_18 = [
        r1b["r1b-gbs-c1e18-d384-b32"]["primary_loss"],
        r1b["r1b-gbs-c1e18-d384-b64"]["primary_loss"],
        r1b["r1b-c1e18-d384"]["primary_loss"],
        r1b["r1b-gbs-c1e18-d384-b256"]["primary_loss"],
    ]
    d_18 = [(v - min(l_18)) * 1000.0 for v in l_18]

    gbs_19_512 = [128, 256, 512]
    l_19_512 = [
        r3["r3-c1e19-d512-b128"]["primary_loss"],
        r3["r3-c1e19-d512-b256"]["primary_loss"],
        r3["r3-c1e19-d512"]["primary_loss"],
    ]
    d_19_512 = [(v - min(l_19_512)) * 1000.0 for v in l_19_512]

    gbs_19_384 = [256, 1024]
    l_19_384 = [r3["r3-c1e19-d384-b256"]["primary_loss"], r3["r3-c1e19-d384"]["primary_loss"]]
    d_19_384 = [(v - min(l_19_384)) * 1000.0 for v in l_19_384]

    ax1.axvspan(24, 290, color="#ECFDF5", alpha=0.75, zorder=0, label="GBS <= 256 (safe only if S >= 12k)")
    ax1.axvline(256, color=C_GREEN, linestyle="--", linewidth=1.3, zorder=1)
    ax1.plot(gbs_18, d_18, "o-", color=C_BLUE, linewidth=2.0, markersize=7, label="1e18 d=384 (10.3B)")
    ax1.plot(gbs_19_512, d_19_512, "s-", color=C_VERM, linewidth=2.2, markersize=7, label="1e19 d=512 (41.2B)")
    ax1.plot(gbs_19_384, d_19_384, "^--", color=C_ORANGE, linewidth=2.0, markersize=7, label="1e19 d=384 (103.2B)")
    ax1.annotate(
        "+2.34 mnat\n(4.9k steps)",
        (256, d_18[-1]),
        textcoords="offset points",
        xytext=(-12, 8),
        ha="right",
        fontsize=7.6,
        color=C_BLUE,
        fontweight="bold",
    )

    if summary["has_d1024_b128"]:
        l_30_1024 = [r4["r4-c3e19-d1024-b128"]["primary_loss"], r4["r4-c3e19-d1024"]["primary_loss"]]
        d_30_1024 = [(v - min(l_30_1024)) * 1000.0 for v in l_30_1024]
        ax1.plot(
            [128, 256], d_30_1024, "D-", color=C_PURPLE, linewidth=2.1, markersize=7,
            label="3e19 d=1024 (17.7k vs 8.8k steps)",
        )
        ax1.annotate(
            f"+{d_30_1024[-1]:.2f} mnat\n(8.8k steps)",
            (256, d_30_1024[-1]),
            textcoords="offset points",
            xytext=(12, -4),
            ha="left",
            fontsize=8.0,
            color=C_PURPLE,
            fontweight="bold",
        )

    ax1.annotate(
        f"+{d_19_512[-1]:.2f} mnat\n(beta2=0.80)",
        (512, d_19_512[-1]),
        textcoords="offset points",
        xytext=(-18, 12),
        ha="right",
        fontsize=7.9,
        color=C_VERM,
        fontweight="bold",
    )
    ax1.annotate(
        f"+{d_19_384[-1]:.2f} mnat",
        (1024, d_19_384[-1]),
        textcoords="offset points",
        xytext=(-6, 10),
        ha="center",
        fontsize=7.9,
        color=C_ORANGE,
        fontweight="bold",
    )
    ax1.set_xscale("log", base=2)
    ax1.set_xticks([32, 64, 128, 256, 512, 1024])
    ax1.get_xaxis().set_major_formatter(FuncFormatter(lambda x, _: f"{int(x)}"))
    ax1.set_ylim(-0.4, 9.6)
    ax1.set_xlabel("Global Batch Size (sequences of 8,192 tok)")
    ax1.set_ylabel("Validation Loss Penalty vs Best (mnat)")
    ax1.set_title("A. Batch-Size Cliff & Step-Count Trough")
    ax1.grid(True, alpha=0.5)
    ax1.legend(loc="upper left", fontsize=7.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Multi-horizon WSM reuse distortion
    ded3 = summary["records"]["c3e18"]
    mh3 = summary["records"]["mh_c3e18"]
    f_ded3 = fits["c3e18"]
    f_mh3 = fits["mh_c3e18"]

    for lbl, recs, fit, col, mk, ls in [
        ("Dedicated C=3e18", ded3, f_ded3, C_GREEN, "o", "-"),
        ("Harvested 3e18 horizon\n(from C=1e19 runs)", mh3, f_mh3, C_VERM, "s", "--"),
    ]:
        xs = np.array([r["tokens"] for r in recs])
        ys = np.array([r["loss_10_1"] for r in recs])
        ax2.scatter(xs, ys, color=col, marker=mk, s=60, zorder=4, label=lbl, edgecolors="white", linewidth=0.7)
        lg = np.linspace(math.log10(xs.min()) - 0.04, math.log10(xs.max()) + 0.04, 120)
        ax2.plot(10.0**lg, fit["a"] * lg * lg + fit["b"] * lg + fit["c"], color=col, linestyle=ls, linewidth=2.0, zorder=3)
        ax2.scatter([fit["x_opt"]], [fit["loss_opt"]], color=col, marker="*", s=170, edgecolors=C_DARK, zorder=5)

    shift_pct = (f_mh3["x_opt"] / f_ded3["x_opt"] - 1.0) * 100.0
    dl_mnat = (f_mh3["loss_opt"] - f_ded3["loss_opt"]) * 1000.0
    mh_rmse = f_mh3["rmse"] * 1000.0
    ax2.annotate(
        f"D* bias: {shift_pct:+.1f}%\nL* shift: {dl_mnat:+.1f} mnat\n(RMSE looks tight: {mh_rmse:.2f} mnat)",
        xy=(f_mh3["x_opt"], f_mh3["loss_opt"]),
        xytext=(0.12, 0.72),
        textcoords="axes fraction",
        fontsize=8.1,
        color=C_VERM,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FEF2F2", "edgecolor": C_VERM, "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": C_VERM, "lw": 1.3},
    )
    ax2.set_xscale("log")
    ax2.set_xticks([3e9, 5e9, 10e9, 20e9, 30e9])
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1e9:.0f}B"))
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.set_xlabel("Tokens at C = 3e18 (log scale)")
    ax2.set_ylabel("10:1 Repeat-Weighted Val Loss (nats)")
    ax2.set_title("B. Multi-Horizon WSM Reuse Bias (-36.3% D*)")
    ax2.grid(True, alpha=0.5)
    ax2.legend(loc="lower left", fontsize=8.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel C: Summary bar chart of D* distortion across calibration pitfalls
    labels = [
        "Hardware policy\n(1e18)",
        "Missing left\nbracket (1e18)",
        "Uncapped GBS\n>=512 (1e19)",
        "Multi-horizon\nWSM (3e18)",
    ]
    d_eq_pct = (fits["c1e18_r2_no256"]["x_opt"] / fits["c1e18_r1b_clean"]["x_opt"] - 1.0) * 100.0
    d_nobrk_pct = (fits["c1e18_r2_no256"]["x_opt"] / fits["c1e18_r2"]["x_opt"] - 1.0) * 100.0
    d_gbs_pct = (fits["c1e19_def"]["x_opt"] / fits["c1e19_b256"]["x_opt"] - 1.0) * 100.0
    d_mh_pct = (fits["mh_c3e18"]["x_opt"] / fits["c3e18"]["x_opt"] - 1.0) * 100.0
    vals = [d_eq_pct, d_nobrk_pct, d_gbs_pct, d_mh_pct]
    cols = [C_GREEN, C_ORANGE, C_VERM, C_VERM]

    y_pos = np.arange(len(labels))
    ax3.barh(y_pos, vals, color=cols, height=0.58, edgecolor=C_DARK, linewidth=0.7)
    ax3.axvline(0.0, color=C_DARK, linewidth=1.0)
    for idx, v in enumerate(vals):
        ha = "left" if v >= 0 else "right"
        dx = 4 if v >= 0 else -4
        ax3.annotate(
            f"{v:+.1f}%", (v, idx), textcoords="offset points", xytext=(dx, 0),
            va="center", ha=ha, fontsize=9.0, fontweight="bold", color=C_DARK,
        )
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(labels, fontsize=8.8)
    ax3.set_xlim(-50, 15)
    ax3.set_xlabel("Relative Shift in Fitted Optimal Tokens D* (%)")
    ax3.set_title("C. Calibration Pitfall Magnitude vs Execution Parity")
    ax3.grid(True, axis="x", alpha=0.5)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.tight_layout()
    _save_fig(fig, svg_dir, png_dir, "fig3_calibration_traps")


def plot_fig4_efficiency_playbook(summary: dict[str, Any], svg_dir: Path, png_dir: Path) -> None:
    """Figure 4: Hardware efficiency wins (EP crossover, AC=False, multi-node) & 1e18 equivalence."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.4, 5.0), gridspec_kw={"width_ratios": [1.25, 1.0]}
    )
    r1a = summary["raw"]["r1a"]
    r1b = summary["raw"]["r1b"]
    r2 = summary["raw"]["r2"]

    def _best_mfu(dm: int, ws: int, ep: int, ac: bool) -> float | None:
        best = None
        for d in r1a.values():
            if d.get("status") != "completed" or "spec" not in d:
                continue
            s = d["spec"]
            if (
                s["hidden_size"] == dm
                and d["world_size"] == ws
                and d["ep"] == ep
                and s["activation_checkpointing"] == ac
            ):
                m = float(d["metrics_summary"]["summary"].get("throughput/mfu", {}).get("steady_median", 0.0))
                if best is None or m > best:
                    best = m
        return best

    ds_ep1 = [512, 640, 768, 896, 1024]
    mfu_ep1 = [_best_mfu(dm, 8, 1, False) for dm in ds_ep1]
    ds_ep8 = [512, 640, 768, 896, 1024, 1152, 1280]
    mfu_ep8 = [_best_mfu(dm, 8, 8, False) for dm in ds_ep8]
    ds_ac = [1152, 1280]
    mfu_ac = [_best_mfu(dm, 8, 8, True) for dm in ds_ac]

    ax1.axvspan(480, 832, color="#EFF6FF", alpha=0.7, zorder=0)
    ax1.axvspan(832, 1320, color="#FFF7ED", alpha=0.7, zorder=0)
    ax1.axvline(832, color=C_DARK, linestyle="--", linewidth=1.2, zorder=1)
    ax1.text(650, 17.4, "EP = 1 zone\n(+5.3% to +11.9%)", ha="center", fontsize=8.5, color=C_BLUE, fontweight="bold")
    ax1.text(1080, 17.4, "EP = 8 zone\n(+3.5-3.9% matched GBS;\n-10 to -13 GB HBM)", ha="center", fontsize=8.3, color=C_VERM, fontweight="bold")

    ax1.plot(ds_ep1, mfu_ep1, "o-", color=C_BLUE, linewidth=2.2, markersize=7, label="8x H100 EP=1, no act. ckpt.")
    ax1.plot(ds_ep8, mfu_ep8, "s-", color=C_VERM, linewidth=2.2, markersize=7, label="8x H100 EP=8, no act. ckpt.")
    ax1.scatter(
        ds_ac, mfu_ac, color=C_GRAY, marker="x", s=95, linewidth=2.2, zorder=5,
        label="8x H100 EP=8, act. ckpt. (-16% to -22%)",
    )

    p768_16 = float(r2["prof-d768-16g-ep1-b128"]["metrics_summary"]["summary"]["throughput/mfu"]["steady_median"])
    p1024_16 = float(r2["prof-d1024-16g-ep8-b128"]["metrics_summary"]["summary"]["throughput/mfu"]["steady_median"])
    ax1.scatter(
        [768, 1024], [p768_16, p1024_16], color=C_GREEN, marker="^", s=95,
        edgecolors=C_DARK, zorder=6, label="16x H100 (93.8%-97.0% scaling)",
    )

    ax1.annotate(
        "d_ff % 128 == 64\nMFU dip (896, 1152)",
        xy=(896, mfu_ep8[3]),
        xytext=(515, 8.1),
        fontsize=8.0,
        color=C_GRAY,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_GRAY},
    )
    ax1.set_xticks([512, 640, 768, 896, 1024, 1152, 1280])
    ax1.set_ylim(7.5, 19.6)
    ax1.set_xlabel("Model Width d_model")
    ax1.set_ylabel("Steady-State MFU (%)")
    ax1.set_title("A. Multi-Scale H100 Efficiency & EP Crossover")
    ax1.grid(True, alpha=0.5)
    ax1.legend(loc="lower right", fontsize=7.9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Matched C = 1e18 Baseline vs Optimized wall clock + loss delta
    ds_eq = [384, 512, 640, 768]
    w_ref = [r1b[f"r1b-c1e18-d{dm}"]["wall_seconds"] / 60.0 for dm in ds_eq]
    w_opt = [r2[f"r2-c1e18-d{dm}"]["wall_seconds"] / 60.0 for dm in ds_eq]
    dl_eq = [(r2[f"r2-c1e18-d{dm}"]["primary_loss"] - r1b[f"r1b-c1e18-d{dm}"]["primary_loss"]) * 1000.0 for dm in ds_eq]

    x = np.arange(len(ds_eq))
    bw = 0.36
    ax2.bar(x - bw / 2, w_ref, width=bw, color=C_GRAY, alpha=0.8, edgecolor=C_DARK, label="Baseline (4x EP=4 / 8x EP=8)")
    ax2.bar(x + bw / 2, w_opt, width=bw, color=C_GREEN, alpha=0.9, edgecolor=C_DARK, label="Optimized (8x EP=1, max mb)")
    for i in range(len(ds_eq)):
        sp = w_ref[i] / w_opt[i]
        ax2.text(
            x[i] + bw / 2, w_opt[i] + 1.2, f"{sp:.2f}x\n({dl_eq[i]:+.1f} mnat)",
            ha="center", va="bottom", fontsize=7.6, color=C_DARK, fontweight="bold",
        )

    ax2.text(
        0.50,
        0.84,
        f"Critical path: {max(w_ref):.1f}m -> {max(w_opt):.1f}m ({max(w_ref)/max(w_opt):.2f}x)\n"
        "Parabola parity: D* +2.2%, L* +0.40 mnat",
        transform=ax2.transAxes,
        ha="center",
        fontsize=8.5,
        fontweight="bold",
        color=C_DARK,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#ECFDF5", "edgecolor": C_GREEN},
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"d={dm}" for dm in ds_eq])
    ax2.set_ylim(0, 66)
    ax2.set_xlabel("Matched C = 1e18 Widths (Identical GBS, LR, Steps, Seed)")
    ax2.set_ylabel("Wall-Clock Run Time (minutes)")
    ax2.set_title("B. Baseline vs Optimized Equivalence at C = 1e18")
    ax2.grid(True, axis="y", alpha=0.5)
    ax2.legend(loc="lower left", fontsize=8.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    _save_fig(fig, svg_dir, png_dir, "fig4_efficiency_playbook")


def plot_fig5_stability_and_invariance(summary: dict[str, Any], svg_dir: Path, png_dir: Path) -> None:
    """Figure 5: 10:1 vs 1:1 loss invariance and pre-norm residual RMS telemetry across scales."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.8))

    keys = [("1e18", "c1e18_r2"), ("3e18", "c3e18"), ("1e19", "c1e19_b256"), ("3e19", "c3e19_clean")]
    if "c1e20_confirm" in summary["fits"] and "c1e20_confirm" in summary["fits_1_1"]:
        keys.append(("1e20", "c1e20_confirm"))
    d10 = [summary["fits"][k]["x_opt"] / 1e9 for _, k in keys]
    d1 = [summary["fits_1_1"][k]["x_opt"] / 1e9 for _, k in keys]
    x = np.arange(len(keys))
    bw = 0.35
    ax1.bar(x - bw / 2, d10, width=bw, color=C_BLUE, edgecolor=C_DARK, label="10:1 Repeat-Weighted (Primary)")
    ax1.bar(x + bw / 2, d1, width=bw, color=C_SKY, edgecolor=C_DARK, label="1:1 Unweighted (Sanity Check)")
    for i in range(len(keys)):
        pct = (d1[i] / d10[i] - 1.0) * 100.0
        ax1.text(x[i], max(d10[i], d1[i]) * 1.08, f"{pct:+.1f}%", ha="center", fontsize=8.6, fontweight="bold", color=C_DARK)
    a10 = summary["power_laws"]["four_budget_clean"]["D_opt"]["alpha"]
    a1 = summary["power_laws"]["four_budget_1_1"]["D_opt"]["alpha"]
    ax1.text(
        0.04, 0.74, f"1e18-3e19 alpha_D:\n10:1 = {a10:.3f} vs 1:1 = {a1:.3f}",
        transform=ax1.transAxes, fontsize=8.2, color=C_DARK,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for lbl, _ in keys])
    ax1.set_yscale("log")
    ax1.set_ylim(5, 340)
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}B"))
    ax1.set_xlabel("Compute Budget C")
    ax1.set_ylabel("Fitted Optimal Tokens D*(C) (log scale)")
    ax1.set_title("A. 10:1 vs 1:1 Validation Loss Parity on D*(C)")
    ax1.grid(True, axis="y", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=8.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    all_runs: list[dict[str, Any]] = []
    for st in ("r2", "r3", "r4", "r5"):
        for d in summary["raw"][st].values():
            if d.get("status") == "completed" and d.get("primary_loss") is not None:
                all_runs.append(d)

    ds = [d["spec"]["hidden_size"] for d in all_runs]
    rms_fin = [float(d["metrics_summary"]["summary"]["activations/residual_rms"]["final"]) for d in all_runs]
    lrs = [float(d["spec"]["muonh_lr"]) * 1e3 for d in all_runs]
    sc = ax2.scatter(ds, rms_fin, c=lrs, cmap="viridis", s=72, edgecolors=C_DARK, linewidth=0.7, zorder=4)
    cb = plt.colorbar(sc, ax=ax2)
    cb.set_label("MuonH LR (x1e-3)")
    ax2.axhline(100, color=C_VERM, linestyle="--", linewidth=1.2, alpha=0.8)
    ax2.text(
        265, 130, "Watch threshold (RMS > 100; max |logit| <= 53.8, 0 dead experts at end)",
        fontsize=7.6, color=C_VERM, fontweight="bold",
    )
    ax2.text(1035, 520, "LR >= 4.5e-3\n(RMS > 100)", fontsize=7.9, color=C_VERM, fontweight="bold", ha="center")
    ax2.text(460, 46, "LR < 4.5e-3 (safe)", fontsize=7.9, color=C_GREEN, fontweight="bold", ha="center")
    ax2.set_yscale("log")
    ax2.set_xticks([256, 384, 512, 640, 768, 896, 1024, 1152])
    ax2.set_xlabel("Model Width d_model")
    ax2.set_ylabel("Final Pre-Norm Residual RMS (log scale)")
    ax2.set_title("B. Stability Telemetry Across All Ladder Runs (1e18-1e20)")
    ax2.grid(True, alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    _save_fig(fig, svg_dir, png_dir, "fig5_stability_and_invariance")


def plot_fig_grid_and_setup_boundaries(summary: dict[str, Any], svg_dir: Path, png_dir: Path) -> None:
    """Unconfounded grid and single-budget setup boundaries under unmodified scaling.py."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7))
    fits = summary["fits"]

    # Panel A: Odd-64 d_ff rounding dips at C = 3e17 and C = 1e18 (unmodified scaling.py)
    for bf_lbl, recs_all, col in [
        ("C = 3e17 (d* = 291 < 384 floor)", summary["records"]["c3e17_all"], C_GRAY),
        ("C = 1e18 (d* = 386)", summary["records"]["c1e18_r1b_all"], C_BLUE),
    ]:
        recs_s = sorted(recs_all, key=lambda r: r["hidden_size"])
        ds = [r["hidden_size"] for r in recs_s]
        ls = [r["loss_10_1"] for r in recs_s]
        ax1.plot(ds, ls, color=col, linewidth=1.4, alpha=0.6, linestyle="--", zorder=2)
        for r in recs_s:
            dm = r["hidden_size"]
            is_odd64 = (dm % 128) != 0
            ax1.scatter(
                [dm], [r["loss_10_1"]],
                color=C_VERM if is_odd64 else col,
                marker="D" if is_odd64 else "o",
                s=75 if is_odd64 else 55,
                edgecolors=C_DARK if is_odd64 else "white",
                linewidth=0.9,
                zorder=4,
            )
            if is_odd64:
                ax1.annotate(
                    f"d={dm}\n(+32 d_ff)",
                    (dm, r["loss_10_1"]),
                    textcoords="offset points",
                    xytext=(0, -24),
                    ha="center",
                    fontsize=7.7,
                    color=C_VERM,
                    fontweight="bold",
                )
        ax1.annotate(
            "C = 3e17\n(d* = 291 < 384)" if "3e17" in bf_lbl else bf_lbl,
            (ds[-1], ls[-1]),
            textcoords="offset points",
            xytext=(8, -6) if "3e17" in bf_lbl else (-4, 7),
            ha="left" if "3e17" in bf_lbl else "right",
            fontsize=8.2,
            color=col,
            fontweight="bold",
        )

    ax1.axvline(384, color=C_DARK, linestyle=":", linewidth=1.1, alpha=0.7)
    ax1.text(390, 1.1695, "d = 384 floor (#627)", fontsize=7.6, color=C_DARK)
    ax1.scatter([], [], color=C_VERM, marker="D", s=65, edgecolors=C_DARK, label="Odd-64 (d_ff/d = 0.57-0.60)")
    ax1.scatter([], [], color=C_BLUE, marker="o", s=55, label="Clean d % 128 == 0 (d_ff/d = 0.50)")
    ax1.set_xlabel("Model Width d_model")
    ax1.set_ylabel("10:1 Repeat-Weighted Val Loss (nats)")
    ax1.set_title("A. Odd-64 d_ff Rounding Dips (-1.1 to -2.7 mnat)")
    ax1.set_ylim(1.168, 1.203)
    ax1.grid(True, alpha=0.5)
    ax1.legend(loc="upper left", fontsize=8.0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Dedicated 3e18 vs 3e18 harvested from unmodified 1e19 WSM trajectories
    recs_ded = summary["records"]["c3e18"]
    recs_mh = summary["records"]["mh_c3e18"]
    f_ded = fits["c3e18"]
    f_mh = fits["mh_c3e18"]

    for recs, f, col, lstyle, lbl, mk in [
        (recs_ded, f_ded, C_GREEN, "-", "Dedicated C = 3e18 (unmodified scaling.py)", "o"),
        (recs_mh, f_mh, C_VERM, "--", "Harvested 3e18 horizon (from unmodified 1e19)", "s"),
    ]:
        xs = np.array([r["tokens"] for r in recs])
        ys = np.array([r["loss_10_1"] for r in recs])
        lg = np.linspace(math.log10(xs.min()) - 0.04, math.log10(xs.max()) + 0.04, 150)
        ax2.plot(10.0**lg, f["a"] * lg * lg + f["b"] * lg + f["c"], color=col, linestyle=lstyle, linewidth=2.1)
        ax2.scatter(xs, ys, color=col, marker=mk, s=55, zorder=4, label=lbl)
        ax2.scatter([f["x_opt"]], [f["loss_opt"]], color=col, marker="*", s=195, edgecolors=C_DARK, zorder=6)

    d_bias = (f_mh["x_opt"] / f_ded["x_opt"] - 1.0) * 100.0
    l_bias = (f_mh["loss_opt"] - f_ded["loss_opt"]) * 1000.0
    ax2.annotate(
        f"WSM reuse bias: D* {d_bias:+.1f}%, L* {l_bias:+.1f} mnat\n(RMSE still looks tight: {f_mh['rmse']*1000:.2f} mnat)",
        xy=(f_mh["x_opt"], f_mh["loss_opt"]),
        textcoords="offset points",
        xytext=(-130, 34),
        ha="left",
        fontsize=8.0,
        color=C_VERM,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FFF7ED", "edgecolor": C_VERM},
        arrowprops={"arrowstyle": "->", "color": C_VERM, "lw": 1.3},
    )
    ax2.text(
        0.47, 0.25,
        "Other unmodified-recipe checks:\n"
        "• Missing left bracket (1e18 d=256): D* -30.1%\n"
        "• Harvested 1e18 from 3e18 WSM: L* +5.3 mnat",
        transform=ax2.transAxes,
        fontsize=7.5,
        color=C_DARK,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    ax2.set_xscale("log")
    ax2.set_xticks([3e9, 5e9, 10e9, 20e9, 30e9])
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1e9:.0f}B"))
    ax2.xaxis.set_minor_formatter(FuncFormatter(lambda _x, _: ""))
    ax2.set_xlabel("Realized Tokens at C = 3e18 (log scale)")
    ax2.set_ylabel("10:1 Repeat-Weighted Val Loss (nats)")
    ax2.set_title("B. WSM Horizon Reuse & Unbracketed-Grid Bias")
    ax2.grid(True, alpha=0.5)
    ax2.legend(loc="lower left", fontsize=7.9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    _save_fig(fig, svg_dir, png_dir, "fig_grid_and_setup_boundaries")


def plot_fig_scaling_heuristic_anomalies(summary: dict[str, Any], svg_dir: Path, png_dir: Path) -> None:
    """Controlled (C, d) probes and unmodified-recipe RMS telemetry for #629 scaling.py."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7))
    r1b = summary["raw"]["r1b"]
    r2 = summary["raw"]["r2"]
    r3 = summary["raw"]["r3"]
    r4 = summary["raw"]["r4"]

    # Panel A: Controlled (C, d) GBS / step-count probes, marking scaling.py default
    groups = [
        ("1e18 d=384 (10.3B)", C_BLUE, "o-", [
            (32, r1b["r1b-gbs-c1e18-d384-b32"]["primary_loss"], False),
            (64, r1b["r1b-gbs-c1e18-d384-b64"]["primary_loss"], False),
            (128, r1b["r1b-c1e18-d384"]["primary_loss"], True),
            (256, r1b["r1b-gbs-c1e18-d384-b256"]["primary_loss"], False),
        ]),
        ("1e18 d=512 (4.1B)", C_SKY, "v-", [
            (32, r1b["r1b-c1e18-d512"]["primary_loss"], True),
            (128, r1b["r1b-gbs-c1e18-d512-b128"]["primary_loss"], False),
        ]),
        ("1e19 d=512 (41.2B)", C_VERM, "s-", [
            (128, r3["r3-c1e19-d512-b128"]["primary_loss"], False),
            (256, r3["r3-c1e19-d512-b256"]["primary_loss"], False),
            (512, r3["r3-c1e19-d512"]["primary_loss"], True),
        ]),
        ("1e19 d=384 (103.2B)", C_ORANGE, "^--", [
            (256, r3["r3-c1e19-d384-b256"]["primary_loss"], False),
            (1024, r3["r3-c1e19-d384"]["primary_loss"], True),
        ]),
        ("3e19 d=1024 (18.6B)", C_PURPLE, "D-", [
            (128, r4["r4-c3e19-d1024-b128"]["primary_loss"], False),
            (256, r4["r4-c3e19-d1024"]["primary_loss"], True),
        ]),
    ]

    ax1.axvspan(380, 1400, color="#FEF2F2", alpha=0.8, zorder=0, label="beta2 clamped at 0.80 (GBS >= 512)")
    for lbl, col, fmt, pts in groups:
        xs = [p[0] for p in pts]
        ls = [p[1] for p in pts]
        m = min(ls)
        ds = [(v - m) * 1000.0 for v in ls]
        ax1.plot(xs, ds, fmt, color=col, linewidth=2.0, markersize=6.5, label=lbl, zorder=3)
        for x_v, d_v, is_def in zip(xs, ds, [p[2] for p in pts]):
            if is_def:
                ax1.scatter([x_v], [d_v], s=165, facecolors="none", edgecolors=C_DARK, linewidth=1.8, zorder=5)

    ax1.scatter([], [], s=130, facecolors="none", edgecolors=C_DARK, linewidth=1.8, label="scaling.py default (target_steps=2^14)")
    ax1.annotate("+8.37 mnat\n(8.8k steps)", (256, 8.37), textcoords="offset points", xytext=(10, -4), fontsize=7.9, color=C_PURPLE, fontweight="bold")
    ax1.annotate("+4.01 mnat\n(9.8k steps, b2=0.80)", (512, 4.01), textcoords="offset points", xytext=(-6, 12), ha="center", fontsize=7.6, color=C_VERM, fontweight="bold")
    ax1.annotate("+4.32 mnat\n(12.3k steps,\nb2=0.80)", (1024, 4.32), textcoords="offset points", xytext=(-10, 10), ha="center", fontsize=7.5, color=C_ORANGE, fontweight="bold")
    ax1.annotate("+2.61\n(3.9k)", (128, 2.61), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.4, color=C_SKY, fontweight="bold")
    ax1.annotate("+2.34\n(4.9k)", (256, 2.34), textcoords="offset points", xytext=(-10, 8), ha="right", fontsize=7.4, color=C_BLUE, fontweight="bold")

    ax1.set_xscale("log", base=2)
    ax1.set_xlim(24, 1450)
    ax1.set_xticks([32, 64, 128, 256, 512, 1024])
    ax1.get_xaxis().set_major_formatter(FuncFormatter(lambda x, _: f"{int(x)}"))
    ax1.set_ylim(-0.5, 9.7)
    ax1.set_xlabel("Global Batch Size (sequences of 8,192 tok)")
    ax1.set_ylabel("Validation Loss Penalty vs Group Best (mnat)")
    ax1.set_title("A. Controlled (C, d) Batch-Size & Step-Count Probes")
    ax1.grid(True, alpha=0.5)
    ax1.legend(loc="upper left", fontsize=7.2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Pre-norm residual RMS on unmodified scaling.py runs (1e18, 3e18, 1e19 default) + 3e19 d=1024 pair
    unmod_runs = [
        r2[f"r2-c1e18-d{dm}"] for dm in (256, 384, 512, 640, 768)
    ] + [
        r2[f"r2-c3e18-d{dm}"] for dm in (384, 512, 640, 768, 896)
    ] + [
        r3[f"r3-c1e19-d{dm}"] for dm in (384, 512, 640, 768, 896, 1024)
    ] + [
        r4["r4-c3e19-d1024"],
        r4["r4-c3e19-d1024-b128"],
    ]

    ds_u = [d["spec"]["hidden_size"] for d in unmod_runs]
    rms_u = [float(d["metrics_summary"]["summary"]["activations/residual_rms"]["final"]) for d in unmod_runs]
    lrs_u = [float(d["spec"]["muonh_lr"]) * 1e3 for d in unmod_runs]

    sc = ax2.scatter(ds_u, rms_u, c=lrs_u, cmap="viridis", s=78, edgecolors=C_DARK, linewidth=0.75, zorder=4)
    cb = plt.colorbar(sc, ax=ax2)
    cb.set_label("MuonH LR (x1e-3)")
    ax2.axhline(100, color=C_VERM, linestyle="--", linewidth=1.2, alpha=0.8)
    ax2.text(262, 128, "Watch threshold (RMS > 100; 0 dead experts at end)", fontsize=7.6, color=C_VERM, fontweight="bold")

    rms_1024_hi = float(r4["r4-c3e19-d1024"]["metrics_summary"]["summary"]["activations/residual_rms"]["final"])
    rms_1024_lo = float(r4["r4-c3e19-d1024-b128"]["metrics_summary"]["summary"]["activations/residual_rms"]["final"])
    ax2.annotate(
        "",
        xy=(1024, rms_1024_lo * 1.15),
        xytext=(1024, rms_1024_hi * 0.88),
        arrowprops={"arrowstyle": "->", "color": C_PURPLE, "lw": 1.8},
    )
    ax2.annotate(
        "3e19 d=1024:\n8.8k -> 17.7k steps\nRMS 277 -> 65\n(peak dead: 96 -> 1)",
        xy=(1024, 150),
        xytext=(480, 560),
        textcoords="data",
        ha="center",
        fontsize=7.6,
        color=C_PURPLE,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FAF5FF", "edgecolor": C_PURPLE},
        arrowprops={"arrowstyle": "->", "color": C_PURPLE, "lw": 1.2, "connectionstyle": "arc3,rad=-0.12"},
    )
    ax2.text(440, 46, "LR < 4.5e-3 (RMS < 100)", fontsize=7.8, color=C_GREEN, fontweight="bold", ha="center")
    ax2.set_yscale("log")
    ax2.set_xticks([256, 384, 512, 640, 768, 896, 1024])
    ax2.set_xlim(220, 1080)
    ax2.set_xlabel("Model Width d_model")
    ax2.set_ylabel("Final Pre-Norm Residual RMS (log scale)")
    ax2.set_title("B. Residual RMS on Unmodified scaling.py (1e18-1e19) & d=1024 Pair")
    ax2.grid(True, alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    _save_fig(fig, svg_dir, png_dir, "fig_scaling_heuristic_anomalies")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate summary JSON and SVG/PNG report figures")
    parser.add_argument("--evidence-dir", type=Path, default=Path("pipelines/issue-640/evidence"))
    parser.add_argument("--svg-dir", type=Path, default=Path("pipelines/issue-640/figures"))
    parser.add_argument("--png-dir", type=Path, default=Path("/tmp/mdna640_figs"))
    args = parser.parse_args(argv)

    _setup_style()
    summary = compute_all_metrics(args.evidence_dir)

    out_summary = {k: v for k, v in summary.items() if k != "raw"}
    (args.evidence_dir / "summary_metrics.json").write_text(
        json.dumps(out_summary, indent=2) + "\n", encoding="utf-8"
    )

    plot_fig1_isoflop_parabolas(summary, args.svg_dir, args.png_dir)
    plot_fig2_power_laws(summary, args.svg_dir, args.png_dir)
    plot_fig3_calibration_traps(summary, args.svg_dir, args.png_dir)
    plot_fig4_efficiency_playbook(summary, args.svg_dir, args.png_dir)
    plot_fig5_stability_and_invariance(summary, args.svg_dir, args.png_dir)
    plot_fig_grid_and_setup_boundaries(summary, args.svg_dir, args.png_dir)
    plot_fig_scaling_heuristic_anomalies(summary, args.svg_dir, args.png_dir)

    print("Generated summary_metrics.json and all SVG/PNG figures cleanly.")
    print("  1e20 completed:", summary["c1e20_completed"])
    print("  has_d1024_b128:", summary["has_d1024_b128"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
