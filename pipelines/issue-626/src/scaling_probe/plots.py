"""Deterministic pure-Python SVG figure generation for Issue #626."""

import html
import math
from pathlib import Path
from typing import Any

from scaling_probe.analysis import VARIANT_KEYS

WIDTH_COLORS: dict[int, str] = {
    256: "#dc2626",  # red
    384: "#ea580c",  # orange
    512: "#2563eb",  # blue
    640: "#7c3aed",  # violet
    768: "#059669",  # emerald
}

VARIANT_LABELS: dict[str, str] = {
    "mean_noreproj": "mean (no reproj)",
    "mean_reproj": "mean (reproj)",
    "1sqrt_noreproj": "1-sqrt (no reproj)",
    "1sqrt_reproj": "1-sqrt (reproj)",
}

VARIANT_COLORS: dict[str, str] = {
    "mean_noreproj": "#64748b",
    "mean_reproj": "#0284c7",
    "1sqrt_noreproj": "#7c3aed",
    "1sqrt_reproj": "#059669",
}

_BASE_STYLE = """
    text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
    .title { font-size: 16px; font-weight: 700; fill: #0f172a; }
    .subtitle { font-size: 11.5px; fill: #475569; }
    .panel-title { font-size: 13px; font-weight: 700; fill: #0f172a; }
    .panel-sub { font-size: 10.5px; fill: #64748b; }
    .axis-title { font-size: 11px; font-weight: 600; fill: #334155; }
    .tick { font-size: 10px; fill: #475569; }
    .legend { font-size: 10.5px; fill: #0f172a; }
    .annot { font-size: 10px; font-weight: 600; fill: #0f172a; }
    .grid { stroke: #e2e8f0; stroke-width: 1; }
    .axis { stroke: #64748b; stroke-width: 1.2; }
    .frame { fill: #ffffff; stroke: #cbd5e1; stroke-width: 1; }
"""


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _fmt_sci(val: float) -> str:
    if val <= 0.0:
        return "0"
    exp = math.floor(math.log10(val))
    mant = val / (10.0**exp)
    if abs(mant - 1.0) < 0.05:
        return f"1e{exp}"
    return f"{mant:.1f}e{exp}"


def _lin_map(val: float, vmin: float, vmax: float, pmin: float, pmax: float) -> float:
    if vmax <= vmin:
        return 0.5 * (pmin + pmax)
    return pmin + (val - vmin) / (vmax - vmin) * (pmax - pmin)


def _log_map(val: float, vmin: float, vmax: float, pmin: float, pmax: float) -> float:
    return _lin_map(math.log10(val), math.log10(vmin), math.log10(vmax), pmin, pmax)


def _nice_lin_ticks(vmin: float, vmax: float, count: int = 5) -> list[float]:
    if vmax <= vmin:
        return [vmin]
    span = vmax - vmin
    raw_step = span / max(count - 1, 1)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    step = mag
    for m in (1.0, 2.0, 2.5, 5.0, 10.0):
        if m * mag >= raw_step:
            step = m * mag
            break
    start = math.ceil(vmin / step - 1e-9) * step
    ticks: list[float] = []
    cur = start
    while cur <= vmax + 1e-9 * step:
        ticks.append(round(cur, 10))
        cur += step
    return ticks


def _nice_log_ticks(vmin: float, vmax: float) -> list[float]:
    e_lo = math.floor(math.log10(vmin))
    e_hi = math.ceil(math.log10(vmax))
    ticks: list[float] = []
    for e in range(e_lo, e_hi + 1):
        for mult in (1.0, 2.0, 3.0, 5.0):
            v = mult * (10.0**e)
            if vmin * 0.999 <= v <= vmax * 1.001:
                ticks.append(v)
    return ticks


def _svg_header(width: int, height: int, aria_label: str) -> list[str]:
    return [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(aria_label)}">'
        ),
        "  <defs>",
        f"    <style>{_BASE_STYLE}    </style>",
        "  </defs>",
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
    ]


def render_fig1_compute_scaling(
    analysis: dict[str, Any],
    recommendations: dict[str, Any],
) -> str:
    """Fig 1: Log-log compute C vs 10:1 validation loss + empirical local slopes d log(L)/d log(C)."""
    W, H = 1160, 520
    lines = _svg_header(
        W,
        H,
        "Log-log compute C vs 10:1 decontaminated validation loss and empirical local slopes",
    )
    pv = str(analysis["primary_variant"])
    c_min = recommendations.get("c_min_flops")
    d_ref = recommendations.get("d_ref")

    lines.append(
        '  <text x="28" y="32" class="title">'
        "Figure 1. Scaling floor probe: 10:1 decontaminated validation loss vs. compute C and empirical local slopes"
        "</text>"
    )
    lines.append(
        f'  <text x="28" y="51" class="subtitle">'
        f"Best-LR WSM ({_esc(VARIANT_LABELS.get(pv, pv))}) milestones and final paired WSD cooldowns across d=256..768 "
        f"(no Chinchilla curve fit) | Recommended d_ref={_esc(str(d_ref))}, C_min={_esc(_fmt_sci(float(c_min)) if c_min else 'TBD')} FLOPs"
        "</text>"
    )

    widths: list[int] = [int(w) for w in analysis["widths"]]
    pws = analysis["per_width_summary"]

    # Collect bounds across all widths.
    all_c: list[float] = []
    all_l: list[float] = []
    all_sc: list[float] = []
    all_sl: list[float] = []
    for d in widths:
        entry = pws[str(d)]
        for pt in entry["milestone_curve"]:
            if math.isfinite(pt["wsm_loss_10_1"]) and pt["flops"] > 0:
                all_c.append(float(pt["flops"]))
                all_l.append(float(pt["wsm_loss_10_1"]))
        if math.isfinite(entry["wsd_val_10_1"]):
            all_l.append(float(entry["wsd_val_10_1"]))
        for sp in entry["local_slopes"]:
            if math.isfinite(sp["d_log_l_d_log_c"]):
                all_sc.append(float(sp["c_geom_mid"]))
                all_sl.append(float(sp["d_log_l_d_log_c"]))

    c_lo = min(all_c) * 0.85
    c_hi = max(all_c) * 1.18
    l_lo = min(all_l) * 0.97
    l_hi = max(all_l) * 1.03

    # Left panel: log-log C vs L.
    lp_x0, lp_y0, lp_x1, lp_y1 = 80.0, 96.0, 560.0, 444.0
    lines.append(
        f'  <rect x="{lp_x0:.1f}" y="{lp_y0:.1f}" width="{lp_x1 - lp_x0:.1f}" '
        f'height="{lp_y1 - lp_y0:.1f}" class="frame"/>'
    )
    lines.append(
        '  <text x="80" y="84" class="panel-title">A. Best-LR 10:1 validation loss vs. compute C (log-log)</text>'
    )

    for ct in _nice_log_ticks(c_lo, c_hi):
        px = _log_map(ct, c_lo, c_hi, lp_x0, lp_x1)
        lines.append(f'  <line x1="{px:.1f}" y1="{lp_y0:.1f}" x2="{px:.1f}" y2="{lp_y1:.1f}" class="grid"/>')
        lines.append(f'  <text x="{px:.1f}" y="{lp_y1 + 16:.1f}" text-anchor="middle" class="tick">{_esc(_fmt_sci(ct))}</text>')

    for lt in _nice_lin_ticks(l_lo, l_hi, count=6):
        if lt <= 0:
            continue
        py = _log_map(lt, l_lo, l_hi, lp_y1, lp_y0)
        lines.append(f'  <line x1="{lp_x0:.1f}" y1="{py:.1f}" x2="{lp_x1:.1f}" y2="{py:.1f}" class="grid"/>')
        lines.append(f'  <text x="{lp_x0 - 8:.1f}" y="{py + 3.5:.1f}" text-anchor="end" class="tick">{lt:.3f}</text>')

    if c_min and c_lo < float(c_min) < c_hi:
        cx = _log_map(float(c_min), c_lo, c_hi, lp_x0, lp_x1)
        lines.append(
            f'  <line x1="{cx:.1f}" y1="{lp_y0:.1f}" x2="{cx:.1f}" y2="{lp_y1:.1f}" '
            'stroke="#0f172a" stroke-width="1.5" stroke-dasharray="5,4"/>'
        )
        lines.append(
            f'  <text x="{cx + 5:.1f}" y="{lp_y0 + 16:.1f}" class="annot">C_min = {_esc(_fmt_sci(float(c_min)))}</text>'
        )

    for d in widths:
        color = WIDTH_COLORS.get(d, "#334155")
        entry = pws[str(d)]
        pts = [
            (_log_map(float(pt["flops"]), c_lo, c_hi, lp_x0, lp_x1),
             _log_map(float(pt["wsm_loss_10_1"]), l_lo, l_hi, lp_y1, lp_y0))
            for pt in entry["milestone_curve"]
            if math.isfinite(pt["wsm_loss_10_1"])
        ]
        if len(pts) >= 2:
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            lines.append(f'  <polyline fill="none" stroke="{color}" stroke-width="2.2" points="{poly}"/>')
        for x, y in pts:
            lines.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4.0" fill="{color}" stroke="#ffffff" stroke-width="1"/>')
        # Mark final WSD as a hollow diamond at max_flops.
        if math.isfinite(entry["wsd_val_10_1"]):
            wx = _log_map(float(entry["max_flops"]), c_lo, c_hi, lp_x0, lp_x1)
            wy = _log_map(float(entry["wsd_val_10_1"]), l_lo, l_hi, lp_y1, lp_y0)
            lines.append(
                f'  <polygon points="{wx:.1f},{wy - 5:.1f} {wx + 5:.1f},{wy:.1f} {wx:.1f},{wy + 5:.1f} {wx - 5:.1f},{wy:.1f}" '
                f'fill="#ffffff" stroke="{color}" stroke-width="1.8"/>'
            )

    lines.append(f'  <text x="{(lp_x0 + lp_x1) / 2:.1f}" y="{lp_y1 + 38:.1f}" text-anchor="middle" class="axis-title">Training Compute C (FLOPs, log scale)</text>')
    lines.append(
        f'  <g transform="translate(22,{(lp_y0 + lp_y1) / 2:.1f}) rotate(-90)">'
        '<text x="0" y="0" text-anchor="middle" class="axis-title">10:1 Decontaminated Val Loss (nats, log scale)</text></g>'
    )

    # Right panel: empirical local slopes d log(L) / d log(C).
    rp_x0, rp_y0, rp_x1, rp_y1 = 655.0, 96.0, 1130.0, 444.0
    lines.append(
        f'  <rect x="{rp_x0:.1f}" y="{rp_y0:.1f}" width="{rp_x1 - rp_x0:.1f}" '
        f'height="{rp_y1 - rp_y0:.1f}" class="frame"/>'
    )
    lines.append(
        '  <text x="655" y="84" class="panel-title">B. Empirical local slopes d log(L) / d log(C) (finite differences)</text>'
    )
    sl_lo = min(all_sl) * 1.25 if all_sl else -0.025
    sl_hi = max([*all_sl, 0.002])
    sc_lo = c_lo
    sc_hi = c_hi

    for ct in _nice_log_ticks(sc_lo, sc_hi):
        px = _log_map(ct, sc_lo, sc_hi, rp_x0, rp_x1)
        lines.append(f'  <line x1="{px:.1f}" y1="{rp_y0:.1f}" x2="{px:.1f}" y2="{rp_y1:.1f}" class="grid"/>')
        lines.append(f'  <text x="{px:.1f}" y="{rp_y1 + 16:.1f}" text-anchor="middle" class="tick">{_esc(_fmt_sci(ct))}</text>')

    for st in _nice_lin_ticks(sl_lo, sl_hi, count=6):
        py = _lin_map(st, sl_lo, sl_hi, rp_y1, rp_y0)
        lines.append(f'  <line x1="{rp_x0:.1f}" y1="{py:.1f}" x2="{rp_x1:.1f}" y2="{py:.1f}" class="grid"/>')
        lines.append(f'  <text x="{rp_x0 - 8:.1f}" y="{py + 3.5:.1f}" text-anchor="end" class="tick">{st:+.3f}</text>')

    if sl_lo < 0.0 < sl_hi:
        zy = _lin_map(0.0, sl_lo, sl_hi, rp_y1, rp_y0)
        lines.append(f'  <line x1="{rp_x0:.1f}" y1="{zy:.1f}" x2="{rp_x1:.1f}" y2="{zy:.1f}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="3,3"/>')

    if c_min and sc_lo < float(c_min) < sc_hi:
        cx = _log_map(float(c_min), sc_lo, sc_hi, rp_x0, rp_x1)
        lines.append(
            f'  <line x1="{cx:.1f}" y1="{rp_y0:.1f}" x2="{cx:.1f}" y2="{rp_y1:.1f}" '
            'stroke="#0f172a" stroke-width="1.5" stroke-dasharray="5,4"/>'
        )
        lines.append(f'  <text x="{cx + 5:.1f}" y="{rp_y0 + 16:.1f}" class="annot">C_min</text>')

    for d in widths:
        color = WIDTH_COLORS.get(d, "#334155")
        slopes = pws[str(d)]["local_slopes"]
        pts = [
            (_log_map(float(s["c_geom_mid"]), sc_lo, sc_hi, rp_x0, rp_x1),
             _lin_map(float(s["d_log_l_d_log_c"]), sl_lo, sl_hi, rp_y1, rp_y0))
            for s in slopes
            if math.isfinite(s["d_log_l_d_log_c"])
        ]
        if len(pts) >= 2:
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            lines.append(f'  <polyline fill="none" stroke="{color}" stroke-width="2.0" points="{poly}"/>')
        for x, y in pts:
            lines.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{color}" stroke="#ffffff" stroke-width="1"/>')

    lines.append(f'  <text x="{(rp_x0 + rp_x1) / 2:.1f}" y="{rp_y1 + 38:.1f}" text-anchor="middle" class="axis-title">Geometric Midpoint Compute C (FLOPs, log scale)</text>')
    lines.append(
        f'  <g transform="translate(594,{(rp_y0 + rp_y1) / 2:.1f}) rotate(-90)">'
        '<text x="0" y="0" text-anchor="middle" class="axis-title">Local Slope d log(L) / d log(C)</text></g>'
    )

    # Bottom shared legend.
    lx = 80.0
    ly = 502.0
    for d in widths:
        color = WIDTH_COLORS.get(d, "#334155")
        lines.append(f'  <circle cx="{lx + 6:.1f}" cy="{ly - 4:.1f}" r="4.5" fill="{color}"/>')
        lines.append(f'  <text x="{lx + 16:.1f}" y="{ly:.1f}" class="legend">d={d}</text>')
        lx += 78.0
    lines.append(f'  <circle cx="{lx + 14:.1f}" cy="{ly - 4:.1f}" r="4.0" fill="#334155"/>')
    lines.append(f'  <text x="{lx + 24:.1f}" y="{ly:.1f}" class="legend">WSM milestones</text>')
    lx += 135.0
    lines.append(
        f'  <polygon points="{lx + 6:.1f},{ly - 9:.1f} {lx + 11:.1f},{ly - 4:.1f} {lx + 6:.1f},{ly + 1:.1f} {lx + 1:.1f},{ly - 4:.1f}" '
        'fill="#ffffff" stroke="#334155" stroke-width="1.8"/>'
    )
    lines.append(f'  <text x="{lx + 18:.1f}" y="{ly:.1f}" class="legend">Paired WSD final</text>')
    lines.append("</svg>\n")
    return "\n".join(lines)


def render_fig2_lr_bowls(analysis: dict[str, Any]) -> str:
    """Fig 2: Per-width WSM and WSD LR bowls (d=256..768) with interior minima & extensions."""
    widths: list[int] = [int(w) for w in analysis["widths"]]
    pv = str(analysis["primary_variant"])
    W, H = 1280, 444
    lines = _svg_header(
        W,
        H,
        "WSM and WSD learning-rate bowls per width across d=256..768",
    )
    lines.append(
        '  <text x="24" y="30" class="title">'
        "Figure 2. WSM and paired WSD learning-rate bowls per width (10:1 decontaminated validation loss)"
        "</text>"
    )
    lines.append(
        f'  <text x="24" y="48" class="subtitle">'
        f"Solid: WSM ({_esc(VARIANT_LABELS.get(pv, pv))}) | Dashed: paired 20%-tail WSD (1-sqrt) | Dotted: live unmerged | "
        "Vertical tick: ScalingHeuristic v0 prior center"
        "</text>"
    )

    by_width: dict[int, list[dict[str, Any]]] = {}
    for r in analysis["runs"]:
        by_width.setdefault(int(r["hidden_size"]), []).append(r)
    for rows in by_width.values():
        rows.sort(key=lambda r: float(r["muonh_lr"]))

    n_panels = max(len(widths), 1)
    margin_l = 56.0
    margin_r = 20.0
    gap = 46.0
    panel_w = (W - margin_l - margin_r - gap * (n_panels - 1)) / n_panels
    py0, py1 = 92.0, 344.0

    for idx, d in enumerate(widths):
        px0 = margin_l + idx * (panel_w + gap)
        px1 = px0 + panel_w
        color = WIDTH_COLORS.get(d, "#2563eb")
        rows = by_width[d]
        ws = analysis["per_width_summary"][str(d)]
        prior_lr = float(ws["prior_muonh_lr"])

        lrs = [float(r["muonh_lr"]) for r in rows]
        wsm_y = [float(r["final_variants"][pv]["phase1_loss"]) for r in rows]
        wsd_y = [float(r["final_wsd"]["phase1_loss"]) for r in rows]
        live_y = [float(r["final_live"]["phase1_loss"]) for r in rows]

        x_lo = min(lrs) * 0.72
        x_hi = max(lrs) * 1.40
        all_y = wsm_y + wsd_y + live_y
        y_span = max(max(all_y) - min(all_y), 0.015)
        y_lo = min(all_y) - 0.14 * y_span
        y_hi = max(all_y) + 0.18 * y_span

        lines.append(
            f'  <rect x="{px0:.1f}" y="{py0:.1f}" width="{panel_w:.1f}" height="{py1 - py0:.1f}" class="frame"/>'
        )
        bowl = ws["wsm_bowl"]
        interior_str = "interior" if bowl["is_interior"] else f"edge:{bowl['boundary_side']}"
        lines.append(
            f'  <text x="{px0:.1f}" y="{py0 - 16:.1f}" class="panel-title">d = {d} (L={ws["num_layers"]})</text>'
        )
        lines.append(
            f'  <text x="{px0:.1f}" y="{py0 - 4:.1f}" class="panel-sub">'
            f'best LR={ws["best_wsm_lr"]:.4g} ({_esc(interior_str)})</text>'
        )

        for yt in _nice_lin_ticks(y_lo, y_hi, count=5):
            yy = _lin_map(yt, y_lo, y_hi, py1, py0)
            lines.append(f'  <line x1="{px0:.1f}" y1="{yy:.1f}" x2="{px1:.1f}" y2="{yy:.1f}" class="grid"/>')
            lines.append(f'  <text x="{px0 - 5:.1f}" y="{yy + 3.2:.1f}" text-anchor="end" class="tick">{yt:.3f}</text>')

        # Prior center reference line.
        if x_lo < prior_lr < x_hi:
            prx = _log_map(prior_lr, x_lo, x_hi, px0, px1)
            lines.append(
                f'  <line x1="{prx:.1f}" y1="{py0:.1f}" x2="{prx:.1f}" y2="{py1:.1f}" '
                'stroke="#94a3b8" stroke-width="1" stroke-dasharray="2,3"/>'
            )

        # Plot live (dotted gray), WSD (dashed dark), WSM (solid width color).
        for series, stroke, dash, sw in (
            (live_y, "#94a3b8", "2,3", 1.4),
            (wsd_y, "#0f172a", "5,3", 2.0),
            (wsm_y, color, "", 2.4),
        ):
            pts = [
                (_log_map(lr, x_lo, x_hi, px0, px1), _lin_map(yv, y_lo, y_hi, py1, py0))
                for lr, yv in zip(lrs, series, strict=True)
            ]
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            lines.append(f'  <polyline fill="none" stroke="{stroke}" stroke-width="{sw}"{dash_attr} points="{poly}"/>')

        for r, lr, wy, dy in zip(rows, lrs, wsm_y, wsd_y, strict=True):
            xx = _log_map(lr, x_lo, x_hi, px0, px1)
            yy_w = _lin_map(wy, y_lo, y_hi, py1, py0)
            yy_d = _lin_map(dy, y_lo, y_hi, py1, py0)
            mult = float(r["lr_multiplier"])
            is_ext = mult < 0.25 or mult > 3.5
            rad = 5.0 if is_ext else 4.0
            lines.append(f'  <circle cx="{xx:.1f}" cy="{yy_w:.1f}" r="{rad:.1f}" fill="{color}" stroke="#ffffff" stroke-width="1"/>')
            lines.append(
                f'  <polygon points="{xx:.1f},{yy_d - 4:.1f} {xx + 4:.1f},{yy_d:.1f} {xx:.1f},{yy_d + 4:.1f} {xx - 4:.1f},{yy_d:.1f}" '
                'fill="#ffffff" stroke="#0f172a" stroke-width="1.5"/>'
            )
            lines.append(f'  <text x="{xx:.1f}" y="{py1 + 14:.1f}" text-anchor="middle" class="tick">{mult:g}x</text>')
            lines.append(f'  <text x="{xx:.1f}" y="{py1 + 26:.1f}" text-anchor="middle" class="panel-sub">{lr:.3g}</text>')

        snr_info = ws.get("gate4_snr") or {}
        direct_perts = snr_info.get("direct_perturbations") or {}
        for _pk, pv_info in sorted(direct_perts.items(), key=lambda kv: kv[1]["muonh_lr"]):
            px_p = _log_map(float(pv_info["muonh_lr"]), x_lo, x_hi, px0, px1)
            py_p = _lin_map(float(pv_info["pert_loss"]), y_lo, y_hi, py1, py0)
            lines.append(
                f'  <rect x="{px_p - 3.2:.1f}" y="{py_p - 3.2:.1f}" width="6.4" height="6.4" '
                f'fill="#f59e0b" stroke="#0f172a" stroke-width="1"/>'
            )

        if snr_info.get("gate4_verification_method") == "direct_pm30_runs" and direct_perts:
            ordered_p = sorted(direct_perts.values(), key=lambda v: float(v["muonh_lr"]))
            snr_str = " / ".join(f"{float(v['snr']):.1f}x" for v in ordered_p)
            lines.append(
                f'  <text x="{px0 + 6:.1f}" y="{py0 + 15:.1f}" class="annot">'
                f"Direct ±30% SNR: {snr_str}</text>"
            )
        elif (
            snr_info.get("snr_quad_minus30_vs_se_low") is not None
            and snr_info.get("snr_quad_plus30_vs_se_high") is not None
        ):
            s_lo = float(snr_info["snr_quad_minus30_vs_se_low"])
            s_hi = float(snr_info["snr_quad_plus30_vs_se_high"])
            lines.append(
                f'  <text x="{px0 + 6:.1f}" y="{py0 + 15:.1f}" class="annot">'
                f"3x-SE proxy lb: {s_lo:.1f}x / {s_hi:.1f}x</text>"
            )

    lines.append(f'  <text x="{W / 2:.1f}" y="392" text-anchor="middle" class="axis-title">MuonH LR (multiplier of ScalingHeuristic prior and absolute value, log scale)</text>')

    # Legend.
    ly = 420.0
    lines.append(f'  <line x1="52" y1="{ly - 4:.1f}" x2="78" y2="{ly - 4:.1f}" stroke="#2563eb" stroke-width="2.4"/>')
    lines.append(f'  <circle cx="65" cy="{ly - 4:.1f}" r="4" fill="#2563eb"/>')
    lines.append(f'  <text x="86" y="{ly:.1f}" class="legend">WSM ({_esc(VARIANT_LABELS.get(pv, pv))})</text>')
    lines.append(f'  <line x1="280" y1="{ly - 4:.1f}" x2="306" y2="{ly - 4:.1f}" stroke="#0f172a" stroke-width="2.0" stroke-dasharray="5,3"/>')
    lines.append(f'  <polygon points="293,{ly - 8:.1f} 297,{ly - 4:.1f} 293,{ly:.1f} 289,{ly - 4:.1f}" fill="#ffffff" stroke="#0f172a" stroke-width="1.5"/>')
    lines.append(f'  <text x="314" y="{ly:.1f}" class="legend">Paired WSD (1-sqrt cooldown)</text>')
    lines.append(f'  <line x1="525" y1="{ly - 4:.1f}" x2="551" y2="{ly - 4:.1f}" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="2,3"/>')
    lines.append(f'  <text x="559" y="{ly:.1f}" class="legend">Live unmerged at T</text>')
    lines.append(f'  <rect x="700" y="{ly - 8:.1f}" width="7" height="7" fill="#f59e0b" stroke="#0f172a" stroke-width="1"/>')
    lines.append(f'  <text x="714" y="{ly:.1f}" class="legend">Direct ±30% Gate 4 perturbation (d=384)</text>')
    lines.append("</svg>\n")
    return "\n".join(lines)


def render_fig3_wsm_vs_wsd(analysis: dict[str, Any]) -> str:
    """Fig 3: Paired WSM vs WSD scatter and 4-variant deltas across widths."""
    W, H = 1160, 500
    pv = str(analysis["primary_variant"])
    vf = analysis["variant_fidelity"]
    widths: list[int] = [int(w) for w in analysis["widths"]]
    lines = _svg_header(W, H, "Paired WSM vs WSD scatter and merge variant deltas across widths")

    lines.append(
        '  <text x="28" y="32" class="title">'
        "Figure 3. Paired WSM vs. WSD fidelity and merge-variant comparison (35,399 decontaminated windows)"
        "</text>"
    )
    lines.append(
        f'  <text x="28" y="51" class="subtitle">'
        f"Left: all paired runs for primary variant {_esc(VARIANT_LABELS.get(pv, pv))} | "
        "Right: mean L_WSM - L_WSD (nats) across all 4 merge rules and widths"
        "</text>"
    )

    # Left panel: WSM vs WSD scatter.
    lp_x0, lp_y0, lp_x1, lp_y1 = 80.0, 92.0, 520.0, 424.0
    lines.append(f'  <rect x="{lp_x0:.1f}" y="{lp_y0:.1f}" width="{lp_x1 - lp_x0:.1f}" height="{lp_y1 - lp_y0:.1f}" class="frame"/>')
    lines.append('  <text x="80" y="80" class="panel-title">A. Paired WSM vs. WSD 10:1 validation loss</text>')

    pts_data: list[tuple[int, float, float]] = []
    for r in analysis["runs"]:
        vrep = r["final_variants"].get(pv)
        wrep = r["final_wsd"]
        if vrep is not None and wrep is not None:
            pts_data.append((int(r["hidden_size"]), float(wrep["phase1_loss"]), float(vrep["phase1_loss"])))

    vals = [v for _, x, y in pts_data for v in (x, y)]
    vmin = min(vals) - 0.02 * (max(vals) - min(vals) + 1e-6)
    vmax = max(vals) + 0.02 * (max(vals) - min(vals) + 1e-6)

    for tk in _nice_lin_ticks(vmin, vmax, count=5):
        px = _lin_map(tk, vmin, vmax, lp_x0, lp_x1)
        py = _lin_map(tk, vmin, vmax, lp_y1, lp_y0)
        lines.append(f'  <line x1="{px:.1f}" y1="{lp_y0:.1f}" x2="{px:.1f}" y2="{lp_y1:.1f}" class="grid"/>')
        lines.append(f'  <line x1="{lp_x0:.1f}" y1="{py:.1f}" x2="{lp_x1:.1f}" y2="{py:.1f}" class="grid"/>')
        lines.append(f'  <text x="{px:.1f}" y="{lp_y1 + 15:.1f}" text-anchor="middle" class="tick">{tk:.3f}</text>')
        lines.append(f'  <text x="{lp_x0 - 8:.1f}" y="{py + 3.5:.1f}" text-anchor="end" class="tick">{tk:.3f}</text>')

    # Identity y=x line.
    lines.append(
        f'  <line x1="{lp_x0:.1f}" y1="{lp_y1:.1f}" x2="{lp_x1:.1f}" y2="{lp_y0:.1f}" '
        'stroke="#64748b" stroke-width="1.3" stroke-dasharray="5,4"/>'
    )
    for d, x, y in pts_data:
        px = _lin_map(x, vmin, vmax, lp_x0, lp_x1)
        py = _lin_map(y, vmin, vmax, lp_y1, lp_y0)
        c = WIDTH_COLORS.get(d, "#334155")
        lines.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="5.0" fill="{c}" fill-opacity="0.88" stroke="#ffffff" stroke-width="1"/>')

    pv_stats = vf[pv]
    lines.append(
        f'  <text x="{lp_x0 + 12:.1f}" y="{lp_y0 + 20:.1f}" class="annot">'
        f'Pearson r = {pv_stats["pearson_r_vs_wsd"]:.5f}</text>'
    )
    lines.append(
        f'  <text x="{lp_x0 + 12:.1f}" y="{lp_y0 + 36:.1f}" class="annot">'
        f'Spearman ρ = {pv_stats["spearman_rho_vs_wsd"]:.5f}</text>'
    )
    lines.append(
        f'  <text x="{lp_x0 + 12:.1f}" y="{lp_y0 + 52:.1f}" class="annot">'
        f'Mean Δ(WSM-WSD) = {pv_stats["mean_delta_vs_wsd"]:+.4f} nats</text>'
    )
    lines.append(
        f'  <text x="{lp_x0 + 12:.1f}" y="{lp_y0 + 68:.1f}" class="annot">'
        f'Best LR match = {_esc(pv_stats["best_lr_match_str"])}</text>'
    )
    lines.append(f'  <text x="{(lp_x0 + lp_x1) / 2:.1f}" y="{lp_y1 + 36:.1f}" text-anchor="middle" class="axis-title">Paired WSD Final Val Loss (10:1, nats)</text>')
    lines.append(
        f'  <g transform="translate(22,{(lp_y0 + lp_y1) / 2:.1f}) rotate(-90)">'
        '<text x="0" y="0" text-anchor="middle" class="axis-title">WSM Merged Val Loss (10:1, nats)</text></g>'
    )

    # Right panel: grouped bar chart of mean delta (L_WSM - L_WSD) per width & overall for all 4 variants.
    rp_x0, rp_y0, rp_x1, rp_y1 = 605.0, 92.0, 1130.0, 424.0
    lines.append(f'  <rect x="{rp_x0:.1f}" y="{rp_y0:.1f}" width="{rp_x1 - rp_x0:.1f}" height="{rp_y1 - rp_y0:.1f}" class="frame"/>')
    lines.append('  <text x="605" y="80" class="panel-title">B. Variant gap Δ = L_WSM − L_WSD across widths (nats)</text>')

    groups = [*([str(d) for d in widths]), "All"]
    all_deltas: list[float] = [0.0]
    for tag in VARIANT_KEYS:
        all_deltas.append(float(vf[tag]["mean_delta_vs_wsd"]))
        for d in widths:
            pw_d = vf[tag]["per_width"].get(str(d))
            if pw_d:
                all_deltas.append(float(pw_d["mean_delta_vs_wsd"]))
    d_lo = min(all_deltas)
    d_hi = max(all_deltas)
    pad = max((d_hi - d_lo) * 0.18, 0.002)
    d_lo -= pad
    d_hi += pad

    for tk in _nice_lin_ticks(d_lo, d_hi, count=5):
        py = _lin_map(tk, d_lo, d_hi, rp_y1, rp_y0)
        lines.append(f'  <line x1="{rp_x0:.1f}" y1="{py:.1f}" x2="{rp_x1:.1f}" y2="{py:.1f}" class="grid"/>')
        lines.append(f'  <text x="{rp_x0 - 6:.1f}" y="{py + 3.5:.1f}" text-anchor="end" class="tick">{tk:+.4f}</text>')

    zero_y = _lin_map(0.0, d_lo, d_hi, rp_y1, rp_y0)
    lines.append(f'  <line x1="{rp_x0:.1f}" y1="{zero_y:.1f}" x2="{rp_x1:.1f}" y2="{zero_y:.1f}" stroke="#0f172a" stroke-width="1.1"/>')

    gw = (rp_x1 - rp_x0) / len(groups)
    bw = (gw * 0.72) / len(VARIANT_KEYS)
    for g_idx, g_label in enumerate(groups):
        gx_center = rp_x0 + (g_idx + 0.5) * gw
        gx_start = gx_center - 0.5 * len(VARIANT_KEYS) * bw
        for v_idx, tag in enumerate(VARIANT_KEYS):
            val = (
                float(vf[tag]["mean_delta_vs_wsd"])
                if g_label == "All"
                else float(vf[tag]["per_width"][g_label]["mean_delta_vs_wsd"])
            )
            bx = gx_start + v_idx * bw
            by = _lin_map(val, d_lo, d_hi, rp_y1, rp_y0)
            top = min(zero_y, by)
            bh = max(abs(by - zero_y), 1.0)
            lines.append(
                f'  <rect x="{bx:.1f}" y="{top:.1f}" width="{bw - 1.5:.1f}" height="{bh:.1f}" '
                f'fill="{VARIANT_COLORS[tag]}" rx="1.5"/>'
            )
        lbl = f"d={g_label}" if g_label != "All" else "All"
        lines.append(f'  <text x="{gx_center:.1f}" y="{rp_y1 + 16:.1f}" text-anchor="middle" class="tick">{lbl}</text>')

    lines.append(f'  <text x="{(rp_x0 + rp_x1) / 2:.1f}" y="{rp_y1 + 36:.1f}" text-anchor="middle" class="axis-title">Model Width Group</text>')

    # Legends along bottom.
    ly = 482.0
    lx = 80.0
    for d in widths:
        lines.append(f'  <circle cx="{lx + 5:.1f}" cy="{ly - 4:.1f}" r="4.5" fill="{WIDTH_COLORS[d]}"/>')
        lines.append(f'  <text x="{lx + 14:.1f}" y="{ly:.1f}" class="legend">d={d}</text>')
        lx += 70.0
    lx = 605.0
    for tag in VARIANT_KEYS:
        lines.append(f'  <rect x="{lx:.1f}" y="{ly - 10:.1f}" width="10" height="10" fill="{VARIANT_COLORS[tag]}" rx="1.5"/>')
        lines.append(f'  <text x="{lx + 14:.1f}" y="{ly - 1:.1f}" class="legend">{_esc(VARIANT_LABELS[tag])}</text>')
        lx += 132.0
    lines.append("</svg>\n")
    return "\n".join(lines)


def render_fig4_stability_tripwires(analysis: dict[str, Any]) -> str:
    """Fig 4: Aggregated stability tripwires from #625 across widths d=256..768."""
    W, H = 1240, 620
    widths: list[int] = [int(w) for w in analysis["widths"]]
    pws = analysis["per_width_summary"]
    lines = _svg_header(W, H, "Aggregated stability tripwires across widths d=256..768")

    lines.append(
        '  <text x="28" y="30" class="title">'
        "Figure 4. Aggregated stability tripwires across widths (best-LR runs, final 10% mean and peak)"
        "</text>"
    )
    lines.append(
        '  <text x="28" y="48" class="subtitle">'
        "Checking Gate 3 telemetry fidelity: comparing small widths against d=512..768 across all #625 stability tripwires"
        "</text>"
    )

    panels: list[tuple[str, str, str, str]] = [
        ("logits/logsumexp_sq", "Logits: logsumexp² (z-loss)", "last_10pct_mean", "max"),
        ("logits/max_abs", "Logits: max |logit|", "last_10pct_mean", "max"),
        ("norms/final_norm_rms", "Norms: final_norm RMS", "last_10pct_mean", "max"),
        ("norms/router_rms", "Unconstrained: router RMS", "last_10pct_mean", "max"),
        ("optim/grad_norm_unconstrained", "Optim: unconstrained grad norm", "last_10pct_mean", "p95"),
        ("optim/hyperball_max_drift", "Hyperball: max norm drift", "max", "max"),
        ("moe/routing_entropy_norm", "MoE: norm routing entropy H/ln(E)", "last_10pct_mean", "min"),
        ("moe/min_layer_expert_grad_ratio", "MoE: min/mean expert grad ratio", "last_10pct_mean", "min"),
        ("activations/residual_rms", "Depth: residual stream RMS", "last_10pct_mean", "max"),
        ("mamba/decay_rate_max", "Mamba-2: max decay rate exp(A_log)", "last_10pct_mean", "max"),
        ("mamba/dt_bias_rms", "Mamba-2: dt_bias RMS", "last_10pct_mean", "max"),
        ("moe/max_load_ratio", "MoE: max load ratio", "last_10pct_mean", "p95"),
    ]

    cols = 4
    rows_n = 3
    ml, mr, mt, mb = 64.0, 24.0, 84.0, 44.0
    gx, gy = 62.0, 48.0
    pw = (W - ml - mr - gx * (cols - 1)) / cols
    ph = (H - mt - mb - gy * (rows_n - 1)) / rows_n

    for idx, (metric_key, title, stat_primary, stat_secondary) in enumerate(panels):
        r_i = idx // cols
        c_i = idx % cols
        x0 = ml + c_i * (pw + gx)
        y0 = mt + r_i * (ph + gy)
        x1 = x0 + pw
        y1 = y0 + ph

        lines.append(f'  <rect x="{x0:.1f}" y="{y0:.1f}" width="{pw:.1f}" height="{ph:.1f}" class="frame"/>')
        lines.append(f'  <text x="{x0:.1f}" y="{y0 - 6:.1f}" class="panel-title" style="font-size:11px">{_esc(title)}</text>')

        vals_p: list[float] = []
        vals_s: list[float] = []
        for d in widths:
            ts = pws[str(d)].get("best_run_telemetry_summary", {}).get(metric_key, {})
            vp = float(ts.get(stat_primary, 0.0))
            vs = float(ts.get(stat_secondary, vp))
            vals_p.append(vp)
            vals_s.append(vs)

        all_v = vals_p + vals_s
        v_lo = min(0.0, min(all_v)) if min(all_v) >= 0.0 else min(all_v) * 1.1
        v_hi = max(all_v) * 1.18 if max(all_v) > 0.0 else 1.0
        if v_hi <= v_lo:
            v_hi = v_lo + 1.0

        for tk in _nice_lin_ticks(v_lo, v_hi, count=4):
            yy = _lin_map(tk, v_lo, v_hi, y1, y0)
            lines.append(f'  <line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x1:.1f}" y2="{yy:.1f}" class="grid"/>')
            lbl = f"{tk:.2e}" if (abs(tk) > 0 and abs(tk) < 1e-2) else f"{tk:.3g}"
            lines.append(f'  <text x="{x0 - 5:.1f}" y="{yy + 3:.1f}" text-anchor="end" class="tick">{lbl}</text>')

        step_x = pw / max(len(widths), 1)
        bw = step_x * 0.56
        for w_idx, d in enumerate(widths):
            cx = x0 + (w_idx + 0.5) * step_x
            vp = vals_p[w_idx]
            vs = vals_s[w_idx]
            yp = _lin_map(vp, v_lo, v_hi, y1, y0)
            y_base = _lin_map(max(0.0, v_lo), v_lo, v_hi, y1, y0)
            bh = max(abs(y_base - yp), 1.0)
            lines.append(
                f'  <rect x="{cx - bw / 2:.1f}" y="{min(yp, y_base):.1f}" width="{bw:.1f}" height="{bh:.1f}" '
                f'fill="{WIDTH_COLORS[d]}" fill-opacity="0.85" rx="2"/>'
            )
            if stat_secondary != stat_primary and math.isfinite(vs):
                ys = _lin_map(vs, v_lo, v_hi, y1, y0)
                lines.append(f'  <circle cx="{cx:.1f}" cy="{ys:.1f}" r="2.8" fill="#0f172a"/>')
            lines.append(f'  <text x="{cx:.1f}" y="{y1 + 13:.1f}" text-anchor="middle" class="tick">{d}</text>')

    lines.append(
        f'  <text x="{W / 2:.1f}" y="{H - 12:.1f}" text-anchor="middle" class="panel-sub">'
        "Bars: final 10% mean (or max for hyperball_max_drift) | Dark dots: run extreme (max / p95 / min)"
        "</text>"
    )
    lines.append("</svg>\n")
    return "\n".join(lines)


def write_all_figures(
    analysis: dict[str, Any],
    recommendations: dict[str, Any],
    assets_dir: Path,
) -> dict[str, Path]:
    """Generate and write all four deterministic SVG figures under assets_dir."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "fig1": assets_dir / "fig1_compute_scaling_and_slopes.svg",
        "fig2": assets_dir / "fig2_lr_bowls.svg",
        "fig3": assets_dir / "fig3_wsm_vs_wsd_fidelity.svg",
        "fig4": assets_dir / "fig4_stability_tripwires.svg",
    }
    outputs["fig1"].write_text(
        render_fig1_compute_scaling(analysis, recommendations), encoding="utf-8"
    )
    outputs["fig2"].write_text(render_fig2_lr_bowls(analysis), encoding="utf-8")
    outputs["fig3"].write_text(render_fig3_wsm_vs_wsd(analysis), encoding="utf-8")
    outputs["fig4"].write_text(render_fig4_stability_tripwires(analysis), encoding="utf-8")
    return outputs
