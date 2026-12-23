"""Statistical analysis, WSM-vs-WSD fidelity, Gate 1-4 checks, and evidence builder."""

import itertools
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from scaling_probe.per_window_eval import PerWindowEvalStats, compute_stratified_paired_se
from scaling_probe.spec_grid import ALL_WSM_VARIANTS

VARIANT_KEYS: tuple[str, ...] = tuple(tag for tag, _, _ in ALL_WSM_VARIANTS)
VARIANT_META: dict[str, tuple[str, bool]] = {
    tag: (curve.value, reproj) for tag, curve, reproj in ALL_WSM_VARIANTS
}


@dataclass(frozen=True)
class LocalSlopePoint:
    """Empirical finite-difference slope d log(L) / d log(C) between consecutive milestones."""

    hidden_size: int
    c_start: float
    c_end: float
    c_geom_mid: float
    loss_start: float
    loss_end: float
    d_log_l_d_log_c: float


@dataclass(frozen=True)
class QuadraticBowlFit:
    """Local quadratic fit L(log lr) = a * (x - x_star)^2 + l_star around an interior minimum."""

    hidden_size: int
    metric_label: str
    lr_grid: tuple[float, ...]
    losses: tuple[float, ...]
    best_grid_lr: float
    best_grid_loss: float
    is_interior: bool
    boundary_side: str | None  # "low", "high", or None
    a_curvature: float | None
    lr_star: float | None
    loss_star: float | None
    delta_loss_plus_30pct: float | None
    delta_loss_minus_30pct: float | None
    delta_loss_30pct_min: float | None


def pearson_r(xs: np.ndarray, ys: np.ndarray) -> float:
    """Compute exact Pearson correlation coefficient between two 1D arrays."""
    if xs.size < 2 or ys.size != xs.size:
        return float("nan")
    dx = xs - xs.mean()
    dy = ys - ys.mean()
    denom = math.sqrt(float(np.dot(dx, dx) * np.dot(dy, dy)))
    if denom <= 0.0:
        return float("nan")
    return float(np.dot(dx, dy) / denom)


def _average_ranks(vals: np.ndarray) -> np.ndarray:
    """Return 1-indexed mid-ranks handling ties exactly."""
    order = np.argsort(vals, kind="mergesort")
    sorted_vals = vals[order]
    n = len(vals)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_rho(xs: np.ndarray, ys: np.ndarray) -> float:
    """Compute exact Spearman rank correlation with average tie ranks."""
    if xs.size < 2 or ys.size != xs.size:
        return float("nan")
    return pearson_r(_average_ranks(xs), _average_ranks(ys))


def compute_empirical_local_slopes(
    hidden_size: int,
    compute_flops: list[float],
    losses: list[float],
) -> list[LocalSlopePoint]:
    """Compute pairwise empirical local slopes d log(L) / d log(C) without curve fitting."""
    pairs = sorted(zip(compute_flops, losses, strict=True), key=lambda p: p[0])
    out: list[LocalSlopePoint] = []
    for (c0, l0), (c1, l1) in itertools.pairwise(pairs):
        if c0 <= 0.0 or c1 <= c0 or l0 <= 0.0 or l1 <= 0.0:
            continue
        slope = (math.log(l1) - math.log(l0)) / (math.log(c1) - math.log(c0))
        out.append(
            LocalSlopePoint(
                hidden_size=hidden_size,
                c_start=c0,
                c_end=c1,
                c_geom_mid=math.sqrt(c0 * c1),
                loss_start=l0,
                loss_end=l1,
                d_log_l_d_log_c=slope,
            )
        )
    return out


def fit_lr_bowl(
    hidden_size: int,
    metric_label: str,
    lr_loss_pairs: list[tuple[float, float]],
) -> QuadraticBowlFit:
    """Check whether best LR is interior and fit local log-LR quadratic around the minimum."""
    ordered = sorted(lr_loss_pairs, key=lambda p: p[0])
    lrs = [p[0] for p in ordered]
    losses = [p[1] for p in ordered]
    best_idx = min(range(len(losses)), key=lambda i: losses[i])
    best_lr = lrs[best_idx]
    best_loss = losses[best_idx]

    boundary_side: str | None = None
    if best_idx == 0:
        boundary_side = "low"
    elif best_idx == len(ordered) - 1:
        boundary_side = "high"
    is_interior = boundary_side is None and len(ordered) >= 3

    a_curv: float | None = None
    lr_star: float | None = None
    loss_star: float | None = None
    d_plus: float | None = None
    d_minus: float | None = None
    d_min: float | None = None

    if is_interior:
        # Use the 3 points directly bracketing the best grid LR: (best_idx - 1, best_idx, best_idx + 1).
        tri_x = np.log(np.asarray(lrs[best_idx - 1 : best_idx + 2], dtype=np.float64))
        tri_y = np.asarray(losses[best_idx - 1 : best_idx + 2], dtype=np.float64)
        # Solve y = c2 * x^2 + c1 * x + c0 exactly through the 3 bracketing points.
        c2, c1, c0 = np.polyfit(tri_x, tri_y, deg=2)
        if c2 > 0.0:
            x_star = -c1 / (2.0 * c2)
            a_curv = float(c2)
            lr_star = float(math.exp(x_star))
            loss_star = float(c2 * x_star * x_star + c1 * x_star + c0)
            d_plus = float(c2 * (math.log(1.3) ** 2))
            d_minus = float(c2 * (math.log(0.7) ** 2))
            d_min = min(d_plus, d_minus)

    return QuadraticBowlFit(
        hidden_size=hidden_size,
        metric_label=metric_label,
        lr_grid=tuple(lrs),
        losses=tuple(losses),
        best_grid_lr=best_lr,
        best_grid_loss=best_loss,
        is_interior=is_interior,
        boundary_side=boundary_side,
        a_curvature=a_curv,
        lr_star=lr_star,
        loss_star=loss_star,
        delta_loss_plus_30pct=d_plus,
        delta_loss_minus_30pct=d_minus,
        delta_loss_30pct_min=d_min,
    )


def extract_run_eval_table(receipt: dict[str, Any]) -> dict[str, Any]:
    """Extract canonical milestone and final eval metrics from one run receipt."""
    d = int(receipt["model"]["hidden_size"])
    lr = float(receipt["schedule"]["muonh_lr"])
    lr_mult = float(receipt["schedule"]["lr_multiplier"])
    milestones_meta = receipt["schedule"]["milestones"]
    m_by_idx = {int(m["index"]): m for m in milestones_meta}

    # Gather all merged eval reports across Phase 1 and Phase 2.
    eval_by_window: dict[str, dict[str, Any]] = {}
    for phase_key in ("phase1_wsm", "phase2_wsm_tail"):
        phase = receipt.get(phase_key)
        if not phase:
            continue
        for entry in phase.get("merged_evals", []):
            eval_by_window[str(entry["window"])] = entry["report"]

    m5_idx = max(m_by_idx.keys())
    phase2 = receipt.get("phase2_wsm_tail") or {}
    phase3 = receipt.get("phase3_wsd_tail") or {}
    live_final_report = (
        phase2["live_evals"][-1]["report"] if phase2.get("live_evals") else None
    )
    wsd_final_report = (
        phase3["live_evals"][-1]["report"] if phase3.get("live_evals") else None
    )

    milestone_rows: list[dict[str, Any]] = []
    for idx in sorted(m_by_idx.keys()):
        m = m_by_idx[idx]
        live_rep = live_final_report if idx == m5_idx else eval_by_window.get(f"m{idx}_live")
        variant_reps: dict[str, Any] = {}
        for tag in VARIANT_KEYS:
            key = f"m{idx}_{tag}"
            if key in eval_by_window:
                variant_reps[tag] = eval_by_window[key]
        milestone_rows.append(
            {
                "index": idx,
                "step": int(m["step"]),
                "tokens": int(m["tokens"]),
                "flops": float(m["flops"]),
                "live": live_rep,
                "variants": variant_reps,
            }
        )

    return {
        "run_key": receipt["run_key"],
        "hidden_size": d,
        "num_layers": int(receipt["model"]["num_hidden_layers"]),
        "active_params": int(receipt["model"]["active_params"]),
        "total_params": int(receipt["model"]["total_params"]),
        "total_tokens": int(receipt["schedule"]["total_tokens"]),
        "total_flops": float(receipt["schedule"]["total_flops"]),
        "prior_muonh_lr": float(receipt["schedule"]["prior_muonh_lr"]),
        "lr_multiplier": lr_mult,
        "muonh_lr": lr,
        "milestones": milestone_rows,
        "final_live": live_final_report,
        "final_variants": {
            tag: eval_by_window.get(f"m{m5_idx}_{tag}") for tag in VARIANT_KEYS
        },
        "final_wsd": wsd_final_report,
        "within_run_paired_se": receipt.get("within_run_paired_se", {}),
        "wsm_telemetry": receipt.get("wsm_telemetry", {}),
        "wsd_telemetry": receipt.get("wsd_telemetry", {}),
        "wandb_wsm_url": (phase2.get("wandb_url") if phase2 else None),
        "wandb_wsd_url": (phase3.get("wandb_url") if phase3 else None),
        "wall_seconds": float(receipt.get("wall_seconds", 0.0)),
    }


def analyze_sweep(
    receipts: list[dict[str, Any]],
    *,
    per_window_dir: Path | None = None,
    direct_gate4_dir: Path | None = None,
    direct_gate4_per_window_dir: Path | None = None,
    primary_variant: str | None = None,
) -> dict[str, Any]:
    """Run complete cross-width analysis: WSM vs WSD fidelity, LR bowls, slopes, and Gate 1-4."""
    parsed = [extract_run_eval_table(r) for r in receipts]
    by_width: dict[int, list[dict[str, Any]]] = {}
    for row in parsed:
        by_width.setdefault(row["hidden_size"], []).append(row)
    for rows in by_width.values():
        rows.sort(key=lambda r: r["muonh_lr"])

    widths = sorted(by_width.keys())

    # 1. WSM vs WSD fidelity across all 4 variants (overall + per width).
    variant_fidelity: dict[str, dict[str, Any]] = {}
    for tag in VARIANT_KEYS:
        curve_name, reproj = VARIANT_META[tag]
        wsm_vals: list[float] = []
        wsd_vals: list[float] = []
        live_vals: list[float] = []
        per_width_stats: dict[str, dict[str, Any]] = {}
        lr_matches = 0
        lr_total = 0

        for d in widths:
            d_wsm: list[float] = []
            d_wsd: list[float] = []
            d_live: list[float] = []
            d_lrs: list[float] = []
            for row in by_width[d]:
                vrep = row["final_variants"].get(tag)
                wrep = row["final_wsd"]
                lrep = row["final_live"]
                if vrep is None or wrep is None:
                    continue
                vw = float(vrep["phase1_loss"])
                ww = float(wrep["phase1_loss"])
                lw = float(lrep["phase1_loss"]) if lrep is not None else float("nan")
                wsm_vals.append(vw)
                wsd_vals.append(ww)
                live_vals.append(lw)
                d_wsm.append(vw)
                d_wsd.append(ww)
                d_live.append(lw)
                d_lrs.append(row["muonh_lr"])

            if d_wsm:
                arr_wsm = np.asarray(d_wsm, dtype=np.float64)
                arr_wsd = np.asarray(d_wsd, dtype=np.float64)
                arr_live = np.asarray(d_live, dtype=np.float64)
                best_wsm_lr = d_lrs[int(np.argmin(arr_wsm))]
                best_wsd_lr = d_lrs[int(np.argmin(arr_wsd))]
                matched = best_wsm_lr == best_wsd_lr
                lr_matches += int(matched)
                lr_total += 1
                per_width_stats[str(d)] = {
                    "n_runs": len(d_wsm),
                    "mean_delta_vs_live": float(np.nanmean(arr_wsm - arr_live)),
                    "mean_delta_vs_wsd": float(np.mean(arr_wsm - arr_wsd)),
                    "mean_abs_delta_vs_wsd": float(np.mean(np.abs(arr_wsm - arr_wsd))),
                    "pearson_r_vs_wsd": pearson_r(arr_wsm, arr_wsd),
                    "spearman_rho_vs_wsd": spearman_rho(arr_wsm, arr_wsd),
                    "best_wsm_lr": best_wsm_lr,
                    "best_wsd_lr": best_wsd_lr,
                    "best_lr_match": matched,
                }

        all_wsm = np.asarray(wsm_vals, dtype=np.float64)
        all_wsd = np.asarray(wsd_vals, dtype=np.float64)
        all_live = np.asarray(live_vals, dtype=np.float64)
        variant_fidelity[tag] = {
            "variant": tag,
            "merge_curve": curve_name,
            "reproject_hyperball": reproj,
            "n_runs": len(wsm_vals),
            "mean_delta_vs_live": float(np.nanmean(all_wsm - all_live)),
            "mean_delta_vs_wsd": float(np.mean(all_wsm - all_wsd)),
            "mean_abs_delta_vs_wsd": float(np.mean(np.abs(all_wsm - all_wsd))),
            "pearson_r_vs_wsd": pearson_r(all_wsm, all_wsd),
            "spearman_rho_vs_wsd": spearman_rho(all_wsm, all_wsd),
            "best_lr_matches": lr_matches,
            "best_lr_total_widths": lr_total,
            "best_lr_match_str": f"{lr_matches}/{lr_total}",
            "per_width": per_width_stats,
        }

    # Select best WSM variant automatically if not specified: highest best-LR match, then smallest |delta vs WSD|, then highest Spearman rho.
    if primary_variant is None:
        primary_variant = max(
            VARIANT_KEYS,
            key=lambda k: (
                variant_fidelity[k]["best_lr_matches"],
                -variant_fidelity[k]["mean_abs_delta_vs_wsd"],
                variant_fidelity[k]["spearman_rho_vs_wsd"],
            ),
        )

    # 2. Per-width LR bowls (primary WSM variant + WSD), empirical local slopes, and cross-LR paired SEs.
    per_width_summary: dict[str, dict[str, Any]] = {}
    all_local_slopes: dict[str, list[dict[str, Any]]] = {}

    for d in widths:
        rows = by_width[d]
        wsm_pairs = [
            (r["muonh_lr"], float(r["final_variants"][primary_variant]["phase1_loss"]))
            for r in rows
            if r["final_variants"].get(primary_variant) is not None
        ]
        wsd_pairs = [
            (r["muonh_lr"], float(r["final_wsd"]["phase1_loss"]))
            for r in rows
            if r["final_wsd"] is not None
        ]
        wsm_bowl = fit_lr_bowl(d, f"wsm_{primary_variant}", wsm_pairs)
        wsd_bowl = fit_lr_bowl(d, "wsd", wsd_pairs)

        best_wsm_row = min(
            (r for r in rows if r["final_variants"].get(primary_variant) is not None),
            key=lambda r: float(r["final_variants"][primary_variant]["phase1_loss"]),
        )
        best_wsd_row = min(
            (r for r in rows if r["final_wsd"] is not None),
            key=lambda r: float(r["final_wsd"]["phase1_loss"]),
        )

        # Compute empirical local slopes along the best-LR trajectory (using primary_variant where available, falling back to 1sqrt_noreproj / mean_noreproj).
        c_pts: list[float] = []
        l_pts: list[float] = []
        milestone_curve: list[dict[str, Any]] = []
        fallback_tag = (
            "1sqrt_noreproj" if "1sqrt" in primary_variant else "mean_noreproj"
        )
        for ms in best_wsm_row["milestones"]:
            vdict = ms["variants"]
            chosen_tag = (
                primary_variant
                if primary_variant in vdict
                else (fallback_tag if fallback_tag in vdict else next(iter(vdict), None))
            )
            wsm_loss = float(vdict[chosen_tag]["phase1_loss"]) if chosen_tag else float("nan")
            wsm_unw = (
                float(vdict[chosen_tag]["phase1_loss_unweighted"])
                if chosen_tag
                else float("nan")
            )
            live_loss = float(ms["live"]["phase1_loss"]) if ms["live"] else float("nan")
            c_pts.append(float(ms["flops"]))
            l_pts.append(wsm_loss)
            milestone_curve.append(
                {
                    "index": ms["index"],
                    "step": ms["step"],
                    "tokens": ms["tokens"],
                    "flops": ms["flops"],
                    "variant_used": chosen_tag,
                    "wsm_loss_10_1": wsm_loss,
                    "wsm_loss_1_1": wsm_unw,
                    "live_loss_10_1": live_loss,
                }
            )
        slopes = compute_empirical_local_slopes(d, c_pts, l_pts)
        all_local_slopes[str(d)] = [asdict(s) for s in slopes]

        # Cross-LR paired SEs at this width (when per-window .npz files are available).
        cross_lr_se: dict[str, dict[str, Any]] = {}
        gate4_snr: dict[str, Any] = {}
        if per_window_dir is not None:
            best_key = best_wsm_row["run_key"]
            best_npz = per_window_dir / best_key / f"wsm_{primary_variant}.npz"
            if best_npz.is_file():
                best_stats = PerWindowEvalStats.load_npz(best_npz)
                sorted_keys = [r["run_key"] for r in rows]
                best_pos = sorted_keys.index(best_key)
                low_key = sorted_keys[best_pos - 1] if best_pos > 0 else None
                high_key = (
                    sorted_keys[best_pos + 1] if best_pos + 1 < len(sorted_keys) else None
                )
                se_low: float | None = None
                se_high: float | None = None
                for other in rows:
                    if other["run_key"] == best_key:
                        continue
                    other_npz = per_window_dir / other["run_key"] / f"wsm_{primary_variant}.npz"
                    if not other_npz.is_file():
                        continue
                    other_stats = PerWindowEvalStats.load_npz(other_npz)
                    comp = compute_stratified_paired_se(other_stats, best_stats)
                    cross_lr_se[f"{other['run_key']}_vs_{best_key}"] = asdict(comp)
                    if other["run_key"] == low_key:
                        se_low = comp.se
                    if other["run_key"] == high_key:
                        se_high = comp.se

                if (
                    se_low is not None
                    and se_high is not None
                    and wsm_bowl.delta_loss_minus_30pct is not None
                    and wsm_bowl.delta_loss_plus_30pct is not None
                ):
                    snr_low = (
                        wsm_bowl.delta_loss_minus_30pct / se_low
                        if se_low > 0.0
                        else float("inf")
                    )
                    snr_high = (
                        wsm_bowl.delta_loss_plus_30pct / se_high
                        if se_high > 0.0
                        else float("inf")
                    )
                    snr_matched_min = min(snr_low, snr_high)
                    gate4_snr = {
                        "gate4_verification_method": "3x_neighbor_proxy_lower_bound",
                        "delta_loss_30pct_min": wsm_bowl.delta_loss_30pct_min,
                        "delta_loss_plus_30pct": wsm_bowl.delta_loss_plus_30pct,
                        "delta_loss_minus_30pct": wsm_bowl.delta_loss_minus_30pct,
                        "se_low_3x_neighbor": se_low,
                        "se_high_3x_neighbor": se_high,
                        "snr_quad_minus30_vs_se_low": snr_low,
                        "snr_quad_plus30_vs_se_high": snr_high,
                        "snr_quad_matched_min": snr_matched_min,
                        "direct_perturbations": {},
                        "direct_min_snr": None,
                        "passes_10x_direct": None,
                        "passes_10x": bool(snr_matched_min > 10.0),
                    }

                # Attach direct +/-30% perturbation paired SEs when present for this width.
                if direct_gate4_dir is not None and direct_gate4_per_window_dir is not None:
                    direct_map: dict[str, Any] = {}
                    for p_json in sorted(direct_gate4_dir.glob(f"d{d}_lr*.json")):
                        rec = json.loads(p_json.read_text(encoding="utf-8"))
                        rk = str(rec["run_key"])
                        p_npz = direct_gate4_per_window_dir / rk / f"wsm_{primary_variant}.npz"
                        if not p_npz.is_file():
                            continue
                        p_stats = PerWindowEvalStats.load_npz(p_npz)
                        comp = compute_stratified_paired_se(p_stats, best_stats)
                        direct_map[rk] = {
                            "muonh_lr": float(rec["schedule"]["muonh_lr"]),
                            "lr_multiplier": float(rec["schedule"]["lr_multiplier"]),
                            "ratio_vs_best_grid_lr": float(rec["schedule"]["muonh_lr"])
                            / float(best_wsm_row["muonh_lr"]),
                            "pert_loss": comp.loss_a,
                            "base_loss": comp.loss_b,
                            "delta_loss": comp.delta,
                            "paired_se": comp.se,
                            "snr": comp.z_score,
                            "num_windows": comp.num_windows,
                            "wandb_url": (rec.get("phase2_wsm_tail") or {}).get("wandb_url"),
                        }
                    if direct_map:
                        min_direct_snr = min(v["snr"] for v in direct_map.values())
                        passes_direct = bool(
                            all(v["delta_loss"] > 0.0 and v["snr"] > 10.0 for v in direct_map.values())
                        )
                        gate4_snr["gate4_verification_method"] = "direct_pm30_runs"
                        gate4_snr["direct_perturbations"] = direct_map
                        gate4_snr["direct_min_snr"] = min_direct_snr
                        gate4_snr["passes_10x_direct"] = passes_direct
                        gate4_snr["passes_10x"] = passes_direct

        final_vrep = best_wsm_row["final_variants"][primary_variant]
        final_wsd_rep = best_wsd_row["final_wsd"]
        per_width_summary[str(d)] = {
            "hidden_size": d,
            "num_layers": best_wsm_row["num_layers"],
            "active_params": best_wsm_row["active_params"],
            "total_params": best_wsm_row["total_params"],
            "max_tokens": best_wsm_row["total_tokens"],
            "max_flops": best_wsm_row["total_flops"],
            "prior_muonh_lr": best_wsm_row["prior_muonh_lr"],
            "primary_variant": primary_variant,
            "best_wsm_run_key": best_wsm_row["run_key"],
            "best_wsd_run_key": best_wsd_row["run_key"],
            "best_wsm_lr": best_wsm_row["muonh_lr"],
            "best_wsd_lr": best_wsd_row["muonh_lr"],
            "wsm_val_10_1": float(final_vrep["phase1_loss"]),
            "wsm_val_1_1": float(final_vrep["phase1_loss_unweighted"]),
            "wsd_val_10_1": float(final_wsd_rep["phase1_loss"]),
            "wsd_val_1_1": float(final_wsd_rep["phase1_loss_unweighted"]),
            "wsm_bowl": asdict(wsm_bowl),
            "wsd_bowl": asdict(wsd_bowl),
            "needs_boundary_extension": (not wsm_bowl.is_interior) or (not wsd_bowl.is_interior),
            "milestone_curve": milestone_curve,
            "local_slopes": all_local_slopes[str(d)],
            "cross_lr_paired_se": cross_lr_se,
            "gate4_snr": gate4_snr,
            "best_run_telemetry_summary": best_wsm_row["wsm_telemetry"].get("summary", {}),
        }

    return {
        "primary_variant": primary_variant,
        "widths": widths,
        "num_runs": len(parsed),
        "runs": parsed,
        "variant_fidelity": variant_fidelity,
        "per_width_summary": per_width_summary,
    }


def load_receipts_dir(runs_dir: Path) -> list[dict[str, Any]]:
    """Load all per-run JSON receipts from a directory."""
    receipts: list[dict[str, Any]] = []
    for p in sorted(runs_dir.glob("*.json")):
        receipts.append(json.loads(p.read_text(encoding="utf-8")))
    return receipts
