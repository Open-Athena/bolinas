"""Build and reconcile Issue #626 structured evidence receipts and 4 deterministic SVGs."""

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

from scaling_probe.analysis import (
    VARIANT_KEYS,
    analyze_sweep,
    load_receipts_dir,
)
from scaling_probe.plots import (
    render_fig1_compute_scaling,
    render_fig2_lr_bowls,
    render_fig3_wsm_vs_wsd,
    render_fig4_stability_tripwires,
    write_all_figures,
)


def evaluate_gates_and_recommendations(
    analysis: dict[str, Any],
    *,
    c_min_override: float | None = None,
    d_ref_override: int | None = None,
) -> dict[str, Any]:
    """Evaluate Selection Gates 1-4 per width and synthesize transfer sweep defaults."""
    widths: list[int] = [int(w) for w in analysis["widths"]]
    pws = analysis["per_width_summary"]
    pv = str(analysis["primary_variant"])
    vf = analysis["variant_fidelity"]

    # Reference regime from larger widths d >= 512 (or highest available widths).
    large_widths = [d for d in widths if d >= 512] or widths[-2:]
    ref_slopes: list[float] = []
    for d in large_widths:
        for s in pws[str(d)]["local_slopes"]:
            if math.isfinite(s["d_log_l_d_log_c"]):
                ref_slopes.append(float(s["d_log_l_d_log_c"]))
    ref_slope_median = float(statistics.median(ref_slopes)) if ref_slopes else -0.05

    # Gate 1..4 assessment per width.
    gate_status_by_width: dict[str, dict[str, Any]] = {}
    for d in widths:
        entry = pws[str(d)]
        wsm_bowl = entry["wsm_bowl"]
        wsd_bowl = entry["wsd_bowl"]

        # Gate 1: monotonic/non-stalling negative slope at tail tracking >=85% of the
        # large-width median slope without low-compute wobbles (like d=256's -0.0069 dip).
        slopes = [float(s["d_log_l_d_log_c"]) for s in entry["local_slopes"]]
        tail_slope = slopes[-1] if slopes else float("nan")
        min_slope_mag = min(abs(s) for s in slopes) if slopes else 0.0
        gate1_pass = bool(
            slopes
            and tail_slope < 0.0
            and abs(tail_slope) >= 0.85 * abs(ref_slope_median)
            and min_slope_mag >= 0.65 * abs(ref_slope_median)
            and abs(tail_slope) <= 2.5 * abs(ref_slope_median)
        )

        # Gate 2: clean interior LR bowl and WSM/WSD optimal-LR agreement.
        gate2_pass = bool(
            wsm_bowl["is_interior"]
            and wsd_bowl["is_interior"]
            and abs(float(entry["best_wsm_lr"]) - float(entry["best_wsd_lr"])) <= 1e-12
        )

        # Gate 3: stability tripwires finite and qualitatively consistent with d>=512.
        tel = entry.get("best_run_telemetry_summary", {})
        hb_drift = float(tel.get("optim/hyperball_max_drift", {}).get("max", 0.0))
        moe_ent = float(tel.get("moe/routing_entropy_norm", {}).get("last_10pct_mean", 0.0))
        res_rms = float(tel.get("activations/residual_rms", {}).get("last_10pct_mean", 0.0))
        lse_sq = float(tel.get("logits/logsumexp_sq", {}).get("last_10pct_mean", 0.0))
        gate3_pass = bool(
            math.isfinite(hb_drift)
            and hb_drift < 1e-3
            and math.isfinite(moe_ent)
            and moe_ent > 0.75
            and math.isfinite(res_rms)
            and res_rms < 50.0
            and math.isfinite(lse_sq)
            and lse_sq < 500.0
        )

        # Gate 4: verified directly via +/-30% runs or strictly via matched-side 3x-SE lower bound.
        g4 = entry.get("gate4_snr") or {}
        gate4_method = g4.get("gate4_verification_method")
        gate4_pass = bool(g4.get("passes_10x", False))
        gates_1_to_3_pass = gate1_pass and gate2_pass and gate3_pass
        all_pass = gates_1_to_3_pass and gate4_pass

        gate_status_by_width[str(d)] = {
            "gate1_power_law_onset": gate1_pass,
            "gate2_lr_consistency": gate2_pass,
            "gate3_telemetry_fidelity": gate3_pass,
            "gate4_snr_gt_10x": gate4_pass,
            "gate4_verification_method": gate4_method,
            "gates_1_to_3_pass": gates_1_to_3_pass,
            "all_gates_pass": all_pass,
            "tail_local_slope": tail_slope,
            "ref_large_width_median_slope": ref_slope_median,
            "direct_min_snr": g4.get("direct_min_snr"),
            "snr_quad_minus30_vs_se_low": g4.get("snr_quad_minus30_vs_se_low"),
            "snr_quad_plus30_vs_se_high": g4.get("snr_quad_plus30_vs_se_high"),
            "snr_quad_matched_min": g4.get("snr_quad_matched_min"),
            "hyperball_max_drift": hb_drift,
            "routing_entropy_norm_tail": moe_ent,
        }

    # Recommend smallest width passing all 4 gates (falling back to Gates 1-3 if Gate 4 runs are absent).
    passing_all = [d for d in widths if gate_status_by_width[str(d)]["all_gates_pass"]]
    passing_1_3 = [d for d in widths if gate_status_by_width[str(d)]["gates_1_to_3_pass"]]
    if d_ref_override is not None:
        d_ref = int(d_ref_override)
    elif passing_all:
        d_ref = min(passing_all)
    elif passing_1_3:
        d_ref = min(passing_1_3)
    else:
        d_ref = 384 if 384 in widths else widths[0]

    # Recommend C_min from the earliest interval of d_ref strictly above rejected widths'
    # compute horizon whose local slope reaches >=90% of the large-width reference slope.
    if c_min_override is not None:
        c_min_flops = float(c_min_override)
    else:
        rejected_max_flops = max(
            (
                float(pws[str(d)]["max_flops"])
                for d in widths
                if not gate_status_by_width[str(d)]["gate1_power_law_onset"]
            ),
            default=0.0,
        )
        c_min_flops = float(pws[str(d_ref)]["max_flops"])
        for sp in pws[str(d_ref)]["local_slopes"]:
            sl = float(sp["d_log_l_d_log_c"])
            if (
                float(sp["c_start"]) > rejected_max_flops
                and sl < 0.0
                and abs(sl) >= 0.90 * abs(ref_slope_median)
            ):
                c_min_flops = float(sp["c_start"])
                break

    d_ref_entry = pws[str(d_ref)]
    lr_star = float(d_ref_entry["wsm_bowl"]["lr_star"] or d_ref_entry["best_wsm_lr"])
    bo_bracket = [round(lr_star / 3.0, 6), round(lr_star * 3.0, 6)]

    return {
        "d_ref": d_ref,
        "c_min_flops": c_min_flops,
        "recommended_wsm_variant": pv,
        "recommended_wsm_curve": vf[pv]["merge_curve"],
        "recommended_wsm_reproject_hyperball": vf[pv]["reproject_hyperball"],
        "d_ref_lr_star": lr_star,
        "bo_muonh_lr_bracket": bo_bracket,
        "ref_large_width_median_slope": ref_slope_median,
        "gate_status_by_width": gate_status_by_width,
    }


def _assert_json_close(
    actual: Any,
    expected: Any,
    *,
    path: str,
    rel_tol: float = 1e-9,
    abs_tol: float = 1e-12,
) -> None:
    """Recursively verify two JSON-decoded structures match within floating-point tolerance."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        if actual is not expected:
            raise AssertionError(f"Reconciliation mismatch at {path}: {actual!r} != {expected!r}")
        return
    if actual is None or expected is None:
        if actual is not expected:
            raise AssertionError(f"Reconciliation mismatch at {path}: {actual!r} != {expected!r}")
        return
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        a_f = float(actual)
        e_f = float(expected)
        if math.isnan(a_f) and math.isnan(e_f):
            return
        if not math.isclose(a_f, e_f, rel_tol=rel_tol, abs_tol=abs_tol):
            raise AssertionError(f"Reconciliation mismatch at {path}: {a_f!r} != {e_f!r}")
        return
    if isinstance(actual, dict) and isinstance(expected, dict):
        if set(actual.keys()) != set(expected.keys()):
            raise AssertionError(
                f"Reconciliation key mismatch at {path}: "
                f"actual={sorted(actual.keys())} != expected={sorted(expected.keys())}"
            )
        for k in sorted(actual.keys()):
            _assert_json_close(
                actual[k], expected[k], path=f"{path}.{k}", rel_tol=rel_tol, abs_tol=abs_tol
            )
        return
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        if len(actual) != len(expected):
            raise AssertionError(
                f"Reconciliation list length mismatch at {path}: {len(actual)} != {len(expected)}"
            )
        for i, (av, ev) in enumerate(zip(actual, expected, strict=True)):
            _assert_json_close(
                av, ev, path=f"{path}[{i}]", rel_tol=rel_tol, abs_tol=abs_tol
            )
        return
    if actual != expected:
        raise AssertionError(f"Reconciliation mismatch at {path}: {actual!r} != {expected!r}")


def build_evidence_and_assets(
    *,
    raw_runs_dir: Path,
    per_window_dir: Path | None,
    evidence_dir: Path,
    assets_dir: Path,
    direct_gate4_dir: Path | None = None,
    direct_gate4_per_window_dir: Path | None = None,
    primary_variant: str | None = None,
    c_min_override: float | None = None,
    d_ref_override: int | None = None,
) -> dict[str, Any]:
    """Generate structured evidence JSON files and all 4 deterministic SVGs."""
    receipts = load_receipts_dir(raw_runs_dir)
    if not receipts:
        raise FileNotFoundError(f"No run receipts found in {raw_runs_dir}")

    analysis = analyze_sweep(
        receipts,
        per_window_dir=per_window_dir,
        direct_gate4_dir=direct_gate4_dir,
        direct_gate4_per_window_dir=direct_gate4_per_window_dir,
        primary_variant=primary_variant,
    )
    recommendations = evaluate_gates_and_recommendations(
        analysis,
        c_min_override=c_min_override,
        d_ref_override=d_ref_override,
    )

    evidence_dir.mkdir(parents=True, exist_ok=True)
    runs_out_dir = evidence_dir / "runs"
    runs_out_dir.mkdir(parents=True, exist_ok=True)

    # Persist concise full-precision per-run receipts (preserving all evals & telemetry summaries).
    for receipt in receipts:
        out_path = runs_out_dir / f"{receipt['run_key']}.json"
        out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    if direct_gate4_dir is not None and direct_gate4_dir.is_dir():
        g4_out_dir = evidence_dir / "gate4_perturbations"
        g4_out_dir.mkdir(parents=True, exist_ok=True)
        for p in sorted(direct_gate4_dir.glob("*.json")):
            (g4_out_dir / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")

    sweep_summary = {
        "primary_variant": analysis["primary_variant"],
        "widths": analysis["widths"],
        "num_runs": analysis["num_runs"],
        "per_width_summary": analysis["per_width_summary"],
    }
    wsm_vs_wsd = {
        "primary_variant": analysis["primary_variant"],
        "variants": {tag: analysis["variant_fidelity"][tag] for tag in VARIANT_KEYS},
    }
    paired_se_and_gates = {
        "primary_variant": analysis["primary_variant"],
        "gate_status_by_width": recommendations["gate_status_by_width"],
        "per_width_cross_lr_paired_se": {
            str(d): analysis["per_width_summary"][str(d)]["cross_lr_paired_se"]
            for d in analysis["widths"]
        },
        "per_width_gate4_snr": {
            str(d): analysis["per_width_summary"][str(d)]["gate4_snr"]
            for d in analysis["widths"]
        },
        "within_run_paired_se": {
            r["run_key"]: r["within_run_paired_se"] for r in analysis["runs"]
        },
    }

    (evidence_dir / "sweep_summary.json").write_text(
        json.dumps(sweep_summary, indent=2) + "\n", encoding="utf-8"
    )
    (evidence_dir / "wsm_vs_wsd_fidelity.json").write_text(
        json.dumps(wsm_vs_wsd, indent=2) + "\n", encoding="utf-8"
    )
    (evidence_dir / "paired_se_and_gates.json").write_text(
        json.dumps(paired_se_and_gates, indent=2) + "\n", encoding="utf-8"
    )
    (evidence_dir / "recommendations.json").write_text(
        json.dumps(recommendations, indent=2) + "\n", encoding="utf-8"
    )

    svg_paths = write_all_figures(analysis, recommendations, assets_dir)
    return {
        "analysis": analysis,
        "recommendations": recommendations,
        "svg_paths": {k: str(v) for k, v in svg_paths.items()},
    }


def verify_reconciliation_and_determinism(
    *,
    evidence_dir: Path,
    assets_dir: Path,
    per_window_dir: Path | None = None,
    direct_gate4_per_window_dir: Path | None = None,
) -> dict[str, Any]:
    """Recompute all derived evidence JSONs from evidence/runs and assert byte-identical SVGs."""
    runs_dir = evidence_dir / "runs"
    receipts = load_receipts_dir(runs_dir)
    rec_disk = json.loads((evidence_dir / "recommendations.json").read_text(encoding="utf-8"))
    summary_disk = json.loads((evidence_dir / "sweep_summary.json").read_text(encoding="utf-8"))
    fidelity_disk = json.loads(
        (evidence_dir / "wsm_vs_wsd_fidelity.json").read_text(encoding="utf-8")
    )
    paired_disk = json.loads(
        (evidence_dir / "paired_se_and_gates.json").read_text(encoding="utf-8")
    )
    g4_dir = evidence_dir / "gate4_perturbations"

    analysis = analyze_sweep(
        receipts,
        per_window_dir=per_window_dir,
        direct_gate4_dir=g4_dir if g4_dir.is_dir() else None,
        direct_gate4_per_window_dir=direct_gate4_per_window_dir,
        primary_variant=str(summary_disk["primary_variant"]),
    )
    # Without local .npz arrays, cross-LR paired SEs cannot be recomputed from JSON alone;
    # carry them over only after verifying cross-file consistency and direct perturbation losses.
    if per_window_dir is None:
        pv = str(summary_disk["primary_variant"])
        for d in analysis["widths"]:
            sd_key = str(d)
            g4_disk = summary_disk["per_width_summary"][sd_key]["gate4_snr"]
            cross_disk = summary_disk["per_width_summary"][sd_key]["cross_lr_paired_se"]
            _assert_json_close(
                g4_disk,
                paired_disk["per_width_gate4_snr"][sd_key],
                path=f"paired_se_and_gates.per_width_gate4_snr.{sd_key}",
            )
            _assert_json_close(
                cross_disk,
                paired_disk["per_width_cross_lr_paired_se"][sd_key],
                path=f"paired_se_and_gates.per_width_cross_lr_paired_se.{sd_key}",
            )
            if g4_dir.is_dir() and g4_disk.get("direct_perturbations"):
                for rk, d_entry in g4_disk["direct_perturbations"].items():
                    rec_path = g4_dir / f"{rk}.json"
                    if not rec_path.is_file():
                        raise FileNotFoundError(
                            f"Missing Gate 4 perturbation receipt referenced in evidence: {rec_path}"
                        )
                    rec_g4 = json.loads(rec_path.read_text(encoding="utf-8"))
                    m_evals = {
                        e["window"]: float(e["report"]["phase1_loss"])
                        for e in (rec_g4.get("phase2_wsm_tail") or {}).get("merged_evals", [])
                    }
                    expected_pert_loss = next(
                        (v for k, v in m_evals.items() if k.endswith(f"_{pv}")), None
                    )
                    if expected_pert_loss is not None:
                        _assert_json_close(
                            float(d_entry["pert_loss"]),
                            expected_pert_loss,
                            path=f"gate4_perturbations.{rk}.pert_loss",
                            rel_tol=1e-4,
                            abs_tol=1e-4,
                        )
            analysis["per_width_summary"][sd_key]["gate4_snr"] = g4_disk
            analysis["per_width_summary"][sd_key]["cross_lr_paired_se"] = cross_disk

    expected_recommendations = evaluate_gates_and_recommendations(analysis)
    expected_sweep_summary = {
        "primary_variant": analysis["primary_variant"],
        "widths": analysis["widths"],
        "num_runs": analysis["num_runs"],
        "per_width_summary": analysis["per_width_summary"],
    }
    expected_wsm_vs_wsd = {
        "primary_variant": analysis["primary_variant"],
        "variants": {tag: analysis["variant_fidelity"][tag] for tag in VARIANT_KEYS},
    }
    expected_paired_se_and_gates = {
        "primary_variant": analysis["primary_variant"],
        "gate_status_by_width": expected_recommendations["gate_status_by_width"],
        "per_width_cross_lr_paired_se": {
            str(d): analysis["per_width_summary"][str(d)]["cross_lr_paired_se"]
            for d in analysis["widths"]
        },
        "per_width_gate4_snr": {
            str(d): analysis["per_width_summary"][str(d)]["gate4_snr"]
            for d in analysis["widths"]
        },
        "within_run_paired_se": {
            r["run_key"]: r["within_run_paired_se"] for r in analysis["runs"]
        },
    }

    _assert_json_close(summary_disk, expected_sweep_summary, path="sweep_summary")
    _assert_json_close(fidelity_disk, expected_wsm_vs_wsd, path="wsm_vs_wsd_fidelity")
    _assert_json_close(
        paired_disk, expected_paired_se_and_gates, path="paired_se_and_gates"
    )
    _assert_json_close(rec_disk, expected_recommendations, path="recommendations")

    expected_svgs = {
        "fig1_compute_scaling_and_slopes.svg": render_fig1_compute_scaling(analysis, rec_disk),
        "fig2_lr_bowls.svg": render_fig2_lr_bowls(analysis),
        "fig3_wsm_vs_wsd_fidelity.svg": render_fig3_wsm_vs_wsd(analysis),
        "fig4_stability_tripwires.svg": render_fig4_stability_tripwires(analysis),
    }

    checked: dict[str, int] = {}
    for fname, rendered in expected_svgs.items():
        path = assets_dir / fname
        if not path.is_file():
            raise FileNotFoundError(f"Missing required SVG figure: {path}")
        on_disk = path.read_text(encoding="utf-8")
        if rendered != on_disk:
            raise AssertionError(f"SVG determinism/reconciliation mismatch for {fname}")
        checked[fname] = len(on_disk.encode("utf-8"))

    return {"all_reconciled": True, "svg_bytes": checked, "num_runs": len(receipts)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build/verify Issue #626 evidence and SVGs")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_b = sub.add_parser("build")
    p_b.add_argument("--raw-runs-dir", type=Path, required=True)
    p_b.add_argument("--per-window-dir", type=Path, default=None)
    p_b.add_argument("--direct-gate4-dir", type=Path, default=None)
    p_b.add_argument("--direct-gate4-per-window-dir", type=Path, default=None)
    p_b.add_argument("--evidence-dir", type=Path, required=True)
    p_b.add_argument("--assets-dir", type=Path, required=True)
    p_b.add_argument("--primary-variant", default=None)
    p_b.add_argument("--c-min-override", type=float, default=None)
    p_b.add_argument("--d-ref-override", type=int, default=None)

    p_v = sub.add_parser("verify")
    p_v.add_argument("--evidence-dir", type=Path, required=True)
    p_v.add_argument("--assets-dir", type=Path, required=True)
    p_v.add_argument("--per-window-dir", type=Path, default=None)
    p_v.add_argument("--direct-gate4-per-window-dir", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "build":
        res = build_evidence_and_assets(
            raw_runs_dir=args.raw_runs_dir,
            per_window_dir=args.per_window_dir,
            direct_gate4_dir=args.direct_gate4_dir,
            direct_gate4_per_window_dir=args.direct_gate4_per_window_dir,
            evidence_dir=args.evidence_dir,
            assets_dir=args.assets_dir,
            primary_variant=args.primary_variant,
            c_min_override=args.c_min_override,
            d_ref_override=args.d_ref_override,
        )
        print(json.dumps(res["recommendations"], indent=2))
    else:
        res = verify_reconciliation_and_determinism(
            evidence_dir=args.evidence_dir,
            assets_dir=args.assets_dir,
            per_window_dir=args.per_window_dir,
            direct_gate4_per_window_dir=args.direct_gate4_per_window_dir,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
