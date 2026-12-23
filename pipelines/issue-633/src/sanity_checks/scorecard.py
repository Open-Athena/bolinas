"""Receipt I/O, pure evaluation helpers, and Markdown scorecard rendering."""

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

from sanity_checks.config import (
    FROZEN_ROUTER_GAIN_MIN,
    KMER_BEAT_MARGIN_MIN,
    CheckReceipt,
)


def write_receipt(receipt: CheckReceipt, output_dir: Path, filename: str | None = None) -> Path:
    """Write a single CheckReceipt JSON file atomically."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fname = filename or f"check_{receipt.check_id.replace('.', '_')}.json"
    out_path = output_dir / fname
    tmp_path = out_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(asdict(receipt), indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp_path.replace(out_path)
    return out_path


def write_json(data: dict[str, Any], path: Path) -> Path:
    """Write a JSON dictionary atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp_path.replace(path)
    return path


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file as a dict."""
    return dict(json.loads(path.read_text(encoding="utf-8")))


def compute_check_3_2_receipt(
    muonh_val: dict[str, Any],
    frozen_val: dict[str, Any],
) -> CheckReceipt:
    """Evaluate Check 3.2 (frozen-router control) from completed val dicts."""
    ce_learned = float(muonh_val["phase1_loss"])
    ce_frozen = float(frozen_val["phase1_loss"])
    delta = ce_learned - ce_frozen
    passed = (
        math.isfinite(ce_learned)
        and math.isfinite(ce_frozen)
        and delta <= -FROZEN_ROUTER_GAIN_MIN
    )
    return CheckReceipt(
        check_id="3.2",
        title="Frozen-router control",
        passed=passed,
        summary=f"CE_learned={ce_learned:.6f}, CE_frozen={ce_frozen:.6f}, delta={delta:+.6f}",
        thresholds={"max_delta_learned_minus_frozen": -FROZEN_ROUTER_GAIN_MIN},
        metrics={
            "ce_learned_10_1": ce_learned,
            "ce_frozen_10_1": ce_frozen,
            "ce_learned_1_1": float(muonh_val["phase1_loss_unweighted"]),
            "ce_frozen_1_1": float(frozen_val["phase1_loss_unweighted"]),
            "delta_10_1": delta,
            "delta_1_1": float(muonh_val["phase1_loss_unweighted"])
            - float(frozen_val["phase1_loss_unweighted"]),
            "per_stratum_delta_10_1": {
                s: float(muonh_val["per_stratum_loss"][s])
                - float(frozen_val["per_stratum_loss"][s])
                for s in sorted(muonh_val["per_stratum_loss"])
            },
        },
    )


def compute_check_4_1_receipt(
    model_eval: dict[str, Any],
    kmer_baselines: dict[str, dict[str, float]],
) -> CheckReceipt:
    """Evaluate Check 4.1 (dumb Markov baselines vs. short real-DNA run)."""
    model_all_10_1 = float(model_eval["all_10_1"])
    model_mask_10_1 = float(model_eval["mask_only_10_1"])
    best_all_name, best_all_ce = min(
        ((name, float(vals["all_10_1"])) for name, vals in kmer_baselines.items()),
        key=lambda item: item[1],
    )
    best_mask_name, best_mask_ce = min(
        ((name, float(vals["mask_only_10_1"])) for name, vals in kmer_baselines.items()),
        key=lambda item: item[1],
    )
    margin_all = best_all_ce - model_all_10_1
    margin_mask = best_mask_ce - model_mask_10_1
    passed = (
        math.isfinite(model_all_10_1)
        and math.isfinite(model_mask_10_1)
        and margin_all >= KMER_BEAT_MARGIN_MIN
        and margin_mask >= KMER_BEAT_MARGIN_MIN
    )
    return CheckReceipt(
        check_id="4.1",
        title="Dumb Markov baselines vs. short run",
        passed=passed,
        summary=(
            f"all_10_1: model={model_all_10_1:.4f} vs best {best_all_name}={best_all_ce:.4f} "
            f"(gain={margin_all:+.4f}); mask_10_1: model={model_mask_10_1:.4f} vs "
            f"best {best_mask_name}={best_mask_ce:.4f} (gain={margin_mask:+.4f})"
        ),
        thresholds={"min_gain_nats": KMER_BEAT_MARGIN_MIN},
        metrics={
            "model_eval": model_eval,
            "kmer_baselines": kmer_baselines,
            "best_all_name": best_all_name,
            "best_all_ce_10_1": best_all_ce,
            "best_mask_name": best_mask_name,
            "best_mask_ce_10_1": best_mask_ce,
            "gain_all_10_1": margin_all,
            "gain_mask_10_1": margin_mask,
        },
    )


def build_scorecard_summary(evidence_dir: Path) -> dict[str, Any]:
    """Load all check_*.json receipts from evidence_dir into a unified scorecard."""
    checks: dict[str, dict[str, Any]] = {}
    for path in sorted(evidence_dir.glob("check_*.json")):
        payload = load_json(path)
        checks[str(payload["check_id"])] = payload
    ordered_ids = [
        "1.1",
        "1.2",
        "1.3",
        "1.4",
        "1.5",
        "2.1",
        "2.2",
        "2.3",
        "3.1",
        "3.2",
        "4.1",
        "4.2",
        "4.3",
        "4.4",
    ]
    missing = [cid for cid in ordered_ids if cid not in checks]
    passed = [cid for cid in ordered_ids if cid in checks and bool(checks[cid]["passed"])]
    failed = [cid for cid in ordered_ids if cid in checks and not bool(checks[cid]["passed"])]
    return {
        "total_expected": len(ordered_ids),
        "total_present": len(checks),
        "passed_count": len(passed),
        "failed_count": len(failed),
        "missing_ids": missing,
        "passed_ids": passed,
        "failed_ids": failed,
        "all_passed": len(missing) == 0 and len(failed) == 0,
        "checks": {cid: checks[cid] for cid in ordered_ids if cid in checks},
    }


def render_scorecard_markdown(scorecard: dict[str, Any]) -> str:
    """Render a concise Markdown scorecard table from a scorecard summary dict."""
    lines = [
        "| # | Check | Status | Summary |",
        "| --- | --- | --- | --- |",
    ]
    for cid, payload in scorecard["checks"].items():
        status = "PASS" if payload["passed"] else "FAIL"
        title = str(payload["title"])
        summary = str(payload["summary"]).replace("|", "/")
        lines.append(f"| {cid} | {title} | {status} | {summary} |")
    return "\n".join(lines) + "\n"
