"""Render final publication SVGs directly from overlap_summary.json and manifest.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from og2_decontam.constants import (
    CURVE_IDENTITY_PCTS,
    STRATA,
    STRATUM_DISPLAY_NAMES,
)

SHORT_LABELS: dict[str, str] = {
    "gtdb_v220_imgpr": "GTDB+IMG/PR",
    "metagenomes": "Metagenomes",
    "imgvr_untagged": "IMG/VR",
    "mrna_splice_promoter": "Euk mRNA (st.)",
    "mrna": "Euk mRNA",
    "eukaryotic_genic_windows": "Euk 5 kb",
    "organelle": "Organelles",
    "ncrna": "ncRNA",
    "promoters": "Promoters",
}

STRATUM_COLORS: dict[str, str] = {
    "gtdb_v220_imgpr": "#2c7bb6",
    "metagenomes": "#00a6ca",
    "imgvr_untagged": "#00ccbc",
    "mrna_splice_promoter": "#d7191c",
    "mrna": "#fdae61",
    "eukaryotic_genic_windows": "#e66101",
    "organelle": "#5e3c99",
    "ncrna": "#b2abd2",
    "promoters": "#7b3294",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
            "svg.hashsalt": "og2-decontam-issue-618",
        }
    )


def _save_deterministic_svg(fig: plt.Figure, out_path: Path) -> None:
    """Save a byte-deterministic SVG without trailing whitespace."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg", metadata={"Date": None})
    plt.close(fig)
    cleaned = "\n".join(line.rstrip() for line in out_path.read_text().splitlines()) + "\n"
    out_path.write_text(cleaned)


def render_fig1_overlap_landscape(summary: dict, out_path: Path) -> None:
    """Panel A: 9x9 matrix (>=90% id, qcov >=50%). Panel B: exact covered-bp curve 70-99%."""
    sampled = summary["sampled_5b"]
    mat_dict = sampled["cross_stratum_matrix_qcov50"]["0.90"]
    n = len(STRATA)
    mat = np.zeros((n, n), dtype=float)
    for r_i, val_s in enumerate(STRATA):
        row = mat_dict.get(val_s, {})
        for c_i, tr_s in enumerate(STRATA):
            mat[r_i, c_i] = float(row.get(tr_s, 0.0))

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.2, 5.6), gridspec_kw={"width_ratios": [1.08, 1.0]})

    im = ax_a.imshow(mat, cmap="YlOrRd", vmin=0, vmax=max(50.0, float(mat.max())))
    labels = [SHORT_LABELS[s] for s in STRATA]
    ax_a.set_xticks(range(n))
    ax_a.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    ax_a.set_yticks(range(n))
    ax_a.set_yticklabels(labels, fontsize=8)
    ax_a.set_xlabel("Best-matching training source (100% of phase1-300b-v1)")
    ax_a.set_ylabel("Validation source (sampled-5b-v1)")
    ax_a.set_title("A. Cross-source overlap (≥90% id, qcov ≥50%)")

    vmax = float(im.get_clim()[1])
    for r_i in range(n):
        for c_i in range(n):
            v = mat[r_i, c_i]
            if v >= 0.5:
                txt_color = "white" if v > 0.55 * vmax else "#1f1f1f"
                ax_a.text(c_i, r_i, f"{v:.1f}", ha="center", va="center", fontsize=6.8, color=txt_color)

    cbar = fig.colorbar(im, ax=ax_a, fraction=0.042, pad=0.03)
    cbar.set_label("% of 1 kb query tiles", fontsize=8.5)

    # Panel B: exact covered-bp fraction from 70% to 99% identity
    xs = np.array(CURVE_IDENTITY_PCTS, dtype=int)
    for s in STRATA:
        curve = sampled["by_stratum"][s]["bp_covered_pct"]
        ys = np.array([float(curve[str(x)]) for x in xs], dtype=float)
        ax_b.plot(xs, ys, label=STRATUM_DISPLAY_NAMES[s], color=STRATUM_COLORS[s], linewidth=1.7)

    agg_curve = sampled["aggregate_bp_covered_pct"]
    agg_ys = np.array([float(agg_curve[str(x)]) for x in xs], dtype=float)
    ax_b.plot(
        xs,
        agg_ys,
        label="Phase-1 weighted",
        color="#111111",
        linewidth=2.5,
        linestyle="--",
    )
    ax_b.axvline(90, color="#333333", linestyle=":", linewidth=1.3)
    ax_b.axvspan(70, 90, color="#e8f1fa", alpha=0.35, zorder=0)
    ax_b.axvspan(90, 99, color="#fde8e8", alpha=0.35, zorder=0)
    ax_b.text(80, 105.5, "homologous\n(tagged)", ha="center", va="top", fontsize=7.5, color="#2c5282")
    ax_b.text(94.5, 105.5, "near-dup\n(90% rule)", ha="center", va="top", fontsize=7.5, color="#9b2c2c")
    ax_b.set_xlim(70, 99)
    ax_b.set_ylim(0, 108)
    ax_b.set_xlabel("Alignment identity threshold (%)")
    ax_b.set_ylabel("Validation bases covered by training (%)")
    ax_b.set_title("B. Base-level training coverage (70–99% identity)")
    ax_b.grid(axis="y", color="#e0e0e0", linewidth=0.6)
    ax_b.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=7.8)

    fig.suptitle(
        "OpenGenome2 Phase 1 Overlap Landscape vs. 100% of 300B Training",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save_deterministic_svg(fig, out_path)


def render_fig2_thresholds_and_yield(summary: dict, out_path: Path) -> None:
    """Panel A: exact survival rate across Strict / Middle / Permissive. Panel B: clean yield."""
    sampled = summary["sampled_5b"]
    by_s = sampled["by_stratum"]
    y = np.arange(len(STRATA))

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.0, 5.5), gridspec_kw={"width_ratios": [1.0, 1.15]})

    strict_vals = [100.0 * by_s[s]["rules"]["strict"]["survival_rate"] for s in STRATA]
    middle_vals = [100.0 * by_s[s]["rules"]["middle"]["survival_rate"] for s in STRATA]
    perm_vals = [100.0 * by_s[s]["rules"]["permissive"]["survival_rate"] for s in STRATA]

    h = 0.26
    ax_a.barh(y - h, strict_vals, height=h, label="Strict (≥80% id, ≥10% bp)", color="#9ebcda")
    ax_a.barh(y, middle_vals, height=h, label="Selected — Middle (≥90% id, ≥10% bp or ≥250 bp)", color="#2c7fb8")
    ax_a.barh(y + h, perm_vals, height=h, label="Permissive (≥95% id, ≥25% bp)", color="#7fcdbb")
    for idx, mv in enumerate(middle_vals):
        ax_a.text(min(99.5, mv + 1.0), idx, f"{mv:.1f}%", va="center", ha="left", fontsize=7.5, color="#111111")

    ax_a.set_yticks(y)
    ax_a.set_yticklabels([STRATUM_DISPLAY_NAMES[s] for s in STRATA], fontsize=8.5)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 108)
    ax_a.set_xlabel("Candidate window survival rate (%)")
    ax_a.set_title("A. Measured survival across candidate rules")
    ax_a.grid(axis="x", color="#e0e0e0", linewidth=0.6)
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.5)

    # Panel B: stacked novel vs homologous clean windows + tokens & paired SE
    novel_counts = np.array([by_s[s]["exported_novel_windows"] for s in STRATA], dtype=int)
    homol_counts = np.array([by_s[s]["exported_homologous_windows"] for s in STRATA], dtype=int)
    totals = novel_counts + homol_counts
    max_tot = max(5500, int(totals.max()) + 1200)

    ax_b.barh(y, novel_counts, color="#2b8cbe", label="Novel (<70% id)")
    ax_b.barh(y, homol_counts, left=novel_counts, color="#fdae6b", label="Homologous (≥70% id)")
    for idx, s in enumerate(STRATA):
        tok_m = by_s[s]["exported_bp"] / 1e6
        se = by_s[s]["est_paired_diff_se_nats"]
        se_txt = f"±{se:.4f}" if se is not None else "n/a"
        ax_b.text(
            totals[idx] + max_tot * 0.015,
            idx,
            f"{totals[idx]:,}  ({tok_m:.1f}M bp, SE {se_txt})",
            va="center",
            ha="left",
            fontsize=7.3,
            color="#222222",
        )

    ax_b.axvline(5000, color="#666666", linestyle=":", linewidth=1.1)
    ax_b.set_yticks(y)
    ax_b.set_yticklabels(["" for _ in STRATA])
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, max_tot * 1.32)
    ax_b.set_xlabel("Exported clean eval windows (capped at 5,000 per non-exhausted source)")
    ax_b.set_title("B. Decontaminated validation yield & precision")
    ax_b.grid(axis="x", color="#e0e0e0", linewidth=0.6)
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.8)

    tot_w = sampled["totals"]["exported_windows"]
    tot_bp_m = sampled["totals"]["exported_bp"] / 1e6
    fig.suptitle(
        f"Decontamination Thresholds & Clean Yield ({tot_w:,} windows, {tot_bp_m:.1f}M bp)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save_deterministic_svg(fig, out_path)


def render_fig3_official_valid_overlap(summary: dict, out_path: Path) -> None:
    """Compare published official valid vs 5B sampled holdout at >=90% and >=70% id."""
    sampled = summary["sampled_5b"]
    official = summary["official_valid"]
    labels = [STRATUM_DISPLAY_NAMES[s] for s in STRATA] + ["Phase-1 weighted"]
    x = np.arange(len(labels))
    width = 0.36

    off_90 = [official["by_stratum"][s]["bp_covered_pct"]["90"] for s in STRATA] + [
        official["aggregate_bp_covered_pct"]["90"]
    ]
    sam_90 = [sampled["by_stratum"][s]["bp_covered_pct"]["90"] for s in STRATA] + [
        sampled["aggregate_bp_covered_pct"]["90"]
    ]
    off_70 = [official["by_stratum"][s]["bp_covered_pct"]["70"] for s in STRATA] + [
        official["aggregate_bp_covered_pct"]["70"]
    ]
    sam_70 = [sampled["by_stratum"][s]["bp_covered_pct"]["70"] for s in STRATA] + [
        sampled["aggregate_bp_covered_pct"]["70"]
    ]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.2, 5.2), sharey=False)

    ax_a.bar(x - width / 2, off_90, width=width, color="#d95f02", label="Official valid (unmodified)")
    ax_a.bar(x + width / 2, sam_90, width=width, color="#1b9e77", label="Sampled 5B holdout")
    ax_a.axvline(len(STRATA) - 0.5, color="#888888", linestyle=":", linewidth=1.0)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax_a.set_ylabel("Validation bases covered (%)")
    ax_a.set_title("A. Near-duplicate overlap (≥90% identity)")
    ax_a.set_ylim(0, 105)
    ax_a.grid(axis="y", color="#e0e0e0", linewidth=0.6)
    ax_a.legend(frameon=False, fontsize=8)

    ax_b.bar(x - width / 2, off_70, width=width, color="#d95f02", label="Official valid (unmodified)")
    ax_b.bar(x + width / 2, sam_70, width=width, color="#1b9e77", label="Sampled 5B holdout")
    ax_b.axvline(len(STRATA) - 0.5, color="#888888", linestyle=":", linewidth=1.0)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax_b.set_ylabel("Validation bases covered (%)")
    ax_b.set_title("B. Total detectable overlap (≥70% identity)")
    ax_b.set_ylim(0, 105)
    ax_b.grid(axis="y", color="#e0e0e0", linewidth=0.6)

    fig.suptitle(
        "Published OpenGenome2 Official Valid vs. 5B Holdout (100% of 300B Training)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save_deterministic_svg(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render final OG2 decontamination SVGs")
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    _configure_style()
    summary = json.loads(args.summary.read_text())
    render_fig1_overlap_landscape(summary, args.out_dir / "fig1_overlap_landscape.svg")
    render_fig2_thresholds_and_yield(summary, args.out_dir / "fig2_thresholds_and_yield.svg")
    render_fig3_official_valid_overlap(summary, args.out_dir / "fig3_official_valid_overlap.svg")


if __name__ == "__main__":
    main()
