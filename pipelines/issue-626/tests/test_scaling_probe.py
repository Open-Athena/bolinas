"""Behavioral and numerical-oracle tests for the Issue #626 scaling probe harness."""

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import torch
from marin_dna.backends.engine import BiMamba2MoeRuntime
from marin_dna.backends.ops import ReferenceBlockOps
from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
from marin_dna.training.lr_schedule import DecayCurve, LrScheduleKind, lr_schedule_multiplier
from marin_dna.training.validation import (
    DecontamValidationDataset,
    evaluate_decontaminated_mlm,
    mask_validation_window,
)

from scaling_probe.analysis import (
    analyze_sweep,
    compute_empirical_local_slopes,
    fit_lr_bowl,
    pearson_r,
    spearman_rho,
)
from scaling_probe.build_artifacts import (
    build_evidence_and_assets,
    verify_reconciliation_and_determinism,
)
from scaling_probe.per_window_eval import (
    PerWindowEvalStats,
    compute_stratified_paired_se,
    evaluate_per_window_mlm,
)
from scaling_probe.runner import (
    persist_phase_artifacts,
    restore_phase1_artifacts,
    summarize_metrics_jsonl,
)
from scaling_probe.spec_grid import (
    ALL_WSM_VARIANTS,
    PINNED_ADAM_TO_MUONH_RATIO,
    PINNED_BETA1,
    PINNED_EPSILON,
    PINNED_TOKENS_PER_STEP,
    build_default_sweep_grid,
    build_probe_run_spec,
)
from scaling_probe.submit import build_iris_submit_argv


def test_default_sweep_grid_matches_pinned_spec_contract() -> None:
    runs = build_default_sweep_grid()
    assert len(runs) == 15

    expected_layers = {256: 3, 384: 4, 512: 6, 640: 7, 768: 8}
    expected_flops_bounds = {
        256: (1.5e17, 1.7e17),
        384: (4.2e17, 4.5e17),
        512: (8.5e17, 9.0e17),
        640: (2.0e18, 2.2e18),
        768: (4.0e18, 4.2e18),
    }

    seen_widths: set[int] = set()
    for run in runs:
        wp = run.width_plan
        d = wp.hidden_size
        seen_widths.add(d)
        assert wp.model_spec.num_hidden_layers == expected_layers[d]
        assert wp.model_spec.moe_intermediate_size == d // 2
        assert wp.model_spec.shared_expert_intermediate_size == d
        assert wp.model_spec.num_experts == 256
        assert wp.model_spec.num_experts_per_token == 4
        assert wp.model_spec.routing_renorm_sum == pytest.approx(2.5)
        assert wp.model_spec.initializer_range == pytest.approx(0.5 / math.sqrt(d))
        assert wp.model_spec.conv_initializer_range == pytest.approx(0.02)

        lo, hi = expected_flops_bounds[d]
        assert lo <= wp.total_flops <= hi
        assert wp.total_tokens == wp.total_steps * PINNED_TOKENS_PER_STEP

        # Optimizer invariants
        assert run.optimizer.beta1 == pytest.approx(PINNED_BETA1)
        assert run.optimizer.beta2 == pytest.approx(0.999**2)
        assert run.optimizer.epsilon == pytest.approx(PINNED_EPSILON)
        assert run.optimizer.momentum == pytest.approx(0.95)
        assert run.optimizer.max_grad_norm == pytest.approx(1.0)
        assert run.adam_lr == pytest.approx(PINNED_ADAM_TO_MUONH_RATIO * run.muonh_lr)

        # WSM + WSD schedule alignment around 0.8T branch point
        assert run.wsm_schedule.kind is LrScheduleKind.WSM
        assert run.wsd_schedule.kind is LrScheduleKind.WSD
        assert run.wsd_schedule.decay_curve is DecayCurve.ONE_MINUS_SQRT
        assert run.wsd_schedule.min_lr_ratio == pytest.approx(0.05)
        assert run.wsd_schedule.decay_steps == wp.total_steps - wp.branch_step
        assert lr_schedule_multiplier(
            wp.branch_step - 1, total_steps=wp.total_steps, config=run.wsd_schedule
        ) == pytest.approx(1.0)
        assert lr_schedule_multiplier(
            wp.total_steps - 1, total_steps=wp.total_steps, config=run.wsd_schedule
        ) == pytest.approx(0.05)

        # Phase 1 ends strictly before 0.8T; Phase 2 m5 windows start strictly after 0.8T.
        assert len(wp.milestones) == 5
        assert wp.milestones[3].step < wp.branch_step
        assert wp.milestones[4].step == wp.total_steps
        for w in run.phase1_merge_windows:
            assert w.resolve_target_step(wp.total_steps) < wp.branch_step
        assert len(run.phase2_merge_windows) == len(ALL_WSM_VARIANTS)
        for w in run.phase2_merge_windows:
            snaps = w.snapshot_steps(wp.total_steps)
            assert snaps[0] > wp.branch_step
            assert snaps[-1] == wp.total_steps

    assert seen_widths == {256, 384, 512, 640, 768}


def test_paired_se_matches_textbook_equal_weight_and_stratified_ratio_oracles() -> None:
    # 1. Equal-weight single-stratum oracle: exact textbook paired SE std(d, ddof=1) / sqrt(n).
    rng = np.random.default_rng(123)
    n = 250
    w = np.full(n, 42.0, dtype=np.float64)
    d_mean = rng.normal(loc=0.015, scale=0.08, size=n)
    lb = rng.uniform(40.0, 80.0, size=n)
    la = lb + d_mean * w

    stats_a = PerWindowEvalStats(
        window_ids=np.arange(n, dtype=np.int64),
        stratum_indices=np.zeros(n, dtype=np.int16),
        strata=("only_stratum",),
        weighted_loss_sum=la,
        weight_sum=w,
        unweighted_loss_sum=la,
        masked_count=w,
        repeat_weight=0.1,
    )
    stats_b = PerWindowEvalStats(
        window_ids=np.arange(n, dtype=np.int64),
        stratum_indices=np.zeros(n, dtype=np.int16),
        strata=("only_stratum",),
        weighted_loss_sum=lb,
        weight_sum=w,
        unweighted_loss_sum=lb,
        masked_count=w,
        repeat_weight=0.1,
    )
    comp = compute_stratified_paired_se(stats_a, stats_b)
    expected_delta = float(np.mean(d_mean))
    expected_se = float(np.std(d_mean, ddof=1) / math.sqrt(n))
    assert comp.delta == pytest.approx(expected_delta, rel=1e-11, abs=1e-12)
    assert comp.se == pytest.approx(expected_se, rel=1e-11, abs=1e-12)

    # 2. Variable-weight 2-stratum oracle with explicit stratum shares.
    s_idx = np.array([0, 0, 0, 1, 1, 1, 1], dtype=np.int16)
    w2 = np.array([10.0, 20.0, 30.0, 5.0, 15.0, 25.0, 35.0], dtype=np.float64)
    lb2 = np.array([12.0, 22.0, 31.0, 8.0, 19.0, 29.0, 40.0], dtype=np.float64)
    la2 = lb2 + np.array([0.5, 1.4, 1.8, -0.2, -0.3, -1.0, -1.2], dtype=np.float64)
    sa2 = PerWindowEvalStats(
        window_ids=np.arange(len(w2), dtype=np.int64),
        stratum_indices=s_idx,
        strata=("s0", "s1"),
        weighted_loss_sum=la2,
        weight_sum=w2,
        unweighted_loss_sum=la2,
        masked_count=w2,
        repeat_weight=0.1,
    )
    sb2 = PerWindowEvalStats(
        window_ids=np.arange(len(w2), dtype=np.int64),
        stratum_indices=s_idx,
        strata=("s0", "s1"),
        weighted_loss_sum=lb2,
        weight_sum=w2,
        unweighted_loss_sum=lb2,
        masked_count=w2,
        repeat_weight=0.1,
    )
    shares = {"s0": 0.7, "s1": 0.3}
    comp2 = compute_stratified_paired_se(sa2, sb2, stratum_token_shares=shares)

    dl = la2 - lb2
    d0 = dl[:3].sum() / w2[:3].sum()
    v0 = (3.0 / 2.0) * float(np.sum((dl[:3] - d0 * w2[:3]) ** 2)) / (w2[:3].sum() ** 2)
    d1 = dl[3:].sum() / w2[3:].sum()
    v1 = (4.0 / 3.0) * float(np.sum((dl[3:] - d1 * w2[3:]) ** 2)) / (w2[3:].sum() ** 2)
    assert comp2.delta == pytest.approx(0.7 * d0 + 0.3 * d1, rel=1e-12)
    assert comp2.se == pytest.approx(math.sqrt(0.49 * v0 + 0.09 * v1), rel=1e-12)


def test_per_window_evaluator_matches_canonical_evaluator_and_npz_roundtrip(
    tmp_path: Path,
) -> None:
    torch.manual_seed(7)
    spec = BiMamba2MoeSpec(
        hidden_size=64,
        num_hidden_layers=1,
        num_heads=2,
        head_dim=64,
        expand=2,
        d_state=16,
        ngroups=1,
        d_conv=4,
        chunk_size=16,
        num_experts=4,
        num_experts_per_token=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    model = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
    runtime = BiMamba2MoeRuntime(model, block_ops=ReferenceBlockOps())

    seqs = [
        (10, "eukaryotic_genic_windows", "novel", "ACGTacgtACGTacgt" * 6),
        (11, "eukaryotic_genic_windows", "homologous", "TTTTaaaaCCCCgggg" * 5),
        (20, "metagenomes", "novel", "ACGTACGTACGTACGT" * 6),
        (21, "metagenomes", "homologous", "GCTAGCTAGCTAGCTA" * 4),
    ]
    windows = tuple(
        mask_validation_window(
            window_id=wid,
            stratum=st,
            homology_tier=tier,
            text=txt,
            eval_seed=2026,
            mask_prob=0.15,
        )
        for wid, st, tier, txt in seqs
    )
    dataset = DecontamValidationDataset(
        windows=windows,
        strata=("eukaryotic_genic_windows", "metagenomes"),
        eval_seed=2026,
        mask_prob=0.15,
    )

    ref_report = evaluate_decontaminated_mlm(
        runtime, dataset, repeat_weight=0.1, batch_size=2, bf16=False
    )
    pw_report, pw_stats = evaluate_per_window_mlm(
        runtime, dataset, repeat_weight=0.1, batch_size=2, bf16=False
    )

    assert pw_report.phase1_loss == pytest.approx(ref_report.phase1_loss, abs=1e-6)
    assert pw_report.phase1_loss_unweighted == pytest.approx(
        ref_report.phase1_loss_unweighted, abs=1e-6
    )
    assert pw_report.per_stratum_loss == pytest.approx(ref_report.per_stratum_loss, abs=1e-6)
    assert pw_report.tier_loss == pytest.approx(ref_report.tier_loss, abs=1e-6)
    assert pw_report.num_windows == 4

    npz_file = tmp_path / "stats.npz"
    pw_stats.save_npz(npz_file)
    reloaded = PerWindowEvalStats.load_npz(npz_file)
    self_comp = compute_stratified_paired_se(pw_stats, reloaded)
    assert abs(self_comp.delta) < 1e-6
    assert self_comp.se < 1e-6
    exact_self = compute_stratified_paired_se(pw_stats, pw_stats)
    assert exact_self.delta == 0.0
    assert exact_self.se == 0.0
    assert exact_self.z_score == 0.0


def test_summarize_metrics_jsonl_extracts_exact_summary_and_trajectory(tmp_path: Path) -> None:
    path = tmp_path / "metrics.jsonl"
    rows = [
        {
            "step": s,
            "train/loss": 2.0 - 0.1 * s,
            "logits/logsumexp_sq": 1.0 + 0.05 * s,
            "throughput/total_tokens": (s + 1) * 262144,
            "throughput/total_flops": float((s + 1) * 1e12),
            "optim/lr": 0.01,
        }
        for s in range(20)
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out = summarize_metrics_jsonl(path, trajectory_points=5)
    assert out["num_rows"] == 20
    assert out["summary"]["train/loss"]["initial"] == pytest.approx(2.0)
    assert out["summary"]["train/loss"]["final"] == pytest.approx(0.1)
    assert out["summary"]["train/loss"]["last_10pct_mean"] == pytest.approx(0.15)
    assert len(out["trajectory"]) == 5
    assert out["trajectory"][0]["step"] == 0
    assert out["trajectory"][-1]["step"] == 19


def test_iris_submit_argv_enforces_openbao_and_batch_user_contract() -> None:
    run_spec = build_probe_run_spec(256, 1.0, total_steps_override=50, num_milestones=3)
    argv = build_iris_submit_argv(
        job_name=f"issue626-{run_spec.run_key}",
        target_cluster="cw-us-east-02a",
        nproc_per_node=2,
        runner_args=["--mode", "paired", "--hidden-size", "256", "--enable-wandb"],
        git_sha="abc123",
        lock_sha256="deadbeef",
        source_sha256="cafebabe",
    )
    assert "--user" in argv and argv[argv.index("--user") + 1] == "eczech"
    assert "--priority" in argv and argv[argv.index("--priority") + 1] == "batch"
    assert "--secret-behavior" in argv and argv[argv.index("--secret-behavior") + 1] == "isolate"
    assert "--secret-ref" in argv and argv[argv.index("--secret-ref") + 1] == "secret/tasks/users/me/wandb"
    assert "--egress-allow" in argv
    assert "api.forge.coreweave.com" in argv
    assert "--gpu" in argv and argv[argv.index("--gpu") + 1] == "H100x2"
    joined = " ".join(argv)
    assert "IRIS_ENABLE_INSECURE_SECRET" not in joined
    assert "WANDB_API_KEY=" not in joined


def test_analysis_correlations_slopes_and_lr_bowl_oracles() -> None:
    x = np.array([1.0, 2.0, 2.0, 4.0, 5.0])
    y = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    assert pearson_r(x, y) == pytest.approx(0.9622504486493763, rel=1e-10)
    # Exact tie-adjusted Spearman rho for mid-ranks [1, 2.5, 2.5, 4, 5] vs [1, 2, 3, 4, 5].
    rx = np.array([1.0, 2.5, 2.5, 4.0, 5.0])
    ry = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert spearman_rho(x, y) == pytest.approx(pearson_r(rx, ry), rel=1e-12)

    # Exact power-law L(C) = 2.0 * C^(-0.05) -> local slope must equal -0.05 everywhere.
    cs = [3e16, 1e17, 3e17, 1e18]
    ls = [2.0 * (c**-0.05) for c in cs]
    slopes = compute_empirical_local_slopes(512, cs, ls)
    assert len(slopes) == 3
    for pt in slopes:
        assert pt.d_log_l_d_log_c == pytest.approx(-0.05, rel=1e-12)

    # Interior quadratic bowl: L(x) = 0.04 * (log(lr) - log(0.01))^2 + 1.15.
    a_true = 0.04
    lr_star_true = 0.01
    l_star_true = 1.15
    grid = [0.003, 0.01, 0.03]
    pairs = [(lr, l_star_true + a_true * (math.log(lr / lr_star_true) ** 2)) for lr in grid]
    bowl = fit_lr_bowl(512, "wsm_1sqrt_noreproj", pairs)
    assert bowl.is_interior
    assert bowl.boundary_side is None
    assert bowl.a_curvature == pytest.approx(a_true, rel=1e-10)
    assert bowl.lr_star == pytest.approx(lr_star_true, rel=1e-10)
    assert bowl.loss_star == pytest.approx(l_star_true, rel=1e-10)
    assert bowl.delta_loss_plus_30pct == pytest.approx(a_true * (math.log(1.3) ** 2), rel=1e-10)
    assert bowl.delta_loss_minus_30pct == pytest.approx(a_true * (math.log(0.7) ** 2), rel=1e-10)

    # Boundary detection when minimum lands on high end.
    boundary_bowl = fit_lr_bowl(512, "wsm", [(0.003, 1.30), (0.01, 1.20), (0.03, 1.15)])
    assert not boundary_bowl.is_interior
    assert boundary_bowl.boundary_side == "high"


def test_build_artifacts_and_svg_determinism_reconciliation(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_runs"
    pw_dir = tmp_path / "per_window"
    raw_dir.mkdir()
    pw_dir.mkdir()

    def _make_report(loss: float) -> dict[str, object]:
        return {
            "phase1_loss": loss,
            "phase1_loss_unweighted": loss - 0.01,
            "macro_loss": loss + 0.02,
            "macro_loss_unweighted": loss + 0.01,
            "per_stratum_loss": {"metagenomes": loss},
            "per_stratum_loss_unweighted": {"metagenomes": loss - 0.01},
            "tier_loss": {"novel": loss + 0.03, "homologous": loss - 0.01},
            "tier_loss_unweighted": {"novel": loss + 0.02, "homologous": loss - 0.02},
            "num_windows": 100,
            "num_masked_tokens": 12000,
            "duration": 10.0,
            "repeat_weight": 0.1,
        }

    rng = np.random.default_rng(77)
    n_win = 100
    w_vec = np.full(n_win, 50.0, dtype=np.float64)
    base_noise = rng.normal(0.0, 0.002, size=n_win)

    for d, layers, base_c, base_l in ((256, 3, 1.6e17, 1.30), (512, 6, 8.7e17, 1.15), (768, 8, 4.1e18, 1.05)):
        for mult, lr_pen in ((0.3, 0.04), (1.0, 0.0), (3.0, 0.05)):
            run_key = f"d{d}_lr{str(mult).replace('.', 'p')}x"
            lr = 0.01 * mult
            final_wsd_l = base_l + lr_pen
            m_steps = [2000, 4000, 6000, 8000, 10000]
            milestones = [
                {"index": i + 1, "step": s, "tokens": s * 262144, "flops": base_c * (s / 10000.0)}
                for i, s in enumerate(m_steps)
            ]
            p1_evals = []
            for m in milestones[:-1]:
                ml = final_wsd_l + 0.08 * math.log(10000.0 / float(m["step"]))
                p1_evals.append({"window": f"m{m['index']}_live", "step": m["step"], "report": _make_report(ml + 0.02)})
                p1_evals.append({"window": f"m{m['index']}_mean_noreproj", "step": m["step"], "report": _make_report(ml + 0.005)})
                p1_evals.append({"window": f"m{m['index']}_1sqrt_noreproj", "step": m["step"], "report": _make_report(ml + 0.002)})
            p2_evals = [
                {"window": "m5_mean_noreproj", "step": 10000, "report": _make_report(final_wsd_l + 0.006)},
                {"window": "m5_mean_reproj", "step": 10000, "report": _make_report(final_wsd_l + 0.005)},
                {"window": "m5_1sqrt_noreproj", "step": 10000, "report": _make_report(final_wsd_l + 0.002)},
                {"window": "m5_1sqrt_reproj", "step": 10000, "report": _make_report(final_wsd_l + 0.001)},
            ]
            receipt = {
                "run_key": run_key,
                "wall_seconds": 120.0,
                "model": {
                    "hidden_size": d,
                    "num_hidden_layers": layers,
                    "active_params": d * 10000,
                    "total_params": d * 100000,
                },
                "schedule": {
                    "total_tokens": 10000 * 262144,
                    "total_flops": base_c,
                    "prior_muonh_lr": 0.01,
                    "lr_multiplier": mult,
                    "muonh_lr": lr,
                    "milestones": milestones,
                },
                "phase1_wsm": {"merged_evals": p1_evals, "live_evals": []},
                "phase2_wsm_tail": {
                    "merged_evals": p2_evals,
                    "live_evals": [{"step": 10000, "report": _make_report(final_wsd_l + 0.025)}],
                    "wandb_url": f"https://example.invalid/{run_key}-wsm",
                },
                "phase3_wsd_tail": {
                    "merged_evals": [],
                    "live_evals": [{"step": 10000, "report": _make_report(final_wsd_l)}],
                    "wandb_url": f"https://example.invalid/{run_key}-wsd",
                },
                "within_run_paired_se": {},
                "wsm_telemetry": {
                    "summary": {
                        "logits/logsumexp_sq": {"last_10pct_mean": 4.2, "mean": 4.5, "max": 6.0},
                        "logits/max_abs": {"last_10pct_mean": 5.0, "max": 6.2},
                        "norms/final_norm_rms": {"last_10pct_mean": 1.1, "max": 1.2},
                        "norms/router_rms": {"last_10pct_mean": 0.1, "max": 0.12},
                        "optim/grad_norm_unconstrained": {"last_10pct_mean": 0.2, "p95": 0.3},
                        "optim/hyperball_max_drift": {"max": 1e-6},
                        "moe/routing_entropy_norm": {"last_10pct_mean": 0.98, "min": 0.95},
                        "moe/min_layer_expert_grad_ratio": {"last_10pct_mean": 0.4, "min": 0.3},
                        "activations/residual_rms": {"last_10pct_mean": 1.5, "max": 1.8},
                        "mamba/decay_rate_max": {"last_10pct_mean": 12.0, "max": 14.0},
                        "mamba/dt_bias_rms": {"last_10pct_mean": 4.0, "max": 4.1},
                        "moe/max_load_ratio": {"last_10pct_mean": 1.3, "p95": 1.5},
                    }
                },
                "wsd_telemetry": {"summary": {}},
            }
            (raw_dir / f"{run_key}.json").write_text(json.dumps(receipt), encoding="utf-8")

            # Save synthetic per-window vectors for 1sqrt_reproj to exercise Gate 4 paired SE.
            run_pw = pw_dir / run_key
            run_pw.mkdir(parents=True, exist_ok=True)
            loss_vec = (final_wsd_l + 0.001 + base_noise + rng.normal(0.0, 0.0005, size=n_win)) * w_vec
            PerWindowEvalStats(
                window_ids=np.arange(n_win, dtype=np.int64),
                stratum_indices=np.zeros(n_win, dtype=np.int16),
                strata=("metagenomes",),
                weighted_loss_sum=loss_vec,
                weight_sum=w_vec,
                unweighted_loss_sum=loss_vec,
                masked_count=w_vec,
                repeat_weight=0.1,
            ).save_npz(run_pw / "wsm_1sqrt_reproj.npz")

    evidence_dir = tmp_path / "evidence"
    assets_dir = tmp_path / "assets"
    build_evidence_and_assets(
        raw_runs_dir=raw_dir,
        per_window_dir=pw_dir,
        evidence_dir=evidence_dir,
        assets_dir=assets_dir,
    )
    ver = verify_reconciliation_and_determinism(
        evidence_dir=evidence_dir,
        assets_dir=assets_dir,
        per_window_dir=pw_dir,
    )
    assert ver["all_reconciled"] is True
    assert ver["num_runs"] == 9
    for fname in (
        "fig1_compute_scaling_and_slopes.svg",
        "fig2_lr_bowls.svg",
        "fig3_wsm_vs_wsd_fidelity.svg",
        "fig4_stability_tripwires.svg",
    ):
        svg_path = assets_dir / fname
        root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
        assert root.tag.endswith("svg")

    # Verify reconciliation rejects tampered wsm_vs_wsd_fidelity.json and sweep_summary.json.
    fid_path = evidence_dir / "wsm_vs_wsd_fidelity.json"
    orig_fid = fid_path.read_text(encoding="utf-8")
    tampered_fid = json.loads(orig_fid)
    tampered_fid["variants"]["mean_noreproj"]["mean_delta_vs_wsd"] += 0.01
    fid_path.write_text(json.dumps(tampered_fid, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="wsm_vs_wsd_fidelity"):
        verify_reconciliation_and_determinism(
            evidence_dir=evidence_dir, assets_dir=assets_dir, per_window_dir=pw_dir
        )
    fid_path.write_text(orig_fid, encoding="utf-8")

    sum_path = evidence_dir / "sweep_summary.json"
    orig_sum = sum_path.read_text(encoding="utf-8")
    tampered_sum = json.loads(orig_sum)
    tampered_sum["per_width_summary"]["512"]["wsd_val_1_1"] += 0.005
    sum_path.write_text(json.dumps(tampered_sum, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="sweep_summary"):
        verify_reconciliation_and_determinism(
            evidence_dir=evidence_dir, assets_dir=assets_dir, per_window_dir=pw_dir
        )
    sum_path.write_text(orig_sum, encoding="utf-8")


def test_analyze_sweep_matched_side_gate4_and_direct_override(tmp_path: Path) -> None:
    def _rep(loss: float) -> dict[str, object]:
        return {
            "phase1_loss": loss,
            "phase1_loss_unweighted": loss - 0.01,
            "macro_loss": loss,
            "macro_loss_unweighted": loss - 0.01,
            "per_stratum_loss": {"metagenomes": loss},
            "per_stratum_loss_unweighted": {"metagenomes": loss - 0.01},
            "tier_loss": {"novel": loss, "homologous": loss},
            "tier_loss_unweighted": {"novel": loss, "homologous": loss},
            "num_windows": 200,
            "num_masked_tokens": 10000,
            "duration": 1.0,
            "repeat_weight": 0.1,
        }

    def _make_receipt(run_key: str, mult: float, loss: float) -> dict[str, object]:
        return {
            "run_key": run_key,
            "wall_seconds": 10.0,
            "model": {
                "hidden_size": 384,
                "num_hidden_layers": 4,
                "active_params": 13_700_000,
                "total_params": 236_000_000,
            },
            "schedule": {
                "total_tokens": 1000 * 262144,
                "total_flops": 4.36e17,
                "prior_muonh_lr": 0.01,
                "lr_multiplier": mult,
                "muonh_lr": 0.01 * mult,
                "milestones": [
                    {"index": 1, "step": 500, "tokens": 500 * 262144, "flops": 2.18e17},
                    {"index": 2, "step": 1000, "tokens": 1000 * 262144, "flops": 4.36e17},
                ],
            },
            "phase1_wsm": {
                "merged_evals": [
                    {"window": "m1_live", "step": 500, "report": _rep(loss + 0.02)},
                    {"window": "m1_mean_noreproj", "step": 500, "report": _rep(loss + 0.01)},
                ],
                "live_evals": [],
            },
            "phase2_wsm_tail": {
                "merged_evals": [
                    {"window": "m2_mean_noreproj", "step": 1000, "report": _rep(loss)},
                    {"window": "m2_mean_reproj", "step": 1000, "report": _rep(loss + 0.01)},
                    {"window": "m2_1sqrt_noreproj", "step": 1000, "report": _rep(loss + 0.002)},
                    {"window": "m2_1sqrt_reproj", "step": 1000, "report": _rep(loss + 0.012)},
                ],
                "live_evals": [{"step": 1000, "report": _rep(loss + 0.005)}],
                "wandb_url": f"https://example.invalid/{run_key}",
            },
            "phase3_wsd_tail": {
                "merged_evals": [],
                "live_evals": [{"step": 1000, "report": _rep(loss - 0.001)}],
                "wandb_url": f"https://example.invalid/{run_key}-wsd",
            },
            "within_run_paired_se": {},
            "wsm_telemetry": {"summary": {}},
            "wsd_telemetry": {"summary": {}},
        }

    # Build 3 bracketing LRs with asymmetric paired SEs: se_low >> se_high.
    n_win = 200
    w_vec = np.full(n_win, 50.0, dtype=np.float64)
    sign_alt = np.where(np.arange(n_win) % 2 == 0, 1.0, -1.0)
    base_loss = 1.20
    loss_low = 1.21
    loss_high = 1.21

    pw_dir = tmp_path / "pw"
    specs = [
        ("d384_lr0p1x", 0.1, loss_low, 0.0030),  # large se_low (~2.1e-4)
        ("d384_lr0p3x", 0.3, base_loss, 0.0),
        ("d384_lr1p0x", 1.0, loss_high, 0.0004),  # tiny se_high (~2.8e-5)
    ]
    receipts = []
    for rk, mult, mean_l, noise_amp in specs:
        receipts.append(_make_receipt(rk, mult, mean_l))
        vec = (mean_l + noise_amp * sign_alt) * w_vec
        PerWindowEvalStats(
            window_ids=np.arange(n_win, dtype=np.int64),
            stratum_indices=np.zeros(n_win, dtype=np.int16),
            strata=("metagenomes",),
            weighted_loss_sum=vec,
            weight_sum=w_vec,
            unweighted_loss_sum=vec,
            masked_count=w_vec,
            repeat_weight=0.1,
        ).save_npz(pw_dir / rk / "wsm_mean_noreproj.npz")

    an = analyze_sweep(receipts, per_window_dir=pw_dir, primary_variant="mean_noreproj")
    g4 = an["per_width_summary"]["384"]["gate4_snr"]
    assert g4["gate4_verification_method"] == "3x_neighbor_proxy_lower_bound"
    assert g4["se_low_3x_neighbor"] > 5.0 * g4["se_high_3x_neighbor"]
    # Matched-side: delta_minus_30pct MUST be divided by se_low (not tiny se_high!).
    expected_snr_low = g4["delta_loss_minus_30pct"] / g4["se_low_3x_neighbor"]
    expected_snr_high = g4["delta_loss_plus_30pct"] / g4["se_high_3x_neighbor"]
    assert g4["snr_quad_minus30_vs_se_low"] == pytest.approx(expected_snr_low, rel=1e-12)
    assert g4["snr_quad_plus30_vs_se_high"] == pytest.approx(expected_snr_high, rel=1e-12)
    assert g4["snr_quad_matched_min"] == pytest.approx(min(expected_snr_low, expected_snr_high))
    assert expected_snr_low < 10.0
    assert g4["delta_loss_minus_30pct"] / g4["se_high_3x_neighbor"] > 20.0
    assert g4["passes_10x"] is False

    # Now add direct +/-30% perturbation runs with tight paired SE and verify direct override passes.
    g4_dir = tmp_path / "g4_runs"
    g4_pw = tmp_path / "g4_pw"
    g4_dir.mkdir()
    for rk, mult, p_loss in (("d384_lr0p21x", 0.21, 1.2015), ("d384_lr0p39x", 0.39, 1.2012)):
        (g4_dir / f"{rk}.json").write_text(
            json.dumps(_make_receipt(rk, mult, p_loss)), encoding="utf-8"
        )
        vec = (p_loss + 0.0005 * sign_alt) * w_vec
        PerWindowEvalStats(
            window_ids=np.arange(n_win, dtype=np.int64),
            stratum_indices=np.zeros(n_win, dtype=np.int16),
            strata=("metagenomes",),
            weighted_loss_sum=vec,
            weight_sum=w_vec,
            unweighted_loss_sum=vec,
            masked_count=w_vec,
            repeat_weight=0.1,
        ).save_npz(g4_pw / rk / "wsm_mean_noreproj.npz")

    an_direct = analyze_sweep(
        receipts,
        per_window_dir=pw_dir,
        direct_gate4_dir=g4_dir,
        direct_gate4_per_window_dir=g4_pw,
        primary_variant="mean_noreproj",
    )
    g4_d = an_direct["per_width_summary"]["384"]["gate4_snr"]
    assert g4_d["gate4_verification_method"] == "direct_pm30_runs"
    assert g4_d["direct_min_snr"] > 10.0
    assert g4_d["passes_10x"] is True


def test_runner_phase1_persist_and_restore_preserves_full_history(tmp_path: Path) -> None:
    outputs_root = str(tmp_path / "remote_outputs")
    local_metrics = tmp_path / "work1" / "metrics_wsm.jsonl"
    local_metrics.parent.mkdir(parents=True)
    p1_rows = [{"step": s, "train/loss": 2.0 - 0.05 * s} for s in range(10)]
    local_metrics.write_text(
        "\n".join(json.dumps(r) for r in p1_rows) + "\n", encoding="utf-8"
    )
    p1_result = {
        "final_step": 10,
        "merged_evals": [{"window": "m1_live", "step": 5, "report": {"phase1_loss": 1.5}}],
        "replay_fingerprints": [{"step": 0, "sha256": "abc"}],
    }
    persist_phase_artifacts(
        outputs_root=outputs_root,
        phase_name="phase1",
        result=p1_result,
        metrics_path=local_metrics,
        metrics_remote_name="metrics_wsm_phase1.jsonl",
    )

    # Simulate fresh pod resume past branch_step: new empty local metrics file.
    resumed_metrics = tmp_path / "work2" / "metrics_wsm.jsonl"
    restored = restore_phase1_artifacts(
        outputs_root=outputs_root,
        metrics_wsm_path=resumed_metrics,
    )
    assert restored["final_step"] == 10
    assert restored["merged_evals"] == p1_result["merged_evals"]
    assert "replay_fingerprints" not in restored

    # Append Phase 2 steps 10..14 and verify combined telemetry spans all 15 steps.
    with resumed_metrics.open("a", encoding="utf-8") as fh:
        for s in range(10, 15):
            fh.write(json.dumps({"step": s, "train/loss": 2.0 - 0.05 * s}) + "\n")
    tel = summarize_metrics_jsonl(resumed_metrics)
    assert tel["num_rows"] == 15
    assert tel["first_step"] == 0
    assert tel["last_step"] == 14
