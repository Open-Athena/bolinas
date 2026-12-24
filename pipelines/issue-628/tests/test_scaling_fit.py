"""High-signal behavioral tests for Issue #628 scaling_fit harness."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from scaling_fit.analysis import (
    CandidateLrRule,
    evaluate_stage3_transfer_and_width_drift,
    fit_local_log_lr_quadratic,
    fit_stage2_candidate_rules,
    plan_stage2_lr_grids,
)
from scaling_fit.bo import (
    extract_stage1_optimum,
    fit_decoupled_gps,
    propose_kriging_believer_batch,
    sobol_points,
)
from scaling_fit.controller import (
    Stage1Controller,
    Stage1ControllerConfig,
    TrialLedger,
    choose_peer_for_pod,
)
from scaling_fit.s3_bus import BusClient
from scaling_fit.search_space import (
    PINNED_D_REF,
    PINNED_STAGE1_STEPS,
    PINNED_TPB_REF,
    STAGE1_HORIZONS_TOKENS,
    STAGE2_HORIZONS_TOKENS,
    TrialSpec,
    build_model_spec_with_init_mult,
    build_stage1_trial_spec,
    build_stage2_trial_spec,
    build_wsm_merge_horizons,
    params_to_unit,
    scale_beta2,
    unit_to_params,
)
from scaling_fit.submit import (
    build_wandb_uploader_submit_argv,
    build_worker_pod_submit_argv,
)
from scaling_fit.wandb_uploader import run_uploader_loop, select_rows_for_wandb
from scaling_fit.watchdog import SidecarWatchdogState


def test_search_space_7d_roundtrip_and_non_overlapping_horizons() -> None:
    pts = sobol_points(16, seed=42)
    for row in pts:
        params = unit_to_params(row)
        back = params_to_unit(params)
        np.testing.assert_allclose(back, row, atol=1e-12, rtol=1e-12)
        assert params.adam_lr == pytest.approx(params.adam_to_muon_ratio * params.muonh_lr)

    # Boundary endpoints map cleanly to spec bounds.
    p0 = unit_to_params(np.zeros(7))
    p1 = unit_to_params(np.ones(7))
    assert p0.muonh_lr == pytest.approx(0.0005)
    assert p1.muonh_lr == pytest.approx(0.012)
    assert p0.beta1 == pytest.approx(0.80)
    assert p1.beta1 == pytest.approx(0.96)
    assert p0.beta2 == pytest.approx(0.90)
    assert p1.beta2 == pytest.approx(0.999)
    assert p0.epsilon == pytest.approx(1e-12)
    assert p1.epsilon == pytest.approx(1e-6)
    assert p0.muon_momentum == pytest.approx(0.85)
    assert p1.muon_momentum == pytest.approx(0.98)
    assert p0.init_scale_mult == pytest.approx(0.25)
    assert p1.init_scale_mult == pytest.approx(4.0)

    # Stage 1 and Stage 2 merge horizons are strictly non-overlapping across GBS in {16, 32, 64}.
    s1_steps, s1_horizons = build_wsm_merge_horizons(
        STAGE1_HORIZONS_TOKENS, tokens_per_batch=PINNED_TPB_REF
    )
    assert s1_steps == PINNED_STAGE1_STEPS
    assert len(s1_horizons) == 4
    assert s1_horizons[-1].name == "3p5b"

    for gbs in (16, 32, 64):
        s2_steps, s2_horizons = build_wsm_merge_horizons(
            STAGE2_HORIZONS_TOKENS, tokens_per_batch=gbs * 8192
        )
        assert s2_steps == round(14e9 / (gbs * 8192))
        assert len(s2_horizons) == 5

    # beta2 scaling respects min_beta2=0.80 lower clip without premature clamping at 0.90.
    assert scale_beta2(0.92, tokens_per_batch=2 * PINNED_TPB_REF) == pytest.approx(
        0.92**2, rel=1e-12
    )
    assert scale_beta2(0.90, tokens_per_batch=4 * PINNED_TPB_REF) == pytest.approx(0.80)

    # Model spec scales linear/embed/expert init by init_scale_mult while holding conv1d at 0.02.
    ms = build_model_spec_with_init_mult(PINNED_D_REF, init_scale_mult=1.5)
    assert ms.initializer_range == pytest.approx(1.5 * 0.5 / math.sqrt(PINNED_D_REF))
    assert ms.conv_initializer_range == pytest.approx(0.02)

    # TrialSpec JSON round-trip.
    ts = build_stage1_trial_spec(trial_id="s1-t0001", unit_coords=pts[0])
    assert TrialSpec.from_dict(ts.to_dict()) == ts
    assert ts.wandb_run_id == "mdna-exp628-s1-t0001-a1"

    s2 = build_stage2_trial_spec(
        trial_id="s2-g32-lr0",
        global_batch_size=32,
        muonh_lr=0.0025,
        calibrated=unit_to_params(pts[0]),
        hold_epsilon_constant=True,
    )
    assert s2.epsilon == pytest.approx(1e-8)


def test_decoupled_bo_recovers_synthetic_optimum_with_cliff_and_flat_epsilon() -> None:
    u_true = np.array([0.45, 0.55, 0.40, 0.60, 0.50, 0.50, 0.48], dtype=np.float64)
    # Active weights: dimension 4 (epsilon) has zero effect.
    weights = np.array([0.18, 0.06, 0.05, 0.05, 0.0, 0.06, 0.07], dtype=np.float64)

    X = sobol_points(128, seed=7)
    Y = np.empty(len(X), dtype=np.float64)
    is_fail = np.zeros(len(X), dtype=bool)
    for i, u in enumerate(X):
        if u[0] > 0.85:
            is_fail[i] = True
            Y[i] = float("nan")
        else:
            Y[i] = 1.25 + float(np.sum(weights * (u - u_true) ** 2))

    fit = fit_decoupled_gps(X, Y, is_fail)
    assert fit.feas_gp is not None
    assert fit.warnings_count == 0

    pending = np.array([[0.46, 0.54, 0.41, 0.59, 0.2, 0.51, 0.49]], dtype=np.float64)
    cands, w_cnt = propose_kriging_believer_batch(fit, pending, k=4, seed=42)
    assert cands.shape == (4, 7)
    assert w_cnt == 0
    assert np.all((cands >= 0.0) & (cands <= 1.0))
    # Kriging Believer should avoid proposing points in the >0.85 divergence cliff.
    assert np.all(cands[:, 0] < 0.85)
    # Proposed points should be distinct from each other (not collapsed onto duplicates).
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            assert float(np.linalg.norm(cands[i] - cands[j])) > 1e-4

    opt = extract_stage1_optimum(fit, X, Y, min_feas_prob=0.90)
    assert opt.gp_optimum_feas_prob >= 0.90
    assert opt.epsilon_is_flat is True
    assert opt.epsilon_slice_range_nats < 0.0005
    # Active LR coordinate should be recovered reasonably close even with 48 Sobol points.
    assert abs(opt.gp_optimum_u[0] - u_true[0]) < 0.15


def test_watchdog_divergence_straggler_and_milestone_extraction() -> None:
    # 1. Slow finite learning never triggers divergence.
    wd = SidecarWatchdogState(warmup_steps=100, start_time=0.0)
    for step in range(200):
        dec, ms = wd.observe_row(
            {
                "step": step,
                "train/loss": 4.2,
                "train/loss_unweighted": 4.5,
                "optim/grad_norm": 1.2,
                "logits/max_abs": 25.0,
                "throughput/duration": 0.5,
            },
            now=float(step),
            fleet_median_step_sec=0.5,
        )
        assert dec.action == "ok"
        assert ms == {}

    # 2. NaN in grad_norm triggers immediate divergence.
    dec, _ = wd.observe_row(
        {"step": 200, "train/loss": 2.0, "optim/grad_norm": float("nan")},
        now=200.0,
    )
    assert dec.action == "diverged"

    # 3. logits/max_abs > 1e4 triggers immediate divergence.
    wd2 = SidecarWatchdogState(warmup_steps=10, start_time=0.0)
    dec, _ = wd2.observe_row(
        {"step": 5, "train/loss": 2.0, "logits/max_abs": 1.5e4},
        now=5.0,
    )
    assert dec.action == "diverged"

    # 4. Sustained train/loss > 8.0 for 20 consecutive steps AFTER max(50, warmup_steps).
    wd3 = SidecarWatchdogState(warmup_steps=30, start_time=0.0)
    # Before step 50: high loss is tolerated.
    for step in range(50):
        dec, _ = wd3.observe_row({"step": step, "train/loss": 12.0}, now=float(step))
        assert dec.action == "ok"
    # Steps 50..68 (19 steps): still ok.
    for step in range(50, 69):
        dec, _ = wd3.observe_row({"step": step, "train/loss": 9.5}, now=float(step))
        assert dec.action == "ok"
    # Step 69 (20th consecutive step): triggers diverged.
    dec, _ = wd3.observe_row({"step": 69, "train/loss": 9.5}, now=69.0)
    assert dec.action == "diverged"

    # 5. Straggler requeue strictly after warmup & >=600s (or >=200 steps) when >2.5x fleet median.
    wd4 = SidecarWatchdogState(warmup_steps=10, start_time=0.0)
    for step in range(15):
        dec, _ = wd4.observe_row(
            {"step": step, "train/loss": 2.0, "throughput/duration": 2.0},
            now=100.0,  # < 600s and < 200 steps -> must NOT requeue yet
            fleet_median_step_sec=0.5,
        )
        assert dec.action == "ok"
    dec, _ = wd4.observe_row(
        {"step": 15, "train/loss": 2.0, "throughput/duration": 2.0},
        now=605.0,  # >= 600s and median=2.0 > 2.5*0.5 -> requeue
        fleet_median_step_sec=0.5,
    )
    assert dec.action == "requeued"

    # 6. WSM milestone extraction emits each horizon exactly once.
    dec, ms1 = wd4.observe_row(
        {
            "step": 100,
            "train/loss": 1.8,
            "val_wsm/1p2b/loss": 1.35,
            "val_wsm/1p2b/loss_unweighted": 1.40,
        },
        now=100.0,
    )
    assert "1p2b" in ms1
    assert ms1["1p2b"]["loss"] == pytest.approx(1.35)
    _, ms2 = wd4.observe_row(
        {"step": 101, "train/loss": 1.8, "val_wsm/1p2b/loss": 1.35},
        now=101.0,
    )
    assert ms2 == {}


def test_controller_end_to_end_dispatch_cordon_requeue_and_stop(tmp_path: Path) -> None:
    bus = BusClient(str(tmp_path / "bus"))
    ledger = TrialLedger(tmp_path / "ledger.sqlite", tmp_path / "ledger.jsonl")
    try:
        ledger.record_pod(
            pod_id="pod01", job_name="job-pod01", peer="cw-rno2a", num_slots=2, status="active"
        )
        ledger.record_pod(
            pod_id="pod02", job_name="job-pod02", peer="cw-rno2a", num_slots=2, status="active"
        )
        for pid in ("pod01", "pod02"):
            for s in (0, 1):
                bus.write_heartbeat(
                    pid,
                    s,
                    {
                        "pod_id": pid,
                        "slot": s,
                        "state": "idle",
                        "draining": False,
                        "timestamp": 9e9,
                    },
                )

        cfg = Stage1ControllerConfig(
            bus_root=str(tmp_path / "bus"),
            ledger_db=tmp_path / "ledger.sqlite",
            ledger_jsonl=tmp_path / "ledger.jsonl",
            target_trials=4,
            target_pods=2,
            slots_per_pod=2,
            coalesce_min_seconds=0.0,
            coalesce_max_seconds=0.0,
            manage_pods=False,
        )
        ctrl = Stage1Controller(cfg, bus=bus, ledger=ledger)

        # Tick 1: dispatches 4 initial Sobol trials across 4 idle slots.
        st1 = ctrl.step_once()
        assert st1["running"] == 4
        assert not st1["done"]

        running = ledger.list_trials(status="running")
        assert len(running) == 4

        # Simulate 2 straggler requeues on pod01 (triggers cordon!) + 2 completions on pod02.
        for t in running:
            tid = t["trial_id"]
            if t["pod_id"] == "pod01":
                bus.write_result(
                    tid,
                    {
                        "trial_id": tid,
                        "status": "requeued",
                        "reason": "straggler",
                        "primary_loss": None,
                    },
                )
            else:
                bus.write_result(
                    tid,
                    {
                        "trial_id": tid,
                        "status": "completed",
                        "reason": "ok",
                        "primary_loss": 1.32,
                        "primary_loss_unweighted": 1.38,
                    },
                )

        # Tick 2: ingests results, cordons pod01 (STOP.json written), requeues both onto pod02.
        st2 = ctrl.step_once()
        assert st2["valid"] == 2
        assert st2["running"] == 2
        assert bus.has_stop_sentinel("pod01") is True
        assert bus.has_stop_sentinel("pod02") is False

        requeued_running = ledger.list_trials(status="running")
        assert len(requeued_running) == 2
        assert all(t["pod_id"] == "pod02" for t in requeued_running)
        assert all(t["attempt"] == 2 for t in requeued_running)

        # Finish the 2 requeued trials (1 completed, 1 diverged -> total 4 observed).
        bus.write_result(
            requeued_running[0]["trial_id"],
            {
                "trial_id": requeued_running[0]["trial_id"],
                "status": "completed",
                "reason": "ok",
                "primary_loss": 1.29,
                "primary_loss_unweighted": 1.34,
            },
        )
        bus.write_result(
            requeued_running[1]["trial_id"],
            {
                "trial_id": requeued_running[1]["trial_id"],
                "status": "diverged",
                "reason": "nan_loss",
                "primary_loss": None,
            },
        )

        st3 = ctrl.step_once()
        assert st3["done"] is True
        assert st3["valid"] == 3
        assert st3["diverged"] == 1
        assert bus.has_stop_sentinel(None) is True
    finally:
        ledger.close()


def test_peer_selection_wandb_subsampling_and_submit_security(tmp_path: Path) -> None:
    assert choose_peer_for_pod({"cw-rno2a": 16, "cw-us-east-02a": 64}) == "cw-rno2a"
    assert choose_peer_for_pod({"cw-rno2a": 4, "cw-us-east-02a": 16}) == "cw-us-east-02a"
    assert (
        choose_peer_for_pod({"cw-rno2a": 0, "cw-us-east-02a": 0, "cw-us-west-01a": 8})
        == "cw-us-west-01a"
    )

    rows = [{"step": s, "train/loss": 2.0 - 0.001 * s} for s in range(125)]
    rows[73]["val_wsm/1p2b/loss"] = 1.4
    selected = select_rows_for_wandb(rows)
    selected_steps = [int(r["step"]) for r in selected]
    # First 10 steps (0..9), multiples of 50 (50, 100), val_wsm step (73), final step (124).
    assert selected_steps == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 50, 73, 100, 124]

    # Idempotent uploader dry-run marks uploaded once and skips on repeat.
    bus = BusClient(str(tmp_path / "wb_bus"))
    bus.write_text(
        "runs/s1-t0001/metrics.jsonl",
        "\n".join(json.dumps(r) for r in rows[:15]) + "\n",
    )
    bus.write_json("runs/s1-t0001/metadata.json", {"model": {"hidden_size": 384}})
    bus.write_result(
        "s1-t0001",
        {
            "trial_id": "s1-t0001",
            "attempt": 1,
            "wandb_run_id": "mdna-exp628-s1-t0001-a1",
            "status": "completed",
            "reason": "ok",
            "primary_loss": 1.31,
        },
    )
    first = run_uploader_loop(bus=bus, once=True, dry_run=True)
    second = run_uploader_loop(bus=bus, once=True, dry_run=True)
    assert first == {"uploaded": 1, "skipped": 0, "failed": 0}
    assert second == {"uploaded": 0, "skipped": 0, "failed": 0}
    assert bus.has_wandb_uploaded("mdna-exp628-s1-t0001-a1")

    # Security and priority contracts on Iris submit argv.
    pod_argv = build_worker_pod_submit_argv(
        job_name="mdna-exp628-smoke",
        pod_id="smoke-pod001",
        bus_root="s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp628/bus",
        target_cluster="cw-rno2a",
        priority="batch",
    )
    assert "--user" in pod_argv and pod_argv[pod_argv.index("--user") + 1] == "eczech"
    assert "--secret-behavior" in pod_argv
    assert "IRIS_ENABLE_INSECURE_SECRET" not in " ".join(pod_argv)

    wb_argv = build_wandb_uploader_submit_argv(
        job_name="mdna-exp628-wb-uploader",
        bus_root="s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp628/bus",
        target_cluster="cw-rno2a",
    )
    assert wb_argv[wb_argv.index("--priority") + 1] == "batch"
    assert wb_argv[wb_argv.index("--secret-ref") + 1] == "secret/tasks/users/me/wandb"
    assert "api.forge.coreweave.com" in wb_argv
    assert "IRIS_ENABLE_INSECURE_SECRET" not in " ".join(wb_argv)


def test_analysis_quadratic_bowl_stage2_rules_and_deconfounded_width_drift() -> None:
    # 1. Local quadratic fit recovers exact known optimum on a 9-point log-spaced bowl.
    lr_true = 0.0024
    lrs = [lr_true * (1.30**k) for k in range(-4, 5)]
    losses = [1.15 + 0.04 * (math.log(lr / lr_true) ** 2) for lr in lrs]
    bowl = fit_local_log_lr_quadratic(lrs, losses)
    assert bowl.is_interior is True
    assert bowl.is_convex is True
    assert bowl.lr_opt == pytest.approx(lr_true, rel=1e-10)
    assert bowl.loss_opt == pytest.approx(1.15, abs=1e-10)

    # 2. Stage 2 candidate rule fitting recovers exact synthetic power-law (p=-0.42, r=0.47).
    a_true, p_true, r_true = 0.85, -0.42, 0.47
    s1_lr = a_true * (3.5e9**p_true) * (262144**r_true)
    s2_optima = []
    for gbs in (16, 32, 64):
        tpb = gbs * 8192
        for tok in (2.7e9, 4.2e9, 6.5e9, 9.8e9, 14.0e9):
            s2_optima.append(
                {
                    "tokens": tok,
                    "tpb": tpb,
                    "lr_opt": a_true * (tok**p_true) * (tpb**r_true),
                    "is_interior": True,
                    "is_convex": True,
                }
            )
    s2_fit = fit_stage2_candidate_rules(stage1_lr_opt=s1_lr, stage2_optima=s2_optima)
    free_rule = CandidateLrRule(**s2_fit["rules"]["wsm_refit_free_pr"])
    assert free_rule.p == pytest.approx(p_true, abs=1e-9)
    assert free_rule.r == pytest.approx(r_true, abs=1e-9)
    assert free_rule.A == pytest.approx(a_true, rel=1e-8)

    # Stage 2 grid planning centers around Stage 1 LR * sqrt(GBS / 32).
    grids = plan_stage2_lr_grids(s1_lr)
    assert set(grids.keys()) == {16, 32, 64}
    assert len(grids[32]) == 9
    assert grids[64][4] / grids[32][4] == pytest.approx(math.sqrt(2.0), rel=1e-12)

    # 3. De-confounded d^q test: zero drift -> adopt_nonzero_q=False; strong monotonic drift -> True.
    def _make_held_out(q_val: float) -> dict[int, tuple[dict[str, float], object]]:
        out = {}
        for d, tok, gbs in ((512, 4.0e9, 32), (768, 8.0e9, 32), (1024, 12.0e9, 64)):
            tpb = gbs * 8192
            lr_star = (
                free_rule.predict_lr(tokens=tok, tpb=tpb) * ((d / 384.0) ** q_val)
            )
            g_lrs = [lr_star * (1.4**k) for k in range(-2, 3)]
            g_los = [1.05 + 0.03 * (math.log(x / lr_star) ** 2) for x in g_lrs]
            out[d] = ({"tokens": tok, "tpb": tpb}, fit_local_log_lr_quadratic(g_lrs, g_los))
        return out

    res_zero = evaluate_stage3_transfer_and_width_drift(
        rules=[free_rule],
        stage2_ref_rule=free_rule,
        held_out_bowls=_make_held_out(0.0),  # type: ignore[arg-type]
        d_ref_anchor={"hidden_size": 384, "tokens": 3.5e9, "tpb": 262144, "lr_opt": s1_lr},
    )
    assert res_zero["deconfounded_width_drift"]["adopt_nonzero_q"] is False
    assert abs(res_zero["deconfounded_width_drift"]["q_hat"]) < 1e-8

    res_drift = evaluate_stage3_transfer_and_width_drift(
        rules=[free_rule],
        stage2_ref_rule=free_rule,
        held_out_bowls=_make_held_out(-0.20),  # type: ignore[arg-type]
        d_ref_anchor={"hidden_size": 384, "tokens": 3.5e9, "tpb": 262144, "lr_opt": s1_lr},
    )
    assert res_drift["deconfounded_width_drift"]["adopt_nonzero_q"] is True
    assert res_drift["deconfounded_width_drift"]["q_hat"] == pytest.approx(-0.20, abs=1e-6)

