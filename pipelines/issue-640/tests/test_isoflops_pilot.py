"""Unit tests for isoflops_pilot spec and analysis modules."""

from __future__ import annotations

import math

import numpy as np

from isoflops_pilot.analysis import (
    IsoFlopRecord,
    evaluate_extrapolation_subset,
    fit_isoflop_parabola,
    interpolate_model_for_flops_per_token,
    robust_quad_logx,
)
from isoflops_pilot.spec import IsoFlopRunSpec, build_isoflop_run_spec


def test_build_spec_roundtrip_and_exact_flops() -> None:
    spec = build_isoflop_run_spec(
        run_id="r1-c1e18-d512",
        stage="r1",
        hidden_size=512,
        budget_flops=1e18,
        nproc_per_node=4,
        ep=4,
        grad_accum_steps=1,
    )
    assert spec.wandb_run_id == "mdna-exp640-r1-c1e18-d512"
    assert abs(spec.realized_flops() - 1e18) / 1e18 < 0.005
    rt = IsoFlopRunSpec.from_dict(spec.to_dict())
    assert rt == spec


def test_robust_quad_recovers_minimum_with_outlier() -> None:
    xs = np.array([1e9, 2e9, 4e9, 8e9, 1.6e10, 3.2e10])
    u = np.log10(xs)
    u_star = math.log10(5.0e9)
    ys = 0.05 * (u - u_star) ** 2 + 1.15
    ys_noisy = ys.copy()
    ys_noisy[2] += 0.25  # interior outlier
    a, b, _c = robust_quad_logx(xs, ys_noisy, delta=0.002)
    assert a > 0
    x_opt = 10.0 ** (-b / (2.0 * a))
    assert abs(x_opt - 5.0e9) / 5.0e9 < 0.02


def test_power_law_and_extrapolation() -> None:
    budgets = [3e17, 1e18, 3e18, 1e19]
    true_A, true_alpha = 2.0, 0.52
    minima = {}
    for b in budgets:
        d_star = true_A * (b**true_alpha)
        xs = d_star * np.array([0.25, 0.5, 1.0, 2.0, 4.0])
        u = np.log10(xs)
        u_star = math.log10(d_star)
        recs = []
        for idx, x in enumerate(xs):
            f_tok = round(b / x)
            loss = 1.15 + 0.04 * (u[idx] - u_star) ** 2
            recs.append(
                IsoFlopRecord(
                    run_id=f"r{idx}",
                    budget_flops=b,
                    realized_flops=b,
                    hidden_size=512,
                    num_layers=6,
                    active_params=35_650_000,
                    total_params=630_200_000,
                    dense_equiv_params=149_800_000.0,
                    train_flops_per_token=f_tok,
                    tokens=float(x),
                    loss_10_1=float(loss),
                    loss_1_1=float(loss - 0.01),
                    global_batch_size=32,
                    wall_seconds=100.0,
                    mfu_percent=10.0,
                    peak_mem_gb=25.0,
                )
            )
        minima[b] = fit_isoflop_parabola(recs)
        assert minima[b].is_interior
        assert abs(minima[b].x_opt - d_star) / d_star < 1e-3

    ev = evaluate_extrapolation_subset(minima, [3e17, 1e18, 3e18], [1e19])
    assert abs(ev["D_law"]["alpha"] - true_alpha) < 1e-3
    assert abs(ev["predictions"]["1.0e+19"]["D_rel_err"]) < 1e-2


def test_interpolate_model_exact_at_grid_point() -> None:
    d, na, _nt = interpolate_model_for_flops_per_token(1617137664.0)
    assert abs(d - 1024.0) < 1.0
    assert abs(na - 252_047_936) / 252_047_936 < 1e-4


def test_spec_constructs_valid_marin_dna_configs(tmp_path) -> None:
    from marin_dna.backends.distributed import ParallelConfig
    from marin_dna.backends.ops import (
        BackendConfig,
        ConvBackendKind,
        MoeBackendKind,
        SsdBackendKind,
    )
    from marin_dna.training.trainer import TrainRunConfig
    from marin_dna.training.validation_config import ValidationConfig

    spec = build_isoflop_run_spec(
        run_id="r1-smoke-d384",
        stage="r1",
        hidden_size=384,
        budget_flops=3e17,
        nproc_per_node=4,
        ep=4,
        grad_accum_steps=1,
    )
    opt = spec.optimizer_config()
    lrs = spec.lr_schedule_config()
    mws = tuple(h.to_merge_window_config() for h in spec.horizons)
    cfg = TrainRunConfig(
        model_spec=spec.model_spec(),
        metrics_path=tmp_path / "metrics.jsonl",
        parallel=ParallelConfig(dp=4, cp=1, ep=4),
        backend=BackendConfig(
            ssd=SsdBackendKind.TRITON,
            moe=MoeBackendKind.GROUPED_MM,
            conv=ConvBackendKind.TRITON,
        ),
        optimizer=opt,
        lr_schedule=lrs,
        merge_windows=mws,
        validation=ValidationConfig(data_prefix=spec.val_prefix, eval_merged_windows=True, eval_every=0, eval_final=False),
        seq_len=spec.seq_len,
        global_batch_size=spec.global_batch_size,
        grad_accum_steps=spec.grad_accum_steps,
        total_steps=spec.total_steps,
    )
    assert cfg.total_steps == spec.total_steps


def test_execution_policy_and_multinode_spec() -> None:
    from marin_dna.backends.distributed import ParallelConfig

    from isoflops_pilot.spec import build_isoflop_run_spec, choose_execution_policy
    from isoflops_pilot.submit import build_gpu_submit_argv

    # EP crossover: EP=1 for d<=768, EP=8 for d>=896
    assert choose_execution_policy(hidden_size=512, global_batch_size=128, nproc_per_node=8) == (1, 1, False)
    assert choose_execution_policy(hidden_size=768, global_batch_size=128, nproc_per_node=8) == (1, 2, False)
    assert choose_execution_policy(hidden_size=896, global_batch_size=64, nproc_per_node=8) == (8, 2, False)
    assert choose_execution_policy(hidden_size=1024, global_batch_size=128, nproc_per_node=8, replicas=2) == (8, 2, False)
    assert choose_execution_policy(hidden_size=1280, global_batch_size=128, nproc_per_node=8) == (8, 8, False)

    # ParallelConfig accepts 16-GPU DP with intra-node EP=8
    p = ParallelConfig(dp=16, cp=1, ep=8)
    assert p.dp_outer == 2

    # Multi-horizon spec + round-trip
    spec = build_isoflop_run_spec(
        run_id="test-mh",
        stage="test",
        hidden_size=512,
        budget_flops=3e18,
        nproc_per_node=8,
        replicas=1,
        ep=1,
        grad_accum_steps=1,
        extra_horizon_flops=(("mh_c1e18", 1e18),),
    )
    assert [h.name for h in spec.horizons] == ["mh_c1e18", "final"]
    assert spec.horizons[0].target_step < spec.horizons[1].target_step
    assert spec.from_dict(spec.to_dict()) == spec

    # Multi-node argv uses launch-gang and --replicas 2
    argv = build_gpu_submit_argv(
        job_name="test-gang",
        bus_root="s3://b/r",
        spec_rels=["specs/a.json"],
        target_cluster="cw-us-west-01a",
        nproc_per_node=8,
        replicas=2,
    )
    assert "--replicas" in argv and argv[argv.index("--replicas") + 1] == "2"
    assert "launch-gang" in argv[-1]
