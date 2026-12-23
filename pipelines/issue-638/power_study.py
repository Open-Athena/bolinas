"""7D Async BoTorch parameter-recovery and statistical power stress test for Spec C."""

from __future__ import annotations

import concurrent.futures
import heapq
import json
import math
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from botorch.acquisition.analytic import LogExpectedImprovement, PosteriorMean
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood
from torch.quasirandom import SobolEngine

DIM_NAMES = ("lr", "ratio", "b1", "b2", "eps", "mom", "init")
# Physical bounds for converting u[0] error into multiplicative LR ratio error
LR_LO, LR_HI = 0.0005, 0.012
LOG_LR_SPAN = math.log(LR_HI / LR_LO)


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    mode: str  # "sobol" or "kb_logei"
    n_slots: int
    n_total: int
    noise_std: float = 0.0003
    cap_margin: float | None = 0.15
    landscape: str = "ideal"  # ideal, strong_ridge, edge_opt, heavy_fail, bimodal, shallow
    n_seeds: int = 4


def sample_u_opt(landscape: str, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(10_000 + seed)
    if landscape == "edge_opt":
        # Push multiple dimensions near search boundaries
        base = torch.tensor([0.14, 0.18, 0.78, 0.90, 0.55, 0.88, 0.22], dtype=torch.double)
        jitter = (torch.rand(7, dtype=torch.double, generator=g) - 0.5) * 0.06
        if seed % 2 == 1:
            base[0] = 0.80  # test high-LR edge too
            base[6] = 0.18
        return (base + jitter).clamp(0.08, 0.92)
    # Interior ground-truth optimum varied cleanly across [0.25, 0.72]^7
    return (0.25 + 0.47 * torch.rand(7, dtype=torch.double, generator=g)).double()


def make_landscape(landscape: str, u_opt: torch.Tensor):
    """Return (true_loss_fn, is_diverged_fn) calibrated to #627 DNA MLM nats."""
    # Fixed secondary deceptive basin for bimodal test
    u_dec = torch.where(u_opt > 0.5, u_opt - 0.32, u_opt + 0.32).clamp(0.12, 0.88)
    u_dec[0] = (u_opt[0] - 0.22).clamp(0.12, 0.85)  # slightly lower LR local basin

    def true_loss_fn(u: torch.Tensor) -> float:
        du = u - u_opt
        # Base #627-calibrated curvature: +-30% LR (du ~ 0.08-0.11) -> +0.0012..0.0020 nats
        lr_pen = (
            0.16 * (du[0] ** 2)
            if du[0] < 0
            else 0.25 * (du[0] ** 2) + 3.0 * (max(0.0, float(du[0]) - 0.18) ** 2)
        )

        if landscape == "shallow":
            # 3x flatter non-LR dims (harder identifiability)
            weights = (0.010, 0.005, 0.006, 0.0003, 0.008, 0.011)
            coup = 0.025 * (du[0] * du[6]) - 0.015 * (du[0] * du[5])
        elif landscape == "strong_ridge":
            # Strongly rotated diagonal valley across (lr, init, mom) with ~0.85 correlation
            # Principal axis along u0 + 0.8*u6 - 0.6*u5 is very stiff; orthogonal ridge is soft
            z_stiff = du[0] + 0.80 * du[6] - 0.60 * du[5]
            z_soft1 = 0.80 * du[0] - du[6]
            z_soft2 = 0.60 * du[0] + du[5]
            ridge = 0.28 * (z_stiff ** 2) + 0.018 * (z_soft1 ** 2) + 0.016 * (z_soft2 ** 2)
            wall = 3.0 * (max(0.0, float(du[0] + 0.5 * du[6]) - 0.20) ** 2)
            other = (
                0.030 * (du[1] ** 2)
                + 0.015 * (du[2] ** 2)
                + 0.018 * (du[3] ** 2)
                + 0.0006 * (du[4] ** 2)
            )
            return float(1.1900 + ridge + wall + other)
        else:
            weights = (0.030, 0.015, 0.018, 0.0006, 0.025, 0.032)
            coup = 0.055 * (du[0] * du[6]) - 0.040 * (du[0] * du[5])

        other = (
            weights[0] * (du[1] ** 2)
            + weights[1] * (du[2] ** 2)
            + weights[2] * (du[3] ** 2)
            + weights[3] * (du[4] ** 2)
            + weights[4] * (du[5] ** 2)
            + weights[5] * (du[6] ** 2)
        )
        base_loss = float(1.1900 + lr_pen + other + coup)

        if landscape == "bimodal":
            # Smooth min of true global basin (1.1900) and broad deceptive local basin (1.1922)
            dd = u - u_dec
            dec_loss = float(
                1.1922
                + 0.05 * (dd[0] ** 2)
                + 0.012 * float((dd[1:] ** 2).sum())
            )
            # Soft-min with temperature 0.003 nats
            tau = 0.003
            m = min(base_loss, dec_loss)
            return float(m - tau * math.log(math.exp(-(base_loss - m) / tau) + math.exp(-(dec_loss - m) / tau)))

        return base_loss

    def is_diverged_fn(u: torch.Tensor, tl: float) -> bool:
        if landscape == "heavy_fail":
            # ~35% of the 7D box diverges (high LR, high init, or extreme ratio/momentum corner)
            if (
                u[0] > 0.72
                or (u[0] + 0.5 * u[6] > 0.98)
                or (u[0] > 0.58 and u[5] < 0.25)
                or (u[1] > 0.88 and u[0] > 0.45)
                or tl > 1.75
            ):
                return True
            return False
        # Standard ~6-8% failure corner
        return bool(
            (u[0] > 0.86 and u[6] > 0.65)
            or (u[0] > 0.92 and u[5] < 0.20)
            or tl > 2.0
        )

    return true_loss_fn, is_diverged_fn


def run_single_sweep(task: tuple[ScenarioSpec, int]) -> dict[str, Any]:
    spec, seed = task
    torch.set_num_threads(1)

    u_opt = sample_u_opt(spec.landscape, seed)
    true_loss_fn, is_diverged_fn = make_landscape(spec.landscape, u_opt)
    # In bimodal landscape, verify exact global optimum loss at u_opt
    opt_loss = true_loss_fn(u_opt)

    rng = torch.Generator().manual_seed(2026 + 97 * seed)
    # Realistic initial warmup: at t=0 we fill all n_slots with Sobol points
    n_sobol = spec.n_total if spec.mode == "sobol" else max(64, spec.n_slots)
    sobol_pts = SobolEngine(7, scramble=True, seed=42 + 13 * seed).draw(n_sobol).double()

    X_obs_list: list[torch.Tensor] = []
    Y_raw_list: list[float] = []
    is_fail_list: list[bool] = []
    pending: dict[int, torch.Tensor] = {}
    events: list[tuple[float, int, float | None]] = []
    next_tid = 0
    fit_errors = 0
    acq_warnings = 0
    n_waves = 0
    bo_cpu_s = 0.0
    last_gp: SingleTaskGP | None = None
    last_y_mean, last_y_std = 0.0, 1.0
    t_end = 0.0

    def launch(now_t: float, u: torch.Tensor) -> None:
        nonlocal next_tid
        tid = next_tid
        next_tid += 1
        tl = true_loss_fn(u)
        if is_diverged_fn(u, tl):
            loss = None
            dur = float(torch.empty((), dtype=torch.double).uniform_(300.0, 1200.0, generator=rng))
        else:
            noise = float(torch.randn((), dtype=torch.double, generator=rng)) * spec.noise_std
            loss = float(tl + noise)
            dur = 7200.0 * math.exp(0.08 * float(torch.randn((), dtype=torch.double, generator=rng)))
            if float(torch.rand((), dtype=torch.double, generator=rng)) < 0.10:
                dur *= float(torch.empty((), dtype=torch.double).uniform_(2.2, 3.2, generator=rng))
            if dur > 2.5 * 7200.0:
                dur = 2.5 * 7200.0 + 7200.0  # watchdog requeue
        pending[tid] = u
        heapq.heappush(events, (now_t + dur, tid, loss))

    for i in range(spec.n_slots):
        launch(0.0, sobol_pts[i])

    bounds = torch.stack([torch.zeros(7, dtype=torch.double), torch.ones(7, dtype=torch.double)])

    while events and len(X_obs_list) < spec.n_total:
        t_now, tid, loss = heapq.heappop(events)
        t_end = t_now
        completed = [(tid, loss)]
        while (
            events
            and len(completed) < 16
            and events[0][0] <= t_now + 180.0
            and len(X_obs_list) + len(completed) < spec.n_total
        ):
            _, tid2, loss2 = heapq.heappop(events)
            completed.append((tid2, loss2))

        for cid, closs in completed:
            u = pending.pop(cid)
            X_obs_list.append(u)
            Y_raw_list.append(float("nan") if closs is None else closs)
            is_fail_list.append(closs is None)

        valid_losses = [y for y, f in zip(Y_raw_list, is_fail_list) if not f]
        slots_free = min(spec.n_slots - len(pending), spec.n_total - next_tid)
        if slots_free <= 0:
            continue

        if spec.mode == "sobol" or next_tid < n_sobol or len(valid_losses) < 16:
            for _ in range(slots_free):
                if next_tid < len(sobol_pts):
                    u_next = sobol_pts[next_tid]
                else:
                    u_next = SobolEngine(7, scramble=True, seed=500 + 31 * seed + next_tid).draw(1).double()[0]
                launch(t_now, u_next)
            continue

        n_waves += 1
        best_val = min(valid_losses)
        X_obs = torch.stack(X_obs_list, dim=0)
        if spec.cap_margin is not None:
            cap_val = best_val + spec.cap_margin
            fail_val = cap_val + 0.02
            y_proc = [fail_val if f else min(y, cap_val) for y, f in zip(Y_raw_list, is_fail_list)]
        else:
            fail_val = max(valid_losses) + 0.05
            y_proc = [fail_val if f else y for y, f in zip(Y_raw_list, is_fail_list)]

        Y_raw = -torch.tensor(y_proc, dtype=torch.double).unsqueeze(-1)
        y_mean = Y_raw.mean()
        y_std = Y_raw.std().clamp_min(1e-6)
        Y_std = (Y_raw - y_mean) / y_std
        last_y_mean, last_y_std = float(y_mean), float(y_std)

        t0 = time.perf_counter()
        try:
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                gp = SingleTaskGP(X_obs, Y_std)
                mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
                fit_gpytorch_mll(mll)
                gp.eval()
        except Exception:
            fit_errors += 1
            for _ in range(slots_free):
                launch(t_now, SobolEngine(7, scramble=True, seed=900 + next_tid).draw(1).double()[0])
            continue
        last_gp = gp

        X_pend = torch.stack(list(pending.values()), dim=0) if pending else torch.empty((0, 7), dtype=torch.double)
        with warnings.catch_warnings(record=True) as w_acq:
            warnings.simplefilter("always")
            with torch.no_grad():
                _ = gp.posterior(X_obs[:1])
                Y_pend = gp.posterior(X_pend).mean.detach() if len(X_pend) > 0 else torch.empty((0, 1), dtype=torch.double)
            X_fant, Y_fant = X_pend, Y_pend
            best_f = Y_std.max()
            cands = []
            for _ in range(slots_free):
                gp_kb = gp.condition_on_observations(X_fant, Y_fant) if len(X_fant) > 0 else gp
                c, _ = optimize_acqf(
                    LogExpectedImprovement(model=gp_kb, best_f=best_f),
                    bounds=bounds,
                    q=1,
                    num_restarts=6,
                    raw_samples=128,
                )
                cands.append(c[0])
                with torch.no_grad():
                    y_c = gp_kb.posterior(c).mean.detach()
                X_fant = torch.cat([X_fant, c], dim=0)
                Y_fant = torch.cat([Y_fant, y_c], dim=0)
        bo_cpu_s += time.perf_counter() - t0
        acq_warnings += len(w_acq)
        for c in cands:
            launch(t_now, c.clamp(0.0, 1.0))

    # Final GP refit on ALL completed N trials (this is what we actually use post-sweep!)
    valid_indices = [i for i, f in enumerate(is_fail_list) if not f]
    best_obs_idx = min(valid_indices, key=lambda i: Y_raw_list[i])
    u_best_obs = X_obs_list[best_obs_idx]

    X_all = torch.stack(X_obs_list, dim=0)
    best_val = min(Y_raw_list[i] for i in valid_indices)
    if spec.cap_margin is not None:
        cap_val = best_val + spec.cap_margin
        fail_val = cap_val + 0.02
        y_proc = [fail_val if f else min(y, cap_val) for y, f in zip(Y_raw_list, is_fail_list)]
    else:
        fail_val = max(Y_raw_list[i] for i in valid_indices) + 0.05
        y_proc = [fail_val if f else y for y, f in zip(Y_raw_list, is_fail_list)]
    Y_raw = -torch.tensor(y_proc, dtype=torch.double).unsqueeze(-1)
    y_mean, y_std = Y_raw.mean(), Y_raw.std().clamp_min(1e-6)
    Y_std = (Y_raw - y_mean) / y_std

    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        final_gp = SingleTaskGP(X_all, Y_std)
        fit_gpytorch_mll(ExactMarginalLogLikelihood(final_gp.likelihood, final_gp))
        final_gp.eval()

        # Estimator 2: observed trial with best GP posterior mean (denoised observed)
        with torch.no_grad():
            obs_post_mean = final_gp.posterior(X_all[valid_indices]).mean.squeeze(-1)
        best_denoised_idx = valid_indices[int(torch.argmax(obs_post_mean))]
        u_best_denoised = X_obs_list[best_denoised_idx]

        # Estimator 3: continuous GP posterior mean minimizer
        u_gp_min, _ = optimize_acqf(
            PosteriorMean(model=final_gp),
            bounds=bounds,
            q=1,
            num_restarts=12,
            raw_samples=256,
        )
        u_gp_min = u_gp_min[0].clamp(0.0, 1.0)

        # Calibration check at u_gp_min
        post_at_min = final_gp.posterior(u_gp_min.unsqueeze(0))
        pred_mean_loss = float(-(post_at_min.mean.item() * float(y_std) + float(y_mean)))
        pred_std_loss = float(math.sqrt(max(post_at_min.variance.item(), 1e-12)) * float(y_std))

    ls = final_gp.covar_module.lengthscale.detach().squeeze().tolist()
    # Did ARD identify epsilon (dim 4) as the flattest (largest lengthscale)?
    eps_is_flattest = bool(ls[4] == max(ls))

    def metrics_for(u_hat: torch.Tensor) -> dict[str, Any]:
        regret = float(true_loss_fn(u_hat) - opt_loss)
        du = (u_hat - u_opt).abs()
        lr_ratio_err_pct = float((math.exp(abs(float(u_hat[0] - u_opt[0])) * LOG_LR_SPAN) - 1.0) * 100.0)
        return {
            "regret": regret,
            "lr_ratio_err_pct": lr_ratio_err_pct,
            "dim_err": [float(x) for x in du.tolist()],
            "active6_mean_err": float(du[[0, 1, 2, 3, 5, 6]].mean().item()),
            "core4_mean_err": float(du[[0, 1, 5, 6]].mean().item()),
        }

    m_obs = metrics_for(u_best_obs)
    m_den = metrics_for(u_best_denoised)
    m_gp = metrics_for(u_gp_min)
    true_at_gp = float(true_loss_fn(u_gp_min))
    ci95_covers = bool(abs(true_at_gp - pred_mean_loss) <= 1.96 * pred_std_loss + 1e-9)

    return {
        "scenario": spec.name,
        "seed": seed,
        "n_total": spec.n_total,
        "n_slots": spec.n_slots,
        "n_waves": n_waves,
        "n_fails": sum(is_fail_list),
        "fail_rate": sum(is_fail_list) / len(is_fail_list),
        "sim_wall_hours": t_end / 3600.0,
        "bo_cpu_s": bo_cpu_s,
        "fit_errors": fit_errors,
        "acq_warnings": acq_warnings,
        "eps_is_flattest": eps_is_flattest,
        "ci95_covers": ci95_covers,
        "ard_lengthscales": [round(x, 3) for x in ls],
        "best_obs": m_obs,
        "best_denoised": m_den,
        "gp_argmin": m_gp,
    }


def main() -> None:
    scenarios = [
        # 1. Sample-size power curve (64 slots, ideal #627-calibrated)
        ScenarioSpec("sobol_384", "sobol", 64, 384, noise_std=0.0003, landscape="ideal", n_seeds=4),
        ScenarioSpec("ideal_N192", "kb_logei", 64, 192, noise_std=0.0003, landscape="ideal", n_seeds=4),
        ScenarioSpec("ideal_N256", "kb_logei", 64, 256, noise_std=0.0003, landscape="ideal", n_seeds=4),
        ScenarioSpec("ideal_N384", "kb_logei", 64, 384, noise_std=0.0003, landscape="ideal", n_seeds=4),
        ScenarioSpec("ideal_N512", "kb_logei", 64, 512, noise_std=0.0003, landscape="ideal", n_seeds=4),
        # 2. Parallelism / staleness (128 slots vs 64 slots)
        ScenarioSpec("slots128_N384", "kb_logei", 128, 384, noise_std=0.0003, landscape="ideal", n_seeds=4),
        ScenarioSpec("slots128_N512", "kb_logei", 128, 512, noise_std=0.0003, landscape="ideal", n_seeds=4),
        ScenarioSpec("slots128_N640", "kb_logei", 128, 640, noise_std=0.0003, landscape="ideal", n_seeds=4),
        # 3. Noise degradation wall (at N=384, 64 slots)
        ScenarioSpec("noise_0.0010", "kb_logei", 64, 384, noise_std=0.0010, landscape="ideal", n_seeds=4),
        ScenarioSpec("noise_0.0025", "kb_logei", 64, 384, noise_std=0.0025, landscape="ideal", n_seeds=4),
        ScenarioSpec("noise_0.0050", "kb_logei", 64, 384, noise_std=0.0050, landscape="ideal", n_seeds=4),
        # 4. Unideal landscapes (at N=384, 64 slots)
        ScenarioSpec("strong_ridge", "kb_logei", 64, 384, noise_std=0.0003, landscape="strong_ridge", n_seeds=4),
        ScenarioSpec("edge_opt", "kb_logei", 64, 384, noise_std=0.0003, landscape="edge_opt", n_seeds=4),
        ScenarioSpec("heavy_fail_35pct", "kb_logei", 64, 384, noise_std=0.0003, landscape="heavy_fail", n_seeds=4),
        ScenarioSpec("bimodal", "kb_logei", 64, 384, noise_std=0.0003, landscape="bimodal", n_seeds=4),
        ScenarioSpec("shallow_dims", "kb_logei", 64, 384, noise_std=0.0003, landscape="shallow", n_seeds=4),
    ]

    tasks = [(sc, seed) for sc in scenarios for seed in range(sc.n_seeds)]
    t0 = time.perf_counter()
    print(f"Launching {len(tasks)} async 7D BoTorch sweeps across 10 workers...", flush=True)
    results: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as ex:
        for res in ex.map(run_single_sweep, tasks):
            results.append(res)
            if len(results) % 8 == 0 or len(results) == len(tasks):
                print(f"  completed {len(results)}/{len(tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    out_dir = Path(__file__).parent
    (out_dir / "power_results.json").write_text(json.dumps(results, indent=2))

    # Print clean summary table grouped by scenario
    print("\n" + "=" * 138)
    print(
        f"{'Scenario':18s} | {'N/sl':7s} | {'Wall':5s} | {'Fail':5s} | "
        f"{'Regret(obs)':11s} | {'Regret(GP)':10s} | {'LR err(obs)':11s} | {'LR err(GP)':10s} | "
        f"{'Core4(GP)':9s} | {'Act6(GP)':8s} | {'EpsFlat':7s} | {'Err/W':5s}"
    )
    print("-" * 138)
    by_name: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_name.setdefault(r["scenario"], []).append(r)

    summary_rows = []
    for sc in scenarios:
        rows = by_name[sc.name]
        med = lambda vals: float(np.median(vals))
        mx = lambda vals: float(np.max(vals))
        reg_obs = med([r["best_obs"]["regret"] for r in rows])
        reg_gp = med([r["gp_argmin"]["regret"] for r in rows])
        reg_gp_max = mx([r["gp_argmin"]["regret"] for r in rows])
        lr_obs = med([r["best_obs"]["lr_ratio_err_pct"] for r in rows])
        lr_gp = med([r["gp_argmin"]["lr_ratio_err_pct"] for r in rows])
        core4 = med([r["gp_argmin"]["core4_mean_err"] for r in rows])
        act6 = med([r["gp_argmin"]["active6_mean_err"] for r in rows])
        wall = med([r["sim_wall_hours"] for r in rows])
        fail = med([r["fail_rate"] for r in rows]) * 100.0
        eps_ok = f"{sum(r['eps_is_flattest'] for r in rows)}/{len(rows)}"
        ew = f"{sum(r['fit_errors'] for r in rows)}/{sum(r['acq_warnings'] for r in rows)}"
        dim_meds = [round(med([r["gp_argmin"]["dim_err"][d] for r in rows]), 3) for d in range(7)]
        print(
            f"{sc.name:18s} | {sc.n_total:3d}/{sc.n_slots:<3d} | {wall:4.1f}h | {fail:4.1f}% | "
            f"{reg_obs:11.5f} | {reg_gp:10.5f} | {lr_obs:9.1f}%  | {lr_gp:8.1f}%  | "
            f"{core4:9.3f} | {act6:8.3f} | {eps_ok:7s} | {ew:5s}"
        )
        summary_rows.append({
            "scenario": sc.name,
            "n_total": sc.n_total,
            "n_slots": sc.n_slots,
            "wall_h": round(wall, 2),
            "fail_pct": round(fail, 1),
            "regret_obs_med": round(reg_obs, 6),
            "regret_gp_med": round(reg_gp, 6),
            "regret_gp_max": round(reg_gp_max, 6),
            "lr_err_obs_med_pct": round(lr_obs, 2),
            "lr_err_gp_med_pct": round(lr_gp, 2),
            "core4_gp_med": round(core4, 4),
            "act6_gp_med": round(act6, 4),
            "dim_err_gp_med": dict(zip(DIM_NAMES, dim_meds)),
            "eps_flattest": eps_ok,
            "errors_warnings": ew,
        })
    print("=" * 138)
    print("\nPer-dimension median |u_hat - u*| using GP posterior argmin (unit cube [0,1]):")
    print(f"{'Scenario':18s} | " + " | ".join(f"{d:>6s}" for d in DIM_NAMES))
    print("-" * 82)
    for row in summary_rows:
        de = row["dim_err_gp_med"]
        print(f"{row['scenario']:18s} | " + " | ".join(f"{de[d]:6.3f}" for d in DIM_NAMES))

    (out_dir / "power_summary.json").write_text(json.dumps(summary_rows, indent=2))
    print(f"\nTotal runtime: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
