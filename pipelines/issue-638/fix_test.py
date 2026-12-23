"""Compare tighter cap (0.05) vs decoupled Outcome GP + Feasibility GP on hard landscapes."""

from __future__ import annotations

import concurrent.futures
import heapq
import math
import time
import warnings

import numpy as np
import torch
from botorch.acquisition.analytic import LogExpectedImprovement, PosteriorMean
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood
from torch.quasirandom import SobolEngine

from power_study import LOG_LR_SPAN, make_landscape, sample_u_opt


class FeasibleLogEI(torch.nn.Module):
    """Analytic log(EI(x)) + log(P(valid | x)) using a decoupled outcome GP and feasibility GP."""

    def __init__(self, outcome_gp, best_f, feas_gp):
        super().__init__()
        self.log_ei = LogExpectedImprovement(model=outcome_gp, best_f=best_f)
        self.feas_gp = feas_gp

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        lei = self.log_ei(X)
        post = self.feas_gp.posterior(X)
        mu = post.mean.squeeze(-1).squeeze(-1)
        std = post.variance.clamp_min(1e-6).sqrt().squeeze(-1).squeeze(-1)
        z = ((mu - 0.5) / std).clamp(-8.0, 8.0)
        return lei + torch.special.log_ndtr(z)


def run_variant(task):
    landscape, method, seed = task
    torch.set_num_threads(1)
    u_opt = sample_u_opt(landscape, seed)
    true_loss_fn, is_diverged_fn = make_landscape(landscape, u_opt)
    opt_loss = true_loss_fn(u_opt)

    n_slots, n_total, noise_std = 64, 384, 0.0003
    rng = torch.Generator().manual_seed(2026 + 97 * seed)
    sobol_pts = SobolEngine(7, scramble=True, seed=42 + 13 * seed).draw(64).double()
    bounds = torch.stack([torch.zeros(7, dtype=torch.double), torch.ones(7, dtype=torch.double)])

    X_obs_list, Y_raw_list, is_fail_list = [], [], []
    pending, events = {}, []
    next_tid = 0

    def launch(now_t, u):
        nonlocal next_tid
        tid = next_tid
        next_tid += 1
        tl = true_loss_fn(u)
        if is_diverged_fn(u, tl):
            loss = None
            dur = float(torch.empty((), dtype=torch.double).uniform_(300.0, 1200.0, generator=rng))
        else:
            loss = float(tl + float(torch.randn((), dtype=torch.double, generator=rng)) * noise_std)
            dur = 7200.0 * math.exp(0.08 * float(torch.randn((), dtype=torch.double, generator=rng)))
            # Step-time watchdog catches 2.5x slow nodes in ~10 min (600s) instead of waiting 5 hours
            if float(torch.rand((), dtype=torch.double, generator=rng)) < 0.10:
                dur = 600.0 + 7200.0
        pending[tid] = u
        heapq.heappush(events, (now_t + dur, tid, loss))

    for i in range(n_slots):
        launch(0.0, sobol_pts[i])

    t_end = 0.0
    fit_err = 0
    while events and len(X_obs_list) < n_total:
        t_now, tid, loss = heapq.heappop(events)
        t_end = t_now
        completed = [(tid, loss)]
        while (
            events
            and len(completed) < 16
            and events[0][0] <= t_now + 180.0
            and len(X_obs_list) + len(completed) < n_total
        ):
            _, tid2, loss2 = heapq.heappop(events)
            completed.append((tid2, loss2))
        for cid, closs in completed:
            X_obs_list.append(pending.pop(cid))
            Y_raw_list.append(float("nan") if closs is None else closs)
            is_fail_list.append(closs is None)

        valid_idx = [i for i, f in enumerate(is_fail_list) if not f]
        slots_free = min(n_slots - len(pending), n_total - next_tid)
        if slots_free <= 0:
            continue
        if len(valid_idx) < 16:
            for _ in range(slots_free):
                launch(t_now, SobolEngine(7, scramble=True, seed=500 + 31 * seed + next_tid).draw(1).double()[0])
            continue

        X_all = torch.stack(X_obs_list, dim=0)
        best_val = min(Y_raw_list[i] for i in valid_idx)
        X_pend = torch.stack(list(pending.values()), dim=0) if pending else torch.empty((0, 7), dtype=torch.double)

        try:
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                if method == "cap_0.05":
                    cap = best_val + 0.05
                    y_proc = [cap + 0.01 if f else min(y, cap) for y, f in zip(Y_raw_list, is_fail_list)]
                    X_fit = X_all
                    feas_gp = None
                else:
                    cap = best_val + 0.08
                    X_fit = X_all[valid_idx]
                    y_proc = [min(Y_raw_list[i], cap) for i in valid_idx]
                    if any(is_fail_list):
                        Y_feas = torch.tensor(
                            [0.0 if f else 1.0 for f in is_fail_list], dtype=torch.double
                        ).unsqueeze(-1)
                        feas_gp = SingleTaskGP(X_all, Y_feas)
                        fit_gpytorch_mll(ExactMarginalLogLikelihood(feas_gp.likelihood, feas_gp))
                        feas_gp.eval()
                    else:
                        feas_gp = None

                Y_raw = -torch.tensor(y_proc, dtype=torch.double).unsqueeze(-1)
                Y_std = (Y_raw - Y_raw.mean()) / Y_raw.std().clamp_min(1e-6)
                gp = SingleTaskGP(X_fit, Y_std)
                fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
                gp.eval()

                with torch.no_grad():
                    _ = gp.posterior(X_fit[:1])
                    Y_pend = (
                        gp.posterior(X_pend).mean.detach()
                        if len(X_pend) > 0
                        else torch.empty((0, 1), dtype=torch.double)
                    )
                X_fant, Y_fant = X_pend, Y_pend
                best_f = Y_std.max()
                cands = []
                for _ in range(slots_free):
                    gp_kb = gp.condition_on_observations(X_fant, Y_fant) if len(X_fant) > 0 else gp
                    acqf = (
                        FeasibleLogEI(gp_kb, best_f, feas_gp)
                        if feas_gp is not None
                        else LogExpectedImprovement(model=gp_kb, best_f=best_f)
                    )
                    c, _ = optimize_acqf(acqf, bounds=bounds, q=1, num_restarts=6, raw_samples=128)
                    cands.append(c[0])
                    with torch.no_grad():
                        y_c = gp_kb.posterior(c).mean.detach()
                    X_fant = torch.cat([X_fant, c], dim=0)
                    Y_fant = torch.cat([Y_fant, y_c], dim=0)
        except Exception:
            fit_err += 1
            cands = [SobolEngine(7, scramble=True, seed=900 + next_tid + k).draw(1).double()[0] for k in range(slots_free)]

        for c in cands:
            launch(t_now, c.clamp(0.0, 1.0))

    valid_idx = [i for i, f in enumerate(is_fail_list) if not f]
    best_obs_idx = min(valid_idx, key=lambda i: Y_raw_list[i])
    u_obs = X_obs_list[best_obs_idx]
    X_all = torch.stack(X_obs_list, dim=0)
    best_val = Y_raw_list[best_obs_idx]
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        if method == "cap_0.05":
            cap = best_val + 0.05
            X_fit = X_all
            y_proc = [cap + 0.01 if f else min(y, cap) for y, f in zip(Y_raw_list, is_fail_list)]
        else:
            cap = best_val + 0.08
            X_fit = X_all[valid_idx]
            y_proc = [min(Y_raw_list[i], cap) for i in valid_idx]
        Y_raw = -torch.tensor(y_proc, dtype=torch.double).unsqueeze(-1)
        Y_std = (Y_raw - Y_raw.mean()) / Y_raw.std().clamp_min(1e-6)
        final_gp = SingleTaskGP(X_fit, Y_std)
        fit_gpytorch_mll(ExactMarginalLogLikelihood(final_gp.likelihood, final_gp))
        final_gp.eval()
        with torch.no_grad():
            pm_valid = final_gp.posterior(X_all[valid_idx]).mean.squeeze(-1)
        u_den = X_obs_list[valid_idx[int(torch.argmax(pm_valid))]]
        u_gp, _ = optimize_acqf(PosteriorMean(model=final_gp), bounds=bounds, q=1, num_restarts=12, raw_samples=256)
        u_gp = u_gp[0].clamp(0.0, 1.0)
        ls = final_gp.covar_module.lengthscale.detach().squeeze().tolist()

    def m(u):
        du = (u - u_opt).abs()
        return {
            "regret": float(true_loss_fn(u) - opt_loss),
            "lr_pct": float((math.exp(abs(float(u[0] - u_opt[0])) * LOG_LR_SPAN) - 1.0) * 100.0),
            "act6": float(du[[0, 1, 2, 3, 5, 6]].mean().item()),
        }

    return {
        "landscape": landscape,
        "method": method,
        "seed": seed,
        "wall_h": t_end / 3600.0,
        "fail_pct": 100.0 * sum(is_fail_list) / len(is_fail_list),
        "eps_flat": bool(ls[4] == max(ls)),
        "fit_err": fit_err,
        "obs": m(u_obs),
        "den": m(u_den),
        "gp": m(u_gp),
    }


def main() -> None:
    tasks = [
        (land, meth, seed)
        for land in ("ideal", "heavy_fail", "bimodal", "strong_ridge")
        for meth in ("cap_0.05", "decoupled")
        for seed in range(4)
    ]
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=32) as ex:
        res = list(ex.map(run_variant, tasks))
    print(f"Finished {len(res)} runs in {time.perf_counter() - t0:.1f}s")
    hdr = (
        f"{'Landscape':14s} | {'Method':10s} | {'Wall':5s} | {'Fail':5s} | "
        f"{'Reg(obs)':9s} | {'Reg(den)':9s} | {'Reg(GP)':9s} | {'LR(obs)':7s} | "
        f"{'LR(GP)':7s} | {'Act6(GP)':8s} | {'Eps':3s} | {'Err':3s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for land in ("ideal", "heavy_fail", "bimodal", "strong_ridge"):
        for meth in ("cap_0.05", "decoupled"):
            rows = [r for r in res if r["landscape"] == land and r["method"] == meth]
            med = lambda fn: float(np.median([fn(r) for r in rows]))
            print(
                f"{land:14s} | {meth:10s} | {med(lambda r: r['wall_h']):4.1f}h | "
                f"{med(lambda r: r['fail_pct']):4.1f}% | "
                f"{med(lambda r: r['obs']['regret']):9.5f} | "
                f"{med(lambda r: r['den']['regret']):9.5f} | "
                f"{med(lambda r: r['gp']['regret']):9.5f} | "
                f"{med(lambda r: r['obs']['lr_pct']):6.1f}% | "
                f"{med(lambda r: r['gp']['lr_pct']):6.1f}% | "
                f"{med(lambda r: r['gp']['act6']):8.3f} | "
                f"{sum(r['eps_flat'] for r in rows)}/4 | "
                f"{sum(r['fit_err'] for r in rows):3d}"
            )


if __name__ == "__main__":
    main()
