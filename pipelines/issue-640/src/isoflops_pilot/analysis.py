"""Marin-inspired IsoFLOP analysis: Huber quadratics in log10(tokens) and direct power laws.

Reference: marin-community/marin/lib/marin/src/marin/scaling_laws/isoflop_analysis.py.
Key differences for Bi-Mamba-2 MoE:
- Uses exact analytic compute_flops() (never C = 6ND or C/(6D)).
- Uses direct power-law fits through empirical parabola minima (never the Chinchilla loss surface).
- Checks convexity (a > 0) and interiority (x_min < x* < x_max) explicitly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from marin_dna.models.bimamba_moe.flops import compute_flops
from marin_dna.models.bimamba_moe.scaling import ScalingHeuristic
from scipy.optimize import minimize


@dataclass(frozen=True)
class IsoFlopRecord:
    """One completed IsoFLOP training run record."""

    run_id: str
    budget_flops: float
    realized_flops: float
    hidden_size: int
    num_layers: int
    active_params: int
    total_params: int
    dense_equiv_params: float
    train_flops_per_token: int
    tokens: float
    loss_10_1: float
    loss_1_1: float
    global_batch_size: int
    wall_seconds: float
    mfu_percent: float
    peak_mem_gb: float
    label: str = "pilot_wsm"


@dataclass(frozen=True)
class ParabolaFit:
    """Quadratic fit L = a * log10(x)^2 + b * log10(x) + c for one (label, budget)."""

    label: str
    budget_flops: float
    x_field: str
    y_field: str
    a: float
    b: float
    c: float
    x_min: float
    x_max: float
    x_opt: float
    loss_opt: float
    is_convex: bool
    is_interior: bool
    n_points: int
    rmse: float
    f_train_opt: float
    d_opt_interp: float
    n_active_opt_interp: float
    n_total_opt_interp: float
    best_observed_d: int
    best_observed_tokens: float
    best_observed_loss: float


@dataclass(frozen=True)
class PowerLawFit:
    """Log-log OLS power law y = A * C^alpha."""

    y_name: str
    A: float
    alpha: float
    log10_A: float
    se_alpha: float
    se_log10_A: float
    r2: float
    rms_log10_err: float
    budgets: tuple[float, ...]

    def predict(self, C: float) -> float:
        return float(self.A * (float(C) ** self.alpha))


def robust_quad_logx(
    x: np.ndarray,
    y: np.ndarray,
    *,
    delta: float = 1.0,
) -> tuple[float, float, float]:
    """Fit Huber-robust quadratic y = a*u^2 + b*u + c where u = log10(x).

    Matches marin-community/marin/lib/marin/src/marin/scaling_laws/isoflop_analysis.py.
    """
    u = np.log10(np.asarray(x, dtype=np.float64))
    yv = np.asarray(y, dtype=np.float64)
    if len(u) < 3:
        raise ValueError(f"Need at least 3 points for quadratic fit, got {len(u)}")

    # Center u for numerical conditioning during BFGS, then transform coefficients back.
    u0 = float(np.mean(u))
    uc = u - u0
    init_c = np.polyfit(uc, yv, 2)

    X = np.column_stack([uc**2, uc, np.ones_like(uc)])

    def objective_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        r = X @ params - yv
        abs_r = np.abs(r)
        loss = np.where(abs_r <= delta, 0.5 * r**2, delta * (abs_r - 0.5 * delta))
        dloss_dr = np.where(abs_r <= delta, r, delta * np.sign(r))
        grad = X.T @ dloss_dr
        return float(np.sum(loss)), grad

    res = minimize(objective_and_grad, init_c, method="BFGS", jac=True, options={"gtol": 1e-12})
    ac, bc, cc = (float(res.x[0]), float(res.x[1]), float(res.x[2]))
    # Convert centered quadratic ac*(u-u0)^2 + bc*(u-u0) + cc to a*u^2 + b*u + c.
    a = ac
    b = bc - 2.0 * ac * u0
    c = ac * u0 * u0 - bc * u0 + cc
    return a, b, c


def interpolate_model_for_flops_per_token(f_train_target: float) -> tuple[float, float, float]:
    """Map an exact F_train/tok target to continuous (d*, N_active*, N_total*) on the 128-mult grid."""
    h = ScalingHeuristic()
    ds = list(range(128, 4097, 128))
    fs: list[float] = []
    n_acts: list[float] = []
    n_tots: list[float] = []
    for d in ds:
        spec = h.build_model_spec(d)
        fb = compute_flops(spec)
        fs.append(float(fb.train_flops_per_token))
        n_acts.append(float(fb.census.active_params))
        n_tots.append(float(fb.census.total_params))

    log_f = np.log10(np.asarray(fs))
    log_d = np.log10(np.asarray(ds, dtype=np.float64))
    log_na = np.log10(np.asarray(n_acts))
    log_nt = np.log10(np.asarray(n_tots))
    lt = math.log10(max(f_train_target, 1.0))

    d_interp = float(10.0 ** np.interp(lt, log_f, log_d))
    na_interp = float(10.0 ** np.interp(lt, log_f, log_na))
    nt_interp = float(10.0 ** np.interp(lt, log_f, log_nt))
    return d_interp, na_interp, nt_interp


def fit_isoflop_parabola(
    records: list[IsoFlopRecord],
    *,
    y_field: str = "loss_10_1",
    delta: float = 0.01,
) -> ParabolaFit:
    """Fit one IsoFLOP parabola in log10(tokens) for a single (label, budget) slice."""
    if len(records) < 3:
        raise ValueError(f"Need >= 3 records for IsoFLOP parabola, got {len(records)}")
    sub = sorted(records, key=lambda r: r.tokens)
    label = sub[0].label
    budget = float(sub[0].budget_flops)

    xs = np.asarray([r.tokens for r in sub], dtype=np.float64)
    ys = np.asarray([getattr(r, y_field) for r in sub], dtype=np.float64)
    a, b, c = robust_quad_logx(xs, ys, delta=delta)

    u = np.log10(xs)
    pred = a * u**2 + b * u + c
    rmse = float(np.sqrt(np.mean((ys - pred) ** 2)))

    is_convex = a > 0.0
    if is_convex:
        u_opt = -b / (2.0 * a)
        x_opt = float(10.0**u_opt)
        loss_opt = float(a * u_opt**2 + b * u_opt + c)
    else:
        best_i = int(np.argmin(ys))
        x_opt = float(xs[best_i])
        loss_opt = float(ys[best_i])

    x_min = float(xs.min())
    x_max = float(xs.max())
    is_interior = is_convex and (x_min < x_opt < x_max)

    # Exact analytic F_train*(C) = C / D*(C) (zero 6ND assumption)
    f_train_opt = budget / x_opt
    d_interp, na_interp, nt_interp = interpolate_model_for_flops_per_token(f_train_opt)

    best_rec = min(sub, key=lambda r: float(getattr(r, y_field)))
    return ParabolaFit(
        label=label,
        budget_flops=budget,
        x_field="tokens",
        y_field=y_field,
        a=a,
        b=b,
        c=c,
        x_min=x_min,
        x_max=x_max,
        x_opt=x_opt,
        loss_opt=loss_opt,
        is_convex=is_convex,
        is_interior=is_interior,
        n_points=len(sub),
        rmse=rmse,
        f_train_opt=f_train_opt,
        d_opt_interp=d_interp,
        n_active_opt_interp=na_interp,
        n_total_opt_interp=nt_interp,
        best_observed_d=best_rec.hidden_size,
        best_observed_tokens=best_rec.tokens,
        best_observed_loss=float(getattr(best_rec, y_field)),
    )


def fit_power_law(
    budgets: list[float] | np.ndarray,
    values: list[float] | np.ndarray,
    *,
    y_name: str,
) -> PowerLawFit:
    """Fit direct log10-log10 OLS power law y = A * C^alpha."""
    cs = np.asarray(budgets, dtype=np.float64)
    ys = np.asarray(values, dtype=np.float64)
    if len(cs) < 2:
        raise ValueError(f"Need >= 2 budgets to fit power law, got {len(cs)}")
    x = np.log10(cs)
    y = np.log10(ys)

    xm = float(np.mean(x))
    ym = float(np.mean(y))
    sxx = float(np.sum((x - xm) ** 2))
    alpha = float(np.sum((x - xm) * (y - ym)) / sxx)
    log10_A = float(ym - alpha * xm)
    pred = alpha * x + log10_A
    resid = y - pred
    rss = float(np.sum(resid**2))
    tss = float(np.sum((y - ym) ** 2))
    r2 = 1.0 - (rss / tss) if tss > 0 else 1.0
    rms_err = float(np.sqrt(np.mean(resid**2)))

    dof = len(x) - 2
    if dof > 0:
        s2 = rss / dof
        se_alpha = math.sqrt(s2 / sxx)
        se_log10_A = math.sqrt(s2 * (1.0 / len(x) + (xm * xm) / sxx))
    else:
        se_alpha = float("nan")
        se_log10_A = float("nan")

    return PowerLawFit(
        y_name=y_name,
        A=float(10.0**log10_A),
        alpha=alpha,
        log10_A=log10_A,
        se_alpha=se_alpha,
        se_log10_A=se_log10_A,
        r2=r2,
        rms_log10_err=rms_err,
        budgets=tuple(float(c) for c in cs),
    )


def evaluate_extrapolation_subset(
    minima_by_budget: dict[float, ParabolaFit],
    train_budgets: list[float],
    eval_budgets: list[float],
) -> dict[str, Any]:
    """Fit D*(C) and N_active*(C) on train_budgets and score predictions on eval_budgets."""
    t_fits = [minima_by_budget[b] for b in sorted(train_budgets)]
    d_law = fit_power_law([f.budget_flops for f in t_fits], [f.x_opt for f in t_fits], y_name="D*")
    n_law = fit_power_law(
        [f.budget_flops for f in t_fits],
        [f.n_active_opt_interp for f in t_fits],
        y_name="N_active*",
    )
    f_law = fit_power_law(
        [f.budget_flops for f in t_fits],
        [f.f_train_opt for f in t_fits],
        y_name="F_train*",
    )
    preds: dict[str, Any] = {}
    for b in sorted(eval_budgets):
        pred_d = d_law.predict(b)
        pred_na = n_law.predict(b)
        pred_f = f_law.predict(b)
        row: dict[str, Any] = {
            "pred_D": pred_d,
            "pred_N_active": pred_na,
            "pred_F_train": pred_f,
            "pred_d_width": interpolate_model_for_flops_per_token(pred_f)[0],
        }
        if b in minima_by_budget:
            emp = minima_by_budget[b]
            row["emp_D"] = emp.x_opt
            row["emp_N_active"] = emp.n_active_opt_interp
            row["D_ratio"] = pred_d / emp.x_opt
            row["D_rel_err"] = (pred_d - emp.x_opt) / emp.x_opt
            # Evaluate loss penalty of predicted D* on empirical parabola at budget b
            u_pred = math.log10(pred_d)
            loss_at_pred = emp.a * u_pred**2 + emp.b * u_pred + emp.c
            row["regret_mnats"] = (loss_at_pred - emp.loss_opt) * 1000.0
        preds[f"{b:.1e}"] = row
    return {
        "train_budgets": [f"{b:.1e}" for b in sorted(train_budgets)],
        "D_law": {"A": d_law.A, "alpha": d_law.alpha, "se_alpha": d_law.se_alpha, "r2": d_law.r2},
        "N_active_law": {
            "A": n_law.A,
            "alpha": n_law.alpha,
            "se_alpha": n_law.se_alpha,
            "r2": n_law.r2,
        },
        "F_train_law": {
            "A": f_law.A,
            "alpha": f_law.alpha,
            "se_alpha": f_law.se_alpha,
            "r2": f_law.r2,
        },
        "predictions": preds,
    }
