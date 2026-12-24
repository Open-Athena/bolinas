"""Decoupled BoTorch Outcome + Feasibility GP controller validated in Issue #638."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from botorch.acquisition import AcquisitionFunction
from botorch.acquisition.analytic import LogExpectedImprovement, PosteriorMean
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.model import Model
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood
from torch.quasirandom import SobolEngine

from scaling_fit.search_space import (
    SEARCH_DIM_NAMES,
    SEARCH_NDIM,
    Stage1Hyperparams,
    unit_to_params,
)

DEFAULT_CAP_MARGIN = 0.08
DEFAULT_MIN_FEASIBLE_PROB = 0.90
FLAT_EPSILON_SENSITIVITY_THRESHOLD = 0.0005


class FeasibleLogEI(AcquisitionFunction):
    """Analytic log(EI(x)) + log(P(valid | x)) using decoupled outcome and feasibility GPs."""

    def __init__(
        self,
        outcome_gp: Model,
        best_f: torch.Tensor,
        feas_gp: SingleTaskGP,
    ) -> None:
        super().__init__(model=outcome_gp)
        self.log_ei = LogExpectedImprovement(model=outcome_gp, best_f=best_f)
        self.feas_gp = feas_gp

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        lei = self.log_ei(X)
        post = self.feas_gp.posterior(X)
        mu = post.mean.squeeze(-1).squeeze(-1)
        std = post.variance.clamp_min(1e-6).sqrt().squeeze(-1).squeeze(-1)
        z = ((mu - 0.5) / std).clamp(-30.0, 30.0)
        p_valid = torch.special.ndtr(z)
        # Keep Kriging Believer from jumping into known failure cliffs when feasible EI shrinks.
        cliff_penalty = 1000.0 * (0.25 - p_valid).clamp_min(0.0)
        return lei + torch.special.log_ndtr(z) - cliff_penalty


class ConstrainedPosteriorMean(AcquisitionFunction):
    """Posterior mean of outcome GP with smooth barrier below P(valid | x) < min_feas_prob."""

    def __init__(
        self,
        outcome_gp: Model,
        feas_gp: SingleTaskGP | None,
        *,
        min_feas_prob: float = DEFAULT_MIN_FEASIBLE_PROB,
    ) -> None:
        super().__init__(model=outcome_gp)
        self.pm = PosteriorMean(model=outcome_gp)
        self.feas_gp = feas_gp
        self.min_feas_prob = float(min_feas_prob)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        val = self.pm(X)
        if self.feas_gp is None:
            return val
        post = self.feas_gp.posterior(X)
        mu = post.mean.squeeze(-1).squeeze(-1)
        std = post.variance.clamp_min(1e-6).sqrt().squeeze(-1).squeeze(-1)
        z = ((mu - 0.5) / std).clamp(-30.0, 30.0)
        p_valid = torch.special.ndtr(z)
        shortfall = (self.min_feas_prob - p_valid).clamp_min(0.0)
        # Strong penalty outside feasible region P(valid|x) >= min_feas_prob.
        return val - 100.0 * shortfall


def sobol_points(n: int, *, offset: int = 0, seed: int = 42) -> np.ndarray:
    """Generate deterministic scrambled Sobol points in [0, 1]^7."""
    if n <= 0:
        return np.empty((0, SEARCH_NDIM), dtype=np.float64)
    engine = SobolEngine(SEARCH_NDIM, scramble=True, seed=seed)
    if offset > 0:
        engine.fast_forward(offset)
    pts = engine.draw(n, dtype=torch.double).cpu().numpy()
    return np.clip(pts, 0.0, 1.0)


@dataclass
class DecoupledGpFit:
    """Fitted valid-only Outcome GP and optional binary Feasibility GP."""

    outcome_gp: SingleTaskGP
    feas_gp: SingleTaskGP | None
    y_mean: float
    y_std: float
    best_valid_loss: float
    cap_loss: float
    valid_indices: list[int]
    best_f: torch.Tensor
    lengthscales: dict[str, float]
    warnings_count: int

    def predict_loss_and_feas(
        self, X: np.ndarray | torch.Tensor
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (pred_loss_mean, pred_loss_std, pred_feas_prob) for X in [0, 1]^7."""
        x_t = (
            torch.as_tensor(X, dtype=torch.double)
            if not isinstance(X, torch.Tensor)
            else X.to(dtype=torch.double)
        )
        if x_t.ndim == 1:
            x_t = x_t.unsqueeze(0)
        with torch.no_grad():
            post = self.outcome_gp.posterior(x_t)
            z_mean = post.mean.squeeze(-1).cpu().numpy()
            z_std = post.variance.clamp_min(1e-12).sqrt().squeeze(-1).cpu().numpy()
            # Un-standardize from negated standardized loss back to nats.
            loss_mean = -(z_mean * self.y_std + self.y_mean)
            loss_std = z_std * self.y_std
            if self.feas_gp is not None:
                f_post = self.feas_gp.posterior(x_t)
                f_mu = f_post.mean.squeeze(-1)
                f_sd = f_post.variance.clamp_min(1e-6).sqrt().squeeze(-1)
                p_valid = (
                    torch.special.ndtr(((f_mu - 0.5) / f_sd).clamp(-30.0, 30.0))
                    .cpu()
                    .numpy()
                )
            else:
                p_valid = np.ones(len(x_t), dtype=np.float64)
        return loss_mean, loss_std, p_valid


def fit_decoupled_gps(
    X_all: np.ndarray,
    Y_raw: np.ndarray,
    is_fail: np.ndarray,
    *,
    cap_margin: float = DEFAULT_CAP_MARGIN,
) -> DecoupledGpFit:
    """Fit valid-only Outcome GP (capped at best+0.08, negated, manually standardized) + Feasibility GP."""
    x_np = np.asarray(X_all, dtype=np.float64)
    y_np = np.asarray(Y_raw, dtype=np.float64)
    fail_np = np.asarray(is_fail, dtype=bool)
    if x_np.ndim != 2 or x_np.shape[1] != SEARCH_NDIM:
        raise ValueError(f"Expected X_all shape (N, {SEARCH_NDIM}), got {x_np.shape}")
    if len(x_np) != len(y_np) or len(x_np) != len(fail_np):
        raise ValueError("X_all, Y_raw, and is_fail must have matching lengths")

    valid_idx = [
        i for i in range(len(y_np)) if (not fail_np[i]) and math.isfinite(float(y_np[i]))
    ]
    if len(valid_idx) < 4:
        raise ValueError(f"Need at least 4 valid observations to fit GP, got {len(valid_idx)}")

    best_valid = min(float(y_np[i]) for i in valid_idx)
    cap_loss = best_valid + float(cap_margin)

    x_all_t = torch.as_tensor(x_np, dtype=torch.double)
    x_fit_t = x_all_t[valid_idx]
    y_capped = np.asarray([min(float(y_np[i]), cap_loss) for i in valid_idx], dtype=np.float64)
    y_neg = -torch.as_tensor(y_capped, dtype=torch.double).unsqueeze(-1)
    y_mean = float(y_neg.mean().item())
    y_std = float(y_neg.std().clamp_min(1e-6).item())
    y_std_t = (y_neg - y_mean) / y_std

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        outcome_gp = SingleTaskGP(x_fit_t, y_std_t)
        fit_gpytorch_mll(ExactMarginalLogLikelihood(outcome_gp.likelihood, outcome_gp))
        outcome_gp.eval()

        feas_gp: SingleTaskGP | None = None
        if bool(np.any(fail_np)):
            y_feas = torch.as_tensor(
                [0.0 if f else 1.0 for f in fail_np], dtype=torch.double
            ).unsqueeze(-1)
            feas_gp = SingleTaskGP(x_all_t, y_feas)
            fit_gpytorch_mll(ExactMarginalLogLikelihood(feas_gp.likelihood, feas_gp))
            feas_gp.eval()

        # Prime GP caches once for fast flat Kriging Believer conditioning.
        with torch.no_grad():
            _ = outcome_gp.posterior(x_fit_t[:1])

    ls_raw = outcome_gp.covar_module.lengthscale.detach().squeeze().cpu().tolist()
    if isinstance(ls_raw, float):
        ls_list = [ls_raw] * SEARCH_NDIM
    else:
        ls_list = [float(v) for v in ls_raw]
    lengthscales = {
        name: ls_list[i] for i, name in enumerate(SEARCH_DIM_NAMES)
    }
    return DecoupledGpFit(
        outcome_gp=outcome_gp,
        feas_gp=feas_gp,
        y_mean=y_mean,
        y_std=y_std,
        best_valid_loss=best_valid,
        cap_loss=cap_loss,
        valid_indices=valid_idx,
        best_f=y_std_t.max().detach(),
        lengthscales=lengthscales,
        warnings_count=len(caught),
    )


def propose_kriging_believer_batch(
    fit: DecoupledGpFit,
    X_pending: np.ndarray,
    k: int,
    *,
    num_restarts: int = 8,
    raw_samples: int = 256,
    seed: int = 42,
) -> tuple[np.ndarray, int]:
    """Propose k new points in [0, 1]^7 via flat Kriging Believer + FeasibleLogEI."""
    if k <= 0:
        return np.empty((0, SEARCH_NDIM), dtype=np.float64), 0

    bounds = torch.stack(
        [
            torch.zeros(SEARCH_NDIM, dtype=torch.double),
            torch.ones(SEARCH_NDIM, dtype=torch.double),
        ]
    )
    x_pend_np = np.asarray(X_pending, dtype=np.float64)
    if x_pend_np.size == 0:
        x_fant = torch.empty((0, SEARCH_NDIM), dtype=torch.double)
        y_fant = torch.empty((0, 1), dtype=torch.double)
    else:
        x_fant = torch.as_tensor(x_pend_np.reshape(-1, SEARCH_NDIM), dtype=torch.double)
        with torch.no_grad():
            y_fant = fit.outcome_gp.posterior(x_fant).mean.detach()

    best_f_kb = fit.best_f.clone()
    if len(y_fant) > 0:
        best_f_kb = torch.maximum(best_f_kb, y_fant.max().detach())

    cands: list[np.ndarray] = []
    warn_count = 0
    prev_seed = torch.initial_seed()
    torch.manual_seed(seed)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(k):
                gp_kb = (
                    fit.outcome_gp.condition_on_observations(
                        x_fant, y_fant, noise=torch.full_like(y_fant, 1e-6)
                    )
                    if len(x_fant) > 0
                    else fit.outcome_gp
                )
                acqf: AcquisitionFunction = (
                    FeasibleLogEI(gp_kb, best_f_kb, fit.feas_gp)
                    if fit.feas_gp is not None
                    else LogExpectedImprovement(model=gp_kb, best_f=best_f_kb)
                )
                cand_t, _ = optimize_acqf(
                    acqf,
                    bounds=bounds,
                    q=1,
                    num_restarts=num_restarts,
                    raw_samples=raw_samples,
                )
                cand_clamped = cand_t.clamp(0.0, 1.0)
                cands.append(cand_clamped[0].detach().cpu().numpy())
                with torch.no_grad():
                    y_c = gp_kb.posterior(cand_clamped).mean.detach()
                x_fant = torch.cat([x_fant, cand_clamped], dim=0)
                y_fant = torch.cat([y_fant, y_c], dim=0)
                best_f_kb = torch.maximum(best_f_kb, y_c.max().detach())
            warn_count = len(caught)
    finally:
        torch.manual_seed(prev_seed)

    return np.asarray(cands, dtype=np.float64), warn_count


@dataclass(frozen=True)
class Stage1OptimumSummary:
    """Extracted Stage 1 optimum, cross-check, GP sensitivities, and epsilon flatness."""

    gp_optimum_u: tuple[float, ...]
    gp_optimum_params: Stage1Hyperparams
    gp_optimum_pred_loss: float
    gp_optimum_pred_std: float
    gp_optimum_feas_prob: float
    denoised_obs_index: int
    denoised_obs_u: tuple[float, ...]
    denoised_obs_params: Stage1Hyperparams
    denoised_obs_raw_loss: float
    denoised_obs_pred_loss: float
    raw_obs_index: int
    raw_obs_loss: float
    lengthscales: dict[str, float]
    slice_sensitivity_nats: dict[str, float]
    epsilon_slice_range_nats: float
    epsilon_is_flat: bool


def extract_stage1_optimum(
    fit: DecoupledGpFit,
    X_all: np.ndarray,
    Y_raw: np.ndarray,
    *,
    min_feas_prob: float = DEFAULT_MIN_FEASIBLE_PROB,
    num_restarts: int = 16,
    raw_samples: int = 512,
    seed: int = 42,
) -> Stage1OptimumSummary:
    """Extract constrained posterior-mean optimum (P(valid)>=0.90) and denoised observed best."""
    x_np = np.asarray(X_all, dtype=np.float64)
    y_np = np.asarray(Y_raw, dtype=np.float64)
    valid_idx = fit.valid_indices

    # Cross-check 1: best valid observed trial ranked by denoised GP posterior mean.
    valid_loss_mean, _, valid_feas = fit.predict_loss_and_feas(x_np[valid_idx])
    best_den_pos = int(np.argmin(valid_loss_mean))
    den_idx = valid_idx[best_den_pos]
    raw_idx = min(valid_idx, key=lambda i: float(y_np[i]))

    # Constrained continuous posterior-mean optimization: P(valid | x) >= min_feas_prob.
    bounds = torch.stack(
        [
            torch.zeros(SEARCH_NDIM, dtype=torch.double),
            torch.ones(SEARCH_NDIM, dtype=torch.double),
        ]
    )
    torch.manual_seed(seed)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        acqf = ConstrainedPosteriorMean(
            fit.outcome_gp, fit.feas_gp, min_feas_prob=min_feas_prob
        )
        u_opt_t, _ = optimize_acqf(
            acqf,
            bounds=bounds,
            q=1,
            num_restarts=num_restarts,
            raw_samples=raw_samples,
        )
    u_opt = u_opt_t[0].clamp(0.0, 1.0).detach().cpu().numpy()
    opt_mean, opt_std, opt_feas = fit.predict_loss_and_feas(u_opt)

    # Fallback check: if continuous optimum still fails feasibility constraint, pick best feasible valid observed.
    if float(opt_feas[0]) < min_feas_prob:
        feas_positions = [
            pos for pos, p in enumerate(valid_feas) if float(p) >= min_feas_prob
        ]
        if feas_positions:
            best_f_pos = min(feas_positions, key=lambda pos: float(valid_loss_mean[pos]))
            u_opt = x_np[valid_idx[best_f_pos]].copy()
            opt_mean, opt_std, opt_feas = fit.predict_loss_and_feas(u_opt)

    # 1D slice sensitivities at u_opt across [0, 1] for all 7 dimensions.
    grid = np.linspace(0.0, 1.0, 101, dtype=np.float64)
    slice_sensitivity: dict[str, float] = {}
    for dim_idx, name in enumerate(SEARCH_DIM_NAMES):
        pts = np.repeat(u_opt[None, :], len(grid), axis=0)
        pts[:, dim_idx] = grid
        s_loss, _, _ = fit.predict_loss_and_feas(pts)
        slice_sensitivity[name] = float(np.max(s_loss) - np.min(s_loss))

    eps_range = slice_sensitivity["epsilon"]
    return Stage1OptimumSummary(
        gp_optimum_u=tuple(float(x) for x in u_opt),
        gp_optimum_params=unit_to_params(u_opt),
        gp_optimum_pred_loss=float(opt_mean[0]),
        gp_optimum_pred_std=float(opt_std[0]),
        gp_optimum_feas_prob=float(opt_feas[0]),
        denoised_obs_index=den_idx,
        denoised_obs_u=tuple(float(x) for x in x_np[den_idx]),
        denoised_obs_params=unit_to_params(x_np[den_idx]),
        denoised_obs_raw_loss=float(y_np[den_idx]),
        denoised_obs_pred_loss=float(valid_loss_mean[best_den_pos]),
        raw_obs_index=raw_idx,
        raw_obs_loss=float(y_np[raw_idx]),
        lengthscales=dict(fit.lengthscales),
        slice_sensitivity_nats=slice_sensitivity,
        epsilon_slice_range_nats=eps_range,
        epsilon_is_flat=(eps_range < FLAT_EPSILON_SENSITIVITY_THRESHOLD),
    )


def summarize_gp_optimum_dict(summary: Stage1OptimumSummary) -> dict[str, Any]:
    """Serialize Stage1OptimumSummary to JSON-friendly dictionary."""
    from dataclasses import asdict

    d = asdict(summary)
    d["gp_optimum_u"] = list(summary.gp_optimum_u)
    d["denoised_obs_u"] = list(summary.denoised_obs_u)
    d["gp_optimum_params"]["adam_lr"] = summary.gp_optimum_params.adam_lr
    d["denoised_obs_params"]["adam_lr"] = summary.denoised_obs_params.adam_lr
    return d
