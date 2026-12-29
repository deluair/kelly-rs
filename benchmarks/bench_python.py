#!/usr/bin/env python3
"""Independent vectorized Python/NumPy/SciPy/scikit-learn oracle & benchmark for kelly-rs.

Implements:
  - Sample covariance (ddof=1, ddof=0)
  - Ledoit-Wolf shrinkage toward scaled identity (sklearn.covariance.LedoitWolf)
  - Oracle Approximating Shrinkage (sklearn.covariance.OAS)
  - Ledoit-Wolf constant-correlation shrinkage (Ledoit & Wolf 2004b)
  - Equal Risk Contribution (Spinu 2013 log-barrier via scipy.optimize.minimize)
  - Hierarchical Risk Parity (scipy.cluster.hierarchy.linkage, quasi-diag, recursive bisection)
  - Fractional Kelly (Quadratic & Exact Empirical CRRA via scipy.optimize.minimize)
  - Purged Walk-Forward Backtest (rolling, LW-CC, ERC, mark-to-market drift, TC, PSR/DSR)

Supports:
  --dataset <name> --input <csv> --periods-per-year <float> --mode <parity|bench|both>
  --runs <int> --parity-output <json> --output <json>
With no arguments, runs parity + bench on parity.csv, scale.csv, and empirical.csv (if present)
and writes benchmarks/python_results.json.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import pdist, squareform
from scipy.stats import norm
from sklearn.covariance import LedoitWolf

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "benchmarks" / "data"
DEFAULT_OUT = REPO_ROOT / "benchmarks" / "python_results.json"
EULER_MASCHERONI = 0.5772156649015329


def peak_rss_mb() -> float:
    """Return process peak resident set size in MiB across macOS and Linux."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru) / (1024.0 * 1024.0)
    return float(ru) / 1024.0


def load_panel(path: Path) -> tuple[list[str], list[str], np.ndarray, np.ndarray | None]:
    """Load wide return CSV matching kelly-cli auto-detection rules."""
    df = pd.read_csv(path)
    date_col: str | None = None
    for col in df.columns:
        if col.strip().lower() in {
            "date",
            "obs_date",
            "timestamp",
            "time",
            "period",
            "t",
            "index",
            "",
        }:
            date_col = col
            break

    rf_col: str | None = None
    for col in df.columns:
        if col == date_col:
            continue
        if col.strip().lower() in {"rf", "risk_free", "risk_free_rate"}:
            rf_col = col
            break

    asset_cols = [c for c in df.columns if c not in {date_col, rf_col}]
    # Drop any row containing NaN in assets or rf (matching MissingPolicy::DropRow)
    keep_cols = list(asset_cols) + ([rf_col] if rf_col is not None else [])
    df = df.dropna(subset=keep_cols).reset_index(drop=True)

    dates = df[date_col].astype(str).tolist() if date_col is not None else [str(i) for i in range(len(df))]
    rf = df[rf_col].to_numpy(dtype=np.float64, copy=True) if rf_col is not None else None
    returns = df[asset_cols].to_numpy(dtype=np.float64, copy=True)
    return dates, asset_cols, returns, rf


def cov_summary(mean: np.ndarray, cov: np.ndarray, n_obs: int, estimator: str, shrinkage: float | None) -> dict[str, Any]:
    cov_sym = 0.5 * (cov + cov.T)
    diag = np.diag(cov_sym)
    vols = np.sqrt(np.maximum(0.0, diag))
    return {
        "estimator": estimator,
        "n_observations": int(n_obs),
        "n_assets": int(cov_sym.shape[0]),
        "shrinkage_intensity": None if shrinkage is None else float(shrinkage),
        "trace": float(np.trace(cov_sym)),
        "frobenius_norm_sq": float(np.sum(cov_sym * cov_sym)),
        "mean": mean.tolist(),
        "volatilities": vols.tolist(),
        "diag_variances": diag.tolist(),
    }


def est_sample_cov(returns: np.ndarray, ddof: int) -> tuple[np.ndarray, np.ndarray, float | None]:
    mean = returns.mean(axis=0)
    x = returns - mean
    cov = (x.T @ x) / float(returns.shape[0] - ddof)
    cov = 0.5 * (cov + cov.T)
    return mean, cov, None


def est_lw_identity(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    model = LedoitWolf(store_precision=False, assume_centered=False)
    model.fit(returns)
    cov = 0.5 * (model.covariance_ + model.covariance_.T)
    return model.location_.copy(), cov, float(model.shrinkage_)


def est_oas(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact Chen, Wiesel, Eldar & Hero (2010, IEEE TSP) Eq. (23) OAS estimator.

    Note: `sklearn.covariance.OAS` explicitly documents omitting the finite-dimension
    `2 / p` terms multiplying `tr(S^2)` in Eq. (23), introducing O(1e-4) bias at p=19..30.
    This reference implements Eq. (23) verbatim using MLE covariance (`ddof=0`).
    """
    t, n = returns.shape
    mean = returns.mean(axis=0)
    x = returns - mean
    s = (x.T @ x) / float(t)
    s = 0.5 * (s + s.T)
    tr_s = float(np.trace(s))
    tr_s2 = float(np.sum(s * s))
    mu = tr_s / float(n)
    # Direct ||S - mu * I_N||_F^2 avoids cancellation when S is near-spherical
    diff = s.copy()
    diff[np.diag_indices(n)] -= mu
    denom_core = float(np.sum(diff * diff))
    if n == 1 or denom_core <= 0.0:
        delta = 1.0
    else:
        num = (1.0 - 2.0 / float(n)) * tr_s2 + tr_s * tr_s
        denom = (float(t) + 1.0 - 2.0 / float(n)) * denom_core
        delta = 1.0 if denom <= 0.0 else float(np.clip(num / denom, 0.0, 1.0))
    cov = delta * mu * np.eye(n) + (1.0 - delta) * s
    cov = 0.5 * (cov + cov.T)
    return mean, cov, delta


def est_lw_constant_corr(returns: np.ndarray, ddof: int = 1) -> tuple[np.ndarray, np.ndarray, float]:
    """Ledoit & Wolf (2004b) constant-correlation linear shrinkage estimator."""
    t, n = returns.shape
    t_div = float(t - ddof)
    mean = returns.mean(axis=0)
    x = returns - mean
    s = (x.T @ x) / t_div
    s = 0.5 * (s + s.T)

    diag = np.diag(s)
    s_sqrt = np.sqrt(diag)
    if n == 1:
        return mean, s, 0.0

    corr = np.clip(s / np.outer(s_sqrt, s_sqrt), -1.0, 1.0)
    iu = np.triu_indices(n, k=1)
    r_bar = float(np.sum(corr[iu]) * 2.0 / (n * (n - 1)))

    target = r_bar * np.outer(s_sqrt, s_sqrt)
    np.fill_diagonal(target, diag)
    gamma_hat = float(np.sum((target - s) ** 2))

    y = x * x
    z = y * x
    c_factor = 2.0 - float(t) / t_div
    pi_mat = (y.T @ y) / t_div - c_factor * (s * s)
    pi_hat = float(np.sum(pi_mat))

    # theta_{ii, ij} = (1 / t_div) * (Z^T X)_{ij} - c_factor * s_ii * s_ij
    theta_ii_ij = (z.T @ x) / t_div - c_factor * (diag[:, None] * s)
    ratio = s_sqrt[None, :] / s_sqrt[:, None]
    term = ratio * theta_ii_ij + (1.0 / ratio) * theta_ii_ij.T
    np.fill_diagonal(term, 0.0)
    rho_hat = float(np.trace(pi_mat) + 0.5 * r_bar * np.sum(term))

    if gamma_hat <= 0.0:
        delta = 0.0
    else:
        kappa_hat = (pi_hat - rho_hat) / gamma_hat
        delta = float(np.clip(kappa_hat / t_div, 0.0, 1.0))

    cov = delta * target + (1.0 - delta) * s
    cov = 0.5 * (cov + cov.T)
    return mean, cov, delta


def euler_risk_decomp(cov: np.ndarray, weights: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    sw = cov @ weights
    var_p = float(weights @ sw)
    vol_p = math.sqrt(max(0.0, var_p))
    mrc = sw / vol_p
    rc = weights * mrc
    rel_rc = (weights * sw) / var_p
    return vol_p, mrc, rc, rel_rc


def solve_erc_scipy(
    cov: np.ndarray,
    budgets: np.ndarray | None = None,
    rc_tol: float = 1e-12,
    grad_tol: float = 1e-12,
) -> dict[str, Any]:
    """Solve Spinu (2013) convex risk-budgeting problem via SciPy optimize."""
    n = cov.shape[0]
    sigma = 0.5 * (cov + cov.T)
    b = np.full(n, 1.0 / n, dtype=np.float64) if budgets is None else np.asarray(budgets, dtype=np.float64)
    b = b / b.sum()

    if n == 1:
        vol = math.sqrt(float(sigma[0, 0]))
        return {
            "weights": [1.0],
            "marginal_risk_contributions": [vol],
            "risk_contributions": [vol],
            "relative_risk_contributions": [1.0],
            "portfolio_volatility": vol,
            "max_rc_error": 0.0,
            "grad_norm_inf": 0.0,
            "iterations": 0,
            "converged": True,
        }

    # Diagonal-exact warm start matching Spinu (2013)
    v = np.sqrt(b / np.diag(sigma))
    y0 = v / math.sqrt(float(v @ sigma @ v))

    # Optimize unconstrained log-coordinates theta = log(y) with L-BFGS-B first? No,
    # trust-ncg directly on strictly convex Spinu y-objective with exact Hessian gives
    # machine-precision quadratic convergence! To protect strict positivity inside trust-ncg,
    # optimize phi(y) via trust-constr or L-BFGS-B with exact gradient, followed by exact
    # Newton-CG/trust-ncg polish if needed.
    bounds = [(1e-15, None)] * n

    def obj_and_grad(y: np.ndarray) -> tuple[float, np.ndarray]:
        sy = sigma @ y
        val = 0.5 * float(y @ sy) - float(b @ np.log(y))
        grad = sy - b / y
        return val, grad

    def hess(y: np.ndarray) -> np.ndarray:
        return sigma + np.diag(b / (y * y))

    # Primary solver: scipy.optimize.minimize with L-BFGS-B (vectorized BLAS)
    res = minimize(
        obj_and_grad,
        y0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"ftol": 0.0, "gtol": 1e-12, "maxiter": 2000},
    )
    y = res.x.copy()
    iters = int(res.nit)

    def check_res(yv: np.ndarray) -> tuple[float, float, float]:
        sy = sigma @ yv
        g_inf = float(np.max(np.abs(sy - b / yv)))
        sy_inf = max(float(np.max(np.abs(sy))), 1e-15)
        denom = float(yv @ sy)
        rc_err = float(np.max(np.abs((yv * sy) / denom - b)))
        return rc_err, g_inf, g_inf / sy_inf

    rc_err, g_inf, rel_g = check_res(y)
    # If L-BFGS-B did not hit 1e-12 (e.g., ill-conditioned 200-asset matrix), polish with exact trust-ncg
    if rc_err > rc_tol or rel_g > grad_tol:
        def obj_and_grad_safe(yv: np.ndarray) -> tuple[float, np.ndarray]:
            if np.any(yv <= 0.0):
                return math.inf, np.zeros_like(yv)
            return obj_and_grad(yv)

        res2 = minimize(
            obj_and_grad_safe,
            y,
            method="trust-ncg",
            jac=True,
            hess=hess,
            options={"gtol": 1e-13, "maxiter": 100},
        )
        if np.all(res2.x > 0.0) and np.all(np.isfinite(res2.x)):
            rc2, g2, rg2 = check_res(res2.x)
            if max(rc2, rg2) < max(rc_err, rel_g):
                y = res2.x.copy()
                rc_err, g_inf, rel_g = rc2, g2, rg2
                iters += int(res2.nit)

    # Extra safeguard: exact damped Newton polish from strictly positive y when still above tolerance
    if rc_err > rc_tol or rel_g > grad_tol:
        for _ in range(30):
            sy = sigma @ y
            g = sy - b / y
            rc_err, g_inf, rel_g = check_res(y)
            if rc_err <= rc_tol and rel_g <= grad_tol:
                break
            h = sigma + np.diag(b / (y * y))
            dy = np.linalg.solve(h, -g)
            neg = dy < 0.0
            alpha = 1.0
            if np.any(neg):
                alpha = min(1.0, 0.99 * float(np.min(-y[neg] / dy[neg])))
            phi0 = 0.5 * float(y @ sy) - float(b @ np.log(y))
            dir_d = float(g @ dy)
            accepted = False
            for _ in range(60):
                yt = y + alpha * dy
                if np.all(yt > 0.0):
                    phit = 0.5 * float(yt @ sigma @ yt) - float(b @ np.log(yt))
                    rc_t, _g_t, rg_t = check_res(yt)
                    # Accept either Armijo decrease or strict KKT/RC residual drop near float64 floor
                    if phit <= phi0 + 1e-4 * alpha * dir_d or max(rc_t, rg_t) < max(rc_err, rel_g):
                        y = yt
                        accepted = True
                        break
                alpha *= 0.5
            iters += 1
            if not accepted:
                break
        rc_err, g_inf, rel_g = check_res(y)

    w = y / np.sum(y)
    vol_p, mrc, rc, rel_rc = euler_risk_decomp(sigma, w)
    return {
        "weights": w.tolist(),
        "marginal_risk_contributions": mrc.tolist(),
        "risk_contributions": rc.tolist(),
        "relative_risk_contributions": rel_rc.tolist(),
        "portfolio_volatility": float(vol_p),
        "max_rc_error": float(rc_err),
        "grad_norm_inf": float(g_inf),
        "iterations": iters,
        "converged": bool(rc_err <= rc_tol and rel_g <= grad_tol),
    }


def solve_hrp_scipy(cov: np.ndarray, linkage_method: str = "single", metric: str = "euclidean") -> dict[str, Any]:
    """Hierarchical Risk Parity using scipy.cluster.hierarchy.linkage."""
    sigma = 0.5 * (cov + cov.T)
    n = sigma.shape[0]
    if n == 1:
        vol = math.sqrt(float(sigma[0, 0]))
        return {
            "weights": [1.0],
            "seriation_order": [0],
            "portfolio_volatility": vol,
            "risk_contributions": [vol],
            "relative_risk_contributions": [1.0],
            "linkage_distances": [],
        }

    vols = np.sqrt(np.diag(sigma))
    corr = np.clip(sigma / np.outer(vols, vols), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    base_dist = np.sqrt(np.maximum(0.0, 0.5 * (1.0 - corr)))
    np.fill_diagonal(base_dist, 0.0)

    if metric == "euclidean":
        # Matches Lopez de Prado (2016) Eq. 2: Euclidean distance-of-distances across rows of D
        # Compute condensed pdist explicitly to avoid SciPy's ClusterWarning on hollow symmetric input
        z = linkage(pdist(base_dist, metric="euclidean"), method=linkage_method)
    elif metric == "angular":
        # Matches condensed angular distance squareform(D)
        condensed = squareform(base_dist, checks=False)
        z = linkage(condensed, method=linkage_method)
    else:
        raise ValueError(f"Unknown HRP metric: {metric}")

    order = [int(i) for i in leaves_list(z)]

    # Recursive bisection with inverse-variance subcluster weights
    weights = np.ones(n, dtype=np.float64)
    clusters = [order]
    while clusters:
        next_clusters: list[list[int]] = []
        for c in clusters:
            if len(c) <= 1:
                continue
            mid = len(c) // 2
            left = c[:mid]
            right = c[mid:]

            cov_l = sigma[np.ix_(left, left)]
            ivp_l = 1.0 / np.diag(cov_l)
            ivp_l /= np.sum(ivp_l)
            var_l = float(ivp_l @ cov_l @ ivp_l)

            cov_r = sigma[np.ix_(right, right)]
            ivp_r = 1.0 / np.diag(cov_r)
            ivp_r /= np.sum(ivp_r)
            var_r = float(ivp_r @ cov_r @ ivp_r)

            alpha = var_r / (var_l + var_r)
            weights[left] *= alpha
            weights[right] *= 1.0 - alpha

            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters

    vol_p, _mrc, rc, rel_rc = euler_risk_decomp(sigma, weights)
    return {
        "weights": weights.tolist(),
        "seriation_order": order,
        "portfolio_volatility": float(vol_p),
        "risk_contributions": rc.tolist(),
        "relative_risk_contributions": rel_rc.tolist(),
        "linkage_distances": z[:, 2].tolist(),
    }


def _project_box_simplex_with_lam(
    z: np.ndarray, lo: np.ndarray, hi: np.ndarray, target: float
) -> tuple[np.ndarray, float]:
    """Exact Euclidean projection onto {w : lo <= w <= hi, sum(w) = target}, returning (w, lam)."""
    low_lam = float(np.min(z - hi))
    high_lam = float(np.max(z - lo))
    eps = np.finfo(np.float64).eps
    for _ in range(100):
        mid = 0.5 * (low_lam + high_lam)
        val = float(np.sum(np.clip(z - mid, lo, hi))) - target
        if val > 0.0:
            low_lam = mid
        else:
            high_lam = mid
        if high_lam - low_lam <= 4.0 * eps * max(abs(mid), 1e-30):
            break
    lam = 0.5 * (low_lam + high_lam)
    return np.clip(z - lam, lo, hi), lam


def _project_box_simplex(z: np.ndarray, lo: np.ndarray, hi: np.ndarray, target: float) -> np.ndarray:
    """Exact Euclidean projection onto {w : lo <= w <= hi, sum(w) = target}."""
    w, _lam = _project_box_simplex_with_lam(z, lo, hi, target)
    return w


def _project_box_capped_with_lam(
    z: np.ndarray, lo: np.ndarray, hi: np.ndarray, max_sum: float
) -> tuple[np.ndarray, float]:
    v = np.clip(z, lo, hi)
    if float(np.sum(v)) <= max_sum:
        return v, 0.0
    w, lam = _project_box_simplex_with_lam(z, lo, hi, max_sum)
    return w, max(0.0, lam)


def _project_box_capped(z: np.ndarray, lo: np.ndarray, hi: np.ndarray, max_sum: float) -> np.ndarray:
    w, _lam = _project_box_capped_with_lam(z, lo, hi, max_sum)
    return w


def _projected_newton_kelly(
    w0: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    budget_kind: str,
    budget_val: float,
    eval_f_g_h,
    eval_f_only,
    kkt_tol: float = 1e-12,
    max_iter: int = 500,
) -> tuple[np.ndarray, float, int, bool]:
    """Independent reference projected Newton solver using NumPy/SciPy linear algebra."""
    n = len(w0)
    w = w0.copy()

    def project_with_lam(z: np.ndarray) -> tuple[np.ndarray, float]:
        if budget_kind == "box":
            return np.clip(z, lo, hi), 0.0
        if budget_kind == "eq":
            return _project_box_simplex_with_lam(z, lo, hi, budget_val)
        return _project_box_capped_with_lam(z, lo, hi, budget_val)

    def project(z: np.ndarray) -> np.ndarray:
        return project_with_lam(z)[0]

    prev_w: np.ndarray | None = None
    prev_g: np.ndarray | None = None
    last_kkt = math.inf
    iters = 0

    for it in range(max_iter + 1):
        f_cur, g, h = eval_f_g_h(w)
        w_pg, lam_proj = project_with_lam(w - g)
        diff = w - w_pg
        r_inf = float(np.max(np.abs(diff)))
        last_kkt = r_inf
        if r_inf <= kkt_tol:
            return w, r_inf, it, True
        if it == max_iter:
            iters = max_iter
            break
        iters = it + 1

        eps_k = min(1e-8, float(np.linalg.norm(diff)))
        eq_active = budget_kind == "eq"
        if budget_kind == "cap" and float(np.sum(w)) >= budget_val - eps_k:
            eq_active = lam_proj > 0.0

        d = np.zeros(n, dtype=np.float64)
        have_dir = False
        if not eq_active:
            bind_lo = (w <= lo + eps_k) & (g > 0.0)
            bind_hi = (w >= hi - eps_k) & (g < 0.0)
            bind = bind_lo | bind_hi
            free = np.flatnonzero(~bind)
            if bind.any():
                d[bind] = -g[bind] / np.maximum(np.diag(h)[bind], 1e-12)
            if len(free) > 0:
                hf = h[np.ix_(free, free)]
                try:
                    d[free] = np.linalg.solve(hf, -g[free])
                except np.linalg.LinAlgError:
                    d[free] = np.linalg.solve(hf + 1e-10 * np.eye(len(free)), -g[free])
                have_dir = float(np.max(np.abs(d[free]))) > 1e-15
        else:
            interior = (w > lo + eps_k) & (w < hi - eps_k)
            nu_hat = float(-np.mean(g[interior])) if np.any(interior) else lam_proj
            gt = g + nu_hat
            bind = ((w <= lo + eps_k) & (gt > 0.0)) | ((w >= hi - eps_k) & (gt < 0.0))
            free = np.flatnonzero(~bind)
            if len(free) >= 2:
                hf = h[np.ix_(free, free)]
                ones = np.ones(len(free), dtype=np.float64)
                try:
                    u = np.linalg.solve(hf, g[free])
                    v = np.linalg.solve(hf, ones)
                except np.linalg.LinAlgError:
                    hf_reg = hf + 1e-10 * np.eye(len(free))
                    u = np.linalg.solve(hf_reg, g[free])
                    v = np.linalg.solve(hf_reg, ones)
                sv = float(np.sum(v))
                if sv > 0.0 and math.isfinite(sv):
                    d_nu = -float(np.sum(u)) / sv
                    step_f = -(u + d_nu * v)
                    d[free] = step_f
                    have_dir = float(np.max(np.abs(step_f))) > 1e-14

        stepped = False
        w_next = w
        if have_dir:
            alpha = 1.0
            for _ in range(50):
                wt = project(w + alpha * d)
                s = wt - w
                directional = float(g @ s)
                if float(np.max(np.abs(s))) > 0.0 and directional < 0.0:
                    ft = eval_f_only(wt)
                    if ft is not None:
                        if ft <= f_cur + 1e-4 * directional:
                            w_next = wt
                            stepped = True
                            break
                        # Near float64 objective floor, accept strict KKT residual drop
                        if ft <= f_cur + 1e-14 * (1.0 + abs(f_cur)):
                            _, gt, _ = eval_f_g_h(wt)
                            rt = float(np.max(np.abs(wt - project(wt - gt))))
                            if rt <= kkt_tol or rt < 0.95 * r_inf:
                                w_next = wt
                                stepped = True
                                break
                alpha *= 0.5

        if not stepped:
            if prev_w is not None and prev_g is not None:
                sw = w - prev_w
                yg = g - prev_g
                sy = float(sw @ yg)
                ss = float(sw @ sw)
                gamma_bb = float(np.clip(ss / sy, 1e-8, 1e6)) if (sy > 1e-18 and ss > 0.0) else 1.0
            else:
                avg_diag = max(float(np.mean(np.diag(h))), 1e-8)
                gamma_bb = float(np.clip(1.0 / avg_diag, 1e-8, 1e6))
            step_len = gamma_bb
            for _ in range(60):
                wt = project(w - step_len * g)
                s = wt - w
                directional = float(g @ s)
                if float(np.max(np.abs(s))) > 0.0 and directional < 0.0:
                    ft = eval_f_only(wt)
                    if ft is not None and ft <= f_cur + 1e-4 * directional:
                        w_next = wt
                        stepped = True
                        break
                step_len *= 0.5

        if not stepped:
            break
        prev_w = w
        prev_g = g
        w = w_next

    return w, last_kkt, iters, last_kkt <= kkt_tol


def solve_kelly_quadratic_scipy(
    mean: np.ndarray,
    cov: np.ndarray,
    fraction: float,
    rf: float,
    mode: str = "simplex",
    upper_cap: float | None = None,
    kkt_tol: float = 1e-12,
    use_slsqp_oracle: bool = False,
) -> dict[str, Any]:
    """Fractional Kelly quadratic log-growth maximization.

    Uses exact vectorized NumPy/SciPy active-set Projected Newton (matching the exact
    second-order algorithm used in Rust, R, and Stata benchmarks). When `use_slsqp_oracle=True`
    (used in parity mode for N <= 50), initializes from independent `scipy.optimize.minimize`
    SLSQP before polishing to `kkt_tol`.
    """
    n = len(mean)
    sigma = 0.5 * (cov + cov.T)
    mu_ex = mean - rf
    inv_k = 1.0 / fraction

    if mode == "unconstrained":
        w = fraction * np.linalg.solve(sigma, mu_ex)
        g = inv_k * (sigma @ w) - mu_ex
        kkt = float(np.max(np.abs(g)))
        iters = 1
        converged = kkt <= kkt_tol
    else:
        lo = np.zeros(n, dtype=np.float64)
        hi = np.ones(n, dtype=np.float64) if upper_cap is None else np.full(n, upper_cap, dtype=np.float64)
        w0 = np.full(n, 1.0 / n) if mode == "simplex" else np.zeros(n)
        budget_kind = "eq" if mode == "simplex" else "cap"
        h_const = inv_k * sigma

        def obj_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            sw = sigma @ w
            f = -rf - float(w @ mu_ex) + 0.5 * inv_k * float(w @ sw)
            g = inv_k * sw - mu_ex
            return f, g

        def eval_f_g_h(wv: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
            f, g = obj_grad(wv)
            return f, g, h_const

        def eval_f_only(wv: np.ndarray) -> float | None:
            f = -rf - float(wv @ mu_ex) + 0.5 * inv_k * float(wv @ sigma @ wv)
            return f if math.isfinite(f) else None

        if use_slsqp_oracle:
            cons = (
                {"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(n)}
                if mode == "simplex"
                else {"type": "ineq", "fun": lambda w: 1.0 - np.sum(w), "jac": lambda w: -np.ones(n)}
            )
            res = minimize(
                obj_grad,
                w0,
                method="SLSQP",
                jac=True,
                bounds=list(zip(lo.tolist(), hi.tolist())),
                constraints=[cons],
                options={"ftol": 1e-15, "maxiter": 1000},
            )
            w = res.x.copy()
            iters = int(res.nit)
            g_cur = inv_k * (sigma @ w) - mu_ex
            w_pg = _project_box_simplex(w - g_cur, lo, hi, 1.0) if mode == "simplex" else _project_box_capped(w - g_cur, lo, hi, 1.0)
            kkt = float(np.max(np.abs(w - w_pg)))
            converged = kkt <= kkt_tol
            if not converged:
                w_p, kkt_p, it_p, conv_p = _projected_newton_kelly(
                    w, lo, hi, budget_kind, 1.0, eval_f_g_h, eval_f_only, kkt_tol=kkt_tol
                )
                if kkt_p < kkt:
                    w, kkt, converged = w_p, kkt_p, conv_p
                    iters += it_p
        else:
            w, kkt, iters, converged = _projected_newton_kelly(
                w0, lo, hi, budget_kind, 1.0, eval_f_g_h, eval_f_only, kkt_tol=kkt_tol
            )

    cash_w = float(1.0 - np.sum(w))
    ex_mean = float(w @ mu_ex)
    p_mean = float(rf + ex_mean)
    var_p = max(0.0, float(w @ sigma @ w))
    p_vol = math.sqrt(var_p)
    quad_g = float(p_mean - 0.5 * var_p)
    sharpe = float(ex_mean / p_vol) if p_vol > 0.0 else 0.0
    if mode == "unconstrained":
        active_lo, active_hi = 0, 0
    else:
        hi_v = 1.0 if upper_cap is None else upper_cap
        active_lo = int(np.sum(w <= 1e-8))
        active_hi = int(np.sum(w >= hi_v - 1e-8))

    return {
        "fraction": float(fraction),
        "weights": w.tolist(),
        "cash_weight": cash_w,
        "expected_log_growth": quad_g,
        "quadratic_log_growth": quad_g,
        "portfolio_mean": p_mean,
        "portfolio_volatility": p_vol,
        "sharpe_ratio": sharpe,
        "kkt_residual": kkt,
        "active_lower_count": active_lo,
        "active_upper_count": active_hi,
        "iterations": iters,
        "converged": bool(converged),
    }


def solve_kelly_empirical_scipy(
    returns: np.ndarray,
    rf: np.ndarray | None,
    fraction: float,
    default_rf: float = 0.0,
    kkt_tol: float = 1e-12,
    solvency_eps: float = 1e-12,
    use_slsqp_oracle: bool = False,
) -> dict[str, Any]:
    """Exact discrete-time empirical log-growth / CRRA Fractional Kelly on long-only simplex.

    Uses cancellation-free `log1p` / `expm1` evaluation and vectorized NumPy/SciPy
    active-set Projected Newton (with optional SLSQP initialization in parity mode).
    """
    t, n = returns.shape
    rf_vec = np.full(t, default_rf, dtype=np.float64) if rf is None else rf
    ex_ret = returns - rf_vec[:, None]
    gamma = 1.0 / fraction
    is_log = abs(gamma - 1.0) <= 1e-12
    inv_t = 1.0 / float(t)

    lo = np.zeros(n, dtype=np.float64)
    hi = np.ones(n, dtype=np.float64)
    w0 = np.full(n, 1.0 / n, dtype=np.float64)

    def eval_f_only(w: np.ndarray) -> float | None:
        x = rf_vec + ex_ret @ w
        s = 1.0 + x
        if np.any(~np.isfinite(s)) or float(np.min(s)) <= solvency_eps:
            return None
        l1p = np.log1p(x)
        if is_log:
            val = -float(np.mean(l1p))
        else:
            val = -float(np.mean(np.expm1((1.0 - gamma) * l1p) / (1.0 - gamma)))
        return val if math.isfinite(val) else None

    def obj_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        x = rf_vec + ex_ret @ w
        s = 1.0 + x
        if np.any(~np.isfinite(s)) or float(np.min(s)) <= solvency_eps:
            return 1e12, np.zeros(n, dtype=np.float64)
        l1p = np.log1p(x)
        if is_log:
            f = -float(np.mean(l1p))
            g_coef = -(1.0 / s) * inv_t
        else:
            f = -float(np.mean(np.expm1((1.0 - gamma) * l1p) / (1.0 - gamma)))
            g_coef = -np.exp(-gamma * l1p) * inv_t
        g = ex_ret.T @ g_coef
        return f, g

    def eval_f_g_h(w: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        x = rf_vec + ex_ret @ w
        s = 1.0 + x
        l1p = np.log1p(x)
        if is_log:
            f = -float(np.mean(l1p))
            inv_s = 1.0 / s
            g_coef = -inv_s * inv_t
            h_coef = (inv_s * inv_s) * inv_t
        else:
            f = -float(np.mean(np.expm1((1.0 - gamma) * l1p) / (1.0 - gamma)))
            s_ng = np.exp(-gamma * l1p)
            g_coef = -s_ng * inv_t
            h_coef = (gamma * s_ng / s) * inv_t
        g = ex_ret.T @ g_coef
        h = ex_ret.T @ (ex_ret * h_coef[:, None])
        h = 0.5 * (h + h.T)
        return f, g, h

    if use_slsqp_oracle:
        res = minimize(
            obj_grad,
            w0,
            method="SLSQP",
            jac=True,
            bounds=list(zip(lo.tolist(), hi.tolist())),
            constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(n)}],
            options={"ftol": 1e-15, "maxiter": 1000},
        )
        w = _project_box_simplex(res.x, lo, hi, 1.0)
        iters = int(res.nit)
        if eval_f_only(w) is None:
            w = w0.copy()
        _, g_cur = obj_grad(w)
        kkt = float(np.max(np.abs(w - _project_box_simplex(w - g_cur, lo, hi, 1.0))))
        converged = kkt <= kkt_tol
        if not converged:
            w_p, kkt_p, it_p, conv_p = _projected_newton_kelly(
                w, lo, hi, "eq", 1.0, eval_f_g_h, eval_f_only, kkt_tol=kkt_tol
            )
            if kkt_p < kkt:
                w, kkt, converged = w_p, kkt_p, conv_p
                iters += it_p
    else:
        w, kkt, iters, converged = _projected_newton_kelly(
            w0, lo, hi, "eq", 1.0, eval_f_g_h, eval_f_only, kkt_tol=kkt_tol
        )

    x_opt = rf_vec + ex_ret @ w
    exp_log_g = float(np.mean(np.log1p(x_opt)))
    avg_rf = float(np.mean(rf_vec))
    mean_s, cov_s, _ = est_sample_cov(returns, ddof=1)
    ex_mean = float(w @ (mean_s - avg_rf))
    p_mean = float(avg_rf + ex_mean)
    var_p = max(0.0, float(w @ cov_s @ w))
    p_vol = math.sqrt(var_p)
    quad_g = float(p_mean - 0.5 * var_p)
    sharpe = float(ex_mean / p_vol) if p_vol > 0.0 else 0.0

    return {
        "fraction": float(fraction),
        "weights": w.tolist(),
        "cash_weight": float(1.0 - np.sum(w)),
        "expected_log_growth": exp_log_g,
        "quadratic_log_growth": quad_g,
        "portfolio_mean": p_mean,
        "portfolio_volatility": p_vol,
        "sharpe_ratio": sharpe,
        "kkt_residual": kkt,
        "active_lower_count": int(np.sum(w <= 1e-8)),
        "active_upper_count": int(np.sum(w >= 1.0 - 1e-8)),
        "iterations": iters,
        "converged": bool(converged),
    }


def run_walk_forward_erc(
    returns: np.ndarray,
    rf: np.ndarray | None,
    *,
    train_window: int,
    rebalance_step: int,
    purge_window: int,
    cost_bps: float = 5.0,
    periods_per_year: float = 252.0,
    default_rf: float = 0.0,
    var_confidence: float = 0.95,
) -> dict[str, Any]:
    """Purged rolling walk-forward backtest using LW-CC (ddof=1) and ERC."""
    t, n = returns.shape
    t0 = train_window + purge_window
    if t <= t0 + 2:
        return {"skipped": True}

    c_prop = cost_bps * 1e-4
    test_start = t0
    drifted = np.zeros(n, dtype=np.float64)
    wealth = 1.0
    peak = 1.0
    max_dd = 0.0
    cur_dd_dur = 0
    max_dd_dur = 0
    dds: list[float] = []
    net_rets: list[float] = []
    oos_rfs: list[float] = []
    one_way_tos: list[float] = []
    total_tc = 0.0
    first_w: list[float] | None = None
    last_w: list[float] | None = None
    n_folds = 0

    while test_start < t:
        test_end = min(test_start + rebalance_step, t)
        train_end = test_start - purge_window
        train_start = train_end - train_window
        _, cov, _ = est_lw_constant_corr(returns[train_start:train_end], ddof=1)
        erc = solve_erc_scipy(cov)
        w_target = np.asarray(erc["weights"], dtype=np.float64)
        if first_w is None:
            first_w = w_target.tolist()
        last_w = w_target.tolist()

        w_pre = w_target.copy() if n_folds == 0 else drifted
        two_way = float(np.sum(np.abs(w_target - w_pre)))
        one_way = 0.5 * two_way
        tc = c_prop * two_way
        one_way_tos.append(one_way)
        total_tc += tc

        curr_w = w_target.copy()
        curr_w0 = 1.0 - float(np.sum(curr_w))

        for tau in range(test_start, test_end):
            rf_t = default_rf if rf is None else float(rf[tau])
            r_row = returns[tau]
            gross_r = curr_w0 * rf_t + float(curr_w @ r_row)
            gross_factor = 1.0 + gross_r
            net_factor = ((1.0 - tc) * gross_factor) if tau == test_start else gross_factor
            net_r = net_factor - 1.0
            wealth *= net_factor
            if wealth >= peak:
                peak = wealth
                cur_dd_dur = 0
            else:
                cur_dd_dur += 1
                max_dd_dur = max(max_dd_dur, cur_dd_dur)
            dd = min(1.0, max(0.0, 1.0 - wealth / peak))
            max_dd = max(max_dd, dd)
            dds.append(dd)
            net_rets.append(net_r)
            oos_rfs.append(rf_t)
            curr_w = curr_w * (1.0 + r_row) / gross_factor
            curr_w0 = curr_w0 * (1.0 + rf_t) / gross_factor

        drifted = curr_w
        test_start = test_end
        n_folds += 1

    nr = np.asarray(net_rets, dtype=np.float64)
    er = nr - np.asarray(oos_rfs, dtype=np.float64)
    m = len(nr)
    cum_ret = wealth - 1.0
    cagr = wealth ** (periods_per_year / m) - 1.0 if wealth > 0.0 else -1.0
    ann_mean = periods_per_year * float(np.mean(nr))
    ann_vol = math.sqrt(periods_per_year * float(np.var(nr, ddof=1)))
    mean_e = float(np.mean(er))
    std_e = float(np.std(er, ddof=1))
    sr = mean_e / std_e if std_e > 0.0 else 0.0
    ann_sr = math.sqrt(periods_per_year) * sr
    down_dev = math.sqrt(float(np.mean(np.minimum(0.0, er) ** 2)))
    ann_sortino = math.sqrt(periods_per_year) * mean_e / down_dev if down_dev > 0.0 else math.nan
    calmar = cagr / max_dd if max_dd > 0.0 else math.nan
    ulcer = math.sqrt(float(np.mean(np.square(dds))))

    losses = np.sort(-nr)
    k = max(1, min(m, math.ceil(var_confidence * m)))
    var_val = float(losses[k - 1])
    cvar_val = float(
        (np.sum(losses[k:]) + (k - var_confidence * m) * losses[k - 1]) / ((1.0 - var_confidence) * m)
    )

    centered_e = er - mean_e
    mu2 = float(np.mean(centered_e ** 2))
    skew = float(np.mean(centered_e ** 3) / (mu2 ** 1.5)) if mu2 > 0.0 else 0.0
    kurt = float(np.mean(centered_e ** 4) / (mu2 ** 2)) if mu2 > 0.0 else 3.0
    sr_var_num = 1.0 - skew * sr + 0.25 * (kurt - 1.0) * sr * sr
    sigma_sr = math.sqrt(sr_var_num / (m - 1)) if sr_var_num > 0.0 else 0.0
    psr = float(norm.cdf(sr / sigma_sr)) if sigma_sr > 0.0 else (1.0 if sr > 0.0 else (0.0 if sr < 0.0 else 0.5))

    return {
        "train_window": train_window,
        "rebalance_step": rebalance_step,
        "purge_window": purge_window,
        "metrics": {
            "n_folds": n_folds,
            "n_oos_periods": m,
            "cumulative_return": float(cum_ret),
            "cagr": float(cagr),
            "annualized_mean": float(ann_mean),
            "annualized_volatility": float(ann_vol),
            "sharpe_ratio": float(sr),
            "annualized_sharpe": float(ann_sr),
            "annualized_sortino": float(ann_sortino),
            "max_drawdown": float(max_dd),
            "max_drawdown_duration": int(max_dd_dur),
            "calmar_ratio": float(calmar),
            "ulcer_index": float(ulcer),
            "var": var_val,
            "cvar": cvar_val,
            "skewness": skew,
            "kurtosis": kurt,
            "probabilistic_sharpe_ratio": psr,
            "deflated_sharpe_ratio": psr,
            "average_one_way_turnover": float(np.mean(one_way_tos)),
            "total_transaction_cost": float(total_tc),
        },
        "first_fold_weights": first_w,
        "last_fold_weights": last_w,
    }


def run_parity_suite(input_path: Path, periods_per_year: float = 252.0, rf_default: float = 0.0) -> dict[str, Any]:
    """Mirror `kelly parity --input <csv>` for exact numerical comparison."""
    t_start = time.perf_counter()
    _dates, assets, returns, rf = load_panel(input_path)
    t, n = returns.shape

    m_s1, c_s1, d_s1 = est_sample_cov(returns, ddof=1)
    m_s0, c_s0, d_s0 = est_sample_cov(returns, ddof=0)
    m_lwid, c_lwid, d_lwid = est_lw_identity(returns)
    m_lwcc, c_lwcc, d_lwcc = est_lw_constant_corr(returns, ddof=1)
    m_oas, c_oas, d_oas = est_oas(returns)

    try:
        np.linalg.cholesky(c_s1)
        ref_label, ref_mean, ref_cov = "sample_ddof1", m_s1, c_s1
    except np.linalg.LinAlgError:
        ref_label, ref_mean, ref_cov = "ledoit_wolf_constant_correlation", m_lwcc, c_lwcc

    erc_ref = solve_erc_scipy(ref_cov)
    erc_lwcc = solve_erc_scipy(c_lwcc)

    hrp_s_euc = solve_hrp_scipy(ref_cov, linkage_method="single", metric="euclidean")
    hrp_w_euc = solve_hrp_scipy(ref_cov, linkage_method="ward", metric="euclidean")
    hrp_s_ang = solve_hrp_scipy(ref_cov, linkage_method="single", metric="angular")
    hrp_w_ang = solve_hrp_scipy(ref_cov, linkage_method="ward", metric="angular")

    mean_rf = float(np.mean(rf)) if rf is not None else rf_default
    cap_hi = max(0.10, min(0.50, 3.0 / n))

    use_oracle = n <= 50
    kq_full = solve_kelly_quadratic_scipy(
        ref_mean, ref_cov, 1.0, mean_rf, mode="simplex", kkt_tol=1e-14, use_slsqp_oracle=use_oracle
    )
    kq_half = solve_kelly_quadratic_scipy(
        ref_mean, ref_cov, 0.5, mean_rf, mode="simplex", kkt_tol=1e-14, use_slsqp_oracle=use_oracle
    )
    kq_cap = solve_kelly_quadratic_scipy(
        ref_mean, ref_cov, 0.5, mean_rf, mode="capped", upper_cap=cap_hi, kkt_tol=1e-14, use_slsqp_oracle=use_oracle
    )
    kq_unc = solve_kelly_quadratic_scipy(
        ref_mean, ref_cov, 0.5, mean_rf, mode="unconstrained", kkt_tol=1e-14
    )

    ke_full = solve_kelly_empirical_scipy(
        returns, rf, 1.0, default_rf=rf_default, kkt_tol=1e-14, use_slsqp_oracle=use_oracle
    )
    ke_half = solve_kelly_empirical_scipy(
        returns, rf, 0.5, default_rf=rf_default, kkt_tol=1e-14, use_slsqp_oracle=use_oracle
    )

    wf: dict[str, Any] | None = None
    if t >= 30:
        train_w = max(20, min(126, t // 2))
        purge = 5 if t >= 80 else 1
        step = 21 if t >= 80 else 5
        if t > train_w + purge + 2:
            wf = run_walk_forward_erc(
                returns,
                rf,
                train_window=train_w,
                rebalance_step=step,
                purge_window=purge,
                cost_bps=5.0,
                periods_per_year=periods_per_year,
                default_rf=rf_default,
            )

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    return {
        "command": "parity",
        "input": str(input_path),
        "n_periods": t,
        "n_assets": n,
        "assets": assets,
        "reference_covariance_source": ref_label,
        "elapsed_ms": elapsed_ms,
        "covariance": {
            "sample_ddof1": cov_summary(m_s1, c_s1, t, "sample_ddof1", d_s1),
            "sample_ddof0": cov_summary(m_s0, c_s0, t, "sample_ddof0", d_s0),
            "ledoit_wolf_identity": cov_summary(m_lwid, c_lwid, t, "ledoit_wolf_identity", d_lwid),
            "ledoit_wolf_constant_correlation": cov_summary(
                m_lwcc, c_lwcc, t, "ledoit_wolf_constant_correlation", d_lwcc
            ),
            "oas": cov_summary(m_oas, c_oas, t, "oas", d_oas),
        },
        "erc": {
            "reference": erc_ref,
            "lw_cc_hybrid": erc_lwcc,
        },
        "hrp": {
            "single_euclidean": hrp_s_euc,
            "ward_euclidean": hrp_w_euc,
            "single_angular": hrp_s_ang,
            "ward_angular": hrp_w_ang,
        },
        "kelly": {
            "quadratic_full_simplex": kq_full,
            "quadratic_half_simplex": kq_half,
            "quadratic_half_capped": {"upper_cap": cap_hi, "result": kq_cap},
            "quadratic_unconstrained_half": kq_unc,
            "empirical_full_simplex": ke_full,
            "empirical_half_crra": ke_half,
        },
        "walk_forward_erc": wf,
    }


def _run_bench_pipeline_once(
    returns: np.ndarray,
    rf: np.ndarray | None,
    periods_per_year: float,
    rf_default: float = 0.0,
) -> tuple[dict[str, float], dict[str, Any]]:
    t, n = returns.shape
    mean_rf = float(np.mean(rf)) if rf is not None else rf_default

    t0 = time.perf_counter()
    mean_lw, cov_lw, delta_lw = est_lw_constant_corr(returns, ddof=1)
    cov_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    erc = solve_erc_scipy(cov_lw)
    erc_ms = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    hrp_s = solve_hrp_scipy(cov_lw, linkage_method="single", metric="euclidean")
    hrp_s_ms = (time.perf_counter() - t2) * 1000.0

    t3 = time.perf_counter()
    hrp_w = solve_hrp_scipy(cov_lw, linkage_method="ward", metric="euclidean")
    hrp_w_ms = (time.perf_counter() - t3) * 1000.0

    t4 = time.perf_counter()
    kq = solve_kelly_quadratic_scipy(mean_lw, cov_lw, 0.5, mean_rf, mode="simplex")
    kq_ms = (time.perf_counter() - t4) * 1000.0

    t5 = time.perf_counter()
    ke = solve_kelly_empirical_scipy(returns, rf, 0.5, default_rf=rf_default)
    ke_ms = (time.perf_counter() - t5) * 1000.0

    purge = 5 if t >= 120 else 1
    train_w = 252 if t >= 300 else max(20, min(t // 2, max(n, t // 2)))
    step = 21 if t >= 300 else max(1, t // 12)
    t6 = time.perf_counter()
    wf = (
        run_walk_forward_erc(
            returns,
            rf,
            train_window=train_w,
            rebalance_step=step,
            purge_window=purge,
            cost_bps=5.0,
            periods_per_year=periods_per_year,
            default_rf=rf_default,
        )
        if t > train_w + purge + 2
        else None
    )
    wf_ms = (time.perf_counter() - t6) * 1000.0

    stage_ms = {
        "covariance": cov_ms,
        "erc": erc_ms,
        "hrp_single": hrp_s_ms,
        "hrp_ward": hrp_w_ms,
        "kelly_quadratic": kq_ms,
        "kelly_empirical": ke_ms,
        "walk_forward": wf_ms,
    }
    key_est = {
        "lw_shrinkage_intensity": delta_lw,
        "erc_portfolio_volatility": erc["portfolio_volatility"],
        "erc_max_rc_error": erc["max_rc_error"],
        "erc_iterations": erc["iterations"],
        "hrp_single_volatility": hrp_s["portfolio_volatility"],
        "hrp_ward_volatility": hrp_w["portfolio_volatility"],
        "kelly_quadratic_log_growth": kq["expected_log_growth"],
        "kelly_quadratic_kkt_residual": kq["kkt_residual"],
        "kelly_empirical_log_growth": ke["expected_log_growth"],
        "kelly_empirical_kkt_residual": ke["kkt_residual"],
        "walk_forward_folds": wf["metrics"]["n_folds"] if wf else 0,
        "walk_forward_annualized_sharpe": wf["metrics"]["annualized_sharpe"] if wf else None,
        "walk_forward_max_drawdown": wf["metrics"]["max_drawdown"] if wf else None,
    }
    return stage_ms, key_est


def run_benchmark(input_path: Path, runs: int = 3, periods_per_year: float = 252.0) -> dict[str, Any]:
    """Mirror `kelly bench --input <csv> --runs <runs>` with cold + warm median timing."""
    cold_t0 = time.perf_counter()
    l_t0 = time.perf_counter()
    _dates, _assets, returns, rf = load_panel(input_path)
    cold_load_ms = (time.perf_counter() - l_t0) * 1000.0
    c_t0 = time.perf_counter()
    _s0, key_est = _run_bench_pipeline_once(returns, rf, periods_per_year)
    cold_comp_ms = (time.perf_counter() - c_t0) * 1000.0
    cold_e2e_ms = (time.perf_counter() - cold_t0) * 1000.0

    warm_e2e: list[float] = []
    warm_load: list[float] = []
    warm_comp: list[float] = []
    stage_runs: dict[str, list[float]] = {
        k: []
        for k in (
            "covariance",
            "erc",
            "hrp_single",
            "hrp_ward",
            "kelly_quadratic",
            "kelly_empirical",
            "walk_forward",
        )
    }

    for _ in range(runs):
        e_t0 = time.perf_counter()
        l_t0 = time.perf_counter()
        _d, _a, r_w, rf_w = load_panel(input_path)
        l_ms = (time.perf_counter() - l_t0) * 1000.0
        c_t0 = time.perf_counter()
        s_ms, key_est = _run_bench_pipeline_once(r_w, rf_w, periods_per_year)
        c_ms = (time.perf_counter() - c_t0) * 1000.0
        e_ms = (time.perf_counter() - e_t0) * 1000.0

        warm_load.append(l_ms)
        warm_comp.append(c_ms)
        warm_e2e.append(e_ms)
        for k, v in s_ms.items():
            stage_runs[k].append(v)

    return {
        "command": "bench",
        "input": str(input_path),
        "n_periods": int(returns.shape[0]),
        "n_assets": int(returns.shape[1]),
        "runs": runs,
        "peak_rss_mb": peak_rss_mb(),
        "cold_end_to_end_ms": cold_e2e_ms,
        "cold_load_ms": cold_load_ms,
        "cold_compute_ms": cold_comp_ms,
        "median_end_to_end_ms": float(np.median(warm_e2e)),
        "min_end_to_end_ms": float(np.min(warm_e2e)),
        "max_end_to_end_ms": float(np.max(warm_e2e)),
        "median_load_ms": float(np.median(warm_load)),
        "median_compute_ms": float(np.median(warm_comp)),
        "warm_end_to_end_runs_ms": warm_e2e,
        "warm_compute_runs_ms": warm_comp,
        "stage_median_ms": {k: float(np.median(v)) for k, v in stage_runs.items()},
        "key_estimates": key_est,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Python/SciPy reference oracle & benchmark for kelly-rs")
    parser.add_argument("--input", type=Path, default=None, help="Single CSV dataset path")
    parser.add_argument("--dataset", type=str, default=None, help="Dataset label when using --input")
    parser.add_argument("--periods-per-year", type=float, default=252.0)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--mode", choices=("parity", "bench", "both"), default="both")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--parity-output", type=Path, default=None)
    args = parser.parse_args()

    if args.input is not None:
        label = args.dataset or args.input.stem
        out: dict[str, Any] = {
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "dataset": label,
        }
        if args.mode in ("parity", "both"):
            parity_res = run_parity_suite(args.input, periods_per_year=args.periods_per_year)
            if args.parity_output is not None:
                args.parity_output.parent.mkdir(parents=True, exist_ok=True)
                args.parity_output.write_text(json.dumps(parity_res, indent=2) + "\n", encoding="utf-8")
            out["parity_elapsed_ms"] = parity_res["elapsed_ms"]
            if args.parity_output is None:
                out["parity"] = parity_res
        if args.mode in ("bench", "both"):
            bench_res = run_benchmark(args.input, runs=args.runs, periods_per_year=args.periods_per_year)
            out["bench"] = bench_res
            if label == "scale" or args.input.name == "scale.csv" or (
                bench_res["n_periods"] == 2500 and bench_res["n_assets"] == 200
            ):
                out["scale_ms_median"] = float(bench_res["median_end_to_end_ms"])
                out["scale_compute_ms_median"] = float(bench_res["median_compute_ms"])
        out["peak_rss_mb"] = peak_rss_mb()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(out, indent=2))
        return

    # Default multi-dataset run matching Stage 4 specification
    datasets: list[tuple[str, Path, float]] = [
        ("parity", DATA_DIR / "parity.csv", 252.0),
        ("scale", DATA_DIR / "scale.csv", 252.0),
    ]
    emp_csv = DATA_DIR / "empirical.csv"
    if emp_csv.exists():
        datasets.append(("empirical", emp_csv, 12.0))

    summary: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "datasets": {},
    }
    for name, path, ppy in datasets:
        entry: dict[str, Any] = {"input": str(path), "periods_per_year": ppy}
        bench_res = run_benchmark(path, runs=args.runs, periods_per_year=ppy)
        entry["bench"] = bench_res
        if args.mode in ("parity", "both"):
            parity_res = run_parity_suite(path, periods_per_year=ppy)
            entry["parity_elapsed_ms"] = parity_res["elapsed_ms"]
            entry["parity_key_checks"] = {
                "erc_max_rc_error": parity_res["erc"]["reference"]["max_rc_error"],
                "erc_portfolio_volatility": parity_res["erc"]["reference"]["portfolio_volatility"],
                "hrp_single_volatility": parity_res["hrp"]["single_euclidean"]["portfolio_volatility"],
                "hrp_ward_volatility": parity_res["hrp"]["ward_euclidean"]["portfolio_volatility"],
                "kelly_quad_half_log_growth": parity_res["kelly"]["quadratic_half_simplex"]["expected_log_growth"],
                "kelly_emp_half_log_growth": parity_res["kelly"]["empirical_half_crra"]["expected_log_growth"],
                "lw_cc_shrinkage": parity_res["covariance"]["ledoit_wolf_constant_correlation"]["shrinkage_intensity"],
            }
            if args.parity_output is not None and name == "parity":
                args.parity_output.write_text(json.dumps(parity_res, indent=2) + "\n", encoding="utf-8")
        summary["datasets"][name] = entry

    summary["scale_ms_median"] = float(summary["datasets"]["scale"]["bench"]["median_end_to_end_ms"])
    summary["scale_compute_ms_median"] = float(summary["datasets"]["scale"]["bench"]["median_compute_ms"])
    summary["peak_rss_mb"] = peak_rss_mb()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
