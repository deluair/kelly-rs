//! Equal Risk Contribution (ERC) and general Risk Budgeting solvers.
//!
//! Implements the strictly convex log-barrier formulation of Spinu (2013)
//! equivalent to Maillard, Roncalli & Teïletche (2010), supporting Cyclical
//! Coordinate Descent (Griveau-Billion, Richard & Roncalli 2013), Damped Newton
//! with Cholesky factorization and Armijo backtracking, and a Hybrid CCD+Newton solver.

use crate::error::{KellyError, Result};
use crate::linalg::{
    axpy_unrolled4, cholesky_factor_into, cholesky_solve_into, dot_product, dot_unrolled4,
    mat_vec_raw, sym_quad_form_raw, validate_finite_slice, Cholesky, Matrix, NeumaierSum,
};

/// Optimization algorithm used to solve the Spinu (2013) risk budgeting objective.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErcSolverMethod {
    /// Cyclical Coordinate Descent (`O(N^2)` per sweep, globally convergent).
    CyclicalCoordinateDescent,
    /// Damped Newton method with Cholesky solves and Armijo backtracking (`O(N^3 / 3)` per step).
    DampedNewton,
    /// Warm-start with `ccd_warm_sweeps` sweeps of CCD, then finish to machine precision with Damped Newton.
    Hybrid {
        /// Number of CCD sweeps before switching to Damped Newton.
        ccd_warm_sweeps: usize,
    },
}

impl Default for ErcSolverMethod {
    fn default() -> Self {
        Self::Hybrid { ccd_warm_sweeps: 5 }
    }
}

/// Configuration for Equal Risk Contribution (ERC) and general Risk Budgeting.
#[derive(Debug, Clone, PartialEq)]
pub struct RiskBudgetConfig {
    /// Target risk budgets `b_i > 0` summing to `1.0`. `None` selects Equal Risk Contribution (`1/N`).
    pub budgets: Option<Vec<f64>>,
    /// Numerical solver algorithm.
    pub method: ErcSolverMethod,
    /// Convergence tolerance on `max_i |r_i(w) - b_i|`.
    pub rc_tol: f64,
    /// Convergence tolerance on relative infinity norm of the Spinu gradient.
    pub grad_tol: f64,
    /// Maximum outer iterations (or CCD sweeps).
    pub max_iter: usize,
    /// Optional diagonal ridge regularization `ridge_eps * I_N` applied before solving.
    pub ridge_eps: Option<f64>,
    /// Maximum allowed matrix asymmetry `|Sigma_ij - Sigma_ji|`.
    pub symmetry_tol: f64,
}

impl Default for RiskBudgetConfig {
    fn default() -> Self {
        Self {
            budgets: None,
            method: ErcSolverMethod::default(),
            rc_tol: 1e-12,
            grad_tol: 1e-12,
            max_iter: 2_000,
            ridge_eps: None,
            symmetry_tol: 1e-10,
        }
    }
}

/// Solved risk budgeting / ERC portfolio and diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct ErcResult {
    /// Optimal long-only simplex weights `w^*` (`sum(w) = 1`, `w_i > 0`).
    pub weights: Vec<f64>,
    /// Marginal risk contributions `MRC_i = (Sigma * w)_i / sigma_p`.
    pub marginal_risk_contributions: Vec<f64>,
    /// Absolute risk contributions `RC_i = w_i * MRC_i` (`sum(RC) = sigma_p`).
    pub risk_contributions: Vec<f64>,
    /// Relative (fractional) risk contributions `r_i = RC_i / sigma_p` (`sum(r) = 1`).
    pub relative_risk_contributions: Vec<f64>,
    /// Normalized target risk budgets `b_i` used during optimization.
    pub target_budgets: Vec<f64>,
    /// Portfolio volatility `sigma_p = sqrt(w^T * Sigma * w)`.
    pub portfolio_volatility: f64,
    /// Achieved maximum risk-budget deviation `max_i |r_i - b_i|`.
    pub max_rc_error: f64,
    /// Final Spinu gradient infinity norm.
    pub grad_norm_inf: f64,
    /// Total solver iterations (CCD sweeps and/or Newton steps) executed.
    pub iterations: usize,
    /// Whether convergence tolerances were satisfied within `max_iter`.
    pub converged: bool,
}

/// Euler volatility risk decomposition for an arbitrary portfolio `w`.
#[derive(Debug, Clone, PartialEq)]
pub struct RiskDecomposition {
    /// Portfolio volatility `sigma_p = sqrt(w^T * Sigma * w)`.
    pub portfolio_volatility: f64,
    /// Marginal risk contributions `MRC_i = (Sigma * w)_i / sigma_p`.
    pub marginal_risk_contributions: Vec<f64>,
    /// Absolute risk contributions `RC_i = w_i * MRC_i` (`sum(RC) = sigma_p`).
    pub risk_contributions: Vec<f64>,
    /// Relative (fractional) risk contributions `r_i = RC_i / sigma_p` (`sum(r) = 1`).
    pub relative_risk_contributions: Vec<f64>,
}

/// Computes the full Euler risk decomposition for a given covariance matrix and weight vector.
pub fn risk_contributions(covariance: &Matrix, weights: &[f64]) -> Result<RiskDecomposition> {
    if !covariance.is_square() {
        return Err(KellyError::InvalidDimension {
            context: "erc::risk_contributions",
            expected: covariance.nrows(),
            actual: covariance.ncols(),
        });
    }
    let n = covariance.nrows();
    if n == 0 {
        return Err(KellyError::EmptyInput {
            context: "erc::risk_contributions",
        });
    }
    if weights.len() != n {
        return Err(KellyError::InvalidDimension {
            context: "erc::risk_contributions weights",
            expected: n,
            actual: weights.len(),
        });
    }
    validate_finite_slice(weights, "erc::risk_contributions weights")?;

    let sw = covariance.mat_vec(weights)?;
    let var_p = dot_product(weights, &sw)?;
    if !var_p.is_finite() || var_p <= 0.0 {
        return Err(KellyError::NotPositiveDefinite {
            context: "erc::risk_contributions portfolio variance",
            pivot_index: 0,
            pivot_value: var_p,
        });
    }
    let sigma_p = var_p.sqrt();
    let inv_sigma = 1.0 / sigma_p;
    let inv_var = 1.0 / var_p;

    let mut mrc = Vec::with_capacity(n);
    let mut rc = Vec::with_capacity(n);
    let mut rel_rc = Vec::with_capacity(n);
    for i in 0..n {
        let m = sw[i] * inv_sigma;
        let r = weights[i] * m;
        let f = (weights[i] * sw[i]) * inv_var;
        mrc.push(m);
        rc.push(r);
        rel_rc.push(f);
    }

    Ok(RiskDecomposition {
        portfolio_volatility: sigma_p,
        marginal_risk_contributions: mrc,
        risk_contributions: rc,
        relative_risk_contributions: rel_rc,
    })
}

fn validate_config(config: &RiskBudgetConfig) -> Result<()> {
    if !config.rc_tol.is_finite() || config.rc_tol <= 0.0 {
        return Err(KellyError::InvalidParameter {
            name: "rc_tol",
            message: format!("rc_tol must be finite and > 0, got {}", config.rc_tol),
        });
    }
    if !config.grad_tol.is_finite() || config.grad_tol <= 0.0 {
        return Err(KellyError::InvalidParameter {
            name: "grad_tol",
            message: format!("grad_tol must be finite and > 0, got {}", config.grad_tol),
        });
    }
    if config.max_iter == 0 {
        return Err(KellyError::InvalidParameter {
            name: "max_iter",
            message: "max_iter must be at least 1".to_string(),
        });
    }
    if !config.symmetry_tol.is_finite() || config.symmetry_tol < 0.0 {
        return Err(KellyError::InvalidParameter {
            name: "symmetry_tol",
            message: "symmetry_tol must be finite and non-negative".to_string(),
        });
    }
    if let Some(ridge) = config.ridge_eps {
        if !ridge.is_finite() || ridge < 0.0 {
            return Err(KellyError::InvalidParameter {
                name: "ridge_eps",
                message: format!("ridge_eps must be finite and >= 0, got {ridge}"),
            });
        }
    }
    Ok(())
}

fn prepare_covariance(covariance: &Matrix, config: &RiskBudgetConfig) -> Result<Matrix> {
    if !covariance.is_square() {
        return Err(KellyError::InvalidDimension {
            context: "erc::prepare_covariance",
            expected: covariance.nrows(),
            actual: covariance.ncols(),
        });
    }
    let n = covariance.nrows();
    if n == 0 {
        return Err(KellyError::EmptyInput {
            context: "erc::prepare_covariance",
        });
    }
    covariance.validate_symmetric(config.symmetry_tol)?;
    let mut sigma = covariance.symmetrize()?;
    if let Some(ridge) = config.ridge_eps {
        if ridge > 0.0 {
            let s = sigma.as_mut_slice();
            for i in 0..n {
                s[i * n + i] += ridge;
            }
        }
    }
    // Verify positive definiteness up front via Cholesky
    let _ = Cholesky::factor(&sigma)?;
    Ok(sigma)
}

fn validate_budgets(budgets: &[f64], n: usize) -> Result<Vec<f64>> {
    if budgets.len() != n {
        return Err(KellyError::InvalidDimension {
            context: "erc::validate_budgets",
            expected: n,
            actual: budgets.len(),
        });
    }
    let mut sum = NeumaierSum::new();
    for (idx, &b) in budgets.iter().enumerate() {
        if !b.is_finite() || b <= 0.0 {
            return Err(KellyError::InvalidRiskBudget {
                message: format!("risk budget at index {idx} must be finite and > 0, got {b}"),
            });
        }
        sum.add(b);
    }
    let total = sum.total();
    if (total - 1.0).abs() > 1e-10 {
        return Err(KellyError::InvalidRiskBudget {
            message: format!("risk budgets must sum to 1.0 within 1e-10, got {total}"),
        });
    }
    Ok(budgets.iter().map(|&b| b / total).collect())
}

fn diagonal_warm_start(sigma: &Matrix, budgets: &[f64]) -> Result<Vec<f64>> {
    let n = sigma.nrows();
    let s = sigma.as_slice();
    let mut v = Vec::with_capacity(n);
    for i in 0..n {
        let sii = s[i * n + i];
        if sii <= 0.0 || !sii.is_finite() {
            return Err(KellyError::NotPositiveDefinite {
                context: "erc::diagonal_warm_start",
                pivot_index: i,
                pivot_value: sii,
            });
        }
        v.push((budgets[i] / sii).sqrt());
    }
    let q = sigma.quad_form(&v)?;
    if q <= 0.0 || !q.is_finite() {
        return Err(KellyError::NotPositiveDefinite {
            context: "erc::diagonal_warm_start quadratic form",
            pivot_index: 0,
            pivot_value: q,
        });
    }
    let scale = 1.0 / q.sqrt();
    Ok(v.into_iter().map(|vi| vi * scale).collect())
}

#[inline]
fn spinu_log_term(y: &[f64], budgets: &[f64]) -> f64 {
    let mut log_term = NeumaierSum::new();
    for (&bi, &yi) in budgets.iter().zip(y.iter()) {
        if yi <= 0.0 || !yi.is_finite() {
            return f64::NEG_INFINITY;
        }
        log_term.add(bi * yi.ln());
    }
    log_term.total()
}

#[inline]
fn spinu_objective_raw(s: &[f64], n: usize, y: &[f64], budgets: &[f64]) -> f64 {
    let q = sym_quad_form_raw(s, n, y);
    if !q.is_finite() {
        return f64::INFINITY;
    }
    let log_val = spinu_log_term(y, budgets);
    if !log_val.is_finite() {
        return f64::INFINITY;
    }
    0.5 * q - log_val
}

fn evaluate_residuals(sigma_y: &[f64], y: &[f64], budgets: &[f64]) -> (f64, f64, f64) {
    let mut y_sigma_y = NeumaierSum::new();
    let mut grad_inf = 0.0_f64;
    let mut sy_inf = 0.0_f64;
    for i in 0..y.len() {
        y_sigma_y.add(y[i] * sigma_y[i]);
        let g = (sigma_y[i] - budgets[i] / y[i]).abs();
        if g > grad_inf {
            grad_inf = g;
        }
        let sy_abs = sigma_y[i].abs();
        if sy_abs > sy_inf {
            sy_inf = sy_abs;
        }
    }
    let denom = y_sigma_y.total();
    let mut max_rc_err = 0.0_f64;
    for i in 0..y.len() {
        let rel_rc = (y[i] * sigma_y[i]) / denom;
        let err = (rel_rc - budgets[i]).abs();
        if err > max_rc_err {
            max_rc_err = err;
        }
    }
    let rel_grad = grad_inf / sy_inf.max(1e-15);
    (max_rc_err, grad_inf, rel_grad)
}

fn run_ccd_sweeps(
    sigma: &Matrix,
    budgets: &[f64],
    y: &mut [f64],
    u: &mut [f64],
    max_sweeps: usize,
    rc_tol: f64,
    grad_tol: f64,
) -> Result<(usize, bool)> {
    let n = sigma.nrows();
    let s = sigma.as_slice();
    mat_vec_raw(s, n, n, y, u);

    let (rc_err, _, rel_grad) = evaluate_residuals(u, y, budgets);
    if rc_err <= rc_tol && rel_grad <= grad_tol {
        return Ok((0, true));
    }

    for sweep in 1..=max_sweeps {
        for i in 0..n {
            let sii = s[i * n + i];
            let ci = u[i] - sii * y[i];
            let raw_disc = (ci * ci + 4.0 * sii * budgets[i]).sqrt();
            let disc = if raw_disc.is_finite() {
                raw_disc
            } else {
                ci.hypot(2.0 * (sii * budgets[i]).sqrt())
            };
            let y_new = if ci <= 0.0 {
                (-ci + disc) / (2.0 * sii)
            } else {
                (2.0 * budgets[i]) / (ci + disc)
            };
            let delta = y_new - y[i];
            if delta != 0.0 {
                y[i] = y_new;
                let row_i = &s[i * n..(i + 1) * n];
                axpy_unrolled4(u, delta, row_i);
            }
        }

        if sweep % 20 == 0 {
            mat_vec_raw(s, n, n, y, u);
        }

        let (rc_err, _, rel_grad) = evaluate_residuals(u, y, budgets);
        if rc_err <= rc_tol && rel_grad <= grad_tol {
            // Re-verify against exact Sigma * y to avoid incremental drift false positives
            mat_vec_raw(s, n, n, y, u);
            let (rc_exact, _, rg_exact) = evaluate_residuals(u, y, budgets);
            if rc_exact <= rc_tol && rg_exact <= grad_tol {
                return Ok((sweep, true));
            }
        }
    }
    Ok((max_sweeps, false))
}

fn run_damped_newton(
    sigma: &Matrix,
    budgets: &[f64],
    y: &mut [f64],
    max_iters: usize,
    rc_tol: f64,
    grad_tol: f64,
) -> Result<(usize, bool)> {
    let n = sigma.nrows();
    let s = sigma.as_slice();
    let mut h_data = vec![0.0_f64; n * n];
    let mut chol_l = vec![0.0_f64; n * n];
    let mut g = vec![0.0_f64; n];
    let mut neg_g = vec![0.0_f64; n];
    let mut dy = vec![0.0_f64; n];
    let mut s_dy = vec![0.0_f64; n];
    let mut solve_scratch = vec![0.0_f64; n];
    let mut y_trial = vec![0.0_f64; n];
    let mut u_trial = vec![0.0_f64; n];
    let mut u = vec![0.0_f64; n];

    mat_vec_raw(s, n, n, y, &mut u);
    let (mut cur_rc_err, _, mut cur_rel_grad) = evaluate_residuals(&u, y, budgets);
    if cur_rc_err <= rc_tol && cur_rel_grad <= grad_tol {
        return Ok((0, true));
    }

    let mut q_cur = dot_unrolled4(y, &u);
    let mut phi_cur = 0.5 * q_cur - spinu_log_term(y, budgets);

    for iter in 1..=max_iters {
        for i in 0..n {
            let gi = u[i] - budgets[i] / y[i];
            g[i] = gi;
            neg_g[i] = -gi;
        }

        // H = Sigma + diag(b_i / y_i^2) — factored in-place with zero heap allocations
        h_data.copy_from_slice(s);
        for i in 0..n {
            h_data[i * n + i] += budgets[i] / (y[i] * y[i]);
        }
        cholesky_factor_into(&h_data, &mut chol_l, n)?;
        cholesky_solve_into(&chol_l, n, &neg_g, &mut solve_scratch, &mut dy)?;

        let directional = dot_unrolled4(&g, &dy);
        if !directional.is_finite() || directional >= 0.0 {
            return Ok((iter, false));
        }

        // Compute s_dy = Sigma * dy once so Armijo line search evaluates q(alpha) in O(1)
        mat_vec_raw(s, n, n, &dy, &mut s_dy);
        let q1 = dot_unrolled4(&dy, &u);
        let q2 = dot_unrolled4(&dy, &s_dy);

        // Fraction-to-the-boundary rule (tau = 0.99)
        let mut alpha = 1.0_f64;
        for i in 0..n {
            if dy[i] < 0.0 {
                let max_step = -0.99 * y[i] / dy[i];
                if max_step < alpha {
                    alpha = max_step;
                }
            }
        }

        // Armijo backtracking line search (c1 = 1e-4, beta = 0.5) with float64-floor safeguard
        let c1 = 1e-4;
        let cur_res = cur_rc_err.max(cur_rel_grad);
        let mut accepted = false;
        for _ in 0..60 {
            let mut all_pos = true;
            for i in 0..n {
                let yi = y[i] + alpha * dy[i];
                if yi <= 0.0 || !yi.is_finite() {
                    all_pos = false;
                    break;
                }
                y_trial[i] = yi;
            }
            if all_pos {
                let q_trial = q_cur + alpha * (2.0 * q1 + alpha * q2);
                let log_trial = spinu_log_term(&y_trial, budgets);
                let phi_trial = 0.5 * q_trial - log_trial;
                if phi_trial <= phi_cur + c1 * alpha * directional {
                    y.copy_from_slice(&y_trial);
                    axpy_unrolled4(&mut u, alpha, &s_dy);
                    q_cur = q_trial;
                    phi_cur = phi_trial;
                    accepted = true;
                    break;
                }
                // Near float64 objective floor, accept strict Newton residual contraction
                if phi_trial <= phi_cur + 1e-14 * (1.0 + phi_cur.abs()) {
                    u_trial.copy_from_slice(&u);
                    axpy_unrolled4(&mut u_trial, alpha, &s_dy);
                    let (rc_t, _, rg_t) = evaluate_residuals(&u_trial, &y_trial, budgets);
                    if rc_t.max(rg_t) < 0.5 * cur_res || (rc_t <= rc_tol && rg_t <= grad_tol) {
                        y.copy_from_slice(&y_trial);
                        u.copy_from_slice(&u_trial);
                        q_cur = q_trial;
                        phi_cur = phi_trial;
                        accepted = true;
                        break;
                    }
                }
            }
            alpha *= 0.5;
        }

        if !accepted {
            // Take one conservative CCD safeguard sweep if line search hit machine precision floor
            let _ = run_ccd_sweeps(sigma, budgets, y, &mut u, 1, rc_tol, grad_tol)?;
            mat_vec_raw(s, n, n, y, &mut u);
            q_cur = dot_unrolled4(y, &u);
            phi_cur = spinu_objective_raw(s, n, y, budgets);
        } else if iter % 10 == 0 {
            // Periodically refresh u = Sigma * y to eliminate accumulated rounding drift
            mat_vec_raw(s, n, n, y, &mut u);
            q_cur = dot_unrolled4(y, &u);
        }

        let (rc_err, _, rel_grad) = evaluate_residuals(&u, y, budgets);
        cur_rc_err = rc_err;
        cur_rel_grad = rel_grad;
        if rc_err <= rc_tol && rel_grad <= grad_tol {
            mat_vec_raw(s, n, n, y, &mut u);
            let (rc_exact, _, rg_exact) = evaluate_residuals(&u, y, budgets);
            cur_rc_err = rc_exact;
            cur_rel_grad = rg_exact;
            if rc_exact <= rc_tol && rg_exact <= grad_tol {
                return Ok((iter, true));
            }
            q_cur = dot_unrolled4(y, &u);
        }
    }

    Ok((max_iters, false))
}

fn finalize_result(
    sigma: &Matrix,
    y: &[f64],
    budgets: &[f64],
    iterations: usize,
    converged: bool,
) -> Result<ErcResult> {
    let mut sum_y = NeumaierSum::new();
    for &yi in y {
        sum_y.add(yi);
    }
    let total_y = sum_y.total();
    let weights: Vec<f64> = y.iter().map(|&yi| yi / total_y).collect();
    let decomp = risk_contributions(sigma, &weights)?;
    let u = sigma.mat_vec(y)?;
    let (max_rc_error, grad_norm_inf, _) = evaluate_residuals(&u, y, budgets);

    Ok(ErcResult {
        weights,
        marginal_risk_contributions: decomp.marginal_risk_contributions,
        risk_contributions: decomp.risk_contributions,
        relative_risk_contributions: decomp.relative_risk_contributions,
        target_budgets: budgets.to_vec(),
        portfolio_volatility: decomp.portfolio_volatility,
        max_rc_error,
        grad_norm_inf,
        iterations,
        converged,
    })
}

/// Solves ERC / general risk budgeting using the configured solver method.
pub fn solve_erc(covariance: &Matrix, config: &RiskBudgetConfig) -> Result<ErcResult> {
    validate_config(config)?;
    let sigma = prepare_covariance(covariance, config)?;
    let n = sigma.nrows();
    let budgets = match &config.budgets {
        Some(b) => validate_budgets(b, n)?,
        None => vec![1.0 / (n as f64); n],
    };

    if n == 1 {
        let vol = sigma.as_slice()[0].sqrt();
        return Ok(ErcResult {
            weights: vec![1.0],
            marginal_risk_contributions: vec![vol],
            risk_contributions: vec![vol],
            relative_risk_contributions: vec![1.0],
            target_budgets: vec![1.0],
            portfolio_volatility: vol,
            max_rc_error: 0.0,
            grad_norm_inf: 0.0,
            iterations: 0,
            converged: true,
        });
    }

    let mut y = diagonal_warm_start(&sigma, &budgets)?;
    let mut u_buf = vec![0.0_f64; n];
    match config.method {
        ErcSolverMethod::CyclicalCoordinateDescent => {
            let (iters, converged) = run_ccd_sweeps(
                &sigma,
                &budgets,
                &mut y,
                &mut u_buf,
                config.max_iter,
                config.rc_tol,
                config.grad_tol,
            )?;
            finalize_result(&sigma, &y, &budgets, iters, converged)
        }
        ErcSolverMethod::DampedNewton => {
            let (iters, converged) = run_damped_newton(
                &sigma,
                &budgets,
                &mut y,
                config.max_iter,
                config.rc_tol,
                config.grad_tol,
            )?;
            finalize_result(&sigma, &y, &budgets, iters, converged)
        }
        ErcSolverMethod::Hybrid { ccd_warm_sweeps } => {
            let warm = ccd_warm_sweeps.min(config.max_iter);
            let (ccd_iters, ccd_done) = if warm > 0 {
                run_ccd_sweeps(
                    &sigma,
                    &budgets,
                    &mut y,
                    &mut u_buf,
                    warm,
                    config.rc_tol,
                    config.grad_tol,
                )?
            } else {
                (0, false)
            };
            if ccd_done || ccd_iters >= config.max_iter {
                return finalize_result(&sigma, &y, &budgets, ccd_iters, ccd_done);
            }
            let remaining = config.max_iter - ccd_iters;
            let (newton_iters, newton_done) = run_damped_newton(
                &sigma,
                &budgets,
                &mut y,
                remaining,
                config.rc_tol,
                config.grad_tol,
            )?;
            finalize_result(&sigma, &y, &budgets, ccd_iters + newton_iters, newton_done)
        }
    }
}

/// Solves ERC / general risk budgeting specifically via Cyclical Coordinate Descent.
pub fn solve_erc_ccd(
    covariance: &Matrix,
    budgets: &[f64],
    config: &RiskBudgetConfig,
) -> Result<ErcResult> {
    let mut cfg = config.clone();
    cfg.budgets = Some(budgets.to_vec());
    cfg.method = ErcSolverMethod::CyclicalCoordinateDescent;
    solve_erc(covariance, &cfg)
}

/// Solves ERC / general risk budgeting specifically via Damped Newton with Cholesky solves.
pub fn solve_erc_newton(
    covariance: &Matrix,
    budgets: &[f64],
    config: &RiskBudgetConfig,
) -> Result<ErcResult> {
    let mut cfg = config.clone();
    cfg.budgets = Some(budgets.to_vec());
    cfg.method = ErcSolverMethod::DampedNewton;
    solve_erc(covariance, &cfg)
}
