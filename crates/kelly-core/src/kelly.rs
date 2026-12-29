//! Multi-asset Fractional Kelly growth-optimal portfolio allocation under
//! simplex and box constraints via Projected Newton optimization.
//!
//! Supports both the continuous-time quadratic log-growth objective (Thorp 2006;
//! MacLean, Thorp & Ziemba 2011) and exact discrete-time empirical expected
//! log-wealth / CRRA maximization (Kelly 1956; Busseti, Ryu & Boyd 2016).

use std::thread;

use crate::covariance::{sample_covariance, DofConvention};
use crate::error::{KellyError, Result};
use crate::linalg::{
    axpy4_rows_unrolled4, axpy_unrolled4, cholesky_factor_into, cholesky_solve_into, dot_product,
    dot_unrolled4, mat_vec_raw, project_box, project_box_capped_simplex,
    project_box_capped_simplex_into, project_box_into, project_box_simplex,
    project_box_simplex_into, resolve_thread_count, split_upper_triangle_bands, sym_quad_form_raw,
    validate_finite_slice, Cholesky, Matrix, NeumaierSum, ProjectionWorkspace,
};

/// Growth objective maximized by the Kelly solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KellyObjective {
    /// Second-order continuous-time quadratic log-growth approximation:
    /// `g_kappa(w) = r_f + w^T (mu - r_f 1) - (1 / (2 * kappa)) w^T Sigma w`.
    QuadraticLogApprox,
    /// Exact discrete-time empirical expected log-wealth (or CRRA utility for `kappa < 1`):
    /// `G(w) = (1/T) sum_t ln(1 + r_{f,t} + w^T (r_t - r_{f,t} 1))`.
    ExactEmpiricalLogGrowth,
}

/// Interpretation of fractional Kelly multiplier `kappa in (0, 1]` in exact empirical mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FractionalScaling {
    /// Maximizes exact CRRA utility with relative risk aversion `gamma = 1 / kappa`
    /// (works naturally under full-investment simplex constraints `sum(w) = 1`).
    Crra,
    /// Solves full Kelly (`kappa = 1`) and linearly scales risky weights by `kappa`,
    /// allocating residual `1 - kappa * sum(w_full)` to risk-free cash.
    CashBlend,
}

/// Linear budget constraint paired with per-asset box bounds `lower <= w <= upper`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BudgetConstraint {
    /// Box constraints only (`lower <= w <= upper`), residual weight held in cash.
    BoxOnly,
    /// Exact equality budget (`sum_i w_i = target_sum`, e.g. `1.0` for fully-invested simplex).
    EqualitySum(f64),
    /// Upper-capped budget (`sum_i w_i <= max_sum`, allowing non-negative cash reserve).
    CappedSum(f64),
}

/// Feasible portfolio constraint polytope for multi-asset Fractional Kelly optimization.
#[derive(Debug, Clone, PartialEq)]
pub struct KellyConstraints {
    /// Per-asset lower bounds `l_i` (`len == N`).
    pub lower: Vec<f64>,
    /// Per-asset upper bounds `u_i` (`len == N`).
    pub upper: Vec<f64>,
    /// Linear sum constraint (`BoxOnly`, `EqualitySum`, or `CappedSum`).
    pub budget: BudgetConstraint,
}

impl KellyConstraints {
    /// Standard long-only fully-invested simplex: `0 <= w_i <= 1`, `sum(w) = 1`.
    pub fn long_only_simplex(n_assets: usize) -> Self {
        Self {
            lower: vec![0.0; n_assets],
            upper: vec![1.0; n_assets],
            budget: BudgetConstraint::EqualitySum(1.0),
        }
    }

    /// Long-only portfolio with cash allowed: `0 <= w_i <= max_weight`, `sum(w) <= max_sum`.
    pub fn long_only_capped(n_assets: usize, max_weight: f64, max_sum: f64) -> Self {
        Self {
            lower: vec![0.0; n_assets],
            upper: vec![max_weight; n_assets],
            budget: BudgetConstraint::CappedSum(max_sum),
        }
    }

    /// Box-constrained fully-invested portfolio: `lower <= w <= upper`, `sum(w) = target_sum`.
    pub fn box_simplex(lower: Vec<f64>, upper: Vec<f64>, target_sum: f64) -> Self {
        Self {
            lower,
            upper,
            budget: BudgetConstraint::EqualitySum(target_sum),
        }
    }

    /// Pure box-constrained portfolio with unconstrained residual cash weight.
    pub fn box_only(lower: Vec<f64>, upper: Vec<f64>) -> Self {
        Self {
            lower,
            upper,
            budget: BudgetConstraint::BoxOnly,
        }
    }

    /// Verifies that the constraint polytope is non-empty and matches `n_assets`.
    pub fn validate(&self, n_assets: usize) -> Result<()> {
        if n_assets == 0 {
            return Err(KellyError::EmptyInput {
                context: "KellyConstraints::validate",
            });
        }
        if self.lower.len() != n_assets {
            return Err(KellyError::InvalidDimension {
                context: "KellyConstraints::lower",
                expected: n_assets,
                actual: self.lower.len(),
            });
        }
        if self.upper.len() != n_assets {
            return Err(KellyError::InvalidDimension {
                context: "KellyConstraints::upper",
                expected: n_assets,
                actual: self.upper.len(),
            });
        }
        let mut sum_l = 0.0_f64;
        let mut sum_u = 0.0_f64;
        for i in 0..n_assets {
            let l = self.lower[i];
            let u = self.upper[i];
            if !l.is_finite() {
                return Err(KellyError::NonFiniteValue {
                    context: "KellyConstraints::lower",
                    index: i,
                    value: l,
                });
            }
            if !u.is_finite() {
                return Err(KellyError::NonFiniteValue {
                    context: "KellyConstraints::upper",
                    index: i,
                    value: u,
                });
            }
            if l > u {
                return Err(KellyError::InfeasibleConstraints {
                    message: format!("asset {i} has lower bound {l} > upper bound {u}"),
                });
            }
            sum_l += l;
            sum_u += u;
        }
        match self.budget {
            BudgetConstraint::BoxOnly => Ok(()),
            BudgetConstraint::EqualitySum(target) => {
                if !target.is_finite() {
                    return Err(KellyError::InvalidParameter {
                        name: "budget.target_sum",
                        message: "target sum must be finite".to_string(),
                    });
                }
                if target < sum_l - 1e-12 || target > sum_u + 1e-12 {
                    return Err(KellyError::InfeasibleConstraints {
                        message: format!(
                            "target sum {target} lies outside achievable range [{sum_l}, {sum_u}]"
                        ),
                    });
                }
                Ok(())
            }
            BudgetConstraint::CappedSum(max_sum) => {
                if !max_sum.is_finite() {
                    return Err(KellyError::InvalidParameter {
                        name: "budget.max_sum",
                        message: "max sum must be finite".to_string(),
                    });
                }
                if sum_l > max_sum + 1e-12 {
                    return Err(KellyError::InfeasibleConstraints {
                        message: format!(
                            "sum of lower bounds {sum_l} exceeds maximum sum {max_sum}"
                        ),
                    });
                }
                Ok(())
            }
        }
    }

    fn project(&self, z: &[f64]) -> Result<(Vec<f64>, f64)> {
        match self.budget {
            BudgetConstraint::BoxOnly => Ok((project_box(z, &self.lower, &self.upper)?, 0.0)),
            BudgetConstraint::EqualitySum(target) => {
                project_box_simplex(z, &self.lower, &self.upper, target)
            }
            BudgetConstraint::CappedSum(max_sum) => {
                project_box_capped_simplex(z, &self.lower, &self.upper, max_sum)
            }
        }
    }

    fn project_into(
        &self,
        z: &[f64],
        ws: &mut ProjectionWorkspace,
        out: &mut [f64],
    ) -> Result<f64> {
        match self.budget {
            BudgetConstraint::BoxOnly => {
                validate_finite_slice(z, "KellyConstraints::project_into")?;
                project_box_into(z, &self.lower, &self.upper, out);
                Ok(0.0)
            }
            BudgetConstraint::EqualitySum(target) => {
                project_box_simplex_into(z, &self.lower, &self.upper, target, ws, out)
            }
            BudgetConstraint::CappedSum(max_sum) => {
                project_box_capped_simplex_into(z, &self.lower, &self.upper, max_sum, ws, out)
            }
        }
    }
}

/// Configuration for the Projected Newton Fractional Kelly optimizer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KellyConfig {
    /// Kelly fraction `kappa in (0, 1]` (`1.0` = full Kelly, `0.5` = half-Kelly).
    pub fraction: f64,
    /// Log-growth objective specification.
    pub objective: KellyObjective,
    /// Fractional scaling rule when using exact empirical log-growth.
    pub scaling: FractionalScaling,
    /// Constant per-period risk-free rate `r_f` (used when no time-varying vector is supplied).
    pub risk_free_rate: f64,
    /// KKT projected-gradient convergence tolerance `||w - Pi_C(w - g)||_inf <= kkt_tol`.
    pub kkt_tol: f64,
    /// Minimum required gross wealth factor `1 + r_{f,t} + w^T r_tilde_t > solvency_eps`.
    pub solvency_eps: f64,
    /// Maximum Projected Newton iterations.
    pub max_iter: usize,
    /// Maximum allowed covariance asymmetry `|Sigma_ij - Sigma_ji|`.
    pub symmetry_tol: f64,
}

impl Default for KellyConfig {
    fn default() -> Self {
        Self {
            fraction: 0.5,
            objective: KellyObjective::QuadraticLogApprox,
            scaling: FractionalScaling::Crra,
            risk_free_rate: 0.0,
            kkt_tol: 1e-12,
            solvency_eps: 1e-12,
            max_iter: 500,
            symmetry_tol: 1e-10,
        }
    }
}

/// Solved Fractional Kelly portfolio and optimality diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct KellyResult {
    /// Optimal risky asset weights `w^*` (`len == N`).
    pub weights: Vec<f64>,
    /// Residual risk-free cash weight `w_0 = 1 - sum(w^*)`.
    pub cash_weight: f64,
    /// Expected per-period log-growth rate under the chosen objective.
    pub expected_log_growth: f64,
    /// Second-order quadratic log-growth rate `r_f + w^T (mu - r_f 1) - 0.5 w^T Sigma w`.
    pub quadratic_log_growth: f64,
    /// Portfolio expected arithmetic return `r_f + w^T (mu - r_f 1)`.
    pub portfolio_mean: f64,
    /// Portfolio volatility `sqrt(w^T * Sigma * w)`.
    pub portfolio_volatility: f64,
    /// Per-period portfolio Sharpe ratio `(portfolio_mean - r_f) / portfolio_volatility`.
    pub sharpe_ratio: f64,
    /// Final projected-gradient KKT optimality residual `||w - Pi_C(w - g)||_inf`.
    pub kkt_residual: f64,
    /// Number of assets binding at their lower box bound.
    pub active_lower_count: usize,
    /// Number of assets binding at their upper box bound.
    pub active_upper_count: usize,
    /// Number of Projected Newton iterations executed.
    pub iterations: usize,
    /// Whether the KKT residual converged within `kkt_tol`.
    pub converged: bool,
}

fn validate_config(config: &KellyConfig) -> Result<()> {
    if !config.fraction.is_finite() || config.fraction <= 0.0 {
        return Err(KellyError::InvalidParameter {
            name: "fraction",
            message: format!(
                "Kelly fraction must be finite and > 0, got {}",
                config.fraction
            ),
        });
    }
    if !config.risk_free_rate.is_finite() || config.risk_free_rate <= -1.0 {
        return Err(KellyError::InvalidParameter {
            name: "risk_free_rate",
            message: format!(
                "risk_free_rate must be finite and > -1, got {}",
                config.risk_free_rate
            ),
        });
    }
    if !config.kkt_tol.is_finite() || config.kkt_tol <= 0.0 {
        return Err(KellyError::InvalidParameter {
            name: "kkt_tol",
            message: format!("kkt_tol must be finite and > 0, got {}", config.kkt_tol),
        });
    }
    if !config.solvency_eps.is_finite() || config.solvency_eps <= 0.0 {
        return Err(KellyError::InvalidParameter {
            name: "solvency_eps",
            message: format!(
                "solvency_eps must be finite and > 0, got {}",
                config.solvency_eps
            ),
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
    Ok(())
}

/// Evaluates exact empirical expected log-wealth growth `(1/T) sum_t ln(1 + r_{f,t} + w^T r_tilde_t)`.
pub fn empirical_log_growth(
    returns: &Matrix,
    weights: &[f64],
    risk_free: Option<&[f64]>,
    default_rf: f64,
) -> Result<f64> {
    let t = returns.nrows();
    let n = returns.ncols();
    if t == 0 || n == 0 {
        return Err(KellyError::EmptyInput {
            context: "kelly::empirical_log_growth",
        });
    }
    if weights.len() != n {
        return Err(KellyError::InvalidDimension {
            context: "kelly::empirical_log_growth weights",
            expected: n,
            actual: weights.len(),
        });
    }
    validate_finite_slice(weights, "kelly::empirical_log_growth weights")?;
    if !default_rf.is_finite() {
        return Err(KellyError::NonFiniteValue {
            context: "kelly::empirical_log_growth default_rf",
            index: 0,
            value: default_rf,
        });
    }
    if let Some(rf) = risk_free {
        if rf.len() != t {
            return Err(KellyError::InvalidDimension {
                context: "kelly::empirical_log_growth risk_free",
                expected: t,
                actual: rf.len(),
            });
        }
        validate_finite_slice(rf, "kelly::empirical_log_growth risk_free")?;
    }

    let raw = returns.as_slice();
    let mut sum_log = NeumaierSum::new();
    for row in 0..t {
        let rf_t = risk_free.map_or(default_rf, |rf| rf[row]);
        let r_row = &raw[row * n..(row + 1) * n];
        let mut dot = NeumaierSum::new();
        for (&w_i, &r_ti) in weights.iter().zip(r_row.iter()) {
            dot.add(w_i * (r_ti - rf_t));
        }
        let x = rf_t + dot.total();
        let s_t = 1.0 + x;
        if !s_t.is_finite() || s_t <= 0.0 {
            return Err(KellyError::InsolventPortfolio {
                period: row,
                gross_return: s_t,
            });
        }
        sum_log.add(x.ln_1p());
    }
    Ok(sum_log.total() / (t as f64))
}

struct KellyNewtonWorkspace {
    g: Vec<f64>,
    g_trial: Vec<f64>,
    h_diag: Vec<f64>,
    z: Vec<f64>,
    w_pg: Vec<f64>,
    w_pg_trial: Vec<f64>,
    d: Vec<f64>,
    trial: Vec<f64>,
    w_trial: Vec<f64>,
    prev_w: Vec<f64>,
    prev_g: Vec<f64>,
    has_prev: bool,
    free_idx: Vec<usize>,
    sub_h: Vec<f64>,
    reg_h: Vec<f64>,
    chol_l: Vec<f64>,
    rhs_u: Vec<f64>,
    rhs_v: Vec<f64>,
    sol_u: Vec<f64>,
    sol_v: Vec<f64>,
    solve_scratch: Vec<f64>,
    proj_ws: ProjectionWorkspace,
}

impl KellyNewtonWorkspace {
    fn new(n: usize) -> Self {
        Self {
            g: vec![0.0_f64; n],
            g_trial: vec![0.0_f64; n],
            h_diag: vec![0.0_f64; n],
            z: vec![0.0_f64; n],
            w_pg: vec![0.0_f64; n],
            w_pg_trial: vec![0.0_f64; n],
            d: vec![0.0_f64; n],
            trial: vec![0.0_f64; n],
            w_trial: vec![0.0_f64; n],
            prev_w: vec![0.0_f64; n],
            prev_g: vec![0.0_f64; n],
            has_prev: false,
            free_idx: Vec::with_capacity(n),
            sub_h: vec![0.0_f64; n * n],
            reg_h: vec![0.0_f64; n * n],
            chol_l: vec![0.0_f64; n * n],
            rhs_u: vec![0.0_f64; n],
            rhs_v: vec![1.0_f64; n],
            sol_u: vec![0.0_f64; n],
            sol_v: vec![0.0_f64; n],
            solve_scratch: vec![0.0_f64; n],
            proj_ws: ProjectionWorkspace::with_capacity(n),
        }
    }
}

fn factor_regularized_submatrix_into(
    sub: &[f64],
    reg_buf: &mut [f64],
    chol_l: &mut [f64],
    k: usize,
) -> Result<()> {
    if cholesky_factor_into(sub, chol_l, k).is_ok() {
        return Ok(());
    }
    let mut max_diag = 0.0_f64;
    for i in 0..k {
        let d = sub[i * k + i].abs();
        if d > max_diag {
            max_diag = d;
        }
    }
    let scale = max_diag.max(1.0);
    for &eps in &[1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2] {
        reg_buf[..k * k].copy_from_slice(&sub[..k * k]);
        let shift = eps * scale;
        for i in 0..k {
            reg_buf[i * k + i] += shift;
        }
        if cholesky_factor_into(&reg_buf[..k * k], &mut chol_l[..k * k], k).is_ok() {
            return Ok(());
        }
    }
    cholesky_factor_into(sub, chol_l, k)
}

/// Computes the Bertsekas / Reduced-KKT Projected Newton direction in-place inside `ws`
/// assembling only the `k x k` free-variable sub-Hessian `H_{FF}` with zero heap allocations.
fn compute_projected_newton_direction_into<FHFree, FHDiag>(
    w: &[f64],
    constraints: &KellyConstraints,
    eps_k: f64,
    lam_proj: f64,
    ws: &mut KellyNewtonWorkspace,
    eval_h_free: &mut FHFree,
    eval_h_diag: &mut FHDiag,
) -> Result<bool>
where
    FHFree: FnMut(&[usize], &mut [f64]) -> Result<()>,
    FHDiag: FnMut(&mut [f64]) -> Result<()>,
{
    let mut sum_w = NeumaierSum::new();
    for &wi in w {
        sum_w.add(wi);
    }
    let w_sum = sum_w.total();

    let equality_active = match constraints.budget {
        BudgetConstraint::BoxOnly => false,
        BudgetConstraint::EqualitySum(_) => true,
        BudgetConstraint::CappedSum(max_sum) => w_sum >= max_sum - eps_k && lam_proj > 0.0,
    };

    ws.free_idx.clear();
    ws.d.fill(0.0);

    if !equality_active {
        // Box-only (or inactive cap) Bertsekas active-set Newton step
        let mut any_binding = false;
        for (i, &wi) in w.iter().enumerate() {
            let gi = ws.g[i];
            let at_lo = wi <= constraints.lower[i] + eps_k && gi > 0.0;
            let at_hi = wi >= constraints.upper[i] - eps_k && gi < 0.0;
            if at_lo || at_hi {
                any_binding = true;
            } else {
                ws.free_idx.push(i);
            }
        }
        if any_binding {
            eval_h_diag(&mut ws.h_diag)?;
            for (i, &wi) in w.iter().enumerate() {
                let gi = ws.g[i];
                let at_lo = wi <= constraints.lower[i] + eps_k && gi > 0.0;
                let at_hi = wi >= constraints.upper[i] - eps_k && gi < 0.0;
                if at_lo || at_hi {
                    let hii = ws.h_diag[i].max(1e-12);
                    ws.d[i] = -gi / hii;
                }
            }
        }
        let k = ws.free_idx.len();
        if k == 0 {
            return Ok(false);
        }
        let kk = k * k;
        eval_h_free(&ws.free_idx, &mut ws.sub_h[..kk])?;
        for (r, &ri) in ws.free_idx.iter().enumerate() {
            ws.rhs_u[r] = -ws.g[ri];
        }
        factor_regularized_submatrix_into(
            &ws.sub_h[..kk],
            &mut ws.reg_h[..kk],
            &mut ws.chol_l[..kk],
            k,
        )?;
        cholesky_solve_into(
            &ws.chol_l[..kk],
            k,
            &ws.rhs_u[..k],
            &mut ws.solve_scratch[..k],
            &mut ws.sol_u[..k],
        )?;
        let mut max_df = 0.0_f64;
        for (pos, &idx) in ws.free_idx.iter().enumerate() {
            let step = ws.sol_u[pos];
            ws.d[idx] = step;
            if step.abs() > max_df {
                max_df = step.abs();
            }
        }
        Ok(max_df > 1e-15)
    } else {
        // Equality-constrained (or active cap) reduced KKT Newton step
        let mut interior_g = NeumaierSum::new();
        let mut interior_count = 0_usize;
        for (i, &wi) in w.iter().enumerate() {
            if wi > constraints.lower[i] + eps_k && wi < constraints.upper[i] - eps_k {
                interior_g.add(ws.g[i]);
                interior_count += 1;
            }
        }
        let nu_hat = if interior_count > 0 {
            -interior_g.total() / (interior_count as f64)
        } else {
            lam_proj
        };

        for (i, &wi) in w.iter().enumerate() {
            let g_tilde = ws.g[i] + nu_hat;
            let at_lo = wi <= constraints.lower[i] + eps_k && g_tilde > 0.0;
            let at_hi = wi >= constraints.upper[i] - eps_k && g_tilde < 0.0;
            if !at_lo && !at_hi {
                ws.free_idx.push(i);
            }
        }

        let k = ws.free_idx.len();
        if k < 2 {
            return Ok(false);
        }

        let kk = k * k;
        eval_h_free(&ws.free_idx, &mut ws.sub_h[..kk])?;
        for (r, &ri) in ws.free_idx.iter().enumerate() {
            ws.rhs_u[r] = ws.g[ri];
            ws.rhs_v[r] = 1.0;
        }

        factor_regularized_submatrix_into(
            &ws.sub_h[..kk],
            &mut ws.reg_h[..kk],
            &mut ws.chol_l[..kk],
            k,
        )?;
        cholesky_solve_into(
            &ws.chol_l[..kk],
            k,
            &ws.rhs_u[..k],
            &mut ws.solve_scratch[..k],
            &mut ws.sol_u[..k],
        )?;
        cholesky_solve_into(
            &ws.chol_l[..kk],
            k,
            &ws.rhs_v[..k],
            &mut ws.solve_scratch[..k],
            &mut ws.sol_v[..k],
        )?;

        let mut sum_u = NeumaierSum::new();
        let mut sum_v = NeumaierSum::new();
        for i in 0..k {
            sum_u.add(ws.sol_u[i]);
            sum_v.add(ws.sol_v[i]);
        }
        let sv = sum_v.total();
        if sv <= 0.0 || !sv.is_finite() {
            return Ok(false);
        }
        let delta_nu = -sum_u.total() / sv;

        let mut max_df = 0.0_f64;
        for (pos, &idx) in ws.free_idx.iter().enumerate() {
            let step = -(ws.sol_u[pos] + delta_nu * ws.sol_v[pos]);
            ws.d[idx] = step;
            if step.abs() > max_df {
                max_df = step.abs();
            }
        }
        Ok(max_df > 1e-14)
    }
}

/// Core generic Projected Newton + safeguarded BB projected-gradient optimizer
/// for minimizing smooth convex `f(w)` over `KellyConstraints` with zero inner-loop allocations.
#[allow(clippy::too_many_arguments)]
fn run_projected_newton<FEvalFG, FHFree, FHDiag, FEvalF, FEvalG>(
    mut w: Vec<f64>,
    constraints: &KellyConstraints,
    kkt_tol: f64,
    max_iter: usize,
    ws: &mut KellyNewtonWorkspace,
    mut eval_f_g: FEvalFG,
    mut eval_h_free: FHFree,
    mut eval_h_diag: FHDiag,
    mut eval_f_only: FEvalF,
    mut eval_g_only: FEvalG,
) -> Result<(Vec<f64>, f64, usize, bool)>
where
    FEvalFG: FnMut(&[f64], &mut [f64]) -> Result<f64>,
    FHFree: FnMut(&[usize], &mut [f64]) -> Result<()>,
    FHDiag: FnMut(&mut [f64]) -> Result<()>,
    FEvalF: FnMut(&[f64]) -> Result<Option<f64>>,
    FEvalG: FnMut(&[f64], &mut [f64]) -> Result<bool>,
{
    let n = w.len();
    ws.has_prev = false;

    let mut iterations = 0_usize;
    let mut last_kkt = f64::INFINITY;

    for iter in 0..=max_iter {
        let f_cur = eval_f_g(&w, &mut ws.g)?;

        for ((zi, &wi), &gi) in ws.z.iter_mut().zip(w.iter()).zip(ws.g.iter()) {
            *zi = wi - gi;
        }
        let lam_proj = constraints.project_into(&ws.z, &mut ws.proj_ws, &mut ws.w_pg)?;

        let mut r_pg_inf = 0.0_f64;
        let mut r_pg_sq = 0.0_f64;
        for (&wi, &wpg) in w.iter().zip(ws.w_pg.iter()) {
            let diff = (wi - wpg).abs();
            if diff > r_pg_inf {
                r_pg_inf = diff;
            }
            r_pg_sq += diff * diff;
        }
        last_kkt = r_pg_inf;
        if r_pg_inf <= kkt_tol {
            return Ok((w, r_pg_inf, iter, true));
        }
        if iter == max_iter {
            iterations = max_iter;
            break;
        }
        iterations = iter + 1;

        let eps_k = 1e-8_f64.min(r_pg_sq.sqrt());

        // Attempt Projected Newton step
        let mut stepped = false;

        if compute_projected_newton_direction_into(
            &w,
            constraints,
            eps_k,
            lam_proj,
            ws,
            &mut eval_h_free,
            &mut eval_h_diag,
        )? {
            let mut alpha = 1.0_f64;
            for _ in 0..50 {
                for ((ti, &wi), &di) in ws.trial.iter_mut().zip(w.iter()).zip(ws.d.iter()) {
                    *ti = wi + alpha * di;
                }
                let _ = constraints.project_into(&ws.trial, &mut ws.proj_ws, &mut ws.w_trial)?;
                let mut diff_norm = 0.0_f64;
                let mut g_dot_step = NeumaierSum::new();
                for ((&wt, &wi), &gi) in ws.w_trial.iter().zip(w.iter()).zip(ws.g.iter()) {
                    let s = wt - wi;
                    if s.abs() > diff_norm {
                        diff_norm = s.abs();
                    }
                    g_dot_step.add(gi * s);
                }
                let directional = g_dot_step.total();
                if diff_norm > 0.0 && directional < 0.0 {
                    if let Some(f_trial) = eval_f_only(&ws.w_trial)? {
                        if f_trial <= f_cur + 1e-4 * directional {
                            stepped = true;
                            break;
                        }
                        // Near float64 objective resolution floor, accept Newton steps that
                        // strictly contract the KKT projected-gradient residual.
                        if f_trial <= f_cur + 1e-14 * (1.0 + f_cur.abs())
                            && eval_g_only(&ws.w_trial, &mut ws.g_trial)?
                        {
                            for ((zi, &wt), &gt) in
                                ws.z.iter_mut()
                                    .zip(ws.w_trial.iter())
                                    .zip(ws.g_trial.iter())
                            {
                                *zi = wt - gt;
                            }
                            let _ = constraints.project_into(
                                &ws.z,
                                &mut ws.proj_ws,
                                &mut ws.w_pg_trial,
                            )?;
                            let mut r_trial = 0.0_f64;
                            for (&wt, &wpgt) in ws.w_trial.iter().zip(ws.w_pg_trial.iter()) {
                                let d = (wt - wpgt).abs();
                                if d > r_trial {
                                    r_trial = d;
                                }
                            }
                            if r_trial <= kkt_tol || r_trial < 0.95 * r_pg_inf {
                                stepped = true;
                                break;
                            }
                        }
                    }
                }
                alpha *= 0.5;
            }
        }

        // Safeguarded Barzilai-Borwein / projected gradient arc fallback
        if !stepped {
            let mut gamma_bb = 1.0_f64;
            if ws.has_prev {
                let mut s_dot_s = NeumaierSum::new();
                let mut s_dot_y = NeumaierSum::new();
                for (((&wi, &pwi), &gi), &pgi) in w
                    .iter()
                    .zip(ws.prev_w.iter())
                    .zip(ws.g.iter())
                    .zip(ws.prev_g.iter())
                {
                    let si = wi - pwi;
                    let yi = gi - pgi;
                    s_dot_s.add(si * si);
                    s_dot_y.add(si * yi);
                }
                let sy = s_dot_y.total();
                let ss = s_dot_s.total();
                if sy > 1e-18 && ss > 0.0 {
                    gamma_bb = (ss / sy).clamp(1e-8, 1e6);
                }
            } else {
                eval_h_diag(&mut ws.h_diag)?;
                let mut tr_h = 0.0_f64;
                for &hd in &ws.h_diag {
                    tr_h += hd;
                }
                let avg_diag = (tr_h / (n as f64)).max(1e-8);
                gamma_bb = (1.0 / avg_diag).clamp(1e-8, 1e6);
            }

            let mut step_len = gamma_bb;
            for _ in 0..60 {
                for ((ti, &wi), &gi) in ws.trial.iter_mut().zip(w.iter()).zip(ws.g.iter()) {
                    *ti = wi - step_len * gi;
                }
                let _ = constraints.project_into(&ws.trial, &mut ws.proj_ws, &mut ws.w_trial)?;
                let mut g_dot_step = NeumaierSum::new();
                let mut max_move = 0.0_f64;
                for ((&wt, &wi), &gi) in ws.w_trial.iter().zip(w.iter()).zip(ws.g.iter()) {
                    let s = wt - wi;
                    if s.abs() > max_move {
                        max_move = s.abs();
                    }
                    g_dot_step.add(gi * s);
                }
                let directional = g_dot_step.total();
                if max_move > 0.0 && directional < 0.0 {
                    if let Some(f_trial) = eval_f_only(&ws.w_trial)? {
                        if f_trial <= f_cur + 1e-4 * directional {
                            stepped = true;
                            break;
                        }
                    }
                }
                step_len *= 0.5;
            }
        }

        if !stepped {
            // Reached numerical resolution floor of objective
            break;
        }

        ws.prev_w.copy_from_slice(&w);
        ws.prev_g.copy_from_slice(&ws.g);
        ws.has_prev = true;
        w.copy_from_slice(&ws.w_trial);
    }

    Ok((w, last_kkt, iterations, last_kkt <= kkt_tol))
}

fn initial_feasible_point(n: usize, constraints: &KellyConstraints) -> Result<Vec<f64>> {
    let seed = match constraints.budget {
        BudgetConstraint::EqualitySum(target) => vec![target / (n as f64); n],
        BudgetConstraint::BoxOnly | BudgetConstraint::CappedSum(_) => vec![0.0_f64; n],
    };
    let (w0, _) = constraints.project(&seed)?;
    Ok(w0)
}

fn count_active_bounds(w: &[f64], constraints: &KellyConstraints) -> (usize, usize) {
    let mut lo = 0_usize;
    let mut hi = 0_usize;
    for (i, &wi) in w.iter().enumerate() {
        if wi <= constraints.lower[i] + 1e-8 {
            lo += 1;
        }
        if wi >= constraints.upper[i] - 1e-8 {
            hi += 1;
        }
    }
    (lo, hi)
}

/// Solves multi-asset Fractional Kelly under the quadratic log-growth approximation
/// using active-set Projected Newton optimization.
pub fn solve_kelly_quadratic(
    mean: &[f64],
    covariance: &Matrix,
    constraints: &KellyConstraints,
    config: &KellyConfig,
) -> Result<KellyResult> {
    validate_config(config)?;
    if !covariance.is_square() {
        return Err(KellyError::InvalidDimension {
            context: "kelly::solve_kelly_quadratic",
            expected: covariance.nrows(),
            actual: covariance.ncols(),
        });
    }
    let n = covariance.nrows();
    if n == 0 {
        return Err(KellyError::EmptyInput {
            context: "kelly::solve_kelly_quadratic",
        });
    }
    if mean.len() != n {
        return Err(KellyError::InvalidDimension {
            context: "kelly::solve_kelly_quadratic mean",
            expected: n,
            actual: mean.len(),
        });
    }
    validate_finite_slice(mean, "kelly::solve_kelly_quadratic mean")?;
    constraints.validate(n)?;
    covariance.validate_symmetric(config.symmetry_tol)?;
    let sigma = covariance.symmetrize()?;
    // Verify positive definiteness of Sigma
    let _ = Cholesky::factor(&sigma)?;

    let rf = config.risk_free_rate;
    let inv_kappa = 1.0 / config.fraction;
    let mu_excess: Vec<f64> = mean.iter().map(|&m| m - rf).collect();

    // Constant Hessian H = (1 / kappa) * Sigma sliced directly from sigma on free subspace
    let s_slice = sigma.as_slice();
    let mut ws = KellyNewtonWorkspace::new(n);
    let mut sw_buf = vec![0.0_f64; n];
    let mut sw_trial_buf = vec![0.0_f64; n];

    let w0 = initial_feasible_point(n, constraints)?;

    let eval_f_only = |w: &[f64]| -> Result<Option<f64>> {
        let q = sym_quad_form_raw(s_slice, n, w);
        let lin = dot_unrolled4(w, &mu_excess);
        let val = -rf - lin + 0.5 * inv_kappa * q;
        if val.is_finite() {
            Ok(Some(val))
        } else {
            Ok(None)
        }
    };

    let eval_g_only = |w: &[f64], g_out: &mut [f64]| -> Result<bool> {
        mat_vec_raw(s_slice, n, n, w, &mut sw_trial_buf);
        for i in 0..n {
            let gi = inv_kappa * sw_trial_buf[i] - mu_excess[i];
            if !gi.is_finite() {
                return Ok(false);
            }
            g_out[i] = gi;
        }
        Ok(true)
    };

    let eval_f_g = |w: &[f64], g_out: &mut [f64]| -> Result<f64> {
        mat_vec_raw(s_slice, n, n, w, &mut sw_buf);
        let q = dot_unrolled4(w, &sw_buf);
        let lin = dot_unrolled4(w, &mu_excess);
        let f_val = -rf - lin + 0.5 * inv_kappa * q;
        for i in 0..n {
            g_out[i] = inv_kappa * sw_buf[i] - mu_excess[i];
        }
        Ok(f_val)
    };

    let eval_h_free = |free: &[usize], sub_out: &mut [f64]| -> Result<()> {
        let k = free.len();
        for (r, &ri) in free.iter().enumerate() {
            let src_row = &s_slice[ri * n..(ri + 1) * n];
            let dst_row = &mut sub_out[r * k..(r + 1) * k];
            for (c, &cj) in free.iter().enumerate() {
                dst_row[c] = inv_kappa * src_row[cj];
            }
        }
        Ok(())
    };

    let eval_h_diag = |diag_out: &mut [f64]| -> Result<()> {
        for (i, d) in diag_out.iter_mut().enumerate() {
            *d = inv_kappa * s_slice[i * n + i];
        }
        Ok(())
    };

    let (weights, kkt_residual, iterations, converged) = run_projected_newton(
        w0,
        constraints,
        config.kkt_tol,
        config.max_iter,
        &mut ws,
        eval_f_g,
        eval_h_free,
        eval_h_diag,
        eval_f_only,
        eval_g_only,
    )?;

    let mut w_sum = NeumaierSum::new();
    for &wi in &weights {
        w_sum.add(wi);
    }
    let cash_weight = 1.0 - w_sum.total();
    let excess_mean = dot_product(&weights, &mu_excess)?;
    let portfolio_mean = rf + excess_mean;
    let var_p = sigma.quad_form(&weights)?.max(0.0);
    let portfolio_volatility = var_p.sqrt();
    let quadratic_log_growth = portfolio_mean - 0.5 * var_p;
    let sharpe_ratio = if portfolio_volatility > 0.0 {
        excess_mean / portfolio_volatility
    } else {
        0.0
    };
    let (active_lower_count, active_upper_count) = count_active_bounds(&weights, constraints);

    Ok(KellyResult {
        weights,
        cash_weight,
        expected_log_growth: quadratic_log_growth,
        quadratic_log_growth,
        portfolio_mean,
        portfolio_volatility,
        sharpe_ratio,
        kkt_residual,
        active_lower_count,
        active_upper_count,
        iterations,
        converged,
    })
}

fn min_gross_return(excess_returns: &Matrix, rf_vec: &[f64], w: &[f64]) -> (f64, usize) {
    let t = excess_returns.nrows();
    let n = excess_returns.ncols();
    let raw = excess_returns.as_slice();
    let mut min_s = f64::INFINITY;
    let mut min_t = 0_usize;
    for (row, &rf_t) in rf_vec.iter().enumerate().take(t) {
        let r_row = &raw[row * n..(row + 1) * n];
        let dot = dot_unrolled4(w, r_row);
        let s = 1.0 + rf_t + dot;
        if s < min_s {
            min_s = s;
            min_t = row;
        }
    }
    (min_s, min_t)
}

fn find_solvent_initial_point(
    excess_returns: &Matrix,
    rf_vec: &[f64],
    constraints: &KellyConstraints,
    solvency_eps: f64,
    ws: &mut KellyNewtonWorkspace,
) -> Result<Vec<f64>> {
    let n = excess_returns.ncols();
    let cand0 = initial_feasible_point(n, constraints)?;
    if min_gross_return(excess_returns, rf_vec, &cand0).0 > solvency_eps {
        return Ok(cand0);
    }
    for i in 0..n {
        ws.trial[i] = 0.5 * (constraints.lower[i] + constraints.upper[i]);
    }
    let _ = constraints.project_into(&ws.trial, &mut ws.proj_ws, &mut ws.w_trial)?;
    if min_gross_return(excess_returns, rf_vec, &ws.w_trial).0 > solvency_eps {
        return Ok(ws.w_trial.clone());
    }

    // Phase-I smooth max-min solvency search via projected subgradient on min_t s_t(w)
    let mut w = cand0;
    let raw = excess_returns.as_slice();
    for step in 0..200 {
        let (min_s, worst_t) = min_gross_return(excess_returns, rf_vec, &w);
        if min_s > solvency_eps {
            return Ok(w);
        }
        let row = &raw[worst_t * n..(worst_t + 1) * n];
        let norm_sq = dot_unrolled4(row, row);
        if norm_sq <= 0.0 {
            break;
        }
        let step_size =
            (solvency_eps * 10.0 - min_s).max(0.05) / (norm_sq * ((step / 20 + 1) as f64));
        for i in 0..n {
            ws.trial[i] = w[i] + step_size * row[i];
        }
        let _ = constraints.project_into(&ws.trial, &mut ws.proj_ws, &mut w)?;
    }

    let (min_s, worst_t) = min_gross_return(excess_returns, rf_vec, &w);
    if min_s > solvency_eps {
        Ok(w)
    } else {
        Err(KellyError::InsolventPortfolio {
            period: worst_t,
            gross_return: min_s,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_empirical_hessian_band(
    ex_slice: &[f64],
    h_coefs: &[f64],
    t: usize,
    n: usize,
    row_start: usize,
    row_end: usize,
    band_out: &mut [f64],
) {
    let mut r = 0_usize;
    while r + 4 <= t {
        let r0 = &ex_slice[r * n..(r + 1) * n];
        let r1 = &ex_slice[(r + 1) * n..(r + 2) * n];
        let r2 = &ex_slice[(r + 2) * n..(r + 3) * n];
        let r3 = &ex_slice[(r + 3) * n..(r + 4) * n];
        let hc0 = h_coefs[r];
        let hc1 = h_coefs[r + 1];
        let hc2 = h_coefs[r + 2];
        let hc3 = h_coefs[r + 3];
        for i in row_start..row_end {
            let local_i = i - row_start;
            let h_row = &mut band_out[local_i * n + i..(local_i + 1) * n];
            axpy4_rows_unrolled4(
                h_row,
                hc0 * r0[i],
                &r0[i..],
                hc1 * r1[i],
                &r1[i..],
                hc2 * r2[i],
                &r2[i..],
                hc3 * r3[i],
                &r3[i..],
            );
        }
        r += 4;
    }
    while r < t {
        let r_row = &ex_slice[r * n..(r + 1) * n];
        let hc = h_coefs[r];
        for i in row_start..row_end {
            let hi = hc * r_row[i];
            if hi != 0.0 {
                let local_i = i - row_start;
                let h_row = &mut band_out[local_i * n + i..(local_i + 1) * n];
                axpy_unrolled4(h_row, hi, &r_row[i..]);
            }
        }
        r += 1;
    }
}

/// Solves multi-asset Fractional Kelly directly on the empirical return panel `R (T x N)`
/// using exact empirical log-growth / CRRA Projected Newton optimization.
pub fn solve_kelly_empirical(
    returns: &Matrix,
    risk_free: Option<&[f64]>,
    constraints: &KellyConstraints,
    config: &KellyConfig,
) -> Result<KellyResult> {
    solve_kelly_empirical_parallel(returns, risk_free, constraints, config, Some(1))
}

/// Solves multi-asset Fractional Kelly directly on the empirical return panel `R (T x N)`
/// using up to `n_threads` worker threads via `std::thread::scope` for high-dimensional
/// Hessian assembly. Produces bit-exact results identical to [`solve_kelly_empirical`].
pub fn solve_kelly_empirical_parallel(
    returns: &Matrix,
    risk_free: Option<&[f64]>,
    constraints: &KellyConstraints,
    config: &KellyConfig,
    n_threads: Option<usize>,
) -> Result<KellyResult> {
    validate_config(config)?;
    let t = returns.nrows();
    let n = returns.ncols();
    if t == 0 || n == 0 {
        return Err(KellyError::EmptyInput {
            context: "kelly::solve_kelly_empirical",
        });
    }
    if t < 2 {
        return Err(KellyError::InsufficientObservations {
            context: "kelly::solve_kelly_empirical",
            required: 2,
            actual: t,
        });
    }
    constraints.validate(n)?;

    let rf_vec: Vec<f64> = match risk_free {
        Some(rf) => {
            if rf.len() != t {
                return Err(KellyError::InvalidDimension {
                    context: "kelly::solve_kelly_empirical risk_free",
                    expected: t,
                    actual: rf.len(),
                });
            }
            validate_finite_slice(rf, "kelly::solve_kelly_empirical risk_free")?;
            for (idx, &v) in rf.iter().enumerate() {
                if v <= -1.0 {
                    return Err(KellyError::InvalidParameter {
                        name: "risk_free",
                        message: format!("risk-free rate at period {idx} is {v} <= -1.0"),
                    });
                }
            }
            rf.to_vec()
        }
        None => vec![config.risk_free_rate; t],
    };

    // Handle CashBlend fractional scaling: solve full Kelly first, then scale risky weights by kappa
    if config.scaling == FractionalScaling::CashBlend && (config.fraction - 1.0).abs() > 1e-15 {
        let mut full_cfg = *config;
        full_cfg.fraction = 1.0;
        full_cfg.scaling = FractionalScaling::Crra;
        let full_res =
            solve_kelly_empirical_parallel(returns, risk_free, constraints, &full_cfg, n_threads)?;
        let weights: Vec<f64> = full_res
            .weights
            .iter()
            .map(|&wi| config.fraction * wi)
            .collect();
        return build_empirical_result(
            returns,
            &rf_vec,
            weights,
            constraints,
            full_res.kkt_residual,
            full_res.iterations,
            full_res.converged,
        );
    }

    // Build excess return matrix R_tilde[t, i] = R[t, i] - rf[t] with 4x unrolling
    let raw = returns.as_slice();
    let mut excess_data = vec![0.0_f64; t * n];
    for row in 0..t {
        let rf_t = rf_vec[row];
        let src = &raw[row * n..(row + 1) * n];
        let dst = &mut excess_data[row * n..(row + 1) * n];
        let (sc, sr) = src.as_chunks::<4>();
        let (dc, dr) = dst.as_chunks_mut::<4>();
        for (d4, s4) in dc.iter_mut().zip(sc.iter()) {
            d4[0] = s4[0] - rf_t;
            d4[1] = s4[1] - rf_t;
            d4[2] = s4[2] - rf_t;
            d4[3] = s4[3] - rf_t;
        }
        for (dv, &sv) in dr.iter_mut().zip(sr.iter()) {
            *dv = sv - rf_t;
        }
    }
    let excess_returns = Matrix::new(t, n, excess_data)?;
    let ex_slice = excess_returns.as_slice();

    let mut ws = KellyNewtonWorkspace::new(n);
    let w0 = find_solvent_initial_point(
        &excess_returns,
        &rf_vec,
        constraints,
        config.solvency_eps,
        &mut ws,
    )?;
    let gamma = 1.0 / config.fraction;
    let is_log_utility = (gamma - 1.0).abs() <= 1e-12;
    let inv_t = 1.0 / (t as f64);
    let solv_eps = config.solvency_eps;

    let mut g_coefs = vec![0.0_f64; t];
    let mut g_trial_coefs = vec![0.0_f64; t];
    let h_coefs = std::cell::RefCell::new(vec![0.0_f64; t]);
    let mut ex_free_buf: Vec<f64> = Vec::new();

    let eval_f_only = |w: &[f64]| -> Result<Option<f64>> {
        let mut sum = NeumaierSum::new();
        for row in 0..t {
            let r_row = &ex_slice[row * n..(row + 1) * n];
            let x = rf_vec[row] + dot_unrolled4(w, r_row);
            let s = 1.0 + x;
            if !s.is_finite() || s <= solv_eps {
                return Ok(None);
            }
            if is_log_utility {
                sum.add(-x.ln_1p());
            } else {
                let u = ((1.0 - gamma) * x.ln_1p()).exp_m1() / (1.0 - gamma);
                sum.add(-u);
            }
        }
        let val = sum.total() * inv_t;
        if val.is_finite() {
            Ok(Some(val))
        } else {
            Ok(None)
        }
    };

    let eval_g_only = |w: &[f64], g_out: &mut [f64]| -> Result<bool> {
        for row in 0..t {
            let r_row = &ex_slice[row * n..(row + 1) * n];
            let x = rf_vec[row] + dot_unrolled4(w, r_row);
            let s = 1.0 + x;
            if !s.is_finite() || s <= solv_eps {
                return Ok(false);
            }
            if is_log_utility {
                g_trial_coefs[row] = -(1.0 / s) * inv_t;
            } else {
                let s_neg_g = (-gamma * x.ln_1p()).exp();
                if !s_neg_g.is_finite() {
                    return Ok(false);
                }
                g_trial_coefs[row] = -s_neg_g * inv_t;
            }
        }
        g_out.fill(0.0);
        let mut r = 0_usize;
        while r + 4 <= t {
            let r0 = &ex_slice[r * n..(r + 1) * n];
            let r1 = &ex_slice[(r + 1) * n..(r + 2) * n];
            let r2 = &ex_slice[(r + 2) * n..(r + 3) * n];
            let r3 = &ex_slice[(r + 3) * n..(r + 4) * n];
            axpy4_rows_unrolled4(
                g_out,
                g_trial_coefs[r],
                r0,
                g_trial_coefs[r + 1],
                r1,
                g_trial_coefs[r + 2],
                r2,
                g_trial_coefs[r + 3],
                r3,
            );
            r += 4;
        }
        while r < t {
            let r_row = &ex_slice[r * n..(r + 1) * n];
            axpy_unrolled4(g_out, g_trial_coefs[r], r_row);
            r += 1;
        }
        Ok(g_out.iter().all(|v| v.is_finite()))
    };

    let eval_f_g = |w: &[f64], g_out: &mut [f64]| -> Result<f64> {
        let mut hc_guard = h_coefs.borrow_mut();
        let mut f_sum = NeumaierSum::new();
        for row in 0..t {
            let r_row = &ex_slice[row * n..(row + 1) * n];
            let x = rf_vec[row] + dot_unrolled4(w, r_row);
            let s = 1.0 + x;
            if !s.is_finite() || s <= solv_eps {
                return Err(KellyError::InsolventPortfolio {
                    period: row,
                    gross_return: s,
                });
            }
            if is_log_utility {
                f_sum.add(-x.ln_1p());
                let inv_s = 1.0 / s;
                g_coefs[row] = -inv_s * inv_t;
                hc_guard[row] = (inv_s * inv_s) * inv_t;
            } else {
                let l1p = x.ln_1p();
                let u = ((1.0 - gamma) * l1p).exp_m1() / (1.0 - gamma);
                f_sum.add(-u);
                let s_neg_g = (-gamma * l1p).exp();
                g_coefs[row] = -s_neg_g * inv_t;
                hc_guard[row] = (gamma * s_neg_g / s) * inv_t;
            }
        }

        g_out.fill(0.0);
        let mut r = 0_usize;
        while r + 4 <= t {
            let r0 = &ex_slice[r * n..(r + 1) * n];
            let r1 = &ex_slice[(r + 1) * n..(r + 2) * n];
            let r2 = &ex_slice[(r + 2) * n..(r + 3) * n];
            let r3 = &ex_slice[(r + 3) * n..(r + 4) * n];
            axpy4_rows_unrolled4(
                g_out,
                g_coefs[r],
                r0,
                g_coefs[r + 1],
                r1,
                g_coefs[r + 2],
                r2,
                g_coefs[r + 3],
                r3,
            );
            r += 4;
        }
        while r < t {
            let r_row = &ex_slice[r * n..(r + 1) * n];
            axpy_unrolled4(g_out, g_coefs[r], r_row);
            r += 1;
        }
        validate_finite_slice(g_out, "kelly::solve_kelly_empirical gradient")?;
        validate_finite_slice(&hc_guard, "kelly::solve_kelly_empirical hessian weights")?;
        let f_val = f_sum.total() * inv_t;
        if !f_val.is_finite() {
            return Err(KellyError::NonFiniteValue {
                context: "kelly::solve_kelly_empirical objective",
                index: 0,
                value: f_val,
            });
        }
        Ok(f_val)
    };

    let eval_h_free = |free: &[usize], sub_out: &mut [f64]| -> Result<()> {
        let k = free.len();
        let hc_guard = h_coefs.borrow();
        let hc_ref = hc_guard.as_slice();
        sub_out.fill(0.0);

        let (mat_slice, stride) = if k == n && free.iter().enumerate().all(|(i, &c)| i == c) {
            (ex_slice, n)
        } else {
            ex_free_buf.resize(t * k, 0.0);
            for row in 0..t {
                let src = &ex_slice[row * n..(row + 1) * n];
                let dst = &mut ex_free_buf[row * k..(row + 1) * k];
                for (pos, &col) in free.iter().enumerate() {
                    dst[pos] = src[col];
                }
            }
            (ex_free_buf.as_slice(), k)
        };

        let work = t.saturating_mul(k).saturating_mul(k);
        let hess_threads = if work >= 1_500_000 {
            resolve_thread_count(n_threads, k)
        } else {
            1
        };

        if hess_threads <= 1 {
            accumulate_empirical_hessian_band(mat_slice, hc_ref, t, stride, 0, k, sub_out);
        } else {
            let bands = split_upper_triangle_bands(k, hess_threads);
            thread::scope(|s| {
                let mut rest = &mut sub_out[..];
                for &(row_start, row_end) in &bands {
                    let band_len = (row_end - row_start) * k;
                    let (band_out, next_rest) = rest.split_at_mut(band_len);
                    rest = next_rest;
                    s.spawn(move || {
                        accumulate_empirical_hessian_band(
                            mat_slice, hc_ref, t, stride, row_start, row_end, band_out,
                        );
                    });
                }
            });
        }

        for i in 0..k {
            for j in (i + 1)..k {
                sub_out[j * k + i] = sub_out[i * k + j];
            }
        }
        validate_finite_slice(sub_out, "kelly::solve_kelly_empirical hessian")?;
        Ok(())
    };

    let eval_h_diag = |diag_out: &mut [f64]| -> Result<()> {
        let hc_guard = h_coefs.borrow();
        diag_out.fill(0.0);
        for row in 0..t {
            let hc = hc_guard[row];
            let r_row = &ex_slice[row * n..(row + 1) * n];
            for (hd, &rv) in diag_out.iter_mut().zip(r_row.iter()) {
                *hd += hc * rv * rv;
            }
        }
        validate_finite_slice(diag_out, "kelly::solve_kelly_empirical hessian diag")?;
        Ok(())
    };

    let (weights, kkt_residual, iterations, converged) = run_projected_newton(
        w0,
        constraints,
        config.kkt_tol,
        config.max_iter,
        &mut ws,
        eval_f_g,
        eval_h_free,
        eval_h_diag,
        eval_f_only,
        eval_g_only,
    )?;

    build_empirical_result(
        returns,
        &rf_vec,
        weights,
        constraints,
        kkt_residual,
        iterations,
        converged,
    )
}

fn build_empirical_result(
    returns: &Matrix,
    rf_vec: &[f64],
    weights: Vec<f64>,
    constraints: &KellyConstraints,
    kkt_residual: f64,
    iterations: usize,
    converged: bool,
) -> Result<KellyResult> {
    let t = returns.nrows();
    let mut rf_sum = NeumaierSum::new();
    for &r in rf_vec {
        rf_sum.add(r);
    }
    let avg_rf = rf_sum.total() / (t as f64);

    let expected_log_growth = empirical_log_growth(returns, &weights, Some(rf_vec), avg_rf)?;

    let mut w_sum = NeumaierSum::new();
    for &wi in &weights {
        w_sum.add(wi);
    }
    let cash_weight = 1.0 - w_sum.total();

    // Compute portfolio arithmetic mean and volatility from sample covariance
    let sample_est = sample_covariance(returns, DofConvention::Unbiased);
    let (portfolio_mean, portfolio_volatility, quadratic_log_growth, sharpe_ratio) =
        match sample_est {
            Ok(est) => {
                let mu_excess: Vec<f64> = est.mean.iter().map(|&m| m - avg_rf).collect();
                let ex_mean = dot_product(&weights, &mu_excess)?;
                let p_mean = avg_rf + ex_mean;
                let var_p = est.covariance.quad_form(&weights)?.max(0.0);
                let p_vol = var_p.sqrt();
                let quad_g = p_mean - 0.5 * var_p;
                let sr = if p_vol > 0.0 { ex_mean / p_vol } else { 0.0 };
                (p_mean, p_vol, quad_g, sr)
            }
            Err(_) => {
                // Fallback if an asset has zero variance: compute directly on realized portfolio returns
                let raw = returns.as_slice();
                let n = returns.ncols();
                let mut port_rets = Vec::with_capacity(t);
                let mut mean_acc = NeumaierSum::new();
                for row in 0..t {
                    let rf_t = rf_vec[row];
                    let mut dot = 0.0_f64;
                    for col in 0..n {
                        dot += weights[col] * (raw[row * n + col] - rf_t);
                    }
                    let rp = rf_t + dot;
                    port_rets.push(rp);
                    mean_acc.add(rp);
                }
                let p_mean = mean_acc.total() / (t as f64);
                let mut var_acc = NeumaierSum::new();
                for &rp in &port_rets {
                    let d = rp - p_mean;
                    var_acc.add(d * d);
                }
                let var_p = var_acc.total() / ((t - 1) as f64);
                let p_vol = var_p.max(0.0).sqrt();
                let quad_g = p_mean - 0.5 * var_p;
                let sr = if p_vol > 0.0 {
                    (p_mean - avg_rf) / p_vol
                } else {
                    0.0
                };
                (p_mean, p_vol, quad_g, sr)
            }
        };

    let (active_lower_count, active_upper_count) = count_active_bounds(&weights, constraints);

    Ok(KellyResult {
        weights,
        cash_weight,
        expected_log_growth,
        quadratic_log_growth,
        portfolio_mean,
        portfolio_volatility,
        sharpe_ratio,
        kkt_residual,
        active_lower_count,
        active_upper_count,
        iterations,
        converged,
    })
}
