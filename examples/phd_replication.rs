//! Deepening Pass 3 — Worked PhD Empirical Replication & Monte Carlo Power Study.
//!
//! Run with:
//! ```bash
//! cargo run --release --example phd_replication
//! # Optional: pass an empirical wide-format return CSV
//! cargo run --release --example phd_replication -- --data benchmarks/data/empirical.csv
//! ```
//!
//! Sections:
//! - Part 1A: Monte Carlo finite-sample covariance & portfolio estimation
//!   (`N = 10`, `T in {60, 120, 252, 504}`, `S = 200` replications).
//! - Part 1B: Monte Carlo finite-sample bias, RMSE, empirical size, power, and
//!   95% CI coverage for annualized Sharpe inference (Mertens asymptotic PSR
//!   vs. Politis-Romano stationary block bootstrap) under i.i.d. Gaussian and
//!   fat-tailed AR(1) Student-t(5) DGPs.
//! - Part 2: Worked multi-asset purged walk-forward empirical-style horse race
//!   across 7 strategies with exact two-pass Deflated Sharpe Ratio (DSR),
//!   effective bets `N_eff`, conditioning diagnostics, transaction-cost
//!   sensitivity sweep, and publication-ready LaTeX `booktabs` + `threeparttable`
//!   tables.

#![forbid(unsafe_code)]

use std::env;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Instant;

use kelly_core::backtest::{
    compute_performance_metrics, run_walk_forward, AllocationStrategy, BacktestResult,
    BootstrapConfig, PerformanceMetrics, TransactionCostModel, WalkForwardConfig, WindowMode,
};
use kelly_core::covariance::{
    estimate_covariance, CovarianceEstimator, DofConvention, ShrinkageTarget,
};
use kelly_core::erc::{risk_contributions, solve_erc, RiskBudgetConfig};
use kelly_core::hrp::{solve_hrp, HrpConfig, LinkageMethod};
use kelly_core::io::{MissingPolicy, ReturnPanel};
use kelly_core::kelly::{
    solve_kelly_quadratic, FractionalScaling, KellyConfig, KellyConstraints, KellyObjective,
};
use kelly_core::linalg::{dot_product, normal_inv_cdf, Cholesky, Matrix, SymmetricEigen};
use kelly_core::rng::Xoshiro256PlusPlus;

const PERIODS_PER_YEAR_DAILY: f64 = 252.0;
const PERIODS_PER_YEAR_MONTHLY: f64 = 12.0;
const SAMPLE_SIZES: [usize; 4] = [60, 120, 252, 504];
const MC_REPS: usize = 200;
const MC_BOOT_REPS: usize = 200;
const TRUE_SHARPES: [f64; 3] = [0.0, 0.5, 1.0];

// =============================================================================
// Shared helpers
// =============================================================================

fn frobenius_diff(a: &Matrix, b: &Matrix) -> f64 {
    let sa = a.as_slice();
    let sb = b.as_slice();
    let mut sum_sq = 0.0_f64;
    for (&va, &vb) in sa.iter().zip(sb.iter()) {
        let d = va - vb;
        sum_sq += d * d;
    }
    sum_sq.sqrt()
}

fn l2_diff(a: &[f64], b: &[f64]) -> f64 {
    let mut sum_sq = 0.0_f64;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        let d = va - vb;
        sum_sq += d * d;
    }
    sum_sq.sqrt()
}

fn condition_number(mat: &Matrix) -> Result<f64, Box<dyn Error>> {
    let eig = SymmetricEigen::decompose(mat, 100, 1e-13)?;
    Ok(eig.condition_number()?)
}

fn true_quadratic_log_growth(
    w: &[f64],
    mu0: &[f64],
    sigma0: &Matrix,
    rf: f64,
) -> Result<f64, Box<dyn Error>> {
    let mut excess_ret = 0.0_f64;
    for (&wi, &mui) in w.iter().zip(mu0.iter()) {
        excess_ret += wi * (mui - rf);
    }
    let var_p = sigma0.quad_form(w)?;
    Ok(rf + excess_ret - 0.5 * var_p)
}

fn effective_bets(rel_rc: &[f64]) -> f64 {
    let mut sum_sq = 0.0_f64;
    for &r in rel_rc {
        sum_sq += r * r;
    }
    if sum_sq > 0.0 {
        1.0 / sum_sq
    } else {
        0.0
    }
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    values.iter().sum::<f64>() / (values.len() as f64)
}

fn sample_variance(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let m = mean(values);
    let ss: f64 = values.iter().map(|v| (v - m) * (v - m)).sum();
    ss / ((values.len() - 1) as f64)
}

// =============================================================================
// Part 1A: Monte Carlo Finite-Sample Covariance & Portfolio Estimation
// =============================================================================

struct PopulationDgp {
    n_assets: usize,
    rf_daily: f64,
    mu0: Vec<f64>,
    sigma0: Matrix,
    chol_lower: Matrix,
    erc_w: Vec<f64>,
    erc_vol: f64,
    hrp_vol: f64,
    kelly_g_true: f64,
}

#[derive(Clone, Copy)]
struct PortfolioRepMetrics {
    frob_samp: f64,
    frob_lw: f64,
    cond_samp: f64,
    cond_lw: f64,
    delta_lw: f64,
    erc_samp_vol_err: f64,
    erc_samp_oos_excess: f64,
    erc_samp_w_l2: f64,
    erc_lw_vol_err: f64,
    erc_lw_oos_excess: f64,
    erc_lw_w_l2: f64,
    hrp_lw_oos_excess: f64,
    kelly_samp_g_err: f64,
    kelly_samp_g_shortfall: f64,
    kelly_lw_g_err: f64,
    kelly_lw_g_shortfall: f64,
}

struct PortfolioSummaryRow {
    t: usize,
    frob_samp: f64,
    frob_lw: f64,
    cond_samp: f64,
    cond_lw: f64,
    delta_lw: f64,
    erc_samp_vol_bias_bps: f64,
    erc_samp_vol_rmse_bps: f64,
    erc_samp_oos_bps: f64,
    erc_samp_w_rmse: f64,
    erc_lw_vol_bias_bps: f64,
    erc_lw_vol_rmse_bps: f64,
    erc_lw_oos_bps: f64,
    erc_lw_w_rmse: f64,
    hrp_lw_oos_bps: f64,
    kelly_samp_g_bias_bps: f64,
    kelly_samp_g_rmse_bps: f64,
    kelly_samp_shortfall_bps: f64,
    kelly_lw_g_rmse_bps: f64,
    kelly_lw_shortfall_bps: f64,
}

fn build_population_dgp() -> Result<PopulationDgp, Box<dyn Error>> {
    let n_assets = 10_usize;
    let n_sectors = 3_usize;
    let rho_intra = 0.60_f64;
    let rho_inter = 0.15_f64;
    let rf_daily = 0.03_f64 / PERIODS_PER_YEAR_DAILY;

    let inv_sqrt_a = 1.0 / PERIODS_PER_YEAR_DAILY.sqrt();
    let inv_a = 1.0 / PERIODS_PER_YEAR_DAILY;

    let mut vols = Vec::with_capacity(n_assets);
    let mut mu0 = Vec::with_capacity(n_assets);
    for i in 0..n_assets {
        let frac = (i as f64) / ((n_assets - 1) as f64);
        let ann_vol = 0.10 + 0.20 * frac;
        let ann_mu = 0.03 + 0.09 * frac;
        vols.push(ann_vol * inv_sqrt_a);
        mu0.push(ann_mu * inv_a);
    }

    let sectors: Vec<usize> = (0..n_assets).map(|i| i % n_sectors).collect();
    let sigma0 = Matrix::from_fn(n_assets, n_assets, |i, j| {
        if i == j {
            vols[i] * vols[i]
        } else {
            let rho = if sectors[i] == sectors[j] {
                rho_intra
            } else {
                rho_inter
            };
            rho * vols[i] * vols[j]
        }
    })?;

    let chol = Cholesky::factor(&sigma0)?;
    let chol_lower = chol.lower().clone();

    let erc_cfg = RiskBudgetConfig::default();
    let erc_oracle = solve_erc(&sigma0, &erc_cfg)?;

    let hrp_cfg = HrpConfig {
        linkage: LinkageMethod::Ward,
        ..HrpConfig::default()
    };
    let hrp_oracle = solve_hrp(&sigma0, &hrp_cfg)?;

    let kelly_constraints = KellyConstraints::long_only_capped(n_assets, 0.35, 1.0);
    let kelly_cfg = KellyConfig {
        fraction: 0.5,
        objective: KellyObjective::QuadraticLogApprox,
        scaling: FractionalScaling::Crra,
        risk_free_rate: rf_daily,
        ..KellyConfig::default()
    };
    let kelly_oracle = solve_kelly_quadratic(&mu0, &sigma0, &kelly_constraints, &kelly_cfg)?;
    let kelly_g_true = true_quadratic_log_growth(&kelly_oracle.weights, &mu0, &sigma0, rf_daily)?;

    Ok(PopulationDgp {
        n_assets,
        rf_daily,
        mu0,
        sigma0,
        chol_lower,
        erc_w: erc_oracle.weights,
        erc_vol: erc_oracle.portfolio_volatility,
        hrp_vol: hrp_oracle.portfolio_volatility,
        kelly_g_true,
    })
}

fn simulate_gaussian_panel(
    dgp: &PopulationDgp,
    t: usize,
    rng: &mut Xoshiro256PlusPlus,
) -> Result<Matrix, String> {
    let n = dgp.n_assets;
    let l = dgp.chol_lower.as_slice();
    let mut data = vec![0.0_f64; t * n];
    let mut z = vec![0.0_f64; n];

    for row in 0..t {
        for zi in &mut z {
            *zi = rng.next_standard_normal();
        }
        let dst = &mut data[row * n..(row + 1) * n];
        for (i, slot) in dst.iter_mut().enumerate() {
            let mut acc = dgp.mu0[i];
            let l_row = i * n;
            for (j, &zj) in z.iter().enumerate().take(i + 1) {
                acc += l[l_row + j] * zj;
            }
            *slot = acc;
        }
    }

    Matrix::new(t, n, data).map_err(|e| e.to_string())
}

fn run_portfolio_mc_rep(
    dgp: &PopulationDgp,
    t: usize,
    seed: u64,
) -> Result<PortfolioRepMetrics, String> {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let returns = simulate_gaussian_panel(dgp, t, &mut rng)?;

    let est_samp = CovarianceEstimator::Sample {
        ddof: DofConvention::Unbiased,
    };
    let est_lw = CovarianceEstimator::LedoitWolf {
        target: ShrinkageTarget::ConstantCorrelation,
        ddof: DofConvention::Unbiased,
    };

    let cov_samp = estimate_covariance(&returns, &est_samp).map_err(|e| e.to_string())?;
    let cov_lw = estimate_covariance(&returns, &est_lw).map_err(|e| e.to_string())?;

    let frob_samp = frobenius_diff(&cov_samp.covariance, &dgp.sigma0);
    let frob_lw = frobenius_diff(&cov_lw.covariance, &dgp.sigma0);
    let cond_samp = SymmetricEigen::decompose(&cov_samp.covariance, 100, 1e-13)
        .and_then(|e| e.condition_number())
        .map_err(|e| e.to_string())?;
    let cond_lw = SymmetricEigen::decompose(&cov_lw.covariance, 100, 1e-13)
        .and_then(|e| e.condition_number())
        .map_err(|e| e.to_string())?;
    let delta_lw = cov_lw.shrinkage_intensity.unwrap_or(0.0);

    let erc_cfg = RiskBudgetConfig::default();
    let erc_samp = solve_erc(&cov_samp.covariance, &erc_cfg).map_err(|e| e.to_string())?;
    let erc_lw = solve_erc(&cov_lw.covariance, &erc_cfg).map_err(|e| e.to_string())?;

    let erc_samp_oos = dgp
        .sigma0
        .quad_form(&erc_samp.weights)
        .map_err(|e| e.to_string())?
        .max(0.0)
        .sqrt();
    let erc_lw_oos = dgp
        .sigma0
        .quad_form(&erc_lw.weights)
        .map_err(|e| e.to_string())?
        .max(0.0)
        .sqrt();

    let hrp_cfg = HrpConfig {
        linkage: LinkageMethod::Ward,
        ..HrpConfig::default()
    };
    let hrp_lw = solve_hrp(&cov_lw.covariance, &hrp_cfg).map_err(|e| e.to_string())?;
    let hrp_lw_oos = dgp
        .sigma0
        .quad_form(&hrp_lw.weights)
        .map_err(|e| e.to_string())?
        .max(0.0)
        .sqrt();

    let kelly_constraints = KellyConstraints::long_only_capped(dgp.n_assets, 0.35, 1.0);
    let kelly_cfg = KellyConfig {
        fraction: 0.5,
        objective: KellyObjective::QuadraticLogApprox,
        scaling: FractionalScaling::Crra,
        risk_free_rate: dgp.rf_daily,
        ..KellyConfig::default()
    };
    let kelly_samp = solve_kelly_quadratic(
        &cov_samp.mean,
        &cov_samp.covariance,
        &kelly_constraints,
        &kelly_cfg,
    )
    .map_err(|e| e.to_string())?;
    let kelly_lw = solve_kelly_quadratic(
        &cov_lw.mean,
        &cov_lw.covariance,
        &kelly_constraints,
        &kelly_cfg,
    )
    .map_err(|e| e.to_string())?;

    let kelly_samp_g_true =
        true_quadratic_log_growth(&kelly_samp.weights, &dgp.mu0, &dgp.sigma0, dgp.rf_daily)
            .map_err(|e| e.to_string())?;
    let kelly_lw_g_true =
        true_quadratic_log_growth(&kelly_lw.weights, &dgp.mu0, &dgp.sigma0, dgp.rf_daily)
            .map_err(|e| e.to_string())?;

    Ok(PortfolioRepMetrics {
        frob_samp,
        frob_lw,
        cond_samp,
        cond_lw,
        delta_lw,
        erc_samp_vol_err: erc_samp.portfolio_volatility - dgp.erc_vol,
        erc_samp_oos_excess: erc_samp_oos - dgp.erc_vol,
        erc_samp_w_l2: l2_diff(&erc_samp.weights, &dgp.erc_w),
        erc_lw_vol_err: erc_lw.portfolio_volatility - dgp.erc_vol,
        erc_lw_oos_excess: erc_lw_oos - dgp.erc_vol,
        erc_lw_w_l2: l2_diff(&erc_lw.weights, &dgp.erc_w),
        hrp_lw_oos_excess: hrp_lw_oos - dgp.hrp_vol,
        kelly_samp_g_err: kelly_samp.quadratic_log_growth - dgp.kelly_g_true,
        kelly_samp_g_shortfall: dgp.kelly_g_true - kelly_samp_g_true,
        kelly_lw_g_err: kelly_lw.quadratic_log_growth - dgp.kelly_g_true,
        kelly_lw_g_shortfall: dgp.kelly_g_true - kelly_lw_g_true,
    })
}

fn run_part_1a(dgp: &PopulationDgp) -> Result<Vec<PortfolioSummaryRow>, Box<dyn Error>> {
    let n_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(MC_REPS);
    let mut rows = Vec::with_capacity(SAMPLE_SIZES.len());
    let ann_vol_to_bps = PERIODS_PER_YEAR_DAILY.sqrt() * 10_000.0;
    let ann_g_to_bps = PERIODS_PER_YEAR_DAILY * 10_000.0;

    for (size_idx, &t) in SAMPLE_SIZES.iter().enumerate() {
        let base_seed = 20_261_229_u64.wrapping_add((size_idx as u64) * 100_000);
        let chunk_size = MC_REPS.div_ceil(n_threads);
        let mut all_reps: Vec<PortfolioRepMetrics> = Vec::with_capacity(MC_REPS);

        let mut thread_results: Vec<Result<Vec<PortfolioRepMetrics>, String>> = Vec::new();
        thread::scope(|s| {
            let mut handles = Vec::new();
            for chunk_idx in 0..n_threads {
                let start = chunk_idx * chunk_size;
                if start >= MC_REPS {
                    break;
                }
                let end = (start + chunk_size).min(MC_REPS);
                handles.push(
                    s.spawn(move || -> Result<Vec<PortfolioRepMetrics>, String> {
                        let mut local = Vec::with_capacity(end - start);
                        for rep in start..end {
                            let rep_seed = base_seed.wrapping_add(rep as u64);
                            local.push(run_portfolio_mc_rep(dgp, t, rep_seed)?);
                        }
                        Ok(local)
                    }),
                );
            }
            for h in handles {
                match h.join() {
                    Ok(res) => thread_results.push(res),
                    Err(_) => thread_results.push(Err("MC worker thread failed".to_string())),
                }
            }
        });

        for res in thread_results {
            let chunk = res.map_err(std::io::Error::other)?;
            all_reps.extend(chunk);
        }

        let s_f = all_reps.len() as f64;
        let frob_samp = all_reps.iter().map(|r| r.frob_samp).sum::<f64>() / s_f;
        let frob_lw = all_reps.iter().map(|r| r.frob_lw).sum::<f64>() / s_f;
        let cond_samp = all_reps.iter().map(|r| r.cond_samp).sum::<f64>() / s_f;
        let cond_lw = all_reps.iter().map(|r| r.cond_lw).sum::<f64>() / s_f;
        let delta_lw = all_reps.iter().map(|r| r.delta_lw).sum::<f64>() / s_f;

        let erc_samp_vol_bias = all_reps.iter().map(|r| r.erc_samp_vol_err).sum::<f64>() / s_f;
        let erc_samp_vol_rmse = (all_reps
            .iter()
            .map(|r| r.erc_samp_vol_err * r.erc_samp_vol_err)
            .sum::<f64>()
            / s_f)
            .sqrt();
        let erc_samp_oos = all_reps.iter().map(|r| r.erc_samp_oos_excess).sum::<f64>() / s_f;
        let erc_samp_w_rmse = (all_reps
            .iter()
            .map(|r| r.erc_samp_w_l2 * r.erc_samp_w_l2)
            .sum::<f64>()
            / s_f)
            .sqrt();

        let erc_lw_vol_bias = all_reps.iter().map(|r| r.erc_lw_vol_err).sum::<f64>() / s_f;
        let erc_lw_vol_rmse = (all_reps
            .iter()
            .map(|r| r.erc_lw_vol_err * r.erc_lw_vol_err)
            .sum::<f64>()
            / s_f)
            .sqrt();
        let erc_lw_oos = all_reps.iter().map(|r| r.erc_lw_oos_excess).sum::<f64>() / s_f;
        let erc_lw_w_rmse = (all_reps
            .iter()
            .map(|r| r.erc_lw_w_l2 * r.erc_lw_w_l2)
            .sum::<f64>()
            / s_f)
            .sqrt();

        let hrp_lw_oos = all_reps.iter().map(|r| r.hrp_lw_oos_excess).sum::<f64>() / s_f;

        let kelly_samp_g_bias = all_reps.iter().map(|r| r.kelly_samp_g_err).sum::<f64>() / s_f;
        let kelly_samp_g_rmse = (all_reps
            .iter()
            .map(|r| r.kelly_samp_g_err * r.kelly_samp_g_err)
            .sum::<f64>()
            / s_f)
            .sqrt();
        let kelly_samp_shortfall = all_reps
            .iter()
            .map(|r| r.kelly_samp_g_shortfall)
            .sum::<f64>()
            / s_f;

        let kelly_lw_g_rmse = (all_reps
            .iter()
            .map(|r| r.kelly_lw_g_err * r.kelly_lw_g_err)
            .sum::<f64>()
            / s_f)
            .sqrt();
        let kelly_lw_shortfall = all_reps.iter().map(|r| r.kelly_lw_g_shortfall).sum::<f64>() / s_f;

        rows.push(PortfolioSummaryRow {
            t,
            frob_samp,
            frob_lw,
            cond_samp,
            cond_lw,
            delta_lw,
            erc_samp_vol_bias_bps: erc_samp_vol_bias * ann_vol_to_bps,
            erc_samp_vol_rmse_bps: erc_samp_vol_rmse * ann_vol_to_bps,
            erc_samp_oos_bps: erc_samp_oos * ann_vol_to_bps,
            erc_samp_w_rmse,
            erc_lw_vol_bias_bps: erc_lw_vol_bias * ann_vol_to_bps,
            erc_lw_vol_rmse_bps: erc_lw_vol_rmse * ann_vol_to_bps,
            erc_lw_oos_bps: erc_lw_oos * ann_vol_to_bps,
            erc_lw_w_rmse,
            hrp_lw_oos_bps: hrp_lw_oos * ann_vol_to_bps,
            kelly_samp_g_bias_bps: kelly_samp_g_bias * ann_g_to_bps,
            kelly_samp_g_rmse_bps: kelly_samp_g_rmse * ann_g_to_bps,
            kelly_samp_shortfall_bps: kelly_samp_shortfall * ann_g_to_bps,
            kelly_lw_g_rmse_bps: kelly_lw_g_rmse * ann_g_to_bps,
            kelly_lw_shortfall_bps: kelly_lw_shortfall * ann_g_to_bps,
        });
    }

    Ok(rows)
}

// =============================================================================
// Part 1B: Monte Carlo Size, Power & 95% CI Coverage of Sharpe Inference
// =============================================================================

#[derive(Clone, Copy)]
enum SharpeDgp {
    IidGaussian,
    Ar1StudentT5 { phi: f64, df: f64 },
}

impl SharpeDgp {
    fn label(self) -> &'static str {
        match self {
            Self::IidGaussian => "i.i.d. Gaussian",
            Self::Ar1StudentT5 { .. } => "AR(1) t(5), phi=0.25",
        }
    }

    fn latex_label(self) -> &'static str {
        match self {
            Self::IidGaussian => "i.i.d.\\ Gaussian",
            Self::Ar1StudentT5 { .. } => "AR(1) $t_5$ ($\\phi=0.25$)",
        }
    }
}

struct SharpeSummaryRow {
    dgp: SharpeDgp,
    theta0: f64,
    t: usize,
    bias: f64,
    rmse: f64,
    mertens_cov: f64,
    mertens_rej: f64,
    boot_cov: f64,
    boot_rej: f64,
}

fn simulate_excess_series(
    dgp: SharpeDgp,
    t: usize,
    theta0: f64,
    sigma_ann: f64,
    rng: &mut Xoshiro256PlusPlus,
) -> Result<Vec<f64>, Box<dyn Error>> {
    let sigma_e = sigma_ann / PERIODS_PER_YEAR_DAILY.sqrt();
    let mu_e = (theta0 / PERIODS_PER_YEAR_DAILY.sqrt()) * sigma_e;
    let mut series = Vec::with_capacity(t);

    match dgp {
        SharpeDgp::IidGaussian => {
            for _ in 0..t {
                series.push((mu_e + sigma_e * rng.next_standard_normal()).max(-0.95));
            }
        }
        SharpeDgp::Ar1StudentT5 { phi, df } => {
            let t_scale = (df / (df - 2.0)).sqrt();
            let innov_sd = sigma_e * (1.0 - phi * phi).sqrt();
            let mut state = 0.0_f64;
            for _ in 0..50 {
                let eps = rng.next_student_t(df)? / t_scale;
                state = phi * state + innov_sd * eps;
            }
            for _ in 0..t {
                let eps = rng.next_student_t(df)? / t_scale;
                state = phi * state + innov_sd * eps;
                series.push((mu_e + state).max(-0.95));
            }
        }
    }

    Ok(series)
}

fn run_part_1b() -> Result<Vec<SharpeSummaryRow>, Box<dyn Error>> {
    let dgps = [
        SharpeDgp::IidGaussian,
        SharpeDgp::Ar1StudentT5 { phi: 0.25, df: 5.0 },
    ];
    let sigma_ann = 0.15_f64;
    let z975 = normal_inv_cdf(0.975)?;
    let sqrt_a = PERIODS_PER_YEAR_DAILY.sqrt();

    let mut rows = Vec::with_capacity(dgps.len() * TRUE_SHARPES.len() * SAMPLE_SIZES.len());
    for (dgp_idx, &dgp) in dgps.iter().enumerate() {
        for (th_idx, &theta0) in TRUE_SHARPES.iter().enumerate() {
            for (t_idx, &t) in SAMPLE_SIZES.iter().enumerate() {
                let base_seed = 90_000_000_u64
                    .wrapping_add((dgp_idx as u64) * 10_000_000)
                    .wrapping_add((th_idx as u64) * 1_000_000)
                    .wrapping_add((t_idx as u64) * 10_000);

                let mut bias_sum = 0.0_f64;
                let mut sq_err_sum = 0.0_f64;
                let mut mertens_cov_cnt = 0_usize;
                let mut mertens_rej_cnt = 0_usize;
                let mut boot_cov_cnt = 0_usize;
                let mut boot_rej_cnt = 0_usize;

                for rep in 0..MC_REPS {
                    let seed = base_seed.wrapping_add(rep as u64);
                    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
                    let excess = simulate_excess_series(dgp, t, theta0, sigma_ann, &mut rng)?;

                    let boot_cfg = BootstrapConfig {
                        n_replicates: MC_BOOT_REPS,
                        avg_block_len: None,
                        confidence_level: 0.95,
                        seed: seed.wrapping_add(500_000),
                    };
                    // Run sequentially over MC reps; kelly-core parallelizes bootstrap internally.
                    let metrics = compute_performance_metrics(
                        &excess,
                        None,
                        0.0,
                        PERIODS_PER_YEAR_DAILY,
                        0.95,
                        1,
                        0.0,
                        0.0,
                        0.0,
                        Some(&boot_cfg),
                    )?;

                    let sr_hat_ann = metrics.annualized_sharpe;
                    let err = sr_hat_ann - theta0;
                    bias_sum += err;
                    sq_err_sum += err * err;

                    // Mertens (2002) / Bailey & López de Prado (2012) asymptotic SE
                    let sr_per = metrics.sharpe_ratio;
                    let numer = 1.0 - metrics.skewness * sr_per
                        + 0.25 * (metrics.kurtosis - 1.0) * sr_per * sr_per;
                    let se_ann = sqrt_a * (numer.max(1e-12) / ((t - 1) as f64)).sqrt();
                    let ci_lo = sr_hat_ann - z975 * se_ann;
                    let ci_hi = sr_hat_ann + z975 * se_ann;
                    if theta0 >= ci_lo && theta0 <= ci_hi {
                        mertens_cov_cnt += 1;
                    }
                    let psr = metrics.probabilistic_sharpe_ratio;
                    if !(0.025..=0.975).contains(&psr) {
                        mertens_rej_cnt += 1;
                    }

                    // Politis & Romano (1994) stationary block bootstrap 95% CI
                    if let Some(boot) = metrics.bootstrap {
                        let lo = boot.sharpe_ann_ci.lower;
                        let hi = boot.sharpe_ann_ci.upper;
                        if theta0 >= lo && theta0 <= hi {
                            boot_cov_cnt += 1;
                        }
                        if 0.0 < lo || 0.0 > hi {
                            boot_rej_cnt += 1;
                        }
                    }
                }

                let inv_s = 1.0 / (MC_REPS as f64);
                rows.push(SharpeSummaryRow {
                    dgp,
                    theta0,
                    t,
                    bias: bias_sum * inv_s,
                    rmse: (sq_err_sum * inv_s).sqrt(),
                    mertens_cov: (mertens_cov_cnt as f64) * inv_s,
                    mertens_rej: (mertens_rej_cnt as f64) * inv_s,
                    boot_cov: (boot_cov_cnt as f64) * inv_s,
                    boot_rej: (boot_rej_cnt as f64) * inv_s,
                });
            }
        }
    }

    Ok(rows)
}

// =============================================================================
// Part 2: Worked Empirical-Style Multi-Asset Allocation Exercise
// =============================================================================

struct LoadedPanel {
    panel: ReturnPanel,
    is_real_data: bool,
    source_label: String,
}

struct StrategyOutcome {
    label: &'static str,
    latex_label: &'static str,
    result: BacktestResult,
    metrics_dsr: PerformanceMetrics,
    full_sample_n_eff: f64,
}

fn parse_data_arg() -> Option<PathBuf> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0_usize;
    while i < args.len() {
        if args[i] == "--data" {
            if let Some(p) = args.get(i + 1) {
                return Some(PathBuf::from(p));
            }
        } else if let Some(rest) = args[i].strip_prefix("--data=") {
            return Some(PathBuf::from(rest));
        }
        i += 1;
    }
    None
}

fn build_calibrated_macro_panel() -> Result<ReturnPanel, Box<dyn Error>> {
    // 12 assets across 4 macro sleeves, T = 360 monthly observations (30 years)
    let assets = vec![
        "EQ_US_LARGE".to_string(),
        "EQ_INTL_DEV".to_string(),
        "EQ_EMERGING".to_string(),
        "FI_UST_10Y".to_string(),
        "FI_IG_CREDIT".to_string(),
        "FI_TIPS".to_string(),
        "CM_ENERGY".to_string(),
        "CM_METALS".to_string(),
        "CM_AGRI".to_string(),
        "DF_GOLD".to_string(),
        "DF_LOW_VOL".to_string(),
        "DF_REIT_DEF".to_string(),
    ];
    let sleeves = [0_usize, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3];
    let n = assets.len();
    let t = 360_usize;

    // Baseline annualized expected returns & volatilities (monthly scaled)
    let ann_mu = [
        0.085, 0.072, 0.088, 0.042, 0.052, 0.040, 0.068, 0.062, 0.048, 0.050, 0.064, 0.060,
    ];
    let ann_vol = [
        0.155, 0.165, 0.220, 0.072, 0.088, 0.068, 0.260, 0.210, 0.185, 0.150, 0.115, 0.135,
    ];
    // Crisis/stagflation mean shifts (annualized) in months 180..228
    let crisis_mu_shift = [
        -0.06, -0.07, -0.09, 0.01, -0.03, 0.02, 0.05, 0.02, 0.04, 0.06, -0.02, -0.03,
    ];

    let mut rng = Xoshiro256PlusPlus::from_seed(20_260_315);
    let inv_a = 1.0 / PERIODS_PER_YEAR_MONTHLY;
    let inv_sqrt_a = 1.0 / PERIODS_PER_YEAR_MONTHLY.sqrt();

    let mut dates = Vec::with_capacity(t);
    let mut rf = Vec::with_capacity(t);
    let mut data = vec![0.0_f64; t * n];

    let mut year = 1996_u32;
    let mut month = 1_u32;
    let mut sleeve_shocks = [0.0_f64; 4];

    for row in 0..t {
        dates.push(format!("{year:04}-{month:02}-01"));
        month += 1;
        if month > 12 {
            month = 1;
            year += 1;
        }

        let in_crisis = (180..228).contains(&row);
        let phase = (row as f64) / (t as f64) * std::f64::consts::TAU;
        let rf_ann = (0.032 + 0.018 * phase.cos() - if in_crisis { 0.015 } else { 0.0 }).max(0.005);
        rf.push((1.0 + rf_ann).powf(inv_a) - 1.0);

        let vol_mult = if in_crisis { 1.8 } else { 1.0 };
        let rho_inter: f64 = if in_crisis { 0.42 } else { 0.14 };
        let rho_intra: f64 = if in_crisis { 0.72 } else { 0.55 };

        let load_mkt = rho_inter.sqrt();
        let load_slv = (rho_intra - rho_inter).sqrt();
        let load_idio = (1.0 - rho_intra).sqrt();

        let mkt = rng.next_standard_normal();
        for s in &mut sleeve_shocks {
            *s = rng.next_standard_normal();
        }
        let dst = &mut data[row * n..(row + 1) * n];
        for i in 0..n {
            let idio = rng.next_standard_normal();
            let z = load_mkt * mkt + load_slv * sleeve_shocks[sleeves[i]] + load_idio * idio;
            let mu_m = (ann_mu[i] + if in_crisis { crisis_mu_shift[i] } else { 0.0 }) * inv_a;
            let vol_m = ann_vol[i] * vol_mult * inv_sqrt_a;
            dst[i] = (mu_m + vol_m * z).max(-0.65);
        }
    }

    let returns = Matrix::new(t, n, data)?;
    Ok(ReturnPanel::new(dates, assets, returns, Some(rf))?)
}

fn load_empirical_or_calibrated() -> Result<LoadedPanel, Box<dyn Error>> {
    if let Some(path) = parse_data_arg() {
        let panel = ReturnPanel::from_wide_csv_auto(&path, None, None, MissingPolicy::DropRow)?;
        return Ok(LoadedPanel {
            source_label: format!("Real CSV: {}", path.display()),
            panel,
            is_real_data: true,
        });
    }

    let default_path = Path::new("benchmarks/data/empirical.csv");
    if default_path.exists() {
        let panel =
            ReturnPanel::from_wide_csv_auto(default_path, None, None, MissingPolicy::DropRow)?;
        return Ok(LoadedPanel {
            source_label: format!("Real CSV: {}", default_path.display()),
            panel,
            is_real_data: true,
        });
    }

    let panel = build_calibrated_macro_panel()?;
    Ok(LoadedPanel {
        source_label: "Calibrated 12-asset macro-regime benchmark (synthetic; benchmarks/data/empirical.csv absent)".to_string(),
        panel,
        is_real_data: false,
    })
}

fn full_sample_strategy_weights(
    strategy: &AllocationStrategy,
    panel: &ReturnPanel,
    cov_est: CovarianceEstimator,
) -> Result<Vec<f64>, Box<dyn Error>> {
    let n = panel.returns.ncols();
    let cov = estimate_covariance(&panel.returns, &cov_est)?;
    match strategy {
        AllocationStrategy::EqualWeight => Ok(vec![1.0 / (n as f64); n]),
        AllocationStrategy::InverseVolatility => {
            let inv_v: Vec<f64> = cov.volatilities.iter().map(|v| 1.0 / v).collect();
            let s: f64 = inv_v.iter().sum();
            Ok(inv_v.into_iter().map(|v| v / s).collect())
        }
        AllocationStrategy::Erc(cfg) => Ok(solve_erc(&cov.covariance, cfg)?.weights),
        AllocationStrategy::Hrp(cfg) => Ok(solve_hrp(&cov.covariance, cfg)?.weights),
        AllocationStrategy::Kelly {
            config,
            constraints,
        } => {
            let cons = constraints
                .clone()
                .unwrap_or_else(|| KellyConstraints::long_only_simplex(n));
            let res = match config.objective {
                KellyObjective::QuadraticLogApprox => {
                    solve_kelly_quadratic(&cov.mean, &cov.covariance, &cons, config)?
                }
                KellyObjective::ExactEmpiricalLogGrowth => kelly_core::solve_kelly_empirical(
                    &panel.returns,
                    panel.risk_free.as_deref(),
                    &cons,
                    config,
                )?,
            };
            Ok(res.weights)
        }
    }
}

fn build_strategies(
    n_assets: usize,
    default_rf: f64,
) -> Vec<(&'static str, &'static str, AllocationStrategy)> {
    let cap_constraints = Some(KellyConstraints::long_only_capped(n_assets, 0.25, 1.0));
    vec![
        (
            "Equal-Weight (1/N)",
            "Equal-Weight ($1/N$)",
            AllocationStrategy::EqualWeight,
        ),
        (
            "Inverse-Volatility",
            "Inverse-Volatility",
            AllocationStrategy::InverseVolatility,
        ),
        (
            "ERC (LW-CC)",
            "ERC (LW-CC)",
            AllocationStrategy::Erc(RiskBudgetConfig::default()),
        ),
        (
            "HRP-Single (LW-CC)",
            "HRP-Single (LW-CC)",
            AllocationStrategy::Hrp(HrpConfig {
                linkage: LinkageMethod::Single,
                ..HrpConfig::default()
            }),
        ),
        (
            "HRP-Ward (LW-CC)",
            "HRP-Ward (LW-CC)",
            AllocationStrategy::Hrp(HrpConfig {
                linkage: LinkageMethod::Ward,
                ..HrpConfig::default()
            }),
        ),
        (
            "Half-Kelly Quad (25% cap)",
            "Half-Kelly Quad (25\\% cap)",
            AllocationStrategy::Kelly {
                config: KellyConfig {
                    fraction: 0.5,
                    objective: KellyObjective::QuadraticLogApprox,
                    scaling: FractionalScaling::Crra,
                    risk_free_rate: default_rf,
                    ..KellyConfig::default()
                },
                constraints: cap_constraints.clone(),
            },
        ),
        (
            "Half-Kelly Emp CRRA (25%)",
            "Half-Kelly Emp CRRA (25\\%)",
            AllocationStrategy::Kelly {
                config: KellyConfig {
                    fraction: 0.5,
                    objective: KellyObjective::ExactEmpiricalLogGrowth,
                    scaling: FractionalScaling::Crra,
                    risk_free_rate: default_rf,
                    ..KellyConfig::default()
                },
                constraints: cap_constraints,
            },
        ),
    ]
}

type TcSweepEntry = (f64, Vec<(&'static str, f64, f64)>);

struct Part2Summary {
    outcomes: Vec<StrategyOutcome>,
    cond_samp: f64,
    cond_lw: f64,
    delta_lw: f64,
    tc_sweep: Vec<TcSweepEntry>,
}

fn run_part_2(loaded: &LoadedPanel) -> Result<Part2Summary, Box<dyn Error>> {
    let panel = &loaded.panel;
    let n = panel.returns.ncols();
    let default_rf = panel.risk_free.as_ref().map_or(0.0, |rf| mean(rf));

    let cov_samp = estimate_covariance(
        &panel.returns,
        &CovarianceEstimator::Sample {
            ddof: DofConvention::Unbiased,
        },
    )?;
    let cov_lw_est = CovarianceEstimator::LedoitWolf {
        target: ShrinkageTarget::ConstantCorrelation,
        ddof: DofConvention::Unbiased,
    };
    let cov_lw = estimate_covariance(&panel.returns, &cov_lw_est)?;
    let cond_samp = condition_number(&cov_samp.covariance)?;
    let cond_lw = condition_number(&cov_lw.covariance)?;
    let delta_lw = cov_lw.shrinkage_intensity.unwrap_or(0.0);

    let boot_cfg = BootstrapConfig {
        n_replicates: 500,
        avg_block_len: Some(6.0),
        confidence_level: 0.95,
        seed: 20_261_229,
    };

    let strategies = build_strategies(n, default_rf);
    let mut raw_results: Vec<(&'static str, &'static str, BacktestResult, f64)> =
        Vec::with_capacity(strategies.len());

    for (label, latex_label, strategy) in &strategies {
        let wf_cfg = WalkForwardConfig {
            train_window: 60,
            rebalance_step: 3,
            purge_window: 1,
            embargo_window: 1,
            window_mode: WindowMode::Rolling,
            covariance_estimator: cov_lw_est,
            strategy: strategy.clone(),
            cost_model: TransactionCostModel {
                proportional_bps: 10.0,
                quadratic_impact: 0.0,
                charge_initial_allocation: false,
            },
            periods_per_year: PERIODS_PER_YEAR_MONTHLY,
            default_risk_free_rate: default_rf,
            var_confidence: 0.95,
            n_strategy_trials: 1,
            trials_sharpe_variance: 0.0,
            bootstrap: Some(boot_cfg),
            n_threads: None,
        };
        let bt = run_walk_forward(panel, &wf_cfg)?;

        let w_full = full_sample_strategy_weights(strategy, panel, cov_lw_est)?;
        let n_eff = match dot_product(&w_full, &w_full) {
            Ok(s) if s > 0.0 => {
                let rc = risk_contributions(&cov_lw.covariance, &w_full)?;
                effective_bets(&rc.relative_risk_contributions)
            }
            _ => 0.0,
        };
        raw_results.push((label, latex_label, bt, n_eff));
    }

    // Two-pass exact Deflated Sharpe Ratio using cross-trial variance of non-annualized Sharpe ratios
    let sr_vec: Vec<f64> = raw_results
        .iter()
        .map(|(_, _, bt, _)| bt.metrics.sharpe_ratio)
        .collect();
    let v_sr = sample_variance(&sr_vec);
    let k_trials = raw_results.len();

    let mut outcomes = Vec::with_capacity(k_trials);
    for (label, latex_label, bt, n_eff) in raw_results {
        let oos_start = bt.folds.first().map_or(0, |f| f.spec.test_start);
        let oos_end = oos_start + bt.net_returns.len();
        let rf_slice = panel.risk_free.as_deref().map(|rf| &rf[oos_start..oos_end]);
        let metrics_dsr = compute_performance_metrics(
            &bt.net_returns,
            rf_slice,
            default_rf,
            PERIODS_PER_YEAR_MONTHLY,
            0.95,
            k_trials,
            v_sr,
            bt.metrics.average_one_way_turnover,
            bt.metrics.total_transaction_cost,
            Some(&boot_cfg),
        )?;
        outcomes.push(StrategyOutcome {
            label,
            latex_label,
            result: bt,
            metrics_dsr,
            full_sample_n_eff: n_eff,
        });
    }

    // Transaction-cost sensitivity sweep (0, 10, 25 bps) for 3 representative strategies
    let tc_bps_grid = [0.0_f64, 10.0, 25.0];
    let sweep_strats = [
        ("ERC (LW-CC)", strategies[2].2.clone()),
        ("HRP-Ward (LW-CC)", strategies[4].2.clone()),
        ("Half-Kelly Quad (25% cap)", strategies[5].2.clone()),
    ];
    let mut tc_sweep = Vec::with_capacity(tc_bps_grid.len());
    for &bps in &tc_bps_grid {
        let mut items = Vec::with_capacity(sweep_strats.len());
        for (sname, strat) in &sweep_strats {
            let wf_cfg = WalkForwardConfig {
                train_window: 60,
                rebalance_step: 3,
                purge_window: 1,
                embargo_window: 1,
                window_mode: WindowMode::Rolling,
                covariance_estimator: cov_lw_est,
                strategy: strat.clone(),
                cost_model: TransactionCostModel {
                    proportional_bps: bps,
                    quadratic_impact: 0.0,
                    charge_initial_allocation: false,
                },
                periods_per_year: PERIODS_PER_YEAR_MONTHLY,
                default_risk_free_rate: default_rf,
                var_confidence: 0.95,
                n_strategy_trials: 1,
                trials_sharpe_variance: 0.0,
                bootstrap: None,
                n_threads: None,
            };
            let bt = run_walk_forward(panel, &wf_cfg)?;
            items.push((*sname, bt.metrics.cagr, bt.metrics.annualized_sharpe));
        }
        tc_sweep.push((bps, items));
    }

    Ok(Part2Summary {
        outcomes,
        cond_samp,
        cond_lw,
        delta_lw,
        tc_sweep,
    })
}

// =============================================================================
// Console & LaTeX table printers
// =============================================================================

fn print_part_1a(rows: &[PortfolioSummaryRow]) {
    println!("==========================================================================================");
    println!(
        "PART 1A: Monte Carlo Finite-Sample Covariance & Portfolio Estimation (N=10, S={MC_REPS})"
    );
    println!("==========================================================================================");
    println!(
        "{:>4} | {:>8} {:>8} {:>7} {:>7} {:>6} | {:>8} {:>8} {:>7} | {:>8} {:>8} {:>7} | {:>8} {:>7}",
        "T",
        "||S-S0||",
        "||LW-S0||",
        "k(S)",
        "k(LW)",
        "delta",
        "ERC_S_OOS",
        "ERC_S_w",
        "ERC_S_b",
        "ERC_L_OOS",
        "ERC_L_w",
        "HRP_OOS",
        "K_S_shf",
        "K_L_shf"
    );
    println!("------------------------------------------------------------------------------------------");
    for r in rows {
        println!(
            "{:>4} | {:>8.5} {:>8.5} {:>7.1} {:>7.1} {:>6.3} | {:>7.2}bp {:>8.4} {:>6.1}bp | {:>7.2}bp {:>8.4} {:>6.2}bp | {:>7.1}bp {:>6.1}bp",
            r.t,
            r.frob_samp,
            r.frob_lw,
            r.cond_samp,
            r.cond_lw,
            r.delta_lw,
            r.erc_samp_oos_bps,
            r.erc_samp_w_rmse,
            r.erc_samp_vol_bias_bps,
            r.erc_lw_oos_bps,
            r.erc_lw_w_rmse,
            r.hrp_lw_oos_bps,
            r.kelly_samp_shortfall_bps,
            r.kelly_lw_shortfall_bps,
        );
    }
    println!();
}

fn print_part_1b(rows: &[SharpeSummaryRow]) {
    println!("==========================================================================================");
    println!(
        "PART 1B: Monte Carlo Size, Power & 95% CI Coverage of Annualized Sharpe (S={MC_REPS}, B={MC_BOOT_REPS})"
    );
    println!("==========================================================================================");
    println!(
        "{:<21} {:>6} {:>4} | {:>7} {:>7} | {:>8} {:>8} | {:>8} {:>8}",
        "DGP", "theta0", "T", "Bias", "RMSE", "Mert_Cov", "Mert_Rej", "Boot_Cov", "Boot_Rej"
    );
    println!("------------------------------------------------------------------------------------------");
    for r in rows {
        println!(
            "{:<21} {:>6.2} {:>4} | {:>+7.3} {:>7.3} | {:>7.1}% {:>7.1}% | {:>7.1}% {:>7.1}%",
            r.dgp.label(),
            r.theta0,
            r.t,
            r.bias,
            r.rmse,
            100.0 * r.mertens_cov,
            100.0 * r.mertens_rej,
            100.0 * r.boot_cov,
            100.0 * r.boot_rej,
        );
    }
    println!();
}

fn print_part_2(loaded: &LoadedPanel, p2: &Part2Summary) {
    let outcomes = &p2.outcomes;
    let cond_samp = p2.cond_samp;
    let cond_lw = p2.cond_lw;
    let delta_lw = p2.delta_lw;
    let tc_sweep = &p2.tc_sweep;
    let n_obs = loaded.panel.returns.nrows();
    let n_assets = loaded.panel.returns.ncols();
    let n_folds = outcomes.first().map_or(0, |o| o.result.folds.len());
    let n_oos = outcomes.first().map_or(0, |o| o.metrics_dsr.n_oos_periods);

    println!("==========================================================================================");
    println!("PART 2: Worked Multi-Asset Purged Walk-Forward Horse Race (Rolling 60m, Rebal 3m, Purge 1m)");
    println!("Source: {}", loaded.source_label);
    println!(
        "Panel: T={n_obs} monthly obs, N={n_assets} assets, K={n_folds} folds, M={n_oos} OOS months, TC=10 bps"
    );
    println!(
        "Full-sample conditioning: kappa(Sample)={cond_samp:.2} -> kappa(LW-CC)={cond_lw:.2} (delta={delta_lw:.4})"
    );
    println!("==========================================================================================");
    println!(
        "{:<26} | {:>7} {:>7} {:>6} {:>16} | {:>6} {:>6} {:>6} {:>6} {:>5}",
        "Strategy", "CAGR", "Vol", "SR", "Boot 95% CI", "MDD", "PSR", "DSR", "TO_1w", "N_eff"
    );
    println!("------------------------------------------------------------------------------------------");
    for o in outcomes {
        let m = &o.metrics_dsr;
        let ci = m.bootstrap.map_or((f64::NAN, f64::NAN), |b| {
            (b.sharpe_ann_ci.lower, b.sharpe_ann_ci.upper)
        });
        println!(
            "{:<26} | {:>6.2}% {:>6.2}% {:>6.3} [{:>6.2},{:>6.2}] | {:>5.2}% {:>6.3} {:>6.3} {:>5.2}% {:>5.2}",
            o.label,
            100.0 * m.cagr,
            100.0 * m.annualized_volatility,
            m.annualized_sharpe,
            ci.0,
            ci.1,
            100.0 * m.max_drawdown,
            m.probabilistic_sharpe_ratio,
            m.deflated_sharpe_ratio,
            100.0 * m.average_one_way_turnover,
            o.full_sample_n_eff,
        );
    }

    println!("\nTransaction-Cost Sensitivity (CAGR / Annualized Sharpe):");
    for (bps, items) in tc_sweep {
        print!("  {:>4.0} bps:", bps);
        for (sname, cagr, sr) in items {
            print!("  {sname} = {:>5.2}% / {:>5.3}", 100.0 * cagr, sr);
        }
        println!();
    }
    println!();
}

fn tex(line: &str) {
    println!("{line}");
}

fn print_latex_tables(
    loaded: &LoadedPanel,
    p1a: &[PortfolioSummaryRow],
    p1b: &[SharpeSummaryRow],
    p2: &Part2Summary,
) {
    let outcomes = &p2.outcomes;
    let cond_samp = p2.cond_samp;
    let cond_lw = p2.cond_lw;
    let delta_lw = p2.delta_lw;

    println!("% =========================================================================");
    println!("% Publication-Ready LaTeX Tables (requires booktabs, threeparttable)");
    println!("% =========================================================================\n");

    // Table 1: MC Finite-Sample Portfolio Estimation
    tex(r"\begin{table}[htbp]");
    tex(r"\centering");
    tex(r"\begin{threeparttable}");
    println!(
        r"\caption{{Monte Carlo Finite-Sample Covariance and Portfolio Estimation ($N=10$, $S={MC_REPS}$ Replications)}}"
    );
    tex(r"\label{tab:mc_portfolio}");
    tex(r"\small");
    tex(r"\begin{tabular}{r rrr rrr rrr r}");
    tex(r"\toprule");
    tex(
        r" & \multicolumn{3}{c}{Covariance} & \multicolumn{3}{c}{ERC (Sample)} & \multicolumn{3}{c}{ERC (LW-CC)} & HRP-W \\",
    );
    tex(r"\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10} \cmidrule(lr){11-11}");
    tex(
        r"$T$ & $\|S-\Sigma_0\|_F$ & $\|\hat{\Sigma}-\Sigma_0\|_F$ & $\hat{\delta}$ & Bias & RMSE & OOS & Bias & RMSE & OOS & OOS \\",
    );
    tex(r"\midrule");
    for r in p1a {
        println!(
            r"{} & {:.5} & {:.5} & {:.3} & {:.1} & {:.1} & {:.2} & {:.1} & {:.1} & {:.2} & {:.2} \\",
            r.t,
            r.frob_samp,
            r.frob_lw,
            r.delta_lw,
            r.erc_samp_vol_bias_bps,
            r.erc_samp_vol_rmse_bps,
            r.erc_samp_oos_bps,
            r.erc_lw_vol_bias_bps,
            r.erc_lw_vol_rmse_bps,
            r.erc_lw_oos_bps,
            r.hrp_lw_oos_bps,
        );
    }
    tex(r"\midrule");
    tex(
        r"\multicolumn{11}{l}{\textit{Panel B: Half-Kelly Quadratic Log-Growth Error (annualized bps)}} \\",
    );
    tex(
        r"$T$ & \multicolumn{2}{c}{Sample Bias} & \multicolumn{2}{c}{Sample RMSE} & \multicolumn{2}{c}{Sample Shortfall} & \multicolumn{2}{c}{LW-CC RMSE} & \multicolumn{2}{c}{LW-CC Shortfall} \\",
    );
    tex(r"\midrule");
    for r in p1a {
        println!(
            r"{} & \multicolumn{{2}}{{c}}{{{:+.1}}} & \multicolumn{{2}}{{c}}{{{:.1}}} & \multicolumn{{2}}{{c}}{{{:.1}}} & \multicolumn{{2}}{{c}}{{{:.1}}} & \multicolumn{{2}}{{c}}{{{:.1}}} \\",
            r.t,
            r.kelly_samp_g_bias_bps,
            r.kelly_samp_g_rmse_bps,
            r.kelly_samp_shortfall_bps,
            r.kelly_lw_g_rmse_bps,
            r.kelly_lw_shortfall_bps,
        );
    }
    tex(r"\bottomrule");
    tex(r"\end{tabular}");
    tex(r"\begin{tablenotes}[flushleft]\footnotesize");
    tex(
        r"\item Notes: 3-sector correlated factor DGP ($N=10$, $\rho_{\text{intra}}=0.60$, $\rho_{\text{inter}}=0.15$, $\sigma_{\text{ann}}\in[10\%,30\%]$, $\mu_{\text{ann}}\in[3\%,12\%]$, $A=252$). Volatility bias, RMSE, and true out-of-sample excess volatility (OOS) are in annualized bps; Half-Kelly shortfall is $g_0(w^*)-g_0(\hat{w})$ in annualized bps.",
    );
    tex(r"\end{tablenotes}");
    tex(r"\end{threeparttable}");
    tex(r"\end{table}");
    println!();

    // Table 2: MC Size, Power & 95% CI Coverage
    tex(r"\begin{table}[htbp]");
    tex(r"\centering");
    tex(r"\begin{threeparttable}");
    println!(
        r"\caption{{Finite-Sample Size, Power, and 95\% CI Coverage of Annualized Sharpe Inference ($S={MC_REPS}$, $B={MC_BOOT_REPS}$)}}"
    );
    tex(r"\label{tab:mc_sharpe_power}");
    tex(r"\small");
    tex(r"\begin{tabular}{l r r rr rr rr}");
    tex(r"\toprule");
    tex(
        r" & & & \multicolumn{2}{c}{Point Estimate} & \multicolumn{2}{c}{Mertens PSR (Asymp.)} & \multicolumn{2}{c}{Stationary Bootstrap} \\",
    );
    tex(r"\cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9}");
    tex(r"DGP & $\theta_0$ & $T$ & Bias & RMSE & Cov. (\%) & Rej. (\%) & Cov. (\%) & Rej. (\%) \\");
    tex(r"\midrule");
    for (idx, r) in p1b.iter().enumerate() {
        if idx > 0 && idx % (TRUE_SHARPES.len() * SAMPLE_SIZES.len()) == 0 {
            tex(r"\midrule");
        }
        println!(
            r"{} & {:.1} & {} & {:+.3} & {:.3} & {:.1} & {:.1} & {:.1} & {:.1} \\",
            r.dgp.latex_label(),
            r.theta0,
            r.t,
            r.bias,
            r.rmse,
            100.0 * r.mertens_cov,
            100.0 * r.mertens_rej,
            100.0 * r.boot_cov,
            100.0 * r.boot_rej,
        );
    }
    tex(r"\bottomrule");
    tex(r"\end{tabular}");
    tex(r"\begin{tablenotes}[flushleft]\footnotesize");
    tex(
        r"\item Notes: Nominal significance level $\alpha=5\%$; unconditional annualized volatility $\sigma_{\text{ann}}=15\%$, $A=252$. Rejection rates equal empirical \emph{size} when $\theta_0=0$ and empirical \emph{power} when $\theta_0\in\{0.5,1.0\}$. Stationary bootstrap uses Politis--Romano (1994) expected block length $\lfloor T^{1/3} \rfloor$.",
    );
    tex(r"\end{tablenotes}");
    tex(r"\end{threeparttable}");
    tex(r"\end{table}");
    println!();

    // Table 3: Purged Walk-Forward Empirical Horse Race
    let n_obs = loaded.panel.returns.nrows();
    let n_assets = loaded.panel.returns.ncols();
    let n_folds = outcomes.first().map_or(0, |o| o.result.folds.len());
    let caption_tag = if loaded.is_real_data {
        "Real Empirical Panel"
    } else {
        "Calibrated Macro-Regime Benchmark"
    };

    tex(r"\begin{table}[htbp]");
    tex(r"\centering");
    tex(r"\begin{threeparttable}");
    println!(
        r"\caption{{Purged Walk-Forward Portfolio Comparison — {caption_tag} ($T={n_obs}$, $N={n_assets}$, $K={n_folds}$ Folds)}}"
    );
    tex(r"\label{tab:walk_forward_horse_race}");
    tex(r"\small");
    tex(r"\begin{tabular}{l rrr c rrrr r}");
    tex(r"\toprule");
    tex(
        r"Strategy & CAGR & Vol & SR & Boot 95\% CI & MDD & PSR & DSR & $\mathrm{TO}_{1w}$ & $N_{\text{eff}}$ \\",
    );
    tex(r"\midrule");
    for o in outcomes {
        let m = &o.metrics_dsr;
        let (ci_lo, ci_hi) = m.bootstrap.map_or((f64::NAN, f64::NAN), |b| {
            (b.sharpe_ann_ci.lower, b.sharpe_ann_ci.upper)
        });
        println!(
            r"{} & {:.2}\% & {:.2}\% & {:.3} & [{:.2}, {:.2}] & {:.2}\% & {:.3} & {:.3} & {:.2}\% & {:.2} \\",
            o.latex_label,
            100.0 * m.cagr,
            100.0 * m.annualized_volatility,
            m.annualized_sharpe,
            ci_lo,
            ci_hi,
            100.0 * m.max_drawdown,
            m.probabilistic_sharpe_ratio,
            m.deflated_sharpe_ratio,
            100.0 * m.average_one_way_turnover,
            o.full_sample_n_eff,
        );
    }
    tex(r"\bottomrule");
    tex(r"\end{tabular}");
    tex(r"\begin{tablenotes}[flushleft]\footnotesize");
    let data_note = if loaded.is_real_data {
        format!(
            "Real monthly return panel loaded from \\texttt{{{}}}.",
            loaded.source_label.replace('_', r"\_")
        )
    } else {
        "Calibrated synthetic 12-asset, 4-sleeve monthly panel (30 years) with a 48-month crisis/stagflation regime shift (months 181--228, $1.8\\times$ volatility, higher correlation), used because \\texttt{benchmarks/data/empirical.csv} is absent.".to_string()
    };
    println!(
        r"\item Notes: {data_note} Rolling 60-month training window, 3-month rebalance step, 1-month purge gap, LW-CC covariance ($\kappa(S)={cond_samp:.1} \to \kappa(\hat{{\Sigma}})= {cond_lw:.1}$, $\hat{{\delta}}={delta_lw:.3}$), and 10 bps proportional transaction costs. DSR adjusts across $K_{{\text{{trials}}}}=7$ strategies using the exact cross-trial Sharpe variance. $N_{{\text{{eff}}}}=1/\sum_i r_i^2$ reports full-sample effective risk bets."
    );
    tex(r"\end{tablenotes}");
    tex(r"\end{threeparttable}");
    tex(r"\end{table}");
}

fn main() -> Result<(), Box<dyn Error>> {
    let t0 = Instant::now();
    println!("kelly-rs Deepening Pass 3: PhD Empirical Replication & Monte Carlo Power Study\n");

    let dgp = build_population_dgp()?;
    let t1a = Instant::now();
    let p1a_rows = run_part_1a(&dgp)?;
    let dt1a = t1a.elapsed().as_secs_f64();
    print_part_1a(&p1a_rows);

    let t1b = Instant::now();
    let p1b_rows = run_part_1b()?;
    let dt1b = t1b.elapsed().as_secs_f64();
    print_part_1b(&p1b_rows);

    let t2 = Instant::now();
    let loaded = load_empirical_or_calibrated()?;
    let p2 = run_part_2(&loaded)?;
    let dt2 = t2.elapsed().as_secs_f64();
    print_part_2(&loaded, &p2);

    print_latex_tables(&loaded, &p1a_rows, &p1b_rows, &p2);

    println!(
        "\nTiming: Part 1A = {dt1a:.2}s | Part 1B = {dt1b:.2}s | Part 2 = {dt2:.2}s | Total = {:.2}s",
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
