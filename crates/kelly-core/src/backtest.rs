//! Rolling and expanding purged/embargoed walk-forward backtester,
//! transaction cost accounting, Probabilistic & Deflated Sharpe Ratios,
//! and multi-core Politis-Romano stationary block bootstrap inference.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::covariance::{estimate_covariance_slice_with_ws, CovWorkspace, CovarianceEstimator};
use crate::erc::{solve_erc_with_ws, ErcWorkspace, RiskBudgetConfig};
use crate::error::{KellyError, Result};
use crate::hrp::{solve_hrp, HrpConfig};
use crate::io::ReturnPanel;
use crate::kelly::{
    solve_kelly_empirical, solve_kelly_quadratic, KellyConfig, KellyConstraints, KellyObjective,
};
use crate::linalg::{
    dot_compensated_unrolled4, normal_cdf, normal_inv_cdf, resolve_thread_count,
    validate_finite_slice, NeumaierSum,
};
use crate::rng::{stationary_bootstrap_indices_into, Xoshiro256PlusPlus};

/// Training window progression scheme across walk-forward rebalance folds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowMode {
    /// Fixed-length sliding lookback `[test_start - purge - train_window, test_start - purge)`.
    Rolling,
    /// Anchored growing lookback `[0, test_start - purge)`.
    Expanding,
}

/// Portfolio allocation strategy evaluated inside each walk-forward fold.
#[derive(Debug, Clone, PartialEq)]
pub enum AllocationStrategy {
    /// Naive equal-weight `1 / N` benchmark.
    EqualWeight,
    /// Diagonal inverse-volatility `w_i ~ 1 / sigma_i` benchmark.
    InverseVolatility,
    /// Equal Risk Contribution or general risk budgeting.
    Erc(RiskBudgetConfig),
    /// Hierarchical Risk Parity.
    Hrp(HrpConfig),
    /// Multi-asset Fractional Kelly (defaults to long-only simplex when `constraints` is `None`).
    Kelly {
        /// Kelly solver parameters.
        config: KellyConfig,
        /// Optional explicit constraint polytope (defaults to long-only simplex of size `N`).
        constraints: Option<KellyConstraints>,
    },
}

/// Rebalance transaction cost and market impact model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransactionCostModel {
    /// Proportional trading fee in basis points per dollar of risky notional traded (`1 bps = 1e-4`).
    pub proportional_bps: f64,
    /// Quadratic market-impact coefficient `c_imp * sum_i (delta_w_i)^2`.
    pub quadratic_impact: f64,
    /// Whether to deduct turnover costs for building the initial fold-0 position from cash.
    pub charge_initial_allocation: bool,
}

impl Default for TransactionCostModel {
    fn default() -> Self {
        Self {
            proportional_bps: 5.0,
            quadratic_impact: 0.0,
            charge_initial_allocation: false,
        }
    }
}

/// Configuration for Politis & Romano (1994) stationary block bootstrap confidence intervals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BootstrapConfig {
    /// Number of bootstrap resamples `B`.
    pub n_replicates: usize,
    /// Expected geometric block length `L_bar >= 1.0` (`None` selects `max(1, floor(M^(1/3)))`).
    pub avg_block_len: Option<f64>,
    /// Two-sided confidence level in `(0, 1)` (default `0.95`).
    pub confidence_level: f64,
    /// Deterministic base PRNG seed.
    pub seed: u64,
}

impl Default for BootstrapConfig {
    fn default() -> Self {
        Self {
            n_replicates: 1_000,
            avg_block_len: None,
            confidence_level: 0.95,
            seed: 42,
        }
    }
}

/// Full specification for a purged walk-forward backtest.
#[derive(Debug, Clone, PartialEq)]
pub struct WalkForwardConfig {
    /// Minimum (for expanding) or fixed (for rolling) training lookback length `W_train`.
    pub train_window: usize,
    /// Out-of-sample rebalance horizon `H` (periods held between rebalances).
    pub rebalance_step: usize,
    /// Number of periods purged immediately before each test fold (`p >= 0`).
    pub purge_window: usize,
    /// Number of periods embargoed immediately after each test fold (`e >= 0`, used in cross-fold splits).
    pub embargo_window: usize,
    /// Rolling vs. expanding training window progression.
    pub window_mode: WindowMode,
    /// Covariance estimator fitted strictly on each training slice.
    pub covariance_estimator: CovarianceEstimator,
    /// Portfolio optimization strategy evaluated on each training slice.
    pub strategy: AllocationStrategy,
    /// Transaction cost and slippage specification.
    pub cost_model: TransactionCostModel,
    /// Annualization factor `A` (e.g. `252.0` daily, `12.0` monthly).
    pub periods_per_year: f64,
    /// Fallback per-period risk-free rate when `ReturnPanel::risk_free` is `None`.
    pub default_risk_free_rate: f64,
    /// Tail confidence level for historical VaR and CVaR (default `0.95`).
    pub var_confidence: f64,
    /// Number of independent strategy trials `K_trials >= 1` for Deflated Sharpe Ratio.
    pub n_strategy_trials: usize,
    /// Cross-trial variance of non-annualized Sharpe ratios `V[SR_k]` for DSR (`0.0` if `K_trials == 1`).
    pub trials_sharpe_variance: f64,
    /// Optional stationary block bootstrap inference configuration.
    pub bootstrap: Option<BootstrapConfig>,
    /// Optional thread cap for `std::thread::scope` parallelism (`None` uses available parallelism).
    pub n_threads: Option<usize>,
}

impl Default for WalkForwardConfig {
    fn default() -> Self {
        Self {
            train_window: 252,
            rebalance_step: 21,
            purge_window: 5,
            embargo_window: 5,
            window_mode: WindowMode::Rolling,
            covariance_estimator: CovarianceEstimator::default(),
            strategy: AllocationStrategy::Erc(RiskBudgetConfig::default()),
            cost_model: TransactionCostModel::default(),
            periods_per_year: 252.0,
            default_risk_free_rate: 0.0,
            var_confidence: 0.95,
            n_strategy_trials: 1,
            trials_sharpe_variance: 0.0,
            bootstrap: None,
            n_threads: None,
        }
    }
}

/// Exact half-open index boundaries `[start, end)` for a single walk-forward fold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FoldSpec {
    /// Zero-based sequential fold index.
    pub fold_index: usize,
    /// Inclusive training window start index.
    pub train_start: usize,
    /// Exclusive training window end index (`train_end == test_start - purge_window`).
    pub train_end: usize,
    /// Inclusive purge interval start index (`== train_end`).
    pub purge_start: usize,
    /// Exclusive purge interval end index (`== test_start`).
    pub purge_end: usize,
    /// Inclusive out-of-sample test start index.
    pub test_start: usize,
    /// Exclusive out-of-sample test end index.
    pub test_end: usize,
    /// Inclusive post-test embargo start index (`== test_end`).
    pub embargo_start: usize,
    /// Exclusive post-test embargo end index (`min(test_end + embargo_window, T)`).
    pub embargo_end: usize,
}

/// Per-fold execution record captured during walk-forward simulation.
#[derive(Debug, Clone, PartialEq)]
pub struct FoldRecord {
    /// Index boundaries of this fold.
    pub spec: FoldSpec,
    /// Newly optimized target risky weights `w_k^*`.
    pub target_weights: Vec<f64>,
    /// Target risk-free cash weight `w_{k,0}^* = 1 - sum(w_k^*)`.
    pub cash_weight: f64,
    /// Mark-to-market drifted weights arriving immediately prior to rebalance.
    pub pre_rebalance_weights: Vec<f64>,
    /// One-way portfolio turnover `0.5 * sum_i |w_k^* - w_k^pre|`.
    pub one_way_turnover: f64,
    /// Two-way portfolio turnover `sum_i |w_k^* - w_k^pre|`.
    pub two_way_turnover: f64,
    /// Proportional + quadratic rebalance cost deducted at fold entry.
    pub transaction_cost: f64,
    /// Analytical covariance shrinkage intensity `delta_hat` if shrinkage was used.
    pub shrinkage_intensity: Option<f64>,
}

/// Two-sided percentile confidence interval from bootstrap replicates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConfidenceInterval {
    /// Lower confidence bound at quantile `(1 - level) / 2`.
    pub lower: f64,
    /// Bootstrap median (50th percentile).
    pub median: f64,
    /// Upper confidence bound at quantile `1 - (1 - level) / 2`.
    pub upper: f64,
    /// Nominal coverage level in `(0, 1)`.
    pub confidence_level: f64,
}

/// Stationary block bootstrap inference summary over key out-of-sample metrics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BootstrapSummary {
    /// Confidence interval for annualized Sharpe ratio.
    pub sharpe_ann_ci: ConfidenceInterval,
    /// Confidence interval for compound annual growth rate (CAGR).
    pub cagr_ci: ConfidenceInterval,
    /// Confidence interval for maximum drawdown.
    pub max_drawdown_ci: ConfidenceInterval,
    /// Number of replicates evaluated.
    pub n_replicates: usize,
    /// Expected geometric block length actually used.
    pub avg_block_len: f64,
}

/// Comprehensive out-of-sample performance, risk, and multiple-testing diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PerformanceMetrics {
    /// Number of out-of-sample evaluation periods `M`.
    pub n_oos_periods: usize,
    /// Cumulative compounded net return `W_M - 1`.
    pub cumulative_return: f64,
    /// Compound annual growth rate `W_M^(A / M) - 1`.
    pub cagr: f64,
    /// Annualized arithmetic mean net return `A * mean(r_p)`.
    pub annualized_mean: f64,
    /// Annualized net return volatility `sqrt(A) * std(r_p, ddof = 1)`.
    pub annualized_volatility: f64,
    /// Non-annualized per-period Sharpe ratio `mean(e) / std(e, ddof = 1)`.
    pub sharpe_ratio: f64,
    /// Annualized Sharpe ratio `sqrt(A) * sharpe_ratio`.
    pub annualized_sharpe: f64,
    /// Annualized Sortino ratio using full-sample downside deviation below `r_f`.
    pub annualized_sortino: f64,
    /// Maximum peak-to-trough fractional drawdown in `[0, 1]`.
    pub max_drawdown: f64,
    /// Longest drawdown duration in periods (peak to full recovery or end of sample).
    pub max_drawdown_duration: usize,
    /// Calmar ratio `CAGR / max_drawdown`.
    pub calmar_ratio: f64,
    /// Ulcer index `sqrt(mean(D_t^2))`.
    pub ulcer_index: f64,
    /// Historical Value-at-Risk loss quantile at `var_confidence` (positive loss magnitude).
    pub var: f64,
    /// Historical Conditional Value-at-Risk / Expected Shortfall at `var_confidence`.
    pub cvar: f64,
    /// Sample skewness `gamma_3` of excess returns.
    pub skewness: f64,
    /// Sample non-excess kurtosis `gamma_4` of excess returns (`3.0` for Gaussian).
    pub kurtosis: f64,
    /// Probabilistic Sharpe Ratio `PSR(0)` accounting for skewness and kurtosis.
    pub probabilistic_sharpe_ratio: f64,
    /// Deflated Sharpe Ratio `DSR` accounting for `n_strategy_trials` selection bias.
    pub deflated_sharpe_ratio: f64,
    /// Average one-way turnover per rebalance fold.
    pub average_one_way_turnover: f64,
    /// Sum of proportional and quadratic transaction costs across all folds.
    pub total_transaction_cost: f64,
    /// Optional stationary block bootstrap confidence intervals.
    pub bootstrap: Option<BootstrapSummary>,
}

/// Complete output of a purged walk-forward backtest run.
#[derive(Debug, Clone, PartialEq)]
pub struct BacktestResult {
    /// ISO dates for every out-of-sample period (`len == M`).
    pub oos_dates: Vec<String>,
    /// Period-by-period gross portfolio returns (`len == M`).
    pub gross_returns: Vec<f64>,
    /// Period-by-period net portfolio returns after rebalance costs (`len == M`).
    pub net_returns: Vec<f64>,
    /// Compounded net wealth curve starting at `1.0` (`len == M + 1`).
    pub wealth_curve: Vec<f64>,
    /// Fractional peak-to-trough drawdown curve (`len == M + 1`).
    pub drawdown_curve: Vec<f64>,
    /// Detailed per-fold allocation and turnover records.
    pub folds: Vec<FoldRecord>,
    /// Aggregate out-of-sample performance metrics.
    pub metrics: PerformanceMetrics,
}

/// Generates non-overlapping purged walk-forward [`FoldSpec`] schedules for `n_periods`.
pub fn build_walk_forward_folds(
    n_periods: usize,
    config: &WalkForwardConfig,
) -> Result<Vec<FoldSpec>> {
    if config.train_window < 2 {
        return Err(KellyError::InvalidParameter {
            name: "train_window",
            message: format!("train_window must be >= 2, got {}", config.train_window),
        });
    }
    if config.rebalance_step == 0 {
        return Err(KellyError::InvalidParameter {
            name: "rebalance_step",
            message: "rebalance_step must be >= 1".to_string(),
        });
    }
    let t0 = config
        .train_window
        .checked_add(config.purge_window)
        .ok_or_else(|| KellyError::InvalidParameter {
            name: "train_window + purge_window",
            message: "window lengths overflow usize".to_string(),
        })?;
    if n_periods <= t0 {
        return Err(KellyError::InsufficientObservations {
            context: "backtest::build_walk_forward_folds",
            required: t0 + 1,
            actual: n_periods,
        });
    }

    let mut folds = Vec::new();
    let mut test_start = t0;
    let mut fold_index = 0_usize;
    while test_start < n_periods {
        let test_end = (test_start + config.rebalance_step).min(n_periods);
        let purge_end = test_start;
        let purge_start = test_start - config.purge_window;
        let train_end = purge_start;
        let train_start = match config.window_mode {
            WindowMode::Rolling => train_end - config.train_window,
            WindowMode::Expanding => 0,
        };
        let embargo_start = test_end;
        let embargo_end = (test_end + config.embargo_window).min(n_periods);

        folds.push(FoldSpec {
            fold_index,
            train_start,
            train_end,
            purge_start,
            purge_end,
            test_start,
            test_end,
            embargo_start,
            embargo_end,
        });

        test_start = test_end;
        fold_index += 1;
    }

    Ok(folds)
}

/// Index partition produced by Purged & Embargoed K-Fold cross-validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PurgedKFoldSplit {
    /// Zero-based fold identifier.
    pub fold_index: usize,
    /// Sorted training indices strictly excluding test, purge, and embargo windows.
    pub train_indices: Vec<usize>,
    /// Contiguous sorted test indices for this fold.
    pub test_indices: Vec<usize>,
}

/// Generates Purged & Embargoed K-Fold cross-validation splits
/// (López de Prado 2018, Ch. 7) for cross-validation diagnostics.
pub fn build_purged_kfold_splits(
    n_periods: usize,
    n_splits: usize,
    purge_window: usize,
    embargo_window: usize,
) -> Result<Vec<PurgedKFoldSplit>> {
    if n_splits < 2 {
        return Err(KellyError::InvalidParameter {
            name: "n_splits",
            message: format!("n_splits must be >= 2, got {n_splits}"),
        });
    }
    if n_periods < n_splits {
        return Err(KellyError::InsufficientObservations {
            context: "backtest::build_purged_kfold_splits",
            required: n_splits,
            actual: n_periods,
        });
    }

    let base_size = n_periods / n_splits;
    let remainder = n_periods % n_splits;
    let mut splits = Vec::with_capacity(n_splits);
    let mut cursor = 0_usize;

    for fold_index in 0..n_splits {
        let fold_len = base_size + usize::from(fold_index < remainder);
        let test_start = cursor;
        let test_end = cursor + fold_len;
        cursor = test_end;

        let excl_start = test_start.saturating_sub(purge_window);
        let excl_end = test_end.saturating_add(embargo_window).min(n_periods);

        let test_indices: Vec<usize> = (test_start..test_end).collect();
        let mut train_indices = Vec::with_capacity(n_periods - (excl_end - excl_start));
        train_indices.extend(0..excl_start);
        train_indices.extend(excl_end..n_periods);

        splits.push(PurgedKFoldSplit {
            fold_index,
            train_indices,
            test_indices,
        });
    }

    Ok(splits)
}

fn sorted_percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = p.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn compute_ci(values: &mut [f64], confidence_level: f64) -> ConfidenceInterval {
    values.sort_by(|a, b| a.total_cmp(b));
    let alpha = 1.0 - confidence_level;
    ConfidenceInterval {
        lower: sorted_percentile(values, 0.5 * alpha),
        median: sorted_percentile(values, 0.5),
        upper: sorted_percentile(values, 1.0 - 0.5 * alpha),
        confidence_level,
    }
}

fn evaluate_bootstrap_replicate(
    net_returns: &[f64],
    rf_slice: Option<&[f64]>,
    default_rf: f64,
    periods_per_year: f64,
    indices: &[usize],
) -> (f64, f64, f64) {
    let m = indices.len();
    let mut wealth = 1.0_f64;
    let mut peak = 1.0_f64;
    let mut max_dd = 0.0_f64;
    let mut ex_sum = NeumaierSum::new();

    for &idx in indices {
        let r = net_returns[idx];
        let rf = rf_slice.map_or(default_rf, |s| s[idx]);
        ex_sum.add(r - rf);
        wealth *= 1.0 + r;
        if wealth > peak {
            peak = wealth;
        }
        if peak > 0.0 {
            let dd = (1.0 - wealth / peak).clamp(0.0, 1.0);
            if dd > max_dd {
                max_dd = dd;
            }
        }
    }

    let mean_e = ex_sum.total() / (m as f64);
    let mut var_acc = NeumaierSum::new();
    for &idx in indices {
        let e = net_returns[idx] - rf_slice.map_or(default_rf, |s| s[idx]);
        let d = e - mean_e;
        var_acc.add(d * d);
    }
    let std_e = (var_acc.total() / ((m - 1) as f64)).max(0.0).sqrt();
    let sharpe_ann = if std_e > 0.0 {
        periods_per_year.sqrt() * mean_e / std_e
    } else {
        0.0
    };
    let cagr = if wealth > 0.0 {
        wealth.powf(periods_per_year / (m as f64)) - 1.0
    } else {
        -1.0
    };
    (sharpe_ann, cagr, max_dd)
}

fn run_stationary_bootstrap(
    net_returns: &[f64],
    risk_free: Option<&[f64]>,
    default_rf: f64,
    periods_per_year: f64,
    config: &BootstrapConfig,
    n_threads: Option<usize>,
) -> Result<BootstrapSummary> {
    let m = net_returns.len();
    if config.n_replicates == 0 {
        return Err(KellyError::InvalidParameter {
            name: "bootstrap.n_replicates",
            message: "n_replicates must be >= 1".to_string(),
        });
    }
    if !config.confidence_level.is_finite()
        || config.confidence_level <= 0.0
        || config.confidence_level >= 1.0
    {
        return Err(KellyError::InvalidParameter {
            name: "bootstrap.confidence_level",
            message: format!(
                "confidence_level must lie strictly in (0, 1), got {}",
                config.confidence_level
            ),
        });
    }
    let avg_block_len = match config.avg_block_len {
        Some(l) => {
            if !l.is_finite() || l < 1.0 {
                return Err(KellyError::InvalidParameter {
                    name: "bootstrap.avg_block_len",
                    message: format!("avg_block_len must be finite and >= 1.0, got {l}"),
                });
            }
            l
        }
        None => (m as f64).cbrt().floor().max(1.0),
    };

    let b_total = config.n_replicates;
    let threads = resolve_thread_count(n_threads, b_total);

    let mut sharpes = vec![0.0_f64; b_total];
    let mut cagrs = vec![0.0_f64; b_total];
    let mut mdds = vec![0.0_f64; b_total];

    if threads <= 1 || b_total < 64 {
        let mut idx_buf = vec![0_usize; m];
        for b in 0..b_total {
            let mut rng = Xoshiro256PlusPlus::split_stream(config.seed, b as u64);
            stationary_bootstrap_indices_into(m, avg_block_len, &mut rng, &mut idx_buf)?;
            let (sr, cagr, mdd) = evaluate_bootstrap_replicate(
                net_returns,
                risk_free,
                default_rf,
                periods_per_year,
                &idx_buf,
            );
            sharpes[b] = sr;
            cagrs[b] = cagr;
            mdds[b] = mdd;
        }
    } else {
        let chunk_size = b_total.div_ceil(threads);
        let mut results: Vec<Result<Vec<(f64, f64, f64)>>> = Vec::new();
        thread::scope(|s| {
            let mut handles = Vec::new();
            for chunk_idx in 0..threads {
                let start = chunk_idx * chunk_size;
                if start >= b_total {
                    break;
                }
                let end = (start + chunk_size).min(b_total);
                let seed = config.seed;
                handles.push(s.spawn(move || -> Result<Vec<(f64, f64, f64)>> {
                    let mut local = Vec::with_capacity(end - start);
                    let mut idx_buf = vec![0_usize; m];
                    for b in start..end {
                        let mut rng = Xoshiro256PlusPlus::split_stream(seed, b as u64);
                        stationary_bootstrap_indices_into(
                            m,
                            avg_block_len,
                            &mut rng,
                            &mut idx_buf,
                        )?;
                        local.push(evaluate_bootstrap_replicate(
                            net_returns,
                            risk_free,
                            default_rf,
                            periods_per_year,
                            &idx_buf,
                        ));
                    }
                    Ok(local)
                }));
            }
            for handle in handles {
                match handle.join() {
                    Ok(res) => results.push(res),
                    Err(_) => results.push(Err(KellyError::InvalidParameter {
                        name: "bootstrap_thread",
                        message: "worker thread failed during stationary bootstrap".to_string(),
                    })),
                }
            }
        });

        let mut offset = 0_usize;
        for chunk_res in results {
            let chunk = chunk_res?;
            for (sr, cagr, mdd) in chunk {
                sharpes[offset] = sr;
                cagrs[offset] = cagr;
                mdds[offset] = mdd;
                offset += 1;
            }
        }
    }

    Ok(BootstrapSummary {
        sharpe_ann_ci: compute_ci(&mut sharpes, config.confidence_level),
        cagr_ci: compute_ci(&mut cagrs, config.confidence_level),
        max_drawdown_ci: compute_ci(&mut mdds, config.confidence_level),
        n_replicates: b_total,
        avg_block_len,
    })
}

/// Computes out-of-sample performance, risk, PSR/DSR, and optional stationary
/// block bootstrap confidence intervals from a net return series.
#[allow(clippy::too_many_arguments)]
pub fn compute_performance_metrics(
    net_returns: &[f64],
    risk_free: Option<&[f64]>,
    default_rf: f64,
    periods_per_year: f64,
    var_confidence: f64,
    n_trials: usize,
    trials_sr_var: f64,
    avg_turnover: f64,
    total_tc: f64,
    bootstrap: Option<&BootstrapConfig>,
) -> Result<PerformanceMetrics> {
    compute_performance_metrics_with_threads(
        net_returns,
        risk_free,
        default_rf,
        periods_per_year,
        var_confidence,
        n_trials,
        trials_sr_var,
        avg_turnover,
        total_tc,
        bootstrap,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn compute_performance_metrics_with_threads(
    net_returns: &[f64],
    risk_free: Option<&[f64]>,
    default_rf: f64,
    periods_per_year: f64,
    var_confidence: f64,
    n_trials: usize,
    trials_sr_var: f64,
    avg_turnover: f64,
    total_tc: f64,
    bootstrap: Option<&BootstrapConfig>,
    n_threads: Option<usize>,
) -> Result<PerformanceMetrics> {
    let m = net_returns.len();
    if m < 2 {
        return Err(KellyError::InsufficientObservations {
            context: "backtest::compute_performance_metrics",
            required: 2,
            actual: m,
        });
    }
    validate_finite_slice(
        net_returns,
        "backtest::compute_performance_metrics net_returns",
    )?;
    if !default_rf.is_finite() {
        return Err(KellyError::NonFiniteValue {
            context: "backtest::compute_performance_metrics default_rf",
            index: 0,
            value: default_rf,
        });
    }
    if let Some(rf) = risk_free {
        if rf.len() != m {
            return Err(KellyError::InvalidDimension {
                context: "backtest::compute_performance_metrics risk_free",
                expected: m,
                actual: rf.len(),
            });
        }
        validate_finite_slice(rf, "backtest::compute_performance_metrics risk_free")?;
    }
    if !periods_per_year.is_finite() || periods_per_year <= 0.0 {
        return Err(KellyError::InvalidParameter {
            name: "periods_per_year",
            message: format!("periods_per_year must be finite and > 0, got {periods_per_year}"),
        });
    }
    if !var_confidence.is_finite() || var_confidence <= 0.0 || var_confidence >= 1.0 {
        return Err(KellyError::InvalidParameter {
            name: "var_confidence",
            message: format!("var_confidence must lie strictly in (0, 1), got {var_confidence}"),
        });
    }
    if n_trials == 0 {
        return Err(KellyError::InvalidParameter {
            name: "n_trials",
            message: "n_trials must be >= 1".to_string(),
        });
    }
    if !trials_sr_var.is_finite() || trials_sr_var < 0.0 {
        return Err(KellyError::InvalidParameter {
            name: "trials_sr_var",
            message: format!("trials_sr_var must be finite and >= 0, got {trials_sr_var}"),
        });
    }

    let mf = m as f64;
    let mut wealth = 1.0_f64;
    let mut peak = 1.0_f64;
    let mut max_dd = 0.0_f64;
    let mut cur_dd_dur = 0_usize;
    let mut max_dd_dur = 0_usize;
    let mut dd_sq_sum = NeumaierSum::new();
    let mut ret_sum = NeumaierSum::new();
    let mut ex_sum = NeumaierSum::new();
    let mut downside_sq_sum = NeumaierSum::new();

    let mut excess = Vec::with_capacity(m);
    let mut losses = Vec::with_capacity(m);

    for t in 0..m {
        let r = net_returns[t];
        let rf = risk_free.map_or(default_rf, |s| s[t]);
        let e = r - rf;
        excess.push(e);
        losses.push(-r);

        ret_sum.add(r);
        ex_sum.add(e);
        if e < 0.0 {
            downside_sq_sum.add(e * e);
        }

        wealth *= 1.0 + r;
        if wealth >= peak {
            peak = wealth;
            cur_dd_dur = 0;
        } else {
            cur_dd_dur += 1;
            if cur_dd_dur > max_dd_dur {
                max_dd_dur = cur_dd_dur;
            }
        }
        let dd = if peak > 0.0 {
            (1.0 - wealth / peak).clamp(0.0, 1.0)
        } else {
            1.0
        };
        if dd > max_dd {
            max_dd = dd;
        }
        dd_sq_sum.add(dd * dd);
    }

    let cumulative_return = wealth - 1.0;
    let cagr = if wealth > 0.0 {
        wealth.powf(periods_per_year / mf) - 1.0
    } else {
        -1.0
    };
    let mean_r = ret_sum.total() / mf;
    let annualized_mean = periods_per_year * mean_r;

    let mut var_r_acc = NeumaierSum::new();
    for &r in net_returns {
        let d = r - mean_r;
        var_r_acc.add(d * d);
    }
    let var_r = (var_r_acc.total() / ((m - 1) as f64)).max(0.0);
    let annualized_volatility = (periods_per_year * var_r).sqrt();

    let mean_e = ex_sum.total() / mf;
    let mut m2_acc = NeumaierSum::new();
    let mut m3_acc = NeumaierSum::new();
    let mut m4_acc = NeumaierSum::new();
    for &e in &excess {
        let d = e - mean_e;
        let d2 = d * d;
        m2_acc.add(d2);
        m3_acc.add(d2 * d);
        m4_acc.add(d2 * d2);
    }
    let ss_e = m2_acc.total();
    let std_e = (ss_e / ((m - 1) as f64)).max(0.0).sqrt();
    let sharpe_ratio = if std_e > 0.0 { mean_e / std_e } else { 0.0 };
    let annualized_sharpe = periods_per_year.sqrt() * sharpe_ratio;

    let downside_dev = (downside_sq_sum.total() / mf).max(0.0).sqrt();
    let annualized_sortino = if downside_dev > 0.0 {
        periods_per_year.sqrt() * mean_e / downside_dev
    } else {
        f64::NAN
    };

    let calmar_ratio = if max_dd > 0.0 {
        cagr / max_dd
    } else {
        f64::NAN
    };
    let ulcer_index = (dd_sq_sum.total() / mf).max(0.0).sqrt();

    // Rockafellar-Uryasev (2000) exact empirical VaR & CVaR
    losses.sort_by(|a, b| a.total_cmp(b));
    let k = ((var_confidence * mf).ceil() as usize).clamp(1, m);
    let var = losses[k - 1];
    let mut tail_sum = NeumaierSum::new();
    for &l in &losses[k..] {
        tail_sum.add(l);
    }
    tail_sum.add(((k as f64) - var_confidence * mf) * losses[k - 1]);
    let cvar = tail_sum.total() / ((1.0 - var_confidence) * mf);

    // Higher moments for PSR & DSR (non-excess kurtosis: 3.0 for Gaussian)
    let mu2 = ss_e / mf;
    let (skewness, kurtosis) = if mu2 > 0.0 {
        let mu3 = m3_acc.total() / mf;
        let mu4 = m4_acc.total() / mf;
        (mu3 / mu2.powf(1.5), mu4 / (mu2 * mu2))
    } else {
        (0.0, 3.0)
    };

    let sr_var_num =
        1.0 - skewness * sharpe_ratio + 0.25 * (kurtosis - 1.0) * sharpe_ratio * sharpe_ratio;
    let sigma_sr = if sr_var_num > 0.0 {
        (sr_var_num / ((m - 1) as f64)).sqrt()
    } else {
        0.0
    };

    let psr_of = |sr_star: f64| -> Result<f64> {
        if sigma_sr > 0.0 {
            normal_cdf((sharpe_ratio - sr_star) / sigma_sr)
        } else if sharpe_ratio > sr_star {
            Ok(1.0)
        } else if sharpe_ratio < sr_star {
            Ok(0.0)
        } else {
            Ok(0.5)
        }
    };

    let probabilistic_sharpe_ratio = psr_of(0.0)?;
    let sr0_star = if n_trials <= 1 || trials_sr_var == 0.0 {
        0.0
    } else {
        const EULER_MASCHERONI: f64 = 0.577_215_664_901_532_9;
        let kf = n_trials as f64;
        let p1 = 1.0 - 1.0 / kf;
        let p2 = 1.0 - 1.0 / (kf * std::f64::consts::E);
        let z1 = normal_inv_cdf(p1)?;
        let z2 = normal_inv_cdf(p2)?;
        trials_sr_var.sqrt() * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)
    };
    let deflated_sharpe_ratio = psr_of(sr0_star)?;

    let bootstrap_summary = match bootstrap {
        Some(bcfg) => Some(run_stationary_bootstrap(
            net_returns,
            risk_free,
            default_rf,
            periods_per_year,
            bcfg,
            n_threads,
        )?),
        None => None,
    };

    Ok(PerformanceMetrics {
        n_oos_periods: m,
        cumulative_return,
        cagr,
        annualized_mean,
        annualized_volatility,
        sharpe_ratio,
        annualized_sharpe,
        annualized_sortino,
        max_drawdown: max_dd,
        max_drawdown_duration: max_dd_dur,
        calmar_ratio,
        ulcer_index,
        var,
        cvar,
        skewness,
        kurtosis,
        probabilistic_sharpe_ratio,
        deflated_sharpe_ratio,
        average_one_way_turnover: avg_turnover,
        total_transaction_cost: total_tc,
        bootstrap: bootstrap_summary,
    })
}

#[derive(Debug, Default)]
struct FoldWorkspace {
    cov_ws: CovWorkspace,
    erc_ws: ErcWorkspace,
}

fn solve_fold_weights(
    panel: &ReturnPanel,
    spec: FoldSpec,
    config: &WalkForwardConfig,
    ws: &mut FoldWorkspace,
) -> Result<(Vec<f64>, Option<f64>)> {
    let n = panel.n_assets();
    let t_train = spec.train_end - spec.train_start;
    let raw_slice = &panel.returns.as_slice()[spec.train_start * n..spec.train_end * n];
    let train_rf = panel
        .risk_free
        .as_ref()
        .map(|rf| &rf[spec.train_start..spec.train_end]);

    match &config.strategy {
        AllocationStrategy::EqualWeight => Ok((vec![1.0 / (n as f64); n], None)),
        AllocationStrategy::InverseVolatility => {
            let est = estimate_covariance_slice_with_ws(
                raw_slice,
                t_train,
                n,
                &config.covariance_estimator,
                Some(1),
                &mut ws.cov_ws,
            )?;
            let mut sum_inv = NeumaierSum::new();
            let mut inv_vol = Vec::with_capacity(n);
            for (idx, &v) in est.volatilities.iter().enumerate() {
                if !v.is_finite() || v <= 0.0 {
                    return Err(KellyError::ZeroVarianceAsset { asset_index: idx });
                }
                let iv = 1.0 / v;
                inv_vol.push(iv);
                sum_inv.add(iv);
            }
            let denom = sum_inv.total();
            let weights = inv_vol.into_iter().map(|iv| iv / denom).collect();
            Ok((weights, est.shrinkage_intensity))
        }
        AllocationStrategy::Erc(erc_cfg) => {
            let est = estimate_covariance_slice_with_ws(
                raw_slice,
                t_train,
                n,
                &config.covariance_estimator,
                Some(1),
                &mut ws.cov_ws,
            )?;
            let res = solve_erc_with_ws(&est.covariance, erc_cfg, &mut ws.erc_ws)?;
            Ok((res.weights, est.shrinkage_intensity))
        }
        AllocationStrategy::Hrp(hrp_cfg) => {
            let est = estimate_covariance_slice_with_ws(
                raw_slice,
                t_train,
                n,
                &config.covariance_estimator,
                Some(1),
                &mut ws.cov_ws,
            )?;
            let res = solve_hrp(&est.covariance, hrp_cfg)?;
            Ok((res.weights, est.shrinkage_intensity))
        }
        AllocationStrategy::Kelly {
            config: kelly_cfg,
            constraints,
        } => {
            let c = constraints
                .clone()
                .unwrap_or_else(|| KellyConstraints::long_only_simplex(n));
            match kelly_cfg.objective {
                KellyObjective::QuadraticLogApprox => {
                    let est = estimate_covariance_slice_with_ws(
                        raw_slice,
                        t_train,
                        n,
                        &config.covariance_estimator,
                        Some(1),
                        &mut ws.cov_ws,
                    )?;
                    let mut kcfg = *kelly_cfg;
                    if let Some(rf_slice) = train_rf {
                        let mut rf_acc = NeumaierSum::new();
                        for &r in rf_slice {
                            rf_acc.add(r);
                        }
                        kcfg.risk_free_rate = rf_acc.total() / (rf_slice.len() as f64);
                    }
                    let res = solve_kelly_quadratic(&est.mean, &est.covariance, &c, &kcfg)?;
                    Ok((res.weights, est.shrinkage_intensity))
                }
                KellyObjective::ExactEmpiricalLogGrowth => {
                    let train_returns =
                        panel.returns.slice_rows(spec.train_start, spec.train_end)?;
                    let res = solve_kelly_empirical(&train_returns, train_rf, &c, kelly_cfg)?;
                    Ok((res.weights, None))
                }
            }
        }
    }
}

/// Executes a full purged walk-forward backtest on `panel`, solving independent
/// fold allocations in parallel via `std::thread::scope` and stitching exact
/// path-dependent weight drift and transaction costs chronologically.
pub fn run_walk_forward(panel: &ReturnPanel, config: &WalkForwardConfig) -> Result<BacktestResult> {
    if !config.cost_model.proportional_bps.is_finite() || config.cost_model.proportional_bps < 0.0 {
        return Err(KellyError::InvalidParameter {
            name: "cost_model.proportional_bps",
            message: "proportional_bps must be finite and >= 0".to_string(),
        });
    }
    if !config.cost_model.quadratic_impact.is_finite() || config.cost_model.quadratic_impact < 0.0 {
        return Err(KellyError::InvalidParameter {
            name: "cost_model.quadratic_impact",
            message: "quadratic_impact must be finite and >= 0".to_string(),
        });
    }
    if !config.default_risk_free_rate.is_finite() || config.default_risk_free_rate <= -1.0 {
        return Err(KellyError::InvalidParameter {
            name: "default_risk_free_rate",
            message: "default_risk_free_rate must be finite and > -1".to_string(),
        });
    }

    let fold_specs = build_walk_forward_folds(panel.n_periods(), config)?;
    let t0 = fold_specs[0].test_start;
    let m_oos = panel.n_periods() - t0;
    if m_oos < 2 {
        return Err(KellyError::InsufficientObservations {
            context: "backtest::run_walk_forward",
            required: 2,
            actual: m_oos,
        });
    }
    let n_folds = fold_specs.len();
    let n_assets = panel.n_assets();
    let threads = resolve_thread_count(config.n_threads, n_folds);

    // Solve all independent fold optimizations in parallel via std::thread::scope
    // using round-robin striping to balance both rolling and expanding windows across cores
    let solved_folds: Vec<(Vec<f64>, Option<f64>)> = if threads <= 1 || n_folds == 1 {
        let mut ws = FoldWorkspace::default();
        let mut out = Vec::with_capacity(n_folds);
        for &spec in &fold_specs {
            out.push(solve_fold_weights(panel, spec, config, &mut ws)?);
        }
        out
    } else {
        type IndexedFoldBatch = Vec<(usize, (Vec<f64>, Option<f64>))>;
        let specs_slice = fold_specs.as_slice();
        let next_fold = AtomicUsize::new(0);
        let mut worker_results: Vec<Result<IndexedFoldBatch>> = Vec::with_capacity(threads);
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(threads);
            let next_ref = &next_fold;
            for _ in 0..threads {
                handles.push(s.spawn(move || -> Result<IndexedFoldBatch> {
                    let mut local = Vec::new();
                    let mut ws = FoldWorkspace::default();
                    loop {
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= n_folds {
                            break;
                        }
                        let solved = solve_fold_weights(panel, specs_slice[idx], config, &mut ws)?;
                        local.push((idx, solved));
                    }
                    Ok(local)
                }));
            }
            for handle in handles {
                match handle.join() {
                    Ok(res) => worker_results.push(res),
                    Err(_) => worker_results.push(Err(KellyError::InvalidParameter {
                        name: "walk_forward_thread",
                        message: "worker thread panicked during fold optimization".to_string(),
                    })),
                }
            }
        });
        let mut ordered: Vec<Option<(Vec<f64>, Option<f64>)>> = vec![None; n_folds];
        for wr in worker_results {
            for (idx, solved) in wr? {
                ordered[idx] = Some(solved);
            }
        }
        let mut out = Vec::with_capacity(n_folds);
        for item in ordered {
            let solved = item.ok_or(KellyError::InvalidParameter {
                name: "walk_forward_thread",
                message: "missing solved fold in parallel reassembly".to_string(),
            })?;
            out.push(solved);
        }
        out
    };

    // Stitch folds chronologically with exact mark-to-market drift and transaction costs
    let raw_returns = panel.returns.as_slice();
    let c_prop = config.cost_model.proportional_bps * 1e-4;
    let c_imp = config.cost_model.quadratic_impact;

    let mut oos_dates = Vec::with_capacity(m_oos);
    let mut gross_returns = Vec::with_capacity(m_oos);
    let mut net_returns = Vec::with_capacity(m_oos);
    let mut oos_rf: Option<Vec<f64>> = panel.risk_free.as_ref().map(|_| Vec::with_capacity(m_oos));
    let mut wealth_curve = Vec::with_capacity(m_oos + 1);
    let mut drawdown_curve = Vec::with_capacity(m_oos + 1);
    let mut fold_records = Vec::with_capacity(n_folds);

    let mut wealth = 1.0_f64;
    let mut peak = 1.0_f64;
    wealth_curve.push(wealth);
    drawdown_curve.push(0.0);

    let mut drifted_weights: Vec<f64> = vec![0.0_f64; n_assets];
    let mut total_one_way_turnover = NeumaierSum::new();
    let mut total_tc = NeumaierSum::new();

    for (k, (&spec, (target_weights, shrinkage_intensity))) in
        fold_specs.iter().zip(solved_folds).enumerate()
    {
        let pre_rebalance_weights = if k == 0 && !config.cost_model.charge_initial_allocation {
            target_weights.clone()
        } else {
            drifted_weights.clone()
        };

        let mut two_way_acc = NeumaierSum::new();
        let mut quad_delta_acc = NeumaierSum::new();
        let mut w_sum = NeumaierSum::new();
        for i in 0..n_assets {
            let dw = target_weights[i] - pre_rebalance_weights[i];
            two_way_acc.add(dw.abs());
            quad_delta_acc.add(dw * dw);
            w_sum.add(target_weights[i]);
        }
        let two_way_turnover = two_way_acc.total();
        let one_way_turnover = 0.5 * two_way_turnover;
        let transaction_cost = c_prop * two_way_turnover + c_imp * quad_delta_acc.total();
        let cash_weight = 1.0 - w_sum.total();

        total_one_way_turnover.add(one_way_turnover);
        total_tc.add(transaction_cost);

        let mut curr_w = target_weights.clone();
        let mut curr_w0 = cash_weight;

        for t in spec.test_start..spec.test_end {
            let rf_t = panel
                .risk_free
                .as_ref()
                .map_or(config.default_risk_free_rate, |rf| rf[t]);
            let r_row = &raw_returns[t * n_assets..(t + 1) * n_assets];

            let gross_r = curr_w0 * rf_t + dot_compensated_unrolled4(&curr_w, r_row);
            let gross_factor = 1.0 + gross_r;
            if !gross_factor.is_finite() || gross_factor <= 0.0 {
                return Err(KellyError::InsolventPortfolio {
                    period: t,
                    gross_return: gross_factor,
                });
            }

            let net_factor = if t == spec.test_start {
                (1.0 - transaction_cost) * gross_factor
            } else {
                gross_factor
            };
            if !net_factor.is_finite() || net_factor <= 0.0 {
                return Err(KellyError::InsolventPortfolio {
                    period: t,
                    gross_return: net_factor,
                });
            }
            let net_r = net_factor - 1.0;

            wealth *= net_factor;
            if wealth > peak {
                peak = wealth;
            }
            let dd = if peak > 0.0 {
                (1.0 - wealth / peak).clamp(0.0, 1.0)
            } else {
                1.0
            };

            oos_dates.push(panel.dates[t].clone());
            gross_returns.push(gross_r);
            net_returns.push(net_r);
            if let Some(ref mut rf_out) = oos_rf {
                rf_out.push(rf_t);
            }
            wealth_curve.push(wealth);
            drawdown_curve.push(dd);

            // Drift risky & cash weights to end of period t
            let inv_gross = 1.0 / gross_factor;
            for i in 0..n_assets {
                curr_w[i] = curr_w[i] * (1.0 + r_row[i]) * inv_gross;
            }
            curr_w0 = curr_w0 * (1.0 + rf_t) * inv_gross;
        }

        drifted_weights = curr_w;

        fold_records.push(FoldRecord {
            spec,
            target_weights,
            cash_weight,
            pre_rebalance_weights,
            one_way_turnover,
            two_way_turnover,
            transaction_cost,
            shrinkage_intensity,
        });
    }

    let avg_turnover = total_one_way_turnover.total() / (n_folds as f64);
    let metrics = compute_performance_metrics_with_threads(
        &net_returns,
        oos_rf.as_deref(),
        config.default_risk_free_rate,
        config.periods_per_year,
        config.var_confidence,
        config.n_strategy_trials,
        config.trials_sharpe_variance,
        avg_turnover,
        total_tc.total(),
        config.bootstrap.as_ref(),
        config.n_threads,
    )?;

    Ok(BacktestResult {
        oos_dates,
        gross_returns,
        net_returns,
        wealth_curve,
        drawdown_curve,
        folds: fold_records,
        metrics,
    })
}
