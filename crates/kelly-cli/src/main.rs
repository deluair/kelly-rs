//! Zero-dependency production command-line interface for `kelly-rs`.
//!
//! Supports `estimate`, `parity`, `bench`, `demo`, `cov`, `erc`, `hrp`, `kelly`,
//! `backtest`, `version`, and `help` using only `kelly-core` and Rust `std`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::thread;
use std::time::Instant;

use kelly_core::backtest::{
    run_walk_forward, AllocationStrategy, BacktestResult, BootstrapConfig, PerformanceMetrics,
    TransactionCostModel, WalkForwardConfig, WindowMode,
};
use kelly_core::covariance::{
    estimate_covariance_parallel, CovarianceEstimate, CovarianceEstimator, DofConvention,
    ShrinkageTarget,
};
use kelly_core::erc::{
    solve_erc, solve_erc_ccd, solve_erc_newton, ErcResult, ErcSolverMethod, RiskBudgetConfig,
};
use kelly_core::error::{KellyError, Result};
use kelly_core::hrp::{
    solve_hrp_parallel, ClusterVarianceMode, DistanceMetric, HrpConfig, HrpResult, LinkageMethod,
};
use kelly_core::io::{JsonValue, MissingPolicy, ReturnPanel};
use kelly_core::kelly::{
    solve_kelly_empirical_parallel, solve_kelly_quadratic, FractionalScaling, KellyConfig,
    KellyConstraints, KellyObjective, KellyResult,
};
use kelly_core::linalg::Cholesky;
use kelly_core::rng::{generate_factor_return_panel, FactorPanelSpec};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_usage() {
    println!(
        "kelly {VERSION} — Pure-Rust ERC, HRP, Fractional Kelly & Purged Walk-Forward CLI\n\
         \n\
         USAGE:\n\
           kelly <command> [options]\n\
         \n\
         PRIMARY COMMANDS:\n\
           estimate   --input <csv> [--output <json>] [--threads N]\n\
                      Run full portfolio estimation (LW shrinkage, ERC, HRP, Kelly, walk-forward)\n\
           parity     --input <csv> [--output <json>] [--threads N]\n\
                      Run exact multi-method parity suite and write machine-readable JSON\n\
           bench      --input <csv> [--runs 3] [--threads N] [--output <json>]\n\
                      Run cold + warm end-to-end and compute-only timing benchmarks\n\
           demo       [--threads N] [--output <json>]\n\
                      Run self-contained 30-asset x 756-day synthetic showcase\n\
         \n\
         COMPONENT COMMANDS:\n\
           cov        --input <csv> [--estimator lw-cc|lw-id|oas|sample|ewma] [--output <json>]\n\
           erc        --input <csv> [--method hybrid|ccd|newton] [--output <json>]\n\
           hrp        --input <csv> [--linkage single|complete|average|ward] [--output <json>]\n\
           kelly      --input <csv> [--objective quad|empirical] [--fraction 0.5] [--output <json>]\n\
           backtest   --input <csv> [--strategy erc|hrp|kelly|ew|iv] [--bootstrap N] [--output <json>]\n\
           version    Print version information\n\
           help       Show this help message\n\
         \n\
         COMMON OPTIONS:\n\
           --input <path>            Wide return CSV file\n\
           --output <path>           Write pretty-printed JSON output to file\n\
           --threads <N>             Worker thread count (default: available CPU cores)\n\
           --date-col <name>         Date column name (auto-detected if omitted)\n\
           --rf-col <name>           Risk-free return column name (auto-detected if omitted)\n\
           --rf <float>              Constant per-period risk-free rate (default: 0.0)\n\
           --missing <policy>        drop-row (default) | drop-col | error\n\
           --periods-per-year <f64>  Annualization factor (default: 252.0)\n\
           --fraction <f64>          Fractional Kelly multiplier kappa (default: 0.5)\n\
           --runs <N>                Warm benchmark repetitions for `bench` (default: 3)"
    );
}

struct ParsedArgs {
    options: BTreeMap<String, String>,
    flags: Vec<String>,
    positionals: Vec<String>,
}

impl ParsedArgs {
    fn parse(raw: &[String]) -> Result<Self> {
        let mut options = BTreeMap::new();
        let mut flags = Vec::new();
        let mut positionals = Vec::new();
        let mut i = 0_usize;

        while i < raw.len() {
            let token = &raw[i];
            if let Some(rest) = token.strip_prefix("--") {
                if let Some((k, v)) = rest.split_once('=') {
                    options.insert(k.to_string(), v.to_string());
                    i += 1;
                } else if i + 1 < raw.len() && !raw[i + 1].starts_with("--") {
                    options.insert(rest.to_string(), raw[i + 1].clone());
                    i += 2;
                } else {
                    flags.push(rest.to_string());
                    i += 1;
                }
            } else if token == "-h" {
                flags.push("help".to_string());
                i += 1;
            } else if token == "-V" {
                flags.push("version".to_string());
                i += 1;
            } else {
                positionals.push(token.clone());
                i += 1;
            }
        }

        Ok(Self {
            options,
            flags,
            positionals,
        })
    }

    fn has_flag(&self, name: &str) -> bool {
        self.flags.iter().any(|f| f == name) || self.options.contains_key(name)
    }

    fn get_str(&self, name: &str) -> Option<&str> {
        self.options.get(name).map(String::as_str)
    }

    fn require_path(&self, name: &'static str) -> Result<PathBuf> {
        match self.options.get(name) {
            Some(p) if !p.is_empty() => Ok(PathBuf::from(p)),
            _ => Err(KellyError::InvalidParameter {
                name,
                message: format!("missing required option `--{name} <path>`"),
            }),
        }
    }

    fn opt_path(&self, name: &str) -> Option<PathBuf> {
        self.options
            .get(name)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
    }

    fn opt_usize(&self, name: &'static str) -> Result<Option<usize>> {
        match self.options.get(name) {
            None => Ok(None),
            Some(val) => {
                let parsed = val
                    .parse::<usize>()
                    .map_err(|_| KellyError::InvalidParameter {
                        name,
                        message: format!("expected non-negative integer for --{name}, got `{val}`"),
                    })?;
                Ok(Some(parsed))
            }
        }
    }

    fn opt_f64(&self, name: &'static str) -> Result<Option<f64>> {
        match self.options.get(name) {
            None => Ok(None),
            Some(val) => {
                let parsed = val
                    .parse::<f64>()
                    .map_err(|_| KellyError::InvalidParameter {
                        name,
                        message: format!("expected finite float for --{name}, got `{val}`"),
                    })?;
                if !parsed.is_finite() {
                    return Err(KellyError::InvalidParameter {
                        name,
                        message: format!("--{name} must be finite, got `{val}`"),
                    });
                }
                Ok(Some(parsed))
            }
        }
    }

    fn resolve_threads(&self) -> Result<usize> {
        match self.opt_usize("threads")? {
            Some(0) => Err(KellyError::InvalidParameter {
                name: "threads",
                message: "--threads must be >= 1".to_string(),
            }),
            Some(n) => Ok(n),
            None => Ok(thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1)),
        }
    }

    fn missing_policy(&self) -> Result<MissingPolicy> {
        match self.get_str("missing") {
            None | Some("drop-row") => Ok(MissingPolicy::DropRow),
            Some("drop-col") => Ok(MissingPolicy::DropColumn),
            Some("error") => Ok(MissingPolicy::Error),
            Some(other) => Err(KellyError::InvalidParameter {
                name: "missing",
                message: format!(
                    "invalid --missing policy `{other}` (expected drop-row, drop-col, or error)"
                ),
            }),
        }
    }
}

fn load_panel(args: &ParsedArgs) -> Result<(PathBuf, ReturnPanel)> {
    let path = args.require_path("input")?;
    let policy = args.missing_policy()?;
    let panel = ReturnPanel::from_wide_csv_auto(
        &path,
        args.get_str("date-col"),
        args.get_str("rf-col"),
        policy,
    )?;
    Ok((path, panel))
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1_000.0
}

fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn min_f64(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::INFINITY, f64::min)
}

fn max_f64(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

fn json_f64_vec(vals: &[f64]) -> JsonValue {
    JsonValue::Array(vals.iter().map(|&v| JsonValue::Number(v)).collect())
}

fn json_usize_vec(vals: &[usize]) -> JsonValue {
    JsonValue::Array(vals.iter().map(|&v| JsonValue::Number(v as f64)).collect())
}

fn json_str_vec(vals: &[String]) -> JsonValue {
    JsonValue::Array(vals.iter().map(|s| JsonValue::String(s.clone())).collect())
}

fn json_opt_f64(val: Option<f64>) -> JsonValue {
    match val {
        Some(v) => JsonValue::Number(v),
        None => JsonValue::Null,
    }
}

fn cov_to_json(est: &CovarianceEstimate, label: &str) -> Result<JsonValue> {
    let trace = est.covariance.trace()?;
    let frob_sq = est.covariance.frobenius_norm_sq();
    let n = est.n_assets;
    let diag_vars: Vec<f64> = (0..n)
        .map(|i| est.covariance.as_slice()[i * n + i])
        .collect();
    Ok(JsonValue::Object(vec![
        (
            "estimator".to_string(),
            JsonValue::String(label.to_string()),
        ),
        (
            "n_observations".to_string(),
            JsonValue::Number(est.n_observations as f64),
        ),
        (
            "n_assets".to_string(),
            JsonValue::Number(est.n_assets as f64),
        ),
        (
            "shrinkage_intensity".to_string(),
            json_opt_f64(est.shrinkage_intensity),
        ),
        ("trace".to_string(), JsonValue::Number(trace)),
        ("frobenius_norm_sq".to_string(), JsonValue::Number(frob_sq)),
        ("mean".to_string(), json_f64_vec(&est.mean)),
        ("volatilities".to_string(), json_f64_vec(&est.volatilities)),
        ("diag_variances".to_string(), json_f64_vec(&diag_vars)),
    ]))
}

fn erc_to_json(res: &ErcResult) -> JsonValue {
    JsonValue::Object(vec![
        ("weights".to_string(), json_f64_vec(&res.weights)),
        (
            "marginal_risk_contributions".to_string(),
            json_f64_vec(&res.marginal_risk_contributions),
        ),
        (
            "risk_contributions".to_string(),
            json_f64_vec(&res.risk_contributions),
        ),
        (
            "relative_risk_contributions".to_string(),
            json_f64_vec(&res.relative_risk_contributions),
        ),
        (
            "portfolio_volatility".to_string(),
            JsonValue::Number(res.portfolio_volatility),
        ),
        (
            "max_rc_error".to_string(),
            JsonValue::Number(res.max_rc_error),
        ),
        (
            "grad_norm_inf".to_string(),
            JsonValue::Number(res.grad_norm_inf),
        ),
        (
            "iterations".to_string(),
            JsonValue::Number(res.iterations as f64),
        ),
        ("converged".to_string(), JsonValue::Bool(res.converged)),
    ])
}

fn hrp_to_json(res: &HrpResult, include_linkage_distances: bool) -> JsonValue {
    let mut entries = vec![
        ("weights".to_string(), json_f64_vec(&res.weights)),
        (
            "seriation_order".to_string(),
            json_usize_vec(&res.seriation_order),
        ),
        (
            "portfolio_volatility".to_string(),
            JsonValue::Number(res.portfolio_volatility),
        ),
        (
            "risk_contributions".to_string(),
            json_f64_vec(&res.risk_contributions),
        ),
        (
            "relative_risk_contributions".to_string(),
            json_f64_vec(&res.relative_risk_contributions),
        ),
    ];
    if include_linkage_distances {
        let dists: Vec<f64> = res.linkage_tree.nodes.iter().map(|n| n.distance).collect();
        entries.push(("linkage_distances".to_string(), json_f64_vec(&dists)));
    }
    JsonValue::Object(entries)
}

fn kelly_to_json(res: &KellyResult, fraction: f64) -> JsonValue {
    JsonValue::Object(vec![
        ("fraction".to_string(), JsonValue::Number(fraction)),
        ("weights".to_string(), json_f64_vec(&res.weights)),
        (
            "cash_weight".to_string(),
            JsonValue::Number(res.cash_weight),
        ),
        (
            "expected_log_growth".to_string(),
            JsonValue::Number(res.expected_log_growth),
        ),
        (
            "quadratic_log_growth".to_string(),
            JsonValue::Number(res.quadratic_log_growth),
        ),
        (
            "portfolio_mean".to_string(),
            JsonValue::Number(res.portfolio_mean),
        ),
        (
            "portfolio_volatility".to_string(),
            JsonValue::Number(res.portfolio_volatility),
        ),
        (
            "sharpe_ratio".to_string(),
            JsonValue::Number(res.sharpe_ratio),
        ),
        (
            "kkt_residual".to_string(),
            JsonValue::Number(res.kkt_residual),
        ),
        (
            "active_lower_count".to_string(),
            JsonValue::Number(res.active_lower_count as f64),
        ),
        (
            "active_upper_count".to_string(),
            JsonValue::Number(res.active_upper_count as f64),
        ),
        (
            "iterations".to_string(),
            JsonValue::Number(res.iterations as f64),
        ),
        ("converged".to_string(), JsonValue::Bool(res.converged)),
    ])
}

fn metrics_to_json(m: &PerformanceMetrics, n_folds: usize) -> JsonValue {
    let bootstrap_json = match m.bootstrap {
        Some(bs) => JsonValue::Object(vec![
            (
                "n_replicates".to_string(),
                JsonValue::Number(bs.n_replicates as f64),
            ),
            (
                "avg_block_len".to_string(),
                JsonValue::Number(bs.avg_block_len),
            ),
            (
                "confidence_level".to_string(),
                JsonValue::Number(bs.sharpe_ann_ci.confidence_level),
            ),
            (
                "sharpe_ann_ci".to_string(),
                JsonValue::Array(vec![
                    JsonValue::Number(bs.sharpe_ann_ci.lower),
                    JsonValue::Number(bs.sharpe_ann_ci.median),
                    JsonValue::Number(bs.sharpe_ann_ci.upper),
                ]),
            ),
            (
                "cagr_ci".to_string(),
                JsonValue::Array(vec![
                    JsonValue::Number(bs.cagr_ci.lower),
                    JsonValue::Number(bs.cagr_ci.median),
                    JsonValue::Number(bs.cagr_ci.upper),
                ]),
            ),
            (
                "max_drawdown_ci".to_string(),
                JsonValue::Array(vec![
                    JsonValue::Number(bs.max_drawdown_ci.lower),
                    JsonValue::Number(bs.max_drawdown_ci.median),
                    JsonValue::Number(bs.max_drawdown_ci.upper),
                ]),
            ),
        ]),
        None => JsonValue::Null,
    };

    JsonValue::Object(vec![
        ("n_folds".to_string(), JsonValue::Number(n_folds as f64)),
        (
            "n_oos_periods".to_string(),
            JsonValue::Number(m.n_oos_periods as f64),
        ),
        (
            "cumulative_return".to_string(),
            JsonValue::Number(m.cumulative_return),
        ),
        ("cagr".to_string(), JsonValue::Number(m.cagr)),
        (
            "annualized_mean".to_string(),
            JsonValue::Number(m.annualized_mean),
        ),
        (
            "annualized_volatility".to_string(),
            JsonValue::Number(m.annualized_volatility),
        ),
        (
            "sharpe_ratio".to_string(),
            JsonValue::Number(m.sharpe_ratio),
        ),
        (
            "annualized_sharpe".to_string(),
            JsonValue::Number(m.annualized_sharpe),
        ),
        (
            "annualized_sortino".to_string(),
            JsonValue::Number(m.annualized_sortino),
        ),
        (
            "max_drawdown".to_string(),
            JsonValue::Number(m.max_drawdown),
        ),
        (
            "max_drawdown_duration".to_string(),
            JsonValue::Number(m.max_drawdown_duration as f64),
        ),
        (
            "calmar_ratio".to_string(),
            JsonValue::Number(m.calmar_ratio),
        ),
        ("ulcer_index".to_string(), JsonValue::Number(m.ulcer_index)),
        ("var".to_string(), JsonValue::Number(m.var)),
        ("cvar".to_string(), JsonValue::Number(m.cvar)),
        ("skewness".to_string(), JsonValue::Number(m.skewness)),
        ("kurtosis".to_string(), JsonValue::Number(m.kurtosis)),
        (
            "probabilistic_sharpe_ratio".to_string(),
            JsonValue::Number(m.probabilistic_sharpe_ratio),
        ),
        (
            "deflated_sharpe_ratio".to_string(),
            JsonValue::Number(m.deflated_sharpe_ratio),
        ),
        (
            "average_one_way_turnover".to_string(),
            JsonValue::Number(m.average_one_way_turnover),
        ),
        (
            "total_transaction_cost".to_string(),
            JsonValue::Number(m.total_transaction_cost),
        ),
        ("bootstrap".to_string(), bootstrap_json),
    ])
}

fn emit_json(value: &JsonValue, output: Option<&Path>) -> Result<()> {
    if let Some(path) = output {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        value.write_file(path)?;
    }
    println!("{}", value.to_pretty_string(2)?);
    Ok(())
}

struct PipelineSummary {
    cov_lw: CovarianceEstimate,
    erc: ErcResult,
    hrp_single: HrpResult,
    hrp_ward: HrpResult,
    kelly_quad: KellyResult,
    kelly_emp: KellyResult,
    walk_forward: Option<BacktestResult>,
    cov_ms: f64,
    erc_ms: f64,
    hrp_single_ms: f64,
    hrp_ward_ms: f64,
    kelly_quad_ms: f64,
    kelly_emp_ms: f64,
    walk_forward_ms: f64,
}

fn default_walk_forward_config(
    panel: &ReturnPanel,
    threads: usize,
    periods_per_year: f64,
    rf_default: f64,
    args: Option<&ParsedArgs>,
) -> Result<Option<WalkForwardConfig>> {
    let t = panel.n_periods();
    let n = panel.n_assets();
    let purge = match args {
        Some(a) => a
            .opt_usize("purge")?
            .unwrap_or(if t >= 120 { 5 } else { 1 }),
        None => {
            if t >= 120 {
                5
            } else {
                1
            }
        }
    };
    let embargo = match args {
        Some(a) => a.opt_usize("embargo")?.unwrap_or(purge),
        None => purge,
    };
    let default_train = if t >= 300 {
        252
    } else {
        (t / 2).max(n.min(t / 2)).max(20)
    };
    let train_window = match args {
        Some(a) => a.opt_usize("train-window")?.unwrap_or(default_train),
        None => default_train,
    };
    let default_step = if t >= 300 { 21 } else { (t / 12).max(1) };
    let rebalance_step = match args {
        Some(a) => a.opt_usize("rebalance-step")?.unwrap_or(default_step),
        None => default_step,
    };
    let cost_bps = match args {
        Some(a) => a.opt_f64("cost-bps")?.unwrap_or(5.0),
        None => 5.0,
    };
    let bootstrap_reps = match args {
        Some(a) => a.opt_usize("bootstrap")?,
        None => None,
    };

    if t <= train_window + purge + 2 || train_window < 2 {
        return Ok(None);
    }

    Ok(Some(WalkForwardConfig {
        train_window,
        rebalance_step,
        purge_window: purge,
        embargo_window: embargo,
        window_mode: WindowMode::Rolling,
        covariance_estimator: CovarianceEstimator::LedoitWolf {
            target: ShrinkageTarget::ConstantCorrelation,
            ddof: DofConvention::Unbiased,
        },
        strategy: AllocationStrategy::Erc(RiskBudgetConfig::default()),
        cost_model: TransactionCostModel {
            proportional_bps: cost_bps,
            quadratic_impact: 0.0,
            charge_initial_allocation: false,
        },
        periods_per_year,
        default_risk_free_rate: rf_default,
        var_confidence: 0.95,
        n_strategy_trials: 1,
        trials_sharpe_variance: 0.0,
        bootstrap: bootstrap_reps.filter(|&b| b > 0).map(|b| BootstrapConfig {
            n_replicates: b,
            ..BootstrapConfig::default()
        }),
        n_threads: Some(threads),
    }))
}

fn run_core_pipeline(
    panel: &ReturnPanel,
    threads: usize,
    fraction: f64,
    rf_default: f64,
    periods_per_year: f64,
    args: Option<&ParsedArgs>,
) -> Result<PipelineSummary> {
    let n = panel.n_assets();
    let cov_est = CovarianceEstimator::LedoitWolf {
        target: ShrinkageTarget::ConstantCorrelation,
        ddof: DofConvention::Unbiased,
    };

    let t0 = Instant::now();
    let cov_lw = estimate_covariance_parallel(&panel.returns, &cov_est, Some(threads))?;
    let cov_ms = elapsed_ms(t0);

    let t1 = Instant::now();
    let erc = solve_erc(&cov_lw.covariance, &RiskBudgetConfig::default())?;
    let erc_ms = elapsed_ms(t1);

    let t2 = Instant::now();
    let hrp_single = solve_hrp_parallel(&cov_lw.covariance, &HrpConfig::default(), Some(threads))?;
    let hrp_single_ms = elapsed_ms(t2);

    let t3 = Instant::now();
    let hrp_ward = solve_hrp_parallel(
        &cov_lw.covariance,
        &HrpConfig {
            linkage: LinkageMethod::Ward,
            ..HrpConfig::default()
        },
        Some(threads),
    )?;
    let hrp_ward_ms = elapsed_ms(t3);

    let simplex = KellyConstraints::long_only_simplex(n);
    let mean_rf = match &panel.risk_free {
        Some(rf) => rf.iter().sum::<f64>() / (rf.len() as f64),
        None => rf_default,
    };

    let t4 = Instant::now();
    let kelly_quad = solve_kelly_quadratic(
        &cov_lw.mean,
        &cov_lw.covariance,
        &simplex,
        &KellyConfig {
            fraction,
            risk_free_rate: mean_rf,
            ..KellyConfig::default()
        },
    )?;
    let kelly_quad_ms = elapsed_ms(t4);

    let t5 = Instant::now();
    let kelly_emp = solve_kelly_empirical_parallel(
        &panel.returns,
        panel.risk_free.as_deref(),
        &simplex,
        &KellyConfig {
            fraction,
            objective: KellyObjective::ExactEmpiricalLogGrowth,
            scaling: FractionalScaling::Crra,
            risk_free_rate: rf_default,
            ..KellyConfig::default()
        },
        Some(threads),
    )?;
    let kelly_emp_ms = elapsed_ms(t5);

    let t6 = Instant::now();
    let wf_cfg = default_walk_forward_config(panel, threads, periods_per_year, rf_default, args)?;
    let walk_forward = match wf_cfg {
        Some(cfg) => Some(run_walk_forward(panel, &cfg)?),
        None => None,
    };
    let walk_forward_ms = elapsed_ms(t6);

    Ok(PipelineSummary {
        cov_lw,
        erc,
        hrp_single,
        hrp_ward,
        kelly_quad,
        kelly_emp,
        walk_forward,
        cov_ms,
        erc_ms,
        hrp_single_ms,
        hrp_ward_ms,
        kelly_quad_ms,
        kelly_emp_ms,
        walk_forward_ms,
    })
}

fn cmd_estimate(args: &ParsedArgs) -> Result<()> {
    let total_start = Instant::now();
    let threads = args.resolve_threads()?;
    let fraction = args.opt_f64("fraction")?.unwrap_or(0.5);
    let rf_default = args.opt_f64("rf")?.unwrap_or(0.0);
    let periods_per_year = args.opt_f64("periods-per-year")?.unwrap_or(252.0);

    let load_start = Instant::now();
    let (input_path, panel) = load_panel(args)?;
    let load_ms = elapsed_ms(load_start);

    let comp_start = Instant::now();
    let summary = run_core_pipeline(
        &panel,
        threads,
        fraction,
        rf_default,
        periods_per_year,
        Some(args),
    )?;
    let compute_ms = elapsed_ms(comp_start);
    let total_ms = elapsed_ms(total_start);

    let wf_json = match &summary.walk_forward {
        Some(bt) => metrics_to_json(&bt.metrics, bt.folds.len()),
        None => JsonValue::Null,
    };

    let doc = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("estimate".to_string()),
        ),
        (
            "version".to_string(),
            JsonValue::String(VERSION.to_string()),
        ),
        (
            "input".to_string(),
            JsonValue::String(input_path.display().to_string()),
        ),
        (
            "n_periods".to_string(),
            JsonValue::Number(panel.n_periods() as f64),
        ),
        (
            "n_assets".to_string(),
            JsonValue::Number(panel.n_assets() as f64),
        ),
        ("assets".to_string(), json_str_vec(&panel.assets)),
        ("threads".to_string(), JsonValue::Number(threads as f64)),
        ("elapsed_ms".to_string(), JsonValue::Number(total_ms)),
        ("load_ms".to_string(), JsonValue::Number(load_ms)),
        ("compute_ms".to_string(), JsonValue::Number(compute_ms)),
        (
            "stage_ms".to_string(),
            JsonValue::Object(vec![
                ("covariance".to_string(), JsonValue::Number(summary.cov_ms)),
                ("erc".to_string(), JsonValue::Number(summary.erc_ms)),
                (
                    "hrp_single".to_string(),
                    JsonValue::Number(summary.hrp_single_ms),
                ),
                (
                    "hrp_ward".to_string(),
                    JsonValue::Number(summary.hrp_ward_ms),
                ),
                (
                    "kelly_quadratic".to_string(),
                    JsonValue::Number(summary.kelly_quad_ms),
                ),
                (
                    "kelly_empirical".to_string(),
                    JsonValue::Number(summary.kelly_emp_ms),
                ),
                (
                    "walk_forward".to_string(),
                    JsonValue::Number(summary.walk_forward_ms),
                ),
            ]),
        ),
        (
            "covariance".to_string(),
            cov_to_json(&summary.cov_lw, "ledoit_wolf_constant_correlation")?,
        ),
        ("erc".to_string(), erc_to_json(&summary.erc)),
        (
            "hrp_single".to_string(),
            hrp_to_json(&summary.hrp_single, false),
        ),
        (
            "hrp_ward".to_string(),
            hrp_to_json(&summary.hrp_ward, false),
        ),
        (
            "kelly_quadratic".to_string(),
            kelly_to_json(&summary.kelly_quad, fraction),
        ),
        (
            "kelly_empirical".to_string(),
            kelly_to_json(&summary.kelly_emp, fraction),
        ),
        ("walk_forward".to_string(), wf_json),
    ]);

    emit_json(&doc, args.opt_path("output").as_deref())
}

fn cmd_parity(args: &ParsedArgs) -> Result<()> {
    let total_start = Instant::now();
    let threads = args.resolve_threads()?;
    let rf_default = args.opt_f64("rf")?.unwrap_or(0.0);
    let periods_per_year = args.opt_f64("periods-per-year")?.unwrap_or(252.0);
    let (input_path, panel) = load_panel(args)?;
    let n = panel.n_assets();
    let t = panel.n_periods();

    // 1. Covariance estimators
    let sample1 = estimate_covariance_parallel(
        &panel.returns,
        &CovarianceEstimator::Sample {
            ddof: DofConvention::Unbiased,
        },
        Some(threads),
    )?;
    let sample0 = estimate_covariance_parallel(
        &panel.returns,
        &CovarianceEstimator::Sample {
            ddof: DofConvention::Mle,
        },
        Some(threads),
    )?;
    let lw_id = estimate_covariance_parallel(
        &panel.returns,
        &CovarianceEstimator::LedoitWolf {
            target: ShrinkageTarget::ScaledIdentity,
            ddof: DofConvention::Mle,
        },
        Some(threads),
    )?;
    let lw_cc = estimate_covariance_parallel(
        &panel.returns,
        &CovarianceEstimator::LedoitWolf {
            target: ShrinkageTarget::ConstantCorrelation,
            ddof: DofConvention::Unbiased,
        },
        Some(threads),
    )?;
    let oas = estimate_covariance_parallel(
        &panel.returns,
        &CovarianceEstimator::LedoitWolf {
            target: ShrinkageTarget::OracleApproximating,
            ddof: DofConvention::Mle,
        },
        Some(threads),
    )?;

    // Use unbiased sample covariance for ERC/HRP/Kelly parity when strictly PD; else fall back to LW-CC
    let sample_is_pd = Cholesky::factor(&sample1.covariance).is_ok();
    let (ref_cov_label, ref_est) = if sample_is_pd {
        ("sample_ddof1", &sample1)
    } else {
        ("ledoit_wolf_constant_correlation", &lw_cc)
    };

    // 2. ERC: CCD, Damped Newton, Hybrid (on ref_est) + Hybrid on LW-CC
    let eq_budgets = vec![1.0 / (n as f64); n];
    let erc_cfg = RiskBudgetConfig {
        rc_tol: 1e-12,
        grad_tol: 1e-12,
        max_iter: 5_000,
        ..RiskBudgetConfig::default()
    };
    let erc_ccd = solve_erc_ccd(&ref_est.covariance, &eq_budgets, &erc_cfg)?;
    let erc_newton = solve_erc_newton(&ref_est.covariance, &eq_budgets, &erc_cfg)?;
    let erc_hybrid = solve_erc(&ref_est.covariance, &erc_cfg)?;
    let erc_lw_cc = solve_erc(&lw_cc.covariance, &erc_cfg)?;

    let max_ccd_vs_newton = erc_ccd
        .weights
        .iter()
        .zip(erc_newton.weights.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    // 3. HRP: Single & Ward under both Euclidean (Eq. 2) and Angular (Eq. 1) correlation metrics
    let hrp_single_euc = solve_hrp_parallel(
        &ref_est.covariance,
        &HrpConfig {
            linkage: LinkageMethod::Single,
            distance_metric: DistanceMetric::CorrelationEuclidean,
            cluster_variance: ClusterVarianceMode::InverseVariance,
            symmetry_tol: 1e-10,
        },
        Some(threads),
    )?;
    let hrp_ward_euc = solve_hrp_parallel(
        &ref_est.covariance,
        &HrpConfig {
            linkage: LinkageMethod::Ward,
            distance_metric: DistanceMetric::CorrelationEuclidean,
            cluster_variance: ClusterVarianceMode::InverseVariance,
            symmetry_tol: 1e-10,
        },
        Some(threads),
    )?;
    let hrp_single_ang = solve_hrp_parallel(
        &ref_est.covariance,
        &HrpConfig {
            linkage: LinkageMethod::Single,
            distance_metric: DistanceMetric::CorrelationAngular,
            cluster_variance: ClusterVarianceMode::InverseVariance,
            symmetry_tol: 1e-10,
        },
        Some(threads),
    )?;
    let hrp_ward_ang = solve_hrp_parallel(
        &ref_est.covariance,
        &HrpConfig {
            linkage: LinkageMethod::Ward,
            distance_metric: DistanceMetric::CorrelationAngular,
            cluster_variance: ClusterVarianceMode::InverseVariance,
            symmetry_tol: 1e-10,
        },
        Some(threads),
    )?;

    // 4. Multi-asset Fractional Kelly: Quadratic (full simplex, half simplex, half capped, unconstrained) & Exact Empirical
    let simplex = KellyConstraints::long_only_simplex(n);
    let cap_hi = (3.0 / (n as f64)).clamp(0.10, 0.50);
    let capped = KellyConstraints::long_only_capped(n, cap_hi, 1.0);
    let wide_box = KellyConstraints::box_only(vec![-100.0; n], vec![100.0; n]);
    let mean_rf = match &panel.risk_free {
        Some(rf) => rf.iter().sum::<f64>() / (rf.len() as f64),
        None => rf_default,
    };

    let kelly_q_full = solve_kelly_quadratic(
        &ref_est.mean,
        &ref_est.covariance,
        &simplex,
        &KellyConfig {
            fraction: 1.0,
            risk_free_rate: mean_rf,
            kkt_tol: 1e-14,
            ..KellyConfig::default()
        },
    )?;
    let kelly_q_half = solve_kelly_quadratic(
        &ref_est.mean,
        &ref_est.covariance,
        &simplex,
        &KellyConfig {
            fraction: 0.5,
            risk_free_rate: mean_rf,
            kkt_tol: 1e-14,
            ..KellyConfig::default()
        },
    )?;
    let kelly_q_capped = solve_kelly_quadratic(
        &ref_est.mean,
        &ref_est.covariance,
        &capped,
        &KellyConfig {
            fraction: 0.5,
            risk_free_rate: mean_rf,
            kkt_tol: 1e-14,
            ..KellyConfig::default()
        },
    )?;
    let kelly_q_unconstrained = solve_kelly_quadratic(
        &ref_est.mean,
        &ref_est.covariance,
        &wide_box,
        &KellyConfig {
            fraction: 0.5,
            risk_free_rate: mean_rf,
            kkt_tol: 1e-14,
            ..KellyConfig::default()
        },
    )?;

    let kelly_emp_full = solve_kelly_empirical_parallel(
        &panel.returns,
        panel.risk_free.as_deref(),
        &simplex,
        &KellyConfig {
            fraction: 1.0,
            objective: KellyObjective::ExactEmpiricalLogGrowth,
            scaling: FractionalScaling::Crra,
            risk_free_rate: rf_default,
            kkt_tol: 1e-14,
            ..KellyConfig::default()
        },
        Some(threads),
    )?;
    let kelly_emp_half = solve_kelly_empirical_parallel(
        &panel.returns,
        panel.risk_free.as_deref(),
        &simplex,
        &KellyConfig {
            fraction: 0.5,
            objective: KellyObjective::ExactEmpiricalLogGrowth,
            scaling: FractionalScaling::Crra,
            risk_free_rate: rf_default,
            kkt_tol: 1e-14,
            ..KellyConfig::default()
        },
        Some(threads),
    )?;

    // 5. Deterministic purged walk-forward backtest parity record
    let wf_json = if t >= 30 {
        let train_w = (t / 2).clamp(20, 126);
        let purge = if t >= 80 { 5 } else { 1 };
        let step = if t >= 80 { 21 } else { 5 };
        if t > train_w + purge + 2 {
            let wf_cfg = WalkForwardConfig {
                train_window: train_w,
                rebalance_step: step,
                purge_window: purge,
                embargo_window: purge,
                window_mode: WindowMode::Rolling,
                covariance_estimator: CovarianceEstimator::LedoitWolf {
                    target: ShrinkageTarget::ConstantCorrelation,
                    ddof: DofConvention::Unbiased,
                },
                strategy: AllocationStrategy::Erc(RiskBudgetConfig::default()),
                cost_model: TransactionCostModel {
                    proportional_bps: 5.0,
                    quadratic_impact: 0.0,
                    charge_initial_allocation: false,
                },
                periods_per_year,
                default_risk_free_rate: rf_default,
                var_confidence: 0.95,
                n_strategy_trials: 1,
                trials_sharpe_variance: 0.0,
                bootstrap: None,
                n_threads: Some(threads),
            };
            let bt = run_walk_forward(&panel, &wf_cfg)?;
            let first_w = bt
                .folds
                .first()
                .map(|f| json_f64_vec(&f.target_weights))
                .unwrap_or(JsonValue::Null);
            let last_w = bt
                .folds
                .last()
                .map(|f| json_f64_vec(&f.target_weights))
                .unwrap_or(JsonValue::Null);
            JsonValue::Object(vec![
                (
                    "train_window".to_string(),
                    JsonValue::Number(train_w as f64),
                ),
                ("rebalance_step".to_string(), JsonValue::Number(step as f64)),
                ("purge_window".to_string(), JsonValue::Number(purge as f64)),
                (
                    "metrics".to_string(),
                    metrics_to_json(&bt.metrics, bt.folds.len()),
                ),
                ("first_fold_weights".to_string(), first_w),
                ("last_fold_weights".to_string(), last_w),
            ])
        } else {
            JsonValue::Null
        }
    } else {
        JsonValue::Null
    };

    let elapsed = elapsed_ms(total_start);
    let doc = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("parity".to_string()),
        ),
        (
            "version".to_string(),
            JsonValue::String(VERSION.to_string()),
        ),
        (
            "input".to_string(),
            JsonValue::String(input_path.display().to_string()),
        ),
        ("n_periods".to_string(), JsonValue::Number(t as f64)),
        ("n_assets".to_string(), JsonValue::Number(n as f64)),
        ("assets".to_string(), json_str_vec(&panel.assets)),
        (
            "reference_covariance_source".to_string(),
            JsonValue::String(ref_cov_label.to_string()),
        ),
        ("elapsed_ms".to_string(), JsonValue::Number(elapsed)),
        (
            "covariance".to_string(),
            JsonValue::Object(vec![
                (
                    "sample_ddof1".to_string(),
                    cov_to_json(&sample1, "sample_ddof1")?,
                ),
                (
                    "sample_ddof0".to_string(),
                    cov_to_json(&sample0, "sample_ddof0")?,
                ),
                (
                    "ledoit_wolf_identity".to_string(),
                    cov_to_json(&lw_id, "ledoit_wolf_identity")?,
                ),
                (
                    "ledoit_wolf_constant_correlation".to_string(),
                    cov_to_json(&lw_cc, "ledoit_wolf_constant_correlation")?,
                ),
                ("oas".to_string(), cov_to_json(&oas, "oas")?),
            ]),
        ),
        (
            "erc".to_string(),
            JsonValue::Object(vec![
                ("ccd".to_string(), erc_to_json(&erc_ccd)),
                ("newton".to_string(), erc_to_json(&erc_newton)),
                ("hybrid".to_string(), erc_to_json(&erc_hybrid)),
                ("lw_cc_hybrid".to_string(), erc_to_json(&erc_lw_cc)),
                (
                    "max_abs_diff_ccd_vs_newton".to_string(),
                    JsonValue::Number(max_ccd_vs_newton),
                ),
            ]),
        ),
        (
            "hrp".to_string(),
            JsonValue::Object(vec![
                (
                    "single_euclidean".to_string(),
                    hrp_to_json(&hrp_single_euc, true),
                ),
                (
                    "ward_euclidean".to_string(),
                    hrp_to_json(&hrp_ward_euc, true),
                ),
                (
                    "single_angular".to_string(),
                    hrp_to_json(&hrp_single_ang, true),
                ),
                ("ward_angular".to_string(), hrp_to_json(&hrp_ward_ang, true)),
            ]),
        ),
        (
            "kelly".to_string(),
            JsonValue::Object(vec![
                (
                    "quadratic_full_simplex".to_string(),
                    kelly_to_json(&kelly_q_full, 1.0),
                ),
                (
                    "quadratic_half_simplex".to_string(),
                    kelly_to_json(&kelly_q_half, 0.5),
                ),
                (
                    "quadratic_half_capped".to_string(),
                    JsonValue::Object(vec![
                        ("upper_cap".to_string(), JsonValue::Number(cap_hi)),
                        ("result".to_string(), kelly_to_json(&kelly_q_capped, 0.5)),
                    ]),
                ),
                (
                    "quadratic_unconstrained_half".to_string(),
                    kelly_to_json(&kelly_q_unconstrained, 0.5),
                ),
                (
                    "empirical_full_simplex".to_string(),
                    kelly_to_json(&kelly_emp_full, 1.0),
                ),
                (
                    "empirical_half_crra".to_string(),
                    kelly_to_json(&kelly_emp_half, 0.5),
                ),
            ]),
        ),
        ("walk_forward_erc".to_string(), wf_json),
    ]);

    emit_json(&doc, args.opt_path("output").as_deref())
}

fn cmd_bench(args: &ParsedArgs) -> Result<()> {
    let input_path = args.require_path("input")?;
    let runs = args.opt_usize("runs")?.unwrap_or(3);
    if runs == 0 {
        return Err(KellyError::InvalidParameter {
            name: "runs",
            message: "--runs must be >= 1".to_string(),
        });
    }
    let threads = args.resolve_threads()?;
    let fraction = args.opt_f64("fraction")?.unwrap_or(0.5);
    let rf_default = args.opt_f64("rf")?.unwrap_or(0.0);
    let periods_per_year = args.opt_f64("periods-per-year")?.unwrap_or(252.0);
    let policy = args.missing_policy()?;
    let date_col = args.get_str("date-col");
    let rf_col = args.get_str("rf-col");

    // 1. Cold end-to-end run (disk load + full compute pipeline)
    let cold_start = Instant::now();
    let cold_load_start = Instant::now();
    let panel = ReturnPanel::from_wide_csv_auto(&input_path, date_col, rf_col, policy)?;
    let cold_load_ms = elapsed_ms(cold_load_start);
    let cold_comp_start = Instant::now();
    let cold_summary = run_core_pipeline(
        &panel,
        threads,
        fraction,
        rf_default,
        periods_per_year,
        Some(args),
    )?;
    let cold_compute_ms = elapsed_ms(cold_comp_start);
    let cold_end_to_end_ms = elapsed_ms(cold_start);

    // 2. Warm end-to-end runs + compute-only per-stage timings
    let mut warm_e2e_ms = Vec::with_capacity(runs);
    let mut warm_load_ms = Vec::with_capacity(runs);
    let mut warm_compute_ms = Vec::with_capacity(runs);
    let mut stage_cov = Vec::with_capacity(runs);
    let mut stage_erc = Vec::with_capacity(runs);
    let mut stage_hrp_s = Vec::with_capacity(runs);
    let mut stage_hrp_w = Vec::with_capacity(runs);
    let mut stage_kq = Vec::with_capacity(runs);
    let mut stage_ke = Vec::with_capacity(runs);
    let mut stage_wf = Vec::with_capacity(runs);

    let mut last_summary = cold_summary;
    for _ in 0..runs {
        let e2e_t0 = Instant::now();
        let l_t0 = Instant::now();
        let warm_panel = ReturnPanel::from_wide_csv_auto(&input_path, date_col, rf_col, policy)?;
        let l_ms = elapsed_ms(l_t0);

        let c_t0 = Instant::now();
        let s = run_core_pipeline(
            &warm_panel,
            threads,
            fraction,
            rf_default,
            periods_per_year,
            Some(args),
        )?;
        let c_ms = elapsed_ms(c_t0);
        let e2e_ms = elapsed_ms(e2e_t0);

        warm_load_ms.push(l_ms);
        warm_compute_ms.push(c_ms);
        warm_e2e_ms.push(e2e_ms);
        stage_cov.push(s.cov_ms);
        stage_erc.push(s.erc_ms);
        stage_hrp_s.push(s.hrp_single_ms);
        stage_hrp_w.push(s.hrp_ward_ms);
        stage_kq.push(s.kelly_quad_ms);
        stage_ke.push(s.kelly_emp_ms);
        stage_wf.push(s.walk_forward_ms);
        last_summary = s;
    }

    let median_e2e_ms = median_f64(&warm_e2e_ms);
    let median_load_ms = median_f64(&warm_load_ms);
    let median_compute_ms = median_f64(&warm_compute_ms);

    // 3. Thread scaling comparison (1 thread vs N threads) on the same warm pipeline
    let (threads_1_ms, threads_1_compute_ms) = if threads <= 1 {
        (median_e2e_ms, median_compute_ms)
    } else {
        let mut t1_e2e = Vec::with_capacity(runs);
        let mut t1_comp = Vec::with_capacity(runs);
        for _ in 0..runs {
            let e_t0 = Instant::now();
            let l_t0 = Instant::now();
            let warm_panel =
                ReturnPanel::from_wide_csv_auto(&input_path, date_col, rf_col, policy)?;
            let _l_ms = elapsed_ms(l_t0);
            let c_t0 = Instant::now();
            let _ = run_core_pipeline(
                &warm_panel,
                1,
                fraction,
                rf_default,
                periods_per_year,
                Some(args),
            )?;
            let c_ms = elapsed_ms(c_t0);
            let e_ms = elapsed_ms(e_t0);
            t1_comp.push(c_ms);
            t1_e2e.push(e_ms);
        }
        (median_f64(&t1_e2e), median_f64(&t1_comp))
    };
    let scaling_speedup_e2e = if median_e2e_ms > 0.0 {
        threads_1_ms / median_e2e_ms
    } else {
        0.0
    };
    let scaling_speedup_compute = if median_compute_ms > 0.0 {
        threads_1_compute_ms / median_compute_ms
    } else {
        0.0
    };

    let wf_sharpe = last_summary
        .walk_forward
        .as_ref()
        .map(|bt| bt.metrics.annualized_sharpe);
    let wf_mdd = last_summary
        .walk_forward
        .as_ref()
        .map(|bt| bt.metrics.max_drawdown);
    let wf_folds = last_summary
        .walk_forward
        .as_ref()
        .map_or(0, |bt| bt.folds.len());

    let doc = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("bench".to_string()),
        ),
        (
            "version".to_string(),
            JsonValue::String(VERSION.to_string()),
        ),
        (
            "input".to_string(),
            JsonValue::String(input_path.display().to_string()),
        ),
        (
            "n_periods".to_string(),
            JsonValue::Number(panel.n_periods() as f64),
        ),
        (
            "n_assets".to_string(),
            JsonValue::Number(panel.n_assets() as f64),
        ),
        ("runs".to_string(), JsonValue::Number(runs as f64)),
        ("threads".to_string(), JsonValue::Number(threads as f64)),
        (
            "scale_ms_median".to_string(),
            JsonValue::Number(median_e2e_ms),
        ),
        (
            "scale_compute_ms_median".to_string(),
            JsonValue::Number(median_compute_ms),
        ),
        (
            "threads_scaling".to_string(),
            JsonValue::Object(vec![
                ("threads_1_ms".to_string(), JsonValue::Number(threads_1_ms)),
                (
                    "threads_1_compute_ms".to_string(),
                    JsonValue::Number(threads_1_compute_ms),
                ),
                ("threads_n".to_string(), JsonValue::Number(threads as f64)),
                ("threads_n_ms".to_string(), JsonValue::Number(median_e2e_ms)),
                (
                    "threads_n_compute_ms".to_string(),
                    JsonValue::Number(median_compute_ms),
                ),
                (
                    "speedup_e2e".to_string(),
                    JsonValue::Number(scaling_speedup_e2e),
                ),
                (
                    "speedup_compute".to_string(),
                    JsonValue::Number(scaling_speedup_compute),
                ),
            ]),
        ),
        (
            "cold_end_to_end_ms".to_string(),
            JsonValue::Number(cold_end_to_end_ms),
        ),
        ("cold_load_ms".to_string(), JsonValue::Number(cold_load_ms)),
        (
            "cold_compute_ms".to_string(),
            JsonValue::Number(cold_compute_ms),
        ),
        (
            "median_end_to_end_ms".to_string(),
            JsonValue::Number(median_e2e_ms),
        ),
        (
            "min_end_to_end_ms".to_string(),
            JsonValue::Number(min_f64(&warm_e2e_ms)),
        ),
        (
            "max_end_to_end_ms".to_string(),
            JsonValue::Number(max_f64(&warm_e2e_ms)),
        ),
        (
            "median_load_ms".to_string(),
            JsonValue::Number(median_load_ms),
        ),
        (
            "median_compute_ms".to_string(),
            JsonValue::Number(median_compute_ms),
        ),
        (
            "warm_end_to_end_runs_ms".to_string(),
            json_f64_vec(&warm_e2e_ms),
        ),
        (
            "warm_compute_runs_ms".to_string(),
            json_f64_vec(&warm_compute_ms),
        ),
        (
            "stage_median_ms".to_string(),
            JsonValue::Object(vec![
                (
                    "covariance".to_string(),
                    JsonValue::Number(median_f64(&stage_cov)),
                ),
                ("erc".to_string(), JsonValue::Number(median_f64(&stage_erc))),
                (
                    "hrp_single".to_string(),
                    JsonValue::Number(median_f64(&stage_hrp_s)),
                ),
                (
                    "hrp_ward".to_string(),
                    JsonValue::Number(median_f64(&stage_hrp_w)),
                ),
                (
                    "kelly_quadratic".to_string(),
                    JsonValue::Number(median_f64(&stage_kq)),
                ),
                (
                    "kelly_empirical".to_string(),
                    JsonValue::Number(median_f64(&stage_ke)),
                ),
                (
                    "walk_forward".to_string(),
                    JsonValue::Number(median_f64(&stage_wf)),
                ),
            ]),
        ),
        (
            "key_estimates".to_string(),
            JsonValue::Object(vec![
                (
                    "lw_shrinkage_intensity".to_string(),
                    json_opt_f64(last_summary.cov_lw.shrinkage_intensity),
                ),
                (
                    "erc_portfolio_volatility".to_string(),
                    JsonValue::Number(last_summary.erc.portfolio_volatility),
                ),
                (
                    "erc_max_rc_error".to_string(),
                    JsonValue::Number(last_summary.erc.max_rc_error),
                ),
                (
                    "erc_iterations".to_string(),
                    JsonValue::Number(last_summary.erc.iterations as f64),
                ),
                (
                    "hrp_single_volatility".to_string(),
                    JsonValue::Number(last_summary.hrp_single.portfolio_volatility),
                ),
                (
                    "hrp_ward_volatility".to_string(),
                    JsonValue::Number(last_summary.hrp_ward.portfolio_volatility),
                ),
                (
                    "kelly_quadratic_log_growth".to_string(),
                    JsonValue::Number(last_summary.kelly_quad.expected_log_growth),
                ),
                (
                    "kelly_quadratic_kkt_residual".to_string(),
                    JsonValue::Number(last_summary.kelly_quad.kkt_residual),
                ),
                (
                    "kelly_empirical_log_growth".to_string(),
                    JsonValue::Number(last_summary.kelly_emp.expected_log_growth),
                ),
                (
                    "kelly_empirical_kkt_residual".to_string(),
                    JsonValue::Number(last_summary.kelly_emp.kkt_residual),
                ),
                (
                    "walk_forward_folds".to_string(),
                    JsonValue::Number(wf_folds as f64),
                ),
                (
                    "walk_forward_annualized_sharpe".to_string(),
                    json_opt_f64(wf_sharpe),
                ),
                (
                    "walk_forward_max_drawdown".to_string(),
                    json_opt_f64(wf_mdd),
                ),
            ]),
        ),
    ]);

    emit_json(&doc, args.opt_path("output").as_deref())
}

fn cmd_demo(args: &ParsedArgs) -> Result<()> {
    let total_start = Instant::now();
    let threads = args.resolve_threads()?;
    let spec = FactorPanelSpec::default();
    let synth = generate_factor_return_panel(&spec)?;
    let dates: Vec<String> = (0..spec.n_periods)
        .map(|t| format!("D{:04}", t + 1))
        .collect();
    let assets: Vec<String> = (0..spec.n_assets)
        .map(|i| format!("S{}_A{:02}", i % spec.n_sectors + 1, i + 1))
        .collect();
    let panel = ReturnPanel::new(dates, assets, synth.returns, None)?;

    let summary = run_core_pipeline(&panel, threads, 0.5, 0.0, spec.periods_per_year, None)?;

    // Run purged walk-forward backtest with 500 stationary block bootstrap replicates
    let wf_start = Instant::now();
    let wf_cfg = WalkForwardConfig {
        train_window: 252,
        rebalance_step: 21,
        purge_window: 5,
        embargo_window: 5,
        window_mode: WindowMode::Rolling,
        covariance_estimator: CovarianceEstimator::LedoitWolf {
            target: ShrinkageTarget::ConstantCorrelation,
            ddof: DofConvention::Unbiased,
        },
        strategy: AllocationStrategy::Erc(RiskBudgetConfig::default()),
        cost_model: TransactionCostModel {
            proportional_bps: 5.0,
            quadratic_impact: 0.0,
            charge_initial_allocation: false,
        },
        periods_per_year: spec.periods_per_year,
        default_risk_free_rate: 0.0,
        var_confidence: 0.95,
        n_strategy_trials: 4,
        trials_sharpe_variance: 0.0025,
        bootstrap: Some(BootstrapConfig {
            n_replicates: 500,
            avg_block_len: None,
            confidence_level: 0.95,
            seed: 42,
        }),
        n_threads: Some(threads),
    };
    let bt = run_walk_forward(&panel, &wf_cfg)?;
    let wf_bs_ms = elapsed_ms(wf_start);
    let total_ms = elapsed_ms(total_start);

    let ann = spec.periods_per_year.sqrt();
    let delta = summary.cov_lw.shrinkage_intensity.unwrap_or(0.0);
    let top_erc = top_weight_summary(&panel.assets, &summary.erc.weights, 3);
    let top_hrp = top_weight_summary(&panel.assets, &summary.hrp_ward.weights, 3);
    let top_kelly = top_weight_summary(&panel.assets, &summary.kelly_emp.weights, 3);

    println!("kelly {VERSION} — Synthetic Multi-Sector Portfolio Optimization Demo");
    println!(
        "Panel: {} assets x {} trading days ({} sectors, seed {}, {} threads)",
        spec.n_assets, spec.n_periods, spec.n_sectors, spec.seed, threads
    );
    println!("--------------------------------------------------------------------------------");
    println!(
        "Covariance (Ledoit-Wolf CC): delta = {delta:.6}  ({:.2} ms)",
        summary.cov_ms
    );
    println!();
    println!(
        "{:<24} {:>10} {:>14} {:>10} {:>9}",
        "Allocator", "Ann. Vol", "Diagnostic", "Iters", "Time (ms)"
    );
    println!("--------------------------------------------------------------------------------");
    println!(
        "{:<24} {:>9.2}% {:>14.3e} {:>10} {:>9.2}",
        "ERC (Hybrid CCD+Newton)",
        summary.erc.portfolio_volatility * ann * 100.0,
        summary.erc.max_rc_error,
        summary.erc.iterations,
        summary.erc_ms
    );
    println!(
        "{:<24} {:>9.2}% {:>14} {:>10} {:>9.2}",
        "HRP (Single Linkage)",
        summary.hrp_single.portfolio_volatility * ann * 100.0,
        "seriated",
        "-",
        summary.hrp_single_ms
    );
    println!(
        "{:<24} {:>9.2}% {:>14} {:>10} {:>9.2}",
        "HRP (Ward Linkage)",
        summary.hrp_ward.portfolio_volatility * ann * 100.0,
        "seriated",
        "-",
        summary.hrp_ward_ms
    );
    println!(
        "{:<24} {:>9.2}% {:>14.3e} {:>10} {:>9.2}",
        "Half-Kelly (Quadratic)",
        summary.kelly_quad.portfolio_volatility * ann * 100.0,
        summary.kelly_quad.kkt_residual,
        summary.kelly_quad.iterations,
        summary.kelly_quad_ms
    );
    println!(
        "{:<24} {:>9.2}% {:>14.3e} {:>10} {:>9.2}",
        "Half-Kelly (Empirical)",
        summary.kelly_emp.portfolio_volatility * ann * 100.0,
        summary.kelly_emp.kkt_residual,
        summary.kelly_emp.iterations,
        summary.kelly_emp_ms
    );
    println!("--------------------------------------------------------------------------------");
    println!("Top 3 weights — ERC:        {top_erc}");
    println!("Top 3 weights — HRP (Ward): {top_hrp}");
    println!("Top 3 weights — Half-Kelly: {top_kelly}");
    println!(
        "Half-Kelly Empirical Expected Log-Growth: {:.6e}/day ({:.2}% ann.)",
        summary.kelly_emp.expected_log_growth,
        summary.kelly_emp.expected_log_growth * spec.periods_per_year * 100.0
    );
    println!();
    println!(
        "Purged Walk-Forward Backtest (ERC, W=252, H=21, purge=5, embargo=5, 5 bps, {} folds):",
        bt.folds.len()
    );
    println!(
        "  OOS Periods: {} | CAGR: {:+.2}% | Ann. Vol: {:.2}% | Ann. Sharpe: {:.3} | Max DD: {:.2}%",
        bt.metrics.n_oos_periods,
        bt.metrics.cagr * 100.0,
        bt.metrics.annualized_volatility * 100.0,
        bt.metrics.annualized_sharpe,
        bt.metrics.max_drawdown * 100.0
    );
    println!(
        "  PSR(0): {:.4} | DSR(K=4): {:.4} | 95% VaR: {:.3}% | CVaR: {:.3}% | Avg 1W Turnover: {:.2}%",
        bt.metrics.probabilistic_sharpe_ratio,
        bt.metrics.deflated_sharpe_ratio,
        bt.metrics.var * 100.0,
        bt.metrics.cvar * 100.0,
        bt.metrics.average_one_way_turnover * 100.0
    );
    if let Some(bs) = bt.metrics.bootstrap {
        println!(
            "  Stationary Bootstrap (B={}, L_bar={:.1}) 95% CIs:",
            bs.n_replicates, bs.avg_block_len
        );
        println!(
            "    Ann. Sharpe: [{:.3}, {:.3}] (median {:.3})",
            bs.sharpe_ann_ci.lower, bs.sharpe_ann_ci.upper, bs.sharpe_ann_ci.median
        );
        println!(
            "    CAGR:        [{:+.2}%, {:+.2}%] | Max DD: [{:.2}%, {:.2}%]",
            bs.cagr_ci.lower * 100.0,
            bs.cagr_ci.upper * 100.0,
            bs.max_drawdown_ci.lower * 100.0,
            bs.max_drawdown_ci.upper * 100.0
        );
    }
    println!(
        "  Walk-Forward + Bootstrap time: {:.2} ms | Total demo elapsed: {:.2} ms",
        wf_bs_ms, total_ms
    );

    if let Some(out_path) = args.opt_path("output") {
        let doc = JsonValue::Object(vec![
            ("command".to_string(), JsonValue::String("demo".to_string())),
            ("elapsed_ms".to_string(), JsonValue::Number(total_ms)),
            ("erc".to_string(), erc_to_json(&summary.erc)),
            (
                "hrp_single".to_string(),
                hrp_to_json(&summary.hrp_single, false),
            ),
            (
                "hrp_ward".to_string(),
                hrp_to_json(&summary.hrp_ward, false),
            ),
            (
                "kelly_quadratic".to_string(),
                kelly_to_json(&summary.kelly_quad, 0.5),
            ),
            (
                "kelly_empirical".to_string(),
                kelly_to_json(&summary.kelly_emp, 0.5),
            ),
            (
                "walk_forward".to_string(),
                metrics_to_json(&bt.metrics, bt.folds.len()),
            ),
        ]);
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        doc.write_file(&out_path)?;
    }

    Ok(())
}

fn top_weight_summary(assets: &[String], weights: &[f64], k: usize) -> String {
    let mut order: Vec<usize> = (0..weights.len()).collect();
    order.sort_by(|&a, &b| weights[b].total_cmp(&weights[a]));
    order
        .into_iter()
        .take(k)
        .map(|i| format!("{}={:.2}%", assets[i], weights[i] * 100.0))
        .collect::<Vec<_>>()
        .join(", ")
}

fn parse_cov_estimator(args: &ParsedArgs) -> Result<(&'static str, CovarianceEstimator)> {
    match args.get_str("estimator").unwrap_or("lw-cc") {
        "lw-cc" => Ok((
            "ledoit_wolf_constant_correlation",
            CovarianceEstimator::LedoitWolf {
                target: ShrinkageTarget::ConstantCorrelation,
                ddof: DofConvention::Unbiased,
            },
        )),
        "lw-id" => Ok((
            "ledoit_wolf_identity",
            CovarianceEstimator::LedoitWolf {
                target: ShrinkageTarget::ScaledIdentity,
                ddof: DofConvention::Mle,
            },
        )),
        "oas" => Ok((
            "oas",
            CovarianceEstimator::LedoitWolf {
                target: ShrinkageTarget::OracleApproximating,
                ddof: DofConvention::Mle,
            },
        )),
        "sample" => Ok((
            "sample_ddof1",
            CovarianceEstimator::Sample {
                ddof: DofConvention::Unbiased,
            },
        )),
        "ewma" => {
            let decay = args.opt_f64("decay")?.unwrap_or(0.94);
            Ok((
                "ewma",
                CovarianceEstimator::Ewma {
                    decay,
                    ddof: DofConvention::Unbiased,
                },
            ))
        }
        other => Err(KellyError::InvalidParameter {
            name: "estimator",
            message: format!(
                "unknown --estimator `{other}` (expected lw-cc, lw-id, oas, sample, ewma)"
            ),
        }),
    }
}

fn cmd_cov(args: &ParsedArgs) -> Result<()> {
    let start = Instant::now();
    let threads = args.resolve_threads()?;
    let (_, panel) = load_panel(args)?;
    let (label, estimator) = parse_cov_estimator(args)?;
    let est = estimate_covariance_parallel(&panel.returns, &estimator, Some(threads))?;
    let doc = JsonValue::Object(vec![
        ("command".to_string(), JsonValue::String("cov".to_string())),
        ("threads".to_string(), JsonValue::Number(threads as f64)),
        (
            "elapsed_ms".to_string(),
            JsonValue::Number(elapsed_ms(start)),
        ),
        ("assets".to_string(), json_str_vec(&panel.assets)),
        ("covariance".to_string(), cov_to_json(&est, label)?),
    ]);
    emit_json(&doc, args.opt_path("output").as_deref())
}

fn cmd_erc(args: &ParsedArgs) -> Result<()> {
    let start = Instant::now();
    let threads = args.resolve_threads()?;
    let (_, panel) = load_panel(args)?;
    let (label, estimator) = parse_cov_estimator(args)?;
    let est = estimate_covariance_parallel(&panel.returns, &estimator, Some(threads))?;
    let method = match args.get_str("method").unwrap_or("hybrid") {
        "hybrid" => ErcSolverMethod::Hybrid { ccd_warm_sweeps: 5 },
        "ccd" => ErcSolverMethod::CyclicalCoordinateDescent,
        "newton" => ErcSolverMethod::DampedNewton,
        other => {
            return Err(KellyError::InvalidParameter {
                name: "method",
                message: format!("unknown --method `{other}` (expected hybrid, ccd, newton)"),
            });
        }
    };
    let res = solve_erc(
        &est.covariance,
        &RiskBudgetConfig {
            method,
            ..RiskBudgetConfig::default()
        },
    )?;
    let doc = JsonValue::Object(vec![
        ("command".to_string(), JsonValue::String("erc".to_string())),
        (
            "covariance_estimator".to_string(),
            JsonValue::String(label.to_string()),
        ),
        (
            "elapsed_ms".to_string(),
            JsonValue::Number(elapsed_ms(start)),
        ),
        ("assets".to_string(), json_str_vec(&panel.assets)),
        ("erc".to_string(), erc_to_json(&res)),
    ]);
    emit_json(&doc, args.opt_path("output").as_deref())
}

fn cmd_hrp(args: &ParsedArgs) -> Result<()> {
    let start = Instant::now();
    let threads = args.resolve_threads()?;
    let (_, panel) = load_panel(args)?;
    let (label, estimator) = parse_cov_estimator(args)?;
    let est = estimate_covariance_parallel(&panel.returns, &estimator, Some(threads))?;
    let linkage = match args.get_str("linkage").unwrap_or("single") {
        "single" => LinkageMethod::Single,
        "complete" => LinkageMethod::Complete,
        "average" => LinkageMethod::Average,
        "ward" => LinkageMethod::Ward,
        other => {
            return Err(KellyError::InvalidParameter {
                name: "linkage",
                message: format!(
                    "unknown --linkage `{other}` (expected single, complete, average, ward)"
                ),
            });
        }
    };
    let metric = match args.get_str("metric").unwrap_or("euclidean") {
        "euclidean" => DistanceMetric::CorrelationEuclidean,
        "angular" => DistanceMetric::CorrelationAngular,
        other => {
            return Err(KellyError::InvalidParameter {
                name: "metric",
                message: format!("unknown --metric `{other}` (expected euclidean, angular)"),
            });
        }
    };
    let res = solve_hrp_parallel(
        &est.covariance,
        &HrpConfig {
            linkage,
            distance_metric: metric,
            ..HrpConfig::default()
        },
        Some(threads),
    )?;
    let doc = JsonValue::Object(vec![
        ("command".to_string(), JsonValue::String("hrp".to_string())),
        (
            "covariance_estimator".to_string(),
            JsonValue::String(label.to_string()),
        ),
        (
            "elapsed_ms".to_string(),
            JsonValue::Number(elapsed_ms(start)),
        ),
        ("assets".to_string(), json_str_vec(&panel.assets)),
        ("hrp".to_string(), hrp_to_json(&res, true)),
    ]);
    emit_json(&doc, args.opt_path("output").as_deref())
}

fn cmd_kelly(args: &ParsedArgs) -> Result<()> {
    let start = Instant::now();
    let threads = args.resolve_threads()?;
    let (_, panel) = load_panel(args)?;
    let fraction = args.opt_f64("fraction")?.unwrap_or(0.5);
    let rf_default = args.opt_f64("rf")?.unwrap_or(0.0);
    let max_weight = args.opt_f64("max-weight")?.unwrap_or(1.0);
    let n = panel.n_assets();
    let constraints = if max_weight < 1.0 {
        KellyConstraints::box_simplex(vec![0.0; n], vec![max_weight; n], 1.0)
    } else {
        KellyConstraints::long_only_simplex(n)
    };

    let objective_name = args.get_str("objective").unwrap_or("empirical");
    let res = match objective_name {
        "quad" | "quadratic" => {
            let (_, estimator) = parse_cov_estimator(args)?;
            let est = estimate_covariance_parallel(&panel.returns, &estimator, Some(threads))?;
            let mean_rf = match &panel.risk_free {
                Some(rf) => rf.iter().sum::<f64>() / (rf.len() as f64),
                None => rf_default,
            };
            solve_kelly_quadratic(
                &est.mean,
                &est.covariance,
                &constraints,
                &KellyConfig {
                    fraction,
                    risk_free_rate: mean_rf,
                    ..KellyConfig::default()
                },
            )?
        }
        "empirical" => solve_kelly_empirical_parallel(
            &panel.returns,
            panel.risk_free.as_deref(),
            &constraints,
            &KellyConfig {
                fraction,
                objective: KellyObjective::ExactEmpiricalLogGrowth,
                scaling: FractionalScaling::Crra,
                risk_free_rate: rf_default,
                ..KellyConfig::default()
            },
            Some(threads),
        )?,
        other => {
            return Err(KellyError::InvalidParameter {
                name: "objective",
                message: format!("unknown --objective `{other}` (expected quad or empirical)"),
            });
        }
    };

    let doc = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("kelly".to_string()),
        ),
        (
            "objective".to_string(),
            JsonValue::String(objective_name.to_string()),
        ),
        (
            "elapsed_ms".to_string(),
            JsonValue::Number(elapsed_ms(start)),
        ),
        ("assets".to_string(), json_str_vec(&panel.assets)),
        ("kelly".to_string(), kelly_to_json(&res, fraction)),
    ]);
    emit_json(&doc, args.opt_path("output").as_deref())
}

fn cmd_backtest(args: &ParsedArgs) -> Result<()> {
    let start = Instant::now();
    let threads = args.resolve_threads()?;
    let (_, panel) = load_panel(args)?;
    let rf_default = args.opt_f64("rf")?.unwrap_or(0.0);
    let periods_per_year = args.opt_f64("periods-per-year")?.unwrap_or(252.0);
    let (_, cov_est) = parse_cov_estimator(args)?;
    let fraction = args.opt_f64("fraction")?.unwrap_or(0.5);

    let mut cfg =
        default_walk_forward_config(&panel, threads, periods_per_year, rf_default, Some(args))?
            .ok_or_else(|| KellyError::InsufficientObservations {
                context: "cli::backtest",
                required: 24,
                actual: panel.n_periods(),
            })?;
    cfg.covariance_estimator = cov_est;

    let strat_name = args.get_str("strategy").unwrap_or("erc");
    cfg.strategy = match strat_name {
        "erc" => AllocationStrategy::Erc(RiskBudgetConfig::default()),
        "hrp" | "hrp-single" => AllocationStrategy::Hrp(HrpConfig::default()),
        "hrp-ward" => AllocationStrategy::Hrp(HrpConfig {
            linkage: LinkageMethod::Ward,
            ..HrpConfig::default()
        }),
        "kelly" | "kelly-quad" => AllocationStrategy::Kelly {
            config: KellyConfig {
                fraction,
                risk_free_rate: rf_default,
                ..KellyConfig::default()
            },
            constraints: None,
        },
        "kelly-emp" => AllocationStrategy::Kelly {
            config: KellyConfig {
                fraction,
                objective: KellyObjective::ExactEmpiricalLogGrowth,
                risk_free_rate: rf_default,
                ..KellyConfig::default()
            },
            constraints: None,
        },
        "ew" => AllocationStrategy::EqualWeight,
        "iv" => AllocationStrategy::InverseVolatility,
        other => {
            return Err(KellyError::InvalidParameter {
                name: "strategy",
                message: format!(
                    "unknown --strategy `{other}` (expected erc, hrp, hrp-ward, kelly, kelly-emp, ew, iv)"
                ),
            });
        }
    };

    if let Some(mode) = args.get_str("window") {
        cfg.window_mode = match mode {
            "rolling" => WindowMode::Rolling,
            "expanding" => WindowMode::Expanding,
            other => {
                return Err(KellyError::InvalidParameter {
                    name: "window",
                    message: format!("unknown --window `{other}` (expected rolling or expanding)"),
                });
            }
        };
    }

    let bt = run_walk_forward(&panel, &cfg)?;
    let doc = JsonValue::Object(vec![
        (
            "command".to_string(),
            JsonValue::String("backtest".to_string()),
        ),
        (
            "strategy".to_string(),
            JsonValue::String(strat_name.to_string()),
        ),
        ("threads".to_string(), JsonValue::Number(threads as f64)),
        (
            "elapsed_ms".to_string(),
            JsonValue::Number(elapsed_ms(start)),
        ),
        (
            "metrics".to_string(),
            metrics_to_json(&bt.metrics, bt.folds.len()),
        ),
    ]);
    emit_json(&doc, args.opt_path("output").as_deref())
}

fn dispatch(args: &[String]) -> Result<()> {
    let command = match args.first() {
        Some(cmd) => cmd.as_str(),
        None => {
            print_usage();
            return Ok(());
        }
    };

    let parsed = ParsedArgs::parse(&args[1..])?;
    if parsed.has_flag("help") && command != "help" {
        print_usage();
        return Ok(());
    }
    if !parsed.positionals.is_empty() && !matches!(command, "help" | "version") {
        return Err(KellyError::InvalidParameter {
            name: "arguments",
            message: format!(
                "unexpected positional argument `{}` (use --input <path>, --output <path>, etc.)",
                parsed.positionals[0]
            ),
        });
    }

    match command {
        "help" | "-h" | "--help" => {
            print_usage();
            Ok(())
        }
        "version" | "-V" | "--version" => {
            println!("kelly {VERSION}");
            Ok(())
        }
        "estimate" => cmd_estimate(&parsed),
        "parity" => cmd_parity(&parsed),
        "bench" => cmd_bench(&parsed),
        "demo" => cmd_demo(&parsed),
        "cov" => cmd_cov(&parsed),
        "erc" => cmd_erc(&parsed),
        "hrp" => cmd_hrp(&parsed),
        "kelly" => cmd_kelly(&parsed),
        "backtest" => cmd_backtest(&parsed),
        other => Err(KellyError::InvalidParameter {
            name: "command",
            message: format!("unknown command `{other}` (run `kelly --help` for usage)"),
        }),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match dispatch(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
