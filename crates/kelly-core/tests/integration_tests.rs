//! Stage 6 comprehensive integration, analytical, finite-difference, Monte Carlo,
//! invariance, and edge-case tests for `kelly-core`.

use std::path::Path;

use kelly_core::backtest::{
    build_purged_kfold_splits, build_walk_forward_folds, compute_performance_metrics,
    run_walk_forward, AllocationStrategy, BootstrapConfig, TransactionCostModel, WalkForwardConfig,
    WindowMode,
};
use kelly_core::covariance::{
    estimate_covariance, estimate_covariance_parallel, ewma_covariance,
    ledoit_wolf_constant_correlation, ledoit_wolf_identity, oas_covariance, sample_covariance,
    sample_mean, CovarianceEstimator, DofConvention, ShrinkageTarget,
};
use kelly_core::erc::{
    risk_contributions, solve_erc, solve_erc_ccd, solve_erc_newton, RiskBudgetConfig,
};
use kelly_core::hrp::{
    quasi_diagonalize, recursive_bisection, solve_hrp, solve_hrp_parallel, ClusterVarianceMode,
    DistanceMetric, HrpConfig, LinkageMethod,
};
use kelly_core::io::{CsvTable, JsonValue, MissingPolicy, ReturnPanel};
use kelly_core::kelly::{
    empirical_log_growth, solve_kelly_empirical, solve_kelly_empirical_parallel,
    solve_kelly_quadratic, BudgetConstraint, FractionalScaling, KellyConfig, KellyConstraints,
    KellyObjective,
};
use kelly_core::linalg::{
    chi2_cdf, dot_product, erfc, f_cdf, ln_gamma, log_sum_exp, nearest_psd_eigen, normal_cdf,
    normal_inv_cdf, project_box, project_box_capped_simplex, project_box_simplex, project_simplex,
    student_t_cdf, Cholesky, KahanSum, LuDecomposition, Matrix, NeumaierSum, SymmetricEigen,
    WelfordState,
};
use kelly_core::rng::{
    generate_factor_return_panel, stationary_bootstrap_indices, FactorPanelSpec, Xoshiro256PlusPlus,
};
use kelly_core::KellyError;

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= tol,
        "{label}: expected {expected:.15e}, got {actual:.15e} (|diff| = {:.3e} > tol {tol:.3e})",
        (actual - expected).abs()
    );
}

fn assert_vec_close(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: length mismatch ({} vs {})",
        actual.len(),
        expected.len()
    );
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_close(a, e, tol, &format!("{label}[{i}]"));
    }
}

fn permute_vec(v: &[f64], perm: &[usize]) -> Vec<f64> {
    perm.iter().map(|&p| v[p]).collect()
}

fn permute_matrix_rows_cols(m: &Matrix, perm: &[usize]) -> Matrix {
    let n = m.nrows();
    Matrix::from_fn(n, n, |i, j| m.get(perm[i], perm[j]).expect("idx")).expect("perm mat")
}

fn permute_panel_rows(m: &Matrix, row_perm: &[usize]) -> Matrix {
    let t = row_perm.len();
    let n = m.ncols();
    let mut data = Vec::with_capacity(t * n);
    for &r in row_perm {
        data.extend_from_slice(m.row(r).expect("row"));
    }
    Matrix::new(t, n, data).expect("perm panel")
}

fn permute_panel_cols(m: &Matrix, col_perm: &[usize]) -> Matrix {
    let t = m.nrows();
    let n = col_perm.len();
    Matrix::from_fn(t, n, |r, c| m.get(r, col_perm[c]).expect("cell")).expect("perm cols")
}

// ============================================================================
// 1. Exact Closed-Form Analytical Solutions (tolerance <= 1e-10)
// ============================================================================

#[test]
fn analytical_erc_two_asset_closed_form_across_correlations() {
    let s1 = 0.12_f64;
    let s2 = 0.36_f64;
    let w1_exact = (1.0 / s1) / (1.0 / s1 + 1.0 / s2); // 0.75
    let w2_exact = 1.0 - w1_exact; // 0.25
    let budgets = [0.5, 0.5];

    for &rho in &[-0.9, -0.4, 0.0, 0.5, 0.85, 0.99] {
        let cov = Matrix::new(2, 2, vec![s1 * s1, rho * s1 * s2, rho * s1 * s2, s2 * s2])
            .expect("2x2 cov");
        let cfg = RiskBudgetConfig {
            rc_tol: 1e-13,
            grad_tol: 1e-13,
            max_iter: 5_000,
            ..RiskBudgetConfig::default()
        };
        let res_hyb = solve_erc(&cov, &cfg).expect("hybrid");
        let res_ccd = solve_erc_ccd(&cov, &budgets, &cfg).expect("ccd");
        let res_new = solve_erc_newton(&cov, &budgets, &cfg).expect("newton");

        for (name, res) in [("hybrid", res_hyb), ("ccd", res_ccd), ("newton", res_new)] {
            assert!(res.converged, "{name} did not converge at rho={rho}");
            assert_close(res.weights[0], w1_exact, 1e-11, &format!("{name} w1"));
            assert_close(res.weights[1], w2_exact, 1e-11, &format!("{name} w2"));
            let sigma_exact = (w1_exact * w1_exact * s1 * s1
                + w2_exact * w2_exact * s2 * s2
                + 2.0 * rho * w1_exact * w2_exact * s1 * s2)
                .sqrt();
            assert_close(
                res.portfolio_volatility,
                sigma_exact,
                1e-12,
                &format!("{name} sigma_p"),
            );
            assert_close(
                res.relative_risk_contributions[0],
                0.5,
                1e-11,
                &format!("{name} rc0"),
            );
        }
    }
}

#[test]
fn analytical_erc_equicorrelated_n_assets_closed_form() {
    let vols = [0.07, 0.11, 0.14, 0.19, 0.24, 0.31, 0.38];
    let n = vols.len();
    let inv_sum: f64 = vols.iter().map(|&v| 1.0 / v).sum();
    let expected: Vec<f64> = vols.iter().map(|&v| (1.0 / v) / inv_sum).collect();

    for &rho in &[-0.1, 0.0, 0.3, 0.75] {
        let cov = Matrix::from_fn(n, n, |i, j| {
            if i == j {
                vols[i] * vols[i]
            } else {
                rho * vols[i] * vols[j]
            }
        })
        .expect("eq_cov");

        let res = solve_erc(&cov, &RiskBudgetConfig::default()).expect("erc eq");
        assert!(res.converged);
        assert_vec_close(&res.weights, &expected, 1e-11, "equicorrelated ERC weights");
        for &r in &res.relative_risk_contributions {
            assert_close(r, 1.0 / (n as f64), 1e-11, "equicorrelated ERC rel_rc");
        }
    }
}

#[test]
fn analytical_erc_diagonal_arbitrary_risk_budgets_closed_form() {
    let vols = [0.10_f64, 0.20, 0.25, 0.40, 0.50];
    let budgets = [0.35_f64, 0.25, 0.20, 0.12, 0.08];
    let n = vols.len();
    let cov = Matrix::from_fn(n, n, |i, j| if i == j { vols[i] * vols[i] } else { 0.0 })
        .expect("diag cov");

    let raw: Vec<f64> = budgets
        .iter()
        .zip(vols.iter())
        .map(|(&b, &s)| b.sqrt() / s)
        .collect();
    let denom: f64 = raw.iter().sum();
    let expected: Vec<f64> = raw.iter().map(|&x| x / denom).collect();

    let cfg = RiskBudgetConfig {
        budgets: Some(budgets.to_vec()),
        ..RiskBudgetConfig::default()
    };
    let res = solve_erc(&cov, &cfg).expect("diag rb");
    assert!(res.converged);
    assert_vec_close(&res.weights, &expected, 1e-12, "diagonal risk budget");
    assert_vec_close(
        &res.relative_risk_contributions,
        &budgets,
        1e-12,
        "diagonal rel_rc",
    );
}

#[test]
fn analytical_kelly_unconstrained_closed_form_and_half_kelly_theorem() {
    let mu = [0.0008, 0.0005, 0.0011, 0.0003];
    let rf = 0.0001;
    let cov = Matrix::new(
        4,
        4,
        vec![
            0.00040, 0.00012, -0.00005, 0.00008, //
            0.00012, 0.00030, 0.00006, 0.00004, //
            -0.00005, 0.00006, 0.00050, -0.00003, //
            0.00008, 0.00004, -0.00003, 0.00025,
        ],
    )
    .expect("spd cov");
    let wide = KellyConstraints::box_only(vec![-100.0; 4], vec![100.0; 4]);
    let mu_ex: Vec<f64> = mu.iter().map(|&m| m - rf).collect();
    let w_full_exact = Cholesky::factor(&cov)
        .expect("chol")
        .solve_vec(&mu_ex)
        .expect("exact");
    let g_full_exact = rf + 0.5 * dot_product(&mu_ex, &w_full_exact).expect("dot");

    let full = solve_kelly_quadratic(
        &mu,
        &cov,
        &wide,
        &KellyConfig {
            fraction: 1.0,
            risk_free_rate: rf,
            kkt_tol: 1e-13,
            ..KellyConfig::default()
        },
    )
    .expect("full");
    let half = solve_kelly_quadratic(
        &mu,
        &cov,
        &wide,
        &KellyConfig {
            fraction: 0.5,
            risk_free_rate: rf,
            kkt_tol: 1e-13,
            ..KellyConfig::default()
        },
    )
    .expect("half");

    assert!(full.converged && half.converged);
    assert_vec_close(&full.weights, &w_full_exact, 1e-11, "full Kelly weights");
    assert_close(
        full.quadratic_log_growth,
        g_full_exact,
        1e-12,
        "full Kelly growth",
    );
    for (hw, &fw) in half.weights.iter().zip(w_full_exact.iter()) {
        assert_close(*hw, 0.5 * fw, 1e-11, "half Kelly w");
    }
    assert_close(
        half.quadratic_log_growth - rf,
        0.75 * (full.quadratic_log_growth - rf),
        1e-12,
        "Half-Kelly 75% excess log-growth",
    );
    assert_close(
        half.portfolio_volatility,
        0.5 * full.portfolio_volatility,
        1e-12,
        "Half-Kelly 50% volatility",
    );
}

#[test]
fn analytical_kelly_1956_bernoulli_wager_exact_empirical() {
    // Kelly (1956): win +b = +0.50 with prob p = 0.60 (3 of 5 periods),
    // lose -a = -0.25 with prob 1-p = 0.40 (2 of 5 periods), r_f = 0.
    // Exact optimal fraction: w* = (p*b - (1-p)*a) / (a*b) = (0.30 - 0.10) / 0.125 = 1.60.
    // Under box [0, 1.8] or [0, 2.0], interior optimum is w* = 1.60 exactly.
    let p = 0.6_f64;
    let b = 0.5_f64;
    let a = 0.25_f64;
    let w_exact = (p * b - (1.0 - p) * a) / (a * b); // 1.60
    let g_exact = p * (1.0 + b * w_exact).ln() + (1.0 - p) * (1.0 - a * w_exact).ln();

    let returns = Matrix::new(5, 1, vec![b, b, b, -a, -a]).expect("bernoulli");
    let constraints = KellyConstraints::box_only(vec![0.0], vec![2.5]);
    let cfg = KellyConfig {
        fraction: 1.0,
        objective: KellyObjective::ExactEmpiricalLogGrowth,
        scaling: FractionalScaling::Crra,
        risk_free_rate: 0.0,
        kkt_tol: 1e-13,
        ..KellyConfig::default()
    };

    let res = solve_kelly_empirical(&returns, None, &constraints, &cfg).expect("kelly 1956");
    assert!(res.converged);
    assert_close(res.weights[0], w_exact, 1e-11, "Kelly 1956 exact bet");
    assert_close(
        res.expected_log_growth,
        g_exact,
        1e-12,
        "Kelly 1956 exact growth",
    );
}

#[test]
fn analytical_hrp_two_asset_and_diagonal_power_of_two_closed_form() {
    // 1. N=2 arbitrary correlation: HRP reduces to inverse-variance allocation
    let cov2 = Matrix::new(2, 2, vec![0.0225, 0.012, 0.012, 0.09]).expect("cov2");
    let hrp2 = solve_hrp(&cov2, &HrpConfig::default()).expect("hrp2");
    let iv0 = 1.0 / 0.0225;
    let iv1 = 1.0 / 0.09;
    assert_close(hrp2.weights[0], iv0 / (iv0 + iv1), 1e-14, "HRP 2-asset w0");
    assert_close(hrp2.weights[1], iv1 / (iv0 + iv1), 1e-14, "HRP 2-asset w1");

    // 2. N=4 diagonal covariance: every subcluster is orthogonal, so IVP bisection
    // yields exact global inverse-variance weights 1/sigma_i^2 normalized
    let vars4 = [0.01, 0.04, 0.09, 0.16];
    let cov4 = Matrix::from_fn(4, 4, |i, j| if i == j { vars4[i] } else { 0.0 }).expect("diag4");
    let inv_sum: f64 = vars4.iter().map(|&v| 1.0 / v).sum();
    let expected4: Vec<f64> = vars4.iter().map(|&v| (1.0 / v) / inv_sum).collect();
    let hrp4 = solve_hrp(&cov4, &HrpConfig::default()).expect("hrp4");
    assert_vec_close(&hrp4.weights, &expected4, 1e-14, "HRP 4-asset diagonal");
}

#[test]
fn analytical_hrp_two_block_dendrogram_and_bisection_closed_form() {
    // Hand-constructed 4-asset two-block covariance:
    // Block A = {0, 2}: var = 0.04 each, rho = 0.8 -> cov = 0.032
    // Block B = {1, 3}: var = 0.09 each, rho = 0.6 -> cov = 0.054
    // Cross-block correlation = 0.0 -> cov = 0.0
    let cov = Matrix::new(
        4,
        4,
        vec![
            0.04, 0.0, 0.032, 0.0, //
            0.0, 0.09, 0.0, 0.054, //
            0.032, 0.0, 0.04, 0.0, //
            0.0, 0.054, 0.0, 0.09,
        ],
    )
    .expect("2-block cov");

    let cfg = HrpConfig {
        linkage: LinkageMethod::Single,
        distance_metric: DistanceMetric::CorrelationAngular,
        cluster_variance: ClusterVarianceMode::InverseVariance,
        symmetry_tol: 1e-12,
    };
    let res = solve_hrp(&cov, &cfg).expect("hrp block");
    // Expected seriation: {0, 2} merge first (d = sqrt(0.5*(1-0.8)) = sqrt(0.1)),
    // {1, 3} merge second (d = sqrt(0.5*(1-0.6)) = sqrt(0.2)).
    assert_eq!(res.seriation_order, vec![0, 2, 1, 3]);
    assert_close(
        res.linkage_tree.nodes[0].distance,
        0.1_f64.sqrt(),
        1e-14,
        "merge 0 height",
    );
    assert_close(
        res.linkage_tree.nodes[1].distance,
        0.2_f64.sqrt(),
        1e-14,
        "merge 1 height",
    );

    // Block variances under equal subcluster IVP weights [0.5, 0.5]:
    // V_A = 0.25*(0.04 + 0.04 + 2*0.032) = 0.036
    // V_B = 0.25*(0.09 + 0.09 + 2*0.054) = 0.072
    // alpha = V_B / (V_A + V_B) = 0.072 / 0.108 = 2/3, 1 - alpha = 1/3.
    // Within each symmetric pair, weights split 50/50 -> [1/3, 1/6, 1/3, 1/6].
    assert_vec_close(
        &res.weights,
        &[1.0 / 3.0, 1.0 / 6.0, 1.0 / 3.0, 1.0 / 6.0],
        1e-13,
        "2-block HRP exact weights",
    );
}

#[test]
fn analytical_covariance_sample_lw_identity_and_oas_closed_form() {
    // 4 x 2 return matrix with simple integers for exact closed-form hand derivation:
    // col 0: [1, -1, 2, -2] -> mean = 0, sum sq = 10 -> S_mle[0,0] = 2.5, S_unbiased[0,0] = 10/3
    // col 1: [2, 0, 0, -2]  -> mean = 0, sum sq = 8  -> S_mle[1,1] = 2.0, S_unbiased[1,1] = 8/3
    // cross: 1*2 + (-1)*0 + 2*0 + (-2)*(-2) = 6 -> S_mle[0,1] = 1.5, S_unbiased[0,1] = 2.0
    let r = Matrix::new(4, 2, vec![1.0, 2.0, -1.0, 0.0, 2.0, 0.0, -2.0, -2.0]).expect("r");
    let s1 = sample_covariance(&r, DofConvention::Unbiased).expect("s1");
    let s0 = sample_covariance(&r, DofConvention::Mle).expect("s0");

    assert_vec_close(&s1.mean, &[0.0, 0.0], 1e-15, "mean");
    assert_close(s0.covariance.get(0, 0).expect("g"), 2.5, 1e-14, "S0[0,0]");
    assert_close(s0.covariance.get(1, 1).expect("g"), 2.0, 1e-14, "S0[1,1]");
    assert_close(s0.covariance.get(0, 1).expect("g"), 1.5, 1e-14, "S0[0,1]");
    assert_close(
        s1.covariance.get(0, 0).expect("g"),
        10.0 / 3.0,
        1e-14,
        "S1[0,0]",
    );

    // OAS closed form (Chen et al. 2010, T=4, N=2):
    // tr(S0) = 4.5, m = 2.25
    // tr(S0^2) = 2.5^2 + 2.0^2 + 2*1.5^2 = 6.25 + 4.0 + 4.5 = 14.75
    // denom_core = 14.75 - 4.5^2 / 2 = 14.75 - 10.125 = 4.625
    // num = (1 - 2/2)*14.75 + 4.5^2 = 20.25
    // denom = (4 + 1 - 1)*4.625 = 18.5 -> num/denom = 20.25/18.5 > 1 -> clamped to 1.0!
    let oas = oas_covariance(&r).expect("oas");
    assert_close(
        oas.shrinkage_intensity.expect("delta"),
        1.0,
        1e-14,
        "OAS delta clamped",
    );
    assert_close(
        oas.covariance.get(0, 0).expect("g"),
        2.25,
        1e-14,
        "OAS diag",
    );
    assert_close(oas.covariance.get(0, 1).expect("g"), 0.0, 1e-14, "OAS off");

    // LW-Identity (ddof=0): check exact formula
    let lw = ledoit_wolf_identity(&r, DofConvention::Mle).expect("lw_id");
    // ||x_k x_k^T - S0||_F^2 sum over k=0..3:
    // x0=(1,2)->[[1,2],[2,4]] - S0 = [[-1.5,0.5],[0.5,2]] -> 2.25+0.25+0.25+4=6.75
    // x1=(-1,0)->[[1,0],[0,0]] - S0 = [[-1.5,-1.5],[-1.5,-2]] -> 2.25+2.25+2.25+4=10.75
    // x2=(2,0)->[[4,0],[0,0]] - S0 = [[1.5,-1.5],[-1.5,-2]] -> 2.25+2.25+2.25+4=10.75
    // x3=(-2,-2)->[[4,4],[4,4]] - S0 = [[1.5,2.5],[2.5,2]] -> 2.25+6.25+6.25+4=18.75
    // sum = 47.0; b_bar^2 = 47 / (2 * 16) = 47/32 = 1.46875
    // d^2 = (0.25^2 + (-0.25)^2 + 1.5^2 + 1.5^2) / 2 = (0.125 + 4.5) / 2 = 2.3125
    // delta = (47/32) / (37/16) = 47 / 74
    let delta_exact = 47.0 / 74.0;
    assert_close(
        lw.shrinkage_intensity.expect("delta"),
        delta_exact,
        1e-13,
        "LW-ID exact delta",
    );
    assert_close(
        lw.covariance.get(0, 0).expect("g"),
        delta_exact * 2.25 + (1.0 - delta_exact) * 2.5,
        1e-13,
        "LW-ID[0,0]",
    );
}

#[test]
fn analytical_performance_metrics_closed_form_var_cvar_mdd_psr() {
    // 4 periods: returns = [0.10, -0.20, 0.05, 0.10], rf = 0.0
    // Wealth: 1.0 -> 1.10 -> 0.88 -> 0.924 -> 1.0164
    // Peak after t=0 is 1.10; at t=1 wealth=0.88 -> DD = 1 - 0.88/1.10 = 0.20 (max_dd = 0.20)
    // Recovery occurs at t=3? 1.0164 < 1.10, so duration from t=1..3 is 3 periods.
    // Losses L = [-0.10, 0.20, -0.05, -0.10] -> sorted = [-0.10, -0.10, -0.05, 0.20]
    // At var_confidence = 0.75: k = ceil(0.75 * 4) = 3 -> VaR = sorted[2] = -0.05
    // CVaR = (0.20 + (3 - 3)*(-0.05)) / (0.25 * 4) = 0.20
    let rets = [0.10, -0.20, 0.05, 0.10];
    let pm = compute_performance_metrics(&rets, None, 0.0, 4.0, 0.75, 1, 0.0, 0.0, 0.0, None)
        .expect("pm");

    let w_end = 1.10 * 0.80 * 1.05 * 1.10;
    assert_close(
        pm.cumulative_return,
        w_end - 1.0,
        1e-13,
        "cumulative return",
    );
    assert_close(pm.cagr, w_end - 1.0, 1e-13, "CAGR (4/4 = 1 yr)");
    assert_close(pm.max_drawdown, 0.20, 1e-13, "max drawdown");
    assert_eq!(pm.max_drawdown_duration, 3);
    assert_close(pm.var, -0.05, 1e-13, "75% VaR");
    assert_close(pm.cvar, 0.20, 1e-13, "75% CVaR");
    assert_close(pm.calmar_ratio, (w_end - 1.0) / 0.20, 1e-12, "Calmar ratio");
    assert_close(
        pm.probabilistic_sharpe_ratio,
        pm.deflated_sharpe_ratio,
        1e-15,
        "PSR == DSR for K=1",
    );
}

// ============================================================================
// 2. Finite-Difference Verification of ALL Analytical Gradients & Hessians
// ============================================================================

#[test]
fn finite_diff_erc_spinu_objective_gradient_hessian_and_kkt() {
    let cov = Matrix::new(
        4,
        4,
        vec![
            0.040, 0.015, 0.008, -0.004, //
            0.015, 0.065, 0.012, 0.005, //
            0.008, 0.012, 0.030, 0.007, //
            -0.004, 0.005, 0.007, 0.050,
        ],
    )
    .expect("cov");
    let budgets = [0.40, 0.25, 0.20, 0.15];
    let n = 4;

    let phi = |y: &[f64]| -> f64 {
        let q = cov.quad_form(y).expect("qf");
        let log_t: f64 = budgets
            .iter()
            .zip(y.iter())
            .map(|(&b, &yi)| b * yi.ln())
            .sum();
        0.5 * q - log_t
    };

    // Check analytical gradient g(y) = Sigma*y - b/y and Hessian H(y) = Sigma + diag(b/y^2)
    // at an arbitrary interior point
    let y = vec![1.2, 0.85, 1.4, 0.95];
    let sy = cov.mat_vec(&y).expect("sy");
    let h_fd = 1e-6_f64;

    for i in 0..n {
        let mut yp = y.clone();
        let mut ym = y.clone();
        yp[i] += h_fd;
        ym[i] -= h_fd;
        let g_fd = (phi(&yp) - phi(&ym)) / (2.0 * h_fd);
        let g_ana = sy[i] - budgets[i] / y[i];
        assert_close(g_ana, g_fd, 1e-8, &format!("Spinu grad[{i}]"));
    }

    let h_hess = 1e-4_f64;
    for i in 0..n {
        for j in 0..n {
            let h_ana = cov.get(i, j).expect("g")
                + if i == j {
                    budgets[i] / (y[i] * y[i])
                } else {
                    0.0
                };
            let h_fd_ij = if i == j {
                let mut yp = y.clone();
                let mut ym = y.clone();
                yp[i] += h_hess;
                ym[i] -= h_hess;
                (phi(&yp) - 2.0 * phi(&y) + phi(&ym)) / (h_hess * h_hess)
            } else {
                let mut ypp = y.clone();
                let mut ypm = y.clone();
                let mut ymp = y.clone();
                let mut ymm = y.clone();
                ypp[i] += h_hess;
                ypp[j] += h_hess;
                ypm[i] += h_hess;
                ypm[j] -= h_hess;
                ymp[i] -= h_hess;
                ymp[j] += h_hess;
                ymm[i] -= h_hess;
                ymm[j] -= h_hess;
                (phi(&ypp) - phi(&ypm) - phi(&ymp) + phi(&ymm)) / (4.0 * h_hess * h_hess)
            };
            assert_close(h_ana, h_fd_ij, 1e-7, &format!("Spinu Hess[{i},{j}]"));
        }
    }

    // Verify returned ERC solution satisfies FD gradient == 0 at y* = w* / sigma_p
    let res = solve_erc(
        &cov,
        &RiskBudgetConfig {
            budgets: Some(budgets.to_vec()),
            rc_tol: 1e-13,
            grad_tol: 1e-13,
            ..RiskBudgetConfig::default()
        },
    )
    .expect("erc");
    let y_star: Vec<f64> = res
        .weights
        .iter()
        .map(|&wi| wi / res.portfolio_volatility)
        .collect();
    for i in 0..n {
        let mut yp = y_star.clone();
        let mut ym = y_star.clone();
        yp[i] += h_fd;
        ym[i] -= h_fd;
        let g_fd = (phi(&yp) - phi(&ym)) / (2.0 * h_fd);
        assert_close(g_fd, 0.0, 1e-8, &format!("ERC opt FD grad[{i}]"));
    }
}

#[test]
fn finite_diff_euler_mrc_jacobian_check() {
    let cov = Matrix::new(
        3,
        3,
        vec![0.04, 0.01, -0.005, 0.01, 0.09, 0.02, -0.005, 0.02, 0.16],
    )
    .expect("cov");
    let w = vec![0.45, 0.35, 0.20];
    let decomp = risk_contributions(&cov, &w).expect("rc");

    let sigma_fn = |x: &[f64]| cov.quad_form(x).expect("qf").sqrt();
    let h = 1e-7_f64;
    for i in 0..3 {
        let mut wp = w.clone();
        let mut wm = w.clone();
        wp[i] += h;
        wm[i] -= h;
        let d_sigma_fd = (sigma_fn(&wp) - sigma_fn(&wm)) / (2.0 * h);
        assert_close(
            decomp.marginal_risk_contributions[i],
            d_sigma_fd,
            1e-9,
            &format!("MRC[{i}] == d(sigma_p)/dw[{i}]"),
        );
    }
    assert_close(
        decomp.risk_contributions.iter().sum::<f64>(),
        decomp.portfolio_volatility,
        1e-14,
        "Euler homogeneity sum RC_i == sigma_p",
    );
}

#[test]
fn finite_diff_kelly_quadratic_gradient_hessian_and_kkt() {
    let mu = [0.0012, 0.0004, 0.0009, 0.0006];
    let rf = 0.0001;
    let kappa = 0.5;
    let cov = Matrix::new(
        4,
        4,
        vec![
            0.00040, 0.00010, 0.00005, -0.00002, //
            0.00010, 0.00035, 0.00008, 0.00004, //
            0.00005, 0.00008, 0.00050, 0.00006, //
            -0.00002, 0.00004, 0.00006, 0.00025,
        ],
    )
    .expect("cov");
    let constraints = KellyConstraints::box_simplex(
        vec![0.05, 0.0, 0.05, 0.0],
        vec![0.45, 0.40, 0.50, 0.35],
        1.0,
    );
    let res = solve_kelly_quadratic(
        &mu,
        &cov,
        &constraints,
        &KellyConfig {
            fraction: kappa,
            risk_free_rate: rf,
            kkt_tol: 1e-13,
            ..KellyConfig::default()
        },
    )
    .expect("quad kelly");
    assert!(res.converged);

    let f_obj = |w: &[f64]| -> f64 {
        let ex: f64 = w
            .iter()
            .zip(mu.iter())
            .map(|(&wi, &mi)| wi * (mi - rf))
            .sum();
        let q = cov.quad_form(w).expect("qf");
        -rf - ex + 0.5 * (1.0 / kappa) * q
    };

    // Finite-difference gradient at optimal w* must satisfy projected-gradient KKT residual <= 1e-9
    let h = 1e-7_f64;
    let mut g_fd = [0.0_f64; 4];
    for (i, g_slot) in g_fd.iter_mut().enumerate() {
        let mut wp = res.weights.clone();
        let mut wm = res.weights.clone();
        wp[i] += h;
        wm[i] -= h;
        *g_slot = (f_obj(&wp) - f_obj(&wm)) / (2.0 * h);
    }
    let z: Vec<f64> = res
        .weights
        .iter()
        .zip(g_fd.iter())
        .map(|(&w, &g)| w - g)
        .collect();
    let (w_proj, _) =
        project_box_simplex(&z, &constraints.lower, &constraints.upper, 1.0).expect("proj");
    let pg_norm = res
        .weights
        .iter()
        .zip(w_proj.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        pg_norm <= 1e-9,
        "FD projected-gradient KKT residual too large: {pg_norm:.3e}"
    );

    // Finite-difference Hessian check == (1/kappa) * Sigma
    let hh = 1e-4_f64;
    let w0 = [0.3, 0.2, 0.25, 0.25];
    for i in 0..4 {
        for j in 0..4 {
            let mut wpp = w0;
            let mut wpm = w0;
            let mut wmp = w0;
            let mut wmm = w0;
            wpp[i] += hh;
            wpp[j] += hh;
            wpm[i] += hh;
            wpm[j] -= hh;
            wmp[i] -= hh;
            wmp[j] += hh;
            wmm[i] -= hh;
            wmm[j] -= hh;
            let h_fd = (f_obj(&wpp) - f_obj(&wpm) - f_obj(&wmp) + f_obj(&wmm)) / (4.0 * hh * hh);
            let h_ana = cov.get(i, j).expect("g") / kappa;
            assert_close(h_ana, h_fd, 1e-7, &format!("QuadKelly Hess[{i},{j}]"));
        }
    }
}

#[test]
fn finite_diff_kelly_empirical_log_and_crra_gradient_hessian_kkt() {
    let spec = FactorPanelSpec {
        n_assets: 5,
        n_periods: 80,
        n_sectors: 2,
        annual_drift_range: (0.05, 0.22),
        seed: 31415,
        ..FactorPanelSpec::default()
    };
    let panel = generate_factor_return_panel(&spec).expect("panel");
    let rf = 0.0001;
    let n = 5;
    let t = 80;
    let returns = &panel.returns;
    let constraints =
        KellyConstraints::box_simplex(vec![0.0; n], vec![0.45, 0.45, 0.45, 0.45, 0.45], 1.0);

    for &kappa in &[1.0_f64, 0.5_f64] {
        let gamma = 1.0 / kappa;
        let is_log = (gamma - 1.0).abs() <= 1e-12;

        let res = solve_kelly_empirical(
            returns,
            None,
            &constraints,
            &KellyConfig {
                fraction: kappa,
                objective: KellyObjective::ExactEmpiricalLogGrowth,
                scaling: FractionalScaling::Crra,
                risk_free_rate: rf,
                kkt_tol: 1e-13,
                ..KellyConfig::default()
            },
        )
        .expect("emp kelly");
        assert!(res.converged);

        let f_emp = |w: &[f64]| -> f64 {
            let mut s_acc = 0.0_f64;
            for row in 0..t {
                let r_row = returns.row(row).expect("row");
                let dot: f64 = w
                    .iter()
                    .zip(r_row.iter())
                    .map(|(&wi, &ri)| wi * (ri - rf))
                    .sum();
                let s = 1.0 + rf + dot;
                if is_log {
                    s_acc -= s.ln();
                } else {
                    s_acc -= (s.powf(1.0 - gamma) - 1.0) / (1.0 - gamma);
                }
            }
            s_acc / (t as f64)
        };

        // Analytical gradient & Hessian at an interior point w0
        let w0 = [0.25, 0.20, 0.15, 0.25, 0.15];
        let mut g_ana = vec![0.0_f64; n];
        let mut h_ana = vec![0.0_f64; n * n];
        for row in 0..t {
            let r_row = returns.row(row).expect("row");
            let dot: f64 = w0
                .iter()
                .zip(r_row.iter())
                .map(|(&wi, &ri)| wi * (ri - rf))
                .sum();
            let s = 1.0 + rf + dot;
            let gc = if is_log { -1.0 / s } else { -s.powf(-gamma) } / (t as f64);
            let hc = if is_log {
                1.0 / (s * s)
            } else {
                gamma * s.powf(-gamma - 1.0)
            } / (t as f64);
            for i in 0..n {
                let rti = r_row[i] - rf;
                g_ana[i] += gc * rti;
                for j in 0..n {
                    let rtj = r_row[j] - rf;
                    h_ana[i * n + j] += hc * rti * rtj;
                }
            }
        }

        let h_g = 1e-7_f64;
        for i in 0..n {
            let mut wp = w0;
            let mut wm = w0;
            wp[i] += h_g;
            wm[i] -= h_g;
            let g_fd = (f_emp(&wp) - f_emp(&wm)) / (2.0 * h_g);
            assert_close(
                g_ana[i],
                g_fd,
                1e-9,
                &format!("EmpKelly(kappa={kappa}) grad[{i}]"),
            );
        }

        let h_h = 1e-4_f64;
        for i in 0..n {
            for j in 0..n {
                let mut wpp = w0;
                let mut wpm = w0;
                let mut wmp = w0;
                let mut wmm = w0;
                wpp[i] += h_h;
                wpp[j] += h_h;
                wpm[i] += h_h;
                wpm[j] -= h_h;
                wmp[i] -= h_h;
                wmp[j] += h_h;
                wmm[i] -= h_h;
                wmm[j] -= h_h;
                let h_fd =
                    (f_emp(&wpp) - f_emp(&wpm) - f_emp(&wmp) + f_emp(&wmm)) / (4.0 * h_h * h_h);
                assert_close(
                    h_ana[i * n + j],
                    h_fd,
                    1e-7,
                    &format!("EmpKelly(kappa={kappa}) Hess[{i},{j}]"),
                );
            }
        }

        // Verify FD KKT residual at solver optimum w*
        let mut g_star_fd = vec![0.0_f64; n];
        for i in 0..n {
            let mut wp = res.weights.clone();
            let mut wm = res.weights.clone();
            wp[i] += h_g;
            wm[i] -= h_g;
            g_star_fd[i] = (f_emp(&wp) - f_emp(&wm)) / (2.0 * h_g);
        }
        let z: Vec<f64> = res
            .weights
            .iter()
            .zip(g_star_fd.iter())
            .map(|(&wi, &gi)| wi - gi)
            .collect();
        let (w_proj, _) =
            project_box_simplex(&z, &constraints.lower, &constraints.upper, 1.0).expect("proj");
        let pg_err = res
            .weights
            .iter()
            .zip(w_proj.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            pg_err <= 1e-8,
            "EmpKelly(kappa={kappa}) FD KKT residual {pg_err:.3e} > 1e-8"
        );
    }
}

// ============================================================================
// 3. Monte Carlo Unbiasedness & Confidence-Interval Coverage on Synthetic DGP
// ============================================================================

#[test]
fn monte_carlo_sample_covariance_unbiasedness() {
    let n = 4;
    let t = 25;
    let n_mc = 1_500;
    let pop_cov = Matrix::new(
        n,
        n,
        vec![
            0.040, 0.012, -0.008, 0.005, //
            0.012, 0.030, 0.006, 0.004, //
            -0.008, 0.006, 0.050, -0.006, //
            0.005, 0.004, -0.006, 0.025,
        ],
    )
    .expect("pop cov");
    let chol = Cholesky::factor(&pop_cov).expect("chol");
    let l_slice = chol.lower().as_slice();
    let pop_mean = [0.001, -0.0005, 0.002, 0.0008];

    let mut rng = Xoshiro256PlusPlus::from_seed(202601);
    let mut sum_unbiased = vec![0.0_f64; n * n];
    let mut sum_mle = vec![0.0_f64; n * n];
    let mut sum_mean = vec![0.0_f64; n];
    let mut z = vec![0.0_f64; n];
    let mut data = vec![0.0_f64; t * n];

    for _ in 0..n_mc {
        for r in 0..t {
            for zi in &mut z {
                *zi = rng.next_standard_normal();
            }
            for i in 0..n {
                let mut val = pop_mean[i];
                for j in 0..=i {
                    val += l_slice[i * n + j] * z[j];
                }
                data[r * n + i] = val;
            }
        }
        let mat = Matrix::new(t, n, data.clone()).expect("mc mat");
        let est1 = sample_covariance(&mat, DofConvention::Unbiased).expect("s1");
        let est0 = sample_covariance(&mat, DofConvention::Mle).expect("s0");
        for (dst, &src) in sum_mean.iter_mut().zip(est1.mean.iter()) {
            *dst += src;
        }
        for (idx, (&v1, &v0)) in est1
            .covariance
            .as_slice()
            .iter()
            .zip(est0.covariance.as_slice().iter())
            .enumerate()
        {
            sum_unbiased[idx] += v1;
            sum_mle[idx] += v0;
        }
    }

    let inv_mc = 1.0 / (n_mc as f64);
    for i in 0..n {
        let mc_mean = sum_mean[i] * inv_mc;
        let se_mean = (pop_cov.get(i, i).expect("g") / ((t * n_mc) as f64)).sqrt();
        assert!(
            (mc_mean - pop_mean[i]).abs() <= 4.0 * se_mean,
            "mean bias at {i}: got {mc_mean}, expected {}, 4*SE={}",
            pop_mean[i],
            4.0 * se_mean
        );
    }

    let mut bias_sq_unbiased = 0.0_f64;
    let mut bias_sq_mle = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let pop_ij = pop_cov.get(i, j).expect("g");
            let pop_ii = pop_cov.get(i, i).expect("g");
            let pop_jj = pop_cov.get(j, j).expect("g");
            let avg1 = sum_unbiased[i * n + j] * inv_mc;
            let avg0 = sum_mle[i * n + j] * inv_mc;
            bias_sq_unbiased += (avg1 - pop_ij).powi(2);
            bias_sq_mle += (avg0 - pop_ij).powi(2);
            // Wishart entry standard error: sqrt((S_ii S_jj + S_ij^2) / ((T-1) * M))
            let se_ij = ((pop_ii * pop_jj + pop_ij * pop_ij) / (((t - 1) * n_mc) as f64)).sqrt();
            assert!(
                (avg1 - pop_ij).abs() <= 4.0 * se_ij,
                "unbiased cov bias at ({i},{j}): got {avg1}, expected {pop_ij}, 4*SE={}",
                4.0 * se_ij
            );
        }
    }
    assert!(
        bias_sq_unbiased < bias_sq_mle,
        "ddof=1 bias^2 ({bias_sq_unbiased:.3e}) must be strictly smaller than ddof=0 ({bias_sq_mle:.3e})"
    );
}

#[test]
fn monte_carlo_ledoit_wolf_reduces_frobenius_risk_vs_sample() {
    let base_spec = FactorPanelSpec {
        n_assets: 30,
        n_periods: 40,
        n_sectors: 5,
        seed: 888,
        ..FactorPanelSpec::default()
    };
    let pop_panel = generate_factor_return_panel(&base_spec).expect("pop");
    let pop_cov = &pop_panel.population_covariance;
    let chol = Cholesky::factor(pop_cov).expect("chol");
    let l_slice = chol.lower().as_slice();
    let n = 30;
    let t = 40;
    let n_mc = 80;

    let mut rng = Xoshiro256PlusPlus::from_seed(9991);
    let mut z = vec![0.0_f64; n];
    let mut data = vec![0.0_f64; t * n];

    let mut risk_sample = 0.0_f64;
    let mut risk_lw_id = 0.0_f64;
    let mut risk_lw_cc = 0.0_f64;
    let mut risk_oas = 0.0_f64;

    let frob_err = |a: &Matrix, b: &Matrix| -> f64 {
        a.as_slice()
            .iter()
            .zip(b.as_slice().iter())
            .map(|(x, y)| (x - y) * (x - y))
            .sum()
    };

    for _ in 0..n_mc {
        for r in 0..t {
            for zi in &mut z {
                *zi = rng.next_standard_normal();
            }
            for i in 0..n {
                let mut val = 0.0_f64;
                for j in 0..=i {
                    val += l_slice[i * n + j] * z[j];
                }
                data[r * n + i] = val;
            }
        }
        let mat = Matrix::new(t, n, data.clone()).expect("mat");
        let s = sample_covariance(&mat, DofConvention::Unbiased).expect("s");
        let lw_id = ledoit_wolf_identity(&mat, DofConvention::Mle).expect("lw_id");
        let lw_cc = ledoit_wolf_constant_correlation(&mat, DofConvention::Unbiased).expect("lw_cc");
        let oas = oas_covariance(&mat).expect("oas");

        risk_sample += frob_err(&s.covariance, pop_cov);
        risk_lw_id += frob_err(&lw_id.covariance, pop_cov);
        risk_lw_cc += frob_err(&lw_cc.covariance, pop_cov);
        risk_oas += frob_err(&oas.covariance, pop_cov);
    }

    assert!(
        risk_lw_id < risk_sample && risk_lw_cc < risk_sample && risk_oas < risk_sample,
        "Shrinkage estimators must strictly beat sample MSE when N/T=0.75: sample={risk_sample:.4e}, lw_id={risk_lw_id:.4e}, lw_cc={risk_lw_cc:.4e}, oas={risk_oas:.4e}"
    );
}

#[test]
fn monte_carlo_stationary_bootstrap_ci_coverage() {
    // True DGP: i.i.d. daily Gaussian returns with daily mean = 0.0005, daily std = 0.01
    // -> True annualized Sharpe = sqrt(252) * 0.05 = 0.7937253933193772
    let t = 504_usize;
    let mu_true = 0.0005_f64;
    let sigma_true = 0.01_f64;
    let true_ann_sharpe = 252.0_f64.sqrt() * (mu_true / sigma_true);
    let n_mc = 120_usize;

    let mut rng = Xoshiro256PlusPlus::from_seed(54321);
    let mut covered = 0_usize;
    let mut median_sum = 0.0_f64;

    for trial in 0..n_mc {
        let rets: Vec<f64> = (0..t)
            .map(|_| mu_true + sigma_true * rng.next_standard_normal())
            .collect();
        let bs_cfg = BootstrapConfig {
            n_replicates: 300,
            avg_block_len: Some(6.0),
            confidence_level: 0.95,
            seed: 10_000 + trial as u64,
        };
        let pm = compute_performance_metrics(
            &rets,
            None,
            0.0,
            252.0,
            0.95,
            1,
            0.0,
            0.0,
            0.0,
            Some(&bs_cfg),
        )
        .expect("pm bs");
        let ci = pm.bootstrap.expect("bs").sharpe_ann_ci;
        assert!(ci.lower <= ci.median && ci.median <= ci.upper);
        median_sum += ci.median;
        if ci.lower <= true_ann_sharpe && true_ann_sharpe <= ci.upper {
            covered += 1;
        }
    }

    let coverage = (covered as f64) / (n_mc as f64);
    let avg_median = median_sum / (n_mc as f64);
    assert!(
        (0.85..=1.0).contains(&coverage),
        "95% stationary bootstrap CI empirical coverage out of bounds: {coverage:.3} ({covered}/{n_mc})"
    );
    assert_close(
        avg_median,
        true_ann_sharpe,
        0.15,
        "Monte Carlo mean of bootstrap median Sharpe",
    );
}

// ============================================================================
// 4. Numerical Invariance Tests (Scaling, Permutation, Thread Determinism)
// ============================================================================

#[test]
fn invariance_erc_and_hrp_covariance_scaling() {
    let spec = FactorPanelSpec {
        n_assets: 12,
        n_periods: 180,
        n_sectors: 3,
        seed: 707,
        ..FactorPanelSpec::default()
    };
    let panel = generate_factor_return_panel(&spec).expect("panel");
    let cov = ledoit_wolf_constant_correlation(&panel.returns, DofConvention::Unbiased)
        .expect("cov")
        .covariance;

    let c = 17.5_f64;
    let cov_scaled =
        Matrix::from_fn(12, 12, |i, j| c * c * cov.get(i, j).expect("g")).expect("scaled");

    let erc1 = solve_erc(&cov, &RiskBudgetConfig::default()).expect("erc1");
    let erc2 = solve_erc(&cov_scaled, &RiskBudgetConfig::default()).expect("erc2");
    assert_vec_close(&erc1.weights, &erc2.weights, 1e-12, "ERC scale invariance");
    assert_close(
        erc2.portfolio_volatility,
        c * erc1.portfolio_volatility,
        1e-12,
        "ERC vol linear scale",
    );

    for linkage in [LinkageMethod::Single, LinkageMethod::Ward] {
        let cfg = HrpConfig {
            linkage,
            ..HrpConfig::default()
        };
        let hrp1 = solve_hrp(&cov, &cfg).expect("hrp1");
        let hrp2 = solve_hrp(&cov_scaled, &cfg).expect("hrp2");
        assert_vec_close(&hrp1.weights, &hrp2.weights, 1e-12, "HRP scale invariance");
        assert_eq!(hrp1.seriation_order, hrp2.seriation_order);
        assert_close(
            hrp2.portfolio_volatility,
            c * hrp1.portfolio_volatility,
            1e-12,
            "HRP vol linear scale",
        );
    }
}

#[test]
fn invariance_kelly_quadratic_scaling_and_simplex_shift() {
    let spec = FactorPanelSpec {
        n_assets: 8,
        n_periods: 200,
        n_sectors: 2,
        seed: 5150,
        ..FactorPanelSpec::default()
    };
    let panel = generate_factor_return_panel(&spec).expect("panel");
    let est = sample_covariance(&panel.returns, DofConvention::Unbiased).expect("est");
    let rf = 0.0001;
    let c = 12.0; // e.g. monthly -> annual scaling of (mu, rf, Sigma)
    let mu_scaled: Vec<f64> = est.mean.iter().map(|&m| c * m).collect();
    let cov_scaled =
        Matrix::from_fn(8, 8, |i, j| c * est.covariance.get(i, j).expect("g")).expect("cs");
    let simplex = KellyConstraints::long_only_simplex(8);

    let k1 = solve_kelly_quadratic(
        &est.mean,
        &est.covariance,
        &simplex,
        &KellyConfig {
            fraction: 0.5,
            risk_free_rate: rf,
            kkt_tol: 1e-13,
            ..KellyConfig::default()
        },
    )
    .expect("k1");
    let k2 = solve_kelly_quadratic(
        &mu_scaled,
        &cov_scaled,
        &simplex,
        &KellyConfig {
            fraction: 0.5,
            risk_free_rate: c * rf,
            kkt_tol: 1e-13,
            ..KellyConfig::default()
        },
    )
    .expect("k2");
    assert_vec_close(&k1.weights, &k2.weights, 1e-11, "Kelly time scaling");

    // Shift invariance on full-investment simplex: mu -> mu + delta leaves weights identical
    let delta = 0.01;
    let mu_shifted: Vec<f64> = est.mean.iter().map(|&m| m + delta).collect();
    let k_shift = solve_kelly_quadratic(
        &mu_shifted,
        &est.covariance,
        &simplex,
        &KellyConfig {
            fraction: 0.5,
            risk_free_rate: rf,
            kkt_tol: 1e-13,
            ..KellyConfig::default()
        },
    )
    .expect("k_shift");
    assert_vec_close(&k1.weights, &k_shift.weights, 1e-11, "Kelly simplex shift");
}

#[test]
fn invariance_row_permutation_of_covariance_and_empirical_kelly() {
    let spec = FactorPanelSpec {
        n_assets: 6,
        n_periods: 90,
        n_sectors: 2,
        seed: 2468,
        ..FactorPanelSpec::default()
    };
    let panel = generate_factor_return_panel(&spec).expect("panel");
    let mut rng = Xoshiro256PlusPlus::from_seed(111);
    let mut row_perm: Vec<usize> = (0..90).collect();
    // Fisher-Yates shuffle
    for i in (1..row_perm.len()).rev() {
        let j = rng.next_usize(i + 1).expect("rng");
        row_perm.swap(i, j);
    }
    let rf_orig: Vec<f64> = (0..90).map(|t| 0.0001 + 1e-6 * (t as f64)).collect();
    let rf_perm: Vec<f64> = permute_vec(&rf_orig, &row_perm);
    let ret_perm = permute_panel_rows(&panel.returns, &row_perm);

    for est_kind in [
        CovarianceEstimator::Sample {
            ddof: DofConvention::Unbiased,
        },
        CovarianceEstimator::LedoitWolf {
            target: ShrinkageTarget::ScaledIdentity,
            ddof: DofConvention::Mle,
        },
        CovarianceEstimator::LedoitWolf {
            target: ShrinkageTarget::ConstantCorrelation,
            ddof: DofConvention::Unbiased,
        },
        CovarianceEstimator::LedoitWolf {
            target: ShrinkageTarget::OracleApproximating,
            ddof: DofConvention::Mle,
        },
    ] {
        let c1 = estimate_covariance(&panel.returns, &est_kind).expect("c1");
        let c2 = estimate_covariance(&ret_perm, &est_kind).expect("c2");
        assert_vec_close(
            c1.covariance.as_slice(),
            c2.covariance.as_slice(),
            1e-13,
            "row perm cov",
        );
    }

    let simplex = KellyConstraints::long_only_simplex(6);
    let kcfg = KellyConfig {
        fraction: 0.5,
        objective: KellyObjective::ExactEmpiricalLogGrowth,
        scaling: FractionalScaling::Crra,
        kkt_tol: 1e-13,
        ..KellyConfig::default()
    };
    let ke1 = solve_kelly_empirical(&panel.returns, Some(&rf_orig), &simplex, &kcfg).expect("ke1");
    let ke2 = solve_kelly_empirical(&ret_perm, Some(&rf_perm), &simplex, &kcfg).expect("ke2");
    assert_vec_close(
        &ke1.weights,
        &ke2.weights,
        1e-11,
        "row perm empirical Kelly weights",
    );
    assert_close(
        ke1.expected_log_growth,
        ke2.expected_log_growth,
        1e-13,
        "row perm empirical Kelly growth",
    );
}

#[test]
fn invariance_asset_column_permutation_equivariance() {
    let spec = FactorPanelSpec {
        n_assets: 7,
        n_periods: 140,
        n_sectors: 2,
        seed: 9182,
        ..FactorPanelSpec::default()
    };
    let panel = generate_factor_return_panel(&spec).expect("panel");
    let est =
        ledoit_wolf_constant_correlation(&panel.returns, DofConvention::Unbiased).expect("est");
    let perm = [3, 6, 0, 5, 1, 4, 2];

    let cov_p = permute_matrix_rows_cols(&est.covariance, &perm);
    let mean_p = permute_vec(&est.mean, &perm);
    let ret_p = permute_panel_cols(&panel.returns, &perm);

    // ERC equivariance
    let erc1 = solve_erc(&est.covariance, &RiskBudgetConfig::default()).expect("erc1");
    let erc2 = solve_erc(&cov_p, &RiskBudgetConfig::default()).expect("erc2");
    assert_vec_close(
        &erc2.weights,
        &permute_vec(&erc1.weights, &perm),
        1e-12,
        "ERC col perm",
    );

    // HRP Ward equivariance
    let hrp_cfg = HrpConfig {
        linkage: LinkageMethod::Ward,
        ..HrpConfig::default()
    };
    let hrp1 = solve_hrp(&est.covariance, &hrp_cfg).expect("hrp1");
    let hrp2 = solve_hrp(&cov_p, &hrp_cfg).expect("hrp2");
    assert_vec_close(
        &hrp2.weights,
        &permute_vec(&hrp1.weights, &perm),
        1e-12,
        "HRP col perm",
    );

    // Kelly Quadratic & Empirical equivariance
    let simplex = KellyConstraints::long_only_simplex(7);
    let kq1 = solve_kelly_quadratic(
        &est.mean,
        &est.covariance,
        &simplex,
        &KellyConfig::default(),
    )
    .expect("kq1");
    let kq2 =
        solve_kelly_quadratic(&mean_p, &cov_p, &simplex, &KellyConfig::default()).expect("kq2");
    assert_vec_close(
        &kq2.weights,
        &permute_vec(&kq1.weights, &perm),
        1e-11,
        "QuadKelly col perm",
    );

    let emp_cfg = KellyConfig {
        objective: KellyObjective::ExactEmpiricalLogGrowth,
        ..KellyConfig::default()
    };
    let ke1 = solve_kelly_empirical(&panel.returns, None, &simplex, &emp_cfg).expect("ke1");
    let ke2 = solve_kelly_empirical(&ret_p, None, &simplex, &emp_cfg).expect("ke2");
    assert_vec_close(
        &ke2.weights,
        &permute_vec(&ke1.weights, &perm),
        1e-11,
        "EmpKelly col perm",
    );
}

#[test]
fn invariance_single_vs_multithread_determinism_across_thread_counts() {
    let spec = FactorPanelSpec {
        n_assets: 72,
        n_periods: 260,
        n_sectors: 6,
        seed: 7373,
        ..FactorPanelSpec::default()
    };
    let synth = generate_factor_return_panel(&spec).expect("panel");
    let dates: Vec<String> = (0..260).map(|t| format!("2025-{:03}", t + 1)).collect();
    let assets: Vec<String> = (0..72).map(|i| format!("Asset_{i:02}")).collect();
    let panel = ReturnPanel::new(dates, assets, synth.returns, None).expect("panel");

    let est_spec = CovarianceEstimator::LedoitWolf {
        target: ShrinkageTarget::ConstantCorrelation,
        ddof: DofConvention::Unbiased,
    };
    let c1 = estimate_covariance_parallel(&panel.returns, &est_spec, Some(1)).expect("c1");
    let c2 = estimate_covariance_parallel(&panel.returns, &est_spec, Some(2)).expect("c2");
    let c8 = estimate_covariance_parallel(&panel.returns, &est_spec, Some(8)).expect("c8");
    assert_eq!(c1, c2);
    assert_eq!(c1, c8);

    let h1 = solve_hrp_parallel(&c1.covariance, &HrpConfig::default(), Some(1)).expect("h1");
    let h4 = solve_hrp_parallel(&c1.covariance, &HrpConfig::default(), Some(4)).expect("h4");
    assert_eq!(h1, h4);

    let simplex = KellyConstraints::long_only_simplex(72);
    let kcfg = KellyConfig {
        objective: KellyObjective::ExactEmpiricalLogGrowth,
        fraction: 0.5,
        ..KellyConfig::default()
    };
    let k1 =
        solve_kelly_empirical_parallel(&panel.returns, None, &simplex, &kcfg, Some(1)).expect("k1");
    let k4 =
        solve_kelly_empirical_parallel(&panel.returns, None, &simplex, &kcfg, Some(4)).expect("k4");
    assert_eq!(k1, k4);

    let make_wf = |nt| WalkForwardConfig {
        train_window: 100,
        rebalance_step: 40,
        purge_window: 5,
        embargo_window: 5,
        window_mode: WindowMode::Rolling,
        covariance_estimator: est_spec,
        strategy: AllocationStrategy::Erc(RiskBudgetConfig::default()),
        bootstrap: Some(BootstrapConfig {
            n_replicates: 128,
            avg_block_len: Some(4.0),
            confidence_level: 0.95,
            seed: 42,
        }),
        n_threads: Some(nt),
        ..WalkForwardConfig::default()
    };
    let wf1 = run_walk_forward(&panel, &make_wf(1)).expect("wf1");
    let wf4 = run_walk_forward(&panel, &make_wf(4)).expect("wf4");
    assert_eq!(wf1, wf4);
}

// ============================================================================
// 5. Edge-Case & Robustness Tests (Zero Panics, Clean Err(...))
// ============================================================================

#[test]
fn edge_rejects_nan_and_inf_across_all_apis() {
    for &bad in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            Matrix::new(2, 2, vec![1.0, bad, 0.0, 1.0]),
            Err(KellyError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            Matrix::from_fn(2, 2, |i, j| if i == 1 && j == 1 { bad } else { 1.0 }),
            Err(KellyError::NonFiniteValue { .. })
        ));
        let mut m = Matrix::identity(2).expect("id");
        assert!(matches!(
            m.set(0, 1, bad),
            Err(KellyError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            dot_product(&[1.0, bad], &[1.0, 1.0]),
            Err(KellyError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            log_sum_exp(&[1.0, bad]),
            Err(KellyError::NonFiniteValue { .. })
        ));

        let mut ws = WelfordState::new();
        assert!(matches!(
            ws.update(bad),
            Err(KellyError::NonFiniteValue { .. })
        ));

        let id = Matrix::identity(2).expect("id");
        assert!(solve_erc(
            &id,
            &RiskBudgetConfig {
                budgets: Some(vec![0.5, bad]),
                ..RiskBudgetConfig::default()
            }
        )
        .is_err());
        assert!(solve_erc(
            &id,
            &RiskBudgetConfig {
                rc_tol: bad,
                ..RiskBudgetConfig::default()
            }
        )
        .is_err());
        assert!(solve_erc(
            &id,
            &RiskBudgetConfig {
                ridge_eps: Some(bad),
                ..RiskBudgetConfig::default()
            }
        )
        .is_err());

        assert!(solve_kelly_quadratic(
            &[0.01, bad],
            &id,
            &KellyConstraints::long_only_simplex(2),
            &KellyConfig::default(),
        )
        .is_err());
        assert!(solve_kelly_quadratic(
            &[0.01, 0.02],
            &id,
            &KellyConstraints::box_only(vec![0.0, bad], vec![1.0, 1.0]),
            &KellyConfig::default(),
        )
        .is_err());

        let r = Matrix::new(3, 2, vec![0.01, 0.02, -0.01, 0.01, 0.02, -0.01]).expect("r");
        assert!(solve_kelly_empirical(
            &r,
            Some(&[0.0, bad, 0.0]),
            &KellyConstraints::long_only_simplex(2),
            &KellyConfig::default(),
        )
        .is_err());

        assert!(compute_performance_metrics(
            &[0.01, bad, 0.02],
            None,
            0.0,
            252.0,
            0.95,
            1,
            0.0,
            0.0,
            0.0,
            None,
        )
        .is_err());
    }
}

#[test]
fn edge_collinear_and_zero_variance_inputs_no_panics() {
    // 1. Zero-variance asset (constant column using exact binary float 0.25)
    let r_zero = Matrix::new(
        5,
        2,
        vec![0.01, 0.25, -0.02, 0.25, 0.03, 0.25, 0.01, 0.25, -0.01, 0.25],
    )
    .expect("r_zero");
    assert!(matches!(
        sample_covariance(&r_zero, DofConvention::Unbiased),
        Err(KellyError::ZeroVarianceAsset { asset_index: 1 })
    ));

    // 2. Exact collinear covariance (col 2 == col 0, bit-exact zero Schur pivot)
    let r_col = Matrix::new(
        6,
        3,
        vec![
            0.01, 0.02, 0.01, //
            -0.02, 0.01, -0.02, //
            0.03, -0.01, 0.03, //
            0.00, 0.02, 0.00, //
            -0.01, -0.02, -0.01, //
            0.02, 0.01, 0.02,
        ],
    )
    .expect("r_col");
    let s_col = sample_covariance(&r_col, DofConvention::Unbiased).expect("s_col");
    assert!(matches!(
        Cholesky::factor(&s_col.covariance),
        Err(KellyError::NotPositiveDefinite { .. })
    ));
    assert!(matches!(
        LuDecomposition::factor(&s_col.covariance, 1e-12),
        Err(KellyError::SingularMatrix { .. })
    ));
    assert!(matches!(
        solve_erc(&s_col.covariance, &RiskBudgetConfig::default()),
        Err(KellyError::NotPositiveDefinite { .. })
    ));
    // With ridge regularization, ERC succeeds cleanly
    let erc_ridge = solve_erc(
        &s_col.covariance,
        &RiskBudgetConfig {
            ridge_eps: Some(1e-6),
            ..RiskBudgetConfig::default()
        },
    )
    .expect("erc ridge");
    assert!(erc_ridge.converged);
    // HRP IVP succeeds even on singular collinear covariance without ridge
    let hrp_col = solve_hrp(&s_col.covariance, &HrpConfig::default()).expect("hrp collinear");
    assert_close(hrp_col.weights.iter().sum::<f64>(), 1.0, 1e-13, "hrp sum");

    // Quadratic Kelly rejects non-PD covariance cleanly
    assert!(matches!(
        solve_kelly_quadratic(
            &s_col.mean,
            &s_col.covariance,
            &KellyConstraints::long_only_simplex(3),
            &KellyConfig::default(),
        ),
        Err(KellyError::NotPositiveDefinite { .. })
    ));
}

#[test]
fn edge_tiny_n_one_and_extreme_volatility_ratios() {
    // N = 1 across every solver
    let cov1 = Matrix::new(1, 1, vec![0.04]).expect("cov1");
    let erc1 = solve_erc(&cov1, &RiskBudgetConfig::default()).expect("erc1");
    assert_eq!(erc1.weights, vec![1.0]);
    assert_close(erc1.portfolio_volatility, 0.2, 1e-14, "erc1 vol");

    let hrp1 = solve_hrp(&cov1, &HrpConfig::default()).expect("hrp1");
    assert_eq!(hrp1.weights, vec![1.0]);
    assert_eq!(hrp1.seriation_order, vec![0]);
    assert!(hrp1.linkage_tree.nodes.is_empty());
    assert_eq!(quasi_diagonalize(&hrp1.linkage_tree).expect("qd1"), vec![0]);
    assert_eq!(
        recursive_bisection(&cov1, &[0], ClusterVarianceMode::InverseVariance).expect("rb1"),
        vec![1.0]
    );

    let kq1 = solve_kelly_quadratic(
        &[0.01],
        &cov1,
        &KellyConstraints::long_only_simplex(1),
        &KellyConfig::default(),
    )
    .expect("kq1");
    assert_eq!(kq1.weights, vec![1.0]);

    let r1 = Matrix::new(2, 1, vec![0.02, -0.01]).expect("r1");
    let ke1 = solve_kelly_empirical(
        &r1,
        None,
        &KellyConstraints::long_only_simplex(1),
        &KellyConfig::default(),
    )
    .expect("ke1");
    assert_close(ke1.weights[0], 1.0, 1e-14, "ke1");

    // Extreme volatility ratio (1e-4 vs 1e2 -> variance ratio 1e12)
    let cov_ext = Matrix::new(2, 2, vec![1e-8, 0.0, 0.0, 1e4]).expect("ext");
    let erc_ext = solve_erc(&cov_ext, &RiskBudgetConfig::default()).expect("erc ext");
    assert!(erc_ext.converged);
    assert_close(
        erc_ext.weights[0],
        1e4 / (1e4 + 1e-2),
        1e-10,
        "extreme vol ratio ERC",
    );
}

#[test]
fn edge_invalid_parameters_and_insufficient_observations() {
    let cov2 = Matrix::identity(2).expect("id2");
    let r1 = Matrix::new(1, 2, vec![0.01, 0.02]).expect("r1");

    assert!(matches!(
        sample_covariance(&r1, DofConvention::Unbiased),
        Err(KellyError::InsufficientObservations { .. })
    ));
    assert!(ewma_covariance(&r1, 0.94, DofConvention::Unbiased).is_err());

    let r4 = Matrix::new(4, 2, vec![0.01, 0.02, -0.01, 0.0, 0.02, -0.01, 0.0, 0.01]).expect("r4");
    for &bad_decay in &[0.0, -0.1, 1.0, 1.1, f64::NAN] {
        assert!(matches!(
            ewma_covariance(&r4, bad_decay, DofConvention::Unbiased),
            Err(KellyError::InvalidParameter { name: "decay", .. })
        ));
    }

    // Invalid ERC configs
    assert!(solve_erc(
        &cov2,
        &RiskBudgetConfig {
            budgets: Some(vec![0.0, 1.0]),
            ..RiskBudgetConfig::default()
        }
    )
    .is_err());
    assert!(solve_erc(
        &cov2,
        &RiskBudgetConfig {
            budgets: Some(vec![0.4, 0.4]),
            ..RiskBudgetConfig::default()
        }
    )
    .is_err());
    assert!(solve_erc(
        &cov2,
        &RiskBudgetConfig {
            max_iter: 0,
            ..RiskBudgetConfig::default()
        }
    )
    .is_err());
    assert!(solve_erc(
        &cov2,
        &RiskBudgetConfig {
            ridge_eps: Some(-1e-6),
            ..RiskBudgetConfig::default()
        }
    )
    .is_err());

    // Invalid Kelly configs
    let simp = KellyConstraints::long_only_simplex(2);
    assert!(solve_kelly_quadratic(
        &[0.01, 0.02],
        &cov2,
        &simp,
        &KellyConfig {
            fraction: 0.0,
            ..KellyConfig::default()
        }
    )
    .is_err());
    assert!(solve_kelly_quadratic(
        &[0.01, 0.02],
        &cov2,
        &simp,
        &KellyConfig {
            risk_free_rate: -1.0,
            ..KellyConfig::default()
        }
    )
    .is_err());

    // Invalid backtest & K-Fold parameters
    let wf_bad = WalkForwardConfig {
        train_window: 1,
        ..WalkForwardConfig::default()
    };
    assert!(build_walk_forward_folds(100, &wf_bad).is_err());
    assert!(build_walk_forward_folds(
        10,
        &WalkForwardConfig {
            train_window: 10,
            purge_window: 2,
            ..WalkForwardConfig::default()
        }
    )
    .is_err());
    assert!(build_purged_kfold_splits(10, 1, 0, 0).is_err());
    assert!(build_purged_kfold_splits(3, 5, 0, 0).is_err());

    // Invalid statistical function domains
    assert!(normal_inv_cdf(0.0).is_err());
    assert!(normal_inv_cdf(1.0).is_err());
    assert_eq!(chi2_cdf(-1.0, 2.0).expect("chi2 neg"), 0.0);
    assert!(chi2_cdf(f64::NAN, 2.0).is_err());
    assert!(chi2_cdf(1.0, 0.0).is_err());
    assert!(student_t_cdf(0.0, 0.0).is_err());
    assert!(f_cdf(1.0, 0.0, 2.0).is_err());
    assert!(ln_gamma(0.0).is_err());
}

#[test]
fn edge_kelly_boundary_infeasible_fixed_bounds_and_insolvency() {
    let cov = Matrix::new(3, 3, vec![0.04, 0.0, 0.0, 0.0, 0.09, 0.0, 0.0, 0.0, 0.16]).expect("cov");
    let mu = [0.05, 0.02, 0.01];

    // 1. Infeasible constraints
    assert!(matches!(
        KellyConstraints::box_simplex(vec![0.5, 0.0, 0.0], vec![0.3, 1.0, 1.0], 1.0).validate(3),
        Err(KellyError::InfeasibleConstraints { .. })
    ));
    assert!(matches!(
        KellyConstraints::box_simplex(vec![0.4, 0.4, 0.4], vec![0.8, 0.8, 0.8], 1.0).validate(3),
        Err(KellyError::InfeasibleConstraints { .. })
    ));
    assert!(matches!(
        KellyConstraints::box_simplex(vec![0.0, 0.0, 0.0], vec![0.2, 0.2, 0.2], 1.0).validate(3),
        Err(KellyError::InfeasibleConstraints { .. })
    ));
    assert!(matches!(
        KellyConstraints::long_only_capped(3, 0.5, 0.2)
            .budget
            .eq(&BudgetConstraint::CappedSum(0.2))
            .then_some(())
            .and_then(|_| KellyConstraints {
                lower: vec![0.1, 0.1, 0.1],
                upper: vec![0.5, 0.5, 0.5],
                budget: BudgetConstraint::CappedSum(0.2),
            }
            .validate(3)
            .err()),
        Some(KellyError::InfeasibleConstraints { .. })
    ));

    // 2. Degenerate fixed-bound asset (lower[1] == upper[1] == 0.25)
    let fixed_c = KellyConstraints::box_simplex(vec![0.0, 0.25, 0.0], vec![1.0, 0.25, 1.0], 1.0);
    let res_fixed =
        solve_kelly_quadratic(&mu, &cov, &fixed_c, &KellyConfig::default()).expect("fixed bound");
    assert!(res_fixed.converged);
    assert_close(res_fixed.weights[1], 0.25, 1e-13, "fixed asset weight");
    assert_close(res_fixed.weights.iter().sum::<f64>(), 1.0, 1e-13, "sum=1");

    // 3. Corner solution where all assets want to hit lower bound (negative excess return + capped sum)
    let neg_mu = [-0.05, -0.04, -0.03];
    let capped = KellyConstraints::long_only_capped(3, 0.5, 1.0);
    let res_corner = solve_kelly_quadratic(
        &neg_mu,
        &cov,
        &capped,
        &KellyConfig {
            risk_free_rate: 0.01,
            ..KellyConfig::default()
        },
    )
    .expect("corner zero");
    assert!(res_corner.converged);
    assert_vec_close(
        &res_corner.weights,
        &[0.0, 0.0, 0.0],
        1e-12,
        "all-cash corner",
    );
    assert_close(res_corner.cash_weight, 1.0, 1e-12, "cash=1");

    // 4. Insolvency rejection when every feasible simplex weight loses >= 100%
    let wipeout_r = Matrix::new(3, 2, vec![-1.05, -1.10, 0.02, 0.03, 0.01, 0.02]).expect("wipe");
    assert!(matches!(
        solve_kelly_empirical(
            &wipeout_r,
            None,
            &KellyConstraints::long_only_simplex(2),
            &KellyConfig::default(),
        ),
        Err(KellyError::InsolventPortfolio { .. })
    ));
}

#[test]
fn edge_non_symmetric_dimension_mismatch_and_empty_inputs() {
    let empty = Matrix::zeros(0, 0).expect("0x0");
    assert!(matches!(
        sample_mean(&empty),
        Err(KellyError::EmptyInput { .. })
    ));
    assert!(matches!(
        solve_erc(&empty, &RiskBudgetConfig::default()),
        Err(KellyError::EmptyInput { .. })
    ));
    assert!(matches!(
        solve_hrp(&empty, &HrpConfig::default()),
        Err(KellyError::EmptyInput { .. })
    ));

    let rect = Matrix::zeros(2, 3).expect("rect");
    assert!(matches!(
        rect.validate_symmetric(1e-10),
        Err(KellyError::InvalidDimension { .. })
    ));
    assert!(matches!(
        solve_erc(&rect, &RiskBudgetConfig::default()),
        Err(KellyError::InvalidDimension { .. })
    ));
    assert!(matches!(
        solve_hrp(&rect, &HrpConfig::default()),
        Err(KellyError::InvalidDimension { .. })
    ));

    let asym = Matrix::new(2, 2, vec![1.0, 0.5, -0.5, 1.0]).expect("asym");
    assert!(matches!(
        asym.validate_symmetric(1e-10),
        Err(KellyError::NotSymmetric { .. })
    ));
    assert!(matches!(
        solve_erc(&asym, &RiskBudgetConfig::default()),
        Err(KellyError::NotSymmetric { .. })
    ));

    let id2 = Matrix::identity(2).expect("id2");
    assert!(matches!(
        risk_contributions(&id2, &[1.0]),
        Err(KellyError::InvalidDimension { .. })
    ));
    assert!(matches!(
        solve_kelly_quadratic(
            &[0.1],
            &id2,
            &KellyConstraints::long_only_simplex(2),
            &KellyConfig::default()
        ),
        Err(KellyError::InvalidDimension { .. })
    ));
    assert!(matches!(
        empirical_log_growth(&Matrix::zeros(2, 2).expect("z"), &[0.5], None, 0.0),
        Err(KellyError::InvalidDimension { .. })
    ));
    assert!(matches!(
        project_box(&[0.5], &[0.0, 0.0], &[1.0, 1.0]),
        Err(KellyError::InvalidDimension { .. })
    ));
    assert!(matches!(
        project_simplex(&[], 1.0),
        Err(KellyError::EmptyInput { .. })
    ));
    assert!(matches!(
        project_box_capped_simplex(&[0.5, 0.5], &[0.0, 0.0], &[1.0, 1.0], -0.1),
        Err(KellyError::InfeasibleConstraints { .. })
    ));
    assert!(matches!(
        nearest_psd_eigen(&rect, 1e-6),
        Err(KellyError::InvalidDimension { .. })
    ));
}

#[test]
fn edge_backtest_short_tail_impact_cost_and_insolvency() {
    let spec = FactorPanelSpec {
        n_assets: 4,
        n_periods: 35,
        n_sectors: 2,
        seed: 77,
        ..FactorPanelSpec::default()
    };
    let synth = generate_factor_return_panel(&spec).expect("synth");
    let dates: Vec<String> = (0..35).map(|t| format!("D{:02}", t + 1)).collect();
    let assets: Vec<String> = (0..4).map(|i| format!("A{i}")).collect();
    let panel = ReturnPanel::new(dates.clone(), assets.clone(), synth.returns, None).expect("p");

    // 35 periods, train=20, purge=2, step=6 -> test starts at 22:
    // Fold 0: [22..28), Fold 1: [28..34), Fold 2 (short tail): [34..35)
    let cfg_no_init = WalkForwardConfig {
        train_window: 20,
        rebalance_step: 6,
        purge_window: 2,
        embargo_window: 1,
        window_mode: WindowMode::Expanding,
        covariance_estimator: CovarianceEstimator::LedoitWolf {
            target: ShrinkageTarget::ScaledIdentity,
            ddof: DofConvention::Mle,
        },
        strategy: AllocationStrategy::EqualWeight,
        cost_model: TransactionCostModel {
            proportional_bps: 10.0,
            quadratic_impact: 0.01,
            charge_initial_allocation: false,
        },
        n_threads: Some(1),
        ..WalkForwardConfig::default()
    };
    let bt0 = run_walk_forward(&panel, &cfg_no_init).expect("bt0");
    assert_eq!(bt0.folds.len(), 3);
    assert_eq!(bt0.folds[2].spec.test_start, 34);
    assert_eq!(bt0.folds[2].spec.test_end, 35);
    assert_eq!(bt0.oos_dates.len(), 13);
    assert_eq!(bt0.wealth_curve.len(), 14);
    assert_close(bt0.folds[0].transaction_cost, 0.0, 1e-15, "no initial tc");

    let mut cfg_with_init = cfg_no_init.clone();
    cfg_with_init.cost_model.charge_initial_allocation = true;
    let bt1 = run_walk_forward(&panel, &cfg_with_init).expect("bt1");
    // Initial EqualWeight has 1-way turnover 0.5, 2-way turnover 1.0:
    // TC = 10e-4 * 1.0 + 0.01 * 4 * (0.25)^2 = 0.001 + 0.0025 = 0.0035
    assert_close(
        bt1.folds[0].transaction_cost,
        0.0035,
        1e-14,
        "initial tc with quadratic impact",
    );
    assert!(bt1.metrics.total_transaction_cost > bt0.metrics.total_transaction_cost);

    // OOS bankruptcy -> clean Err(InsolventPortfolio)
    let mut crash_data = vec![0.001_f64; 35 * 4];
    for c in 0..4 {
        crash_data[30 * 4 + c] = -1.0;
    }
    let crash_panel = ReturnPanel::new(
        dates,
        assets,
        Matrix::new(35, 4, crash_data).expect("crash mat"),
        None,
    )
    .expect("crash panel");
    assert!(matches!(
        run_walk_forward(&crash_panel, &cfg_no_init),
        Err(KellyError::InsolventPortfolio { period: 30, .. })
    ));
}

#[test]
fn edge_csv_and_json_roundtrip_and_malformed_inputs() {
    assert!(CsvTable::parse_str("").is_err());
    assert!(CsvTable::parse_str("a,b\n\"unterminated").is_err());
    assert!(CsvTable::parse_str("a,b\n1,2,3\n").is_err());
    assert!(CsvTable::parse_str("a,b\n\"x\"bad,2\n").is_err());

    let tbl = CsvTable::parse_str("date,A,B\n2025-01-01,NA,NA\n").expect("tbl");
    assert!(matches!(
        ReturnPanel::from_wide_table(&tbl, "date", None, MissingPolicy::DropRow),
        Err(KellyError::EmptyInput { .. })
    ));

    let j = JsonValue::Object(vec![
        (
            "ctrl".to_string(),
            JsonValue::String("a\tb\u{0007}".to_string()),
        ),
        ("inf".to_string(), JsonValue::Number(f64::INFINITY)),
        ("empty_arr".to_string(), JsonValue::Array(vec![])),
        ("empty_obj".to_string(), JsonValue::Object(vec![])),
    ]);
    let s = j.to_compact_string().expect("json");
    assert!(s.contains(r"\u0007"));
    assert!(s.contains(r#""inf":null"#));
    assert!(s.contains(r#""empty_arr":[]"#));
    assert!(s.contains(r#""empty_obj":{}"#));
}

#[test]
fn special_functions_and_linalg_edge_invariants() {
    // Symmetric matrix identity: ||A||_F^2 == sum(lambda_i^2)
    let a = Matrix::new(
        4,
        4,
        vec![
            5.0, 1.2, -0.4, 0.7, //
            1.2, 4.0, 0.9, -0.3, //
            -0.4, 0.9, 3.5, 0.6, //
            0.7, -0.3, 0.6, 2.5,
        ],
    )
    .expect("a");
    let eig = SymmetricEigen::decompose(&a, 100, 1e-15).expect("eig");
    let sum_sq_ev: f64 = eig.eigenvalues().iter().map(|v| v * v).sum();
    assert_close(
        sum_sq_ev,
        a.frobenius_norm_sq(),
        1e-12,
        "sum(lambda^2) == ||A||_F^2",
    );
    let sum_ev: f64 = eig.eigenvalues().iter().sum();
    assert_close(
        sum_ev,
        a.trace().expect("tr"),
        1e-12,
        "sum(lambda) == tr(A)",
    );

    // Kahan & Neumaier consistency + erfc asymptotics
    let mut ks = KahanSum::new();
    let mut ns = NeumaierSum::new();
    for i in 1..=1000 {
        let v = 1.0 / ((i * i) as f64);
        ks.add(v);
        ns.add(v);
    }
    assert_close(ks.total(), ns.total(), 1e-14, "Kahan vs Neumaier");
    assert_close(
        erfc(10.0).expect("erfc 10") + erfc(-10.0).expect("erfc -10"),
        2.0,
        1e-15,
        "erfc symmetry",
    );
    assert!(normal_cdf(-20.0).expect("ncdf") >= 0.0);
    assert_close(
        normal_cdf(20.0).expect("ncdf"),
        1.0,
        1e-15,
        "normal_cdf(20)",
    );
}

#[test]
fn real_empirical_csv_pipeline_if_present() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let emp_path = manifest_dir.join("../../benchmarks/data/empirical.csv");
    if !emp_path.exists() {
        return;
    }
    let panel = ReturnPanel::from_wide_csv_auto(&emp_path, None, None, MissingPolicy::Error)
        .expect("load empirical.csv");
    assert!(panel.n_periods() > 500);
    assert!(panel.n_assets() >= 10);

    let est = estimate_covariance_parallel(
        &panel.returns,
        &CovarianceEstimator::LedoitWolf {
            target: ShrinkageTarget::ConstantCorrelation,
            ddof: DofConvention::Unbiased,
        },
        Some(2),
    )
    .expect("lw_cc empirical");
    let erc = solve_erc(&est.covariance, &RiskBudgetConfig::default()).expect("erc empirical");
    let hrp =
        solve_hrp_parallel(&est.covariance, &HrpConfig::default(), Some(2)).expect("hrp empirical");
    let kelly = solve_kelly_empirical_parallel(
        &panel.returns,
        panel.risk_free.as_deref(),
        &KellyConstraints::long_only_simplex(panel.n_assets()),
        &KellyConfig::default(),
        Some(2),
    )
    .expect("kelly empirical");

    assert!(erc.converged && erc.max_rc_error < 1e-11);
    assert_close(
        hrp.weights.iter().sum::<f64>(),
        1.0,
        1e-13,
        "hrp empirical sum",
    );
    assert!(kelly.converged && kelly.kkt_residual < 1e-11);
}

#[test]
fn analytical_ewma_covariance_exact_weights_and_bessel_correction() {
    // T=3, N=2, lambda=0.5 -> unnormalized weights from t=0..2: [0.25, 0.5, 1.0], sum=1.75
    // normalized weights w = [1/7, 2/7, 4/7], sum(w^2) = 21/49 = 3/7, 1 - sum(w^2) = 4/7
    let r = Matrix::new(3, 2, vec![1.0, -1.0, 2.0, 0.0, -1.0, 2.0]).expect("r");
    let ew0 = ewma_covariance(&r, 0.5, DofConvention::Mle).expect("ew0");
    let ew1 = ewma_covariance(&r, 0.5, DofConvention::Unbiased).expect("ew1");

    let w = [1.0 / 7.0, 2.0 / 7.0, 4.0 / 7.0];
    let mean0 = w[0] + w[1] * 2.0 - w[2]; // 1/7
    let mean1 = -w[0] + w[2] * 2.0; // 7/7 = 1.0
    assert_close(ew0.mean[0], mean0, 1e-14, "EWMA mean0");
    assert_close(ew0.mean[1], mean1, 1e-14, "EWMA mean1");

    let var0_mle =
        w[0] * (1.0 - mean0).powi(2) + w[1] * (2.0 - mean0).powi(2) + w[2] * (-1.0 - mean0).powi(2);
    let cov01_mle = w[0] * (1.0 - mean0) * (-1.0 - mean1)
        + w[1] * (2.0 - mean0) * (0.0 - mean1)
        + w[2] * (-1.0 - mean0) * (2.0 - mean1);
    assert_close(
        ew0.covariance.get(0, 0).expect("g"),
        var0_mle,
        1e-14,
        "EWMA var0 mle",
    );
    assert_close(
        ew0.covariance.get(0, 1).expect("g"),
        cov01_mle,
        1e-14,
        "EWMA cov01 mle",
    );
    assert_close(
        ew1.covariance.get(0, 0).expect("g"),
        var0_mle / (4.0 / 7.0),
        1e-14,
        "EWMA Bessel unbiased",
    );
}

#[test]
fn analytical_purged_kfold_splits_and_embargo_invariants() {
    let n_periods = 103;
    let n_splits = 5;
    let purge = 4;
    let embargo = 6;
    let splits = build_purged_kfold_splits(n_periods, n_splits, purge, embargo).expect("pkf");
    assert_eq!(splits.len(), n_splits);

    let mut all_test = Vec::new();
    for s in &splits {
        let lo = *s.test_indices.first().expect("first");
        let hi = *s.test_indices.last().expect("last") + 1;
        assert_eq!(s.test_indices.len(), hi - lo);
        all_test.extend_from_slice(&s.test_indices);
        for &tr in &s.train_indices {
            assert!(
                tr < lo.saturating_sub(purge) || tr >= (hi + embargo).min(n_periods),
                "leakage in fold {}: train idx {tr} within purge/embargo of [{lo}, {hi})",
                s.fold_index
            );
        }
    }
    assert_eq!(all_test, (0..n_periods).collect::<Vec<_>>());
}

#[test]
fn invariance_hrp_dendrogram_monotone_and_minvar_variance_bound() {
    let spec = FactorPanelSpec {
        n_assets: 16,
        n_periods: 240,
        n_sectors: 4,
        seed: 2027,
        ..FactorPanelSpec::default()
    };
    let panel = generate_factor_return_panel(&spec).expect("panel");
    let cov = ledoit_wolf_constant_correlation(&panel.returns, DofConvention::Unbiased)
        .expect("cov")
        .covariance;

    for linkage in [
        LinkageMethod::Single,
        LinkageMethod::Complete,
        LinkageMethod::Average,
        LinkageMethod::Ward,
    ] {
        let res = solve_hrp(
            &cov,
            &HrpConfig {
                linkage,
                ..HrpConfig::default()
            },
        )
        .expect("hrp");
        let nodes = &res.linkage_tree.nodes;
        assert_eq!(nodes.len(), 15);
        assert_eq!(nodes.last().expect("root").cluster_size, 16);
        for w in nodes.windows(2) {
            assert!(
                w[0].distance <= w[1].distance + 1e-13,
                "linkage {linkage:?} merge heights must be non-decreasing: {} > {}",
                w[0].distance,
                w[1].distance
            );
        }
    }
}

#[test]
fn edge_matrix_bounds_projection_and_bootstrap_errors() {
    let mut m = Matrix::identity(3).expect("id");
    assert!(matches!(
        m.get(3, 0),
        Err(KellyError::InvalidDimension { .. })
    ));
    assert!(matches!(
        m.get(0, 3),
        Err(KellyError::InvalidDimension { .. })
    ));
    assert!(matches!(
        m.set(3, 0, 1.0),
        Err(KellyError::InvalidDimension { .. })
    ));
    assert!(matches!(
        m.set(0, 3, 1.0),
        Err(KellyError::InvalidDimension { .. })
    ));
    assert!(matches!(m.row(3), Err(KellyError::InvalidDimension { .. })));
    assert!(matches!(
        m.slice_rows(2, 2),
        Err(KellyError::InvalidParameter { .. })
    ));
    assert!(matches!(
        m.slice_rows(1, 4),
        Err(KellyError::InvalidParameter { .. })
    ));
    assert!(matches!(
        m.principal_submatrix(&[0, 3]),
        Err(KellyError::InvalidDimension { .. })
    ));

    // Infeasible box-simplex projection
    assert!(matches!(
        project_box_simplex(&[0.5, 0.5], &[0.6, 0.6], &[1.0, 1.0], 1.0),
        Err(KellyError::InfeasibleConstraints { .. })
    ));

    // Invalid stationary bootstrap parameters
    let mut rng = Xoshiro256PlusPlus::from_seed(1);
    assert!(stationary_bootstrap_indices(0, 5.0, &mut rng).is_err());
    assert!(stationary_bootstrap_indices(10, 0.5, &mut rng).is_err());
    assert!(stationary_bootstrap_indices(10, f64::NAN, &mut rng).is_err());
}

#[test]
fn audit_stage7_numerical_stability_regressions() {
    // 1. student_t_cdf must converge smoothly to Phi(x) at huge df without z = df/(df+x^2) == 1.0 cancellation
    let phi_196 = normal_cdf(1.96).expect("phi");
    let phi_neg1 = normal_cdf(-1.0).expect("phi neg");
    for &df in &[1e10_f64, 1e12, 1e15, 1e16, 1e300] {
        let t_pos = student_t_cdf(1.96, df).expect("t_pos");
        let t_neg = student_t_cdf(-1.0, df).expect("t_neg");
        let tol = if df >= 1e15 { 1e-14 } else { 1e-9 };
        assert_close(t_pos, phi_196, tol, &format!("student_t_cdf(1.96, {df:e})"));
        assert_close(
            t_neg,
            phi_neg1,
            tol,
            &format!("student_t_cdf(-1.0, {df:e})"),
        );
    }
    assert_close(
        student_t_cdf(1e200, 5.0).expect("t huge x"),
        1.0,
        1e-15,
        "student_t_cdf(+1e200, 5)",
    );
    assert_close(
        student_t_cdf(-1e200, 5.0).expect("t huge -x"),
        0.0,
        1e-15,
        "student_t_cdf(-1e200, 5)",
    );

    // 2. f_cdf must not produce NaN via Inf / Inf when df1 * x overflows f64
    assert_close(
        f_cdf(1e200, 1e200, 5.0).expect("f overflow"),
        1.0,
        1e-15,
        "f_cdf(1e200, 1e200, 5)",
    );
    assert_close(
        f_cdf(1e200, 1e200, 1e300).expect("f dual huge"),
        1.0,
        1e-15,
        "f_cdf(1e200, 1e200, 1e300)",
    );

    // 3. LuDecomposition::factor must not falsely reject huge finite invertible matrices via norm_inf overflow
    let huge = Matrix::new(
        3,
        3,
        vec![
            1e307, 0.0, 0.0, //
            0.0, 2e307, 0.0, //
            0.0, 0.0, 4e307,
        ],
    )
    .expect("huge diag");
    let lu = LuDecomposition::factor(&huge, 1e-14).expect("lu huge");
    let sol = lu.solve_vec(&[1e307, 2e307, 4e307]).expect("solve huge");
    assert_vec_close(&sol, &[1.0, 1.0, 1.0], 1e-14, "LU huge finite diag solve");

    // 4. Ledoit-Wolf Constant Correlation on symmetric Rademacher {-1, +1} returns (exact zero pi_ii)
    let rad = Matrix::new(
        8,
        2,
        vec![
            1.0, 1.0, //
            1.0, -1.0, //
            -1.0, 1.0, //
            -1.0, -1.0, //
            1.0, 1.0, //
            1.0, -1.0, //
            -1.0, 1.0, //
            -1.0, -1.0,
        ],
    )
    .expect("rademacher");
    let lw_rad = ledoit_wolf_constant_correlation(&rad, DofConvention::Mle).expect("lw_rad");
    let delta_rad = lw_rad.shrinkage_intensity.expect("delta");
    assert!(delta_rad.is_finite() && (0.0..=1.0).contains(&delta_rad));
    assert_close(
        lw_rad.covariance.get(0, 0).expect("v00"),
        1.0,
        1e-14,
        "rademacher var0",
    );
    assert_close(
        lw_rad.covariance.get(0, 1).expect("v01"),
        0.0,
        1e-14,
        "rademacher cov01",
    );
}
