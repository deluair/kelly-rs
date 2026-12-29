//! Comprehensive mathematical verification and invariant tests for `kelly-core`.

use std::path::Path;

use kelly_core::backtest::{
    build_purged_kfold_splits, build_walk_forward_folds, compute_performance_metrics,
    run_walk_forward, AllocationStrategy, BootstrapConfig, TransactionCostModel, WalkForwardConfig,
    WindowMode,
};
use kelly_core::covariance::{
    covariance_to_correlation, ewma_covariance, ledoit_wolf_constant_correlation,
    ledoit_wolf_identity, oas_covariance, sample_covariance, sample_mean, CovarianceEstimator,
    DofConvention, ShrinkageTarget,
};
use kelly_core::erc::{
    risk_contributions, solve_erc, solve_erc_ccd, solve_erc_newton, ErcSolverMethod,
    RiskBudgetConfig,
};
use kelly_core::hrp::{
    correlation_distance_matrix, hierarchical_clustering, quasi_diagonalize, recursive_bisection,
    solve_hrp, ClusterVarianceMode, DistanceMetric, HrpConfig, LinkageMethod,
};
use kelly_core::io::{CsvTable, JsonValue, MissingPolicy, ReturnPanel};
use kelly_core::kelly::{
    empirical_log_growth, solve_kelly_empirical, solve_kelly_quadratic, FractionalScaling,
    KellyConfig, KellyConstraints, KellyObjective,
};
use kelly_core::linalg::{
    chi2_cdf, dot_product, erfc, f_cdf, ln_gamma, log_sum_exp, nearest_psd_eigen, normal_cdf,
    normal_inv_cdf, project_box, project_box_capped_simplex, project_box_simplex, project_simplex,
    student_t_cdf, Cholesky, KahanSum, LuDecomposition, Matrix, NeumaierSum, SymmetricEigen,
    WelfordState,
};
use kelly_core::rng::{
    generate_factor_return_panel, stationary_bootstrap_indices, FactorPanelSpec,
    Xoshiro256PlusPlus, Xoshiro256StarStar,
};
use kelly_core::KellyError;

fn assert_close(a: f64, b: f64, tol: f64, label: &str) {
    assert!(
        (a - b).abs() <= tol,
        "{label}: expected {b:.15e}, got {a:.15e} (|diff| = {:.3e} > tol {tol:.3e})",
        (a - b).abs()
    );
}

#[test]
fn linalg_accumulators_and_matrix_ops() {
    // Neumaier preserves 1.0 even when cancelled across 1e16
    let mut ns = NeumaierSum::new();
    ns.add(1.0);
    ns.add(1e16);
    ns.add(1.0);
    ns.add(-1e16);
    assert_close(ns.total(), 2.0, 1e-12, "NeumaierSum cancellation");

    let mut ks = KahanSum::new();
    for _ in 0..10_000 {
        ks.add(0.1);
    }
    assert_close(ks.total(), 1000.0, 1e-11, "KahanSum 10k x 0.1");

    // Welford on huge shifted series
    let mut ws = WelfordState::new();
    for &x in &[1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0] {
        ws.update(x).expect("finite");
    }
    assert_close(ws.mean().expect("mean"), 1e9 + 2.5, 1e-9, "Welford mean");
    assert_close(
        ws.variance(1).expect("var1"),
        5.0 / 3.0,
        1e-12,
        "Welford var ddof=1",
    );
    assert_close(
        ws.variance(0).expect("var0"),
        1.25,
        1e-12,
        "Welford var ddof=0",
    );

    // log_sum_exp overflow/underflow safety
    assert_close(
        log_sum_exp(&[1000.0, 1000.0]).expect("lse high"),
        1000.0 + std::f64::consts::LN_2,
        1e-12,
        "lse high",
    );
    assert_close(
        log_sum_exp(&[-1000.0, -1000.0]).expect("lse low"),
        -1000.0 + std::f64::consts::LN_2,
        1e-12,
        "lse low",
    );

    // Cholesky & LU & Jacobi Eigen on SPD matrix
    let a = Matrix::new(3, 3, vec![4.0, 1.2, -0.5, 1.2, 3.0, 0.8, -0.5, 0.8, 2.5]).expect("mat");
    let rhs = vec![1.0, -2.0, 3.0];

    let chol = Cholesky::factor(&a).expect("chol");
    let x_chol = chol.solve_vec(&rhs).expect("chol solve");
    let ax = a.mat_vec(&x_chol).expect("mat_vec");
    for i in 0..3 {
        assert_close(ax[i], rhs[i], 1e-13, "Cholesky solve residual");
    }

    let lu = LuDecomposition::factor(&a, 1e-14).expect("lu");
    let x_lu = lu.solve_vec(&rhs).expect("lu solve");
    for i in 0..3 {
        assert_close(x_lu[i], x_chol[i], 1e-13, "LU vs Cholesky");
    }
    assert_close(
        lu.det().ln(),
        chol.log_det(),
        1e-13,
        "LU det vs Cholesky log_det",
    );

    // LU pivoting on zero-diagonal non-singular matrix
    let p_mat = Matrix::new(3, 3, vec![0.0, 2.0, 1.0, 1.0, -2.0, -3.0, -1.0, 1.0, 2.0]).expect("p");
    let lu_p = LuDecomposition::factor(&p_mat, 1e-14).expect("lu_p");
    let b_p = vec![-8.0, 0.0, 3.0];
    let x_p = lu_p.solve_vec(&b_p).expect("x_p");
    let r_p = p_mat.mat_vec(&x_p).expect("r_p");
    for i in 0..3 {
        assert_close(r_p[i], b_p[i], 1e-13, "LU partial pivot solve");
    }

    // Jacobi eigendecomposition: Q * diag(lambda) * Q^T == A, Q^T Q == I
    let eig = SymmetricEigen::decompose(&a, 100, 1e-15).expect("eigen");
    let ev = eig.eigenvalues();
    assert!(ev[0] >= ev[1] && ev[1] >= ev[2] && ev[2] > 0.0);
    let q = eig.eigenvectors();
    let qt = q.transpose().expect("qt");
    let qtq = qt.mat_mul(q).expect("qtq");
    for i in 0..3 {
        for j in 0..3 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert_close(qtq.get(i, j).expect("g"), expected, 1e-13, "Q^T Q == I");
        }
    }
    let q_lam = Matrix::from_fn(3, 3, |i, j| q.get(i, j).expect("g") * ev[j]).expect("qlam");
    let recon = q_lam.mat_mul(&qt).expect("recon");
    for i in 0..3 {
        for j in 0..3 {
            assert_close(
                recon.get(i, j).expect("g"),
                a.get(i, j).expect("g"),
                1e-13,
                "Eigen reconstruction",
            );
        }
    }
    assert_close(
        ev.iter().map(|v| v.ln()).sum::<f64>(),
        chol.log_det(),
        1e-13,
        "sum ln(lambda) == log_det",
    );

    // Indefinite matrix -> nearest_psd_eigen makes it strictly PD
    let indef = Matrix::new(2, 2, vec![1.0, 2.0, 2.0, 1.0]).expect("indef");
    assert!(matches!(
        Cholesky::factor(&indef),
        Err(KellyError::NotPositiveDefinite { .. })
    ));
    let psd = nearest_psd_eigen(&indef, 1e-4).expect("psd");
    let eig_psd = SymmetricEigen::decompose(&psd, 50, 1e-14).expect("eig psd");
    assert!(eig_psd.eigenvalues()[1] >= 1e-4 - 1e-12);
}

#[test]
fn linalg_projections_and_special_functions() {
    // Box projection
    let b = project_box(&[-1.0, 0.5, 2.0], &[0.0, 0.0, 0.0], &[1.0, 1.0, 1.0]).expect("box");
    assert_eq!(b, vec![0.0, 0.5, 1.0]);

    // Simplex projection
    let s = project_simplex(&[0.9, 0.2, -0.5, 0.4], 1.0).expect("simplex");
    assert_close(s.iter().sum::<f64>(), 1.0, 1e-14, "simplex sum");
    assert!(s.iter().all(|&v| v >= 0.0));

    // Box-constrained simplex KKT check on heterogeneous bounds including a fixed bound l_i == u_i
    let z = vec![0.7, -0.2, 0.4, 1.3, 0.1, 0.55];
    let lower = vec![0.05, 0.10, 0.0, 0.0, 0.15, 0.0];
    let upper = vec![0.30, 0.10, 0.5, 0.4, 0.50, 0.35];
    let target = 1.0;
    let (w, lam) = project_box_simplex(&z, &lower, &upper, target).expect("box_simplex");
    assert_close(w.iter().sum::<f64>(), target, 1e-14, "box_simplex sum");
    for i in 0..z.len() {
        let expected = (z[i] - lam).clamp(lower[i], upper[i]);
        assert_close(w[i], expected, 1e-14, "box_simplex KKT");
    }

    // Capped simplex inactive & active
    let (w_inact, lam_inact) =
        project_box_capped_simplex(&[0.2, 0.3], &[0.0, 0.0], &[1.0, 1.0], 1.0).expect("inact");
    assert_close(lam_inact, 0.0, 1e-15, "capped inactive lambda");
    assert_eq!(w_inact, vec![0.2, 0.3]);

    let (w_act, lam_act) =
        project_box_capped_simplex(&[0.8, 0.7], &[0.0, 0.0], &[1.0, 1.0], 1.0).expect("act");
    assert!(lam_act > 0.0);
    assert_close(w_act.iter().sum::<f64>(), 1.0, 1e-14, "capped active sum");
    assert_close(w_act[0], 0.55, 1e-14, "capped active w[0]");
    assert_close(w_act[1], 0.45, 1e-14, "capped active w[1]");

    // Special functions accuracy (< 1e-14)
    assert_close(erfc(0.0).expect("erfc0"), 1.0, 1e-15, "erfc(0)");
    assert_close(normal_cdf(0.0).expect("phi0"), 0.5, 1e-15, "Phi(0)");
    assert_close(
        normal_cdf(1.959_963_984_540_054).expect("phi975"),
        0.975,
        1e-14,
        "Phi(1.96)",
    );
    for &p in &[
        1e-10,
        1e-6,
        0.001,
        0.025,
        0.25,
        0.5,
        0.75,
        0.975,
        0.999,
        1.0 - 1e-10,
    ] {
        let x = normal_inv_cdf(p).expect("inv_cdf");
        let p_back = normal_cdf(x).expect("cdf_back");
        assert_close(p_back, p, 1e-14, "normal_cdf(normal_inv_cdf(p))");
    }
    assert_close(
        ln_gamma(5.0).expect("lg5"),
        24.0_f64.ln(),
        1e-14,
        "ln_gamma(5)",
    );
    assert_close(
        chi2_cdf(2.0, 2.0).expect("chi2"),
        1.0 - (-1.0_f64).exp(),
        1e-14,
        "chi2(df=2) exact",
    );
    // Cauchy (t with df=1): F(1) = 0.75
    assert_close(
        student_t_cdf(1.0, 1.0).expect("t1"),
        0.75,
        1e-14,
        "t(df=1) at 1",
    );
    assert_close(
        student_t_cdf(-1.5, 5.0).expect("t-") + student_t_cdf(1.5, 5.0).expect("t+"),
        1.0,
        1e-14,
        "t symmetry",
    );
    // F(1; d, d) == 0.5 by symmetry
    assert_close(
        f_cdf(1.0, 6.0, 6.0).expect("f_sym"),
        0.5,
        1e-14,
        "F(1; 6, 6)",
    );
}

#[test]
fn rng_samplers_and_factor_panel() {
    let mut rng = Xoshiro256PlusPlus::from_seed(12345);
    let mut star = Xoshiro256StarStar::from_seed(12345);
    assert_ne!(rng.next_u64(), 0);
    assert_ne!(star.next_u64(), 0);

    // Check Gamma(3, 2) mean = 6, Beta(2, 5) mean = 2/7, Dirichlet sum = 1, Student-t(5) finite
    let n_mc = 20_000;
    let mut g_sum = 0.0;
    let mut b_sum = 0.0;
    for _ in 0..n_mc {
        g_sum += rng.next_gamma(3.0, 2.0).expect("gamma");
        b_sum += rng.next_beta(2.0, 5.0).expect("beta");
    }
    assert_close(g_sum / n_mc as f64, 6.0, 0.15, "Gamma sample mean");
    assert_close(b_sum / n_mc as f64, 2.0 / 7.0, 0.02, "Beta sample mean");

    let dir = rng
        .next_dirichlet(&[1.0, 2.0, 3.0, 4.0])
        .expect("dirichlet");
    assert_close(dir.iter().sum::<f64>(), 1.0, 1e-14, "Dirichlet sum");
    assert!(rng.next_student_t(5.0).expect("t").is_finite());

    // Factor panel properties
    let spec = FactorPanelSpec::default();
    let panel = generate_factor_return_panel(&spec).expect("factor panel");
    assert_eq!(panel.returns.nrows(), 756);
    assert_eq!(panel.returns.ncols(), 30);
    assert!(Cholesky::factor(&panel.population_covariance).is_ok());
    let (pop_corr, _) = covariance_to_correlation(&panel.population_covariance).expect("corr");
    // Assets 0 and 5 are in sector 0 (intra = 0.60); assets 0 and 1 are in different sectors (inter = 0.15)
    assert_close(
        pop_corr.get(0, 5).expect("c05"),
        0.60,
        1e-14,
        "intra sector corr",
    );
    assert_close(
        pop_corr.get(0, 1).expect("c01"),
        0.15,
        1e-14,
        "inter sector corr",
    );

    // Stationary bootstrap determinism
    let mut r1 = Xoshiro256PlusPlus::from_seed(99);
    let mut r2 = Xoshiro256PlusPlus::from_seed(99);
    let i1 = stationary_bootstrap_indices(100, 5.0, &mut r1).expect("sb1");
    let i2 = stationary_bootstrap_indices(100, 5.0, &mut r2).expect("sb2");
    assert_eq!(i1, i2);
    assert!(i1.iter().all(|&idx| idx < 100));
}

#[test]
fn io_csv_panel_and_json() {
    let csv_text = "\u{FEFF}date,\"Asset, A\",Asset_B,rf\r\n\
                    2024-01-01,0.01,0.02,0.001\r\n\
                    2024-01-02,-0.01,NA,0.001\r\n\
                    2024-01-03,0.03,0.04,0.001\r\n";
    let table = CsvTable::parse_str(csv_text).expect("parse csv");
    assert_eq!(table.headers, vec!["date", "Asset, A", "Asset_B", "rf"]);
    assert_eq!(table.nrows(), 3);

    // Round-trip CSV serialization
    let roundtrip = CsvTable::parse_str(&table.to_csv_string()).expect("roundtrip");
    assert_eq!(table, roundtrip);

    // Missing policies
    assert!(
        ReturnPanel::from_wide_table(&table, "date", Some("rf"), MissingPolicy::Error).is_err()
    );

    let p_row = ReturnPanel::from_wide_table(&table, "date", Some("rf"), MissingPolicy::DropRow)
        .expect("drop row");
    assert_eq!(p_row.n_periods(), 2);
    assert_eq!(p_row.n_assets(), 2);
    assert_eq!(p_row.dates, vec!["2024-01-01", "2024-01-03"]);

    let p_col = ReturnPanel::from_wide_table(&table, "date", Some("rf"), MissingPolicy::DropColumn)
        .expect("drop col");
    assert_eq!(p_col.n_periods(), 3);
    assert_eq!(p_col.n_assets(), 1);
    assert_eq!(p_col.assets, vec!["Asset, A"]);

    let sliced = p_col.slice_rows(1, 3).expect("slice");
    assert_eq!(sliced.n_periods(), 2);
    assert_eq!(sliced.dates, vec!["2024-01-02", "2024-01-03"]);

    // JSON serialization
    let j = JsonValue::Object(vec![
        (
            "name".to_string(),
            JsonValue::String("kelly \"core\"\nline2".to_string()),
        ),
        ("ok".to_string(), JsonValue::Bool(true)),
        ("nan".to_string(), JsonValue::Number(f64::NAN)),
        ("neg_zero".to_string(), JsonValue::Number(-0.0)),
        (
            "arr".to_string(),
            JsonValue::Array(vec![JsonValue::Number(1.5), JsonValue::Null]),
        ),
    ]);
    let compact = j.to_compact_string().expect("compact json");
    assert_eq!(
        compact,
        r#"{"name":"kelly \"core\"\nline2","ok":true,"nan":null,"neg_zero":0,"arr":[1.5,null]}"#
    );
    let pretty = j.to_pretty_string(2).expect("pretty json");
    assert!(pretty.contains('\n'));
}

#[test]
fn covariance_exact_formulas_and_shrinkage_identities() {
    let spec = FactorPanelSpec {
        n_assets: 12,
        n_periods: 120,
        n_sectors: 3,
        seed: 777,
        ..FactorPanelSpec::default()
    };
    let panel = generate_factor_return_panel(&spec).expect("panel");
    let r = &panel.returns;
    let t = r.nrows();
    let n = r.ncols();

    // Sample covariance ddof=1 vs ddof=0
    let s1 = sample_covariance(r, DofConvention::Unbiased).expect("s1");
    let s0 = sample_covariance(r, DofConvention::Mle).expect("s0");
    let ratio = (t - 1) as f64 / (t as f64);
    for i in 0..n {
        for j in 0..n {
            assert_close(
                s0.covariance.get(i, j).expect("g"),
                s1.covariance.get(i, j).expect("g") * ratio,
                1e-15,
                "S(0) == ((T-1)/T) S(1)",
            );
        }
    }

    // EWMA -> Sample(Unbiased) as decay -> 1^-
    let ew_lim = ewma_covariance(r, 1.0 - 1e-8, DofConvention::Unbiased).expect("ewma limit");
    for i in 0..n {
        for j in 0..n {
            assert_close(
                ew_lim.covariance.get(i, j).expect("g"),
                s1.covariance.get(i, j).expect("g"),
                1e-9,
                "EWMA limit as lambda -> 1",
            );
        }
    }

    // Direct naive verification of Ledoit-Wolf Identity (2004a, ddof=0)
    let lw_id = ledoit_wolf_identity(r, DofConvention::Mle).expect("lw_id");
    let mean = sample_mean(r).expect("mean");
    let mut b_naive = 0.0_f64;
    for k in 0..t {
        let mut xk = vec![0.0; n];
        for i in 0..n {
            xk[i] = r.get(k, i).expect("g") - mean[i];
        }
        let mut frob = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                let d = xk[i] * xk[j] - s0.covariance.get(i, j).expect("g");
                frob += d * d;
            }
        }
        b_naive += frob;
    }
    b_naive /= (n as f64) * (t as f64) * (t as f64);
    let m_tr = s0.covariance.trace().expect("tr") / (n as f64);
    let mut d_naive = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let diff = s0.covariance.get(i, j).expect("g") - if i == j { m_tr } else { 0.0 };
            d_naive += diff * diff;
        }
    }
    d_naive /= n as f64;
    let delta_expected = (b_naive.min(d_naive) / d_naive).clamp(0.0, 1.0);
    assert_close(
        lw_id.shrinkage_intensity.expect("delta"),
        delta_expected,
        1e-13,
        "LW-Identity delta vs naive O(T N^2)",
    );

    // Direct naive verification of Ledoit-Wolf Constant Correlation (2004b, ddof=1)
    let lw_cc = ledoit_wolf_constant_correlation(r, DofConvention::Unbiased).expect("lw_cc");
    let t_div = (t - 1) as f64;
    let f_cc = lw_cc.target_matrix.as_ref().expect("target");
    let mut pi_naive = 0.0_f64;
    let mut rho_diag_naive = 0.0_f64;
    let mut rho_off_naive = 0.0_f64;
    let mut gamma_naive = 0.0_f64;
    let mut r_bar_sum = 0.0_f64;
    for i in 0..n {
        for j in (i + 1)..n {
            r_bar_sum += s1.correlation.get(i, j).expect("g");
        }
    }
    let r_bar = 2.0 * r_bar_sum / ((n * (n - 1)) as f64);
    for i in 0..n {
        for j in 0..n {
            let sij = s1.covariance.get(i, j).expect("g");
            let sii = s1.covariance.get(i, i).expect("g");
            let sjj = s1.covariance.get(j, j).expect("g");
            let diff_f = f_cc.get(i, j).expect("g") - sij;
            gamma_naive += diff_f * diff_f;

            let mut pi_ij = 0.0_f64;
            let mut th_ii = 0.0_f64;
            let mut th_jj = 0.0_f64;
            for k in 0..t {
                let xki = r.get(k, i).expect("g") - mean[i];
                let xkj = r.get(k, j).expect("g") - mean[j];
                let e_ij = xki * xkj - sij;
                pi_ij += e_ij * e_ij;
                th_ii += (xki * xki - sii) * e_ij;
                th_jj += (xkj * xkj - sjj) * e_ij;
            }
            pi_ij /= t_div;
            th_ii /= t_div;
            th_jj /= t_div;
            pi_naive += pi_ij;
            if i == j {
                rho_diag_naive += pi_ij;
            } else {
                rho_off_naive += (sjj / sii).sqrt() * th_ii + (sii / sjj).sqrt() * th_jj;
            }
        }
    }
    let rho_naive = rho_diag_naive + 0.5 * r_bar * rho_off_naive;
    let delta_cc_expected = (((pi_naive - rho_naive) / gamma_naive) / t_div).clamp(0.0, 1.0);
    assert_close(
        lw_cc.shrinkage_intensity.expect("delta_cc"),
        delta_cc_expected,
        1e-13,
        "LW-CC delta vs naive O(T N^2)",
    );

    // OAS validity
    let oas = oas_covariance(r).expect("oas");
    let d_oas = oas.shrinkage_intensity.expect("oas delta");
    assert!((0.0..=1.0).contains(&d_oas));
    assert!(Cholesky::factor(&oas.covariance).is_ok());
}

#[test]
fn erc_analytical_theorems_and_solver_agreement() {
    // 1. N = 2 closed-form: w_i = (1/sigma_i) / sum(1/sigma_j), independent of rho
    let s1 = 0.15_f64;
    let s2 = 0.35_f64;
    let w1_exact = (1.0 / s1) / (1.0 / s1 + 1.0 / s2);
    let w2_exact = 1.0 - w1_exact;
    for &rho in &[-0.7, 0.0, 0.5, 0.9] {
        let cov =
            Matrix::new(2, 2, vec![s1 * s1, rho * s1 * s2, rho * s1 * s2, s2 * s2]).expect("2x2");
        let res = solve_erc(&cov, &RiskBudgetConfig::default()).expect("erc 2x2");
        assert!(res.converged);
        assert_close(res.weights[0], w1_exact, 1e-13, "2-asset ERC w[0]");
        assert_close(res.weights[1], w2_exact, 1e-13, "2-asset ERC w[1]");
        assert_close(
            res.relative_risk_contributions[0],
            0.5,
            1e-13,
            "2-asset RC[0]",
        );
    }

    // 2. General N equicorrelated closed-form theorem
    let vols = [0.08, 0.12, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40];
    let n = vols.len();
    let rho = 0.35;
    let eq_cov = Matrix::from_fn(n, n, |i, j| {
        if i == j {
            vols[i] * vols[i]
        } else {
            rho * vols[i] * vols[j]
        }
    })
    .expect("eq_cov");
    let inv_sum: f64 = vols.iter().map(|&v| 1.0 / v).sum();
    let res_eq = solve_erc(&eq_cov, &RiskBudgetConfig::default()).expect("erc eq");
    assert!(res_eq.converged);
    for (i, &vol) in vols.iter().enumerate() {
        assert_close(
            res_eq.weights[i],
            (1.0 / vol) / inv_sum,
            1e-13,
            "Equicorrelated ERC weight",
        );
    }

    // 3. 30-asset panel: CCD vs DampedNewton vs Hybrid agreement + Maillard vol ordering + general risk budgets
    let panel = generate_factor_return_panel(&FactorPanelSpec::default()).expect("panel");
    let est =
        ledoit_wolf_constant_correlation(&panel.returns, DofConvention::Unbiased).expect("lw_cc");
    let cov = &est.covariance;
    let budgets_erc = vec![1.0 / 30.0; 30];

    let cfg = RiskBudgetConfig {
        method: ErcSolverMethod::Hybrid { ccd_warm_sweeps: 5 },
        ..RiskBudgetConfig::default()
    };
    let res_hybrid = solve_erc(cov, &cfg).expect("hybrid");
    let res_ccd = solve_erc_ccd(cov, &budgets_erc, &cfg).expect("ccd");
    let res_newton = solve_erc_newton(cov, &budgets_erc, &cfg).expect("newton");

    assert!(res_hybrid.converged && res_ccd.converged && res_newton.converged);
    assert!(res_hybrid.max_rc_error < 1e-12);
    assert!(res_ccd.max_rc_error < 1e-12);
    assert!(res_newton.max_rc_error < 1e-12);

    for i in 0..30 {
        assert_close(
            res_ccd.weights[i],
            res_newton.weights[i],
            1e-11,
            "CCD vs Newton",
        );
        assert_close(
            res_hybrid.weights[i],
            res_newton.weights[i],
            1e-12,
            "Hybrid vs Newton",
        );
    }

    // Maillard-Roncalli-Teiletche volatility ordering: sigma(MV) <= sigma(ERC) <= sigma(EW)
    let ew = vec![1.0 / 30.0; 30];
    let sigma_ew = cov.quad_form(&ew).expect("ew var").sqrt();
    let mv_res = solve_kelly_quadratic(
        &vec![0.0; 30],
        cov,
        &KellyConstraints::long_only_simplex(30),
        &KellyConfig {
            fraction: 1.0,
            ..KellyConfig::default()
        },
    )
    .expect("mv");
    let sigma_mv = mv_res.portfolio_volatility;
    assert!(
        sigma_mv <= res_hybrid.portfolio_volatility + 1e-12
            && res_hybrid.portfolio_volatility <= sigma_ew + 1e-12,
        "vol ordering violated: MV={sigma_mv}, ERC={}, EW={sigma_ew}",
        res_hybrid.portfolio_volatility
    );

    // General non-uniform risk budgeting
    let custom_b = vec![0.40, 0.25, 0.20, 0.10, 0.05];
    let sub5 = cov.principal_submatrix(&[0, 1, 2, 3, 4]).expect("sub5");
    let res_rb = solve_erc_newton(&sub5, &custom_b, &cfg).expect("rb");
    assert!(res_rb.converged);
    assert!(res_rb.max_rc_error < 1e-12);
    let decomp = risk_contributions(&sub5, &res_rb.weights).expect("decomp");
    assert_close(
        decomp.risk_contributions.iter().sum::<f64>(),
        decomp.portfolio_volatility,
        1e-14,
        "Euler sum RC == sigma_p",
    );
}

#[test]
fn hrp_clustering_seriation_and_rank_deficient_stability() {
    // 1. N = 2 matches inverse-variance analytically
    let cov2 = Matrix::new(2, 2, vec![0.04, 0.015, 0.015, 0.09]).expect("cov2");
    let hrp2 = solve_hrp(&cov2, &HrpConfig::default()).expect("hrp2");
    let inv0 = 1.0 / 0.04;
    let inv1 = 1.0 / 0.09;
    assert_close(
        hrp2.weights[0],
        inv0 / (inv0 + inv1),
        1e-14,
        "HRP 2-asset w[0]",
    );
    assert_close(
        hrp2.weights[1],
        inv1 / (inv0 + inv1),
        1e-14,
        "HRP 2-asset w[1]",
    );

    // 2. Hand-constructed 4-asset 2-block correlation: {0, 2} correlated (0.9), {1, 3} correlated (0.85)
    let corr4 = Matrix::new(
        4,
        4,
        vec![
            1.0, 0.1, 0.9, 0.1, 0.1, 1.0, 0.1, 0.85, 0.9, 0.1, 1.0, 0.1, 0.1, 0.85, 0.1, 1.0,
        ],
    )
    .expect("corr4");
    let dist_ang =
        correlation_distance_matrix(&corr4, DistanceMetric::CorrelationAngular).expect("d_ang");
    let tree_single = hierarchical_clustering(&dist_ang, LinkageMethod::Single).expect("tree");
    assert_eq!(tree_single.nodes.len(), 3);
    // First merge must be (0, 2) with d = sqrt(0.5*(1-0.9)) = sqrt(0.05)
    assert_eq!(
        (tree_single.nodes[0].left, tree_single.nodes[0].right),
        (0, 2)
    );
    assert_close(
        tree_single.nodes[0].distance,
        0.05_f64.sqrt(),
        1e-14,
        "first merge height",
    );
    // Second merge must be (1, 3) with d = sqrt(0.5*(1-0.85)) = sqrt(0.075)
    assert_eq!(
        (tree_single.nodes[1].left, tree_single.nodes[1].right),
        (1, 3)
    );
    assert_close(
        tree_single.nodes[1].distance,
        0.075_f64.sqrt(),
        1e-14,
        "second merge height",
    );
    let order = quasi_diagonalize(&tree_single).expect("qd");
    assert_eq!(order, vec![0, 2, 1, 3]);

    // 3. Test all linkage methods, distance metrics, and cluster variance modes on 30-asset panel
    let panel = generate_factor_return_panel(&FactorPanelSpec::default()).expect("panel");
    let est = sample_covariance(&panel.returns, DofConvention::Unbiased).expect("cov");
    for &linkage in &[
        LinkageMethod::Single,
        LinkageMethod::Complete,
        LinkageMethod::Average,
        LinkageMethod::Ward,
    ] {
        for &metric in &[
            DistanceMetric::CorrelationAngular,
            DistanceMetric::CorrelationEuclidean,
        ] {
            for &mode in &[
                ClusterVarianceMode::InverseVariance,
                ClusterVarianceMode::MinimumVariance,
                ClusterVarianceMode::EqualWeight,
            ] {
                let cfg = HrpConfig {
                    linkage,
                    distance_metric: metric,
                    cluster_variance: mode,
                    symmetry_tol: 1e-10,
                };
                let res = solve_hrp(&est.covariance, &cfg).expect("hrp");
                assert_close(res.weights.iter().sum::<f64>(), 1.0, 1e-13, "HRP sum=1");
                assert!(res.weights.iter().all(|&w| w > 0.0));
                assert_eq!(res.seriation_order.len(), 30);
            }
        }
    }

    // 4. Rank-deficient covariance (T = 10 < N = 25): HRP IVP succeeds without matrix inversion!
    let rank_def_panel = generate_factor_return_panel(&FactorPanelSpec {
        n_assets: 25,
        n_periods: 10,
        n_sectors: 5,
        seed: 55,
        ..FactorPanelSpec::default()
    })
    .expect("rank def panel");
    let s_def = sample_covariance(&rank_def_panel.returns, DofConvention::Unbiased).expect("s_def");
    assert!(Cholesky::factor(&s_def.covariance).is_err());
    let hrp_def = solve_hrp(&s_def.covariance, &HrpConfig::default()).expect("hrp rank-def");
    assert_close(
        hrp_def.weights.iter().sum::<f64>(),
        1.0,
        1e-13,
        "rank-def HRP sum",
    );
    let _ = recursive_bisection(
        &s_def.covariance,
        &hrp_def.seriation_order,
        ClusterVarianceMode::InverseVariance,
    )
    .expect("rb direct");
}

#[test]
fn kelly_quadratic_half_kelly_theorem_and_exact_empirical() {
    let panel = generate_factor_return_panel(&FactorPanelSpec {
        n_assets: 8,
        n_periods: 600,
        n_sectors: 2,
        annual_drift_range: (0.04, 0.18),
        seed: 4242,
        ..FactorPanelSpec::default()
    })
    .expect("panel");
    let est = sample_covariance(&panel.returns, DofConvention::Unbiased).expect("cov");
    let n = 8;
    let rf = 0.02 / 252.0;

    // 1. Unconstrained quadratic Kelly inside wide box == kappa * Sigma^{-1}(mu - rf)
    let wide_box = KellyConstraints::box_only(vec![-100.0; n], vec![100.0; n]);
    let full_cfg = KellyConfig {
        fraction: 1.0,
        risk_free_rate: rf,
        kkt_tol: 1e-12,
        ..KellyConfig::default()
    };
    let half_cfg = KellyConfig {
        fraction: 0.5,
        ..full_cfg
    };

    let full_res = solve_kelly_quadratic(&est.mean, &est.covariance, &wide_box, &full_cfg)
        .expect("full quad kelly");
    let half_res = solve_kelly_quadratic(&est.mean, &est.covariance, &wide_box, &half_cfg)
        .expect("half quad kelly");

    assert!(full_res.converged && half_res.converged);
    let mu_ex: Vec<f64> = est.mean.iter().map(|&m| m - rf).collect();
    let chol = Cholesky::factor(&est.covariance).expect("chol");
    let w_exact = chol.solve_vec(&mu_ex).expect("exact");
    for (i, &we) in w_exact.iter().enumerate() {
        assert_close(full_res.weights[i], we, 1e-10, "full Kelly closed form");
        assert_close(
            half_res.weights[i],
            0.5 * we,
            1e-10,
            "half Kelly closed form",
        );
    }
    // Half-Kelly Theorem: excess log-growth is 75% of full Kelly, vol is 50%
    assert_close(
        half_res.quadratic_log_growth - rf,
        0.75 * (full_res.quadratic_log_growth - rf),
        1e-12,
        "Half-Kelly 75% excess log-growth theorem",
    );
    assert_close(
        half_res.portfolio_volatility,
        0.5 * full_res.portfolio_volatility,
        1e-12,
        "Half-Kelly 50% volatility theorem",
    );

    // 2. Box-constrained simplex & capped budget optimality check
    let simplex = KellyConstraints::long_only_simplex(n);
    let capped = KellyConstraints::long_only_capped(n, 0.35, 0.80);

    let res_simp =
        solve_kelly_quadratic(&est.mean, &est.covariance, &simplex, &half_cfg).expect("simplex");
    assert!(res_simp.converged);
    assert!(res_simp.kkt_residual <= 1e-12);
    assert_close(
        res_simp.weights.iter().sum::<f64>(),
        1.0,
        1e-13,
        "simplex sum",
    );
    assert!(res_simp
        .weights
        .iter()
        .all(|&w| (-1e-14..=1.0 + 1e-14).contains(&w)));

    let res_cap =
        solve_kelly_quadratic(&est.mean, &est.covariance, &capped, &half_cfg).expect("capped");
    assert!(res_cap.converged);
    assert!(res_cap.kkt_residual <= 1e-12);
    assert!(res_cap.weights.iter().sum::<f64>() <= 0.80 + 1e-12);
    assert!(res_cap
        .weights
        .iter()
        .all(|&w| (-1e-14..=0.35 + 1e-12).contains(&w)));

    // 3. Exact discrete-time empirical log-growth & CRRA & CashBlend
    let emp_full_cfg = KellyConfig {
        fraction: 1.0,
        objective: KellyObjective::ExactEmpiricalLogGrowth,
        scaling: FractionalScaling::Crra,
        risk_free_rate: rf,
        kkt_tol: 1e-12,
        ..KellyConfig::default()
    };
    let emp_full =
        solve_kelly_empirical(&panel.returns, None, &simplex, &emp_full_cfg).expect("emp full");
    assert!(emp_full.converged);
    assert!(emp_full.kkt_residual <= 1e-12);

    let ew = vec![1.0 / (n as f64); n];
    let g_ew = empirical_log_growth(&panel.returns, &ew, None, rf).expect("g_ew");
    assert!(
        emp_full.expected_log_growth >= g_ew - 1e-12,
        "full empirical Kelly must beat equal-weight in-sample log-growth"
    );

    // CRRA half-Kelly on simplex
    let emp_crra = solve_kelly_empirical(
        &panel.returns,
        None,
        &simplex,
        &KellyConfig {
            fraction: 0.5,
            scaling: FractionalScaling::Crra,
            ..emp_full_cfg
        },
    )
    .expect("emp crra");
    assert!(emp_crra.converged);
    assert!(emp_crra.kkt_residual <= 1e-12);

    // CashBlend half-Kelly
    let emp_blend = solve_kelly_empirical(
        &panel.returns,
        None,
        &simplex,
        &KellyConfig {
            fraction: 0.5,
            scaling: FractionalScaling::CashBlend,
            ..emp_full_cfg
        },
    )
    .expect("emp blend");
    for i in 0..n {
        assert_close(
            emp_blend.weights[i],
            0.5 * emp_full.weights[i],
            1e-14,
            "CashBlend scale",
        );
    }
    assert_close(emp_blend.cash_weight, 0.5, 1e-14, "CashBlend cash weight");
}

#[test]
fn backtest_zero_leakage_multithread_determinism_and_metrics() {
    let spec = FactorPanelSpec {
        n_assets: 10,
        n_periods: 360,
        n_sectors: 2,
        seed: 2026,
        ..FactorPanelSpec::default()
    };
    let synth = generate_factor_return_panel(&spec).expect("synth");
    let dates: Vec<String> = (0..360).map(|t| format!("2024-{:03}", t + 1)).collect();
    let assets: Vec<String> = (0..10).map(|i| format!("A{i}")).collect();
    let panel = ReturnPanel::new(dates.clone(), assets.clone(), synth.returns.clone(), None)
        .expect("panel");

    // 1. Fold schedule invariants (Rolling & Expanding) + Purged K-Fold
    let cfg = WalkForwardConfig {
        train_window: 120,
        rebalance_step: 20,
        purge_window: 5,
        embargo_window: 5,
        window_mode: WindowMode::Rolling,
        covariance_estimator: CovarianceEstimator::LedoitWolf {
            target: ShrinkageTarget::ConstantCorrelation,
            ddof: DofConvention::Unbiased,
        },
        strategy: AllocationStrategy::Erc(RiskBudgetConfig::default()),
        cost_model: TransactionCostModel {
            proportional_bps: 10.0,
            quadratic_impact: 0.0,
            charge_initial_allocation: false,
        },
        periods_per_year: 252.0,
        default_risk_free_rate: 0.0,
        var_confidence: 0.95,
        n_strategy_trials: 10,
        trials_sharpe_variance: 0.01,
        bootstrap: Some(BootstrapConfig {
            n_replicates: 200,
            avg_block_len: Some(5.0),
            confidence_level: 0.95,
            seed: 7,
        }),
        n_threads: Some(1),
    };

    let folds = build_walk_forward_folds(360, &cfg).expect("folds");
    assert_eq!(folds[0].test_start, 125);
    for f in &folds {
        assert_eq!(f.train_end + 5, f.test_start);
        assert_eq!(f.train_end - f.train_start, 120);
    }

    let pkf = build_purged_kfold_splits(100, 5, 3, 4).expect("pkf");
    assert_eq!(pkf.len(), 5);
    for s in &pkf {
        let t_lo = *s.test_indices.first().expect("lo");
        let t_hi = *s.test_indices.last().expect("hi") + 1;
        for &tr in &s.train_indices {
            assert!(tr < t_lo.saturating_sub(3) || tr >= t_hi + 4);
        }
    }

    // 2. Multi-thread bit-for-bit determinism (1 thread vs 4 threads)
    let res_1t = run_walk_forward(&panel, &cfg).expect("bt 1t");
    let mut cfg_4t = cfg.clone();
    cfg_4t.n_threads = Some(4);
    let res_4t = run_walk_forward(&panel, &cfg_4t).expect("bt 4t");
    assert_eq!(
        res_1t, res_4t,
        "1-thread vs 4-thread walk-forward must be bit-exact"
    );

    // 3. Strict zero-leakage test: corrupt all returns from fold 0's purge start onward
    let mut mutated_data = synth.returns.as_slice().to_vec();
    for t in 120..360 {
        for j in 0..10 {
            mutated_data[t * 10 + j] = if (t + j) % 2 == 0 { 0.05 } else { -0.04 }
                + 0.001 * (((t * 7 + j * 3) % 11) as f64 - 5.0);
        }
    }
    let mutated_panel = ReturnPanel::new(
        dates,
        assets,
        Matrix::new(360, 10, mutated_data).expect("mut mat"),
        None,
    )
    .expect("mut panel");
    let res_mut = run_walk_forward(&mutated_panel, &cfg).expect("bt mut");
    assert_eq!(
        res_1t.folds[0].target_weights, res_mut.folds[0].target_weights,
        "fold 0 weights must be bit-identical when future/purged data changes"
    );

    // 4. Metrics sanity: CVaR >= VaR, DSR <= PSR when n_trials > 1 and trials_sr_var > 0
    assert!(res_1t.metrics.cvar >= res_1t.metrics.var - 1e-14);
    assert!(
        res_1t.metrics.deflated_sharpe_ratio <= res_1t.metrics.probabilistic_sharpe_ratio + 1e-14
    );
    let bs = res_1t.metrics.bootstrap.expect("bootstrap");
    assert!(bs.sharpe_ann_ci.lower <= bs.sharpe_ann_ci.median);
    assert!(bs.sharpe_ann_ci.median <= bs.sharpe_ann_ci.upper);

    // 5. Run all other allocation strategies cleanly (EqualWeight, InverseVolatility, HRP, Kelly)
    for strat in [
        AllocationStrategy::EqualWeight,
        AllocationStrategy::InverseVolatility,
        AllocationStrategy::Hrp(HrpConfig {
            linkage: LinkageMethod::Ward,
            ..HrpConfig::default()
        }),
        AllocationStrategy::Kelly {
            config: KellyConfig::default(),
            constraints: None,
        },
        AllocationStrategy::Kelly {
            config: KellyConfig {
                objective: KellyObjective::ExactEmpiricalLogGrowth,
                fraction: 0.5,
                ..KellyConfig::default()
            },
            constraints: None,
        },
    ] {
        let mut scfg = cfg.clone();
        scfg.strategy = strat;
        scfg.bootstrap = None;
        scfg.window_mode = WindowMode::Expanding;
        let r = run_walk_forward(&panel, &scfg).expect("strategy walk-forward");
        assert_eq!(r.oos_dates.len(), 360 - 125);
        assert!(r.metrics.annualized_volatility.is_finite());
    }

    // Direct performance metrics call
    let pm = compute_performance_metrics(
        &res_1t.net_returns,
        None,
        0.0,
        252.0,
        0.95,
        1,
        0.0,
        0.1,
        0.001,
        None,
    )
    .expect("pm");
    assert_close(
        pm.probabilistic_sharpe_ratio,
        pm.deflated_sharpe_ratio,
        1e-15,
        "DSR == PSR when n_trials == 1",
    );
}

#[test]
fn real_fleet_csv_smoke_if_present() {
    let real_dir = match std::env::var("REAL_DATA_DIR") {
        Ok(dir) if !dir.is_empty() => dir,
        _ => return,
    };
    let shiller_path = Path::new(&real_dir).join("shiller_ie_real.csv");
    if !shiller_path.exists() {
        return;
    }
    let tbl = CsvTable::from_file(&shiller_path).expect("parse shiller_ie_real.csv");
    assert!(tbl.nrows() > 1000);
    assert!(tbl.column_index("obs_date").is_some());
    assert!(tbl.column_index("real_total_return_price").is_some());
    assert!(tbl.column_index("monthly_total_bond_returns").is_some());
}

#[test]
fn dot_product_accuracy() {
    let a = vec![1e8, 1.0, -1e8];
    let b = vec![1.0, 2.0, 1.0];
    assert_close(
        dot_product(&a, &b).expect("dot"),
        2.0,
        1e-12,
        "dot cancellation",
    );
}

#[test]
fn parallel_bit_exact_and_fast_csv_loader() {
    use kelly_core::covariance::estimate_covariance_parallel;
    use kelly_core::hrp::solve_hrp_parallel;
    use kelly_core::kelly::solve_kelly_empirical_parallel;

    // Panel large enough to activate all multi-threaded band paths (T * N^2 >= 1.5M, N >= 64)
    let spec = FactorPanelSpec {
        n_assets: 80,
        n_periods: 300,
        n_sectors: 8,
        seed: 9091,
        ..FactorPanelSpec::default()
    };
    let panel = generate_factor_return_panel(&spec).expect("panel 80x300");

    // 1. Gram & transpose_mul bit-exactness across 1 vs 4 threads
    let g1 = panel.returns.gram_matrix_parallel(Some(1)).expect("g1");
    let g4 = panel.returns.gram_matrix_parallel(Some(4)).expect("g4");
    assert_eq!(g1, g4, "gram_matrix 1t vs 4t must be bit-exact");

    let tm1 = panel
        .returns
        .transpose_mul_parallel(&panel.returns, Some(1))
        .expect("tm1");
    let tm4 = panel
        .returns
        .transpose_mul_parallel(&panel.returns, Some(4))
        .expect("tm4");
    assert_eq!(tm1, tm4, "transpose_mul 1t vs 4t must be bit-exact");

    // 2. Ledoit-Wolf Constant Correlation parallel bit-exactness
    let lw_est = CovarianceEstimator::LedoitWolf {
        target: ShrinkageTarget::ConstantCorrelation,
        ddof: DofConvention::Unbiased,
    };
    let c1 = estimate_covariance_parallel(&panel.returns, &lw_est, Some(1)).expect("c1");
    let c4 = estimate_covariance_parallel(&panel.returns, &lw_est, Some(4)).expect("c4");
    assert_eq!(c1, c4, "LW-CC covariance 1t vs 4t must be bit-exact");

    // 3. HRP parallel Euclidean distance bit-exactness
    let hrp_cfg = HrpConfig {
        linkage: LinkageMethod::Ward,
        distance_metric: DistanceMetric::CorrelationEuclidean,
        ..HrpConfig::default()
    };
    let h1 = solve_hrp_parallel(&c1.covariance, &hrp_cfg, Some(1)).expect("h1");
    let h4 = solve_hrp_parallel(&c1.covariance, &hrp_cfg, Some(4)).expect("h4");
    assert_eq!(h1, h4, "HRP Ward 1t vs 4t must be bit-exact");

    // 4. Empirical Kelly parallel Hessian bit-exactness
    let simplex = KellyConstraints::long_only_simplex(80);
    let kcfg = KellyConfig {
        fraction: 0.5,
        objective: KellyObjective::ExactEmpiricalLogGrowth,
        scaling: FractionalScaling::Crra,
        ..KellyConfig::default()
    };
    let k1 =
        solve_kelly_empirical_parallel(&panel.returns, None, &simplex, &kcfg, Some(1)).expect("k1");
    let k4 =
        solve_kelly_empirical_parallel(&panel.returns, None, &simplex, &kcfg, Some(4)).expect("k4");
    assert_eq!(k1, k4, "Empirical Kelly 1t vs 4t must be bit-exact");
    assert!(k4.converged);

    // 5. Expanding walk-forward round-robin striping bit-exactness
    let dates: Vec<String> = (0..300).map(|t| format!("D{:03}", t + 1)).collect();
    let assets: Vec<String> = (0..80).map(|i| format!("A{:02}", i + 1)).collect();
    let rp = ReturnPanel::new(dates, assets, panel.returns, None).expect("rp");
    let mut wf_cfg = WalkForwardConfig {
        train_window: 120,
        rebalance_step: 30,
        purge_window: 5,
        embargo_window: 5,
        window_mode: WindowMode::Expanding,
        covariance_estimator: lw_est,
        strategy: AllocationStrategy::Hrp(HrpConfig::default()),
        n_threads: Some(1),
        ..WalkForwardConfig::default()
    };
    let wf1 = run_walk_forward(&rp, &wf_cfg).expect("wf1");
    wf_cfg.n_threads = Some(4);
    let wf4 = run_walk_forward(&rp, &wf_cfg).expect("wf4");
    assert_eq!(
        wf1, wf4,
        "Expanding walk-forward 1t vs 4t must be bit-exact"
    );

    // 6. Fast zero-copy wide CSV parser (auto date, no date, auto rf, missing drop-row)
    let csv_no_date = "A,B,rf\n0.01,0.02,0.001\n-0.01,0.03,0.001\n";
    let p_auto = ReturnPanel::parse_wide_csv_str(csv_no_date, None, None, MissingPolicy::Error)
        .expect("auto parse");
    assert_eq!(p_auto.n_periods(), 2);
    assert_eq!(p_auto.n_assets(), 2);
    assert_eq!(p_auto.assets, vec!["A", "B"]);
    assert!(p_auto.risk_free.is_some());

    let csv_with_na = "date,X,Y\n2025-01-01,0.01,0.02\n2025-01-02,NA,0.03\n2025-01-03,0.04,-0.01\n";
    let p_drop = ReturnPanel::parse_wide_csv_str(csv_with_na, None, None, MissingPolicy::DropRow)
        .expect("drop row fast");
    assert_eq!(p_drop.n_periods(), 2);
    assert_eq!(p_drop.dates, vec!["2025-01-01", "2025-01-03"]);
}
