# Stage 7 Adversarial Numerical, Econometric & Fairness Audit Report (`kelly-rs`)

**Audit Date:** 2026-12-28  
**Scope:** Complete source, mathematical specification, numerical stability, safety/dependency, empirical provenance, and cross-engine benchmark fairness audit of `kelly-rs` (`docs/MATH_SPEC.md`, `docs/DATA_PROVENANCE.md`, `crates/kelly-core/src/*.rs`, `crates/kelly-cli/src/main.rs`, `benchmarks/bench_python.py`, `benchmarks/bench_r.R`, `benchmarks/bench_stata.do`, `benchmarks/compare_parity.py`, `scripts/verify.sh`).  
**Verdict:** **PASS** — all defects discovered during the audit were fixed directly in code, covered by new regression tests, and re-verified via `bash scripts/verify.sh` (54/54 tests passing, 0 clippy warnings, `cargo fmt` clean, 0 `.github/workflows/` files) and `benchmarks/compare_parity.py` (`all_passed: true`, worst-case discrepancy `4.71e-12` vs `1e-9` target).

---

## 1. Defects Found & Fixed Directly in Code

| # | Severity | File(s) | Defect Identified | Fix Applied & Verification |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **High (Benchmark Fairness)** | `benchmarks/bench_python.py` | In `solve_kelly_quadratic_scipy` and `solve_kelly_empirical_scipy`, Python ran first-order `scipy.optimize.minimize(method="SLSQP", ftol=1e-15)` (ignoring the exact Hessian, burning ~2,150 ms on 200-asset `scale.csv`, failing to reach `kkt_tol=1e-12`, and then calling `_projected_newton_kelly` anyway). Meanwhile Rust, R, and Stata all solved via second-order active-set Projected Newton directly, inflating the reported Python speedup on `scale.csv` from ~6x to 53x (and `kelly_quadratic` from 1.8x to 1,244x). | In timed `bench` mode (`use_slsqp_oracle=False`), Python now runs vectorized NumPy/SciPy active-set Projected Newton directly with the exact analytical Hessian and identical `kkt_tol=1e-12`, matching Rust, R, and Stata. Independent `SLSQP` initialization is retained in `parity` mode for $N \le 50$ (`parity.csv`, `empirical.csv`) as an external SciPy oracle prior to Newton polish. |
| 2 | **High (Numerical Stability)** | `crates/kelly-core/src/linalg.rs` | `student_t_cdf(x, df)` computed $z = \nu / (\nu + x^2)$ and passed it to `regularized_incomplete_beta(z, df/2, 0.5)`. At $\nu = 10^{16}$, $\nu + x^2$ rounds to $\nu$ ($z = 1.0$), causing silent `0.475` error (`0.5` returned instead of `0.975`); even at $\nu = 10^{10}$, `ln_gamma(df/2 + 0.5) - ln_gamma(df/2)` lost 10 digits (`1.94e-7` error). | Implemented the exact 2-term Fisher (1925) / A&S 26.7.5 asymptotic expansion in $1/\nu$ for $\nu \ge 10^5$ (verified $\le 5.4 \times 10^{-16}$ vs `scipy.stats.t.cdf`), complementary beta identity $I_{x^2/(\nu+x^2)}(1/2, \nu/2)$ when $x^2 < \nu$, `(-x).ln_1p()` in `regularized_incomplete_beta`, and overflow guard for `x * x`. |
| 3 | **High (Numerical Stability)** | `crates/kelly-core/src/linalg.rs` | `f_cdf(x, df1, df2)` evaluated `(df1 * x) / (df1 * x + df2)`, producing `Inf / Inf = NaN` (error instead of `1.0`) whenever `df1 * x` overflowed `f64`. | Added overflow/underflow-safe log-space logistic fallback $1 / (1 + \exp(\ln \nu_2 - \ln \nu_1 - \ln x))$ when `df1 * x` or `df1 * x + df2` is non-finite. |
| 4 | **High (Numerical Parity)** | `benchmarks/bench_python.py`, `benchmarks/bench_r.R`, `crates/kelly-core/src/linalg.rs` | (a) `bench_python.py` and `bench_r.R` evaluated empirical Kelly via `log(1 + x)` and `(s^(1-gamma) - 1)/(1-gamma)` instead of `log1p`/`expm1`, causing Python's `empirical_full_simplex` on `parity.csv` to stall with `converged=False` (`kkt=7.02e-14`, weight diff `4.32e-10`). (b) `_project_box_simplex` stopped bisection at `1e-15 * (1 + |mid|)` rather than relative to `|mid|`, leaving $10^4$-ULP error when $|\lambda| \sim 10^{-4}$ (daily return scale) and causing Python `quadratic_half_capped` on `scale.csv` to stall at `1.5e-12`. | Switched Python & R empirical Kelly to cancellation-free `log1p` / `expm1`, switched projection bracketing to $O(N)$ `min`/`max` with relative tolerance `4 * eps * max(|lam|, 1e-30)` across Rust, Python, and R, and passed exact dual multiplier `lam_proj` into `_projected_newton_kelly`. `parity.csv` max diff fell 92x (`4.32e-10` -> `4.71e-12`); `scale.csv` max diff fell to `1.71e-13`. |
| 5 | **Medium (Local CI Gate)** | `crates/kelly-core/src/kelly.rs` | `bash scripts/verify.sh` failed at Gate 2 (`cargo fmt --all -- --check`) due to an unformatted iterator chain at line 741. In addition, the float64-floor Newton acceptance check required `r_trial < 0.5 * r_pg_inf` (which could reject strict contraction near `kkt_tol=1e-14`), and `eval_f_g` in `solve_kelly_empirical_parallel` did not explicitly guard `f_val.is_finite()`. | Formatted with `cargo fmt --all`, relaxed float64-floor strict contraction threshold to `0.95 * r_pg_inf`, and added explicit `f_val.is_finite()` validation returning `KellyError::NonFiniteValue`. |
| 6 | **Medium (Numerical Stability)** | `crates/kelly-core/src/linalg.rs`, `crates/kelly-core/src/covariance.rs`, `benchmarks/bench_python.py` | (a) `LuDecomposition::factor` computed unscaled `norm_inf`, which could overflow to `Inf` on large finite matrices (`1e307 * I`) and falsely return `SingularMatrix`. (b) `ledoit_wolf_constant_correlation` did not clamp $\hat{\pi}_{ij} = \frac{1}{t}(Y^\top Y)_{ij} - (2 - T/t)S_{ij}^2 \ge 0$ against negative cancellation noise on constant-squared-deviation assets (e.g. Rademacher `{-1, +1}`). (c) `bench_python.py`'s `est_oas` computed `tr(S^2) - tr(S)^2 / N` instead of `||S - m I||_F^2`. | Scaled `LuDecomposition::factor` infinity norm by `max_entry`, clamped `pi_ii` / `pi_ij` with `.max(0.0)` in `covariance.rs`, and computed `||S - m I||_F^2` directly in `bench_python.py`. |
| 7 | **Low (Spec & Provenance Accuracy)** | `docs/MATH_SPEC.md`, `docs/DATA_PROVENANCE.md` | (a) `MATH_SPEC.md` Sec. 5.3 had a sign typo $-\lambda_{\text{proj}}$ for corner dual multiplier $\hat{\nu}_k$ (the code in `kelly.rs` correctly uses $+\lambda_{\text{proj}}$ given $w_i = \operatorname{clip}(z_i - \lambda, l_i, u_i)$), and Sec. 3.6 listed $\max(1, \|\Sigma y\|_\infty)$ instead of the stricter $\max(10^{-15}, \|\Sigma y\|_\infty)$ enforced by all four engines. (b) `DATA_PROVENANCE.md` listed `acm_term_premia_real.csv` dates as `1998-06-05` to `2026-11-30` instead of the verified `1961-06-30` to `2026-12-24` and omitted the exact assembled `empirical.csv` slice dimensions. | Corrected both equations in `docs/MATH_SPEC.md` and updated `docs/DATA_PROVENANCE.md` with verified `min`/`max` dates and the exact `796 x 19` (`1960-02-01` to `2026-05-01`, 300 KB) `empirical.csv` slice. |

All Rust numerical fixes (#2, #3, #6a, #6b) are locked down by a new integration test `audit_stage7_numerical_stability_regressions` in `crates/kelly-core/tests/integration_tests.rs`.

---

## 2. Mathematical & Statistical Verification Summary

Every estimator and inference formula was audited equation-by-equation against primary sources:

- **Covariance & Shrinkage (`covariance.rs`)**:
  - Sample covariance `ddof = 1` ($T - 1$) and `ddof = 0` ($T$) with Neumaier-compensated centering and exact symmetry enforcement.
  - EWMA backward weight construction (`1.0, lambda, lambda^2, ...`) prevents underflow for large $T$; unbiased denominator $1 - \sum \omega_t^2$ recovers exact `S(1)` as $\lambda \to 1^-$.
  - Ledoit & Wolf (2004a) scaled-identity shrinkage matches `sklearn.covariance.LedoitWolf` to `2.78e-17` (`parity.csv`) and `5.20e-17` (`scale.csv`).
  - Ledoit & Wolf (2004b) constant-correlation shrinkage ($O(T N^2)$ via $Y = X^2, Z = X^3$) matches independent naive and matrix-form Python/R/Stata implementations to `<= 3.33e-16`.
  - Chen et al. (2010) Eq. (23) OAS uses exact finite-dimension $(1 - 2/N)$ factors and cancellation-free $\|S - m I_N\|_F^2$ denominator.
- **ERC & General Risk Budgeting (`erc.rs`)**:
  - Strictly convex Spinu (2013) log-barrier objective $\phi(y) = \frac{1}{2}y^\top \Sigma y - \sum b_i \ln y_i$ with diagonal-exact warm start, cancellation-free quadratic CCD root (with `hypot` overflow fallback), and Cholesky Damped Newton with fraction-to-the-boundary ($\tau = 0.99$) Armijo backtracking.
  - Internal CCD vs. Damped Newton agreement: `<= 2.99e-14` across all three datasets; Euler risk decomposition identity $\sum \mathrm{RC}_i = \sigma_p$ verified to machine precision.
- **Hierarchical Risk Parity (`hrp.rs`)**:
  - Exact angular ($d_{ij} = \sqrt{\frac{1}{2}(1 - \rho_{ij})}$) and López de Prado Eq. (2) Euclidean distance-of-distances ($\|D_{:,i} - D_{:,j}\|_2$) metrics.
  - Cached nearest-neighbor agglomerative clustering (`O(N^2)` average) proven exact for Single, Complete, Average, and Ward (Murtagh & Legendre 2014 `ward.D2` / SciPy `ward` squared-distance recurrence) with deterministic lexicographic tie-breaking.
  - Canonical left-before-right DFS seriation matches SciPy `leaves_list` **100% identically** across all 4 `(Single, Ward) x (Euclidean, Angular)` variants on all 3 datasets; recursive bisection (`mid = len / 2`) matches Python, R, and Stata to `<= 5.33e-15`.
- **Multi-Asset Fractional Kelly (`kelly.rs`)**:
  - Quadratic continuous-time log-growth and exact discrete-time empirical log-wealth / CRRA utility ($\gamma = 1/\kappa$) with `ln_1p` / `exp_m1`, Phase-I Polyak solvency search, exact $O(N \log N)$ box-simplex projection, and Bertsekas / reduced-KKT Projected Newton with safeguarded Barzilai-Borwein fallback.
- **Purged & Embargoed Walk-Forward Backtester (`backtest.rs`)**:
  - Zero-leakage invariant (`train_end == test_start - purge_window <= test_start`) and Purged K-Fold embargo exclusion verified.
  - Exact mark-to-market risky & cash weight drift, proportional + quadratic transaction costs, Rockafellar-Uryasev (2000) empirical VaR/CVaR, Sortino full-$M$ downside deviation, Bailey & López de Prado (2012, 2014) non-normal PSR & DSR (with $M - 1$ denominator and non-excess kurtosis $\hat{\gamma}_4 - 1$), and bit-deterministic multi-core Politis-Romano (1994) stationary block bootstrap via `std::thread::scope`.

---

## 3. Zero-Dependency & Safety Audit

| Check | Result | Evidence |
| :--- | :--- | :--- |
| `crates/kelly-core/Cargo.toml` external dependencies | **PASS (0)** | `[dependencies]` section is completely empty (pure Rust `std`). |
| `crates/kelly-cli/Cargo.toml` external dependencies | **PASS (0)** | Depends solely on `kelly-core = { path = "../kelly-core" }`. |
| `unsafe` code | **PASS (0)** | `#![forbid(unsafe_code)]` enforced in both `kelly-core` and `kelly-cli`; grep verified 0 occurrences. |
| `unwrap()` / `expect()` / `panic!()` / `todo!()` in `src/` | **PASS (0)** | `grep -rnE 'unwrap\(|expect\(|panic!\(|todo!\(|unimplemented!\(' crates/kelly-core/src crates/kelly-cli/src` returned 0 matches. |
| `.github/workflows/` files | **PASS (0)** | Verified by `scripts/verify.sh` Gate 1 (100% local CI). |
| Local verification suite (`bash scripts/verify.sh`) | **PASS** | `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace --release` (6 CLI + 12 core + 36 integration = **54/54 tests** passed). |

---

## 4. Post-Fix Cross-Engine Parity & Fair Benchmark Results

### 4.1 Numerical Parity (Target: $\le 10^{-9}$)

Verified via `benchmarks/compare_parity.py` (Rust `kelly` release binary vs. independent Python/NumPy/SciPy/scikit-learn oracle) and cross-checked against `benchmarks/stata_results.json` (StataNow 19.5 SE):

| Dataset | Dimensions | Max Diff: Cov | Max Diff: ERC | Max Diff: HRP | Max Diff: Kelly | Max Diff: Walk-Forward | Overall Max Diff | Exact Checks | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `parity.csv` | $756 \times 30$ | `2.78e-17` | `3.57e-14` | `9.99e-16` | `4.71e-12` | `2.27e-14` | **`4.71e-12`** | 10/10 | **PASS** |
| `scale.csv` | $2{,}500 \times 200$ | `5.20e-17` | `1.20e-14` | `5.33e-15` | `1.71e-13` | `1.11e-14` | **`1.71e-13`** | 10/10 | **PASS** |
| `empirical.csv` | $796 \times 19$ | `3.33e-16` | `2.99e-14` | `8.88e-16` | `6.38e-13` | `1.23e-12` | **`1.23e-12`** | 10/10 | **PASS** |

- **StataNow 19.5 SE cross-check** (`benchmarks/stata_results.json`): all 7 parity metrics on `parity.csv` agree with Rust/Python to $\le 6.94 \times 10^{-18}$; all 12 scalar scale estimates on `scale.csv` (including 107-fold purged walk-forward Sharpe & max drawdown) agree to $\le 4.84 \times 10^{-14}$.
- **R (`benchmarks/bench_r.R`)**: `Rscript` is not installed on this audit host, so `bench_r.R` was audited statically line-by-line (confirming identical `ddof=1`, `ward.D2` Murtagh-Legendre recurrence, left-before-right DFS seriation, IVP bisection, `kkt_tol=1e-12`/`1e-14`, and 5 bps walk-forward accounting) and patched in lockstep for `log1p`/`expm1` and relative simplex projection tolerance.

### 4.2 Fair End-to-End & Compute Benchmarks (Median of 3 Warm Runs, Post-Fix)

After replacing Python's unfair SLSQP bottleneck with vectorized NumPy/SciPy Projected Newton (the exact same second-order algorithm used in Rust, R, and Stata):

| Dataset | Rust E2E (ms) | Python E2E (ms) | Stata E2E (ms) | Speedup vs Python (E2E / Compute) | Speedup vs Stata (E2E) | Peak RSS: Rust vs Python |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| `parity.csv` ($756 \times 30$) | `1.66` | `20.21` | `273.0`* | **12.2x / 20.3x** | — | `8.7 MB` vs `169.4 MB` |
| `scale.csv` ($2{,}500 \times 200$) | `62.14` | `392.01` | `1,224.0` | **6.3x / 7.9x** | **19.7x** | `117.7 MB` vs `235.2 MB` |
| `empirical.csv` ($796 \times 19$) | `1.38` | `28.71` | — | **20.8x / 31.9x** | — | `6.8 MB` vs `168.9 MB` |

*\*Stata `parity_ms` times the parity suite rather than the 3-run bench harness.*

Per-stage `scale.csv` ($2{,}500 \times 200$) median compute timings (ms):
- **Covariance (LW-CC):** Rust `3.45 ms` vs. Python `2.99 ms` (`0.87x`; NumPy invokes Apple Accelerate AMX BLAS vs. pure zero-dependency Rust) vs. Stata `36.0 ms` (`10.4x`).
- **ERC (Hybrid CCD+Newton):** Rust `1.21 ms` vs. Python `1.58 ms` (`1.30x`) vs. Stata `3.0 ms` (`2.48x`).
- **HRP (Single / Ward):** Rust `0.73 / 0.68 ms` vs. Python `2.84 / 3.06 ms` (`3.92x / 4.51x`) vs. Stata `46.0 / 45.0 ms` (`63x / 66x`).
- **Kelly (Quadratic / Empirical):** Rust `0.89 / 8.52 ms` vs. Python `1.57 / 11.92 ms` (`1.76x / 1.40x`) vs. Stata `4.0 / 33.0 ms` (`4.5x / 3.9x`).
- **Purged Walk-Forward (107 folds):** Rust `31.97 ms` vs. Python `349.02 ms` (`10.92x`) vs. Stata `844.0 ms` (`26.4x`).
