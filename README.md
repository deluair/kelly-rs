# `kelly-rs`

**Risk Parity (ERC), Hierarchical Risk Parity (HRP), Fractional Kelly & Purged Walk-Forward Backtesting in Pure Base Rust**

`kelly-rs` is a zero-dependency quantitative portfolio allocation and out-of-sample backtesting library (`kelly-core`) and command-line tool (`kelly-cli`, binary `kelly`) written entirely in pure Rust `std`.

```text
kelly-core   0 external dependencies   #![forbid(unsafe_code)]   0 unwrap()/expect()
kelly-cli    depends only on kelly-core   no clap / serde / rand / BLAS crates
CI           100% local via scripts/verify.sh   0 .github/workflows/ files
```

---

## 1. Overview & Motivation

Empirical portfolio research pipelines routinely combine four tightly coupled stages:

1. Well-conditioned covariance estimation (Ledoit-Wolf shrinkage, OAS, EWMA),
2. Convex or hierarchical allocation (Equal Risk Contribution, Hierarchical Risk Parity, constrained Fractional Kelly),
3. Leak-free purged/embargoed walk-forward rebalancing with mark-to-market weight drift and transaction costs, and
4. Non-normal Sharpe inference (PSR, DSR) and stationary block bootstrap confidence intervals.

In practice, stitching these stages across Python, R, and Stata exposes three recurring failure modes:

- **Numerical drift across solvers.** Mixing first-order black-box optimizers (`SLSQP`), naive `log(1 + x)` evaluations, inconsistent `ddof` conventions, and loose simplex projections yields $10^{-4}$ to $10^{-10}$ discrepancies in weights, dual multipliers, and log-growth rates.
- **Interpreter and single-threaded bottlenecks.** While BLAS handles one large matrix multiply well, rolling 100+ fold purged walk-forward backtests, deterministic hierarchical clustering/bisection, and active-set Newton loops stall on interpreter overhead and GIL-bound execution.
- **Heavy native supply chains.** Reproducing exact numbers years later breaks across BLAS/LAPACK ABI shifts, Python wheel updates, and platform-specific C/Fortran toolchains.

`kelly-rs` addresses all three by implementing the entire stack—dense linear algebra (Cholesky, partial-pivoting LU, cyclic Jacobi eigendecomposition), compensated summation (Neumaier/Welford), statistical CDFs/quantiles, deterministic PRNG (`xoshiro256++`), RFC-4180 CSV/JSON I/O, covariance shrinkage, portfolio optimizers, and multi-core `std::thread::scope` walk-forward/bootstrap execution—in pure Rust `std` with strict IEEE-754 `f64` error handling (`Result<T, KellyError>`).

---

## 2. Live Measured Benchmarks

All timings and cross-engine estimates in Tables 1 and 2 are read directly from [`benchmarks/results.json`](benchmarks/results.json), captured at `2026-12-29T05:17:04Z` on a reproducible 200-asset scale panel (`benchmarks/data/scale.csv`: $T = 2{,}500 \times N = 200$, 10-sector factor model, 107 purged walk-forward folds).

Each engine runs the exact same second-order active-set Projected Newton solver (`kkt_tol = 1e-12`, cancellation-free `log1p`/`expm1`), the same Ledoit-Wolf constant-correlation formula, the same Murtagh-Legendre `ward.D2` / Single linkage with left-before-right DFS seriation and IVP bisection, and the same 107-fold purged walk-forward accounting (see [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md) for the fairness audit that eliminated SciPy `SLSQP` asymmetry). Speedups are computed **strictly within the same host**.

### Table 1 — Cross-Engine Scale Benchmark (`scale.csv`, $T = 2{,}500 \times N = 200$, Median of 3 Warm Runs)

| Host | Engine | Threads | Cold E2E (ms) | Median E2E (ms) | Min / Max E2E (ms) | Load (ms) | Compute (ms) | Peak RSS (MB) | Speedup vs Same-Host Rust (E2E / Compute) | Scale Scalar Max Abs Diff vs Rust |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: |
| `ms5` (Apple M5 Max, 18 cores) | **Rust `kelly` 0.1.0** | 18 | 69.04 | **64.36** | 62.70 / 64.70 | 14.32 | **49.79** | — | 1.00x / 1.00x | reference |
| `ms5` (Apple M5 Max, 18 cores) | Python 3.12.14 / NumPy 2.6.0 | — | 312.30 | 300.08 | — | 10.49 | 289.55 | 228.62 | **4.66x / 5.82x** | `2.72e-15` |
| `m5` (Apple M5, 10 cores) | **Rust `kelly` 0.1.0** | 10 | 98.53 | **95.13** | 93.70 / 97.93 | 16.22 | **80.05** | — | 1.00x / 1.00x | reference |
| `m5` (Apple M5, 10 cores) | R 4.6.2 (2026-10-29) | — | — | 552.00 | 545.00 / 617.00 | — | 537.00 | — | **5.80x / 6.71x** | `2.05e-15` |
| `m4` (Apple M4, 10 cores) | **Rust `kelly` 0.1.0** | 10 | 93.97 | **97.76** | 96.27 / 99.70 | 15.52 | **81.92** | — | 1.00x / 1.00x | reference |
| `m4` (Apple M4, 10 cores) | Python 3.12.13 / NumPy 2.6.0 | — | 357.91 | 346.46 | — | 10.46 | 336.00 | 208.25 | **3.54x / 4.10x** | `2.72e-15` |
| `mm4` (Apple M4 Mac mini, 10 cores) | **Rust `kelly` 0.1.0** | 10 | 136.56 | **170.53** | 100.11 / 196.34 | 14.66 | **150.02** | — | 1.00x / 1.00x | reference |
| `mm4` (Apple M4 Mac mini, 10 cores) | StataNow 19.5 SE | — | — | 1,307.00 | 1,281.00 / 1,314.00 | — | 1,095.00 | — | **7.66x / 7.30x** | `1.94e-15` |
| `b1` (Linux x86_64) | Rust (`rust_b1`) | — | — | *skipped (`null`)* | — | — | — | — | — | — |

Notes:
- `—` indicates fields not separately recorded by that harness in `benchmarks/results.json`.
- `rust_b1` is `null` in `benchmarks/results.json` (not collected during this benchmark capture).
- Cross-host Rust determinism: `0.00e+00` maximum difference across all key scalar estimates between `rust_ms5` (18T), `rust_m5` (10T), `rust_m4` (10T), and `rust_mm4` (10T).
- `mm4` showed warm-run host contention during capture (`100.11 ms` min vs `170.53 ms` median and `196.34 ms` max).

### Table 2 — Per-Stage Compute Breakdown on `scale.csv` ($T = 2{,}500 \times N = 200$, Median ms)

| Stage | `ms5` Rust (18T) | `ms5` Python | Speedup | `m5` Rust (10T) | `m5` R 4.6.2 | Speedup | `mm4` Rust (10T) | `mm4` StataNow 19.5 | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `covariance` (LW-CC) | 3.38 | 1.75 | 0.52x | 4.48 | 6.00 | 1.34x | 5.37 | 39.00 | 7.26x |
| `erc` (Hybrid CCD+Newton) | 1.17 | 1.42 | 1.21x | 1.38 | 2.00 | 1.45x | 1.22 | 3.00 | 2.46x |
| `hrp_single` | 0.76 | 2.59 | 3.39x | 0.73 | 6.00 | 8.25x | 0.72 | 45.00 | 62.60x |
| `hrp_ward` | 0.68 | 2.63 | 3.87x | 0.70 | 5.00 | 7.16x | 0.67 | 44.00 | 65.87x |
| `kelly_quadratic` | 0.89 | 1.42 | 1.59x | 1.06 | 2.00 | 1.89x | 0.94 | 4.00 | 4.25x |
| `kelly_empirical` | 8.46 | 5.81 | 0.69x | 9.46 | 11.00 | 1.16x | 23.17 | 35.00 | 1.51x |
| `walk_forward` (107 folds) | 34.43 | 273.10 | **7.93x** | 62.25 | 505.00 | **8.11x** | 100.07 | 919.00 | **9.18x** |
| **Total Compute** | **49.79** | **289.55** | **5.82x** | **80.05** | **537.00** | **6.71x** | **150.02** | **1,095.00** | **7.30x** |
| **Total End-to-End** | **64.36** | **300.08** | **4.66x** | **95.13** | **552.00** | **5.80x** | **170.53** | **1,307.00** | **7.66x** |

*`covariance` and `kelly_empirical` show NumPy outperforming zero-dependency Rust on single dense matrix-multiply-bound calls because NumPy dispatches to Apple Accelerate AMX BLAS; see Section 6.*

### Empirical Multi-Asset Panel (`benchmarks/data/empirical.csv`) & Parity Suite Timings

- **Real Empirical Data:** 796 monthly return observations (`1960-02-01` to `2026-05-01`) across 19 risky assets: Robert J. Shiller *Irrational Exuberance* S&P 500 nominal total return, US 10-Year Treasury nominal total return, and 17 complete World Bank Commodity Markets "Pink Sheet" nominal series, with monthly `rf` derived from Shiller `long_rate_gs10`. Cboe VIX daily series (`2003-12` to `2026-12`, 277 month-end observations) provides volatility-regime context. Full provenance is recorded in [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md).
- **Verified Empirical Estimates** (`python_ms5` in `benchmarks/results.json`, matching Rust to `1.23e-12` in [`benchmarks/parity_report.json`](benchmarks/parity_report.json)):
  - Ledoit-Wolf (constant correlation) shrinkage intensity: `0.185101`
  - ERC monthly portfolio volatility: `0.015782` (`1.578%` / month)
  - HRP (Single / Ward) monthly portfolio volatility: `0.011949` / `0.012216`
  - Half-Kelly monthly log-growth (quadratic / empirical): `0.008899` / `0.008950`
  - 26-fold purged walk-forward annualized Sharpe: `0.012949`, max drawdown: `0.277016` (`27.70%`)
- **Parity Suite Wall-Clock (`parity.csv`, $756 \times 30$, from `benchmarks/results.json`):** Rust `6.18 ms` (`ms5`), Python `51.73 ms` (`ms5`, `8.37x`) / `62.20 ms` (`m4`), R 4.6.2 `143.00 ms` (`m5`), StataNow 19.5 SE `275.00 ms` (`mm4`).
- **Paired Memory & Small-Panel Latency (`benchmarks/parity_report.json`, Rust vs Python on `ms5`):**
  - `parity.csv` ($756 \times 30$): Rust `1.63 ms` E2E (`9.14 MB` RSS) vs Python `21.10 ms` E2E (`169.89 MB` RSS) — **12.92x** speedup, **18.6x** lower RSS.
  - `empirical.csv` ($796 \times 19$): Rust `1.34 ms` E2E (`6.92 MB` RSS) vs Python `27.61 ms` E2E (`168.78 MB` RSS) — **20.66x** speedup, **24.4x** lower RSS.

---

## 3. Mathematical Formulation & Implemented Estimators

Full derivations, edge-case policies, and complexity proofs are documented in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

### 3.1 Covariance & Linear Shrinkage

Let $R \in \mathbb{R}^{T \times N}$ be the matrix of simple net returns ($r_{t,i} > -1$), $\hat{\mu} = \frac{1}{T} R^\top \mathbf{1}_T$ computed with Neumaier (1974) compensated summation, and $X = R - \mathbf{1}_T \hat{\mu}^\top$.

- **Sample covariance (`ddof` $\nu \in \{0, 1\}$):** $S(\nu) = \frac{1}{T - \nu} X^\top X$ with exact symmetry enforcement.
- **EWMA covariance:** Normalized decay weights $\omega_t = (1 - \lambda)\lambda^{T - t} / (1 - \lambda^T)$ with exact Bessel reliability-weight denominator $1 - \sum_{t=1}^T \omega_t^2$.
- **Ledoit-Wolf scaled identity (Ledoit & Wolf 2004a):**
  $$\hat{\Sigma}_{\text{LW-id}} = \hat{\delta}_{\text{id}}^* m I_N + (1 - \hat{\delta}_{\text{id}}^*) S, \qquad m = \frac{1}{N}\operatorname{tr}(S), \qquad \hat{\delta}_{\text{id}}^* = \min\!\left(1, \frac{\bar{b}^2}{\hat{d}^2}\right).$$
- **Ledoit-Wolf constant correlation (Ledoit & Wolf 2004b):** Target $(F_{\text{cc}})_{ii} = s_{ii}$, $(F_{\text{cc}})_{ij} = \bar{r}\sqrt{s_{ii} s_{jj}}$ ($i \ne j$), with $\hat{\pi}$ and $\hat{\rho}$ evaluated in $O(T N^2)$ via elementwise powers $Y = X^{\circ 2}$, $Z = X^{\circ 3}$:
  $$\hat{\Sigma}_{\text{LW-cc}} = \hat{\delta}_{\text{cc}}^* F_{\text{cc}} + (1 - \hat{\delta}_{\text{cc}}^*) S, \qquad \hat{\delta}_{\text{cc}}^* = \operatorname{clip}\!\left(\frac{\hat{\pi} - \hat{\rho}}{t\,\hat{\gamma}},\, 0,\, 1\right).$$
- **Oracle Approximating Shrinkage (OAS; Chen et al. 2010):** Closed-form Gaussian MMSE shrinkage toward $m I_N$ using cancellation-free $\|S - m I_N\|_F^2$.

### 3.2 Equal Risk Contribution & General Risk Budgeting

Given $\Sigma \in \mathbb{S}_{++}^N$ and risk budget vector $b \in \Delta_N^\circ$ ($b_i = 1/N$ for ERC), Euler decomposition gives $\sigma_p(w) = \sum_{i=1}^N \mathrm{RC}_i(w)$ with $\mathrm{RC}_i(w) = w_i (\Sigma w)_i / \sigma_p(w)$ and relative risk contribution $r_i(w) = \mathrm{RC}_i(w) / \sigma_p(w)$.

By Maillard, Roncalli & Teïletche (2010) and Spinu (2013), minimizing the strictly convex log-barrier objective over $y \in \mathbb{R}_{++}^N$,
$$\phi(y) = \frac{1}{2} y^\top \Sigma y - \sum_{i=1}^N b_i \ln y_i,$$
yields the unique global minimizer $y^*$ satisfying $y_i^* (\Sigma y^*)_i = b_i$, with normalized weights $w^* = y^* / (\mathbf{1}_N^\top y^*)$ and volatility $\sigma_p(w^*) = 1 / (\mathbf{1}_N^\top y^*)$.

Three solvers are implemented from a diagonal-exact warm start $y_i^{(0)} \propto \sqrt{b_i / \Sigma_{ii}}$:
- **CCD** (Griveau-Billion, Richard & Roncalli 2013): Incremental $O(N^2)$ sweep with cancellation-free quadratic root.
- **Damped Newton** (Spinu 2013): Cholesky solve of $H_k = \Sigma + \operatorname{diag}(b \oslash y^{\circ 2})$ with fraction-to-the-boundary ($\tau = 0.99$) Armijo backtracking.
- **Hybrid (default):** 5 CCD warm-start sweeps followed by quadratically convergent Damped Newton (`rc_tol = 1e-12`, `grad_tol = 1e-12`).

### 3.3 Hierarchical Risk Parity (HRP)

Following López de Prado (2016), HRP allocates without inverting $\Sigma$ in three deterministic stages:

1. **Distance & Clustering:** Correlation angular distance $d_{ij} = \sqrt{\frac{1}{2}(1 - \rho_{ij})}$ and optional Euclidean distance-of-distances $\tilde{d}_{ij} = \|D_{:,i} - D_{:,j}\|_2$, clustered via Lance-Williams updates (`Single`, `Complete`, `Average`, and `Ward` / Murtagh & Legendre 2014 `ward.D2`) with deterministic lexicographic tie-breaking.
2. **Quasi-Diagonalization:** Left-before-right DFS leaf seriation $\pi$ matching SciPy `leaves_list`.
3. **Recursive Bisection ($O(N^2)$):** Recursively bisect cluster $C$ at $m = \lfloor |C| / 2 \rfloor$, evaluate subcluster variance $\tilde{V}(S) = v^\top \Sigma_{S,S} v$ (inverse-variance, minimum-variance, or equal-weight), and rescale $w_{C_L} \leftarrow \alpha w_{C_L}$, $w_{C_R} \leftarrow (1 - \alpha) w_{C_R}$ where $\alpha = \tilde{V}(C_R) / (\tilde{V}(C_L) + \tilde{V}(C_R))$.

### 3.4 Multi-Asset Fractional Kelly Growth-Optimal Allocation

For Kelly fraction $\kappa \in (0, 1]$ (risk aversion $\gamma = 1/\kappa$), `kelly-core` supports two objectives over box $\mathcal{B}(l, u)$, box-simplex $\mathcal{C}_{=}(l, u, s)$, or capped-budget $\mathcal{C}_{\le}(l, u, L_{\max})$ constraints:

- **Quadratic continuous-time approximation:**
  $$\max_{w \in \mathcal{C}}\; g_\kappa(w) = r_f + w^\top (\mu - r_f \mathbf{1}_N) - \frac{1}{2\kappa} w^\top \Sigma w.$$
- **Exact discrete-time empirical log-growth / CRRA utility** with gross wealth factor $s_t(w) = 1 + r_{f,t} + w^\top \tilde{r}_t > 0$:
  $$\max_{w \in \mathcal{C} \cap \mathcal{D}}\; \frac{1}{T}\sum_{t=1}^T \ln s_t(w) \quad (\kappa = 1), \qquad \max_{w \in \mathcal{C} \cap \mathcal{D}}\; \frac{1}{T}\sum_{t=1}^T \frac{s_t(w)^{1 - \gamma} - 1}{1 - \gamma} \quad (\kappa < 1),$$
  evaluated with cancellation-free `ln_1p` and `exp_m1` (plus optional cash-blend scaling $w_\kappa = \kappa w_{\text{full}}^*$).

Both objectives are solved with Bertsekas (1982) active-set / reduced-KKT Projected Newton using exact $O(N \log N)$ Euclidean box-simplex projection, safeguarded Barzilai-Borwein fallback, and solvency-guarded Armijo backtracking to `kkt_tol = 1e-12`.

### 3.5 Purged & Embargoed Walk-Forward Backtesting & Inference

For fold $k$ with test slice $[\tau_k^{\text{test,start}}, \tau_k^{\text{test,end}})$ and purge gap $p \ge 0$, every training index satisfies $t < \tau_k^{\text{test,start}} - p$ (rolling or expanding). Purged K-Fold splits additionally enforce post-test embargo $[\tau^{\text{test,end}}, \tau^{\text{test,end}} + e)$.

Independent fold optimizations execute in parallel across cores via `std::thread::scope`, then stitch chronologically for exact mark-to-market risky/cash weight drift and proportional + quadratic transaction costs. Reported inference includes:
- Cumulative return, CAGR, annualized Sharpe & Sortino (full-$M$ downside deviation), max drawdown, Calmar, Ulcer Index, and Rockafellar-Uryasev (2000) empirical $\mathrm{VaR}_\alpha / \mathrm{CVaR}_\alpha$.
- Non-normal **Probabilistic Sharpe Ratio (PSR)** and **Deflated Sharpe Ratio (DSR)** (Bailey & López de Prado 2012, 2014).
- Bit-deterministic multi-core **stationary block bootstrap** percentile CIs (Politis & Romano 1994) seeded via `SplitMix64`.

### Academic References

1. **Maillard, S., Roncalli, T., & Teïletche, J. (2010).** The properties of equally weighted risk contribution portfolios. *Journal of Portfolio Management*, 36(4), 60–70.
2. **López de Prado, M. (2016).** Building diversified portfolios that outperform out-of-sample. *Journal of Portfolio Management*, 42(4), 59–69.
3. **Kelly, J. L., Jr. (1956).** A new interpretation of information rate. *Bell System Technical Journal*, 35(4), 917–926.
4. **MacLean, L. C., Thorp, E. O., & Ziemba, W. T. (Eds.) (2011).** *The Kelly Capital Growth Investment Criterion: Theory and Practice*. World Scientific Publishing.
5. **Bailey, D. H., & López de Prado, M. (2012).** The Sharpe ratio efficient frontier. *Journal of Risk*, 15(2), 3–44.
6. **Bailey, D. H., & López de Prado, M. (2014).** The deflated Sharpe ratio: Correcting for selection bias, backtest overfitting, and non-normality. *Journal of Portfolio Management*, 40(5), 94–107.
7. **Bertsekas, D. P. (1982).** Projected Newton methods for optimization problems with simple constraints. *SIAM Journal on Control and Optimization*, 20(2), 221–246.
8. **Chen, Y., Wiesel, A., Eldar, Y. C., & Hero, A. O. (2010).** Shrinkage algorithms for MMSE covariance estimation. *IEEE Transactions on Signal Processing*, 58(10), 5016–5029.
9. **Griveau-Billion, T., Richard, J.-C., & Roncalli, T. (2013).** A fast algorithm for computing high-dimensional risk parity portfolios. *SSRN Working Paper 2325255*.
10. **Ledoit, O., & Wolf, M. (2004a).** A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365–411.
11. **Ledoit, O., & Wolf, M. (2004b).** Honey, I shrunk the sample covariance matrix. *Journal of Portfolio Management*, 30(4), 110–119.
12. **López de Prado, M. (2018).** *Advances in Financial Machine Learning*. John Wiley & Sons.
13. **Murtagh, F., & Legendre, P. (2014).** Ward's hierarchical agglomerative clustering method: Which algorithms implement Ward's criterion? *Journal of Classification*, 31(3), 274–295.
14. **Politis, D. N., & Romano, J. P. (1994).** The stationary bootstrap. *Journal of the American Statistical Association*, 89(428), 1303–1313.
15. **Rockafellar, R. T., & Uryasev, S. (2000).** Optimization of conditional value-at-risk. *Journal of Risk*, 2(3), 21–41.
16. **Spinu, F. (2013).** An algorithm for computing risk parity weights. *SSRN Working Paper 2297383*.

---

## 4. Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
```

`crates/kelly-core/Cargo.toml` has an empty `[dependencies]` table; `crates/kelly-cli/Cargo.toml` depends solely on `kelly-core`. No network access, package downloads, or C/Fortran libraries are required.

### CLI Usage (`target/release/kelly`)

```bash
# Self-contained 30-asset x 756-day synthetic showcase
./target/release/kelly demo

# Full portfolio pipeline on real empirical panel (monthly returns)
./target/release/kelly estimate \
  --input benchmarks/data/empirical.csv \
  --periods-per-year 12 \
  --output estimate.json

# Machine-readable multi-method parity suite
./target/release/kelly parity \
  --input benchmarks/data/parity.csv \
  --output parity.json

# Cold + warm end-to-end and compute-only timing benchmark
./target/release/kelly bench \
  --input benchmarks/data/scale.csv \
  --runs 3 \
  --output bench.json
```

Component subcommands (`cov`, `erc`, `hrp`, `kelly`, `backtest`) accept `--threads`, `--date-col`, `--rf-col`, `--rf`, `--missing drop-row|drop-col|error`, `--periods-per-year`, and `--fraction`. Run `./target/release/kelly help` for full usage.

### Rust Library API (`kelly-core`)

```rust
use std::path::Path;
use kelly_core::{
    estimate_covariance, run_walk_forward, solve_erc, solve_hrp, solve_kelly_quadratic,
    CovarianceEstimator, DofConvention, HrpConfig, KellyConfig, KellyConstraints,
    MissingPolicy, Result, ReturnPanel, RiskBudgetConfig, ShrinkageTarget, WalkForwardConfig,
};

fn run_pipeline(csv_path: &Path) -> Result<()> {
    let panel = ReturnPanel::from_wide_csv_auto(
        csv_path,
        None,
        None,
        MissingPolicy::DropRow,
    )?;
    let n = panel.returns.ncols();

    let cov = estimate_covariance(
        &panel.returns,
        CovarianceEstimator::LedoitWolf {
            target: ShrinkageTarget::ConstantCorrelation,
            ddof: DofConvention::Unbiased,
        },
    )?;

    let erc = solve_erc(&cov.covariance, &RiskBudgetConfig::default())?;
    let hrp = solve_hrp(&cov.covariance, &HrpConfig::default())?;
    let kelly = solve_kelly_quadratic(
        &cov.mean,
        &cov.covariance,
        &KellyConstraints::long_only_capped(n, 0.25, 1.0),
        &KellyConfig::default(),
    )?;
    let backtest = run_walk_forward(&panel, &WalkForwardConfig::default())?;

    println!(
        "ERC vol={:.6}, HRP vol={:.6}, Kelly g={:.6}, WF Sharpe={:.4} ({} folds)",
        erc.portfolio_volatility,
        hrp.portfolio_volatility,
        kelly.quadratic_log_growth,
        backtest.metrics.annualized_sharpe,
        backtest.folds.len(),
    );
    Ok(())
}
```

### Foreign-Language Wrappers (Python, R & Stata)

Zero-extra-crate wrappers invoke the compiled `kelly` binary directly (`KELLY_BIN`, `CARGO_TARGET_DIR`, `./target/release/kelly`, or `PATH`) with lossless IEEE-754 CSV/JSON marshaling and no PyO3/extendr/C-plugin build chain:

- **Python ([`wrappers/python/kelly_py.py`](wrappers/python/kelly_py.py))** — accepts NumPy 2-D arrays, pandas DataFrames, or CSV paths; returns typed dataclasses with `numpy.ndarray` weights, risk contributions, and bootstrap CIs (`estimate`, `erc`, `hrp`, `kelly`, `backtest`, `covariance`, `KellyClient`):

  ```python
  import sys, numpy as np
  sys.path.insert(0, "wrappers/python")
  import kelly_py as kp

  res = kp.estimate(returns_2d, assets=["SP500", "UST10Y", "GOLD"], fraction=0.5)
  erc_w = res.erc.weights          # np.ndarray (float64)
  wf_sr = res.walk_forward.annualized_sharpe
  ```

  Run built-in doctests and example: `python3 -m doctest -v wrappers/python/kelly_py.py && python3 wrappers/python/kelly_py.py`.

- **R ([`wrappers/r/kelly.R`](wrappers/r/kelly.R))** — marshals matrices, `data.frame`, `data.table`, or CSV paths via `data.table::fwrite` (with base-R fallback) and parses JSON in pure base R (zero `jsonlite` dependency), returning tidy R lists and `data.frame`s (`kelly_estimate`, `kelly_erc`, `kelly_hrp`, `kelly_allocate`, `kelly_backtest`, `kelly_cov`, unified `kelly()`):

  ```r
  source("wrappers/r/kelly.R")
  res <- kelly_estimate(returns_df, fraction = 0.5, train_window = 126, rebalance_step = 21)
  res$weights       # tidy data.frame: asset, erc, hrp_single, hrp_ward, kelly_quadratic, kelly_empirical
  res$walk_forward  # 1-row data.frame of purged walk-forward metrics
  ```

  Run self-test: `Rscript wrappers/r/kelly.R`.

- **Stata ([`wrappers/stata/kelly.ado`](wrappers/stata/kelly.ado))** — zero-SSC `.ado` command wrapping `kelly` via lossless Mata temporary CSV export + `shell` + pure-Mata JSON parser, storing matrices (`e(b)`, `e(weights)`, `e(w_erc)`, …) and scalars (`erc_vol`, `hrp_ward_vol`, `kelly_emp_log_growth`, `wf_sharpe`, `wf_max_dd`, `lw_shrinkage`, …) into **both `e()` and `r()`**:

  ```stata
  adopath ++ "wrappers/stata"
  kelly sp500 ust10y gold, date(t) rfvar(rf) trainwindow(126) rebalancestep(21) purge(5)
  display e(erc_vol) "  " r(wf_sharpe)
  matrix list e(weights)

  * Component subcommands: erc, hrp, kelly, backtest, cov
  kelly sp500 ust10y gold, subcmd(backtest) strategy(hrp-ward) window(expanding) bootstrap(200)
  ```

---

## 5. Numerical Parity & Verification

Parity target across all estimators: **$\le 10^{-9}$** absolute difference in IEEE-754 `f64`.

### Cross-Engine Scalar Agreement (`benchmarks/results.json`)

| Comparison | Dataset | Max Abs Diff (Estimators) | Target | Status |
| :--- | :--- | ---: | ---: | :---: |
| Rust (`ms5`) vs Python 3.12 (`ms5`) | `parity.csv` ($756 \times 30$) | `3.33e-17` | `1.00e-09` | PASS |
| Rust (`ms5`) vs R 4.6.2 (`m5`) | `parity.csv` ($756 \times 30$) | `3.47e-17` | `1.00e-09` | PASS |
| Rust (`ms5`) vs StataNow 19.5 SE (`mm4`) | `parity.csv` ($756 \times 30$) | `2.08e-17` | `1.00e-09` | PASS |
| Rust (`ms5`) vs Python 3.12 (`ms5`) | `scale.csv` ($2{,}500 \times 200$) | `2.72e-15` | `1.00e-09` | PASS |
| Rust (`m5`) vs R 4.6.2 (`m5`) | `scale.csv` ($2{,}500 \times 200$) | `2.05e-15` | `1.00e-09` | PASS |
| Rust (`mm4`) vs StataNow 19.5 SE (`mm4`) | `scale.csv` ($2{,}500 \times 200$) | `1.94e-15` | `1.00e-09` | PASS |
| Rust (`m5` / `mm4` / `m4`) vs Rust (`ms5`) | `scale.csv` ($2{,}500 \times 200$) | `0.00e+00` | `1.00e-09` | PASS |

### Full-Vector Parity vs Python/NumPy/SciPy Oracle (`benchmarks/parity_report.json`)

| Dataset | Covariance | ERC | HRP | Kelly | Walk-Forward | Overall Max Diff | Exact Structural Checks |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `parity.csv` ($756 \times 30$) | `2.78e-17` | `3.57e-14` | `9.99e-16` | `4.71e-12` | `2.27e-14` | **`4.71e-12`** | 10 / 10 |
| `scale.csv` ($2{,}500 \times 200$) | `5.20e-17` | `1.20e-14` | `5.33e-15` | `1.71e-13` | `1.11e-14` | **`1.71e-13`** | 10 / 10 |
| `empirical.csv` ($796 \times 19$) | `3.33e-16` | `2.99e-14` | `8.88e-16` | `6.38e-13` | `1.23e-12` | **`1.23e-12`** | 10 / 10 |

All 10 structural checks pass on every dataset, including 100% identical HRP leaf seriation orderings across all four `(Single, Ward) x (Euclidean, Angular)` variants, fold counts, out-of-sample lengths, and max drawdown durations.

### Running Local Verification

```bash
# 100% local CI gate (zero .github/workflows files)
bash scripts/verify.sh

# Full-vector Rust vs Python/SciPy parity verification
python3 benchmarks/compare_parity.py
```

`scripts/verify.sh` enforces four sequential gates:
1. Confirms `0` files exist under `.github/workflows/`.
2. `cargo fmt --all -- --check`.
3. `cargo clippy --workspace --all-targets -- -D warnings`.
4. `cargo test --workspace --release` (core unit tests, integration/regression tests, and CLI tests).

---

## 6. Honest Limitations & Engineering Notes

- **Where pure Rust wins vs. where vendor BLAS wins.** On control-flow-heavy and iterative workloads—hierarchical clustering/bisection (`3.39x–65.87x`), multi-fold purged walk-forward backtests (`7.93x–9.18x`), and small-to-medium portfolios (`12.92x–20.66x` E2E)—pure base Rust dominates both latency and memory (`6.92–9.14 MB` vs `168.78–169.89 MB` RSS on small panels). Conversely, on single large dense matrix-multiply-dominated stages (`covariance` on $2{,}500 \times 200$: `3.38 ms` Rust vs `1.75 ms` NumPy; `kelly_empirical`: `8.46 ms` vs `5.81 ms`), NumPy's Apple Accelerate AMX BLAS beats pure scalar/auto-vectorized Rust loops. That is the explicit trade-off for zero external dependencies and self-contained builds.
- **Single-core vs. multi-core scaling.** Independent walk-forward folds and stationary bootstrap replicates parallelize cleanly via `std::thread::scope` (`ms5` 18T `34.43 ms` vs `m5` 10T `62.25 ms` on 107 folds) with bit-identical results across thread counts (`0.00e+00` cross-host diff). Small single-shot solves ($N \le 30$) execute single-threaded to avoid thread-spawn overhead.
- **Edge cases & failure modes:**
  - Singular or indefinite covariance matrices return `KellyError::NotPositiveDefinite` in ERC and Quadratic Kelly unless an explicit `ridge_eps` or Ledoit-Wolf shrinkage is applied. HRP remains well-defined on rank-deficient PSD matrices as long as all asset variances $\Sigma_{ii} > 0$.
  - Discrete-time empirical Kelly requires strict in-sample solvency ($1 + r_{f,t} + w^\top \tilde{r}_t > \epsilon_{\text{solv}}$ for all $t$); infeasible leverage or bankruptcy states return `KellyError::InsolventPortfolio`.
  - Equal-distance ties in agglomerative clustering break deterministically by lexicographic `(i, j)` index order; rounding differences in floating-point distances across external BLAS implementations can in principle flip degenerate leaf pairs, though all three benchmark datasets match SciPy seriation identically.
- **Benchmark coverage note.** Linux x86_64 (`rust_b1`) is `null` (not collected) in `benchmarks/results.json`. R 4.6.2 was benchmarked on `m5` and StataNow 19.5 SE on `mm4`; all reported speedups compare strictly against same-host Rust runs. Peak RSS is recorded by the Python harness in `benchmarks/results.json` and by both Rust and Python in `benchmarks/parity_report.json`.

---

## Documentation

- [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md) — Exact derivations, numerical stability primitives, edge cases, and complexity proofs.
- [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md) — Agency sources, date windows, and construction rules for the empirical panel.
- [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md) — Stage 7 adversarial numerical, econometric, and benchmark fairness audit.
- [`LICENSE`](LICENSE) — MIT License.
