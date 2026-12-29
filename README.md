# `kelly-rs`

**Risk Parity (ERC), Hierarchical Risk Parity (HRP), Fractional Kelly & Purged Walk-Forward Backtesting in Pure Base Rust**

`kelly-rs` is a zero-dependency quantitative portfolio optimization and out-of-sample backtesting library (`kelly-core`) and command-line tool (`kelly-cli`, binary `kelly`) implemented entirely in pure Rust `std`.

```text
kelly-core   0 external dependencies   #![forbid(unsafe_code)]   0 unwrap()/expect()
kelly-cli    depends only on kelly-core   no clap / serde / rand / BLAS crates
CI           100% local via scripts/verify.sh   0 .github/workflows/ files
```

---

## 1. Overview & Motivation

Empirical portfolio allocation and backtest validation pipelines tightly couple four stages:

1. Well-conditioned covariance estimation (Ledoit-Wolf identity and constant-correlation shrinkage, OAS, EWMA),
2. Convex or hierarchical allocation (Equal Risk Contribution / risk budgeting, Hierarchical Risk Parity, constrained Fractional Kelly),
3. Leak-free purged and embargoed walk-forward rebalancing with mark-to-market weight drift and proportional/quadratic transaction costs, and
4. Non-normal Sharpe ratio inference (Probabilistic Sharpe Ratio, Deflated Sharpe Ratio) and stationary block bootstrap confidence intervals.

Stitching these stages across Python, R, and Stata creates three recurring bottlenecks for quantitative researchers:

- **Cross-solver numerical drift.** Combining first-order black-box optimizers (`SLSQP`), naive `log(1 + x)` evaluations, mismatched degrees-of-freedom (`ddof`) conventions, and loose simplex projections produces $10^{-4}$ to $10^{-10}$ discrepancies in portfolio weights, dual multipliers, and log-growth rates.
- **Interpreter and single-threaded overhead.** While vendor BLAS accelerates a single large matrix product, rolling 100+ purged walk-forward folds, deterministic hierarchical clustering/bisection, and active-set Newton loops stall on interpreter dispatch and GIL serialization.
- **Fragile native supply chains.** Long-horizon replication breaks across BLAS/LAPACK ABI changes, Python wheel updates, and platform-specific C/Fortran toolchains.

`kelly-rs` eliminates all three by implementing the entire stack—dense row-major linear algebra (Cholesky, partial-pivoting LU, cyclic Jacobi eigendecomposition), Neumaier/Welford compensated arithmetic, normal/$t$/$F$/beta/gamma CDFs and quantiles, deterministic `xoshiro256++` and `SplitMix64` PRNGs, RFC-4180 CSV/JSON I/O, covariance shrinkage, portfolio optimizers, and `std::thread::scope` parallel walk-forward/bootstrap execution—in pure base Rust `std` with exhaustive `Result<T, KellyError>` error handling.

---

## 2. Live Measured Benchmarks

All timings, thread-scaling ratios, and cross-engine scalar comparisons in Tables 1–3 are read directly from [`benchmarks/results.json`](benchmarks/results.json), captured at `2026-12-29T17:22:19Z` on the 200-asset scale panel (`benchmarks/data/scale.csv`: $T = 2{,}500 \times N = 200$, 10-sector factor model, 107 purged walk-forward folds) and the 30-asset parity panel (`benchmarks/data/parity.csv`: $T = 756 \times N = 30$).

Every engine executes the identical second-order active-set Projected Newton solver (`kkt_tol = 1e-12`, cancellation-free `log1p`/`expm1`), Ledoit-Wolf constant-correlation estimator, Murtagh-Legendre `ward.D2` / Single linkage with left-before-right DFS seriation and IVP bisection, and 107-fold purged walk-forward accounting (see [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md) for the fairness audit that eliminated SciPy `SLSQP` asymmetry). Speedups in Tables 1 and 2 are computed **strictly within the same host**.

### Table 1 — Cross-Engine Scale Benchmark (`scale.csv`, $T = 2{,}500 \times N = 200$, Median of 3 Warm Runs)

| Host | Engine | Threads | Cold E2E (ms) | Median E2E (ms) | Min / Max E2E (ms) | Load (ms) | Compute (ms) | Peak RSS (MB) | Speedup vs Same-Host Rust (E2E / Compute) | Scale Scalar Max Abs Diff vs Rust |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: |
| `ms5` (Apple M5 Max, 18 cores) | **Rust `kelly` 0.1.0** | 18 | 43.86 | **24.51** | 24.13 / 24.80 | 3.76 | **20.79** | — | 1.00x / 1.00x | reference |
| `ms5` (Apple M5 Max, 18 cores) | Python 3.12.14 / NumPy 2.6.0 | — | 301.64 | 288.86 | 287.88 / 292.66 | 10.53 | 278.33 | 228.88 | **11.78x / 13.39x** | `2.16e-15` |
| `m5` (Apple M5, 10 cores) | **Rust `kelly` 0.1.0** | 10 | 52.57 | **41.78** | 41.31 / 42.57 | 4.47 | **37.31** | — | 1.00x / 1.00x | reference |
| `m5` (Apple M5, 10 cores) | R 4.6.2 (2026-10-29) | — | — | 557.00 | 555.00 / 599.00 | — | 542.00 | — | **13.33x / 14.53x** | `2.61e-15` |
| `m4` (Apple M4, 10 cores) | **Rust `kelly` 0.1.0** | 10 | 67.70 | **66.66** | 66.23 / 67.03 | 4.29 | **62.45** | — | 1.00x / 1.00x | reference |
| `m4` (Apple M4, 10 cores) | Python 3.12.13 / NumPy 2.6.0 | — | 357.29 | 346.06 | 343.61 / 347.41 | 10.54 | 335.52 | 213.28 | **5.19x / 5.37x** | `2.16e-15` |
| `mm4` (Apple M4 Mac mini, 10 cores) | **Rust `kelly` 0.1.0** | 10 | 102.47 | **89.80** | 89.14 / 90.60 | 5.22 | **84.58** | — | 1.00x / 1.00x | reference |
| `mm4` (Apple M4 Mac mini, 10 cores) | StataNow 19.5 SE | — | — | 1,311.00 | 1,296.00 / 1,367.00 | — | 1,082.00 | — | **14.60x / 12.79x** | `2.50e-15` |
| `b1` (Linux x86_64) | Rust (`rust_b1`) | — | — | *skipped (`null`)* | — | — | — | — | — | — |

Notes:
- `—` indicates fields not separately recorded by that harness in `benchmarks/results.json`.
- `rust_b1` is `null` in `benchmarks/results.json` (not populated in this capture).
- Cross-host Rust determinism across `rust_ms5` (18T), `rust_m5` (10T), `rust_m4` (10T), and `rust_mm4` (10T): `<= 3.47e-18` maximum absolute difference across all economic `key_estimates` (`1.11e-16` including KKT residual diagnostics).

### Table 2 — Per-Stage Compute Breakdown on `scale.csv` ($T = 2{,}500 \times N = 200$, Median ms)

| Stage | `ms5` Rust (18T) | `ms5` Python | Speedup | `m5` Rust (10T) | `m5` R 4.6.2 | Speedup | `m4` Rust (10T) | `m4` Python | Speedup | `mm4` Rust (10T) | `mm4` StataNow 19.5 | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `covariance` (LW-CC) | 1.98 | 1.75 | 0.88x | 2.86 | 6.00 | 2.10x | 4.84 | 1.92 | 0.40x | 9.20 | 40.00 | 4.35x |
| `erc` (Hybrid CCD+Newton) | 0.55 | 1.34 | 2.44x | 0.62 | 2.00 | 3.21x | 0.61 | 1.70 | 2.80x | 0.64 | 3.00 | 4.66x |
| `hrp_single` | 0.68 | 2.72 | 3.99x | 0.71 | 5.00 | 7.09x | 0.68 | 3.07 | 4.49x | 0.79 | 44.00 | 55.67x |
| `hrp_ward` | 0.64 | 2.75 | 4.32x | 0.64 | 5.00 | 7.83x | 0.62 | 3.12 | 5.03x | 0.75 | 44.00 | 58.47x |
| `kelly_quadratic` | 0.53 | 1.37 | 2.60x | 0.60 | 3.00 | 5.02x | 0.56 | 1.63 | 2.91x | 0.59 | 4.00 | 6.82x |
| `kelly_empirical` | 3.41 | 5.91 | 1.73x | 3.94 | 12.00 | 3.04x | 4.15 | 6.34 | 1.53x | 5.40 | 35.00 | 6.49x |
| `walk_forward` (107 folds) | 13.00 | 262.57 | **20.19x** | 27.96 | 509.00 | **18.20x** | 50.98 | 317.74 | **6.23x** | 67.24 | 914.00 | **13.59x** |
| **Total Compute** | **20.79** | **278.33** | **13.39x** | **37.31** | **542.00** | **14.53x** | **62.45** | **335.52** | **5.37x** | **84.58** | **1,082.00** | **12.79x** |
| **Total End-to-End** | **24.51** | **288.86** | **11.78x** | **41.78** | **557.00** | **13.33x** | **66.66** | **346.06** | **5.19x** | **89.80** | **1,311.00** | **14.60x** |

*`covariance` is the single stage where NumPy edges out pure zero-dependency Rust (`1.75 ms` vs `1.98 ms` on `ms5`, `1.92 ms` vs `4.84 ms` on `m4`) because NumPy dispatches dense matrix multiplications to Apple Accelerate AMX BLAS; see Section 6.*

### Table 3 — Rust Multi-Core Thread Scaling on `scale.csv` (`benchmarks/results.json`)

| Host | 1-Thread E2E (ms) | $N$-Thread E2E (ms) | Threads ($N$) | E2E Speedup | 1-Thread Compute (ms) | $N$-Thread Compute (ms) | Compute Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ms5` (Apple M5 Max) | 175.89 | 24.51 | 18 | **7.18x** | 172.12 | 20.79 | **8.28x** |
| `m5` (Apple M5) | 190.97 | 41.78 | 10 | **4.57x** | 186.69 | 37.31 | **5.00x** |
| `m4` (Apple M4) | 365.68 | 66.66 | 10 | **5.49x** | 361.38 | 62.45 | **5.79x** |
| `mm4` (Apple M4 Mac mini) | 382.44 | 89.80 | 10 | **4.26x** | 377.25 | 84.58 | **4.46x** |

### Parity & Empirical Panel Metrics (`benchmarks/results.json`)

- **Parity Suite (`parity.csv`, $756 \times 30$):** `rust_parity` completes the full multi-estimator parity battery in **`5.41 ms`** (`5.409334 ms`), compared against `55.02 ms` (`python_ms5` parity suite; single-run bench `20.51 ms` E2E / `18.87 ms` compute, `169.66 MB` peak RSS), `62.82 ms` (`python_m4` parity suite; single-run bench `23.56 ms` E2E / `22.03 ms` compute, `148.27 MB` peak RSS), `130.00 ms` (`r_m5`), and `200.00 ms` (`stata_mm4`).
- **Real Empirical Fleet Panel (`benchmarks/data/empirical.csv`, $796 \times 19$, `1960-02-01` to `2026-05-01`):** Constructed strictly without imputation from Robert J. Shiller *Irrational Exuberance* (`SHILLER_SP500_NOM_TR`, `SHILLER_US10Y_NOM_TR`, monthly `rf` from `long_rate_gs10`) and 17 complete World Bank Commodity Markets "Pink Sheet" nominal series, paired with Cboe `VIX` daily history (`2003-12-11` to `2026-12-14`) for volatility-regime conditioning (full provenance in [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md); full replication tables in [`docs/EMPIRICAL_RESULTS.md`](docs/EMPIRICAL_RESULTS.md)).
- **Key Empirical Estimates Recorded in `benchmarks/results.json` (`python_ms5`, `29.68 ms` E2E / `28.34 ms` compute, `228.98 MB` peak RSS; matching Rust to `1.22e-12` in [`benchmarks/parity_report.json`](benchmarks/parity_report.json)):**
  - Ledoit-Wolf constant-correlation shrinkage intensity: `0.185101`
  - ERC monthly portfolio volatility: `0.015782` (`1.578%`/month)
  - HRP monthly portfolio volatility (Single / Ward): `0.011949` / `0.012216`
  - Half-Kelly monthly log-growth (quadratic / empirical): `0.008899` / `0.008950`
  - 26-fold purged walk-forward annualized Sharpe: `0.012949`, max drawdown: `0.277016` (`27.70%`)

---

## 3. Mathematical Formulation & Implemented Estimators

Complete derivations, numerical stability proofs, and edge-case policies are documented in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

### 3.1 Covariance & Linear Shrinkage

Let $R \in \mathbb{R}^{T \times N}$ contain discrete-time simple net returns $r_{t,i} = P_{t,i}/P_{t-1,i} - 1 > -1$, $\hat{\mu} = \frac{1}{T} R^\top \mathbf{1}_T$ via Neumaier (1974) compensated summation, and centered matrix $X = R - \mathbf{1}_T \hat{\mu}^\top$.

- **Sample covariance (`ddof` $\nu \in \{0, 1\}$):** $S(\nu) = \frac{1}{T - \nu} X^\top X$ with exact symmetry enforcement.
- **EWMA covariance:** Normalized exponential weights $\omega_t = (1 - \lambda)\lambda^{T - t} / (1 - \lambda^T)$ with exact Bessel reliability denominator $1 - \sum_{t=1}^T \omega_t^2$.
- **Ledoit-Wolf scaled identity (Ledoit & Wolf 2004a):**
  $$\hat{\Sigma}_{\text{LW-id}} = \hat{\delta}_{\text{id}}^* m I_N + (1 - \hat{\delta}_{\text{id}}^*) S, \qquad m = \frac{1}{N}\operatorname{tr}(S), \qquad \hat{\delta}_{\text{id}}^* = \min\!\left(1, \frac{\bar{b}^2}{\hat{d}^2}\right).$$
- **Ledoit-Wolf constant correlation (Ledoit & Wolf 2004b, default):** Target $(F_{\text{cc}})_{ii} = s_{ii}$, $(F_{\text{cc}})_{ij} = \bar{r}\sqrt{s_{ii} s_{jj}}$ ($i \ne j$), with $\hat{\pi}$ and $\hat{\rho}$ evaluated in $O(T N^2)$ via elementwise powers $Y = X^{\circ 2}$ and $Z = X^{\circ 3}$:
  $$\hat{\Sigma}_{\text{LW-cc}} = \hat{\delta}_{\text{cc}}^* F_{\text{cc}} + (1 - \hat{\delta}_{\text{cc}}^*) S, \qquad \hat{\delta}_{\text{cc}}^* = \operatorname{clip}\!\left(\frac{\hat{\pi} - \hat{\rho}}{t\,\hat{\gamma}},\, 0,\, 1\right).$$
- **Oracle Approximating Shrinkage (OAS; Chen et al. 2010):** Closed-form Gaussian MMSE shrinkage toward $m I_N$ with finite-dimension $(1 - 2/N)$ corrections and cancellation-free $\|S - m I_N\|_F^2$.

### 3.2 Equal Risk Contribution (ERC) & General Risk Budgeting

Given $\Sigma \in \mathbb{S}_{++}^N$ and risk budget vector $b \in \Delta_N^\circ$ ($b_i = 1/N$ for ERC), Euler decomposition on $\sigma_p(w) = \sqrt{w^\top \Sigma w}$ yields:
$$\sigma_p(w) = \sum_{i=1}^N \mathrm{RC}_i(w), \qquad \mathrm{RC}_i(w) = \frac{w_i (\Sigma w)_i}{\sigma_p(w)}, \qquad r_i(w) = \frac{\mathrm{RC}_i(w)}{\sigma_p(w)} = b_i.$$

Following Maillard, Roncalli & Teiletche (2010) and Spinu (2013), minimizing the strictly convex, coercive log-barrier objective over $y \in \mathbb{R}_{++}^N$,
$$\phi(y) = \frac{1}{2} y^\top \Sigma y - \sum_{i=1}^N b_i \ln y_i,$$
produces the unique global minimizer $y^*$ satisfying $y_i^* (\Sigma y^*)_i = b_i$, recovering $w^* = y^* / (\mathbf{1}_N^\top y^*)$ and $\sigma_p(w^*) = 1 / (\mathbf{1}_N^\top y^*)$. Starting from the diagonal-exact warm start $y_i^{(0)} \propto \sqrt{b_i / \Sigma_{ii}}$, `kelly-core` implements:

- **CCD** (Griveau-Billion, Richard & Roncalli 2013): Incremental $O(N^2)$ coordinate sweep using cancellation-free quadratic root branches.
- **Damped Newton** (Spinu 2013): Cholesky solve of $H_k = \Sigma + \operatorname{diag}(b \oslash y^{\circ 2})$ with fraction-to-the-boundary ($\tau = 0.99$) Armijo backtracking.
- **Hybrid (default):** 5 CCD warm-start sweeps followed by quadratically convergent Damped Newton (`rc_tol = 1e-12`, `grad_tol = 1e-12`).

### 3.3 Hierarchical Risk Parity (HRP)

Following López de Prado (2016), HRP allocates without inverting $\Sigma$ in three deterministic stages:

1. **Correlation Distance & Clustering:** Angular metric $d_{ij} = \sqrt{\frac{1}{2}(1 - \rho_{ij})}$ and optional Euclidean distance-of-distances $\tilde{d}_{ij} = \|D_{:,i} - D_{:,j}\|_2$, clustered via Lance-Williams updates (`Single`, `Complete`, `Average`, and `Ward` matching Murtagh & Legendre 2014 `ward.D2` / SciPy `ward` squared-distance recurrence) with deterministic lexicographic tie-breaking.
2. **Quasi-Diagonalization:** Left-before-right DFS leaf seriation $\pi$ matching SciPy `leaves_list`.
3. **Recursive Bisection ($O(N^2)$):** Recursively bisect cluster $C$ at $m = \lfloor |C| / 2 \rfloor$, evaluate subcluster variance $\tilde{V}(S) = v^\top \Sigma_{S,S} v$ (`InverseVariance` default, `MinimumVariance`, or `EqualWeight`), and rescale $w_{C_L} \leftarrow \alpha w_{C_L}$, $w_{C_R} \leftarrow (1 - \alpha) w_{C_R}$ with $\alpha = \tilde{V}(C_R) / (\tilde{V}(C_L) + \tilde{V}(C_R))$.

### 3.4 Multi-Asset Fractional Kelly Growth-Optimal Allocation

For Kelly fraction $\kappa \in (0, 1]$ (corresponding to relative risk aversion $\gamma = 1/\kappa \ge 1$), `kelly-core` solves constrained growth maximization over box $\mathcal{B}(l, u)$, box-simplex $\mathcal{C}_{=}(l, u, s)$, or capped-budget $\mathcal{C}_{\le}(l, u, L_{\max})$ sets:

- **Quadratic continuous-time approximation:**
  $$\max_{w \in \mathcal{C}}\; g_\kappa(w) = r_f + w^\top (\mu - r_f \mathbf{1}_N) - \frac{1}{2\kappa} w^\top \Sigma w.$$
- **Exact discrete-time empirical log-growth / CRRA utility** over the solvency polytope $\mathcal{D} = \{w : s_t(w) = 1 + r_{f,t} + w^\top \tilde{r}_t > 0\;\forall t\}$:
  $$\max_{w \in \mathcal{C} \cap \mathcal{D}}\; \frac{1}{T}\sum_{t=1}^T \ln s_t(w) \quad (\kappa = 1), \qquad \max_{w \in \mathcal{C} \cap \mathcal{D}}\; \frac{1}{T}\sum_{t=1}^T \frac{s_t(w)^{1 - \gamma} - 1}{1 - \gamma} \quad (\kappa < 1),$$
  evaluated with cancellation-free `ln_1p` and `exp_m1` (with optional cash-blend scaling $w_\kappa = \kappa w_{\text{full}}^*$).

Both objectives use Bertsekas (1982) active-set / reduced-KKT Projected Newton with exact $O(N \log N)$ Euclidean box-simplex projection, safeguarded Barzilai-Borwein fallback, and solvency-guarded Armijo backtracking to `kkt_tol = 1e-12`.

### 3.5 Purged & Embargoed Walk-Forward Backtesting & Inference

For fold $k$ with test window $[\tau_k^{\text{test,start}}, \tau_k^{\text{test,end}})$ and purge gap $p \ge 0$, every training index satisfies $t < \tau_k^{\text{test,start}} - p$ (rolling or expanding). Purged K-Fold splits additionally exclude post-test embargo indices $[\tau^{\text{test,end}}, \tau^{\text{test,end}} + e)$.

Fold optimizations execute in parallel across cores via `std::thread::scope` and stitch chronologically with exact mark-to-market risky/cash weight drift and proportional + quadratic transaction costs. Reported inference includes cumulative return, CAGR, annualized Sharpe and Sortino (full-$M$ downside deviation), max drawdown, Calmar, Ulcer Index, Rockafellar-Uryasev (2000) empirical $\mathrm{VaR}_\alpha / \mathrm{CVaR}_\alpha$, non-normal **Probabilistic Sharpe Ratio (PSR)** and **Deflated Sharpe Ratio (DSR)** (Bailey & López de Prado 2012, 2014), and bit-deterministic multi-core **stationary block bootstrap** percentile CIs (Politis & Romano 1994).

### Academic Citations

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

`crates/kelly-core/Cargo.toml` has an empty `[dependencies]` table; `crates/kelly-cli/Cargo.toml` depends solely on `kelly-core`. No network access, external crates, or C/Fortran toolchains are required.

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

Zero-dependency wrappers invoke the compiled `kelly` binary directly (`KELLY_BIN`, `CARGO_TARGET_DIR`, `./target/release/kelly`, or `PATH`) with lossless IEEE-754 CSV/JSON marshaling:

- **Python ([`wrappers/python/kelly_py.py`](wrappers/python/kelly_py.py)):** Accepts NumPy 2-D arrays, pandas DataFrames, or CSV paths; returns typed dataclasses (`estimate`, `erc`, `hrp`, `kelly`, `backtest`, `covariance`, `KellyClient`).
- **R ([`wrappers/r/kelly.R`](wrappers/r/kelly.R)):** Pure base-R JSON parser + `data.table::fwrite` (with base-R fallback), returning tidy `data.frame`s (`kelly_estimate`, `kelly_erc`, `kelly_hrp`, `kelly_allocate`, `kelly_backtest`, `kelly_cov`).
- **Stata ([`wrappers/stata/kelly.ado`](wrappers/stata/kelly.ado)):** Zero-SSC `.ado` command via Mata CSV export and pure-Mata JSON parsing, storing matrices and scalars into both `e()` and `r()`.

### Replication Examples

```bash
# Monte Carlo finite-sample Sharpe/covariance study + 7-strategy empirical horse race
cargo run --release --example phd_replication

# Full Shiller + World Bank Pink Sheet + Cboe VIX empirical replication (docs/EMPIRICAL_RESULTS.md)
python3 examples/real_data_analysis.py
```

---

## 5. Numerical Parity & Verification

Parity target across all estimators: **$\le 10^{-9}$** maximum absolute discrepancy in IEEE-754 `f64`.

### Cross-Engine Scalar Agreement (`benchmarks/results.json`)

| Comparison | Dataset | Max Abs Diff (Estimators) | Target | Status |
| :--- | :--- | ---: | ---: | :---: |
| Rust (`rust_parity`) vs Python 3.12 (`python_ms5`) | `parity.csv` ($756 \times 30$) | `3.29e-17` | `1.00e-09` | PASS |
| Rust (`rust_parity`) vs R 4.6.2 (`r_m5`) | `parity.csv` ($756 \times 30$) | `1.39e-17` | `1.00e-09` | PASS |
| Rust (`rust_parity`) vs StataNow 19.5 SE (`stata_mm4`) | `parity.csv` ($756 \times 30$) | `6.94e-18` | `1.00e-09` | PASS |
| Rust (`rust_ms5`) vs Python 3.12 (`python_ms5`) | `scale.csv` ($2{,}500 \times 200$) | `2.16e-15` | `1.00e-09` | PASS |
| Rust (`rust_m5`) vs R 4.6.2 (`r_m5`) | `scale.csv` ($2{,}500 \times 200$) | `2.61e-15` | `1.00e-09` | PASS |
| Rust (`rust_mm4`) vs StataNow 19.5 SE (`stata_mm4`) | `scale.csv` ($2{,}500 \times 200$) | `2.50e-15` | `1.00e-09` | PASS |
| Rust (`m5` / `m4` / `mm4`) vs Rust (`ms5`) | `scale.csv` ($2{,}500 \times 200$) | `3.47e-18` | `1.00e-09` | PASS |

### Full-Vector Parity vs Python/NumPy/SciPy Oracle (`benchmarks/parity_report.json`)

| Dataset | Covariance | ERC | HRP | Kelly | Walk-Forward | Overall Max Diff | Exact Structural Checks |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `parity.csv` ($756 \times 30$) | `1.04e-17` | `3.57e-14` | `9.99e-16` | `4.71e-12` | `2.08e-14` | **`4.71e-12`** | 10 / 10 |
| `scale.csv` ($2{,}500 \times 200$) | `4.16e-17` | `1.20e-14` | `3.55e-15` | `1.17e-13` | `1.11e-14` | **`1.17e-13`** | 10 / 10 |
| `empirical.csv` ($796 \times 19$) | `7.77e-16` | `2.99e-14` | `6.11e-16` | `4.42e-13` | `1.22e-12` | **`1.22e-12`** | 10 / 10 |

All 10 structural checks pass on every dataset, including 100% identical HRP leaf seriation orderings across all four `(Single, Ward) x (Euclidean, Angular)` variants, fold counts, out-of-sample lengths, and max drawdown durations.

### Local Verification Gates

```bash
# 100% local CI gate (0 .github/workflows files, fmt, clippy, release tests)
bash scripts/verify.sh

# Full-vector Rust vs Python/NumPy/SciPy parity verification
python3 benchmarks/compare_parity.py
```

`scripts/verify.sh` enforces four sequential gates:
1. Confirms `0` files exist under `.github/workflows/`.
2. `cargo fmt --all -- --check`.
3. `cargo clippy --workspace --all-targets -- -D warnings`.
4. `cargo test --workspace --release`.

---

## 6. Honest Limitations & Engineering Notes

- **Where pure Rust wins vs. where vendor BLAS wins.** On control-flow-heavy and multi-fold workloads—hierarchical clustering and recursive bisection (`3.99x–58.47x`), 107-fold purged walk-forward backtests (`6.23x–20.19x`), ERC (`2.44x–4.66x`), Quadratic Kelly (`2.60x–6.82x`), and Empirical Kelly (`1.53x–6.49x`)—pure base Rust leads every reference engine in `benchmarks/results.json`. Conversely, on the single dense matrix-multiply-bound `covariance` stage ($2{,}500 \times 200$), NumPy's Apple Accelerate AMX BLAS is faster (`1.75 ms` vs `1.98 ms` on `ms5`; `1.92 ms` vs `4.84 ms` on `m4`). That is the deliberate engineering trade-off for zero external dependencies and reproducible self-contained builds.
- **Single-core vs. multi-core scaling.** Independent purged walk-forward folds and stationary bootstrap replicates parallelize via `std::thread::scope`, yielding `7.18x` E2E / `8.28x` compute speedup on `ms5` (1T `175.89 ms` -> 18T `24.51 ms`) and `4.26x–5.49x` E2E across 10-core M4/M5 hosts while preserving `<= 3.47e-18` cross-host determinism. Single-shot solves on small panels ($N \le 30$) execute single-threaded to avoid thread-spawn overhead.
- **Known edge cases & failure modes:**
  - Singular or indefinite covariance matrices return `KellyError::NotPositiveDefinite` in ERC and Quadratic Kelly unless an explicit `ridge_eps` or Ledoit-Wolf shrinkage is used. HRP remains well-defined on rank-deficient PSD matrices as long as all asset variances $\Sigma_{ii} > 0$.
  - Discrete-time empirical Kelly requires strict in-sample solvency ($1 + r_{f,t} + w^\top \tilde{r}_t > \epsilon_{\text{solv}}$ for all $t$); infeasible leverage or bankruptcy states return `KellyError::InsolventPortfolio`.
  - Equal-distance ties in agglomerative clustering break deterministically by lexicographic `(i, j)` index order; rounding differences in floating-point distances across external BLAS backends can in principle flip degenerate leaf pairs, though all three benchmark datasets match SciPy seriation identically.
- **Benchmark coverage note.** In `benchmarks/results.json`, Linux x86_64 (`rust_b1`) is `null` (not collected during this capture), R 4.6.2 was benchmarked on `m5`, and StataNow 19.5 SE on `mm4`; all reported speedups compare strictly against same-host Rust runs. Peak RSS is recorded by the Python harness in `benchmarks/results.json` and by both Rust and Python in `benchmarks/parity_report.json`.

---

## Documentation

- [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md) — Exact derivations, numerical stability primitives, edge cases, and complexity proofs.
- [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md) — Agency sources, date windows, and construction rules for the empirical panel.
- [`docs/EMPIRICAL_RESULTS.md`](docs/EMPIRICAL_RESULTS.md) — Real-data empirical replication across Shiller, World Bank Pink Sheet, and Cboe VIX (`1960–2026`).
- [`docs/PHD_GUIDE.md`](docs/PHD_GUIDE.md) — Econometric and quantitative finance workflow and replication guide.
- [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md) — Stage 7 adversarial numerical, econometric, and benchmark fairness audit.
- [`LICENSE`](LICENSE) — MIT License.
