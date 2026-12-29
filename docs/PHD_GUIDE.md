# PhD Econometrics & Quantitative Finance Guide (`kelly-rs`)

A step-by-step methodological and replication guide for empirical asset allocation, covariance regularization, finite-sample Sharpe inference, and purged walk-forward backtesting using `kelly-rs` (`kelly-core` + `kelly-cli` + zero-dependency Python/R/Stata wrappers).

All numerical results in Section 5 were generated verbatim by `cargo run --release --example phd_replication` on `2026-12-29` (`1.04s` wall-clock). Cross-engine parity figures come directly from [`benchmarks/results.json`](../benchmarks/results.json) and [`benchmarks/parity_report.json`](../benchmarks/parity_report.json). For complete proofs and edge-case policies, see [`docs/MATH_SPEC.md`](MATH_SPEC.md).

---

## 1. End-to-End Empirical Asset-Allocation Pipeline

An auditable empirical portfolio study moves through four strictly separated stages to prevent look-ahead leakage, ill-conditioned inversions, and overstated *t*-statistics:

```text
[1] Return Panel Ingestion (simple net returns r_{t,i} > -1, aligned rf_t)
        |  ReturnPanel::from_wide_csv_auto(..., MissingPolicy::DropRow)
        v
[2] Covariance Regularization (fitted strictly on training slice [t_start, t_end))
        |  estimate_covariance(..., LedoitWolf { ConstantCorrelation | ScaledIdentity | OAS })
        v
[3] Portfolio Allocation (convex / hierarchical / constrained growth-optimal)
        |  solve_erc  |  solve_hrp  |  solve_kelly_quadratic  |  solve_kelly_empirical
        v
[4] Purged Walk-Forward & Non-Normal / Block-Bootstrap Inference
        |  run_walk_forward  ->  mark-to-market drift, TC, VaR/CVaR, PSR, DSR, stationary bootstrap CI
```

Key architectural guarantees in `kelly-core`:
- **Zero external dependencies, `#![forbid(unsafe_code)]`, zero `unwrap()`/`expect()`/`panic!()`** in library code (`Result<T, KellyError>` everywhere).
- **Bit-exact reproducibility** across thread counts (`std::thread::scope`) and hosts (`0.00e+00` cross-host scalar difference across `ms5`, `m5`, `m4`, and `mm4` in `benchmarks/results.json`).
- **Compensated IEEE-754 arithmetic**: Neumaier (1974) summation, cancellation-free `ln_1p`/`exp_m1`, Cholesky/Jacobi/LU factorizations, and exact $O(N \log N)$ Euclidean box-simplex projections.

---

## 2. Exact Equations & Identification Assumptions

### 2.1 Return Convention & Covariance Shrinkage

Let $R \in \mathbb{R}^{T \times N}$ contain **simple arithmetic returns** $r_{t,i} = P_{t,i}/P_{t-1,i} - 1 > -1$, with excess returns $\tilde{r}_t = r_t - r_{f,t}\mathbf{1}_N$ and residual cash weight $w_0 = 1 - \mathbf{1}_N^\top w$. Cross-sectional portfolio returns aggregate linearly only in simple returns:
$$R_{p,t}(w) = r_{f,t} + w^\top \tilde{r}_t.$$

Let $\hat{\mu} = \frac{1}{T} R^\top \mathbf{1}_T$, centered matrix $X = R - \mathbf{1}_T \hat{\mu}^\top$, and sample covariance $S(\nu) = \frac{1}{T-\nu} X^\top X$ ($\nu \in \{0, 1\}$).

- **Ledoit-Wolf Scaled Identity (2004a):**
  $$\hat{\Sigma}_{\text{LW-id}} = \hat{\delta}_{\text{id}}^* m I_N + (1 - \hat{\delta}_{\text{id}}^*) S, \qquad m = \frac{\operatorname{tr}(S)}{N}, \qquad \hat{\delta}_{\text{id}}^* = \min\!\left(1, \frac{\bar{b}^2}{\hat{d}^2}\right).$$
- **Ledoit-Wolf Constant Correlation (2004b, default):**
  $$(F_{\text{cc}})_{ii} = s_{ii}, \qquad (F_{\text{cc}})_{ij} = \bar{r}\sqrt{s_{ii} s_{jj}}\;\;(i \ne j), \qquad \hat{\Sigma}_{\text{LW-cc}} = \hat{\delta}_{\text{cc}}^* F_{\text{cc}} + (1 - \hat{\delta}_{\text{cc}}^*) S,$$
  where $\hat{\delta}_{\text{cc}}^* = \operatorname{clip}\!\left(\frac{\hat{\pi} - \hat{\rho}}{t\,\hat{\gamma}},\, 0,\, 1\right)$ minimizes asymptotic Frobenius expected loss $\mathbb{E}\|\hat{\Sigma} - \Sigma\|_F^2$ within the class of linear combinations of $S$ and $F_{\text{cc}}$.
- **Oracle Approximating Shrinkage (OAS, Chen et al. 2010):** Closed-form Gaussian MMSE shrinkage toward $m I_N$ with finite-sample $(1 - 2/N)$ corrections.
- **EWMA (`lambda in (0, 1)`):** Exponential weights $\omega_t = (1-\lambda)\lambda^{T-t}/(1-\lambda^T)$ with exact Bessel reliability denominator $1 - \sum_t \omega_t^2$.

**Identification / Regularity Assumptions:**
1. Covariance stationarity within each training window $W_{\text{train}}$ (or slow drift captured by EWMA).
2. Finite fourth moments ($\mathbb{E}[r_{t,i}^4] < \infty$) for consistency of $\hat{\pi}, \hat{\rho}$ in Ledoit-Wolf shrinkage.
3. Strict positive variances ($s_{ii} > 0$) for correlation extraction; $N/T$ bounded for sample covariance invertibility (shrinkage remains well-conditioned even when $T \le N$).

### 2.2 Equal Risk Contribution (ERC) & General Risk Budgeting

Given $\Sigma \in \mathbb{S}_{++}^N$ and risk budget $b \in \Delta_N^\circ$ ($b_i = 1/N$ for ERC), Euler's theorem on $\sigma_p(w) = \sqrt{w^\top \Sigma w}$ decomposes portfolio volatility exactly as:
$$\sigma_p(w) = \sum_{i=1}^N \mathrm{RC}_i(w), \qquad \mathrm{RC}_i(w) = \frac{w_i(\Sigma w)_i}{\sigma_p(w)}, \qquad r_i(w) = \frac{\mathrm{RC}_i(w)}{\sigma_p(w)} = b_i.$$

Following Spinu (2013), `kelly-core::erc::solve_erc` minimizes the strictly convex, coercive log-barrier program on $y \in \mathbb{R}_{++}^N$:
$$\min_{y \in \mathbb{R}_{++}^N}\; \phi(y) = \frac{1}{2} y^\top \Sigma y - \sum_{i=1}^N b_i \ln y_i, \qquad w^* = \frac{y^*}{\mathbf{1}_N^\top y^*}, \qquad \sigma_p(w^*) = \frac{1}{\mathbf{1}_N^\top y^*}.$$

Default solver `ErcSolverMethod::Hybrid { ccd_warm_sweeps: 5 }` runs 5 incremental $O(N^2)$ Cyclical Coordinate Descent sweeps followed by quadratically convergent Cholesky Damped Newton with fraction-to-the-boundary ($\tau = 0.99$) Armijo backtracking (`rc_tol = grad_tol = 1e-12`).

**Identification / Uniqueness:** Unique global optimum $w^* \in \Delta_N^\circ$ whenever $\Sigma \succ 0$ and $b_i > 0, \sum b_i = 1$. Universal volatility sandwich for ERC: $\sigma_p(w_{\text{MV}}) \le \sigma_p(w_{\text{ERC}}) \le \sigma_p(w_{\text{EW}})$.

**Effective Risk Bets:** $N_{\text{eff}}(w) = \left(\sum_{i=1}^N r_i(w)^2\right)^{-1} \in [1, N]$, achieving $N_{\text{eff}} = N$ identically at ERC.

### 2.3 Hierarchical Risk Parity (HRP)

Following López de Prado (2016) and Murtagh & Legendre (2014), HRP avoids inverting $\Sigma$ entirely via three deterministic stages:

1. **Metric & Clustering:** Angular correlation distance $d_{ij} = \sqrt{\frac{1}{2}(1 - \rho_{ij})}$ or Euclidean distance-of-distances $\tilde{d}_{ij} = \|D_{:,i} - D_{:,j}\|_2$, clustered via Lance-Williams updates (`Single`, `Complete`, `Average`, or `Ward` matching R `ward.D2` / SciPy `ward` squared-distance recurrence) with lexicographic tie-breaking.
2. **Quasi-Diagonalization:** Left-before-right DFS leaf seriation $\pi$ matching SciPy `leaves_list`.
3. **Recursive Bisection ($O(N^2)$):** Split each cluster $C$ at $m = \lfloor |C|/2 \rfloor$, compute subcluster variance $\tilde{V}(S) = v^\top \Sigma_{S,S} v$ (`InverseVariance` default, `MinimumVariance`, or `EqualWeight`), and rescale $w_{C_L} \leftarrow \alpha w_{C_L}$, $w_{C_R} \leftarrow (1-\alpha) w_{C_R}$ with $\alpha = \tilde{V}(C_R) / (\tilde{V}(C_L) + \tilde{V}(C_R))$.

**Identification / Assumptions:** Well-defined even for rank-deficient PSD matrices ($T < N$) provided all marginal variances $\Sigma_{ii} > 0$. Unlike ERC, HRP depends on the ordering of the dendrogram and is invariant only to variance-preserving permutations that do not flip exact distance ties.

### 2.4 Multi-Asset Fractional Kelly Growth-Optimal Allocation

For Kelly multiplier $\kappa \in (0, 1]$ (corresponding risk aversion $\gamma = 1/\kappa \ge 1$) over convex constraint polytope $\mathcal{C}$ (`BoxOnly`, `EqualitySum`, or `CappedSum`):

- **Quadratic continuous-time approximation** (`solve_kelly_quadratic`):
  $$\max_{w \in \mathcal{C}}\; g_\kappa(w) = r_f + w^\top(\mu - r_f\mathbf{1}_N) - \frac{1}{2\kappa} w^\top \Sigma w.$$
  Unconstrained optimum $w^*(\kappa) = \kappa \Sigma^{-1}(\mu - r_f\mathbf{1}_N)$ satisfies the **Half-Kelly theorem** ($\kappa = 1/2$): excess log-growth is $75\%$ of full Kelly while variance drops to $25\%$ (volatility drops by $50\%$).
- **Exact discrete-time empirical log-wealth / CRRA utility** (`solve_kelly_empirical`) over solvency polytope $\mathcal{D} = \{w : s_t(w) = 1 + r_{f,t} + w^\top \tilde{r}_t > \epsilon_{\text{solv}}\;\forall t\}$:
  $$\max_{w \in \mathcal{C} \cap \mathcal{D}}\; \begin{cases} \frac{1}{T}\sum_{t=1}^T \ln s_t(w) & \kappa = 1, \\[4pt] \frac{1}{T}\sum_{t=1}^T \frac{s_t(w)^{1-\gamma} - 1}{1 - \gamma} & \kappa \in (0, 1)\;\;(\text{CRRA mode}), \end{cases}$$
  solved via Bertsekas (1982) active-set / reduced-KKT Projected Newton with exact $O(N \log N)$ Euclidean box-simplex projection (`kkt_tol = 1e-12`). `FractionalScaling::CashBlend` alternatively solves full Kelly and scales risky weights by $\kappa$.

**Identification / Assumptions:** Requires known or accurately estimated $(\mu, \Sigma)$ (quadratic) or representative empirical distribution $R$ (empirical). Strict in-sample solvency is enforced; infeasible or bankrupt states return `KellyError::InsolventPortfolio`. Unlike ERC and HRP, Kelly directly maximizes growth using **expected returns $\mu$**, which makes it acutely sensitive to estimation error in finite samples (see Section 5.1).

### 2.5 Purged & Embargoed Walk-Forward Backtesting & Inference

For fold $k$, test window $[\tau_k^{\text{test,start}}, \tau_k^{\text{test,end}})$, purge gap $p \ge 0$, and embargo $e \ge 0$:
- **Zero-leakage invariant:** Every training index satisfies $t < \tau_k^{\text{test,start}} - p$ (`Rolling` or `Expanding`). In `build_purged_kfold_splits`, training indices also exclude $[\tau^{\text{test,end}}, \tau^{\text{test,end}} + e)$.
- **Exact mark-to-market drift & turnover:** Between rebalances, risky weights drift $w_{i,t+1} = w_{i,t}(1+r_{t,i})/(1+R_{p,t}^{\text{gross}})$, and proportional + quadratic costs deduct at fold entry: $\mathrm{TC}_k = c_{\text{prop}}\sum_i |w_{k,i}^* - w_{k,i}^{\text{pre}}| + c_{\text{imp}}\sum_i (w_{k,i}^* - w_{k,i}^{\text{pre}})^2$.
- **Rockafellar-Uryasev (2000) empirical $\mathrm{VaR}_\alpha$ / $\mathrm{CVaR}_\alpha$** on sorted losses $L_{(1)} \le \dots \le L_{(M)}$ ($k = \lceil \alpha M \rceil$):
  $$\mathrm{VaR}_\alpha = L_{(k)}, \qquad \mathrm{CVaR}_\alpha = \frac{1}{(1-\alpha)M}\left[\sum_{j=k+1}^M L_{(j)} + (k - \alpha M) L_{(k)}\right].$$
- **Probabilistic & Deflated Sharpe Ratios (Bailey & López de Prado 2012, 2014):** With non-annualized $\widehat{\mathrm{SR}} = \bar{e}/s_e$, sample skewness $\hat{\gamma}_3$, and **non-excess** kurtosis $\hat{\gamma}_4$ ($\hat{\gamma}_4 = 3$ for Gaussian):
  $$\widehat{\sigma}(\widehat{\mathrm{SR}}) = \sqrt{\frac{1 - \hat{\gamma}_3 \widehat{\mathrm{SR}} + \frac{\hat{\gamma}_4 - 1}{4}\widehat{\mathrm{SR}}^2}{M - 1}}, \qquad \mathrm{PSR}(\mathrm{SR}^*) = \Phi\!\left(\frac{\widehat{\mathrm{SR}} - \mathrm{SR}^*}{\widehat{\sigma}(\widehat{\mathrm{SR}})}\right).$$
  For $K_{\text{trials}} > 1$ strategies with cross-trial Sharpe variance $V_{\mathrm{SR}}$, $\mathrm{DSR} = \mathrm{PSR}(\mathrm{SR}_0^*)$ where:
  $$\mathrm{SR}_0^* = \sqrt{V_{\mathrm{SR}}}\left[(1 - \gamma_{\text{EM}})\,\Phi^{-1}\!\left(1 - \frac{1}{K_{\text{trials}}}\right) + \gamma_{\text{EM}}\,\Phi^{-1}\!\left(1 - \frac{1}{K_{\text{trials}} e}\right)\right].$$
- **Politis & Romano (1994) Stationary Block Bootstrap:** Circular geometric blocks of expected length $\bar{L}$ (default $\max(1, \lfloor M^{1/3}\rfloor)$) yield strictly stationary resampled return paths preserving short-run autocorrelation and volatility clustering for percentile CIs on Sharpe, CAGR, and max drawdown.

---

## 3. Common Econometric & Implementation Pitfalls

| Pitfall | Mathematical Consequence | Fix in `kelly-rs` |
| :--- | :--- | :--- |
| **Mixing log and simple returns cross-sectionally** | $\ln(1 + w^\top r_t) \ne w^\top \ln(1 + r_t)$ (Jensen's inequality bias proportional to asset variance) | Feed simple returns $r_{t,i} > -1$ to `ReturnPanel`; `kelly-core` applies `ln_1p` strictly to *portfolio* wealth factors $1 + R_{p,t}$. |
| **Inverting sample covariance when $N/T$ is non-negligible** | Marčenko-Pastur eigenvalue spreading inflates condition number $\kappa_2(S)$ and extreme short/long weights | Use `LedoitWolf { target: ConstantCorrelation }` (default) or `OAS`; monitor $\kappa_2(S) \to \kappa_2(\hat{\Sigma})$. |
| **Unregularized plug-in Kelly ("error maximization")** | Maximizing sample mean $\hat{\mu}$ amplifies sampling noise into extreme corner weights and massive in-sample growth optimism (+39.5%/yr bias at $T=60, N=10$ in Section 5.1) | Use fractional $\kappa \le 0.5$, tight box caps (`long_only_capped`), shrunk/Bayesian expected returns, or shift to mean-free allocators (ERC/HRP) when $\hat{\mu}$ is poorly identified. |
| **Ignoring autocorrelation & fat tails in Sharpe SEs** | Mertens PSR assumes i.i.d. returns; positive AR(1) ($\phi = 0.25$) inflates true long-run variance by $(1+\phi)/(1-\phi) = 1.667$, driving 95% CI coverage down to 80.5%–91.0% (Section 5.2) | Always pair PSR with `BootstrapConfig` (Politis-Romano stationary block bootstrap) and inspect sample skewness/kurtosis. |
| **Reporting only PSR after comparing $K$ strategies** | Multiple-testing / selection bias inflates apparent significance even under pure noise | Use two-pass DSR: compute $V_{\mathrm{SR}}$ across all $K_{\text{trials}}$ tested strategies and pass `(n_strategy_trials: K, trials_sharpe_variance: V_SR)` to `compute_performance_metrics`. |
| **Overlapping labels without purging/embargoing** | Training features leak into adjacent test labels, artificially boosting backtest Sharpe | Set `purge_window >= label_horizon` in `WalkForwardConfig` and `embargo_window > 0` in `build_purged_kfold_splits`. |
| **Omitting mark-to-market drift & rebalance costs** | Daily constant-weight re-scaling hides turnover; high-turnover mean-chasing strategies look falsely superior | `run_walk_forward` simulates intra-fold drift exactly and deducts proportional + quadratic costs; always run a `0 / 10 / 25 bps` sensitivity sweep. |
| **Cross-language numerical traps** | `ddof=0` vs `ddof=1`, R `ward.D` vs `ward.D2`, naive `log(1 + x)` cancellation, loose simplex projection tolerances | `kelly-rs` pins exact conventions in [`docs/MATH_SPEC.md`](MATH_SPEC.md); verify parity to $\le 10^{-9}$ with `benchmarks/compare_parity.py`. |

---

## 4. Diagnostic Interpretation Matrix

| `kelly-core` Diagnostic Field | Healthy Range | Warning Sign | Recommended Action |
| :--- | :--- | :--- | :--- |
| `cov.shrinkage_intensity` ($\hat{\delta}$) | `0.05 – 0.45` (typical finite-sample panels) | `> 0.70` or `== 1.0` | Sample $T$ is too short relative to $N$, or factor correlation dominates; lengthen $W_{\text{train}}$ or switch to HRP. |
| `SymmetricEigen::condition_number()` ($\kappa_2$) | `< 100` | `> 500` (near-collinear assets) | Remove duplicate/redundant series, increase shrinkage, or add explicit `ridge_eps` for ERC. |
| `erc.converged` & `erc.max_rc_error` | `true`, `< 1e-12` | `false` or `> 1e-8` | Inspect $\kappa_2(\Sigma)$ for near-singularity; apply LW-CC or `ridge_eps`. |
| `N_eff = 1 / sum(r_i^2)` | Near $N$ for ERC; $5\text{–}10$ for HRP on 12 assets | `< 3` on a diversified mandate | Single risk cluster dominates; inspect asset correlations or impose sleeve/box bounds. |
| `kelly.kkt_residual` & `kelly.converged` | `<= 1e-12`, `true` | `> 1e-9` or `InsolventPortfolio` | Check extreme negative returns ($r_{t,i} \approx -1$), tighten upper bounds, or lower `fraction`. |
| `kelly.active_lower_count + active_upper_count` | Small fraction of $N$ | Most assets pinned at `0` or `upper` | Plug-in $\hat{\mu}$ is pushing to corners; shrink means or compare against ERC/HRP. |
| `metrics.average_one_way_turnover` | `< 5%` / quarterly rebalance (risk-based) | `> 15%` / rebalance | Increase `rebalance_step`, lengthen `train_window`, or include higher `proportional_bps` / `quadratic_impact`. |
| `metrics.probabilistic_sharpe_ratio` (PSR) | `>= 0.95` (one-sided 5% vs `SR* = 0`) | `< 0.90` | Insufficient statistical evidence against zero excess return; check bootstrap CI. |
| `metrics.deflated_sharpe_ratio` (DSR) | `>= 0.95` after full $K_{\text{trials}}$ adjustment | Large drop `PSR - DSR` (`> 0.15`) | Apparent edge may be selection bias across tested specifications; report DSR prominently. |
| `metrics.bootstrap.sharpe_ann_ci` | Lower bound `> 0` | Wide CI straddling `0` | Do not claim out-of-sample alpha; extend evaluation horizon or report uncertainty directly. |
| `metrics.kurtosis` ($\hat{\gamma}_4$, non-excess) | `~3.0` (Gaussian) | `> 5.0` (fat tails) | Lean on `cvar` and stationary block bootstrap CIs rather than Gaussian Sharpe SEs. |

---

## 5. Worked Replication Summary (`examples/phd_replication.rs`)

Reproduce every table and publication-ready LaTeX `booktabs` + `threeparttable` snippet directly:

```bash
cargo run --release --example phd_replication
# Or supply a real empirical wide-format CSV (e.g., Shiller + World Bank Pink Sheet):
cargo run --release --example phd_replication -- --data benchmarks/data/empirical.csv
```

Measured runtime on this host: **Part 1A = `0.02s` | Part 1B = `1.01s` | Part 2 = `0.02s` | Total = `1.04s`** (covering 800 portfolio MC draws, 4,800 inference MC draws with 960,000 stationary bootstrap replicates, and 100-fold purged walk-forward backtests across 7 strategies plus a 3-point transaction-cost sweep).

### 5.1 Part 1A — Finite-Sample Covariance & Portfolio Estimation ($N = 10$, $S = 200$)

DGP: 3-sector correlated factor model ($\rho_{\text{intra}} = 0.60$, $\rho_{\text{inter}} = 0.15$, $\sigma_{\text{ann}} \in [10\%, 30\%]$, $\mu_{\text{ann}} \in [3\%, 12\%]$, daily $A = 252$).

| $T$ | $\|S-\Sigma_0\|_F$ | $\|\hat{\Sigma}_{\text{LW}}-\Sigma_0\|_F$ | $\kappa_2(S)$ | $\kappa_2(\hat{\Sigma}_{\text{LW}})$ | $\hat{\delta}$ | ERC(S) Bias / OOS (bps) | ERC(LW) Bias / OOS (bps) | HRP-W OOS (bps) | Half-Kelly Sample Bias / Shortfall (bps) |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | :---: |
| 60 | `0.00025` | `0.00024` | `48.6` | `31.3` | `0.342` | `-25.0` / `3.81` | `-18.0` / `3.06` | `8.81` | `+3946.5` / `243.6` |
| 120 | `0.00017` | `0.00017` | `39.4` | `32.1` | `0.188` | `-12.9` / `2.37` | `-10.7` / `2.02` | `3.70` | `+2566.9` / `253.2` |
| 252 | `0.00012` | `0.00012` | `36.4` | `33.2` | `0.096` | `-9.5` / `-0.76` | `-8.7` / `-0.72` | `2.30` | `+1708.5` / `242.9` |
| 504 | `0.00008` | `0.00008` | `35.2` | `33.7` | `0.049` | `+1.0` / `0.72` | `+1.3` / `0.70` | `0.40` | `+1136.9` / `228.5` |

**Interpretation:**
- At $T = 60$, LW-CC shrinks `34.2%` toward constant correlation, cutting the condition number from **`48.6` to `31.3`** and lowering ERC in-sample volatility bias (`-25.0 -> -18.0 bps`), true OOS excess volatility (`3.81 -> 3.06 bps`), and weight RMSE (`0.0484 -> 0.0400`).
- **Plug-in Kelly optimism trap:** Even with *exact* Ledoit-Wolf covariance, Half-Kelly using sample means reports **`+3,946.5 bps/yr` (`+39.5%/yr`)** in-sample log-growth optimism bias at $T=60$ (still `+1,136.9 bps/yr` at $T=504$) while suffering **`228.5–253.2 bps/yr`** true population log-growth shortfall vs. the oracle. Covariance shrinkage alone cannot cure mean-estimation error.

### 5.2 Part 1B — Finite-Sample Size, Power & 95% CI Coverage of Annualized Sharpe ($S = 200$, $B = 200$)

Selected cells from the 24-cell Monte Carlo table ($\sigma_{\text{ann}} = 15\%$, $A = 252$, nominal $\alpha = 5\%$):

| DGP | $\theta_0$ | $T$ | Bias | RMSE | Mertens Cov. | Mertens Rej. | Boot Cov. | Boot Rej. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| i.i.d. Gaussian | `0.0` (size) | 60 | `-0.165` | `2.271` | `93.5%` | `6.5%` | `90.0%` | `10.0%` |
| i.i.d. Gaussian | `0.0` (size) | 504 | `-0.014` | `0.688` | `96.0%` | `4.0%` | `94.5%` | `5.5%` |
| i.i.d. Gaussian | `1.0` (power) | 120 | `+0.094` | `1.507` | `94.0%` | `12.0%` | `92.5%` | `18.0%` |
| i.i.d. Gaussian | `1.0` (power) | 504 | `+0.125` | `0.644` | `96.5%` | `31.5%` | `93.5%` | `37.0%` |
| AR(1) $t_5$ ($\phi=0.25$) | `0.0` (size) | 60 | `-0.016` | `2.818` | **`85.0%`** | **`15.0%`** | `87.5%` | `12.5%` |
| AR(1) $t_5$ ($\phi=0.25$) | `0.0` (size) | 504 | `-0.015` | `0.937` | **`85.0%`** | **`15.0%`** | **`91.5%`** | **`8.5%`** |
| AR(1) $t_5$ ($\phi=0.25$) | `0.5` (power) | 504 | `-0.046` | `0.836` | `90.5%` | `14.5%` | **`94.5%`** | `7.5%` |
| AR(1) $t_5$ ($\phi=0.25$) | `1.0` (power) | 504 | `-0.071` | `0.859` | `89.0%` | `29.5%` | **`94.5%`** | `19.5%` |

**Interpretation:**
- Under i.i.d. Gaussian returns, Mertens PSR achieves near-nominal coverage (`93.5%–96.5%`) and size (`4.0%–6.5%` at $T \in \{60, 120, 504\}$), while **two years of daily data ($T = 504$) still has only `31.5%–37.0%` power** to detect a true Sharpe of `1.0`! Empirical claims built on short backtests are severely underpowered.
- Under modest autocorrelation + heavy tails (AR(1) $t_5$, $\phi = 0.25$), Mertens PSR **does not fix** dependence as $T$ grows: at $T = 504$ under $H_0$, coverage remains **`85.0%`** with a **`15.0%`** false-positive rate (3× nominal). The Politis-Romano stationary block bootstrap restores empirical coverage to **`91.5%–94.5%`** and pulls null rejection down to **`8.0%–8.5%`** for $T \ge 120$.

### 5.3 Part 2 — Worked Purged Walk-Forward Horse Race ($T = 360$, $N = 12$, $K = 100$ Folds)

*Data note:* Because `benchmarks/data/empirical.csv` is gitignored and absent in this checkout, Part 2 used the transparently labeled **calibrated synthetic 12-asset, 4-sleeve monthly macro-regime benchmark** (30 years, 48-month crisis/stagflation shift in months 181–228 with $1.8\times$ volatility and elevated correlation, rolling 60m training, 3m rebalance, 1m purge, 10 bps proportional cost, `LW-CC` $\kappa_2: 72.22 \to 64.52$, $\hat{\delta} = 0.1061$). Pass `--data benchmarks/data/empirical.csv` once assembled to re-run identically on the real Shiller + World Bank Pink Sheet panel.

| Strategy | CAGR | Vol | SR | Boot 95% CI | MDD | PSR | DSR ($K=7$) | $\mathrm{TO}_{1w}$ | $N_{\text{eff}}$ |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Equal-Weight ($1/N$) | `7.11%` | `10.93%` | `0.441` | `[0.09, 0.84]` | `34.57%` | `0.985` | `0.900` | `2.87%` | `9.91` |
| Inverse-Volatility | `6.45%` | `9.11%` | `0.441` | `[0.10, 0.84]` | `29.43%` | `0.985` | `0.900` | `2.70%` | `11.98` |
| ERC (LW-CC) | `6.44%` | `9.06%` | `0.441` | `[0.10, 0.84]` | `29.38%` | `0.985` | `0.900` | `2.94%` | **`12.00`** |
| HRP-Single (LW-CC) | `5.94%` | `7.87%` | `0.435` | `[0.09, 0.83]` | `26.54%` | `0.983` | `0.894` | `5.51%` | `7.75` |
| HRP-Ward (LW-CC) | `5.89%` | **`7.83%`** | `0.430` | `[0.09, 0.82]` | **`26.18%`** | `0.982` | `0.889` | `5.51%` | `7.75` |
| Half-Kelly Quad (25% cap) | `4.30%` | `14.02%` | `0.180` | `[-0.13, 0.57]` | `44.83%` | `0.814` | `0.501` | `16.63%` | `3.85` |
| Half-Kelly Emp CRRA (25%) | `4.06%` | `13.90%` | `0.164` | `[-0.15, 0.54]` | `44.78%` | `0.792` | `0.469` | `17.45%` | `3.90` |

**Transaction-cost sensitivity (`0 / 10 / 25 bps`):**
- `ERC (LW-CC)`: `6.46% / 0.444` → `6.44% / 0.441` → `6.40% / 0.437` (resilient: `-0.007` SR across 25 bps).
- `HRP-Ward (LW-CC)`: `5.93% / 0.436` → `5.89% / 0.430` → `5.82% / 0.422` (`-0.014` SR).
- `Half-Kelly Quad (25% cap)`: `4.44% / 0.190` → `4.30% / 0.180` → `4.09% / 0.166` (`-0.024` SR due to `16.63%` turnover).

**Takeaway for PhD Papers:** Risk-based allocators (ERC, HRP-Ward) preserve **positive 95% stationary bootstrap CIs**, cut drawdowns by 5–8 percentage points vs. $1/N$, and absorb realistic trading costs effortlessly—yet even with `PSR = 0.985`, **multiple-testing adjustment across just 7 strategies lowers `DSR` to `0.900`**.

---

## 6. Migrating Existing Stata, R, and Python Replication Code to `kelly-rs`

All wrappers invoke the compiled pure-Rust `target/release/kelly` binary with lossless IEEE-754 CSV/JSON marshaling and **zero extra C/PyO3/extendr/SSC dependencies**. Measured speedups on `scale.csv` ($T = 2{,}500 \times N = 200$, `benchmarks/results.json`) are **`4.66x` vs. Python** (`ms5`), **`5.80x` vs. R 4.6.2** (`m5`), and **`7.66x` vs. StataNow 19.5 SE** (`mm4`), with **`12.92x–20.66x`** end-to-end speedups and **`18.6x–24.4x` lower peak RSS** on smaller panels (`parity.csv` / `empirical.csv` in `benchmarks/parity_report.json`).

### 6.1 Python (`sklearn` / `PyPortfolioOpt` / `SciPy` → `wrappers/python/kelly_py.py`)

**Before (multi-library stack):**
```python
from sklearn.covariance import LedoitWolf
from pypfopt import HRPOpt
import scipy.optimize as opt

lw = LedoitWolf().fit(returns)  # scaled identity only; ddof=0
hrp = HRPOpt(returns_df).optimize(linkage_method="ward")
# Plus custom SLSQP/Newton ERC, Kelly, purged walk-forward, PSR/DSR, and bootstrap loops
```

**After (single call to `kelly_py.py`):**
```python
import sys
sys.path.insert(0, "wrappers/python")
import kelly_py as kp

res = kp.estimate(
    returns_df,                # pandas DataFrame, NumPy 2-D ndarray, or CSV path
    fraction=0.5,
    periods_per_year=12.0,
    train_window=60,
    rebalance_step=3,
    purge=1,
)
erc_w = res.erc.weights        # np.ndarray float64 (matches oracle to <= 3.6e-14)
hrp_w = res.hrp_ward.weights   # identical Ward seriation to SciPy leaves_list
wf_sr = res.walk_forward.annualized_sharpe
```

### 6.2 R (`riskParityPortfolio` / `hclust` / `PerformanceAnalytics` → `wrappers/r/kelly.R`)

**Before:**
```r
library(riskParityPortfolio)
library(PerformanceAnalytics)
# Separate packages + manual ward.D2 vs ward.D alignment + manual purged loops
```

**After (zero `jsonlite` dependency — pure base-R JSON parser):**
```r
source("wrappers/r/kelly.R")

res <- kelly_estimate(
  returns_df,
  fraction = 0.5,
  train_window = 60,
  rebalance_step = 3,
  purge = 1,
  periods_per_year = 12
)
res$weights       # tidy data.frame: asset, erc, hrp_single, hrp_ward, kelly_quadratic, kelly_empirical
res$walk_forward  # 1-row data.frame of purged walk-forward metrics + bootstrap CIs
```

### 6.3 Stata (Custom Mata Scripts → `wrappers/stata/kelly.ado`)

**Before:** Custom Mata Cholesky/Newton loops (~1,307 ms E2E on `scale.csv`, `44–45 ms` per HRP dendrogram).

**After (zero SSC dependencies; stores matrices & scalars in both `e()` and `r()`):**
```stata
adopath ++ "wrappers/stata"

* Full pipeline (ERC, HRP, Fractional Kelly, LW-CC, purged walk-forward)
kelly sp500 ust10y gold, date(t) rfvar(rf) ///
    trainwindow(60) rebalancestep(3) purge(1) periodsperyear(12) fraction(0.5)
display e(erc_vol) "  " r(wf_sharpe) "  " e(lw_shrinkage)
matrix list e(weights)

* Component subcommand with stationary bootstrap
kelly sp500 ust10y gold, subcmd(backtest) strategy(hrp-ward) window(expanding) bootstrap(500)
```

### 6.4 Native Rust (`kelly-core` Library)

Embed directly inside Rust simulations or research binaries with zero external crates:

```rust
use kelly_core::{
    estimate_covariance, run_walk_forward, solve_erc, solve_hrp, solve_kelly_quadratic,
    CovarianceEstimator, DofConvention, HrpConfig, KellyConfig, KellyConstraints,
    MissingPolicy, ReturnPanel, RiskBudgetConfig, ShrinkageTarget, WalkForwardConfig,
};

let panel = ReturnPanel::from_wide_csv_auto(path, None, None, MissingPolicy::DropRow)?;
let cov = estimate_covariance(
    &panel.returns,
    &CovarianceEstimator::LedoitWolf {
        target: ShrinkageTarget::ConstantCorrelation,
        ddof: DofConvention::Unbiased,
    },
)?;
let erc = solve_erc(&cov.covariance, &RiskBudgetConfig::default())?;
let hrp = solve_hrp(&cov.covariance, &HrpConfig::default())?;
let kelly = solve_kelly_quadratic(
    &cov.mean,
    &cov.covariance,
    &KellyConstraints::long_only_capped(panel.returns.ncols(), 0.25, 1.0),
    &KellyConfig::default(),
)?;
let bt = run_walk_forward(&panel, &WalkForwardConfig::default())?;
```

### 6.5 Migration & Parity Verification Checklist

1. **Build release binary:** `cargo build --release` (produces `target/release/kelly`).
2. **Confirm return units:** Simple arithmetic returns $r_{t,i} > -1$ (not log returns, not percent points `0..100`).
3. **Align degrees of freedom:** Explicit `ddof = 1` (`DofConvention::Unbiased`) for sample/LW-CC; `ddof = 0` (`DofConvention::Mle`) if matching `sklearn.covariance.LedoitWolf` defaults.
4. **Align HRP linkage:** `LinkageMethod::Ward` matches SciPy `ward` and R `ward.D2` (not R's legacy `ward.D`).
5. **Run built-in cross-checks:**
   - `python3 -m doctest -v wrappers/python/kelly_py.py`
   - `Rscript wrappers/r/kelly.R`
   - `python3 benchmarks/compare_parity.py` (target max abs diff $\le 10^{-9}$; verified `1.71e-13`–`4.71e-12` in [`benchmarks/parity_report.json`](../benchmarks/parity_report.json))
   - `bash scripts/verify.sh` (all 4 local CI gates: zero `.github/workflows`, `cargo fmt`, `cargo clippy -D warnings`, `cargo test --workspace --release`).
