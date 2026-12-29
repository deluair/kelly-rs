# Real Empirical Public-Data Replication & Provenance (`kelly-rs`)

This report documents a complete, zero-imputation empirical portfolio allocation and purged walk-forward replication executed directly by the compiled pure-Rust `kelly` binary (`kelly-cli`, `kelly 0.1.0`) on public institutional financial and commodity price archives in `$REAL_DATA_DIR`.

- **Generated:** `2026-12-29T17:11:18Z` via `python3 examples/real_data_analysis.py`
- **Host / Engine:** `ms5.local (Darwin arm64)`, binary `kelly 0.1.0` (`18` worker threads, total script wall-clock `0.29s`)
- **Verification Principle:** Every observation comes directly from public agency CSVs in `$REAL_DATA_DIR` (zero synthetic substitution, zero forward-filling). Every portfolio weight, shrinkage intensity, log-growth rate, Sharpe ratio, drawdown, VaR/CVaR, PSR, and stationary block bootstrap CI below is parsed directly from the compiled pure-Rust `kelly` binary JSON output.

---

## 1. Exact Institutional Data Provenance

### Table 1 — Primary Public Agency Datasets (`$REAL_DATA_DIR`)

| Local Fleet File | Primary Agency / Source | Dataset Vintage / Coverage | Frequency | Raw Rows (excl. header) | File Size | Role in Study |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| `shiller_ie_real.csv` | Robert J. Shiller, *Irrational Exuberance* (Yale University Dept. of Economics) | `1871-01-01` to `2026-07-01` | Monthly | 1,867 | 591.0 KB | U.S. S&P 500 nominal total return, U.S. 10-Year Treasury nominal total bond return, and GS10 monthly risk-free benchmark |
| `wb_energy_commodities_real.csv` | World Bank Group, *Commodity Markets Outlook* ("Pink Sheet") | `1960-01-01` to `2026-07-01` | Monthly | 15,000 | 820.9 KB | 20 nominal monthly commodity price series (17 complete since 1960-01; all 20 complete since 2002-02) |
| `cboe_vix_real.csv` | Cboe Global Markets, *Historical Volatility Indices* | `2003-12-11` to `2026-12-14` (`VIX`) | Daily (277 month-ends) | 15,000 (5,823 `VIX`) | 504.5 KB | Realized month-end equity volatility regime conditioning (`Calm < 15`, `Normal 15–25`, `Stress >= 25`) |

### Constructed Multi-Asset Empirical Panels

1. **Panel A — Full 66.3-Year Cross-Asset Panel (`1960-02-01` to `2026-05-01`):** **796 monthly simple-return observations** across **19 risky assets** (`SHILLER_SP500_NOM_TR`, `SHILLER_US10Y_NOM_TR`, plus 17 uninterrupted World Bank Pink Sheet commodities) and monthly risk-free series `rf` computed from Shiller `long_rate_gs10` via $(1 + y/100)^{1/12} - 1$ (mean monthly `rf` = `0.4649%`, annualized `5.72%`). Matches `benchmarks/data/empirical.csv` exactly. Observed extreme monthly returns: min `-51.19%` (`WB_Urea` on `1976-01-01`), max `+341.05%` (`WB_Urea` on `1974-01-01`, first oil-shock fertilizer surge).
2. **Panel B — Modern VIX-Tracked Cross-Asset Panel (`2004-01-01` to `2026-05-01`):** **269 monthly simple-return observations** across **22 risky assets** (S&P 500, U.S. 10-Year Treasury, and all 20 World Bank Pink Sheet commodities, adding `WB_Silver`, `WB_Sunflower_oil`, and `WB_Wheat_US_SRW`) paired month-for-month with 269 Cboe `VIX` month-end closes (mean `rf` = `0.2505%` / month, annualized `3.05%`).

---

## 2. Panel A Asset-Level Empirical Moments (1960-02 to 2026-05, T = 796)

| Asset | Asset Class | Ann. Mean | CAGR | Ann. Vol | Skewness | Excess Kurt. | Min Month | Max Month |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SHILLER_SP500_NOM_TR` | US Equities | +10.91% | +10.62% | 12.28% | -0.92 | +3.69 | -20.19% | +12.32% |
| `SHILLER_US10Y_NOM_TR` | US Sovereign Bonds | +5.89% | +5.83% | 6.62% | +0.57 | +3.64 | -8.26% | +10.90% |
| `WB_Sorghum` | Grains & Oilseeds | +4.34% | +2.55% | 19.29% | +0.76 | +6.14 | -24.26% | +40.79% |
| `WB_Soybean_meal` | Grains & Oilseeds | +4.84% | +2.32% | 22.60% | +0.48 | +7.52 | -43.30% | +42.19% |
| `WB_Soybean_oil` | Grains & Oilseeds | +5.61% | +3.32% | 22.04% | +1.10 | +5.63 | -21.48% | +46.69% |
| `WB_Soybeans` | Grains & Oilseeds | +4.35% | +2.47% | 19.76% | +0.72 | +6.50 | -29.79% | +37.69% |
| `WB_Sugar_EU` | Softs & Beverages | +3.27% | +1.75% | 18.94% | +7.24 | +119.50 | -45.00% | +87.50% |
| `WB_Sugar_US` | Softs & Beverages | +4.84% | +2.88% | 20.40% | +1.48 | +13.17 | -26.32% | +46.51% |
| `WB_Sugar_world` | Softs & Beverages | +8.81% | +2.41% | 36.71% | +0.95 | +3.90 | -30.00% | +66.67% |
| `WB_TSP` | Fertilizers | +6.09% | +4.00% | 21.27% | +1.64 | +16.89 | -37.20% | +56.52% |
| `WB_Tea_Colombo` | Softs & Beverages | +5.88% | +2.10% | 28.26% | +1.46 | +10.87 | -37.42% | +51.16% |
| `WB_Tea_Kolkata` | Softs & Beverages | +13.02% | +1.56% | 54.02% | +3.66 | +25.62 | -44.70% | +164.00% |
| `WB_Tea_Mombasa` | Softs & Beverages | +3.60% | +1.12% | 23.22% | +2.81 | +26.96 | -37.07% | +70.49% |
| `WB_Tea_avg_3_auctions` | Softs & Beverages | +3.82% | +1.62% | 21.70% | +2.16 | +18.34 | -30.43% | +64.29% |
| `WB_Tin` | Metals | +6.56% | +4.94% | 18.54% | -0.03 | +2.58 | -22.26% | +20.18% |
| `WB_Tobacco_US_import_u_v` | Softs & Beverages | +2.33% | +2.07% | 7.49% | +0.71 | +31.23 | -17.84% | +24.98% |
| `WB_Urea` | Fertilizers | +15.23% | +4.47% | 59.66% | +10.76 | +195.43 | -51.19% | +341.05% |
| `WB_Wheat_US_HRW` | Grains & Oilseeds | +4.44% | +2.47% | 20.65% | +2.31 | +22.25 | -19.69% | +67.98% |
| `WB_Zinc` | Metals | +6.14% | +3.98% | 21.19% | +0.32 | +3.72 | -24.96% | +39.72% |

*Key empirical feature:* Commodity returns exhibit pronounced right-skewness and extreme leptokurtosis (e.g., `WB_Urea` excess kurtosis `195.4`, `WB_Tea_Kolkata` `25.6`), while `WB_Tea_avg_3_auctions` is an arithmetic composite of the Colombo, Kolkata, and Mombasa auction prices—introducing genuine real-world near-collinearity that stresses unregularized covariance inversion.

---

## 3. Covariance Regularization & Static Portfolio Allocation (`kelly-cli`)

### Table 2 — Covariance Estimator Diagnostics on Panel A (`kelly cov`)

| Estimator (`--estimator`) | Shrinkage $\hat{\delta}^*$ | Trace ($\times 10^2$) | Frobenius Norm$^2$ ($\times 10^3$) | Rust CLI Time (ms) |
| :--- | ---: | ---: | ---: | ---: |
| Sample (`ddof=1`) | — | 11.7419 | 2.0968 | 0.72 |
| Ledoit-Wolf Constant Correlation (`lw-cc`, default) | `0.185101` | 11.7419 | 2.0231 | 0.76 |
| Ledoit-Wolf Scaled Identity (`lw-id`) | `0.211230` | 11.7272 | 1.5747 | 0.75 |
| Oracle Approximating Shrinkage (`oas`) | `0.014335` | 11.7272 | 2.0526 | 0.70 |
| EWMA (`decay=0.94`) | — | 9.4688 | 2.1876 | 0.64 |

### Table 3 — Full-Sample Static Allocations & Solver Diagnostics (Panel A, LW-CC)

| Allocator | Ann. Vol | Monthly Log-Growth | Active Assets ($w \ge 0.5\%$) | Risk Bets $N_{\text{eff}}^{(\mathrm{RC})}$ | Cash Weight | Max Asset Weight | Solver Diagnostic | Iters | Time (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | ---: | ---: |
| ERC (Hybrid CCD+Newton) | 5.47% | — | 19 / 19 | 19.00 | 0.00% | 24.31% (`SHILLER_US10Y_NOM_TR`) | max_rc=2.08e-17 | 7 | 0.79 |
| HRP (Single, Euclidean) | 4.14% | — | 17 / 19 | 5.58 | 0.00% | 36.64% (`SHILLER_US10Y_NOM_TR`) | seriated (0 inv) | — | 0.61 |
| HRP (Ward, Euclidean) | 4.23% | — | 17 / 19 | 6.69 | 0.00% | 35.54% (`SHILLER_US10Y_NOM_TR`) | seriated (0 inv) | — | 0.61 |
| HRP (Complete, Euclidean) | 4.31% | — | 17 / 19 | 9.52 | 0.00% | 33.50% (`SHILLER_US10Y_NOM_TR`) | seriated (0 inv) | — | 0.60 |
| HRP (Average, Euclidean) | 4.21% | — | 18 / 19 | 7.03 | 0.00% | 37.25% (`SHILLER_US10Y_NOM_TR`) | seriated (0 inv) | — | 0.63 |
| Half-Kelly Quad (k=0.50) | 12.53% | 0.8899%/m | 3 / 19 | — | 0.00% | 83.68% (`SHILLER_SP500_NOM_TR`) | kkt=4.44e-16 | 3 | 0.61 |
| Quarter-Kelly Emp. (k=0.25) | 10.92% | 0.8496%/m | 5 / 19 | — | 0.00% | 72.94% (`SHILLER_SP500_NOM_TR`) | kkt=2.38e-14 | 6 | 0.86 |
| Half-Kelly Emp. (k=0.50) | 13.16% | 0.8950%/m | 3 / 19 | — | 0.00% | 79.68% (`SHILLER_SP500_NOM_TR`) | kkt=2.99e-14 | 6 | 0.87 |
| Full-Kelly Emp. (k=1.00) | 15.91% | 0.9020%/m | 3 / 19 | — | 0.00% | 69.02% (`SHILLER_SP500_NOM_TR`) | kkt=1.38e-14 | 6 | 0.76 |
| Half-Kelly Emp. (Cap 25%) | 15.04% | 0.7707%/m | 7 / 19 | — | 0.00% | 25.00% (`SHILLER_SP500_NOM_TR`) | kkt=3.05e-16 | 239 | 10.21 |

- **ERC Solver Parity Verification:** Across all 3 ERC solvers (`hybrid`, `ccd`, `newton`), maximum absolute weight discrepancy between CCD and Damped Newton is `9.834e-14`, with hybrid convergence in `7` iterations and `max_rc_error = 2.082e-17` ($N_{\text{eff}} = 19.000000$ vs. theoretical `19.000000`).
- **Concentration vs. Risk Diversification:** Uncapped Half-Kelly allocates heavily to the highest-Sharpe historical sleeves (U.S. equities and selected low-vol/high-drift series) while leaving `16` of 19 assets at their zero lower bound; adding a 25% per-asset cap (`--max-weight 0.25`) spreads risk across multiple sleeves while retaining `9.25%`/yr in-sample expected log-growth. By contrast, ERC spreads risk equally across all 19 assets and HRP Ward lowers portfolio volatility to `4.23%` by clustering correlated grain, sugar, and tea complexes without matrix inversion.

### Table 4 — Asset-Class Capital Weights (Panel A, 1960–2026)

| Asset Class (# Series) | ERC (LW-CC) | HRP Single | HRP Ward | Half-Kelly Quad | Half-Kelly Emp. | Half-Kelly Emp. (Cap 25%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| US Equities (1) | 8.30% | 7.16% | 5.75% | 83.68% | 79.68% | 25.00% |
| US Sovereign Bonds (1) | 24.31% | 36.64% | 35.54% | 0.00% | 0.00% | 25.00% |
| Metals (2) | 8.01% | 5.72% | 5.83% | 0.00% | 0.00% | 6.90% |
| Grains & Oilseeds (5) | 17.21% | 8.11% | 8.73% | 0.00% | 0.00% | 0.00% |
| Softs & Beverages (8) | 37.14% | 39.84% | 41.77% | 6.71% | 7.41% | 23.65% |
| Fertilizers (2) | 5.03% | 2.54% | 2.38% | 9.62% | 12.91% | 19.45% |
| Residual Cash ($1 - \mathbf{1}^\top w$) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

---

## 4. Purged & Embargoed Walk-Forward Out-of-Sample Horse Race (1960–2026)

Each strategy is evaluated via the compiled Rust `kelly backtest` engine using a **10-year rolling training window (`W = 120` months)**, **quarterly rebalancing (`H = 3` months)**, **1-month purge gap + 1-month embargo**, **10 bps proportional transaction costs** with exact intra-quarter mark-to-market weight drift, Ledoit-Wolf Constant Correlation covariance estimation, and **`B = 1,000` Politis-Romano stationary block bootstrap replicates** (95% percentile CIs).

Out-of-sample evaluation spans **225 purged quarterly folds** (**675 OOS months**, approx. 56.2 years). Two-pass cross-strategy Deflated Sharpe Ratio ($K = 7$) uses empirical cross-trial monthly Sharpe variance $V_{\mathrm{SR}} = 0.000702$ (hurdle $\mathrm{SR}_0^* = 0.0367$/month, $0.127$ annualized).

### Table 5 — Panel A Out-of-Sample Performance Horse Race (Rolling W=120, H=3, Purge=1, 10 bps, B=1,000)

| Strategy | CAGR | Ann. Vol | Ann. Sharpe | 95% Boot. Sharpe CI | Sortino | Max DD | 95% CVaR (m) | PSR(0) | DSR(K=7) | Avg 1W Turn. | Time (ms) |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Equal Weight (1/N) | +7.01% | 9.99% | +0.152 | [-0.244, +0.506] | +0.240 | 33.34% | 5.13% | 0.877 | 0.575 | 4.20% | 1.80 |
| Inverse Volatility | +6.61% | 6.87% | +0.130 | [-0.316, +0.526] | +0.198 | 25.48% | 3.41% | 0.836 | 0.507 | 3.79% | 2.04 |
| ERC (Risk Parity, LW-CC) | +6.69% | 6.20% | +0.149 | [-0.294, +0.541] | +0.229 | 22.71% | 3.03% | 0.870 | 0.565 | 3.87% | 2.45 |
| HRP (Single, LW-CC) | +5.83% | 4.34% | +0.006 | [-0.458, +0.419] | +0.009 | 12.14% | 2.00% | 0.518 | 0.182 | 5.51% | 2.65 |
| HRP (Ward, LW-CC) | +5.83% | 4.41% | +0.006 | [-0.449, +0.414] | +0.009 | 12.86% | 2.02% | 0.519 | 0.182 | 4.70% | 2.34 |
| Half-Kelly (Quadratic, LW-CC) | +3.32% | 18.60% | -0.035 | [-0.326, +0.265] | -0.046 | 81.13% | 14.17% | 0.395 | 0.110 | 12.75% | 2.52 |
| Half-Kelly (Empirical CRRA) | +2.62% | 19.13% | -0.064 | [-0.344, +0.226] | -0.081 | 83.65% | 14.91% | 0.315 | 0.074 | 13.81% | 5.06 |

*Economic interpretation:* Over 56+ out-of-sample years spanning 1970s stagflation, the Volcker rate shock, the 2008 GFC, COVID-19, and the 2022–2024 inflation surge, pure covariance-driven allocators (**ERC**, **HRP Single**, **HRP Ward**, and **Inverse Volatility**) achieve dramatically lower volatility, shallower drawdowns, lower tail CVaR, and a fraction of the turnover of mean-chasing **Half-Kelly** allocations—providing clean real-data confirmation of DeMiguel, Garlappi & Uppal (2009) and López de Prado (2016) regarding expected-return estimation error in multi-asset portfolios.

### Table 6 — Robustness: Rolling vs. Expanding Window & Transaction-Cost Sensitivity (Panel A)

| Strategy | Window | Cost (bps) | CAGR | Ann. Vol | Ann. Sharpe | Max DD | Cum. TC Sum | Avg 1W Turn. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ERC (LW-CC) | rolling | 0 | +6.72% | 6.20% | +0.154 | 22.69% | 0.00% | 3.87% |
| ERC (LW-CC) | rolling | 10 | +6.69% | 6.20% | +0.149 | 22.71% | 1.74% | 3.87% |
| ERC (LW-CC) | rolling | 25 | +6.64% | 6.20% | +0.141 | 22.74% | 4.36% | 3.87% |
| ERC (LW-CC) | rolling | 50 | +6.55% | 6.21% | +0.129 | 22.79% | 8.72% | 3.87% |
| ERC (LW-CC) | expanding | 10 | +7.00% | 6.38% | +0.193 | 22.09% | 1.57% | 3.49% |
| HRP (Ward, LW-CC) | rolling | 0 | +5.87% | 4.41% | +0.015 | 12.84% | 0.00% | 4.70% |
| HRP (Ward, LW-CC) | rolling | 10 | +5.83% | 4.41% | +0.006 | 12.86% | 2.12% | 4.70% |
| HRP (Ward, LW-CC) | rolling | 25 | +5.77% | 4.42% | -0.007 | 12.89% | 5.29% | 4.70% |
| HRP (Ward, LW-CC) | rolling | 50 | +5.67% | 4.42% | -0.028 | 12.93% | 10.58% | 4.70% |
| HRP (Ward, LW-CC) | expanding | 10 | +6.75% | 4.53% | +0.199 | 10.83% | 1.50% | 3.33% |
| Half-Kelly (Empirical) | rolling | 0 | +2.73% | 19.13% | -0.058 | 83.42% | 0.00% | 13.81% |
| Half-Kelly (Empirical) | rolling | 10 | +2.62% | 19.13% | -0.064 | 83.65% | 6.22% | 13.81% |
| Half-Kelly (Empirical) | rolling | 25 | +2.45% | 19.14% | -0.072 | 84.00% | 15.54% | 13.81% |
| Half-Kelly (Empirical) | rolling | 50 | +2.16% | 19.15% | -0.087 | 84.56% | 31.08% | 13.81% |
| Half-Kelly (Empirical) | expanding | 10 | +6.67% | 14.46% | +0.124 | 69.00% | 2.33% | 5.18% |

*Robustness finding:* Switching from a 10-year rolling window to an expanding window reduces parameter estimation noise and turnover across every allocator—lifting **HRP (Ward, LW-CC)** to `+0.199` annualized Sharpe (`+6.75%` CAGR, `10.83%` max DD), **ERC (LW-CC)** to `+0.193` Sharpe (`+7.00%` CAGR), and **Half-Kelly (Empirical)** from negative rolling Sharpe to `+0.124` while cutting quarterly one-way turnover to `5.18%`. Increasing proportional costs from 0 to 50 bps lowers rolling ERC CAGR by `16.5` bps/yr versus `56.7` bps/yr for rolling Half-Kelly.

---

## 5. Modern VIX-Era Subsample & Volatility-Regime Diagnostics (2004–2026)

Panel B aligns **269 consecutive months (`2004-01-01` to `2026-05-01`)** across **22 risky assets** (adding `WB_Silver`, `WB_Sunflower_oil`, and `WB_Wheat_US_SRW` to the 19-asset core) with month-end **Cboe `VIX`** closes (mean `19.05`, median `16.72`, trough `9.51` on `2017-09-29`, peak `59.89` on `2008-10-31`).

### Table 7 — Realized Cross-Asset Monthly Returns by Cboe VIX Volatility Regime (2004–2026)

| VIX Regime (Month-End Close) | Months | Share | Mean VIX | S&P 500 Mean (m) | US 10Y Bond Mean (m) | Silver Mean (m) | 20-Commodity EW Mean (m) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Calm (VIX < 15) | 91 | 33.8% | 12.82 | +2.03% | +0.07% | +0.31% | +0.38% |
| Normal (15 <= VIX < 25) | 132 | 49.1% | 18.58 | +0.88% | +0.34% | +1.84% | +0.80% |
| Stress (VIX >= 25) | 46 | 17.1% | 32.71 | -1.03% | +0.38% | +1.56% | +0.39% |

### Table 8 — Panel B Modern-Era Purged Walk-Forward Backtest (22 Assets, Rolling W=60, H=3, Purge=1, 10 bps, 70 Folds / 208 OOS Months, B=1,000)

| Strategy | CAGR | Ann. Vol | Ann. Sharpe | 95% Boot. Sharpe CI | Max DD | PSR(0) | DSR(K=7) | Avg 1W Turn. | Time (ms) |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Equal Weight (1/N) | +6.34% | 8.63% | +0.448 | [-0.197, +1.099] | 26.20% | 0.972 | 0.896 | 3.91% | 0.83 |
| Inverse Volatility | +5.45% | 6.16% | +0.462 | [-0.178, +1.154] | 17.66% | 0.974 | 0.904 | 3.69% | 0.97 |
| ERC (Risk Parity, LW-CC) | +5.11% | 5.20% | +0.475 | [-0.148, +1.150] | 14.38% | 0.977 | 0.913 | 3.92% | 1.02 |
| HRP (Single, LW-CC) | +4.19% | 3.62% | +0.424 | [-0.138, +1.014] | 7.21% | 0.959 | 0.866 | 6.25% | 1.03 |
| HRP (Ward, LW-CC) | +4.02% | 3.65% | +0.373 | [-0.193, +0.974] | 7.72% | 0.937 | 0.816 | 6.55% | 1.02 |
| Half-Kelly (Quadratic, LW-CC) | +5.30% | 18.99% | +0.226 | [-0.362, +0.804] | 63.24% | 0.829 | 0.620 | 20.54% | 1.04 |
| Half-Kelly (Empirical CRRA) | +5.07% | 19.48% | +0.214 | [-0.370, +0.784] | 63.12% | 0.815 | 0.600 | 21.35% | 1.25 |

*Regime-diversification takeaway:* During the 46 Stress months (`VIX >= 25`, mean VIX `32.71`), S&P 500 equities averaged `-1.03%`/month while U.S. 10-Year Treasuries (`+0.38%`/m), Silver (`+1.56%`/m), and the 20-commodity basket (`+0.39%`/m) delivered positive average crisis cushioning. Consequently, **ERC (LW-CC)** achieved the highest modern-era out-of-sample Sharpe (`+0.475`, `PSR(0) = 0.977`, `DSR(K=7) = 0.913`), while **HRP (Single, LW-CC)** held maximum drawdown to `7.21%` across the 2008 GFC, 2020 COVID-19 shock, and 2022–2024 inflation cycle.

---

## 6. Reproducibility & Verification Commands

```bash
# 1. Build the zero-dependency pure-Rust release binary
cargo build --release --workspace

# 2. Re-run this full real-data replication and regenerate docs/EMPIRICAL_RESULTS.md
python3 examples/real_data_analysis.py

# 3. Run all local verification gates (0 GH workflows, fmt, clippy, release tests)
bash scripts/verify.sh
```
