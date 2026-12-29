# Data Provenance (`kelly-rs`)

This document records the exact provenance, schema, observation counts, and date coverage of the empirical datasets used to validate and benchmark `kelly-rs`, alongside deterministic synthetic parity and scale datasets. All empirical CSV files are sourced directly from `$REAL_DATA_DIR` (`/Volumes/T7/rust-econ-fleet/real_data`), derived from public institutional releases archived in FinObservatory.

No synthetic or placeholder values are ever substituted for empirical observations. Large raw CSV files (> 500 KB) are kept outside git (`benchmarks/data/*.csv` is gitignored).

---

## 1. Empirical Fleet Datasets (`$REAL_DATA_DIR`)

| File | Primary Agency / Source | Frequency | Rows (excl. header) | Date Coverage | Key Columns & Series |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `wb_energy_commodities_real.csv` | World Bank Commodity Markets Outlook ("Pink Sheet") | Monthly | 15,000 | `1960-01-01` to `2026-07-01` | `date, commodity, unit, value` — 20 nominal commodity price series (`Silver`, `Sorghum`, `Soybean meal`, `Soybean oil`, `Soybeans`, `Sugar, EU`, `Sugar, US`, `Sugar, world`, `Sunflower oil`, `TSP`, `Tea, Colombo`, `Tea, Kolkata`, `Tea, Mombasa`, `Tea, avg 3 auctions`, `Tin`, `Tobacco, US import u.v.`, `Urea`, `Wheat, US HRW`, `Wheat, US SRW`, `Zinc`) |
| `shiller_ie_real.csv` | Robert J. Shiller, *Irrational Exuberance* (Yale Economics) | Monthly | 1,867 | `1871-01-01` to `2026-07-01` | `obs_date, sp500_price_nominal, dividend_nominal, cpi, long_rate_gs10, real_total_return_price, monthly_total_bond_returns, real_total_bond_returns, cape` |
| `cboe_vix_real.csv` | Cboe Global Markets Historical Volatility Indices | Daily | 15,000 | `2003-12-11` to `2026-12-14` | `date, index_name, open, high, low, close` — 3 volatility indices (`VIX`, `VIX9D`, `VVIX`) |
| `ust_yield_curve_real.csv` | U.S. Department of the Treasury Daily Par Yield Curve Rates | Daily | 15,000 | `2022-06-10` to `2026-12-14` | `date, tenor, yield_pct` — 14 Treasury tenors (`1M`, `1.5M`, `2M`, `3M`, `4M`, `6M`, `1Y`, `2Y`, `3Y`, `5Y`, `7Y`, `10Y`, `20Y`, `30Y`) |
| `acm_term_premia_real.csv` | Federal Reserve Bank of New York (Adrian-Crump-Moench Model) | Daily & Monthly | 15,000 | `1961-06-30` to `2026-12-24` | `freq, date, maturity_yr, fitted_yield_pct, term_premium_pct, exp_short_rate_pct` |

---

## 2. Constructed Multi-Asset Empirical Panel

When assembling the cross-asset empirical return panel for portfolio allocation and purged walk-forward backtests:

1. **Equities & Sovereign Bonds (`shiller_ie_real.csv`)**:
   - Monthly real equity total return: $r_{t,\text{SP500}} = \frac{P_{t}^{\text{TR}}}{P_{t-1}^{\text{TR}}} - 1$ from `real_total_return_price` (or nominal total return using `sp500_price_nominal` + `dividend_nominal / 12`).
   - Monthly bond total return: $r_{t,\text{GS10}} = \text{monthly\_total\_bond\_returns}_t - 1$ (already a monthly gross total return factor around $1.00$).
   - Risk-free / long-rate reference: `long_rate_gs10` (annualized percentage converted to monthly decimal $(1 + y/100)^{1/12} - 1$ or $y / 1200$).
2. **Global Commodities (`wb_energy_commodities_real.csv`)**:
   - Pivot `value` by `(date, commodity)` for nominal monthly series (`variant == "price_nominal"`).
   - Monthly arithmetic return: $r_{t,c} = \frac{P_{t,c}}{P_{t-1,c}} - 1$, retaining only commodities with complete non-null price history across the overlapping date window.
3. **Volatility Regime Overlay (`cboe_vix_real.csv`)**:
   - Aggregate daily `VIX` close to month-end levels and monthly log changes for volatility-regime stress diagnostics (not directly invested as a spot cash asset unless explicitly modeled via futures proxy).
4. **Alignment Policy & Assembled Empirical Slice (`benchmarks/data/empirical.csv`)**:
   - Inner join on `YYYY-MM-01` monthly dates across Shiller and World Bank Pink Sheet nominal series (`variant == "price_nominal"`).
   - Zero forward-filling of missing prices; any missing observation excludes that date or series according to `MissingPolicy` in `kelly_core::io`.
   - Resulting verified empirical panel: **796 monthly return observations** (`1960-02-01` to `2026-05-01`) across **19 risky assets** (`SHILLER_SP500_NOM_TR`, `SHILLER_US10Y_NOM_TR`, plus 17 complete World Bank Pink Sheet commodities) and monthly `rf` derived from Shiller `long_rate_gs10`, totaling 300 KB (`< 500 KB`).

---

## 3. Deterministic Parity & Scale Benchmarks

Alongside the real empirical panel, two reproducible deterministic benchmarks are generated in pure Rust using `Xoshiro256PlusPlus` (fixed seeds, bit-exact across platforms):

1. **30-Asset Parity Benchmark ($N = 30, T = 756$)**: Block-correlated multi-factor return panel with realistic sector correlation clusters ($\rho_{\text{intra}} \in [0.45, 0.75]$, $\rho_{\text{inter}} \in [0.05, 0.25]$), heterogeneous volatilities ($\sigma_i \in [0.08, 0.40]$ annualized), and positive/mixed excess drift. Cross-validated against independent Python/SciPy reference solvers to a maximum absolute error target of $10^{-9}$.
2. **200-Asset Scale Benchmark ($N = 200, T = 2{,}500$)**: High-dimensional 10-sector factor model panel testing Ledoit-Wolf shrinkage, ERC (CCD vs. Damped Newton), HRP (Single & Ward linkage), Fractional Kelly (Projected Newton), and multi-core purged walk-forward backtesting throughput.
