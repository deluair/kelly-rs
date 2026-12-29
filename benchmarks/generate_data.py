#!/usr/bin/env python3
"""Deterministic benchmark and empirical dataset generator for kelly-rs.

Generates into benchmarks/data/ (gitignored CSVs):
  1. parity.csv     - 30 assets x 756 daily observations (fixed seed = 42)
  2. scale.csv      - 200 assets x 2,500 daily observations (fixed seed = 42)
  3. empirical.csv  - Real monthly multi-asset panel assembled from $REAL_DATA_DIR
                      (World Bank Pink Sheet commodities + Shiller S&P 500 & 10Y bond
                       total returns + Shiller GS10 monthly risk-free rate), when available.

Writes compact summary metadata to benchmarks/data/metadata.json.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "benchmarks" / "data"
SEED = 42


def business_dates(start: dt.date, count: int) -> list[str]:
    """Return `count` ISO-8601 weekday dates starting on or after `start`."""
    dates: list[str] = []
    cur = start
    while len(dates) < count:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
        cur += dt.timedelta(days=1)
    return dates


def simulate_factor_panel(
    *,
    n_assets: int,
    n_periods: int,
    n_sectors: int,
    intra_sector_corr: float,
    inter_sector_corr: float,
    min_annual_vol: float,
    max_annual_vol: float,
    annual_drift_range: tuple[float, float],
    periods_per_year: float,
    rf_annual_range: tuple[float, float],
    start_date: dt.date,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Simulate a correlated multi-sector simple-return panel with fixed seed."""
    if not (0.0 <= inter_sector_corr <= intra_sector_corr < 1.0):
        raise ValueError("Require 0 <= inter_sector_corr <= intra_sector_corr < 1")

    rng = np.random.default_rng(seed)
    inv_sqrt_a = 1.0 / np.sqrt(periods_per_year)
    inv_a = 1.0 / periods_per_year

    # Interleave sectors so HRP quasi-diagonalization must reorder non-trivially
    sectors = np.arange(n_assets) % n_sectors

    ann_vols = rng.uniform(min_annual_vol, max_annual_vol, size=n_assets)
    ann_mus = rng.uniform(annual_drift_range[0], annual_drift_range[1], size=n_assets)
    vols = ann_vols * inv_sqrt_a
    mus = ann_mus * inv_a

    # Exact 2-level orthogonal factor decomposition matching the block correlation matrix
    load_mkt = np.sqrt(inter_sector_corr)
    load_sec = np.sqrt(intra_sector_corr - inter_sector_corr)
    load_idio = np.sqrt(1.0 - intra_sector_corr)

    mkt = rng.standard_normal(size=(n_periods, 1))
    sec_shocks = rng.standard_normal(size=(n_periods, n_sectors))
    idio = rng.standard_normal(size=(n_periods, n_assets))

    z = load_mkt * mkt + load_sec * sec_shocks[:, sectors] + load_idio * idio
    returns = mus[None, :] + z * vols[None, :]

    # Mildly varying daily risk-free rate (smooth sinusoid + tiny AR jitter)
    t_grid = np.linspace(0.0, 2.0 * np.pi, n_periods, endpoint=False)
    mid_rf = 0.5 * (rf_annual_range[0] + rf_annual_range[1])
    amp_rf = 0.5 * (rf_annual_range[1] - rf_annual_range[0])
    rf_ann = mid_rf + amp_rf * np.sin(t_grid)
    rf_daily = (1.0 + rf_ann) ** inv_a - 1.0

    # Verify strict solvency and positive definiteness
    min_gross = float(np.min(1.0 + returns))
    if min_gross <= 0.1:
        raise RuntimeError(f"Simulated return breached solvency margin: min_gross={min_gross}")

    cov = np.cov(returns, rowvar=False, ddof=1)
    eigvals = np.linalg.eigvalsh(cov)
    if eigvals[0] <= 0.0:
        raise RuntimeError(f"Simulated covariance not strictly PD: min_eig={eigvals[0]}")

    asset_names = [f"S{int(sectors[i]) + 1}_A{i + 1:03d}" for i in range(n_assets)]
    dates = business_dates(start_date, n_periods)

    data: dict[str, Any] = {"date": dates, "rf": rf_daily}
    for j, name in enumerate(asset_names):
        data[name] = returns[:, j]
    df = pd.DataFrame(data)

    meta = {
        "n_periods": n_periods,
        "n_assets": n_assets,
        "n_sectors": n_sectors,
        "seed": seed,
        "intra_sector_corr": intra_sector_corr,
        "inter_sector_corr": inter_sector_corr,
        "periods_per_year": periods_per_year,
        "date_start": dates[0],
        "date_end": dates[-1],
        "min_simple_return": float(np.min(returns)),
        "max_simple_return": float(np.max(returns)),
        "rf_daily_mean": float(np.mean(rf_daily)),
        "sample_cov_min_eig": float(eigvals[0]),
        "sample_cov_max_eig": float(eigvals[-1]),
        "sample_cov_cond": float(eigvals[-1] / eigvals[0]),
    }
    return df, meta


def sanitize_col(name: str) -> str:
    """Convert raw agency series names into clean unquoted CSV column identifiers."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", name.strip()).strip("_")
    return cleaned


def build_empirical_panel(real_data_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]] | None:
    """Construct real nominal monthly multi-asset panel from $REAL_DATA_DIR."""
    wb_path = real_data_dir / "wb_energy_commodities_real.csv"
    sh_path = real_data_dir / "shiller_ie_real.csv"
    vix_path = real_data_dir / "cboe_vix_real.csv"
    if not (wb_path.exists() and sh_path.exists()):
        return None

    wb = pd.read_csv(wb_path)
    wb_piv = (
        wb[wb["variant"] == "price_nominal"]
        .pivot(index="date", columns="commodity", values="value")
        .sort_index()
    )
    # Keep commodities with complete nominal monthly coverage across 1960-01 to 2026-05 (17 series)
    full_cols = [c for c in wb_piv.columns if wb_piv[c].notna().sum() >= 797]
    wb_full = wb_piv[full_cols].dropna()
    wb_ret = wb_full.pct_change().dropna()
    wb_ret = wb_ret.rename(columns={c: f"WB_{sanitize_col(c)}" for c in wb_ret.columns})

    sh = pd.read_csv(sh_path).sort_values("obs_date").set_index("obs_date")
    sh_nom = pd.DataFrame(index=sh.index)
    # Exact nominal monthly S&P 500 total return: (P_t + D_t / 12) / P_{t-1} - 1
    p_prev = sh["sp500_price_nominal"].shift(1)
    sh_nom["SHILLER_SP500_NOM_TR"] = (
        sh["sp500_price_nominal"] + sh["dividend_nominal"] / 12.0
    ) / p_prev - 1.0
    # Shiller monthly_total_bond_returns is a nominal gross total-return factor (~1.00)
    sh_nom["SHILLER_US10Y_NOM_TR"] = sh["monthly_total_bond_returns"] - 1.0
    # Nominal monthly risk-free benchmark from 10Y Treasury yield (annualized %)
    rf_monthly = (1.0 + sh["long_rate_gs10"] / 100.0) ** (1.0 / 12.0) - 1.0

    merged = (
        sh_nom[["SHILLER_SP500_NOM_TR", "SHILLER_US10Y_NOM_TR"]]
        .join(wb_ret, how="inner")
        .join(rf_monthly.rename("rf"), how="inner")
        .dropna()
        .sort_index()
    )

    asset_cols = [c for c in merged.columns if c != "rf"]
    rets = merged[asset_cols].to_numpy(dtype=np.float64)
    min_gross = float(np.min(1.0 + rets))
    if min_gross <= 0.0:
        raise RuntimeError(f"Empirical panel contains insolvent return: min_gross={min_gross}")

    cov = np.cov(rets, rowvar=False, ddof=1)
    eigvals = np.linalg.eigvalsh(cov)

    out_df = merged[["rf"] + asset_cols].copy()
    out_df.insert(0, "date", out_df.index.astype(str))
    out_df = out_df.reset_index(drop=True)

    vix_summary: dict[str, Any] | None = None
    if vix_path.exists():
        vix_df = pd.read_csv(vix_path)
        vix_only = vix_df[vix_df["index_name"] == "VIX"].copy()
        vix_only["ym"] = vix_only["date"].str[:7]
        vix_m = vix_only.sort_values("date").groupby("ym")["close"].last()
        vix_summary = {
            "source_file": str(vix_path),
            "daily_rows_vix": len(vix_only),
            "monthly_observations": len(vix_m),
            "date_start": str(vix_m.index.min()),
            "date_end": str(vix_m.index.max()),
            "mean_month_end_vix": float(vix_m.mean()),
            "max_month_end_vix": float(vix_m.max()),
            "min_month_end_vix": float(vix_m.min()),
        }

    meta = {
        "sources": [str(wb_path), str(sh_path)],
        "n_periods": len(out_df),
        "n_assets": len(asset_cols),
        "periods_per_year": 12.0,
        "date_start": str(out_df["date"].iloc[0]),
        "date_end": str(out_df["date"].iloc[-1]),
        "assets": asset_cols,
        "min_simple_return": float(np.min(rets)),
        "max_simple_return": float(np.max(rets)),
        "rf_monthly_mean": float(out_df["rf"].mean()),
        "sample_cov_min_eig": float(eigvals[0]),
        "sample_cov_max_eig": float(eigvals[-1]),
        "sample_cov_cond": float(eigvals[-1] / eigvals[0]),
        "vix_regime_context": vix_summary,
    }
    return out_df, meta


def write_csv_full_precision(df: pd.DataFrame, path: Path) -> int:
    """Write DataFrame to CSV with full IEEE-754 f64 round-trip precision."""
    df.to_csv(path, index=False, float_format="%.17g", lineterminator="\n")
    return path.stat().st_size


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, Any] = {"seed": SEED, "datasets": {}}

    # (a) 30-asset x 756-day parity dataset (seed = 42)
    parity_df, parity_meta = simulate_factor_panel(
        n_assets=30,
        n_periods=756,
        n_sectors=5,
        intra_sector_corr=0.60,
        inter_sector_corr=0.15,
        min_annual_vol=0.10,
        max_annual_vol=0.35,
        annual_drift_range=(-0.02, 0.18),
        periods_per_year=252.0,
        rf_annual_range=(0.035, 0.050),
        start_date=dt.date(2023, 1, 2),
        seed=SEED,
    )
    parity_path = OUT_DIR / "parity.csv"
    parity_meta["file"] = str(parity_path.relative_to(REPO_ROOT))
    parity_meta["size_bytes"] = write_csv_full_precision(parity_df, parity_path)
    metadata["datasets"]["parity"] = parity_meta

    # (b) 200-asset x 2,500-day scale dataset (seed = 42, independent offset stream)
    scale_df, scale_meta = simulate_factor_panel(
        n_assets=200,
        n_periods=2500,
        n_sectors=10,
        intra_sector_corr=0.55,
        inter_sector_corr=0.12,
        min_annual_vol=0.10,
        max_annual_vol=0.40,
        annual_drift_range=(-0.01, 0.20),
        periods_per_year=252.0,
        rf_annual_range=(0.010, 0.052),
        start_date=dt.date(2016, 1, 4),
        seed=SEED + 1000,
    )
    scale_path = OUT_DIR / "scale.csv"
    scale_meta["file"] = str(scale_path.relative_to(REPO_ROOT))
    scale_meta["size_bytes"] = write_csv_full_precision(scale_df, scale_path)
    metadata["datasets"]["scale"] = scale_meta

    # (c) Real empirical multi-asset panel from $REAL_DATA_DIR
    real_env = os.environ.get("REAL_DATA_DIR", "/Volumes/T7/rust-econ-fleet/real_data")
    real_dir = Path(real_env)
    emp_built = build_empirical_panel(real_dir)
    if emp_built is not None:
        emp_df, emp_meta = emp_built
        emp_path = OUT_DIR / "empirical.csv"
        emp_meta["file"] = str(emp_path.relative_to(REPO_ROOT))
        emp_meta["size_bytes"] = write_csv_full_precision(emp_df, emp_path)
        metadata["datasets"]["empirical"] = emp_meta

    meta_path = OUT_DIR / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
