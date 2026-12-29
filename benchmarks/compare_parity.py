#!/usr/bin/env python3
"""Parity and speedup verifier comparing Rust kelly-cli vs independent Python/SciPy oracle."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "benchmarks" / "data"
BENCH_PY = os.environ.get("BENCH_PY", sys.executable)
TOLERANCE = 1e-9


def find_rust_bin() -> Path:
    """Locate compiled release kelly binary without forcing redundant rebuilds."""
    candidates: list[Path] = []
    target_env = os.environ.get("CARGO_TARGET_DIR")
    if target_env:
        candidates.append(Path(target_env) / "release" / "kelly")
        candidates.append(Path(target_env) / "release" / "kelly-cli")
    candidates.extend([
        REPO_ROOT / "target" / "release" / "kelly",
        REPO_ROOT / "target" / "release" / "kelly-cli",
    ])
    for cand in candidates:
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
    # Fall back to building release binary
    subprocess.run(["cargo", "build", "--release", "-p", "kelly-cli"], cwd=REPO_ROOT, check=True)
    for cand in candidates:
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(f"Could not locate compiled release binary in {candidates}")


def max_abs_diff(a: Any, b: Any) -> float:
    """Compute elementwise max absolute difference between floats or nested lists."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Shape mismatch: {arr_a.shape} vs {arr_b.shape}")
    if arr_a.size == 0:
        return 0.0
    if not (np.all(np.isfinite(arr_a)) and np.all(np.isfinite(arr_b))):
        if np.array_equal(np.isnan(arr_a), np.isnan(arr_b)):
            mask = np.isfinite(arr_a)
            return float(np.max(np.abs(arr_a[mask] - arr_b[mask]))) if np.any(mask) else 0.0
        return float("inf")
    return float(np.max(np.abs(arr_a - arr_b)))


def run_with_rss(cmd: list[str]) -> tuple[float, float]:
    """Run subprocess and return (wall_ms, peak_rss_mb) using /usr/bin/time."""
    time_bin = Path("/usr/bin/time")
    t0 = time.perf_counter()
    if time_bin.exists():
        flag = "-l" if sys.platform == "darwin" else "-v"
        proc = subprocess.run(
            [str(time_bin), flag, *cmd],
            cwd=REPO_ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        rss_mb = 0.0
        for line in proc.stderr.splitlines():
            if sys.platform == "darwin" and "maximum resident set size" in line:
                rss_bytes = int(line.strip().split()[0])
                rss_mb = rss_bytes / (1024.0 * 1024.0)
                break
            if sys.platform != "darwin" and "Maximum resident set size" in line:
                rss_kb = int(line.split(":")[-1].strip())
                rss_mb = rss_kb / 1024.0
                break
        return wall_ms, rss_mb
    subprocess.run(cmd, cwd=REPO_ROOT, stdout=subprocess.DEVNULL, check=True)
    return (time.perf_counter() - t0) * 1000.0, 0.0


def compare_parity_dicts(rust: dict[str, Any], py: dict[str, Any]) -> tuple[dict[str, float], dict[str, bool], list[str]]:
    """Compare every numeric output between Rust `kelly parity` and Python oracle."""
    diffs: dict[str, float] = {}
    exact_checks: dict[str, bool] = {}

    exact_checks["n_periods_match"] = rust["n_periods"] == py["n_periods"]
    exact_checks["n_assets_match"] = rust["n_assets"] == py["n_assets"]
    exact_checks["ref_cov_source_match"] = (
        rust["reference_covariance_source"] == py["reference_covariance_source"]
    )

    # 1. Covariance estimators
    for est_name in ("sample_ddof1", "sample_ddof0", "ledoit_wolf_identity", "ledoit_wolf_constant_correlation", "oas"):
        rc = rust["covariance"][est_name]
        pc = py["covariance"][est_name]
        for field in ("trace", "frobenius_norm_sq", "mean", "volatilities", "diag_variances"):
            diffs[f"cov.{est_name}.{field}"] = max_abs_diff(rc[field], pc[field])
        if pc["shrinkage_intensity"] is not None:
            diffs[f"cov.{est_name}.shrinkage_intensity"] = max_abs_diff(
                rc["shrinkage_intensity"], pc["shrinkage_intensity"]
            )

    # 2. ERC solvers (CCD, Newton, Hybrid vs Python reference + LW-CC Hybrid)
    erc_fields = (
        "weights",
        "marginal_risk_contributions",
        "risk_contributions",
        "relative_risk_contributions",
        "portfolio_volatility",
    )
    for solver in ("ccd", "newton", "hybrid"):
        for field in erc_fields:
            diffs[f"erc.{solver}.{field}"] = max_abs_diff(
                rust["erc"][solver][field], py["erc"]["reference"][field]
            )
    for field in erc_fields:
        diffs[f"erc.lw_cc_hybrid.{field}"] = max_abs_diff(
            rust["erc"]["lw_cc_hybrid"][field], py["erc"]["lw_cc_hybrid"][field]
        )
    diffs["erc.ccd_vs_newton_internal"] = float(rust["erc"]["max_abs_diff_ccd_vs_newton"])

    # 3. HRP (Single/Ward x Euclidean/Angular)
    for variant in ("single_euclidean", "ward_euclidean", "single_angular", "ward_angular"):
        rh = rust["hrp"][variant]
        ph = py["hrp"][variant]
        for field in ("weights", "portfolio_volatility", "risk_contributions", "relative_risk_contributions", "linkage_distances"):
            diffs[f"hrp.{variant}.{field}"] = max_abs_diff(rh[field], ph[field])
        exact_checks[f"hrp.{variant}.seriation_order_exact"] = (rh["seriation_order"] == ph["seriation_order"])

    # 4. Fractional Kelly (Quadratic & Empirical)
    kelly_fields = (
        "weights",
        "cash_weight",
        "expected_log_growth",
        "quadratic_log_growth",
        "portfolio_mean",
        "portfolio_volatility",
        "sharpe_ratio",
    )
    for case in (
        "quadratic_full_simplex",
        "quadratic_half_simplex",
        "quadratic_unconstrained_half",
        "empirical_full_simplex",
        "empirical_half_crra",
    ):
        for field in kelly_fields:
            diffs[f"kelly.{case}.{field}"] = max_abs_diff(rust["kelly"][case][field], py["kelly"][case][field])

    for field in kelly_fields:
        diffs[f"kelly.quadratic_half_capped.{field}"] = max_abs_diff(
            rust["kelly"]["quadratic_half_capped"]["result"][field],
            py["kelly"]["quadratic_half_capped"]["result"][field],
        )

    # 5. Purged walk-forward backtest parity
    if rust.get("walk_forward_erc") is not None and py.get("walk_forward_erc") is not None:
        rwf = rust["walk_forward_erc"]
        pwf = py["walk_forward_erc"]
        exact_checks["wf.n_folds_match"] = rwf["metrics"]["n_folds"] == pwf["metrics"]["n_folds"]
        exact_checks["wf.n_oos_periods_match"] = rwf["metrics"]["n_oos_periods"] == pwf["metrics"]["n_oos_periods"]
        exact_checks["wf.max_dd_dur_match"] = (
            rwf["metrics"]["max_drawdown_duration"] == pwf["metrics"]["max_drawdown_duration"]
        )
        for field in (
            "cumulative_return",
            "cagr",
            "annualized_mean",
            "annualized_volatility",
            "sharpe_ratio",
            "annualized_sharpe",
            "annualized_sortino",
            "max_drawdown",
            "calmar_ratio",
            "ulcer_index",
            "var",
            "cvar",
            "skewness",
            "kurtosis",
            "probabilistic_sharpe_ratio",
            "deflated_sharpe_ratio",
            "average_one_way_turnover",
            "total_transaction_cost",
        ):
            diffs[f"wf.metrics.{field}"] = max_abs_diff(rwf["metrics"][field], pwf["metrics"][field])
        diffs["wf.first_fold_weights"] = max_abs_diff(rwf["first_fold_weights"], pwf["first_fold_weights"])
        diffs["wf.last_fold_weights"] = max_abs_diff(rwf["last_fold_weights"], pwf["last_fold_weights"])

    failures: list[str] = []
    for k, v in diffs.items():
        if not np.isfinite(v) or v > TOLERANCE:
            failures.append(f"{k}: {v:.3e} > {TOLERANCE:.1e}")
    for k, ok in exact_checks.items():
        if not ok:
            failures.append(f"{k}: exact check FAILED")

    return diffs, exact_checks, failures


def run_dataset_comparison(rust_bin: Path, name: str, csv_path: Path, ppy: float, tmp: Path) -> dict[str, Any]:
    rust_parity_json = tmp / f"rust_parity_{name}.json"
    py_parity_json = tmp / f"py_parity_{name}.json"
    rust_bench_json = tmp / f"rust_bench_{name}.json"
    py_bench_json = tmp / f"py_bench_{name}.json"

    # Parity runs
    subprocess.run(
        [
            str(rust_bin),
            "parity",
            "--input",
            str(csv_path),
            "--periods-per-year",
            str(ppy),
            "--output",
            str(rust_parity_json),
        ],
        cwd=REPO_ROOT,
        stdout=subprocess.DEVNULL,
        check=True,
    )
    subprocess.run(
        [
            BENCH_PY,
            str(REPO_ROOT / "benchmarks" / "bench_python.py"),
            "--input",
            str(csv_path),
            "--dataset",
            name,
            "--periods-per-year",
            str(ppy),
            "--mode",
            "parity",
            "--parity-output",
            str(py_parity_json),
            "--output",
            str(tmp / f"py_parity_wrap_{name}.json"),
        ],
        cwd=REPO_ROOT,
        stdout=subprocess.DEVNULL,
        check=True,
    )

    rust_p = json.loads(rust_parity_json.read_text(encoding="utf-8"))
    py_p = json.loads(py_parity_json.read_text(encoding="utf-8"))
    diffs, exact_checks, failures = compare_parity_dicts(rust_p, py_p)

    # Fresh-process benchmark runs (median of 3 warm runs)
    _rw_ms, rust_rss_mb = run_with_rss([
        str(rust_bin),
        "bench",
        "--input",
        str(csv_path),
        "--runs",
        "3",
        "--periods-per-year",
        str(ppy),
        "--output",
        str(rust_bench_json),
    ])
    _pw_ms, py_rss_mb = run_with_rss([
        BENCH_PY,
        str(REPO_ROOT / "benchmarks" / "bench_python.py"),
        "--input",
        str(csv_path),
        "--dataset",
        name,
        "--periods-per-year",
        str(ppy),
        "--runs",
        "3",
        "--mode",
        "bench",
        "--output",
        str(py_bench_json),
    ])

    rust_b = json.loads(rust_bench_json.read_text(encoding="utf-8"))
    py_b = json.loads(py_bench_json.read_text(encoding="utf-8"))["bench"]

    # Also verify key bench estimates match
    bench_est_diffs = {
        k: max_abs_diff(rust_b["key_estimates"][k], py_b["key_estimates"][k])
        for k in (
            "lw_shrinkage_intensity",
            "erc_portfolio_volatility",
            "hrp_single_volatility",
            "hrp_ward_volatility",
            "kelly_quadratic_log_growth",
            "kelly_empirical_log_growth",
        )
    }
    for k, v in bench_est_diffs.items():
        if not np.isfinite(v) or v > TOLERANCE:
            failures.append(f"bench.{k}: {v:.3e} > {TOLERANCE:.1e}")

    stage_speedups = {
        k: (py_b["stage_median_ms"][k] / rust_b["stage_median_ms"][k] if rust_b["stage_median_ms"][k] > 0 else float("inf"))
        for k in rust_b["stage_median_ms"]
    }

    overall_max_diff = max(max(diffs.values(), default=0.0), max(bench_est_diffs.values(), default=0.0))
    return {
        "dataset": name,
        "input": str(csv_path.relative_to(REPO_ROOT)),
        "n_periods": rust_p["n_periods"],
        "n_assets": rust_p["n_assets"],
        "tolerance": TOLERANCE,
        "passed": len(failures) == 0,
        "max_abs_diff": overall_max_diff,
        "failures": failures,
        "exact_checks": exact_checks,
        "top_diffs": dict(sorted(diffs.items(), key=lambda kv: kv[1], reverse=True)[:12]),
        "method_max_diffs": {
            "covariance": max(v for k, v in diffs.items() if k.startswith("cov.")),
            "erc": max(v for k, v in diffs.items() if k.startswith("erc.")),
            "hrp": max(v for k, v in diffs.items() if k.startswith("hrp.")),
            "kelly": max(v for k, v in diffs.items() if k.startswith("kelly.")),
            "walk_forward": max((v for k, v in diffs.items() if k.startswith("wf.")), default=0.0),
        },
        "benchmark": {
            "rust_cold_e2e_ms": rust_b["cold_end_to_end_ms"],
            "rust_median_e2e_ms": rust_b["median_end_to_end_ms"],
            "rust_median_compute_ms": rust_b["median_compute_ms"],
            "rust_median_load_ms": rust_b["median_load_ms"],
            "rust_peak_rss_mb": rust_rss_mb,
            "rust_stage_median_ms": rust_b["stage_median_ms"],
            "rust_threads": rust_b["threads"],
            "python_cold_e2e_ms": py_b["cold_end_to_end_ms"],
            "python_median_e2e_ms": py_b["median_end_to_end_ms"],
            "python_median_compute_ms": py_b["median_compute_ms"],
            "python_median_load_ms": py_b["median_load_ms"],
            "python_peak_rss_mb": max(py_rss_mb, py_b.get("peak_rss_mb", 0.0)),
            "python_stage_median_ms": py_b["stage_median_ms"],
            "speedup_e2e": py_b["median_end_to_end_ms"] / rust_b["median_end_to_end_ms"],
            "speedup_compute": py_b["median_compute_ms"] / rust_b["median_compute_ms"],
            "stage_speedups": stage_speedups,
        },
    }


def main() -> None:
    rust_bin = find_rust_bin()
    datasets: list[tuple[str, Path, float]] = [
        ("parity", DATA_DIR / "parity.csv", 252.0),
        ("scale", DATA_DIR / "scale.csv", 252.0),
    ]
    emp_csv = DATA_DIR / "empirical.csv"
    if emp_csv.exists():
        datasets.append(("empirical", emp_csv, 12.0))

    for name, path, _ppy in datasets:
        if not path.exists():
            raise FileNotFoundError(f"Missing dataset `{name}` at {path}; run benchmarks/generate_data.py first")

    report: dict[str, Any] = {
        "rust_binary": str(rust_bin),
        "tolerance": TOLERANCE,
        "datasets": {},
    }
    all_passed = True

    with tempfile.TemporaryDirectory(prefix="kelly_parity_") as tmp_str:
        tmp = Path(tmp_str)
        for name, path, ppy in datasets:
            res = run_dataset_comparison(rust_bin, name, path, ppy, tmp)
            report["datasets"][name] = res
            if not res["passed"]:
                all_passed = False

    report["all_passed"] = all_passed
    out_path = REPO_ROOT / "benchmarks" / "parity_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
