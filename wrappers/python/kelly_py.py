"""Zero-extra-crate Python wrapper for the pure-Rust ``kelly`` CLI engine.

Marshals wide return panels (NumPy 2-D arrays, pandas DataFrames, or CSV paths)
through the compiled ``kelly`` binary (crate ``kelly-cli``) with lossless IEEE-754
CSV/JSON I/O and returns structured results backed by :class:`numpy.ndarray`.

Quick start (runnable doctest)::

    >>> import numpy as np
    >>> import kelly_py as kp
    >>> rng = np.random.default_rng(42)
    >>> factor = rng.normal(0.0004, 0.01, size=(120, 1))
    >>> returns = factor + rng.normal(0.0, 0.008, size=(120, 5))
    >>> assets = ["US_EQ", "INTL_EQ", "BOND", "GOLD", "CMDTY"]
    >>> erc = kp.erc(returns, assets=assets, threads=2)
    >>> isinstance(erc.weights, np.ndarray) and erc.weights.shape == (5,)
    True
    >>> bool(np.isclose(erc.weights.sum(), 1.0, atol=1e-12))
    True
    >>> bool(erc.max_rc_error < 1e-10)
    True
    >>> hrp = kp.hrp(returns, assets=assets, linkage="ward", threads=2)
    >>> bool(np.isclose(hrp.weights.sum(), 1.0, atol=1e-12))
    True
    >>> kel = kp.kelly(returns, assets=assets, fraction=0.5, threads=2)
    >>> bool(kel.converged and np.isclose(kel.weights.sum() + kel.cash_weight, 1.0, atol=1e-12))
    True
    >>> full = kp.estimate(returns, assets=assets, train_window=60, rebalance_step=20, purge=3, threads=2)
    >>> bool(full.walk_forward is not None and full.walk_forward.n_folds >= 2)
    True
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "BacktestResult",
    "BootstrapSummary",
    "CovarianceResult",
    "ErcResult",
    "EstimateResult",
    "HrpResult",
    "KellyAllocationResult",
    "KellyCliError",
    "KellyClient",
    "backtest",
    "covariance",
    "demo",
    "erc",
    "estimate",
    "find_kelly_binary",
    "hrp",
    "kelly",
]

ReturnInput = str | os.PathLike[str] | np.ndarray | Any

_RESERVED_AUTO_RF_COLS = frozenset({"rf", "risk_free", "risk_free_rate"})


class KellyCliError(RuntimeError):
    """Raised when the compiled ``kelly`` binary exits with a non-zero status."""

    def __init__(self, command: Sequence[str], returncode: int, stderr: str) -> None:
        self.command = tuple(command)
        self.returncode = returncode
        self.stderr = stderr.strip()
        msg = f"kelly CLI failed (exit {returncode}): {self.stderr or 'no stderr output'}"
        super().__init__(msg)


class _MappingDataclassMixin(Mapping[str, Any]):
    """Provide read-only dict-style access alongside typed dataclass attributes."""

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key) and not key.startswith("_"):
            return getattr(self, key)
        raw = getattr(self, "raw", None)
        if isinstance(raw, dict) and key in raw:
            return raw[key]
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (k for k in self.__dataclass_fields__ if k != "raw")  # type: ignore[attr-defined]

    def __len__(self) -> int:
        return sum(1 for k in self.__dataclass_fields__ if k != "raw")  # type: ignore[attr-defined]


@dataclass(frozen=True)
class CovarianceResult(_MappingDataclassMixin):
    """Covariance and shrinkage summary returned by ``kelly cov``."""

    estimator: str
    assets: tuple[str, ...]
    n_observations: int
    n_assets: int
    shrinkage_intensity: float | None
    trace: float
    frobenius_norm_sq: float
    mean: np.ndarray
    volatilities: np.ndarray
    diag_variances: np.ndarray
    elapsed_ms: float | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class ErcResult(_MappingDataclassMixin):
    """Equal Risk Contribution allocation returned by ``kelly erc``."""

    assets: tuple[str, ...]
    weights: np.ndarray
    marginal_risk_contributions: np.ndarray
    risk_contributions: np.ndarray
    relative_risk_contributions: np.ndarray
    portfolio_volatility: float
    max_rc_error: float
    grad_norm_inf: float
    iterations: int
    converged: bool
    covariance_estimator: str | None = None
    elapsed_ms: float | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class HrpResult(_MappingDataclassMixin):
    """Hierarchical Risk Parity allocation returned by ``kelly hrp``."""

    assets: tuple[str, ...]
    weights: np.ndarray
    seriation_order: np.ndarray
    portfolio_volatility: float
    risk_contributions: np.ndarray
    relative_risk_contributions: np.ndarray
    linkage_distances: np.ndarray | None = None
    covariance_estimator: str | None = None
    elapsed_ms: float | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class KellyAllocationResult(_MappingDataclassMixin):
    """Multi-asset Fractional Kelly allocation returned by ``kelly kelly``."""

    assets: tuple[str, ...]
    fraction: float
    weights: np.ndarray
    cash_weight: float
    expected_log_growth: float
    quadratic_log_growth: float
    portfolio_mean: float
    portfolio_volatility: float
    sharpe_ratio: float
    kkt_residual: float
    active_lower_count: int
    active_upper_count: int
    iterations: int
    converged: bool
    objective: str | None = None
    elapsed_ms: float | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class BootstrapSummary(_MappingDataclassMixin):
    """Politis-Romano stationary block bootstrap percentile intervals."""

    n_replicates: int
    avg_block_len: float
    confidence_level: float
    sharpe_ann_ci: np.ndarray
    cagr_ci: np.ndarray
    max_drawdown_ci: np.ndarray
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class BacktestResult(_MappingDataclassMixin):
    """Purged and embargoed walk-forward backtest metrics from ``kelly backtest``."""

    n_folds: int
    n_oos_periods: int
    cumulative_return: float
    cagr: float
    annualized_mean: float
    annualized_volatility: float
    sharpe_ratio: float
    annualized_sharpe: float
    annualized_sortino: float
    max_drawdown: float
    max_drawdown_duration: int
    calmar_ratio: float
    ulcer_index: float
    var: float
    cvar: float
    skewness: float
    kurtosis: float
    probabilistic_sharpe_ratio: float
    deflated_sharpe_ratio: float
    average_one_way_turnover: float
    total_transaction_cost: float
    bootstrap: BootstrapSummary | None = None
    strategy: str | None = None
    threads: int | None = None
    elapsed_ms: float | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class EstimateResult(_MappingDataclassMixin):
    """Full portfolio pipeline output returned by ``kelly estimate``."""

    version: str
    n_periods: int
    n_assets: int
    assets: tuple[str, ...]
    threads: int
    elapsed_ms: float
    load_ms: float
    compute_ms: float
    stage_ms: dict[str, float]
    covariance: CovarianceResult
    erc: ErcResult
    hrp_single: HrpResult
    hrp_ward: HrpResult
    kelly_quadratic: KellyAllocationResult
    kelly_empirical: KellyAllocationResult
    walk_forward: BacktestResult | None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


def _is_executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def find_kelly_binary(binary: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled ``kelly`` Rust binary (``kelly-cli`` crate).

    Search order:
      1. Explicit ``binary`` argument (file path or executable on ``PATH``).
      2. ``KELLY_BIN`` or ``KELLY_CLI_BIN`` environment variables.
      3. ``CARGO_TARGET_DIR/{release,debug}/kelly[.exe]``.
      4. Repo-relative and cwd-relative ``target/{release,debug}/kelly[.exe]``.
      5. ``kelly`` or ``kelly-cli`` on ``PATH``, then ``~/.cargo/bin/kelly``.
    """
    exe_names = ("kelly.exe", "kelly") if os.name == "nt" else ("kelly",)

    if binary is not None:
        cand = Path(binary).expanduser()
        if _is_executable(cand):
            return cand.resolve()
        resolved = shutil.which(str(binary))
        if resolved:
            return Path(resolved).resolve()
        raise FileNotFoundError(f"Configured kelly binary not found or not executable: {binary}")

    candidates: list[Path] = []
    for env_var in ("KELLY_BIN", "KELLY_CLI_BIN"):
        val = os.environ.get(env_var)
        if val:
            candidates.append(Path(val).expanduser())

    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        base = Path(cargo_target).expanduser()
        for profile in ("release", "debug"):
            for name in exe_names:
                candidates.append(base / profile / name)

    repo_root = Path(__file__).resolve().parents[2]
    for root in (repo_root, Path.cwd()):
        for profile in ("release", "debug"):
            for name in exe_names:
                candidates.append(root / "target" / profile / name)

    for cand in candidates:
        if _is_executable(cand):
            return cand.resolve()

    for cmd_name in ("kelly", "kelly-cli"):
        which_path = shutil.which(cmd_name)
        if which_path:
            return Path(which_path).resolve()

    cargo_home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
    for name in exe_names:
        cand = cargo_home / "bin" / name
        if _is_executable(cand):
            return cand.resolve()

    raise FileNotFoundError(
        "Could not locate compiled `kelly` binary. Build it with `cargo build --release` "
        "in the kelly-rs repository, add it to PATH, or set KELLY_BIN=/path/to/kelly."
    )


def _format_cell(value: float) -> str:
    if not math.isfinite(value):
        return ""
    return repr(float(value))


def _is_dataframe_like(obj: Any) -> bool:
    return (
        not isinstance(obj, (str, bytes, os.PathLike, np.ndarray))
        and hasattr(obj, "columns")
        and hasattr(obj, "to_numpy")
    )


def _prepare_csv_input(
    returns: ReturnInput,
    tmp_dir: Path,
    *,
    assets: Sequence[str] | None = None,
    dates: Sequence[str] | None = None,
    rf: np.ndarray | Sequence[float] | None = None,
    date_col: str | None = None,
    rf_col: str | None = None,
) -> tuple[Path, str | None, str | None]:
    """Return ``(csv_path, effective_date_col, effective_rf_col)``."""
    if isinstance(returns, (str, os.PathLike)):
        csv_path = Path(returns).expanduser()
        if not csv_path.is_file():
            raise FileNotFoundError(f"Return CSV file not found: {csv_path}")
        return csv_path, date_col, rf_col

    eff_date_col = date_col
    eff_rf_col = rf_col

    if _is_dataframe_like(returns):
        col_names = [str(c) for c in list(returns.columns)]
        rf_series: np.ndarray | None = None
        date_series: list[str] | None = None

        if date_col is not None:
            if date_col not in col_names:
                raise ValueError(f"date_col={date_col!r} not found in DataFrame columns")
            date_series = [str(v) for v in returns[date_col].tolist()]
            col_names = [c for c in col_names if c != date_col]
        elif dates is not None:
            date_series = [str(v) for v in dates]
        elif hasattr(returns, "index"):
            date_series = [str(v) for v in list(returns.index)]

        if rf is not None:
            rf_series = np.asarray(rf, dtype=np.float64)
        elif rf_col is not None:
            if rf_col not in col_names:
                raise ValueError(f"rf_col={rf_col!r} not found in DataFrame columns")
            rf_series = np.asarray(returns[rf_col].to_numpy(dtype=np.float64), dtype=np.float64)
            col_names = [c for c in col_names if c != rf_col]
        else:
            for c in list(col_names):
                if c.strip().lower() in _RESERVED_AUTO_RF_COLS:
                    rf_series = np.asarray(returns[c].to_numpy(dtype=np.float64), dtype=np.float64)
                    col_names = [k for k in col_names if k != c]
                    break

        matrix = np.asarray(returns[col_names].to_numpy(dtype=np.float64), dtype=np.float64)
        asset_names = [str(a) for a in assets] if assets is not None else col_names
    else:
        matrix = np.asarray(returns, dtype=np.float64)
        if matrix.ndim != 2:
            raise ValueError(f"returns must be a 2-D (T x N) array, got shape {matrix.shape}")
        asset_names = (
            [str(a) for a in assets]
            if assets is not None
            else [f"A{i:03d}" for i in range(matrix.shape[1])]
        )
        date_series = [str(d) for d in dates] if dates is not None else None
        rf_series = np.asarray(rf, dtype=np.float64) if rf is not None else None

    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(f"returns must be a non-empty 2-D (T x N) matrix, got shape {matrix.shape}")
    t_obs, n_assets = matrix.shape

    if len(asset_names) != n_assets:
        raise ValueError(f"len(assets)={len(asset_names)} does not match N={n_assets} columns")

    if date_series is None:
        date_series = [f"T{t:06d}" for t in range(t_obs)]
    elif len(date_series) != t_obs:
        raise ValueError(f"len(dates)={len(date_series)} does not match T={t_obs} rows")

    if rf_series is not None:
        rf_series = np.asarray(rf_series, dtype=np.float64).reshape(-1)
        if rf_series.shape[0] != t_obs:
            raise ValueError(f"len(rf)={rf_series.shape[0]} does not match T={t_obs} rows")

    # Guard against accidental collision with Rust's auto-detected date/rf columns
    eff_date_col = "__kelly_date"
    if rf_series is not None:
        eff_rf_col = "__kelly_rf"
    else:
        eff_rf_col = None
        for name in asset_names:
            if name.strip().lower() in _RESERVED_AUTO_RF_COLS:
                raise ValueError(
                    f"Asset column name {name!r} conflicts with kelly CLI's auto-detected "
                    "risk-free column names ('rf', 'risk_free', 'risk_free_rate'). "
                    "Rename the asset column or pass it via the `rf=` argument."
                )

    csv_path = tmp_dir / "panel.csv"
    header = [eff_date_col, *asset_names]
    if eff_rf_col is not None:
        header.append(eff_rf_col)

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        if rf_series is not None:
            for t in range(t_obs):
                row = [date_series[t]]
                row.extend(_format_cell(v) for v in matrix[t])
                row.append(_format_cell(rf_series[t]))
                writer.writerow(row)
        else:
            for t in range(t_obs):
                row = [date_series[t]]
                row.extend(_format_cell(v) for v in matrix[t])
                writer.writerow(row)

    return csv_path, eff_date_col, eff_rf_col


def _run_cli_json(
    subcommand: str,
    cli_args: Sequence[str],
    *,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    exe = find_kelly_binary(binary)
    with tempfile.TemporaryDirectory(prefix="kelly_py_") as tmp:
        out_json = Path(tmp) / "output.json"
        cmd = [str(exe), subcommand, *cli_args, "--output", str(out_json)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise KellyCliError(cmd, proc.returncode, proc.stderr)
        return json.loads(out_json.read_text(encoding="utf-8"))


def _run_panel_command(
    subcommand: str,
    returns: ReturnInput,
    extra_args: Sequence[str],
    *,
    assets: Sequence[str] | None = None,
    dates: Sequence[str] | None = None,
    rf: np.ndarray | Sequence[float] | None = None,
    date_col: str | None = None,
    rf_col: str | None = None,
    missing: str = "drop-row",
    threads: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    exe = find_kelly_binary(binary)
    with tempfile.TemporaryDirectory(prefix="kelly_py_") as tmp:
        tmp_path = Path(tmp)
        csv_path, eff_date_col, eff_rf_col = _prepare_csv_input(
            returns,
            tmp_path,
            assets=assets,
            dates=dates,
            rf=rf,
            date_col=date_col,
            rf_col=rf_col,
        )
        out_json = tmp_path / "output.json"
        cmd: list[str] = [
            str(exe),
            subcommand,
            "--input",
            str(csv_path),
            "--missing",
            str(missing),
            "--output",
            str(out_json),
        ]
        if eff_date_col is not None:
            cmd.extend(["--date-col", eff_date_col])
        if eff_rf_col is not None:
            cmd.extend(["--rf-col", eff_rf_col])
        if threads is not None:
            cmd.extend(["--threads", str(int(threads))])
        cmd.extend(extra_args)

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise KellyCliError(cmd, proc.returncode, proc.stderr)
        return json.loads(out_json.read_text(encoding="utf-8"))


def _f64_array(values: Sequence[float]) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


def _i64_array(values: Sequence[int | float]) -> np.ndarray:
    return np.asarray(values, dtype=np.int64)


def _parse_covariance(
    payload: dict[str, Any],
    assets: tuple[str, ...],
    *,
    elapsed_ms: float | None = None,
    raw: dict[str, Any] | None = None,
) -> CovarianceResult:
    shrink = payload.get("shrinkage_intensity")
    return CovarianceResult(
        estimator=str(payload["estimator"]),
        assets=assets,
        n_observations=int(payload["n_observations"]),
        n_assets=int(payload["n_assets"]),
        shrinkage_intensity=float(shrink) if shrink is not None else None,
        trace=float(payload["trace"]),
        frobenius_norm_sq=float(payload["frobenius_norm_sq"]),
        mean=_f64_array(payload["mean"]),
        volatilities=_f64_array(payload["volatilities"]),
        diag_variances=_f64_array(payload["diag_variances"]),
        elapsed_ms=elapsed_ms,
        raw=raw if raw is not None else payload,
    )


def _parse_erc(
    payload: dict[str, Any],
    assets: tuple[str, ...],
    *,
    covariance_estimator: str | None = None,
    elapsed_ms: float | None = None,
    raw: dict[str, Any] | None = None,
) -> ErcResult:
    return ErcResult(
        assets=assets,
        weights=_f64_array(payload["weights"]),
        marginal_risk_contributions=_f64_array(payload["marginal_risk_contributions"]),
        risk_contributions=_f64_array(payload["risk_contributions"]),
        relative_risk_contributions=_f64_array(payload["relative_risk_contributions"]),
        portfolio_volatility=float(payload["portfolio_volatility"]),
        max_rc_error=float(payload["max_rc_error"]),
        grad_norm_inf=float(payload["grad_norm_inf"]),
        iterations=int(payload["iterations"]),
        converged=bool(payload["converged"]),
        covariance_estimator=covariance_estimator,
        elapsed_ms=elapsed_ms,
        raw=raw if raw is not None else payload,
    )


def _parse_hrp(
    payload: dict[str, Any],
    assets: tuple[str, ...],
    *,
    covariance_estimator: str | None = None,
    elapsed_ms: float | None = None,
    raw: dict[str, Any] | None = None,
) -> HrpResult:
    dists = payload.get("linkage_distances")
    return HrpResult(
        assets=assets,
        weights=_f64_array(payload["weights"]),
        seriation_order=_i64_array(payload["seriation_order"]),
        portfolio_volatility=float(payload["portfolio_volatility"]),
        risk_contributions=_f64_array(payload["risk_contributions"]),
        relative_risk_contributions=_f64_array(payload["relative_risk_contributions"]),
        linkage_distances=_f64_array(dists) if dists is not None else None,
        covariance_estimator=covariance_estimator,
        elapsed_ms=elapsed_ms,
        raw=raw if raw is not None else payload,
    )


def _parse_kelly(
    payload: dict[str, Any],
    assets: tuple[str, ...],
    *,
    objective: str | None = None,
    elapsed_ms: float | None = None,
    raw: dict[str, Any] | None = None,
) -> KellyAllocationResult:
    return KellyAllocationResult(
        assets=assets,
        fraction=float(payload["fraction"]),
        weights=_f64_array(payload["weights"]),
        cash_weight=float(payload["cash_weight"]),
        expected_log_growth=float(payload["expected_log_growth"]),
        quadratic_log_growth=float(payload["quadratic_log_growth"]),
        portfolio_mean=float(payload["portfolio_mean"]),
        portfolio_volatility=float(payload["portfolio_volatility"]),
        sharpe_ratio=float(payload["sharpe_ratio"]),
        kkt_residual=float(payload["kkt_residual"]),
        active_lower_count=int(payload["active_lower_count"]),
        active_upper_count=int(payload["active_upper_count"]),
        iterations=int(payload["iterations"]),
        converged=bool(payload["converged"]),
        objective=objective,
        elapsed_ms=elapsed_ms,
        raw=raw if raw is not None else payload,
    )


def _parse_backtest(
    metrics: dict[str, Any],
    *,
    strategy: str | None = None,
    threads: int | None = None,
    elapsed_ms: float | None = None,
    raw: dict[str, Any] | None = None,
) -> BacktestResult:
    bs_raw = metrics.get("bootstrap")
    bs = (
        BootstrapSummary(
            n_replicates=int(bs_raw["n_replicates"]),
            avg_block_len=float(bs_raw["avg_block_len"]),
            confidence_level=float(bs_raw["confidence_level"]),
            sharpe_ann_ci=_f64_array(bs_raw["sharpe_ann_ci"]),
            cagr_ci=_f64_array(bs_raw["cagr_ci"]),
            max_drawdown_ci=_f64_array(bs_raw["max_drawdown_ci"]),
            raw=bs_raw,
        )
        if isinstance(bs_raw, dict)
        else None
    )
    return BacktestResult(
        n_folds=int(metrics["n_folds"]),
        n_oos_periods=int(metrics["n_oos_periods"]),
        cumulative_return=float(metrics["cumulative_return"]),
        cagr=float(metrics["cagr"]),
        annualized_mean=float(metrics["annualized_mean"]),
        annualized_volatility=float(metrics["annualized_volatility"]),
        sharpe_ratio=float(metrics["sharpe_ratio"]),
        annualized_sharpe=float(metrics["annualized_sharpe"]),
        annualized_sortino=float(metrics["annualized_sortino"]),
        max_drawdown=float(metrics["max_drawdown"]),
        max_drawdown_duration=int(metrics["max_drawdown_duration"]),
        calmar_ratio=float(metrics["calmar_ratio"]),
        ulcer_index=float(metrics["ulcer_index"]),
        var=float(metrics["var"]),
        cvar=float(metrics["cvar"]),
        skewness=float(metrics["skewness"]),
        kurtosis=float(metrics["kurtosis"]),
        probabilistic_sharpe_ratio=float(metrics["probabilistic_sharpe_ratio"]),
        deflated_sharpe_ratio=float(metrics["deflated_sharpe_ratio"]),
        average_one_way_turnover=float(metrics["average_one_way_turnover"]),
        total_transaction_cost=float(metrics["total_transaction_cost"]),
        bootstrap=bs,
        strategy=strategy,
        threads=threads,
        elapsed_ms=elapsed_ms,
        raw=raw if raw is not None else metrics,
    )


def covariance(
    returns: ReturnInput,
    *,
    estimator: str = "lw-cc",
    decay: float | None = None,
    assets: Sequence[str] | None = None,
    dates: Sequence[str] | None = None,
    rf: np.ndarray | Sequence[float] | None = None,
    date_col: str | None = None,
    rf_col: str | None = None,
    missing: str = "drop-row",
    threads: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> CovarianceResult:
    """Estimate shrinkage or sample covariance summary via ``kelly cov``."""
    extra = ["--estimator", estimator]
    if decay is not None:
        extra.extend(["--decay", repr(float(decay))])
    doc = _run_panel_command(
        "cov",
        returns,
        extra,
        assets=assets,
        dates=dates,
        rf=rf,
        date_col=date_col,
        rf_col=rf_col,
        missing=missing,
        threads=threads,
        binary=binary,
    )
    asset_tuple = tuple(str(a) for a in doc["assets"])
    return _parse_covariance(
        doc["covariance"],
        asset_tuple,
        elapsed_ms=float(doc["elapsed_ms"]),
        raw=doc,
    )


def erc(
    returns: ReturnInput,
    *,
    method: str = "hybrid",
    estimator: str = "lw-cc",
    decay: float | None = None,
    assets: Sequence[str] | None = None,
    dates: Sequence[str] | None = None,
    rf: np.ndarray | Sequence[float] | None = None,
    date_col: str | None = None,
    rf_col: str | None = None,
    missing: str = "drop-row",
    threads: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> ErcResult:
    """Compute Equal Risk Contribution (Risk Parity) weights via ``kelly erc``."""
    extra = ["--method", method, "--estimator", estimator]
    if decay is not None:
        extra.extend(["--decay", repr(float(decay))])
    doc = _run_panel_command(
        "erc",
        returns,
        extra,
        assets=assets,
        dates=dates,
        rf=rf,
        date_col=date_col,
        rf_col=rf_col,
        missing=missing,
        threads=threads,
        binary=binary,
    )
    asset_tuple = tuple(str(a) for a in doc["assets"])
    return _parse_erc(
        doc["erc"],
        asset_tuple,
        covariance_estimator=str(doc["covariance_estimator"]),
        elapsed_ms=float(doc["elapsed_ms"]),
        raw=doc,
    )


def hrp(
    returns: ReturnInput,
    *,
    linkage: str = "single",
    metric: str = "euclidean",
    estimator: str = "lw-cc",
    decay: float | None = None,
    assets: Sequence[str] | None = None,
    dates: Sequence[str] | None = None,
    rf: np.ndarray | Sequence[float] | None = None,
    date_col: str | None = None,
    rf_col: str | None = None,
    missing: str = "drop-row",
    threads: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> HrpResult:
    """Compute Hierarchical Risk Parity weights via ``kelly hrp``."""
    extra = ["--linkage", linkage, "--metric", metric, "--estimator", estimator]
    if decay is not None:
        extra.extend(["--decay", repr(float(decay))])
    doc = _run_panel_command(
        "hrp",
        returns,
        extra,
        assets=assets,
        dates=dates,
        rf=rf,
        date_col=date_col,
        rf_col=rf_col,
        missing=missing,
        threads=threads,
        binary=binary,
    )
    asset_tuple = tuple(str(a) for a in doc["assets"])
    return _parse_hrp(
        doc["hrp"],
        asset_tuple,
        covariance_estimator=str(doc["covariance_estimator"]),
        elapsed_ms=float(doc["elapsed_ms"]),
        raw=doc,
    )


def kelly(
    returns: ReturnInput,
    *,
    objective: str = "empirical",
    fraction: float = 0.5,
    max_weight: float | None = None,
    rf_rate: float | None = None,
    estimator: str = "lw-cc",
    decay: float | None = None,
    assets: Sequence[str] | None = None,
    dates: Sequence[str] | None = None,
    rf: np.ndarray | Sequence[float] | None = None,
    date_col: str | None = None,
    rf_col: str | None = None,
    missing: str = "drop-row",
    threads: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> KellyAllocationResult:
    """Compute multi-asset Fractional Kelly weights via ``kelly kelly``."""
    extra = [
        "--objective",
        objective,
        "--fraction",
        repr(float(fraction)),
        "--estimator",
        estimator,
    ]
    if max_weight is not None:
        extra.extend(["--max-weight", repr(float(max_weight))])
    if rf_rate is not None:
        extra.extend(["--rf", repr(float(rf_rate))])
    if decay is not None:
        extra.extend(["--decay", repr(float(decay))])
    doc = _run_panel_command(
        "kelly",
        returns,
        extra,
        assets=assets,
        dates=dates,
        rf=rf,
        date_col=date_col,
        rf_col=rf_col,
        missing=missing,
        threads=threads,
        binary=binary,
    )
    asset_tuple = tuple(str(a) for a in doc["assets"])
    return _parse_kelly(
        doc["kelly"],
        asset_tuple,
        objective=str(doc["objective"]),
        elapsed_ms=float(doc["elapsed_ms"]),
        raw=doc,
    )


def backtest(
    returns: ReturnInput,
    *,
    strategy: str = "erc",
    window: str = "rolling",
    train_window: int | None = None,
    rebalance_step: int | None = None,
    purge: int | None = None,
    embargo: int | None = None,
    cost_bps: float | None = None,
    bootstrap: int | None = None,
    periods_per_year: float = 252.0,
    fraction: float = 0.5,
    rf_rate: float | None = None,
    estimator: str = "lw-cc",
    decay: float | None = None,
    assets: Sequence[str] | None = None,
    dates: Sequence[str] | None = None,
    rf: np.ndarray | Sequence[float] | None = None,
    date_col: str | None = None,
    rf_col: str | None = None,
    missing: str = "drop-row",
    threads: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> BacktestResult:
    """Run purged and embargoed walk-forward backtest via ``kelly backtest``."""
    extra = [
        "--strategy",
        strategy,
        "--window",
        window,
        "--estimator",
        estimator,
        "--periods-per-year",
        repr(float(periods_per_year)),
        "--fraction",
        repr(float(fraction)),
    ]
    if train_window is not None:
        extra.extend(["--train-window", str(int(train_window))])
    if rebalance_step is not None:
        extra.extend(["--rebalance-step", str(int(rebalance_step))])
    if purge is not None:
        extra.extend(["--purge", str(int(purge))])
    if embargo is not None:
        extra.extend(["--embargo", str(int(embargo))])
    if cost_bps is not None:
        extra.extend(["--cost-bps", repr(float(cost_bps))])
    if bootstrap is not None:
        extra.extend(["--bootstrap", str(int(bootstrap))])
    if rf_rate is not None:
        extra.extend(["--rf", repr(float(rf_rate))])
    if decay is not None:
        extra.extend(["--decay", repr(float(decay))])

    doc = _run_panel_command(
        "backtest",
        returns,
        extra,
        assets=assets,
        dates=dates,
        rf=rf,
        date_col=date_col,
        rf_col=rf_col,
        missing=missing,
        threads=threads,
        binary=binary,
    )
    return _parse_backtest(
        doc["metrics"],
        strategy=str(doc["strategy"]),
        threads=int(doc["threads"]),
        elapsed_ms=float(doc["elapsed_ms"]),
        raw=doc,
    )


def estimate(
    returns: ReturnInput,
    *,
    fraction: float = 0.5,
    rf_rate: float | None = None,
    periods_per_year: float = 252.0,
    train_window: int | None = None,
    rebalance_step: int | None = None,
    purge: int | None = None,
    embargo: int | None = None,
    cost_bps: float | None = None,
    bootstrap: int | None = None,
    assets: Sequence[str] | None = None,
    dates: Sequence[str] | None = None,
    rf: np.ndarray | Sequence[float] | None = None,
    date_col: str | None = None,
    rf_col: str | None = None,
    missing: str = "drop-row",
    threads: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> EstimateResult:
    """Run the full portfolio estimation suite via ``kelly estimate``."""
    extra = [
        "--fraction",
        repr(float(fraction)),
        "--periods-per-year",
        repr(float(periods_per_year)),
    ]
    if rf_rate is not None:
        extra.extend(["--rf", repr(float(rf_rate))])
    if train_window is not None:
        extra.extend(["--train-window", str(int(train_window))])
    if rebalance_step is not None:
        extra.extend(["--rebalance-step", str(int(rebalance_step))])
    if purge is not None:
        extra.extend(["--purge", str(int(purge))])
    if embargo is not None:
        extra.extend(["--embargo", str(int(embargo))])
    if cost_bps is not None:
        extra.extend(["--cost-bps", repr(float(cost_bps))])
    if bootstrap is not None:
        extra.extend(["--bootstrap", str(int(bootstrap))])

    doc = _run_panel_command(
        "estimate",
        returns,
        extra,
        assets=assets,
        dates=dates,
        rf=rf,
        date_col=date_col,
        rf_col=rf_col,
        missing=missing,
        threads=threads,
        binary=binary,
    )
    asset_tuple = tuple(str(a) for a in doc["assets"])
    wf_raw = doc.get("walk_forward")
    wf = _parse_backtest(wf_raw) if isinstance(wf_raw, dict) else None

    return EstimateResult(
        version=str(doc["version"]),
        n_periods=int(doc["n_periods"]),
        n_assets=int(doc["n_assets"]),
        assets=asset_tuple,
        threads=int(doc["threads"]),
        elapsed_ms=float(doc["elapsed_ms"]),
        load_ms=float(doc["load_ms"]),
        compute_ms=float(doc["compute_ms"]),
        stage_ms={k: float(v) for k, v in doc["stage_ms"].items()},
        covariance=_parse_covariance(doc["covariance"], asset_tuple),
        erc=_parse_erc(doc["erc"], asset_tuple),
        hrp_single=_parse_hrp(doc["hrp_single"], asset_tuple),
        hrp_ward=_parse_hrp(doc["hrp_ward"], asset_tuple),
        kelly_quadratic=_parse_kelly(doc["kelly_quadratic"], asset_tuple, objective="quad"),
        kelly_empirical=_parse_kelly(doc["kelly_empirical"], asset_tuple, objective="empirical"),
        walk_forward=wf,
        raw=doc,
    )


def demo(
    *,
    threads: int | None = None,
    binary: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run ``kelly demo`` and return parsed results with NumPy array fields."""
    extra = ["--threads", str(int(threads))] if threads is not None else []
    doc = _run_cli_json("demo", extra, binary=binary)
    n_assets = len(doc["erc"]["weights"])
    assets = tuple(f"A{i:02d}" for i in range(n_assets))
    return {
        "command": doc["command"],
        "elapsed_ms": float(doc["elapsed_ms"]),
        "erc": _parse_erc(doc["erc"], assets),
        "hrp_single": _parse_hrp(doc["hrp_single"], assets),
        "hrp_ward": _parse_hrp(doc["hrp_ward"], assets),
        "kelly_quadratic": _parse_kelly(doc["kelly_quadratic"], assets, objective="quad"),
        "kelly_empirical": _parse_kelly(doc["kelly_empirical"], assets, objective="empirical"),
        "walk_forward": _parse_backtest(doc["walk_forward"]),
    }


class KellyClient:
    """Stateful convenience wrapper holding a resolved ``kelly`` binary and default threads."""

    def __init__(
        self,
        binary: str | os.PathLike[str] | None = None,
        *,
        threads: int | None = None,
    ) -> None:
        self.binary = find_kelly_binary(binary)
        self.threads = threads

    def _defaults(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        merged = dict(kwargs)
        merged.setdefault("binary", self.binary)
        if self.threads is not None:
            merged.setdefault("threads", self.threads)
        return merged

    def covariance(self, returns: ReturnInput, **kwargs: Any) -> CovarianceResult:
        return covariance(returns, **self._defaults(kwargs))

    def erc(self, returns: ReturnInput, **kwargs: Any) -> ErcResult:
        return erc(returns, **self._defaults(kwargs))

    def hrp(self, returns: ReturnInput, **kwargs: Any) -> HrpResult:
        return hrp(returns, **self._defaults(kwargs))

    def kelly(self, returns: ReturnInput, **kwargs: Any) -> KellyAllocationResult:
        return kelly(returns, **self._defaults(kwargs))

    def backtest(self, returns: ReturnInput, **kwargs: Any) -> BacktestResult:
        return backtest(returns, **self._defaults(kwargs))

    def estimate(self, returns: ReturnInput, **kwargs: Any) -> EstimateResult:
        return estimate(returns, **self._defaults(kwargs))

    def demo(self, **kwargs: Any) -> dict[str, Any]:
        return demo(**self._defaults(kwargs))


def _run_example() -> None:
    rng = np.random.default_rng(2026)
    mkt = rng.normal(0.00035, 0.011, size=(252, 1))
    returns = mkt + rng.normal(0.0, 0.009, size=(252, 6))
    assets = ["SP500", "EAFE", "UST10Y", "TIPS", "GOLD", "CMDTY"]

    res = estimate(
        returns,
        assets=assets,
        fraction=0.5,
        train_window=126,
        rebalance_step=21,
        purge=5,
        threads=2,
    )
    print(f"kelly-py example (binary: {find_kelly_binary()})")
    print(f"Panel: {res.n_periods} x {res.n_assets} | LW-CC delta={res.covariance.shrinkage_intensity:.4f}")
    print(f"{'Asset':<8} {'ERC':>8} {'HRP-S':>8} {'HRP-W':>8} {'Kelly-Q':>8} {'Kelly-E':>8}")
    for i, name in enumerate(res.assets):
        print(
            f"{name:<8} "
            f"{res.erc.weights[i]:8.4f} "
            f"{res.hrp_single.weights[i]:8.4f} "
            f"{res.hrp_ward.weights[i]:8.4f} "
            f"{res.kelly_quadratic.weights[i]:8.4f} "
            f"{res.kelly_empirical.weights[i]:8.4f}"
        )
    if res.walk_forward is not None:
        wf = res.walk_forward
        print(
            f"Purged WF ({wf.n_folds} folds, {wf.n_oos_periods} OOS): "
            f"Ann. Sharpe={wf.annualized_sharpe:.3f}, Max DD={wf.max_drawdown:.2%}, PSR={wf.probabilistic_sharpe_ratio:.3f}"
        )


if __name__ == "__main__":
    import doctest
    import sys

    failures, attempted = doctest.testmod(verbose=False)
    if failures:
        sys.exit(1)
    print(f"doctest: {attempted} checks passed.")
    _run_example()
