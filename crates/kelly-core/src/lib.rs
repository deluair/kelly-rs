//! `kelly-core`: Pure base-Rust quantitative portfolio allocation and purged
//! walk-forward backtesting engine with zero external dependencies.
//!
//! # Modules
//! - [`error`]: Exhaustive non-panicking [`KellyError`] and [`Result`] types.
//! - [`linalg`]: Dense row-major [`Matrix`], compensated summation, Cholesky,
//!   partial-pivoting LU, cyclic Jacobi eigendecomposition, and exact simplex/box projections.
//! - [`rng`]: Deterministic `xoshiro256++` PRNG, factor-model panel generator,
//!   and Politis-Romano stationary block bootstrap sampler.
//! - [`io`]: Zero-dependency RFC-4180 CSV parser/writer, [`ReturnPanel`] loader,
//!   and JSON serializer.
//! - [`covariance`]: Sample, EWMA, Ledoit-Wolf (identity & constant correlation),
//!   and Oracle Approximating Shrinkage (OAS) covariance estimators.
//! - [`erc`]: Equal Risk Contribution & general Risk Budgeting (CCD, Damped Newton, Hybrid).
//! - [`hrp`]: Hierarchical Risk Parity (Single/Complete/Average/Ward linkage,
//!   quasi-diagonalization, recursive bisection).
//! - [`kelly`]: Multi-asset Fractional Kelly growth-optimal allocation under
//!   simplex and box constraints (Projected Newton).
//! - [`backtest`]: Purged & embargoed walk-forward backtester with transaction costs,
//!   PSR/DSR, and multi-core stationary bootstrap inference via `std::thread::scope`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod backtest;
pub mod covariance;
pub mod erc;
pub mod error;
pub mod hrp;
pub mod io;
pub mod kelly;
pub mod linalg;
pub mod rng;

pub use backtest::{
    run_walk_forward, AllocationStrategy, BacktestResult, BootstrapConfig, BootstrapSummary,
    ConfidenceInterval, FoldRecord, FoldSpec, PerformanceMetrics, PurgedKFoldSplit,
    TransactionCostModel, WalkForwardConfig, WindowMode,
};
pub use covariance::{
    estimate_covariance, estimate_covariance_parallel, CovarianceEstimate, CovarianceEstimator,
    DofConvention, ShrinkageTarget,
};
pub use erc::{solve_erc, ErcResult, ErcSolverMethod, RiskBudgetConfig, RiskDecomposition};
pub use error::{KellyError, Result};
pub use hrp::{
    solve_hrp, solve_hrp_parallel, ClusterVarianceMode, DendrogramNode, DistanceMetric, HrpConfig,
    HrpResult, LinkageMethod, LinkageTree,
};
pub use io::{CsvTable, JsonValue, MissingPolicy, ReturnPanel};
pub use kelly::{
    solve_kelly_empirical, solve_kelly_empirical_parallel, solve_kelly_quadratic, BudgetConstraint,
    FractionalScaling, KellyConfig, KellyConstraints, KellyObjective, KellyResult,
};
pub use linalg::{
    Cholesky, KahanSum, LuDecomposition, Matrix, NeumaierSum, SymmetricEigen, WelfordState,
};
pub use rng::{
    FactorPanelSpec, SplitMix64, SyntheticFactorPanel, Xoshiro256PlusPlus, Xoshiro256StarStar,
};
