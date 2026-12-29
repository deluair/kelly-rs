//! Unified error types for `kelly-core`.
//!
//! All public and internal library operations return [`Result<T>`] without panicking.

use std::fmt;

/// Convenience result alias using [`KellyError`].
pub type Result<T> = std::result::Result<T, KellyError>;

/// Exhaustive error type covering numerical, dimensional, constraint, convergence,
/// and input/output failures in `kelly-core`.
#[derive(Debug, Clone, PartialEq)]
pub enum KellyError {
    /// Vector or matrix dimensions do not match the operation's requirements.
    InvalidDimension {
        /// Short description of the operation or parameter.
        context: &'static str,
        /// Expected size.
        expected: usize,
        /// Actual observed size.
        actual: usize,
    },
    /// Required input slice, matrix, or dataset is empty.
    EmptyInput {
        /// Short description of the empty input.
        context: &'static str,
    },
    /// Too few observations to estimate a statistic or run a window.
    InsufficientObservations {
        /// Short description of the estimator or window.
        context: &'static str,
        /// Minimum observations required.
        required: usize,
        /// Actual observations supplied.
        actual: usize,
    },
    /// Encountered `NaN`, `+inf`, or `-inf` in floating-point data.
    NonFiniteValue {
        /// Location or parameter where the non-finite value appeared.
        context: &'static str,
        /// Flat element index where the invalid value was detected.
        index: usize,
        /// Observed non-finite floating-point value.
        value: f64,
    },
    /// Expected a symmetric matrix, but `|A[i,j] - A[j,i]|` exceeded tolerance.
    NotSymmetric {
        /// Maximum absolute asymmetry observed.
        max_asymmetry: f64,
        /// Symmetry tolerance threshold.
        tolerance: f64,
    },
    /// Matrix failed positive-definiteness check (e.g. non-positive Cholesky pivot).
    NotPositiveDefinite {
        /// Short description of the matrix or solver step.
        context: &'static str,
        /// Diagonal pivot index where factorization failed.
        pivot_index: usize,
        /// Observed non-positive or non-finite pivot value.
        pivot_value: f64,
    },
    /// Square matrix is singular or numerically rank-deficient.
    SingularMatrix {
        /// Short description of the matrix or linear solve.
        context: &'static str,
        /// Pivot index where near-zero pivot occurred.
        pivot_index: usize,
        /// Magnitude of the near-zero pivot.
        pivot_value: f64,
    },
    /// Asset has zero (or negative) sample variance, making correlation or inverse-variance undefined.
    ZeroVarianceAsset {
        /// Zero-based asset column index.
        asset_index: usize,
    },
    /// Configuration parameter violates its mathematical domain.
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Detailed reason for rejection.
        message: String,
    },
    /// Risk budget vector is non-positive, non-finite, or does not sum to one.
    InvalidRiskBudget {
        /// Detailed reason for rejection.
        message: String,
    },
    /// Optimization constraint set is empty (e.g. `lower[i] > upper[i]` or budget unreachable).
    InfeasibleConstraints {
        /// Detailed reason for infeasibility.
        message: String,
    },
    /// Portfolio produces non-positive gross wealth (`1 + r_p <= 0`) in at least one period.
    InsolventPortfolio {
        /// Zero-based time period where insolvency occurred.
        period: usize,
        /// Observed gross return factor `1 + r_p <= 0`.
        gross_return: f64,
    },
    /// Iterative optimizer failed to reach target tolerance within `max_iter`.
    ConvergenceFailure {
        /// Name of the iterative algorithm.
        solver: &'static str,
        /// Iterations executed prior to termination.
        iterations: usize,
        /// Final optimality residual norm.
        residual: f64,
        /// Target convergence tolerance.
        tolerance: f64,
    },
    /// Filesystem or stream I/O failure.
    Io {
        /// Human-readable error message.
        message: String,
    },
    /// Malformed CSV, numeric literal, or structured data input.
    ParseError {
        /// One-based line number (0 if not applicable).
        line: usize,
        /// One-based column number (0 if not applicable).
        column: usize,
        /// Detailed parsing failure description.
        message: String,
    },
    /// Scaffold placeholder for features scheduled in subsequent implementation stages.
    NotImplemented {
        /// Name of the unimplemented routine.
        feature: &'static str,
    },
}

impl fmt::Display for KellyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimension {
                context,
                expected,
                actual,
            } => write!(
                f,
                "invalid dimension in {context}: expected {expected}, got {actual}"
            ),
            Self::EmptyInput { context } => write!(f, "empty input in {context}"),
            Self::InsufficientObservations {
                context,
                required,
                actual,
            } => write!(
                f,
                "insufficient observations in {context}: required at least {required}, got {actual}"
            ),
            Self::NonFiniteValue {
                context,
                index,
                value,
            } => write!(
                f,
                "non-finite value in {context} at index {index}: {value}"
            ),
            Self::NotSymmetric {
                max_asymmetry,
                tolerance,
            } => write!(
                f,
                "matrix is not symmetric: max |A_ij - A_ji| = {max_asymmetry:.3e} exceeds tolerance {tolerance:.3e}"
            ),
            Self::NotPositiveDefinite {
                context,
                pivot_index,
                pivot_value,
            } => write!(
                f,
                "matrix is not positive definite in {context}: pivot[{pivot_index}] = {pivot_value:.3e}"
            ),
            Self::SingularMatrix {
                context,
                pivot_index,
                pivot_value,
            } => write!(
                f,
                "matrix is singular in {context}: pivot[{pivot_index}] = {pivot_value:.3e}"
            ),
            Self::ZeroVarianceAsset { asset_index } => {
                write!(f, "asset at index {asset_index} has zero variance")
            }
            Self::InvalidParameter { name, message } => {
                write!(f, "invalid parameter `{name}`: {message}")
            }
            Self::InvalidRiskBudget { message } => write!(f, "invalid risk budget: {message}"),
            Self::InfeasibleConstraints { message } => {
                write!(f, "infeasible constraints: {message}")
            }
            Self::InsolventPortfolio {
                period,
                gross_return,
            } => write!(
                f,
                "insolvent portfolio at period {period}: gross wealth factor {gross_return:.6e} <= 0"
            ),
            Self::ConvergenceFailure {
                solver,
                iterations,
                residual,
                tolerance,
            } => write!(
                f,
                "{solver} failed to converge after {iterations} iterations (residual {residual:.3e} > tol {tolerance:.3e})"
            ),
            Self::Io { message } => write!(f, "I/O error: {message}"),
            Self::ParseError {
                line,
                column,
                message,
            } => write!(f, "parse error at line {line}, column {column}: {message}"),
            Self::NotImplemented { feature } => {
                write!(f, "feature `{feature}` is not yet implemented")
            }
        }
    }
}

impl std::error::Error for KellyError {}

impl From<std::io::Error> for KellyError {
    fn from(err: std::io::Error) -> Self {
        Self::Io {
            message: err.to_string(),
        }
    }
}
