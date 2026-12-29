//! Sample covariance, EWMA covariance, Ledoit-Wolf linear shrinkage
//! (scaled identity and constant correlation), and Oracle Approximating Shrinkage (OAS).
//!
//! See `docs/MATH_SPEC.md` Section 2 for exact finite-sample formulas and
//! degrees-of-freedom conventions.

use crate::error::{KellyError, Result};
use crate::linalg::{axpy_unrolled4, dot_unrolled4, Matrix, NeumaierSum};

/// Degrees-of-freedom convention for sample covariance estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DofConvention {
    /// Unbiased sample covariance dividing by `T - 1` (`ddof = 1`).
    Unbiased,
    /// Maximum-likelihood covariance dividing by `T` (`ddof = 0`).
    Mle,
}

impl DofConvention {
    /// Returns the numeric degrees-of-freedom deduction (`1` or `0`).
    #[inline]
    pub const fn ddof(self) -> usize {
        match self {
            Self::Unbiased => 1,
            Self::Mle => 0,
        }
    }
}

/// Structured prior target for analytical linear covariance shrinkage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShrinkageTarget {
    /// Spherical target `F = (tr(S) / N) * I_N` (Ledoit & Wolf 2004a).
    ScaledIdentity,
    /// Constant-correlation target `F_ij = r_bar * sqrt(s_ii * s_jj)` (Ledoit & Wolf 2004b).
    ConstantCorrelation,
    /// Oracle Approximating Shrinkage toward scaled identity (Chen et al. 2010).
    OracleApproximating,
}

/// Covariance estimator specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CovarianceEstimator {
    /// Standard sample covariance with configurable degrees of freedom.
    Sample {
        /// Degrees-of-freedom adjustment (`ddof = 1` or `0`).
        ddof: DofConvention,
    },
    /// Exponentially weighted moving covariance with decay `lambda in (0, 1)`.
    Ewma {
        /// Exponential decay factor `lambda in (0, 1)` (e.g. `0.94` daily RiskMetrics).
        decay: f64,
        /// Degrees-of-freedom convention (exact Bessel reliability weight when `Unbiased`).
        ddof: DofConvention,
    },
    /// Analytical linear shrinkage covariance estimator.
    LedoitWolf {
        /// Shrinkage prior target matrix structure.
        target: ShrinkageTarget,
        /// Degrees-of-freedom adjustment applied to the inner sample covariance.
        ddof: DofConvention,
    },
}

impl Default for CovarianceEstimator {
    fn default() -> Self {
        Self::LedoitWolf {
            target: ShrinkageTarget::ConstantCorrelation,
            ddof: DofConvention::Unbiased,
        }
    }
}

/// Output bundle returned by covariance estimators.
#[derive(Debug, Clone, PartialEq)]
pub struct CovarianceEstimate {
    /// Estimated mean return vector (`len == N`).
    pub mean: Vec<f64>,
    /// Estimated symmetric covariance matrix (`N x N`).
    pub covariance: Matrix,
    /// Implied correlation matrix (`N x N`) with unit diagonal.
    pub correlation: Matrix,
    /// Per-asset standard deviations `sqrt(Sigma_ii)` (`len == N`).
    pub volatilities: Vec<f64>,
    /// Analytical shrinkage intensity `delta_hat in [0, 1]` when shrinkage is used.
    pub shrinkage_intensity: Option<f64>,
    /// Shrinkage target matrix `F` (`N x N`) when shrinkage is used.
    pub target_matrix: Option<Matrix>,
    /// Number of time observations `T` used in estimation.
    pub n_observations: usize,
    /// Number of risky assets `N`.
    pub n_assets: usize,
}

/// Computes column-wise arithmetic sample means using compensated summation.
pub fn sample_mean(returns: &Matrix) -> Result<Vec<f64>> {
    let t = returns.nrows();
    let n = returns.ncols();
    if t == 0 || n == 0 {
        return Err(KellyError::EmptyInput {
            context: "covariance::sample_mean",
        });
    }
    let data = returns.as_slice();
    let mut accum = vec![NeumaierSum::new(); n];
    for row in 0..t {
        let slice = &data[row * n..(row + 1) * n];
        for (acc, &v) in accum.iter_mut().zip(slice.iter()) {
            acc.add(v);
        }
    }
    let inv_t = 1.0 / (t as f64);
    Ok(accum.into_iter().map(|a| a.total() * inv_t).collect())
}

/// Converts a symmetric covariance matrix into `(correlation_matrix, volatilities)`.
pub fn covariance_to_correlation(covariance: &Matrix) -> Result<(Matrix, Vec<f64>)> {
    if !covariance.is_square() {
        return Err(KellyError::InvalidDimension {
            context: "covariance::covariance_to_correlation",
            expected: covariance.nrows(),
            actual: covariance.ncols(),
        });
    }
    let n = covariance.nrows();
    if n == 0 {
        return Err(KellyError::EmptyInput {
            context: "covariance::covariance_to_correlation",
        });
    }
    let cov = covariance.as_slice();
    let mut max_abs = 0.0_f64;
    for &v in cov {
        let av = v.abs();
        if av > max_abs {
            max_abs = av;
        }
    }
    covariance.validate_symmetric(1e-8 * (1.0 + max_abs))?;

    let mut vols = Vec::with_capacity(n);
    for i in 0..n {
        let var_i = cov[i * n + i];
        if !var_i.is_finite() || var_i <= 0.0 {
            return Err(KellyError::ZeroVarianceAsset { asset_index: i });
        }
        vols.push(var_i.sqrt());
    }

    let mut corr = vec![0.0_f64; n * n];
    for i in 0..n {
        corr[i * n + i] = 1.0;
        for j in (i + 1)..n {
            let cov_ij = 0.5 * (cov[i * n + j] + cov[j * n + i]);
            let rho = (cov_ij / (vols[i] * vols[j])).clamp(-1.0, 1.0);
            corr[i * n + j] = rho;
            corr[j * n + i] = rho;
        }
    }
    Ok((Matrix::new(n, n, corr)?, vols))
}

fn center_returns(returns: &Matrix) -> Result<(Vec<f64>, Matrix)> {
    let t = returns.nrows();
    let n = returns.ncols();
    if t == 0 || n == 0 {
        return Err(KellyError::EmptyInput {
            context: "covariance::center_returns",
        });
    }
    if t < 2 {
        return Err(KellyError::InsufficientObservations {
            context: "covariance::center_returns",
            required: 2,
            actual: t,
        });
    }
    let mean = sample_mean(returns)?;
    let raw = returns.as_slice();
    let mut centered = vec![0.0_f64; t * n];
    for row in 0..t {
        let r_slice = &raw[row * n..(row + 1) * n];
        let c_slice = &mut centered[row * n..(row + 1) * n];
        let (r_chunks, r_rem) = r_slice.as_chunks::<4>();
        let (c_chunks, c_rem) = c_slice.as_chunks_mut::<4>();
        let (m_chunks, m_rem) = mean.as_chunks::<4>();
        for ((c4, r4), m4) in c_chunks
            .iter_mut()
            .zip(r_chunks.iter())
            .zip(m_chunks.iter())
        {
            c4[0] = r4[0] - m4[0];
            c4[1] = r4[1] - m4[1];
            c4[2] = r4[2] - m4[2];
            c4[3] = r4[3] - m4[3];
        }
        for ((cv, &rv), &mv) in c_rem.iter_mut().zip(r_rem.iter()).zip(m_rem.iter()) {
            *cv = rv - mv;
        }
    }
    Ok((mean, Matrix::new(t, n, centered)?))
}

fn scaled_gram_parallel(
    centered: &Matrix,
    divisor: f64,
    n_threads: Option<usize>,
) -> Result<Matrix> {
    let mut gram = centered.gram_matrix_parallel(n_threads)?;
    let inv = 1.0 / divisor;
    let (chunks, rem) = gram.as_mut_slice().as_chunks_mut::<4>();
    for c in chunks {
        c[0] *= inv;
        c[1] *= inv;
        c[2] *= inv;
        c[3] *= inv;
    }
    for v in rem {
        *v *= inv;
    }
    Ok(gram)
}

fn blend_symmetric(target: &[f64], sample: &[f64], n: usize, delta: f64) -> Result<Matrix> {
    let one_minus = 1.0 - delta;
    let mut shrunk = vec![0.0_f64; n * n];
    for i in 0..n {
        let diag_idx = i * n + i;
        shrunk[diag_idx] = delta * target[diag_idx] + one_minus * sample[diag_idx];
        for j in (i + 1)..n {
            let ij = i * n + j;
            let ji = j * n + i;
            let v = delta * target[ij] + one_minus * sample[ij];
            shrunk[ij] = v;
            shrunk[ji] = v;
        }
    }
    Matrix::new(n, n, shrunk)
}

/// Estimates sample covariance `S(ddof)` from a `T x N` return matrix.
pub fn sample_covariance(returns: &Matrix, ddof: DofConvention) -> Result<CovarianceEstimate> {
    sample_covariance_with_threads(returns, ddof, Some(1))
}

fn sample_covariance_with_threads(
    returns: &Matrix,
    ddof: DofConvention,
    n_threads: Option<usize>,
) -> Result<CovarianceEstimate> {
    let t = returns.nrows();
    let n = returns.ncols();
    let (mean, centered) = center_returns(returns)?;
    let divisor = (t - ddof.ddof()) as f64;
    let covariance = scaled_gram_parallel(&centered, divisor, n_threads)?;
    let (correlation, volatilities) = covariance_to_correlation(&covariance)?;
    Ok(CovarianceEstimate {
        mean,
        covariance,
        correlation,
        volatilities,
        shrinkage_intensity: None,
        target_matrix: None,
        n_observations: t,
        n_assets: n,
    })
}

/// Estimates exponentially weighted moving covariance with decay `lambda in (0, 1)`.
pub fn ewma_covariance(
    returns: &Matrix,
    decay: f64,
    ddof: DofConvention,
) -> Result<CovarianceEstimate> {
    if !decay.is_finite() || decay <= 0.0 || decay >= 1.0 {
        return Err(KellyError::InvalidParameter {
            name: "decay",
            message: format!("EWMA decay must lie strictly in (0, 1), got {decay}"),
        });
    }
    let t = returns.nrows();
    let n = returns.ncols();
    if t == 0 || n == 0 {
        return Err(KellyError::EmptyInput {
            context: "covariance::ewma_covariance",
        });
    }
    if t < 2 {
        return Err(KellyError::InsufficientObservations {
            context: "covariance::ewma_covariance",
            required: 2,
            actual: t,
        });
    }

    // Build normalized weights from most recent (t - 1) backward to prevent underflow/cancellation
    let mut weights = vec![0.0_f64; t];
    let mut w_raw = 1.0_f64;
    let mut w_sum = NeumaierSum::new();
    for idx in (0..t).rev() {
        weights[idx] = w_raw;
        w_sum.add(w_raw);
        w_raw *= decay;
    }
    let inv_w_sum = 1.0 / w_sum.total();
    let mut w_sq_sum = NeumaierSum::new();
    for w in &mut weights {
        *w *= inv_w_sum;
        w_sq_sum.add((*w) * (*w));
    }

    let raw = returns.as_slice();
    let mut mean_acc = vec![NeumaierSum::new(); n];
    for row in 0..t {
        let w = weights[row];
        let slice = &raw[row * n..(row + 1) * n];
        for (acc, &v) in mean_acc.iter_mut().zip(slice.iter()) {
            acc.add(w * v);
        }
    }
    let mean: Vec<f64> = mean_acc.into_iter().map(|a| a.total()).collect();

    let denom = match ddof {
        DofConvention::Unbiased => 1.0 - w_sq_sum.total(),
        DofConvention::Mle => 1.0,
    };
    if denom <= 0.0 || !denom.is_finite() {
        return Err(KellyError::InsufficientObservations {
            context: "covariance::ewma_covariance effective sample size",
            required: 2,
            actual: t,
        });
    }

    let inv_denom = 1.0 / denom;
    let mut cov = vec![0.0_f64; n * n];
    let mut dev = vec![0.0_f64; n];
    for row in 0..t {
        let w = weights[row] * inv_denom;
        let slice = &raw[row * n..(row + 1) * n];
        let (d_chunks, d_rem) = dev.as_chunks_mut::<4>();
        let (s_chunks, s_rem) = slice.as_chunks::<4>();
        let (m_chunks, m_rem) = mean.as_chunks::<4>();
        for ((d4, s4), m4) in d_chunks
            .iter_mut()
            .zip(s_chunks.iter())
            .zip(m_chunks.iter())
        {
            d4[0] = s4[0] - m4[0];
            d4[1] = s4[1] - m4[1];
            d4[2] = s4[2] - m4[2];
            d4[3] = s4[3] - m4[3];
        }
        for ((dv, &sv), &mv) in d_rem.iter_mut().zip(s_rem.iter()).zip(m_rem.iter()) {
            *dv = sv - mv;
        }
        for i in 0..n {
            let wi = w * dev[i];
            if wi == 0.0 {
                continue;
            }
            let cov_row = &mut cov[i * n + i..(i + 1) * n];
            axpy_unrolled4(cov_row, wi, &dev[i..n]);
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            cov[j * n + i] = cov[i * n + j];
        }
    }

    let covariance = Matrix::new(n, n, cov)?;
    let (correlation, volatilities) = covariance_to_correlation(&covariance)?;
    Ok(CovarianceEstimate {
        mean,
        covariance,
        correlation,
        volatilities,
        shrinkage_intensity: None,
        target_matrix: None,
        n_observations: t,
        n_assets: n,
    })
}

/// Estimates Ledoit & Wolf (2004a) linear shrinkage covariance toward scaled identity.
pub fn ledoit_wolf_identity(returns: &Matrix, ddof: DofConvention) -> Result<CovarianceEstimate> {
    ledoit_wolf_identity_with_threads(returns, ddof, Some(1))
}

fn ledoit_wolf_identity_with_threads(
    returns: &Matrix,
    ddof: DofConvention,
    n_threads: Option<usize>,
) -> Result<CovarianceEstimate> {
    let t = returns.nrows();
    let n = returns.ncols();
    let (mean, centered) = center_returns(returns)?;
    let t_div = (t - ddof.ddof()) as f64;
    let t_f = t as f64;
    let n_f = n as f64;

    let sample = scaled_gram_parallel(&centered, t_div, n_threads)?;
    let m = sample.trace()? / n_f;
    let mut target_data = vec![0.0_f64; n * n];
    for i in 0..n {
        target_data[i * n + i] = m;
    }
    let target = Matrix::new(n, n, target_data)?;

    // d^2 = (1/N) ||S - m I||_F^2
    let s_slice = sample.as_slice();
    let mut d_sq_acc = NeumaierSum::new();
    for i in 0..n {
        let diag_diff = s_slice[i * n + i] - m;
        d_sq_acc.add(diag_diff * diag_diff);
        if i + 1 < n {
            let off = &s_slice[i * n + i + 1..(i + 1) * n];
            d_sq_acc.add(2.0 * dot_unrolled4(off, off));
        }
    }
    let d_sq = d_sq_acc.total() / n_f;

    // sum_k ||x_k||_2^4
    let x_slice = centered.as_slice();
    let mut sum_norm4 = NeumaierSum::new();
    for row in 0..t {
        let r_slice = &x_slice[row * n..(row + 1) * n];
        let n2 = dot_unrolled4(r_slice, r_slice);
        sum_norm4.add(n2 * n2);
    }

    // sum_k ||x_k x_k^T - S||_F^2 = sum_k ||x_k||_2^4 - 2*t_div*||S||_F^2 + T*||S||_F^2
    let s_frob_sq = sample.frobenius_norm_sq();
    let raw_b_num = sum_norm4.total() + (t_f - 2.0 * t_div) * s_frob_sq;
    let b_bar_sq = (raw_b_num / (n_f * t_div * t_div)).max(0.0);
    let b_hat_sq = b_bar_sq.min(d_sq);
    let delta = if d_sq <= 0.0 {
        0.0
    } else {
        (b_hat_sq / d_sq).clamp(0.0, 1.0)
    };

    let covariance = blend_symmetric(target.as_slice(), s_slice, n, delta)?;
    let (correlation, volatilities) = covariance_to_correlation(&covariance)?;

    Ok(CovarianceEstimate {
        mean,
        covariance,
        correlation,
        volatilities,
        shrinkage_intensity: Some(delta),
        target_matrix: Some(target),
        n_observations: t,
        n_assets: n,
    })
}

/// Estimates Ledoit & Wolf (2004b) linear shrinkage covariance toward the constant-correlation target.
pub fn ledoit_wolf_constant_correlation(
    returns: &Matrix,
    ddof: DofConvention,
) -> Result<CovarianceEstimate> {
    ledoit_wolf_constant_correlation_with_threads(returns, ddof, Some(1))
}

fn ledoit_wolf_constant_correlation_with_threads(
    returns: &Matrix,
    ddof: DofConvention,
    n_threads: Option<usize>,
) -> Result<CovarianceEstimate> {
    let t = returns.nrows();
    let n = returns.ncols();
    let (mean, centered) = center_returns(returns)?;
    let t_div = (t - ddof.ddof()) as f64;
    let t_f = t as f64;

    let sample = scaled_gram_parallel(&centered, t_div, n_threads)?;
    let s_slice = sample.as_slice();

    let mut s_sqrt = Vec::with_capacity(n);
    for i in 0..n {
        let sii = s_slice[i * n + i];
        if !sii.is_finite() || sii <= 0.0 {
            return Err(KellyError::ZeroVarianceAsset { asset_index: i });
        }
        s_sqrt.push(sii.sqrt());
    }

    // Average off-diagonal sample correlation r_bar
    let r_bar = if n == 1 {
        1.0
    } else {
        let mut r_sum = NeumaierSum::new();
        for i in 0..n {
            for j in (i + 1)..n {
                let rij = (s_slice[i * n + j] / (s_sqrt[i] * s_sqrt[j])).clamp(-1.0, 1.0);
                r_sum.add(rij);
            }
        }
        (2.0 * r_sum.total()) / ((n * (n - 1)) as f64)
    };

    // Constant-correlation target F_cc
    let mut target_data = vec![0.0_f64; n * n];
    let mut gamma_acc = NeumaierSum::new();
    for i in 0..n {
        target_data[i * n + i] = s_slice[i * n + i];
        for j in (i + 1)..n {
            let fij = r_bar * s_sqrt[i] * s_sqrt[j];
            target_data[i * n + j] = fij;
            target_data[j * n + i] = fij;
            let diff = fij - s_slice[i * n + j];
            gamma_acc.add(2.0 * diff * diff);
        }
    }
    let target = Matrix::new(n, n, target_data)?;
    let gamma_hat = gamma_acc.total();

    // Y = X^2, Z = X^3 for O(T * N^2) exact computation of pi_hat and rho_hat
    let x_slice = centered.as_slice();
    let total_len = x_slice.len();
    let mut y_data = vec![0.0_f64; total_len];
    let mut z_data = vec![0.0_f64; total_len];
    let (x_chunks, x_rem) = x_slice.as_chunks::<4>();
    let (y_chunks, y_rem) = y_data.as_chunks_mut::<4>();
    let (z_chunks, z_rem) = z_data.as_chunks_mut::<4>();
    for ((yc, zc), xc) in y_chunks
        .iter_mut()
        .zip(z_chunks.iter_mut())
        .zip(x_chunks.iter())
    {
        let v0 = xc[0] * xc[0];
        let v1 = xc[1] * xc[1];
        let v2 = xc[2] * xc[2];
        let v3 = xc[3] * xc[3];
        yc[0] = v0;
        yc[1] = v1;
        yc[2] = v2;
        yc[3] = v3;
        zc[0] = v0 * xc[0];
        zc[1] = v1 * xc[1];
        zc[2] = v2 * xc[2];
        zc[3] = v3 * xc[3];
    }
    for ((yv, zv), &xv) in y_rem.iter_mut().zip(z_rem.iter_mut()).zip(x_rem.iter()) {
        let v2 = xv * xv;
        *yv = v2;
        *zv = v2 * xv;
    }
    let y_mat = Matrix::new(t, n, y_data)?;
    let z_mat = Matrix::new(t, n, z_data)?;

    let yty = y_mat.gram_matrix_parallel(n_threads)?;
    let ztx = z_mat.transpose_mul_parallel(&centered, n_threads)?;
    let yty_slice = yty.as_slice();
    let ztx_slice = ztx.as_slice();

    let c_factor = 2.0 - t_f / t_div;
    let inv_t_div = 1.0 / t_div;

    let mut pi_acc = NeumaierSum::new();
    let mut rho_diag_acc = NeumaierSum::new();
    let mut rho_off_acc = NeumaierSum::new();

    for i in 0..n {
        let sii = s_slice[i * n + i];
        let pi_ii = (yty_slice[i * n + i] * inv_t_div - c_factor * sii * sii).max(0.0);
        pi_acc.add(pi_ii);
        rho_diag_acc.add(pi_ii);

        for j in (i + 1)..n {
            let sij = s_slice[i * n + j];
            let sjj = s_slice[j * n + j];
            let pi_ij = (yty_slice[i * n + j] * inv_t_div - c_factor * sij * sij).max(0.0);
            pi_acc.add(2.0 * pi_ij);

            let theta_ii_ij = ztx_slice[i * n + j] * inv_t_div - c_factor * sii * sij;
            let theta_jj_ij = ztx_slice[j * n + i] * inv_t_div - c_factor * sjj * sij;
            let term =
                (s_sqrt[j] / s_sqrt[i]) * theta_ii_ij + (s_sqrt[i] / s_sqrt[j]) * theta_jj_ij;
            // Both (i, j) and (j, i) contribute identically to the off-diagonal sum
            rho_off_acc.add(2.0 * term);
        }
    }

    let pi_hat = pi_acc.total();
    let rho_hat = rho_diag_acc.total() + 0.5 * r_bar * rho_off_acc.total();
    let delta = if gamma_hat <= 0.0 {
        0.0
    } else {
        let kappa_hat = (pi_hat - rho_hat) / gamma_hat;
        (kappa_hat / t_div).clamp(0.0, 1.0)
    };

    let covariance = blend_symmetric(target.as_slice(), s_slice, n, delta)?;
    let (correlation, volatilities) = covariance_to_correlation(&covariance)?;

    Ok(CovarianceEstimate {
        mean,
        covariance,
        correlation,
        volatilities,
        shrinkage_intensity: Some(delta),
        target_matrix: Some(target),
        n_observations: t,
        n_assets: n,
    })
}

/// Estimates Oracle Approximating Shrinkage (Chen et al. 2010) covariance toward scaled identity.
pub fn oas_covariance(returns: &Matrix) -> Result<CovarianceEstimate> {
    oas_covariance_with_threads(returns, Some(1))
}

fn oas_covariance_with_threads(
    returns: &Matrix,
    n_threads: Option<usize>,
) -> Result<CovarianceEstimate> {
    let t = returns.nrows();
    let n = returns.ncols();
    let (mean, centered) = center_returns(returns)?;
    let t_f = t as f64;
    let n_f = n as f64;

    let sample = scaled_gram_parallel(&centered, t_f, n_threads)?;
    let tr_s = sample.trace()?;
    let tr_s2 = sample.frobenius_norm_sq();
    let m = tr_s / n_f;

    let mut target_data = vec![0.0_f64; n * n];
    for i in 0..n {
        target_data[i * n + i] = m;
    }
    let target = Matrix::new(n, n, target_data)?;

    // Compute ||S - m I_N||_F^2 = tr(S^2) - tr(S)^2 / N directly to avoid catastrophic
    // cancellation when S is close to spherical.
    let s_slice = sample.as_slice();
    let mut denom_core_acc = NeumaierSum::new();
    for i in 0..n {
        let diag_diff = s_slice[i * n + i] - m;
        denom_core_acc.add(diag_diff * diag_diff);
        if i + 1 < n {
            let off = &s_slice[i * n + i + 1..(i + 1) * n];
            denom_core_acc.add(2.0 * dot_unrolled4(off, off));
        }
    }
    let denom_core = denom_core_acc.total();
    let delta = if denom_core <= 0.0 || n == 1 {
        1.0
    } else {
        let num = (1.0 - 2.0 / n_f) * tr_s2 + tr_s * tr_s;
        let denom = (t_f + 1.0 - 2.0 / n_f) * denom_core;
        if denom <= 0.0 {
            1.0
        } else {
            (num / denom).clamp(0.0, 1.0)
        }
    };

    let covariance = blend_symmetric(target.as_slice(), sample.as_slice(), n, delta)?;
    let (correlation, volatilities) = covariance_to_correlation(&covariance)?;

    Ok(CovarianceEstimate {
        mean,
        covariance,
        correlation,
        volatilities,
        shrinkage_intensity: Some(delta),
        target_matrix: Some(target),
        n_observations: t,
        n_assets: n,
    })
}

/// Dispatches covariance estimation according to [`CovarianceEstimator`].
pub fn estimate_covariance(
    returns: &Matrix,
    estimator: &CovarianceEstimator,
) -> Result<CovarianceEstimate> {
    estimate_covariance_parallel(returns, estimator, Some(1))
}

/// Dispatches covariance estimation according to [`CovarianceEstimator`], using up to
/// `n_threads` worker threads via `std::thread::scope` for high-dimensional matrices.
/// Produces bit-exact results identical to [`estimate_covariance`].
pub fn estimate_covariance_parallel(
    returns: &Matrix,
    estimator: &CovarianceEstimator,
    n_threads: Option<usize>,
) -> Result<CovarianceEstimate> {
    match *estimator {
        CovarianceEstimator::Sample { ddof } => {
            sample_covariance_with_threads(returns, ddof, n_threads)
        }
        CovarianceEstimator::Ewma { decay, ddof } => ewma_covariance(returns, decay, ddof),
        CovarianceEstimator::LedoitWolf { target, ddof } => match target {
            ShrinkageTarget::ScaledIdentity => {
                ledoit_wolf_identity_with_threads(returns, ddof, n_threads)
            }
            ShrinkageTarget::ConstantCorrelation => {
                ledoit_wolf_constant_correlation_with_threads(returns, ddof, n_threads)
            }
            ShrinkageTarget::OracleApproximating => oas_covariance_with_threads(returns, n_threads),
        },
    }
}
