//! Deterministic zero-dependency pseudorandom number generators, distribution
//! samplers, synthetic factor-model benchmark panel generators, and stationary
//! block bootstrap index samplers.

use crate::error::{KellyError, Result};
use crate::linalg::{log_sum_exp, Cholesky, Matrix};

/// SplitMix64 64-bit state mixer used for deterministic seed expansion and
/// independent parallel stream derivation.
#[derive(Debug, Clone, Copy)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Initializes SplitMix64 with `seed`.
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generates the next mixed 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Deterministic `xoshiro256++` generator (Blackman & Vigna 2021) with cached
/// Box-Muller standard normal state and exact Marsaglia-Tsang continuous samplers.
#[derive(Debug, Clone)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl Xoshiro256PlusPlus {
    /// Constructs a generator from a 64-bit seed via [`SplitMix64`].
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        Self {
            s: [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()],
            spare_normal: None,
        }
    }

    /// Derives an independent deterministic substream for parallel workers or
    /// bootstrap replicates (`stream_id`).
    pub fn split_stream(base_seed: u64, stream_id: u64) -> Self {
        let mut mixer = SplitMix64::new(base_seed ^ stream_id.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        Self::from_seed(mixer.next_u64())
    }

    /// Draws the next uniform 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Draws a uniform `f64` in `[0.0, 1.0)` with 53 bits of precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Draws a uniform index in `0..bound` without modulo bias.
    pub fn next_usize(&mut self, bound: usize) -> Result<usize> {
        if bound == 0 {
            return Err(KellyError::InvalidParameter {
                name: "bound",
                message: "upper bound must be strictly positive".to_string(),
            });
        }
        let bound_u64 = bound as u64;
        let threshold = bound_u64.wrapping_neg() % bound_u64;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return Ok((r % bound_u64) as usize);
            }
        }
    }

    /// Draws an i.i.d. standard normal `N(0, 1)` variate via Box-Muller transform.
    pub fn next_standard_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        let u1 = loop {
            let u = self.next_f64();
            if u > 0.0 {
                break u;
            }
        };
        let u2 = self.next_f64();
        let radius = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        self.spare_normal = Some(radius * theta.sin());
        radius * theta.cos()
    }

    /// Draws a Gamma variate `Gamma(shape, scale)` using Marsaglia & Tsang (2000).
    pub fn next_gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if !shape.is_finite() || shape <= 0.0 {
            return Err(KellyError::InvalidParameter {
                name: "shape",
                message: format!("gamma shape must be finite and > 0, got {shape}"),
            });
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(KellyError::InvalidParameter {
                name: "scale",
                message: format!("gamma scale must be finite and > 0, got {scale}"),
            });
        }
        if shape < 1.0 {
            let g = self.next_gamma(shape + 1.0, 1.0)?;
            let u = loop {
                let u = self.next_f64();
                if u > 0.0 {
                    break u;
                }
            };
            return Ok(g * u.powf(1.0 / shape) * scale);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let z = self.next_standard_normal();
            let v_root = 1.0 + c * z;
            if v_root <= 0.0 {
                continue;
            }
            let v = v_root * v_root * v_root;
            let u = loop {
                let u = self.next_f64();
                if u > 0.0 {
                    break u;
                }
            };
            let z2 = z * z;
            if u < 1.0 - 0.0331 * z2 * z2 {
                return Ok(d * v * scale);
            }
            if u.ln() < 0.5 * z2 + d * (1.0 - v + v.ln()) {
                return Ok(d * v * scale);
            }
        }
    }

    /// Draws a Beta variate `Beta(alpha, beta)` via two independent Gamma draws.
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        let x = self.next_gamma(alpha, 1.0)?;
        let y = self.next_gamma(beta, 1.0)?;
        let total = x + y;
        if total == 0.0 {
            return Ok(0.5);
        }
        Ok(x / total)
    }

    /// Draws a Dirichlet simplex vector `Dirichlet(alphas)` via normalized Gamma draws
    /// (with log-space softmax fallback for very small shape parameters to prevent `0/0` NaN).
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(KellyError::EmptyInput {
                context: "Xoshiro256PlusPlus::next_dirichlet",
            });
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut sum = 0.0_f64;
        let mut use_log_space = false;
        for &a in alphas {
            if !a.is_finite() || a <= 0.0 {
                return Err(KellyError::InvalidParameter {
                    name: "shape",
                    message: format!("Dirichlet alpha must be finite and > 0, got {a}"),
                });
            }
            if a < 0.05 {
                use_log_space = true;
            }
        }
        if !use_log_space {
            for &a in alphas {
                let g = self.next_gamma(a, 1.0)?;
                sum += g;
                draws.push(g);
            }
            if sum > 0.0 && sum.is_finite() {
                for v in &mut draws {
                    *v /= sum;
                }
                return Ok(draws);
            }
            draws.clear();
        }
        // Log-space Gamma draw for tiny alpha: ln(Gamma(a)) = ln(Gamma(a + 1)) + ln(U) / a
        let mut log_draws = Vec::with_capacity(alphas.len());
        for &a in alphas {
            let lg = if a < 1.0 {
                let g1 = self.next_gamma(a + 1.0, 1.0)?;
                let u = loop {
                    let u = self.next_f64();
                    if u > 0.0 {
                        break u;
                    }
                };
                g1.ln() + u.ln() / a
            } else {
                self.next_gamma(a, 1.0)?.ln()
            };
            log_draws.push(lg);
        }
        let lse = log_sum_exp(&log_draws)?;
        for lg in log_draws {
            draws.push((lg - lse).exp());
        }
        Ok(draws)
    }

    /// Draws a Student-t variate `t(df)` with `df > 0` degrees of freedom.
    pub fn next_student_t(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(KellyError::InvalidParameter {
                name: "df",
                message: format!("Student-t df must be finite and > 0, got {df}"),
            });
        }
        let z = self.next_standard_normal();
        let half_df = 0.5 * df;
        let chi2 = self.next_gamma(half_df, 2.0)?;
        if chi2 > 0.0 {
            return Ok(z / (chi2 / df).sqrt());
        }
        // Log-space scale fallback when tiny df causes Gamma(df/2) to underflow to 0.0
        let g1 = self.next_gamma(half_df + 1.0, 1.0)?;
        let u = loop {
            let u = self.next_f64();
            if u > 0.0 {
                break u;
            }
        };
        let ln_chi2_over_df = g1.ln() + u.ln() / half_df + (2.0 / df).ln();
        let val = z * (-0.5 * ln_chi2_over_df).exp();
        if !val.is_finite() {
            return Err(KellyError::NonFiniteValue {
                context: "Xoshiro256PlusPlus::next_student_t",
                index: 0,
                value: val,
            });
        }
        Ok(val)
    }
}

/// Deterministic `xoshiro256**` generator (Blackman & Vigna 2021) for
/// reproducible Monte Carlo simulations.
#[derive(Debug, Clone)]
pub struct Xoshiro256StarStar {
    s: [u64; 4],
}

impl Xoshiro256StarStar {
    /// Constructs a `xoshiro256**` generator from a 64-bit seed via [`SplitMix64`].
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        Self {
            s: [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()],
        }
    }

    /// Draws the next uniform 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Draws a uniform `f64` in `[0.0, 1.0)` with 53 bits of precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }
}

/// Configuration for deterministic multi-sector factor-model synthetic return panels
/// used in parity verification and large-scale throughput benchmarks.
#[derive(Debug, Clone)]
pub struct FactorPanelSpec {
    /// Number of risky assets `N`.
    pub n_assets: usize,
    /// Number of discrete return observations `T`.
    pub n_periods: usize,
    /// Number of correlated sectors / clusters.
    pub n_sectors: usize,
    /// Pairwise within-sector target correlation.
    pub intra_sector_corr: f64,
    /// Pairwise cross-sector target correlation.
    pub inter_sector_corr: f64,
    /// Minimum annualized asset volatility.
    pub min_annual_vol: f64,
    /// Maximum annualized asset volatility.
    pub max_annual_vol: f64,
    /// Annualized expected return range `(min_mu, max_mu)`.
    pub annual_drift_range: (f64, f64),
    /// Periods per year used to scale drift and volatility (e.g. `252.0` daily, `12.0` monthly).
    pub periods_per_year: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for FactorPanelSpec {
    fn default() -> Self {
        Self {
            n_assets: 30,
            n_periods: 756,
            n_sectors: 5,
            intra_sector_corr: 0.60,
            inter_sector_corr: 0.15,
            min_annual_vol: 0.10,
            max_annual_vol: 0.35,
            annual_drift_range: (0.03, 0.14),
            periods_per_year: 252.0,
            seed: 20_261_228,
        }
    }
}

/// Deterministic synthetic multi-sector return panel and its ground-truth population moments.
#[derive(Debug, Clone, PartialEq)]
pub struct SyntheticFactorPanel {
    /// Simulated return matrix (`T x N`).
    pub returns: Matrix,
    /// Population per-period expected return vector (`len == N`).
    pub population_mean: Vec<f64>,
    /// Population per-period covariance matrix (`N x N`).
    pub population_covariance: Matrix,
}

/// Generates a deterministic multi-sector return panel `(T x N)` along with its
/// population mean vector and population covariance matrix.
pub fn generate_factor_return_panel(spec: &FactorPanelSpec) -> Result<SyntheticFactorPanel> {
    if spec.n_assets == 0 {
        return Err(KellyError::EmptyInput {
            context: "rng::generate_factor_return_panel n_assets",
        });
    }
    if spec.n_periods < 2 {
        return Err(KellyError::InsufficientObservations {
            context: "rng::generate_factor_return_panel n_periods",
            required: 2,
            actual: spec.n_periods,
        });
    }
    if spec.n_sectors == 0 {
        return Err(KellyError::InvalidParameter {
            name: "n_sectors",
            message: "n_sectors must be at least 1".to_string(),
        });
    }
    if !spec.periods_per_year.is_finite() || spec.periods_per_year <= 0.0 {
        return Err(KellyError::InvalidParameter {
            name: "periods_per_year",
            message: "periods_per_year must be finite and > 0".to_string(),
        });
    }
    if !spec.min_annual_vol.is_finite()
        || !spec.max_annual_vol.is_finite()
        || spec.min_annual_vol <= 0.0
        || spec.min_annual_vol > spec.max_annual_vol
    {
        return Err(KellyError::InvalidParameter {
            name: "annual_vol",
            message: "annual volatility bounds must satisfy 0 < min <= max".to_string(),
        });
    }
    if !spec.annual_drift_range.0.is_finite()
        || !spec.annual_drift_range.1.is_finite()
        || spec.annual_drift_range.0 > spec.annual_drift_range.1
    {
        return Err(KellyError::InvalidParameter {
            name: "annual_drift_range",
            message: "annual drift range must satisfy min <= max and be finite".to_string(),
        });
    }
    if !spec.intra_sector_corr.is_finite()
        || !spec.inter_sector_corr.is_finite()
        || spec.intra_sector_corr <= -1.0
        || spec.intra_sector_corr >= 1.0
        || spec.inter_sector_corr <= -1.0
        || spec.inter_sector_corr >= 1.0
    {
        return Err(KellyError::InvalidParameter {
            name: "sector_corr",
            message: "correlations must lie strictly in (-1, 1)".to_string(),
        });
    }

    let n = spec.n_assets;
    let t = spec.n_periods;
    let k = spec.n_sectors;
    let mut rng = Xoshiro256PlusPlus::from_seed(spec.seed);

    let inv_sqrt_a = 1.0 / spec.periods_per_year.sqrt();
    let inv_a = 1.0 / spec.periods_per_year;

    // Assign assets across sectors with interleaved ordering so HRP seriation is non-trivial
    let sectors: Vec<usize> = (0..n).map(|i| i % k).collect();

    // Deterministic heterogeneous per-asset volatilities and drifts
    let mut vols = Vec::with_capacity(n);
    let mut population_mean = Vec::with_capacity(n);
    for _ in 0..n {
        let u_vol = rng.next_f64();
        let ann_vol = spec.min_annual_vol + u_vol * (spec.max_annual_vol - spec.min_annual_vol);
        vols.push(ann_vol * inv_sqrt_a);

        let u_mu = rng.next_f64();
        let ann_mu = spec.annual_drift_range.0
            + u_mu * (spec.annual_drift_range.1 - spec.annual_drift_range.0);
        population_mean.push(ann_mu * inv_a);
    }

    // Build exact population covariance matrix
    let population_covariance = Matrix::from_fn(n, n, |i, j| {
        if i == j {
            vols[i] * vols[i]
        } else {
            let rho = if sectors[i] == sectors[j] {
                spec.intra_sector_corr
            } else {
                spec.inter_sector_corr
            };
            rho * vols[i] * vols[j]
        }
    })?;

    let mut data = vec![0.0_f64; t * n];

    // Fast exact O(T * N) 2-level orthogonal factor simulation when feasible
    if spec.inter_sector_corr >= 0.0 && spec.intra_sector_corr >= spec.inter_sector_corr {
        let load_mkt = spec.inter_sector_corr.sqrt();
        let load_sec = (spec.intra_sector_corr - spec.inter_sector_corr).sqrt();
        let load_idio = (1.0 - spec.intra_sector_corr).sqrt();
        let mut sec_shocks = vec![0.0_f64; k];

        for row in 0..t {
            let mkt = rng.next_standard_normal();
            for s in &mut sec_shocks {
                *s = rng.next_standard_normal();
            }
            let row_slice = &mut data[row * n..(row + 1) * n];
            for i in 0..n {
                let idio = rng.next_standard_normal();
                let z = load_mkt * mkt + load_sec * sec_shocks[sectors[i]] + load_idio * idio;
                row_slice[i] = population_mean[i] + vols[i] * z;
            }
        }
    } else {
        // General correlation structure via exact Cholesky factor of population covariance
        let chol = Cholesky::factor(&population_covariance)?;
        let l = chol.lower().as_slice();
        let mut z = vec![0.0_f64; n];
        for row in 0..t {
            for zi in &mut z {
                *zi = rng.next_standard_normal();
            }
            let row_slice = &mut data[row * n..(row + 1) * n];
            for i in 0..n {
                let mut acc = population_mean[i];
                let l_row = i * n;
                for j in 0..=i {
                    acc += l[l_row + j] * z[j];
                }
                row_slice[i] = acc;
            }
        }
    }

    let returns = Matrix::new(t, n, data)?;
    Ok(SyntheticFactorPanel {
        returns,
        population_mean,
        population_covariance,
    })
}

/// Fills `out` (`len == n_obs`) with circular time indices following the Politis & Romano (1994)
/// stationary bootstrap with geometric block length averaging `avg_block_len` (zero allocations).
pub fn stationary_bootstrap_indices_into(
    n_obs: usize,
    avg_block_len: f64,
    rng: &mut Xoshiro256PlusPlus,
    out: &mut [usize],
) -> Result<()> {
    if n_obs == 0 {
        return Err(KellyError::EmptyInput {
            context: "rng::stationary_bootstrap_indices",
        });
    }
    if out.len() != n_obs {
        return Err(KellyError::InvalidDimension {
            context: "rng::stationary_bootstrap_indices_into out",
            expected: n_obs,
            actual: out.len(),
        });
    }
    if !avg_block_len.is_finite() || avg_block_len < 1.0 {
        return Err(KellyError::InvalidParameter {
            name: "avg_block_len",
            message: format!("avg_block_len must be finite and >= 1.0, got {avg_block_len}"),
        });
    }
    let restart_prob = 1.0 / avg_block_len;
    let mut cur = rng.next_usize(n_obs)?;
    out[0] = cur;
    for slot in out.iter_mut().skip(1) {
        if rng.next_f64() < restart_prob {
            cur = rng.next_usize(n_obs)?;
        } else {
            cur += 1;
            if cur == n_obs {
                cur = 0;
            }
        }
        *slot = cur;
    }
    Ok(())
}

/// Samples `n_obs` circular time indices following the Politis & Romano (1994)
/// stationary bootstrap with geometric block length averaging `avg_block_len`.
pub fn stationary_bootstrap_indices(
    n_obs: usize,
    avg_block_len: f64,
    rng: &mut Xoshiro256PlusPlus,
) -> Result<Vec<usize>> {
    if n_obs == 0 {
        return Err(KellyError::EmptyInput {
            context: "rng::stationary_bootstrap_indices",
        });
    }
    let mut indices = vec![0_usize; n_obs];
    stationary_bootstrap_indices_into(n_obs, avg_block_len, rng, &mut indices)?;
    Ok(indices)
}
