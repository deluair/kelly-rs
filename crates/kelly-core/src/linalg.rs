//! Pure-Rust dense linear algebra, numerically stable accumulators, matrix
//! factorizations, simplex/box projections, and special statistical functions.
//!
//! All algorithms operate in IEEE-754 `f64` with zero external dependencies and
//! zero panicking indexing in library paths.

use std::thread;

use crate::error::{KellyError, Result};

/// Dense row-major `f64` matrix (`nrows x ncols`).
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    nrows: usize,
    ncols: usize,
    data: Vec<f64>,
}

impl Matrix {
    /// Creates a new row-major matrix from flat storage after validating dimensions
    /// and finiteness.
    pub fn new(nrows: usize, ncols: usize, data: Vec<f64>) -> Result<Self> {
        let expected = nrows
            .checked_mul(ncols)
            .ok_or(KellyError::InvalidParameter {
                name: "shape",
                message: format!("matrix dimensions {nrows}x{ncols} overflow usize"),
            })?;
        if data.len() != expected {
            return Err(KellyError::InvalidDimension {
                context: "Matrix::new",
                expected,
                actual: data.len(),
            });
        }
        validate_finite_slice(&data, "Matrix::new")?;
        Ok(Self { nrows, ncols, data })
    }

    /// Creates a zero-initialized `nrows x ncols` matrix.
    pub fn zeros(nrows: usize, ncols: usize) -> Result<Self> {
        let len = nrows
            .checked_mul(ncols)
            .ok_or(KellyError::InvalidParameter {
                name: "shape",
                message: format!("matrix dimensions {nrows}x{ncols} overflow usize"),
            })?;
        Ok(Self {
            nrows,
            ncols,
            data: vec![0.0; len],
        })
    }

    /// Creates an `n x n` identity matrix.
    pub fn identity(n: usize) -> Result<Self> {
        let mut mat = Self::zeros(n, n)?;
        for i in 0..n {
            mat.data[i * n + i] = 1.0;
        }
        Ok(mat)
    }

    /// Creates a matrix populated by evaluating `f(row, col)` for every entry.
    pub fn from_fn<F>(nrows: usize, ncols: usize, mut f: F) -> Result<Self>
    where
        F: FnMut(usize, usize) -> f64,
    {
        let len = nrows
            .checked_mul(ncols)
            .ok_or(KellyError::InvalidParameter {
                name: "shape",
                message: format!("matrix dimensions {nrows}x{ncols} overflow usize"),
            })?;
        let mut data = Vec::with_capacity(len);
        for i in 0..nrows {
            for j in 0..ncols {
                let v = f(i, j);
                if !v.is_finite() {
                    return Err(KellyError::NonFiniteValue {
                        context: "Matrix::from_fn",
                        index: i * ncols + j,
                        value: v,
                    });
                }
                data.push(v);
            }
        }
        Ok(Self { nrows, ncols, data })
    }

    /// Returns the number of rows.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Returns the number of columns.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Returns `true` when `nrows == ncols`.
    #[inline]
    pub fn is_square(&self) -> bool {
        self.nrows == self.ncols
    }

    /// Returns an immutable view of the contiguous row-major storage.
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Returns a mutable view of the contiguous row-major storage.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Returns entry `(row, col)` with bounds validation.
    pub fn get(&self, row: usize, col: usize) -> Result<f64> {
        if row >= self.nrows {
            return Err(KellyError::InvalidDimension {
                context: "Matrix::get row",
                expected: self.nrows,
                actual: row,
            });
        }
        if col >= self.ncols {
            return Err(KellyError::InvalidDimension {
                context: "Matrix::get col",
                expected: self.ncols,
                actual: col,
            });
        }
        Ok(self.data[row * self.ncols + col])
    }

    /// Sets entry `(row, col)` to a finite value with bounds validation.
    pub fn set(&mut self, row: usize, col: usize, value: f64) -> Result<()> {
        if row >= self.nrows {
            return Err(KellyError::InvalidDimension {
                context: "Matrix::set row",
                expected: self.nrows,
                actual: row,
            });
        }
        if col >= self.ncols {
            return Err(KellyError::InvalidDimension {
                context: "Matrix::set col",
                expected: self.ncols,
                actual: col,
            });
        }
        if !value.is_finite() {
            return Err(KellyError::NonFiniteValue {
                context: "Matrix::set",
                index: row * self.ncols + col,
                value,
            });
        }
        self.data[row * self.ncols + col] = value;
        Ok(())
    }

    /// Returns slice view of row `row`.
    pub fn row(&self, row: usize) -> Result<&[f64]> {
        if row >= self.nrows {
            return Err(KellyError::InvalidDimension {
                context: "Matrix::row",
                expected: self.nrows,
                actual: row,
            });
        }
        let start = row * self.ncols;
        Ok(&self.data[start..start + self.ncols])
    }

    /// Verifies that the matrix is square and symmetric within `tolerance`.
    pub fn validate_symmetric(&self, tolerance: f64) -> Result<()> {
        if !self.is_square() {
            return Err(KellyError::InvalidDimension {
                context: "Matrix::validate_symmetric",
                expected: self.nrows,
                actual: self.ncols,
            });
        }
        if !tolerance.is_finite() || tolerance < 0.0 {
            return Err(KellyError::InvalidParameter {
                name: "tolerance",
                message: "symmetry tolerance must be finite and non-negative".to_string(),
            });
        }
        let mut max_asym = 0.0_f64;
        for i in 0..self.nrows {
            for j in (i + 1)..self.ncols {
                let diff = (self.data[i * self.ncols + j] - self.data[j * self.ncols + i]).abs();
                if diff > max_asym {
                    max_asym = diff;
                }
            }
        }
        if max_asym > tolerance {
            return Err(KellyError::NotSymmetric {
                max_asymmetry: max_asym,
                tolerance,
            });
        }
        Ok(())
    }

    /// Returns the symmetrized matrix `0.5 * (A + A^T)`.
    pub fn symmetrize(&self) -> Result<Self> {
        if !self.is_square() {
            return Err(KellyError::InvalidDimension {
                context: "Matrix::symmetrize",
                expected: self.nrows,
                actual: self.ncols,
            });
        }
        let n = self.nrows;
        let mut out = vec![0.0_f64; n * n];
        for i in 0..n {
            out[i * n + i] = self.data[i * n + i];
            for j in (i + 1)..n {
                let avg = 0.5 * (self.data[i * n + j] + self.data[j * n + i]);
                out[i * n + j] = avg;
                out[j * n + i] = avg;
            }
        }
        Self::new(n, n, out)
    }

    /// Returns the matrix transpose `A^T` using cache-friendly 32x32 tiling.
    pub fn transpose(&self) -> Result<Self> {
        let rows = self.nrows;
        let cols = self.ncols;
        let mut out = vec![0.0_f64; rows * cols];
        const TILE: usize = 32;
        let mut i0 = 0_usize;
        while i0 < rows {
            let i_end = (i0 + TILE).min(rows);
            let mut j0 = 0_usize;
            while j0 < cols {
                let j_end = (j0 + TILE).min(cols);
                for i in i0..i_end {
                    let row_off = i * cols;
                    for j in j0..j_end {
                        out[j * rows + i] = self.data[row_off + j];
                    }
                }
                j0 += TILE;
            }
            i0 += TILE;
        }
        Ok(Self {
            nrows: cols,
            ncols: rows,
            data: out,
        })
    }

    /// Computes matrix-vector product `A * x` into a pre-allocated output slice `out`.
    pub fn mat_vec_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if x.len() != self.ncols {
            return Err(KellyError::InvalidDimension {
                context: "Matrix::mat_vec_into x",
                expected: self.ncols,
                actual: x.len(),
            });
        }
        if out.len() != self.nrows {
            return Err(KellyError::InvalidDimension {
                context: "Matrix::mat_vec_into out",
                expected: self.nrows,
                actual: out.len(),
            });
        }
        validate_finite_slice(x, "Matrix::mat_vec_into")?;
        for (i, out_i) in out.iter_mut().enumerate() {
            let row = &self.data[i * self.ncols..(i + 1) * self.ncols];
            let val = dot_compensated_unrolled4(row, x);
            if !val.is_finite() {
                return Err(KellyError::NonFiniteValue {
                    context: "Matrix::mat_vec output",
                    index: i,
                    value: val,
                });
            }
            *out_i = val;
        }
        Ok(())
    }

    /// Computes matrix-vector product `A * x`.
    pub fn mat_vec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.ncols {
            return Err(KellyError::InvalidDimension {
                context: "Matrix::mat_vec",
                expected: self.ncols,
                actual: x.len(),
            });
        }
        let mut out = vec![0.0_f64; self.nrows];
        self.mat_vec_into(x, &mut out)?;
        Ok(out)
    }

    /// Computes symmetric matrix-matrix product `A * B` using cache-blocked 4x8
    /// register-tiled FMA micro-kernels (`KC = 64`).
    pub fn mat_mul(&self, other: &Self) -> Result<Self> {
        if self.ncols != other.nrows {
            return Err(KellyError::InvalidDimension {
                context: "Matrix::mat_mul",
                expected: self.ncols,
                actual: other.nrows,
            });
        }
        let m = self.nrows;
        let k_dim = self.ncols;
        let n = other.ncols;
        let mut out = vec![0.0_f64; m * n];
        if m == 0 || k_dim == 0 || n == 0 {
            return Self::new(m, n, out);
        }
        const KC: usize = 64;
        let a = self.data.as_slice();
        let b = other.data.as_slice();
        let mut k0 = 0_usize;
        while k0 < k_dim {
            let k_end = (k0 + KC).min(k_dim);
            let mut i = 0_usize;
            while i + 4 <= m {
                let mut j = 0_usize;
                while j + 8 <= n {
                    let mut c0 = [0.0_f64; 8];
                    let mut c1 = [0.0_f64; 8];
                    let mut c2 = [0.0_f64; 8];
                    let mut c3 = [0.0_f64; 8];
                    for k in k0..k_end {
                        let a0 = a[i * k_dim + k];
                        let a1 = a[(i + 1) * k_dim + k];
                        let a2 = a[(i + 2) * k_dim + k];
                        let a3 = a[(i + 3) * k_dim + k];
                        let bk = &b[k * n + j..k * n + j + 8];
                        for c in 0..8 {
                            let bv = bk[c];
                            c0[c] = fma_f64(a0, bv, c0[c]);
                            c1[c] = fma_f64(a1, bv, c1[c]);
                            c2[c] = fma_f64(a2, bv, c2[c]);
                            c3[c] = fma_f64(a3, bv, c3[c]);
                        }
                    }
                    for c in 0..8 {
                        out[i * n + j + c] += c0[c];
                        out[(i + 1) * n + j + c] += c1[c];
                        out[(i + 2) * n + j + c] += c2[c];
                        out[(i + 3) * n + j + c] += c3[c];
                    }
                    j += 8;
                }
                if j < n {
                    for k in k0..k_end {
                        let bk = &b[k * n + j..(k + 1) * n];
                        axpy_unrolled4(&mut out[i * n + j..(i + 1) * n], a[i * k_dim + k], bk);
                        axpy_unrolled4(
                            &mut out[(i + 1) * n + j..(i + 2) * n],
                            a[(i + 1) * k_dim + k],
                            bk,
                        );
                        axpy_unrolled4(
                            &mut out[(i + 2) * n + j..(i + 3) * n],
                            a[(i + 2) * k_dim + k],
                            bk,
                        );
                        axpy_unrolled4(
                            &mut out[(i + 3) * n + j..(i + 4) * n],
                            a[(i + 3) * k_dim + k],
                            bk,
                        );
                    }
                }
                i += 4;
            }
            while i < m {
                let out_row = &mut out[i * n..(i + 1) * n];
                let a_row = &a[i * k_dim..(i + 1) * k_dim];
                let mut k = k0;
                while k + 4 <= k_end {
                    let b0 = &b[k * n..(k + 1) * n];
                    let b1 = &b[(k + 1) * n..(k + 2) * n];
                    let b2 = &b[(k + 2) * n..(k + 3) * n];
                    let b3 = &b[(k + 3) * n..(k + 4) * n];
                    axpy4_rows_unrolled4(
                        out_row,
                        a_row[k],
                        b0,
                        a_row[k + 1],
                        b1,
                        a_row[k + 2],
                        b2,
                        a_row[k + 3],
                        b3,
                    );
                    k += 4;
                }
                while k < k_end {
                    let aik = a_row[k];
                    if aik != 0.0 {
                        axpy_unrolled4(out_row, aik, &b[k * n..(k + 1) * n]);
                    }
                    k += 1;
                }
                i += 1;
            }
            k0 = k_end;
        }
        Self::new(m, n, out)
    }

    /// Creates a matrix directly from pre-validated finite storage (`nrows * ncols == data.len()`).
    #[inline]
    pub(crate) fn from_vec_unchecked_finite(nrows: usize, ncols: usize, data: Vec<f64>) -> Self {
        debug_assert_eq!(nrows * ncols, data.len());
        Self { nrows, ncols, data }
    }

    /// Computes the symmetric Gram matrix `A^T * A` (`ncols x ncols`) with exact symmetry.
    pub fn gram_matrix(&self) -> Result<Self> {
        self.gram_matrix_parallel(Some(1))
    }

    /// Computes the symmetric Gram matrix `A^T * A` (`ncols x ncols`) using up to `n_threads`
    /// worker threads via `std::thread::scope`. Bit-exact with [`Self::gram_matrix`].
    pub fn gram_matrix_parallel(&self, n_threads: Option<usize>) -> Result<Self> {
        let t = self.nrows;
        let n = self.ncols;
        let mut out = vec![0.0_f64; n * n];
        if n == 0 || t == 0 {
            return Self::new(n, n, out);
        }

        let work = t.saturating_mul(n).saturating_mul(n);
        let threads = if work >= 4_000_000 {
            resolve_thread_count(n_threads, n)
        } else {
            1
        };

        let data = self.data.as_slice();
        if threads <= 1 {
            accumulate_gram_band(data, t, n, 0, n, &mut out);
        } else {
            let bands = split_upper_triangle_bands(n, threads);
            thread::scope(|s| {
                let mut rest = out.as_mut_slice();
                let mut prev_end = 0_usize;
                for &(row_start, row_end) in &bands {
                    debug_assert_eq!(row_start, prev_end);
                    let band_len = (row_end - row_start) * n;
                    let (band_out, next_rest) = rest.split_at_mut(band_len);
                    rest = next_rest;
                    prev_end = row_end;
                    s.spawn(move || {
                        accumulate_gram_band(data, t, n, row_start, row_end, band_out);
                    });
                }
            });
        }

        for i in 0..n {
            for j in (i + 1)..n {
                out[j * n + i] = out[i * n + j];
            }
        }
        Self::new(n, n, out)
    }

    /// Computes `A^T * B` (`A.ncols x B.ncols`) efficiently in cache-blocked 4x8 register tiles.
    pub fn transpose_mul(&self, other: &Self) -> Result<Self> {
        self.transpose_mul_parallel(other, Some(1))
    }

    /// Computes `A^T * B` (`A.ncols x B.ncols`) using up to `n_threads` worker threads
    /// via `std::thread::scope`. Bit-exact with [`Self::transpose_mul`].
    pub fn transpose_mul_parallel(&self, other: &Self, n_threads: Option<usize>) -> Result<Self> {
        if self.nrows != other.nrows {
            return Err(KellyError::InvalidDimension {
                context: "Matrix::transpose_mul",
                expected: self.nrows,
                actual: other.nrows,
            });
        }
        let t = self.nrows;
        let m = self.ncols;
        let n = other.ncols;
        let mut out = vec![0.0_f64; m * n];
        if t == 0 || m == 0 || n == 0 {
            return Self::new(m, n, out);
        }

        let work = t.saturating_mul(m).saturating_mul(n);
        let threads = if work >= 4_000_000 {
            resolve_thread_count(n_threads, m)
        } else {
            1
        };

        let a_data = self.data.as_slice();
        let b_data = other.data.as_slice();
        if threads <= 1 {
            accumulate_transpose_mul_band(a_data, b_data, t, m, n, 0, m, &mut out);
        } else {
            let rows_per = m.div_ceil(threads);
            thread::scope(|s| {
                let mut rest = out.as_mut_slice();
                let mut row_start = 0_usize;
                while row_start < m {
                    let row_end = (row_start + rows_per).min(m);
                    let band_len = (row_end - row_start) * n;
                    let (band_out, next_rest) = rest.split_at_mut(band_len);
                    rest = next_rest;
                    s.spawn(move || {
                        accumulate_transpose_mul_band(
                            a_data, b_data, t, m, n, row_start, row_end, band_out,
                        );
                    });
                    row_start = row_end;
                }
            });
        }
        Self::new(m, n, out)
    }

    /// Computes the quadratic form `x^T * A * x` for a square matrix `A`.
    pub fn quad_form(&self, x: &[f64]) -> Result<f64> {
        if !self.is_square() {
            return Err(KellyError::InvalidDimension {
                context: "Matrix::quad_form",
                expected: self.nrows,
                actual: self.ncols,
            });
        }
        let ax = self.mat_vec(x)?;
        dot_product(x, &ax)
    }

    /// Computes the trace `sum_i A[i, i]` of a square matrix.
    pub fn trace(&self) -> Result<f64> {
        if !self.is_square() {
            return Err(KellyError::InvalidDimension {
                context: "Matrix::trace",
                expected: self.nrows,
                actual: self.ncols,
            });
        }
        let mut acc = NeumaierSum::new();
        for i in 0..self.nrows {
            acc.add(self.data[i * self.ncols + i]);
        }
        Ok(acc.total())
    }

    /// Computes the squared Frobenius norm `sum_{i,j} A[i,j]^2`.
    pub fn frobenius_norm_sq(&self) -> f64 {
        dot_unrolled4(&self.data, &self.data)
    }

    /// Extracts the principal submatrix indexed by `indices`.
    pub fn principal_submatrix(&self, indices: &[usize]) -> Result<Self> {
        if !self.is_square() {
            return Err(KellyError::InvalidDimension {
                context: "Matrix::principal_submatrix",
                expected: self.nrows,
                actual: self.ncols,
            });
        }
        let n = self.nrows;
        for &idx in indices {
            if idx >= n {
                return Err(KellyError::InvalidDimension {
                    context: "Matrix::principal_submatrix index",
                    expected: n,
                    actual: idx,
                });
            }
        }
        let k = indices.len();
        let mut out = Vec::with_capacity(k * k);
        for &ri in indices {
            let row_off = ri * n;
            for &cj in indices {
                out.push(self.data[row_off + cj]);
            }
        }
        Ok(Self {
            nrows: k,
            ncols: k,
            data: out,
        })
    }

    /// Extracts contiguous rows `[start..end)` as a new matrix.
    pub fn slice_rows(&self, start: usize, end: usize) -> Result<Self> {
        if start >= end || end > self.nrows {
            return Err(KellyError::InvalidParameter {
                name: "row_range",
                message: format!("invalid row range [{start}..{end}) for {} rows", self.nrows),
            });
        }
        let slice = &self.data[start * self.ncols..end * self.ncols];
        Ok(Self {
            nrows: end - start,
            ncols: self.ncols,
            data: slice.to_vec(),
        })
    }
}

/// Resolves an effective worker thread count respecting `available_parallelism()`.
#[inline]
pub(crate) fn resolve_thread_count(requested: Option<usize>, work_items: usize) -> usize {
    let cap = requested.unwrap_or_else(|| {
        thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
    });
    cap.max(1).min(work_items.max(1))
}

/// Partitions rows `0..n` of an upper-triangular `n x n` matrix into `<= n_threads`
/// contiguous bands with balanced triangular work `sum_{i in band} (n - i)`.
pub(crate) fn split_upper_triangle_bands(n: usize, n_threads: usize) -> Vec<(usize, usize)> {
    let k = n_threads.max(1).min(n.max(1));
    if n == 0 {
        return Vec::new();
    }
    if k <= 1 {
        return vec![(0, n)];
    }
    let total_work = n * (n + 1) / 2;
    let mut bands = Vec::with_capacity(k);
    let mut start = 0_usize;
    let mut cum_work = 0_usize;
    for b in 1..k {
        let target = (total_work * b) / k;
        let mut end = start;
        while end < n && (end == start || cum_work < target) {
            cum_work += n - end;
            end += 1;
        }
        if end > start {
            bands.push((start, end));
            start = end;
        }
        if start >= n {
            break;
        }
    }
    if start < n {
        bands.push((start, n));
    }
    bands
}

/// Portable hardware-FMA helper: emits single-rounding `fmla` on AArch64 and
/// x86-64 with `+fma` without triggering slow software `libm::fma` on baseline targets.
#[inline(always)]
pub(crate) fn fma_f64(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
    {
        a * b + c
    }
}

/// Cache-blocked 4x8 register-tiled upper-triangle Gram accumulator `band_out += X^T * X`
/// for rows `row_start..row_end` of the symmetric `n x n` output matrix.
/// `band_out` has shape `(row_end - row_start) x n` and must be pre-zeroed by caller.
pub(crate) fn accumulate_gram_band(
    data: &[f64],
    t: usize,
    n: usize,
    row_start: usize,
    row_end: usize,
    band_out: &mut [f64],
) {
    accumulate_weighted_gram_band(data, None, t, n, row_start, row_end, band_out);
}

/// Cache-blocked GotoBLAS-ordered 4x8 register-tiled upper-triangle accumulator
/// `band_out += X^T * diag(weights) * X` for rows `row_start..row_end`.
/// When `weights` is `None`, all observation weights are implicitly `1.0`.
/// Loop order (`r0: KC=64` -> `j0: NC=64` -> `i: 4` -> `j: 8`) keeps the `B` slab (32 KB)
/// and `A` micro-panel (2 KB) resident in L1d across all `i` iterations for any `N`.
pub(crate) fn accumulate_weighted_gram_band(
    data: &[f64],
    weights: Option<&[f64]>,
    t: usize,
    n: usize,
    row_start: usize,
    row_end: usize,
    band_out: &mut [f64],
) {
    const KC: usize = 64;
    const NC: usize = 64;
    let mut r0 = 0_usize;
    while r0 < t {
        let r_end = (r0 + KC).min(t);
        let rows = &data[r0 * n..r_end * n];
        let mut j0 = row_start;
        while j0 < n {
            let j_end = (j0 + NC).min(n);
            let mut i = row_start;
            while i + 4 <= row_end && i < j_end {
                let li = i - row_start;
                let o0 = li * n;
                let o1 = (li + 1) * n;
                let o2 = (li + 2) * n;
                let o3 = (li + 3) * n;

                // Diagonal 4x4 block (only when diagonal falls inside [j0, j_end))
                if i >= j0 && i < j_end {
                    let mut c0 = [0.0_f64; 4];
                    let mut c1 = [0.0_f64; 4];
                    let mut c2 = [0.0_f64; 4];
                    let mut c3 = [0.0_f64; 4];
                    match weights {
                        Some(w) => {
                            for (kr, row) in rows.chunks_exact(n).enumerate() {
                                let wr = w[r0 + kr];
                                let x0 = row[i];
                                let x1 = row[i + 1];
                                let x2 = row[i + 2];
                                let x3 = row[i + 3];
                                let a0 = wr * x0;
                                let a1 = wr * x1;
                                let a2 = wr * x2;
                                let a3 = wr * x3;
                                c0[0] = fma_f64(a0, x0, c0[0]);
                                c0[1] = fma_f64(a0, x1, c0[1]);
                                c0[2] = fma_f64(a0, x2, c0[2]);
                                c0[3] = fma_f64(a0, x3, c0[3]);
                                c1[1] = fma_f64(a1, x1, c1[1]);
                                c1[2] = fma_f64(a1, x2, c1[2]);
                                c1[3] = fma_f64(a1, x3, c1[3]);
                                c2[2] = fma_f64(a2, x2, c2[2]);
                                c2[3] = fma_f64(a2, x3, c2[3]);
                                c3[3] = fma_f64(a3, x3, c3[3]);
                            }
                        }
                        None => {
                            for row in rows.chunks_exact(n) {
                                let x0 = row[i];
                                let x1 = row[i + 1];
                                let x2 = row[i + 2];
                                let x3 = row[i + 3];
                                c0[0] = fma_f64(x0, x0, c0[0]);
                                c0[1] = fma_f64(x0, x1, c0[1]);
                                c0[2] = fma_f64(x0, x2, c0[2]);
                                c0[3] = fma_f64(x0, x3, c0[3]);
                                c1[1] = fma_f64(x1, x1, c1[1]);
                                c1[2] = fma_f64(x1, x2, c1[2]);
                                c1[3] = fma_f64(x1, x3, c1[3]);
                                c2[2] = fma_f64(x2, x2, c2[2]);
                                c2[3] = fma_f64(x2, x3, c2[3]);
                                c3[3] = fma_f64(x3, x3, c3[3]);
                            }
                        }
                    }
                    band_out[o0 + i] += c0[0];
                    band_out[o0 + i + 1] += c0[1];
                    band_out[o0 + i + 2] += c0[2];
                    band_out[o0 + i + 3] += c0[3];
                    band_out[o1 + i + 1] += c1[1];
                    band_out[o1 + i + 2] += c1[2];
                    band_out[o1 + i + 3] += c1[3];
                    band_out[o2 + i + 2] += c2[2];
                    band_out[o2 + i + 3] += c2[3];
                    band_out[o3 + i + 3] += c3[3];
                }

                // Strictly upper-triangular 4x8 panels inside [max(j0, i + 4), j_end)
                let mut j = j0.max(i + 4);
                while j + 8 <= j_end {
                    let mut c0 = [0.0_f64; 8];
                    let mut c1 = [0.0_f64; 8];
                    let mut c2 = [0.0_f64; 8];
                    let mut c3 = [0.0_f64; 8];
                    match weights {
                        Some(w) => {
                            for (kr, row) in rows.chunks_exact(n).enumerate() {
                                let wr = w[r0 + kr];
                                let a0 = wr * row[i];
                                let a1 = wr * row[i + 1];
                                let a2 = wr * row[i + 2];
                                let a3 = wr * row[i + 3];
                                let bj = &row[j..j + 8];
                                for c in 0..8 {
                                    let bv = bj[c];
                                    c0[c] = fma_f64(a0, bv, c0[c]);
                                    c1[c] = fma_f64(a1, bv, c1[c]);
                                    c2[c] = fma_f64(a2, bv, c2[c]);
                                    c3[c] = fma_f64(a3, bv, c3[c]);
                                }
                            }
                        }
                        None => {
                            for row in rows.chunks_exact(n) {
                                let a0 = row[i];
                                let a1 = row[i + 1];
                                let a2 = row[i + 2];
                                let a3 = row[i + 3];
                                let bj = &row[j..j + 8];
                                for c in 0..8 {
                                    let bv = bj[c];
                                    c0[c] = fma_f64(a0, bv, c0[c]);
                                    c1[c] = fma_f64(a1, bv, c1[c]);
                                    c2[c] = fma_f64(a2, bv, c2[c]);
                                    c3[c] = fma_f64(a3, bv, c3[c]);
                                }
                            }
                        }
                    }
                    for c in 0..8 {
                        band_out[o0 + j + c] += c0[c];
                        band_out[o1 + j + c] += c1[c];
                        band_out[o2 + j + c] += c2[c];
                        band_out[o3 + j + c] += c3[c];
                    }
                    j += 8;
                }
                if j < j_end {
                    let tail_len = j_end - j;
                    let mut c0 = [0.0_f64; 8];
                    let mut c1 = [0.0_f64; 8];
                    let mut c2 = [0.0_f64; 8];
                    let mut c3 = [0.0_f64; 8];
                    for (kr, row) in rows.chunks_exact(n).enumerate() {
                        let wr = weights.map_or(1.0, |w| w[r0 + kr]);
                        let a0 = wr * row[i];
                        let a1 = wr * row[i + 1];
                        let a2 = wr * row[i + 2];
                        let a3 = wr * row[i + 3];
                        let bj = &row[j..j_end];
                        for (c, &bv) in bj.iter().enumerate() {
                            c0[c] = fma_f64(a0, bv, c0[c]);
                            c1[c] = fma_f64(a1, bv, c1[c]);
                            c2[c] = fma_f64(a2, bv, c2[c]);
                            c3[c] = fma_f64(a3, bv, c3[c]);
                        }
                    }
                    for c in 0..tail_len {
                        band_out[o0 + j + c] += c0[c];
                        band_out[o1 + j + c] += c1[c];
                        band_out[o2 + j + c] += c2[c];
                        band_out[o3 + j + c] += c3[c];
                    }
                }
                i += 4;
            }
            // Remaining 0..3 rows inside [j0, j_end)
            while i < row_end {
                let col_start = j0.max(i);
                if col_start < j_end {
                    let local_i = i - row_start;
                    let out_row = &mut band_out[local_i * n + col_start..local_i * n + j_end];
                    for (kr, row) in rows.chunks_exact(n).enumerate() {
                        let wr = weights.map_or(1.0, |w| w[r0 + kr]);
                        let xi = wr * row[i];
                        if xi != 0.0 {
                            axpy_unrolled4(out_row, xi, &row[col_start..j_end]);
                        }
                    }
                }
                i += 1;
            }
            j0 = j_end;
        }
        r0 = r_end;
    }
}

/// Cache-blocked 4x8 register-tiled accumulator `band_out += A^T * B` for rows
/// `row_start..row_end` of the `m x n` output matrix (`A` is `t x m`, `B` is `t x n`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_transpose_mul_band(
    a_data: &[f64],
    b_data: &[f64],
    t: usize,
    m: usize,
    n: usize,
    row_start: usize,
    row_end: usize,
    band_out: &mut [f64],
) {
    const KC: usize = 256;
    let mut r0 = 0_usize;
    while r0 < t {
        let r_end = (r0 + KC).min(t);
        let mut i = row_start;
        while i + 4 <= row_end {
            let li = i - row_start;
            let o0 = li * n;
            let o1 = (li + 1) * n;
            let o2 = (li + 2) * n;
            let o3 = (li + 3) * n;

            let mut j = 0_usize;
            while j + 8 <= n {
                let mut c0 = [0.0_f64; 8];
                let mut c1 = [0.0_f64; 8];
                let mut c2 = [0.0_f64; 8];
                let mut c3 = [0.0_f64; 8];
                for r in r0..r_end {
                    let a_base = r * m + i;
                    let a0 = a_data[a_base];
                    let a1 = a_data[a_base + 1];
                    let a2 = a_data[a_base + 2];
                    let a3 = a_data[a_base + 3];
                    let b_base = r * n + j;
                    let bj = &b_data[b_base..b_base + 8];
                    for c in 0..8 {
                        let bv = bj[c];
                        c0[c] = fma_f64(a0, bv, c0[c]);
                        c1[c] = fma_f64(a1, bv, c1[c]);
                        c2[c] = fma_f64(a2, bv, c2[c]);
                        c3[c] = fma_f64(a3, bv, c3[c]);
                    }
                }
                for c in 0..8 {
                    band_out[o0 + j + c] += c0[c];
                    band_out[o1 + j + c] += c1[c];
                    band_out[o2 + j + c] += c2[c];
                    band_out[o3 + j + c] += c3[c];
                }
                j += 8;
            }
            if j < n {
                let tail_len = n - j;
                let mut c0 = [0.0_f64; 8];
                let mut c1 = [0.0_f64; 8];
                let mut c2 = [0.0_f64; 8];
                let mut c3 = [0.0_f64; 8];
                for r in r0..r_end {
                    let a_base = r * m + i;
                    let a0 = a_data[a_base];
                    let a1 = a_data[a_base + 1];
                    let a2 = a_data[a_base + 2];
                    let a3 = a_data[a_base + 3];
                    let bj = &b_data[r * n + j..r * n + n];
                    for (c, &bv) in bj.iter().enumerate() {
                        c0[c] = fma_f64(a0, bv, c0[c]);
                        c1[c] = fma_f64(a1, bv, c1[c]);
                        c2[c] = fma_f64(a2, bv, c2[c]);
                        c3[c] = fma_f64(a3, bv, c3[c]);
                    }
                }
                for c in 0..tail_len {
                    band_out[o0 + j + c] += c0[c];
                    band_out[o1 + j + c] += c1[c];
                    band_out[o2 + j + c] += c2[c];
                    band_out[o3 + j + c] += c3[c];
                }
            }
            i += 4;
        }
        while i < row_end {
            let local_i = i - row_start;
            let out_row = &mut band_out[local_i * n..(local_i + 1) * n];
            let mut r = r0;
            while r + 4 <= r_end {
                let b0 = &b_data[r * n..(r + 1) * n];
                let b1 = &b_data[(r + 1) * n..(r + 2) * n];
                let b2 = &b_data[(r + 2) * n..(r + 3) * n];
                let b3 = &b_data[(r + 3) * n..(r + 4) * n];
                axpy4_rows_unrolled4(
                    out_row,
                    a_data[r * m + i],
                    b0,
                    a_data[(r + 1) * m + i],
                    b1,
                    a_data[(r + 2) * m + i],
                    b2,
                    a_data[(r + 3) * m + i],
                    b3,
                );
                r += 4;
            }
            while r < r_end {
                let ai = a_data[r * m + i];
                if ai != 0.0 {
                    axpy_unrolled4(out_row, ai, &b_data[r * n..(r + 1) * n]);
                }
                r += 1;
            }
            i += 1;
        }
        r0 = r_end;
    }
}

/// Cache-blocked GotoBLAS-ordered 4x8 register-tiled upper-triangle accumulator
/// `band_out += (A^T * B)[i, j]` for `i in row_start..row_end` and `j in i..n`
/// (`A` and `B` are `t x n`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_transpose_mul_upper_band(
    a_data: &[f64],
    b_data: &[f64],
    t: usize,
    n: usize,
    row_start: usize,
    row_end: usize,
    band_out: &mut [f64],
) {
    const KC: usize = 64;
    const NC: usize = 64;
    let mut r0 = 0_usize;
    while r0 < t {
        let r_end = (r0 + KC).min(t);
        let a_rows = &a_data[r0 * n..r_end * n];
        let b_rows = &b_data[r0 * n..r_end * n];
        let mut j0 = row_start;
        while j0 < n {
            let j_end = (j0 + NC).min(n);
            let mut i = row_start;
            while i + 4 <= row_end && i < j_end {
                let li = i - row_start;
                let o0 = li * n;
                let o1 = (li + 1) * n;
                let o2 = (li + 2) * n;
                let o3 = (li + 3) * n;

                // Diagonal 4x4 block (only when diagonal falls inside [j0, j_end))
                if i >= j0 && i < j_end {
                    let mut c0 = [0.0_f64; 4];
                    let mut c1 = [0.0_f64; 4];
                    let mut c2 = [0.0_f64; 4];
                    let mut c3 = [0.0_f64; 4];
                    for (ar, br) in a_rows.chunks_exact(n).zip(b_rows.chunks_exact(n)) {
                        let a0 = ar[i];
                        let a1 = ar[i + 1];
                        let a2 = ar[i + 2];
                        let a3 = ar[i + 3];
                        let b0 = br[i];
                        let b1 = br[i + 1];
                        let b2 = br[i + 2];
                        let b3 = br[i + 3];
                        c0[0] = fma_f64(a0, b0, c0[0]);
                        c0[1] = fma_f64(a0, b1, c0[1]);
                        c0[2] = fma_f64(a0, b2, c0[2]);
                        c0[3] = fma_f64(a0, b3, c0[3]);
                        c1[1] = fma_f64(a1, b1, c1[1]);
                        c1[2] = fma_f64(a1, b2, c1[2]);
                        c1[3] = fma_f64(a1, b3, c1[3]);
                        c2[2] = fma_f64(a2, b2, c2[2]);
                        c2[3] = fma_f64(a2, b3, c2[3]);
                        c3[3] = fma_f64(a3, b3, c3[3]);
                    }
                    band_out[o0 + i] += c0[0];
                    band_out[o0 + i + 1] += c0[1];
                    band_out[o0 + i + 2] += c0[2];
                    band_out[o0 + i + 3] += c0[3];
                    band_out[o1 + i + 1] += c1[1];
                    band_out[o1 + i + 2] += c1[2];
                    band_out[o1 + i + 3] += c1[3];
                    band_out[o2 + i + 2] += c2[2];
                    band_out[o2 + i + 3] += c2[3];
                    band_out[o3 + i + 3] += c3[3];
                }

                // Strictly upper-triangular 4x8 panels inside [max(j0, i + 4), j_end)
                let mut j = j0.max(i + 4);
                while j + 8 <= j_end {
                    let mut c0 = [0.0_f64; 8];
                    let mut c1 = [0.0_f64; 8];
                    let mut c2 = [0.0_f64; 8];
                    let mut c3 = [0.0_f64; 8];
                    for (ar, br) in a_rows.chunks_exact(n).zip(b_rows.chunks_exact(n)) {
                        let a0 = ar[i];
                        let a1 = ar[i + 1];
                        let a2 = ar[i + 2];
                        let a3 = ar[i + 3];
                        let bj = &br[j..j + 8];
                        for c in 0..8 {
                            let bv = bj[c];
                            c0[c] = fma_f64(a0, bv, c0[c]);
                            c1[c] = fma_f64(a1, bv, c1[c]);
                            c2[c] = fma_f64(a2, bv, c2[c]);
                            c3[c] = fma_f64(a3, bv, c3[c]);
                        }
                    }
                    for c in 0..8 {
                        band_out[o0 + j + c] += c0[c];
                        band_out[o1 + j + c] += c1[c];
                        band_out[o2 + j + c] += c2[c];
                        band_out[o3 + j + c] += c3[c];
                    }
                    j += 8;
                }
                if j < j_end {
                    let tail_len = j_end - j;
                    let mut c0 = [0.0_f64; 8];
                    let mut c1 = [0.0_f64; 8];
                    let mut c2 = [0.0_f64; 8];
                    let mut c3 = [0.0_f64; 8];
                    for (ar, br) in a_rows.chunks_exact(n).zip(b_rows.chunks_exact(n)) {
                        let a0 = ar[i];
                        let a1 = ar[i + 1];
                        let a2 = ar[i + 2];
                        let a3 = ar[i + 3];
                        let bj = &br[j..j_end];
                        for (c, &bv) in bj.iter().enumerate() {
                            c0[c] = fma_f64(a0, bv, c0[c]);
                            c1[c] = fma_f64(a1, bv, c1[c]);
                            c2[c] = fma_f64(a2, bv, c2[c]);
                            c3[c] = fma_f64(a3, bv, c3[c]);
                        }
                    }
                    for c in 0..tail_len {
                        band_out[o0 + j + c] += c0[c];
                        band_out[o1 + j + c] += c1[c];
                        band_out[o2 + j + c] += c2[c];
                        band_out[o3 + j + c] += c3[c];
                    }
                }
                i += 4;
            }
            while i < row_end {
                let col_start = j0.max(i);
                if col_start < j_end {
                    let local_i = i - row_start;
                    let out_row = &mut band_out[local_i * n + col_start..local_i * n + j_end];
                    for (ar, br) in a_rows.chunks_exact(n).zip(b_rows.chunks_exact(n)) {
                        let ai = ar[i];
                        if ai != 0.0 {
                            axpy_unrolled4(out_row, ai, &br[col_start..j_end]);
                        }
                    }
                }
                i += 1;
            }
            j0 = j_end;
        }
        r0 = r_end;
    }
}

/// Fast 4x-unrolled inner product `sum_i a[i] * b[i]` with four independent
/// FMA-friendly accumulator lanes for NEON / AVX2 auto-vectorization and pairwise error reduction.
#[inline(always)]
pub(crate) fn dot_unrolled4(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc0 = 0.0_f64;
    let mut acc1 = 0.0_f64;
    let mut acc2 = 0.0_f64;
    let mut acc3 = 0.0_f64;
    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        acc0 = fma_f64(ac[0], bc[0], acc0);
        acc1 = fma_f64(ac[1], bc[1], acc1);
        acc2 = fma_f64(ac[2], bc[2], acc2);
        acc3 = fma_f64(ac[3], bc[3], acc3);
    }
    let mut rem = 0.0_f64;
    for (&av, &bv) in a_rem.iter().zip(b_rem.iter()) {
        rem = fma_f64(av, bv, rem);
    }
    ((acc0 + acc1) + (acc2 + acc3)) + rem
}

/// Fast 4x-unrolled squared Euclidean distance `sum_i (a[i] - b[i])^2`.
#[inline(always)]
pub(crate) fn sq_dist_unrolled4(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc0 = 0.0_f64;
    let mut acc1 = 0.0_f64;
    let mut acc2 = 0.0_f64;
    let mut acc3 = 0.0_f64;
    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        let d0 = ac[0] - bc[0];
        let d1 = ac[1] - bc[1];
        let d2 = ac[2] - bc[2];
        let d3 = ac[3] - bc[3];
        acc0 = fma_f64(d0, d0, acc0);
        acc1 = fma_f64(d1, d1, acc1);
        acc2 = fma_f64(d2, d2, acc2);
        acc3 = fma_f64(d3, d3, acc3);
    }
    let mut rem = 0.0_f64;
    for (&av, &bv) in a_rem.iter().zip(b_rem.iter()) {
        let d = av - bv;
        rem = fma_f64(d, d, rem);
    }
    ((acc0 + acc1) + (acc2 + acc3)) + rem
}

/// Fast 4x-unrolled AXPY `y[j] += alpha * x[j]` with zero bounds checks inside the vector loop.
#[inline(always)]
pub(crate) fn axpy_unrolled4(y: &mut [f64], alpha: f64, x: &[f64]) {
    debug_assert_eq!(y.len(), x.len());
    let (y_chunks, y_rem) = y.as_chunks_mut::<4>();
    let (x_chunks, x_rem) = x.as_chunks::<4>();
    for (yc, xc) in y_chunks.iter_mut().zip(x_chunks.iter()) {
        yc[0] = fma_f64(alpha, xc[0], yc[0]);
        yc[1] = fma_f64(alpha, xc[1], yc[1]);
        yc[2] = fma_f64(alpha, xc[2], yc[2]);
        yc[3] = fma_f64(alpha, xc[3], yc[3]);
    }
    for (yv, &xv) in y_rem.iter_mut().zip(x_rem.iter()) {
        *yv = fma_f64(alpha, xv, *yv);
    }
}

/// Fast 4-row x 4-column unrolled multi-AXPY `y[j] += (a0*x0[j] + a1*x1[j]) + (a2*x2[j] + a3*x3[j])`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn axpy4_rows_unrolled4(
    y: &mut [f64],
    a0: f64,
    x0: &[f64],
    a1: f64,
    x1: &[f64],
    a2: f64,
    x2: &[f64],
    a3: f64,
    x3: &[f64],
) {
    debug_assert_eq!(y.len(), x0.len());
    debug_assert_eq!(y.len(), x1.len());
    debug_assert_eq!(y.len(), x2.len());
    debug_assert_eq!(y.len(), x3.len());
    let (yc, yr) = y.as_chunks_mut::<4>();
    let (c0, r0) = x0.as_chunks::<4>();
    let (c1, r1) = x1.as_chunks::<4>();
    let (c2, r2) = x2.as_chunks::<4>();
    let (c3, r3) = x3.as_chunks::<4>();
    for (((yv, v0), v1), (v2, v3)) in yc
        .iter_mut()
        .zip(c0.iter())
        .zip(c1.iter())
        .zip(c2.iter().zip(c3.iter()))
    {
        yv[0] = fma_f64(
            a3,
            v3[0],
            fma_f64(a2, v2[0], fma_f64(a1, v1[0], fma_f64(a0, v0[0], yv[0]))),
        );
        yv[1] = fma_f64(
            a3,
            v3[1],
            fma_f64(a2, v2[1], fma_f64(a1, v1[1], fma_f64(a0, v0[1], yv[1]))),
        );
        yv[2] = fma_f64(
            a3,
            v3[2],
            fma_f64(a2, v2[2], fma_f64(a1, v1[2], fma_f64(a0, v0[2], yv[2]))),
        );
        yv[3] = fma_f64(
            a3,
            v3[3],
            fma_f64(a2, v2[3], fma_f64(a1, v1[3], fma_f64(a0, v0[3], yv[3]))),
        );
    }
    for j in 0..yr.len() {
        yr[j] = fma_f64(
            a3,
            r3[j],
            fma_f64(a2, r2[j], fma_f64(a1, r1[j], fma_f64(a0, r0[j], yr[j]))),
        );
    }
}

/// Allocation-free row-major matrix-vector product `out = A * x` on pre-validated finite slices.
#[inline]
pub(crate) fn mat_vec_raw(a: &[f64], nrows: usize, ncols: usize, x: &[f64], out: &mut [f64]) {
    debug_assert_eq!(a.len(), nrows * ncols);
    debug_assert_eq!(x.len(), ncols);
    debug_assert_eq!(out.len(), nrows);
    for (i, out_i) in out.iter_mut().enumerate() {
        let row = &a[i * ncols..(i + 1) * ncols];
        *out_i = dot_unrolled4(row, x);
    }
}

/// Allocation-free symmetric quadratic form `x^T * A * x` touching only the upper triangle.
#[inline]
pub(crate) fn sym_quad_form_raw(a: &[f64], n: usize, x: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), n * n);
    debug_assert_eq!(x.len(), n);
    let mut diag_acc = 0.0_f64;
    let mut off_acc = 0.0_f64;
    for i in 0..n {
        let xi = x[i];
        let row_off = i * n;
        diag_acc += xi * xi * a[row_off + i];
        if i + 1 < n {
            off_acc += xi * dot_unrolled4(&a[row_off + i + 1..row_off + n], &x[i + 1..n]);
        }
    }
    diag_acc + 2.0 * off_acc
}

/// 4-lane unrolled Neumaier-compensated inner product preserving exact cancellation
/// accuracy across extreme magnitudes while breaking serial FP dependency chains.
#[inline]
pub(crate) fn dot_compensated_unrolled4(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut n0 = NeumaierSum::new();
    let mut n1 = NeumaierSum::new();
    let mut n2 = NeumaierSum::new();
    let mut n3 = NeumaierSum::new();
    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        n0.add(ac[0] * bc[0]);
        n1.add(ac[1] * bc[1]);
        n2.add(ac[2] * bc[2]);
        n3.add(ac[3] * bc[3]);
    }
    let mut total = NeumaierSum::new();
    total.add(n0.sum);
    total.add(n1.sum);
    total.add(n2.sum);
    total.add(n3.sum);
    total.add(n0.compensation);
    total.add(n1.compensation);
    total.add(n2.compensation);
    total.add(n3.compensation);
    for (&av, &bv) in a_rem.iter().zip(b_rem.iter()) {
        total.add(av * bv);
    }
    total.total()
}

/// Validates that every element in `values` is finite.
pub(crate) fn validate_finite_slice(values: &[f64], context: &'static str) -> Result<()> {
    let (chunks, rem) = values.as_chunks::<4>();
    let mut base = 0_usize;
    for c in chunks {
        if !(c[0].is_finite() && c[1].is_finite() && c[2].is_finite() && c[3].is_finite()) {
            for (k, &v) in c.iter().enumerate() {
                if !v.is_finite() {
                    return Err(KellyError::NonFiniteValue {
                        context,
                        index: base + k,
                        value: v,
                    });
                }
            }
        }
        base += 4;
    }
    for (k, &v) in rem.iter().enumerate() {
        if !v.is_finite() {
            return Err(KellyError::NonFiniteValue {
                context,
                index: base + k,
                value: v,
            });
        }
    }
    Ok(())
}

/// Computes the compensated Euclidean inner product `sum_i a[i] * b[i]`.
pub fn dot_product(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(KellyError::InvalidDimension {
            context: "linalg::dot_product",
            expected: a.len(),
            actual: b.len(),
        });
    }
    validate_finite_slice(a, "linalg::dot_product lhs")?;
    validate_finite_slice(b, "linalg::dot_product rhs")?;
    Ok(dot_compensated_unrolled4(a, b))
}

/// Classic Kahan compensated summation accumulator.
#[derive(Debug, Clone, Copy, Default)]
pub struct KahanSum {
    sum: f64,
    compensation: f64,
}

impl KahanSum {
    /// Creates a zero-initialized Kahan accumulator.
    #[inline]
    pub const fn new() -> Self {
        Self {
            sum: 0.0,
            compensation: 0.0,
        }
    }

    /// Adds `value` to the running compensated sum.
    #[inline]
    pub fn add(&mut self, value: f64) {
        let y = value - self.compensation;
        let t = self.sum + y;
        self.compensation = (t - self.sum) - y;
        self.sum = t;
    }

    /// Returns the accumulated total.
    #[inline]
    pub const fn total(&self) -> f64 {
        self.sum
    }
}

/// Neumaier (1974) improved Kahan-Babuška compensated summation accumulator.
///
/// Preserves precision even when incoming summands exceed the magnitude of the
/// running sum.
#[derive(Debug, Clone, Copy, Default)]
pub struct NeumaierSum {
    sum: f64,
    compensation: f64,
}

impl NeumaierSum {
    /// Creates a zero-initialized Neumaier accumulator.
    #[inline]
    pub const fn new() -> Self {
        Self {
            sum: 0.0,
            compensation: 0.0,
        }
    }

    /// Adds `value` to the running compensated sum.
    #[inline]
    pub fn add(&mut self, value: f64) {
        let t = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.compensation += (self.sum - t) + value;
        } else {
            self.compensation += (value - t) + self.sum;
        }
        self.sum = t;
    }

    /// Returns the compensated total `sum + compensation`.
    #[inline]
    pub fn total(&self) -> f64 {
        self.sum + self.compensation
    }
}

/// Online single-pass Welford (1962) mean and variance state for scalar streams.
#[derive(Debug, Clone, Copy, Default)]
pub struct WelfordState {
    count: usize,
    mean: f64,
    m2: f64,
}

impl WelfordState {
    /// Creates an empty Welford accumulator.
    #[inline]
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
        }
    }

    /// Updates the running mean and sum of squared deviations with observation `x`.
    pub fn update(&mut self, x: f64) -> Result<()> {
        if !x.is_finite() {
            return Err(KellyError::NonFiniteValue {
                context: "WelfordState::update",
                index: self.count,
                value: x,
            });
        }
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
        Ok(())
    }

    /// Returns the number of observations processed.
    #[inline]
    pub const fn count(&self) -> usize {
        self.count
    }

    /// Returns the sample mean (or error if empty).
    pub fn mean(&self) -> Result<f64> {
        if self.count == 0 {
            return Err(KellyError::EmptyInput {
                context: "WelfordState::mean",
            });
        }
        Ok(self.mean)
    }

    /// Returns the sample variance with degrees-of-freedom adjustment `ddof` (`0` or `1`).
    pub fn variance(&self, ddof: usize) -> Result<f64> {
        if self.count <= ddof {
            return Err(KellyError::InsufficientObservations {
                context: "WelfordState::variance",
                required: ddof + 1,
                actual: self.count,
            });
        }
        Ok(self.m2 / ((self.count - ddof) as f64))
    }
}

/// Computes `ln(sum_i exp(values[i]))` in a numerically overflow- and underflow-safe way.
pub fn log_sum_exp(values: &[f64]) -> Result<f64> {
    if values.is_empty() {
        return Err(KellyError::EmptyInput {
            context: "linalg::log_sum_exp",
        });
    }
    validate_finite_slice(values, "linalg::log_sum_exp")?;
    let mut max_v = f64::NEG_INFINITY;
    for &v in values {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = NeumaierSum::new();
    for &v in values {
        sum.add((v - max_v).exp());
    }
    Ok(max_v + sum.total().ln())
}

/// Allocation-free cache-blocked Cholesky factorization `A = L * L^T` writing
/// lower-triangular `L` into pre-allocated `l` (`len == n * n`, zeroed on strict upper triangle).
/// Uses 4-row unrolled panel factorization and cache-blocked right-looking rank-`NB`
/// updates (`NB = 32`) with 4x8 FMA accumulators for high L1/L2 reuse.
pub(crate) fn cholesky_factor_into(a: &[f64], l: &mut [f64], n: usize) -> Result<()> {
    debug_assert_eq!(a.len(), n * n);
    debug_assert_eq!(l.len(), n * n);
    const NB: usize = 32;

    // Copy lower triangle of symmetrized A into L and zero strict upper triangle
    for i in 0..n {
        let row_i = i * n;
        for j in 0..i {
            l[row_i + j] = 0.5 * (a[row_i + j] + a[j * n + i]);
        }
        l[row_i + i] = a[row_i + i];
        l[row_i + i + 1..row_i + n].fill(0.0);
    }

    let mut b0 = 0_usize;
    while b0 < n {
        let b_end = (b0 + NB).min(n);

        // 1. Factor diagonal panel [b0..b_end, b0..b_end] and solve column panel below
        for j in b0..b_end {
            let row_j = j * n;
            let lj_panel = &l[row_j + b0..row_j + j];
            let diag = l[row_j + j] - dot_unrolled4(lj_panel, lj_panel);
            if !diag.is_finite() || diag <= 0.0 {
                return Err(KellyError::NotPositiveDefinite {
                    context: "Cholesky::factor",
                    pivot_index: j,
                    pivot_value: diag,
                });
            }
            let ljj = diag.sqrt();
            l[row_j + j] = ljj;
            let inv_ljj = 1.0 / ljj;

            let mut i = j + 1;
            while i + 4 <= n {
                let r0 = i * n;
                let r1 = (i + 1) * n;
                let r2 = (i + 2) * n;
                let r3 = (i + 3) * n;
                let mut s0 = 0.0_f64;
                let mut s1 = 0.0_f64;
                let mut s2 = 0.0_f64;
                let mut s3 = 0.0_f64;
                for k in b0..j {
                    let ljk = l[row_j + k];
                    s0 = fma_f64(l[r0 + k], ljk, s0);
                    s1 = fma_f64(l[r1 + k], ljk, s1);
                    s2 = fma_f64(l[r2 + k], ljk, s2);
                    s3 = fma_f64(l[r3 + k], ljk, s3);
                }
                l[r0 + j] = (l[r0 + j] - s0) * inv_ljj;
                l[r1 + j] = (l[r1 + j] - s1) * inv_ljj;
                l[r2 + j] = (l[r2 + j] - s2) * inv_ljj;
                l[r3 + j] = (l[r3 + j] - s3) * inv_ljj;
                i += 4;
            }
            while i < n {
                let row_i = i * n;
                let dot = dot_unrolled4(&l[row_i + b0..row_i + j], &l[row_j + b0..row_j + j]);
                l[row_i + j] = (l[row_i + j] - dot) * inv_ljj;
                i += 1;
            }
        }

        // 2. Trailing symmetric rank-NB update on lower triangle of [b_end..n, b_end..n]:
        //    L[i, j] -= sum_{k in b0..b_end} L[i, k] * L[j, k]  (for i >= j >= b_end)
        let k_len = b_end - b0;
        let mut i = b_end;
        while i + 4 <= n {
            let r0 = i * n;
            let r1 = (i + 1) * n;
            let r2 = (i + 2) * n;
            let r3 = (i + 3) * n;
            let mut j = b_end;
            while j + 4 <= i {
                let mut s0 = [0.0_f64; 4];
                let mut s1 = [0.0_f64; 4];
                let mut s2 = [0.0_f64; 4];
                let mut s3 = [0.0_f64; 4];
                let jr0 = j * n + b0;
                let jr1 = (j + 1) * n + b0;
                let jr2 = (j + 2) * n + b0;
                let jr3 = (j + 3) * n + b0;
                for k in 0..k_len {
                    let a0 = l[r0 + b0 + k];
                    let a1 = l[r1 + b0 + k];
                    let a2 = l[r2 + b0 + k];
                    let a3 = l[r3 + b0 + k];
                    let b_v0 = l[jr0 + k];
                    let b_v1 = l[jr1 + k];
                    let b_v2 = l[jr2 + k];
                    let b_v3 = l[jr3 + k];
                    s0[0] = fma_f64(a0, b_v0, s0[0]);
                    s0[1] = fma_f64(a0, b_v1, s0[1]);
                    s0[2] = fma_f64(a0, b_v2, s0[2]);
                    s0[3] = fma_f64(a0, b_v3, s0[3]);
                    s1[0] = fma_f64(a1, b_v0, s1[0]);
                    s1[1] = fma_f64(a1, b_v1, s1[1]);
                    s1[2] = fma_f64(a1, b_v2, s1[2]);
                    s1[3] = fma_f64(a1, b_v3, s1[3]);
                    s2[0] = fma_f64(a2, b_v0, s2[0]);
                    s2[1] = fma_f64(a2, b_v1, s2[1]);
                    s2[2] = fma_f64(a2, b_v2, s2[2]);
                    s2[3] = fma_f64(a2, b_v3, s2[3]);
                    s3[0] = fma_f64(a3, b_v0, s3[0]);
                    s3[1] = fma_f64(a3, b_v1, s3[1]);
                    s3[2] = fma_f64(a3, b_v2, s3[2]);
                    s3[3] = fma_f64(a3, b_v3, s3[3]);
                }
                for c in 0..4 {
                    l[r0 + j + c] -= s0[c];
                    l[r1 + j + c] -= s1[c];
                    l[r2 + j + c] -= s2[c];
                    l[r3 + j + c] -= s3[c];
                }
                j += 4;
            }
            // Diagonal / tail columns of this 4-row strip
            for jj in j..i + 4 {
                let rj = jj * n + b0;
                let max_row = 4_usize;
                for off in 0..max_row {
                    if i + off >= jj {
                        let ri = (i + off) * n + b0;
                        l[(i + off) * n + jj] -=
                            dot_unrolled4(&l[ri..ri + k_len], &l[rj..rj + k_len]);
                    }
                }
            }
            i += 4;
        }
        while i < n {
            let ri = i * n + b0;
            for j in b_end..=i {
                let rj = j * n + b0;
                l[i * n + j] -= dot_unrolled4(&l[ri..ri + k_len], &l[rj..rj + k_len]);
            }
            i += 1;
        }

        b0 = b_end;
    }
    Ok(())
}

/// Allocation-free Cholesky triangular solve `(L * L^T) * x = rhs` using row-contiguous
/// 4x-unrolled inner product (forward) and row-contiguous 4x-unrolled AXPY (backward).
pub(crate) fn cholesky_solve_into(
    l: &[f64],
    n: usize,
    rhs: &[f64],
    y_scratch: &mut [f64],
    x_out: &mut [f64],
) -> Result<()> {
    debug_assert_eq!(l.len(), n * n);
    debug_assert_eq!(rhs.len(), n);
    debug_assert_eq!(y_scratch.len(), n);
    debug_assert_eq!(x_out.len(), n);

    for i in 0..n {
        let row_i = i * n;
        let sum = dot_unrolled4(&l[row_i..row_i + i], &y_scratch[..i]);
        let y_val = (rhs[i] - sum) / l[row_i + i];
        if !y_val.is_finite() {
            return Err(KellyError::NonFiniteValue {
                context: "Cholesky::solve_vec forward",
                index: i,
                value: y_val,
            });
        }
        y_scratch[i] = y_val;
    }

    x_out.copy_from_slice(y_scratch);
    for k in (0..n).rev() {
        let row_k = k * n;
        let val = x_out[k] / l[row_k + k];
        if !val.is_finite() {
            return Err(KellyError::NonFiniteValue {
                context: "Cholesky::solve_vec output",
                index: k,
                value: val,
            });
        }
        x_out[k] = val;
        axpy_unrolled4(&mut x_out[..k], -val, &l[row_k..row_k + k]);
    }
    Ok(())
}

/// Lower-triangular Cholesky factorization `A = L * L^T` for symmetric positive-definite matrices.
#[derive(Debug, Clone)]
pub struct Cholesky {
    lower: Matrix,
}

impl Cholesky {
    /// Computes the Cholesky factor `L` of symmetric positive-definite matrix `matrix`.
    pub fn factor(matrix: &Matrix) -> Result<Self> {
        if !matrix.is_square() {
            return Err(KellyError::InvalidDimension {
                context: "Cholesky::factor",
                expected: matrix.nrows(),
                actual: matrix.ncols(),
            });
        }
        let n = matrix.nrows();
        if n == 0 {
            return Err(KellyError::EmptyInput {
                context: "Cholesky::factor",
            });
        }
        let a = matrix.as_slice();
        let mut max_abs = 0.0_f64;
        for &v in a {
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
        }
        let sym_tol = 1e-8 * (1.0 + max_abs);
        matrix.validate_symmetric(sym_tol)?;

        let mut l = vec![0.0_f64; n * n];
        cholesky_factor_into(a, &mut l, n)?;
        Ok(Self {
            lower: Matrix::new(n, n, l)?,
        })
    }

    /// Returns a reference to the lower-triangular factor `L`.
    #[inline]
    pub fn lower(&self) -> &Matrix {
        &self.lower
    }

    /// Solves `A * x = b` via forward and backward triangular substitution.
    pub fn solve_vec(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        let n = self.lower.nrows();
        if rhs.len() != n {
            return Err(KellyError::InvalidDimension {
                context: "Cholesky::solve_vec",
                expected: n,
                actual: rhs.len(),
            });
        }
        validate_finite_slice(rhs, "Cholesky::solve_vec")?;
        let mut y = vec![0.0_f64; n];
        let mut x = vec![0.0_f64; n];
        cholesky_solve_into(self.lower.as_slice(), n, rhs, &mut y, &mut x)?;
        Ok(x)
    }

    /// Computes `ln(det(A)) = 2 * sum_i ln(L[i, i])`.
    pub fn log_det(&self) -> f64 {
        let mut acc = NeumaierSum::new();
        let n = self.lower.nrows();
        for i in 0..n {
            acc.add(self.lower.as_slice()[i * n + i].ln());
        }
        2.0 * acc.total()
    }
}

/// LU factorization with partial pivoting `P * A = L * U` for general square matrices.
#[derive(Debug, Clone)]
pub struct LuDecomposition {
    lu: Matrix,
    pivots: Vec<usize>,
    sign: f64,
}

impl LuDecomposition {
    /// Computes the partial-pivoting LU factorization of square matrix `matrix`.
    pub fn factor(matrix: &Matrix, singular_tol: f64) -> Result<Self> {
        if !matrix.is_square() {
            return Err(KellyError::InvalidDimension {
                context: "LuDecomposition::factor",
                expected: matrix.nrows(),
                actual: matrix.ncols(),
            });
        }
        let n = matrix.nrows();
        if n == 0 {
            return Err(KellyError::EmptyInput {
                context: "LuDecomposition::factor",
            });
        }
        if !singular_tol.is_finite() || singular_tol < 0.0 {
            return Err(KellyError::InvalidParameter {
                name: "singular_tol",
                message: "singular tolerance must be finite and non-negative".to_string(),
            });
        }

        let mut lu = matrix.as_slice().to_vec();
        let mut max_entry = 0.0_f64;
        for &v in &lu {
            let av = v.abs();
            if av > max_entry {
                max_entry = av;
            }
        }
        if max_entry == 0.0 {
            return Err(KellyError::SingularMatrix {
                context: "LuDecomposition::factor",
                pivot_index: 0,
                pivot_value: 0.0,
            });
        }
        let inv_max = 1.0 / max_entry;
        let mut scaled_norm_inf = 0.0_f64;
        for i in 0..n {
            let mut row_sum = 0.0_f64;
            for j in 0..n {
                row_sum += lu[i * n + j].abs() * inv_max;
            }
            if row_sum > scaled_norm_inf {
                scaled_norm_inf = row_sum;
            }
        }
        let scaled_pivot_threshold = singular_tol * scaled_norm_inf;

        let mut pivots: Vec<usize> = (0..n).collect();
        let mut sign = 1.0_f64;

        for k in 0..n {
            let mut p = k;
            let mut max_val = lu[k * n + k].abs();
            for i in (k + 1)..n {
                let v = lu[i * n + k].abs();
                if v > max_val {
                    max_val = v;
                    p = i;
                }
            }
            if max_val == 0.0 || (max_val * inv_max) <= scaled_pivot_threshold {
                return Err(KellyError::SingularMatrix {
                    context: "LuDecomposition::factor",
                    pivot_index: k,
                    pivot_value: max_val,
                });
            }
            if p != k {
                pivots.swap(p, k);
                sign = -sign;
                for j in 0..n {
                    lu.swap(p * n + j, k * n + j);
                }
            }
            let pivot = lu[k * n + k];
            let (top, bottom) = lu.split_at_mut((k + 1) * n);
            let pivot_tail = &top[k * n + k + 1..(k + 1) * n];
            for row_i in bottom.chunks_exact_mut(n) {
                let factor = row_i[k] / pivot;
                row_i[k] = factor;
                axpy_unrolled4(&mut row_i[k + 1..n], -factor, pivot_tail);
            }
        }

        Ok(Self {
            lu: Matrix::new(n, n, lu)?,
            pivots,
            sign,
        })
    }

    /// Solves `A * x = b` using the stored LU factors and row permutation.
    pub fn solve_vec(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        let n = self.lu.nrows();
        if rhs.len() != n {
            return Err(KellyError::InvalidDimension {
                context: "LuDecomposition::solve_vec",
                expected: n,
                actual: rhs.len(),
            });
        }
        validate_finite_slice(rhs, "LuDecomposition::solve_vec")?;
        let lu = self.lu.as_slice();

        // Apply row permutation and forward substitute L * y = P * rhs
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            let row_i = i * n;
            let sum = rhs[self.pivots[i]] - dot_unrolled4(&lu[row_i..row_i + i], &y[..i]);
            y[i] = sum;
        }

        // Backward substitute U * x = y
        let mut x = vec![0.0_f64; n];
        for i in (0..n).rev() {
            let row_i = i * n;
            let sum = y[i] - dot_unrolled4(&lu[row_i + i + 1..row_i + n], &x[i + 1..n]);
            let diag = lu[row_i + i];
            let val = sum / diag;
            if !val.is_finite() {
                return Err(KellyError::NonFiniteValue {
                    context: "LuDecomposition::solve_vec output",
                    index: i,
                    value: val,
                });
            }
            x[i] = val;
        }
        Ok(x)
    }

    /// Returns the determinant `det(A)` computed from `sign * prod_i U[i, i]`.
    pub fn det(&self) -> f64 {
        let n = self.lu.nrows();
        let mut prod = self.sign;
        for i in 0..n {
            prod *= self.lu.as_slice()[i * n + i];
        }
        prod
    }

    /// Returns the pivot row permutation vector.
    #[inline]
    pub fn pivots(&self) -> &[usize] {
        &self.pivots
    }
}

/// Eigendecomposition `A = Q * diag(eigenvalues) * Q^T` of a real symmetric matrix
/// computed via cyclic Jacobi rotations.
#[derive(Debug, Clone)]
pub struct SymmetricEigen {
    eigenvalues: Vec<f64>,
    eigenvectors: Matrix,
    sweeps: usize,
}

impl SymmetricEigen {
    /// Decomposes symmetric matrix `matrix`, sorting eigenvalues in descending order.
    pub fn decompose(matrix: &Matrix, max_sweeps: usize, tol: f64) -> Result<Self> {
        if !matrix.is_square() {
            return Err(KellyError::InvalidDimension {
                context: "SymmetricEigen::decompose",
                expected: matrix.nrows(),
                actual: matrix.ncols(),
            });
        }
        let n = matrix.nrows();
        if n == 0 {
            return Err(KellyError::EmptyInput {
                context: "SymmetricEigen::decompose",
            });
        }
        if max_sweeps == 0 {
            return Err(KellyError::InvalidParameter {
                name: "max_sweeps",
                message: "max_sweeps must be at least 1".to_string(),
            });
        }
        if !tol.is_finite() || tol <= 0.0 {
            return Err(KellyError::InvalidParameter {
                name: "tol",
                message: "tolerance must be finite and strictly positive".to_string(),
            });
        }

        let mut max_abs = 0.0_f64;
        for &v in matrix.as_slice() {
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
        }
        matrix.validate_symmetric(1e-8 * (1.0 + max_abs))?;

        let sym = matrix.symmetrize()?;
        let mut a = sym.as_slice().to_vec();
        let mut v = Matrix::identity(n)?.data;

        if max_abs == 0.0 {
            return Ok(Self {
                eigenvalues: vec![0.0; n],
                eigenvectors: Matrix::identity(n)?,
                sweeps: 0,
            });
        }
        // Overflow-safe Frobenius norm scale via max-entry scaling
        let inv_max = 1.0 / max_abs;
        let mut scaled_ss = 0.0_f64;
        for &val in sym.as_slice() {
            let s = val * inv_max;
            scaled_ss += s * s;
        }
        let scale = max_abs * scaled_ss.sqrt();
        let eps = tol * scale;

        let mut sweeps_done = 0_usize;
        let mut converged = false;

        for sweep in 0..max_sweeps {
            let mut max_off = 0.0_f64;
            for p in 0..n {
                for q in (p + 1)..n {
                    let av = a[p * n + q].abs();
                    if av > max_off {
                        max_off = av;
                    }
                }
            }
            if max_off <= eps {
                sweeps_done = sweep;
                converged = true;
                break;
            }

            sweeps_done = sweep + 1;
            for p in 0..n {
                for q in (p + 1)..n {
                    let apq = a[p * n + q];
                    if apq.abs() <= eps * 1e-2 {
                        continue;
                    }
                    let app = a[p * n + p];
                    let aqq = a[q * n + q];
                    let tau = (aqq - app) / (2.0 * apq);
                    let t = if tau >= 0.0 {
                        1.0 / (tau + tau.hypot(1.0))
                    } else {
                        -1.0 / (-tau + tau.hypot(1.0))
                    };
                    let c = 1.0 / t.hypot(1.0);
                    let s = t * c;
                    let rho = s / (1.0 + c);

                    a[p * n + p] = app - t * apq;
                    a[q * n + q] = aqq + t * apq;
                    a[p * n + q] = 0.0;
                    a[q * n + p] = 0.0;

                    for k in 0..n {
                        if k == p || k == q {
                            continue;
                        }
                        let akp = a[k * n + p];
                        let akq = a[k * n + q];
                        let new_kp = akp - s * (akq + rho * akp);
                        let new_kq = akq + s * (akp - rho * akq);
                        a[k * n + p] = new_kp;
                        a[p * n + k] = new_kp;
                        a[k * n + q] = new_kq;
                        a[q * n + k] = new_kq;
                    }

                    for k in 0..n {
                        let vkp = v[k * n + p];
                        let vkq = v[k * n + q];
                        v[k * n + p] = vkp - s * (vkq + rho * vkp);
                        v[k * n + q] = vkq + s * (vkp - rho * vkq);
                    }
                }
            }
        }

        if !converged {
            let mut max_off = 0.0_f64;
            for p in 0..n {
                for q in (p + 1)..n {
                    let av = a[p * n + q].abs();
                    if av > max_off {
                        max_off = av;
                    }
                }
            }
            if max_off > eps {
                return Err(KellyError::ConvergenceFailure {
                    solver: "SymmetricEigen::decompose",
                    iterations: max_sweeps,
                    residual: max_off / scale,
                    tolerance: tol,
                });
            }
        }

        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| a[j * n + j].total_cmp(&a[i * n + i]));

        let mut eigenvalues = Vec::with_capacity(n);
        let mut sorted_v = vec![0.0_f64; n * n];
        for (new_col, &old_col) in order.iter().enumerate() {
            eigenvalues.push(a[old_col * n + old_col]);
            for row in 0..n {
                sorted_v[row * n + new_col] = v[row * n + old_col];
            }
        }

        validate_finite_slice(&eigenvalues, "SymmetricEigen::decompose eigenvalues")?;
        Ok(Self {
            eigenvalues,
            eigenvectors: Matrix::new(n, n, sorted_v)?,
            sweeps: sweeps_done,
        })
    }

    /// Returns eigenvalues sorted in descending order `lambda_1 >= ... >= lambda_n`.
    #[inline]
    pub fn eigenvalues(&self) -> &[f64] {
        &self.eigenvalues
    }

    /// Returns the orthogonal matrix `Q` whose columns are unit eigenvectors.
    #[inline]
    pub fn eigenvectors(&self) -> &Matrix {
        &self.eigenvectors
    }

    /// Returns the number of Jacobi sweeps executed.
    #[inline]
    pub fn sweeps(&self) -> usize {
        self.sweeps
    }

    /// Computes the 2-norm condition number `lambda_max / lambda_min` when strictly positive definite.
    pub fn condition_number(&self) -> Result<f64> {
        let (&max_ev, &min_ev) = match (self.eigenvalues.first(), self.eigenvalues.last()) {
            (Some(hi), Some(lo)) => (hi, lo),
            _ => {
                return Err(KellyError::EmptyInput {
                    context: "SymmetricEigen::condition_number",
                });
            }
        };
        if min_ev <= 0.0 {
            return Err(KellyError::NotPositiveDefinite {
                context: "SymmetricEigen::condition_number",
                pivot_index: self.eigenvalues.len() - 1,
                pivot_value: min_ev,
            });
        }
        Ok(max_ev / min_ev)
    }
}

/// Projects a symmetric matrix onto the positive-semidefinite cone by clamping
/// eigenvalues below `min_eigenvalue`.
pub fn nearest_psd_eigen(matrix: &Matrix, min_eigenvalue: f64) -> Result<Matrix> {
    if !min_eigenvalue.is_finite() || min_eigenvalue < 0.0 {
        return Err(KellyError::InvalidParameter {
            name: "min_eigenvalue",
            message: "min_eigenvalue must be finite and non-negative".to_string(),
        });
    }
    let eig = SymmetricEigen::decompose(matrix, 100, 1e-14)?;
    let n = matrix.nrows();
    let q = eig.eigenvectors().as_slice();
    let evals = eig.eigenvalues();
    let mut out = vec![0.0_f64; n * n];
    for k in 0..n {
        let lam = evals[k].max(min_eigenvalue);
        if lam == 0.0 {
            continue;
        }
        for i in 0..n {
            let qik_lam = q[i * n + k] * lam;
            for j in i..n {
                out[i * n + j] += qik_lam * q[j * n + k];
            }
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            out[j * n + i] = out[i * n + j];
        }
    }
    Matrix::new(n, n, out)
}

/// Euclidean projection onto the box `{w : lower[i] <= w[i] <= upper[i]}`.
pub fn project_box(z: &[f64], lower: &[f64], upper: &[f64]) -> Result<Vec<f64>> {
    let n = z.len();
    if n == 0 {
        return Err(KellyError::EmptyInput {
            context: "linalg::project_box",
        });
    }
    if lower.len() != n {
        return Err(KellyError::InvalidDimension {
            context: "linalg::project_box lower",
            expected: n,
            actual: lower.len(),
        });
    }
    if upper.len() != n {
        return Err(KellyError::InvalidDimension {
            context: "linalg::project_box upper",
            expected: n,
            actual: upper.len(),
        });
    }
    validate_finite_slice(z, "linalg::project_box z")?;
    validate_finite_slice(lower, "linalg::project_box lower")?;
    validate_finite_slice(upper, "linalg::project_box upper")?;

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        if lower[i] > upper[i] {
            return Err(KellyError::InfeasibleConstraints {
                message: format!("index {i}: lower {} > upper {}", lower[i], upper[i]),
            });
        }
        out.push(z[i].clamp(lower[i], upper[i]));
    }
    Ok(out)
}

/// Exact Euclidean projection onto the non-negative simplex `{w >= 0 : sum(w) = target_sum}`.
pub fn project_simplex(z: &[f64], target_sum: f64) -> Result<Vec<f64>> {
    if z.is_empty() {
        return Err(KellyError::EmptyInput {
            context: "linalg::project_simplex",
        });
    }
    if !target_sum.is_finite() || target_sum < 0.0 {
        return Err(KellyError::InvalidParameter {
            name: "target_sum",
            message: "simplex target_sum must be finite and non-negative".to_string(),
        });
    }
    validate_finite_slice(z, "linalg::project_simplex")?;
    if target_sum == 0.0 {
        return Ok(vec![0.0; z.len()]);
    }
    let mut u = z.to_vec();
    u.sort_by(|a, b| b.total_cmp(a));
    let mut cssv = NeumaierSum::new();
    let mut rho = 0_usize;
    let mut rho_sum = 0.0_f64;
    for (j, &uj) in u.iter().enumerate() {
        cssv.add(uj);
        let cur = cssv.total();
        if uj - (cur - target_sum) / ((j + 1) as f64) > 0.0 {
            rho = j;
            rho_sum = cur;
        }
    }
    let theta = (rho_sum - target_sum) / ((rho + 1) as f64);
    Ok(z.iter().map(|&zi| (zi - theta).max(0.0)).collect())
}

/// Reusable scratch buffers for allocation-free Euclidean box/simplex projections
/// inside iterative Projected Newton loops.
#[derive(Debug, Clone)]
pub(crate) struct ProjectionWorkspace {
    events: Vec<(f64, i8)>,
}

impl ProjectionWorkspace {
    pub(crate) fn with_capacity(n: usize) -> Self {
        Self {
            events: Vec::with_capacity(2 * n),
        }
    }
}

/// Allocation-free box projection into `out` assuming pre-validated bounds `lower <= upper`.
#[inline]
pub(crate) fn project_box_into(z: &[f64], lower: &[f64], upper: &[f64], out: &mut [f64]) {
    debug_assert_eq!(z.len(), lower.len());
    debug_assert_eq!(z.len(), upper.len());
    debug_assert_eq!(z.len(), out.len());
    for i in 0..z.len() {
        out[i] = z[i].clamp(lower[i], upper[i]);
    }
}

/// Allocation-free Euclidean projection onto `{w : lower <= w <= upper, sum(w) = target_sum}`
/// reusing `ws` and writing projected weights into `out`.
pub(crate) fn project_box_simplex_into(
    z: &[f64],
    lower: &[f64],
    upper: &[f64],
    target_sum: f64,
    ws: &mut ProjectionWorkspace,
    out: &mut [f64],
) -> Result<f64> {
    let n = z.len();
    if n == 0 {
        return Err(KellyError::EmptyInput {
            context: "linalg::project_box_simplex",
        });
    }
    if lower.len() != n {
        return Err(KellyError::InvalidDimension {
            context: "linalg::project_box_simplex lower",
            expected: n,
            actual: lower.len(),
        });
    }
    if upper.len() != n {
        return Err(KellyError::InvalidDimension {
            context: "linalg::project_box_simplex upper",
            expected: n,
            actual: upper.len(),
        });
    }
    if out.len() != n {
        return Err(KellyError::InvalidDimension {
            context: "linalg::project_box_simplex out",
            expected: n,
            actual: out.len(),
        });
    }
    if !target_sum.is_finite() {
        return Err(KellyError::InvalidParameter {
            name: "target_sum",
            message: "target_sum must be finite".to_string(),
        });
    }
    validate_finite_slice(z, "linalg::project_box_simplex z")?;
    validate_finite_slice(lower, "linalg::project_box_simplex lower")?;
    validate_finite_slice(upper, "linalg::project_box_simplex upper")?;

    let mut sum_l = NeumaierSum::new();
    let mut sum_u = NeumaierSum::new();
    ws.events.clear();

    for i in 0..n {
        if lower[i] > upper[i] {
            return Err(KellyError::InfeasibleConstraints {
                message: format!("index {i}: lower {} > upper {}", lower[i], upper[i]),
            });
        }
        sum_l.add(lower[i]);
        sum_u.add(upper[i]);
        if upper[i] > lower[i] {
            ws.events.push((z[i] - upper[i], 1));
            ws.events.push((z[i] - lower[i], -1));
        }
    }

    let sl = sum_l.total();
    let su = sum_u.total();
    if target_sum < sl - 1e-12 || target_sum > su + 1e-12 {
        return Err(KellyError::InfeasibleConstraints {
            message: format!("target_sum {target_sum} outside feasible range [{sl}, {su}]"),
        });
    }
    if ws.events.is_empty() {
        out.copy_from_slice(lower);
        return Ok(0.0);
    }

    ws.events.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let min_bp = ws.events[0].0;
    let max_bp = ws.events[ws.events.len() - 1].0;
    if target_sum >= su {
        out.copy_from_slice(upper);
        return Ok(min_bp);
    }
    if target_sum <= sl {
        out.copy_from_slice(lower);
        return Ok(max_bp);
    }

    let eval_sum = |lam: f64| -> f64 {
        let mut s = NeumaierSum::new();
        for i in 0..n {
            s.add((z[i] - lam).clamp(lower[i], upper[i]));
        }
        s.total()
    };

    let mut active_count: i64 = 0;
    let mut current_sum = su;
    let mut prev_lam = min_bp;
    let mut bracket_lo = min_bp;
    let mut bracket_hi = max_bp;
    let mut lambda_est = 0.5 * (min_bp + max_bp);
    let mut found = false;

    let mut idx = 0_usize;
    let ev_len = ws.events.len();
    while idx < ev_len {
        let lam = ws.events[idx].0;
        if lam > prev_lam && active_count > 0 {
            let next_sum = current_sum - (active_count as f64) * (lam - prev_lam);
            if next_sum <= target_sum {
                bracket_lo = prev_lam;
                bracket_hi = lam;
                lambda_est = prev_lam + (current_sum - target_sum) / (active_count as f64);
                found = true;
                break;
            }
            current_sum = next_sum;
        } else if (current_sum - target_sum).abs() <= 1e-15 {
            bracket_lo = prev_lam;
            bracket_hi = lam;
            lambda_est = 0.5 * (prev_lam + lam);
            found = true;
            break;
        }
        while idx < ev_len && ws.events[idx].0 == lam {
            active_count += i64::from(ws.events[idx].1);
            idx += 1;
        }
        prev_lam = lam;
    }

    if !found {
        lambda_est = max_bp;
    }

    // Verify that [bracket_lo, bracket_hi] truly brackets the root despite any
    // floating-point drift in incremental current_sum; widen to [min_bp, max_bp] if needed.
    let mut lo = bracket_lo;
    let mut hi = bracket_hi;
    if eval_sum(lo) < target_sum || eval_sum(hi) > target_sum {
        lo = min_bp;
        hi = max_bp;
    }
    let mut lam = lambda_est.clamp(lo, hi);
    for _ in 0..80 {
        let f_val = eval_sum(lam) - target_sum;
        if f_val.abs() <= 1e-15 * (1.0 + target_sum.abs()) {
            break;
        }
        if f_val > 0.0 {
            lo = lam;
        } else {
            hi = lam;
        }
        let mut slope_count = 0_usize;
        for i in 0..n {
            let v = z[i] - lam;
            if v > lower[i] && v < upper[i] {
                slope_count += 1;
            }
        }
        let next_lam = if slope_count > 0 {
            let cand = lam + f_val / (slope_count as f64);
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        if (next_lam - lam).abs() <= 4.0 * f64::EPSILON * lam.abs().max(1e-30) {
            lam = next_lam;
            break;
        }
        lam = next_lam;
    }

    for i in 0..n {
        out[i] = (z[i] - lam).clamp(lower[i], upper[i]);
    }
    Ok(lam)
}

/// Allocation-free Euclidean projection onto `{w : lower <= w <= upper, sum(w) <= max_sum}`
/// reusing `ws` and writing projected weights into `out`.
pub(crate) fn project_box_capped_simplex_into(
    z: &[f64],
    lower: &[f64],
    upper: &[f64],
    max_sum: f64,
    ws: &mut ProjectionWorkspace,
    out: &mut [f64],
) -> Result<f64> {
    let n = z.len();
    if n == 0 {
        return Err(KellyError::EmptyInput {
            context: "linalg::project_box",
        });
    }
    if lower.len() != n {
        return Err(KellyError::InvalidDimension {
            context: "linalg::project_box lower",
            expected: n,
            actual: lower.len(),
        });
    }
    if upper.len() != n {
        return Err(KellyError::InvalidDimension {
            context: "linalg::project_box upper",
            expected: n,
            actual: upper.len(),
        });
    }
    if out.len() != n {
        return Err(KellyError::InvalidDimension {
            context: "linalg::project_box out",
            expected: n,
            actual: out.len(),
        });
    }
    if !max_sum.is_finite() {
        return Err(KellyError::InvalidParameter {
            name: "max_sum",
            message: "max_sum must be finite".to_string(),
        });
    }
    validate_finite_slice(z, "linalg::project_box z")?;
    validate_finite_slice(lower, "linalg::project_box lower")?;
    validate_finite_slice(upper, "linalg::project_box upper")?;

    let mut sum_l = NeumaierSum::new();
    let mut sum_box = NeumaierSum::new();
    for i in 0..n {
        if lower[i] > upper[i] {
            return Err(KellyError::InfeasibleConstraints {
                message: format!("index {i}: lower {} > upper {}", lower[i], upper[i]),
            });
        }
        sum_l.add(lower[i]);
        let b = z[i].clamp(lower[i], upper[i]);
        out[i] = b;
        sum_box.add(b);
    }
    if sum_l.total() > max_sum + 1e-12 {
        return Err(KellyError::InfeasibleConstraints {
            message: format!(
                "sum of lower bounds {} exceeds max_sum {max_sum}",
                sum_l.total()
            ),
        });
    }
    if sum_box.total() <= max_sum {
        return Ok(0.0);
    }
    let lam = project_box_simplex_into(z, lower, upper, max_sum, ws, out)?;
    Ok(lam.max(0.0))
}

/// Exact `O(N log N)` Euclidean projection onto `{w : lower <= w <= upper, sum(w) = target_sum}`.
///
/// Returns `(projected_weights, lagrange_multiplier)` where `w_i = clip(z_i - lambda, l_i, u_i)`.
pub fn project_box_simplex(
    z: &[f64],
    lower: &[f64],
    upper: &[f64],
    target_sum: f64,
) -> Result<(Vec<f64>, f64)> {
    let mut ws = ProjectionWorkspace::with_capacity(z.len());
    let mut out = vec![0.0_f64; z.len()];
    let lam = project_box_simplex_into(z, lower, upper, target_sum, &mut ws, &mut out)?;
    Ok((out, lam))
}

/// Exact `O(N log N)` Euclidean projection onto `{w : lower <= w <= upper, sum(w) <= max_sum}`.
///
/// Returns `(projected_weights, lagrange_multiplier)` with `lambda >= 0`.
pub fn project_box_capped_simplex(
    z: &[f64],
    lower: &[f64],
    upper: &[f64],
    max_sum: f64,
) -> Result<(Vec<f64>, f64)> {
    let mut ws = ProjectionWorkspace::with_capacity(z.len());
    let mut out = vec![0.0_f64; z.len()];
    let lam = project_box_capped_simplex_into(z, lower, upper, max_sum, &mut ws, &mut out)?;
    Ok((out, lam))
}

/// Complementary error function `erfc(x)` computed via Cody's (1969) rational
/// Chebyshev approximation to full IEEE-754 double precision (`< 1e-15`).
#[allow(clippy::excessive_precision)]
pub fn erfc(x: f64) -> Result<f64> {
    if !x.is_finite() {
        return Err(KellyError::NonFiniteValue {
            context: "linalg::erfc",
            index: 0,
            value: x,
        });
    }
    let y = x.abs();
    let res = if y <= 0.46875 {
        const A: [f64; 5] = [
            3.161_123_743_870_565_60e00,
            1.138_641_541_510_501_56e02,
            3.774_852_376_853_020_21e02,
            3.209_377_589_138_469_47e03,
            1.857_777_061_846_031_53e-1,
        ];
        const B: [f64; 4] = [
            2.360_129_095_234_412_09e01,
            2.440_246_379_344_441_73e02,
            1.282_616_526_077_372_28e03,
            2.844_236_833_439_170_62e03,
        ];
        let ysq = y * y;
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        let erf_val = x * (xnum + A[3]) / (xden + B[3]);
        1.0 - erf_val
    } else if y <= 4.0 {
        const C: [f64; 9] = [
            5.641_884_969_886_700_89e-1,
            8.883_149_794_388_375_94e00,
            6.611_919_063_714_162_95e01,
            2.986_351_381_974_001_31e02,
            8.819_522_212_417_690_90e02,
            1.712_047_612_634_070_58e03,
            2.051_078_377_826_071_47e03,
            1.230_339_354_797_997_25e03,
            2.153_115_354_744_038_46e-8,
        ];
        const D: [f64; 8] = [
            1.574_492_611_070_983_47e01,
            1.176_939_508_913_124_99e02,
            5.371_811_018_620_098_58e02,
            1.621_389_574_566_690_19e03,
            3.290_799_235_733_459_63e03,
            4.362_619_090_143_247_16e03,
            3.439_367_674_143_721_64e03,
            1.230_339_354_803_749_42e03,
        ];
        let mut xnum = C[8] * y;
        let mut xden = y;
        for i in 0..7 {
            xnum = (xnum + C[i]) * y;
            xden = (xden + D[i]) * y;
        }
        let mut r = (xnum + C[7]) / (xden + D[7]);
        let ysq = (y * 16.0).trunc() / 16.0;
        let del = (y - ysq) * (y + ysq);
        r *= (-ysq * ysq).exp() * (-del).exp();
        if x < 0.0 {
            2.0 - r
        } else {
            r
        }
    } else if y >= 26.543 {
        if x < 0.0 {
            2.0
        } else {
            0.0
        }
    } else {
        const P: [f64; 6] = [
            3.053_266_349_612_323_44e-1,
            3.603_448_999_498_044_39e-1,
            1.257_817_261_112_292_46e-1,
            1.608_378_514_874_227_66e-2,
            6.587_491_615_298_378_03e-4,
            1.631_538_713_730_209_78e-2,
        ];
        const Q: [f64; 5] = [
            2.568_520_192_289_822_42e00,
            1.872_952_849_923_460_47e00,
            5.279_051_029_514_284_12e-1,
            6.051_834_131_244_131_91e-2,
            2.335_204_976_268_691_85e-3,
        ];
        const INV_SQRT_PI: f64 = 0.564_189_583_547_756_286_95;
        let ysq = 1.0 / (y * y);
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        let mut r = ysq * (xnum + P[4]) / (xden + Q[4]);
        r = (INV_SQRT_PI - r) / y;
        let ysq_t = (y * 16.0).trunc() / 16.0;
        let del = (y - ysq_t) * (y + ysq_t);
        r *= (-ysq_t * ysq_t).exp() * (-del).exp();
        if x < 0.0 {
            2.0 - r
        } else {
            r
        }
    };
    Ok(res)
}

/// Standard normal cumulative distribution function `Phi(x)` to full double precision.
pub fn normal_cdf(x: f64) -> Result<f64> {
    if !x.is_finite() {
        return Err(KellyError::NonFiniteValue {
            context: "linalg::normal_cdf",
            index: 0,
            value: x,
        });
    }
    let val = 0.5 * erfc(-x * std::f64::consts::FRAC_1_SQRT_2)?;
    Ok(val.clamp(0.0, 1.0))
}

/// Inverse standard normal CDF (probit function) `Phi^{-1}(p)` for `p in (0, 1)`.
///
/// Uses Acklam's rational approximation refined with two Halley iterations to
/// achieve `< 1e-15` relative precision across `(0, 1)`.
#[allow(clippy::excessive_precision)]
pub fn normal_inv_cdf(p: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(KellyError::InvalidParameter {
            name: "p",
            message: format!("probability must be strictly in (0, 1), got {p}"),
        });
    }

    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_104_469_687e+02,
        1.383_577_518_672_690e+02,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];

    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // Two Halley refinement steps for full 53-bit IEEE-754 accuracy
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_677_94;
    for _ in 0..2 {
        // Use complementary upper tail when p > 0.5 to avoid cancellation near p = 1
        let err = if p > 0.5 {
            (1.0 - p) - 0.5 * erfc(x * std::f64::consts::FRAC_1_SQRT_2)?
        } else {
            normal_cdf(x)? - p
        };
        let pdf = INV_SQRT_2PI * (-0.5 * x * x).exp();
        if pdf == 0.0 {
            break;
        }
        let u = err / pdf;
        let denom = 1.0 + 0.5 * x * u;
        if denom > 0.1 {
            x -= u / denom;
        } else {
            x -= u;
        }
    }

    Ok(x)
}

/// Natural logarithm of the Gamma function `ln(Gamma(x))` for `x > 0` via Lanczos
/// approximation (`g = 7`, `n = 9`), accurate to `< 1e-14`.
#[allow(clippy::excessive_precision)]
pub fn ln_gamma(x: f64) -> Result<f64> {
    if !x.is_finite() || x <= 0.0 {
        return Err(KellyError::InvalidParameter {
            name: "x",
            message: format!("ln_gamma requires finite x > 0, got {x}"),
        });
    }
    // Use exact recurrence ln(Gamma(x)) = ln(Gamma(x + 1)) - ln(x) for x < 0.5
    // so Lanczos always evaluates strictly inside its high-accuracy half-plane Re(z) >= -0.5.
    if x < 0.5 {
        return Ok(ln_gamma(x + 1.0)? - x.ln());
    }
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_93,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_13,
        -176.615_029_162_140_59,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_571_6e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = x - 1.0;
    let mut sum = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        sum += c / (z + i as f64);
    }
    let t = z + 7.5;
    let half_ln_2pi = 0.5 * std::f64::consts::TAU.ln();
    Ok(half_ln_2pi + (z + 0.5) * t.ln() - t + sum.ln())
}

/// Regularized lower incomplete gamma function `P(a, x)` for `a > 0`, `x >= 0`.
pub fn regularized_gamma_p(a: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 {
        return Err(KellyError::InvalidParameter {
            name: "a",
            message: format!("gamma shape parameter must be > 0, got {a}"),
        });
    }
    if !x.is_finite() || x < 0.0 {
        return Err(KellyError::InvalidParameter {
            name: "x",
            message: format!("gamma argument must be >= 0, got {x}"),
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    let lg = ln_gamma(a)?;
    if x < a + 1.0 {
        let mut ap = a;
        let mut term = 1.0 / a;
        let mut sum = term;
        for _ in 0..500 {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if term.abs() <= sum.abs() * 1e-15 {
                break;
            }
        }
        Ok((sum * (-x + a * x.ln() - lg).exp()).clamp(0.0, 1.0))
    } else {
        // Lentz continued fraction for Q(a, x) = 1 - P(a, x)
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / 1e-30;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=500 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < 1e-30 {
                d = 1e-30;
            }
            c = b + an / c;
            if c.abs() < 1e-30 {
                c = 1e-30;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1e-15 {
                break;
            }
        }
        let q = ((-x + a * x.ln() - lg).exp() * h).clamp(0.0, 1.0);
        Ok((1.0 - q).clamp(0.0, 1.0))
    }
}

/// Regularized incomplete beta function `I_x(a, b)` for `a > 0`, `b > 0`, `x in [0, 1]`.
pub fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 || !b.is_finite() || b <= 0.0 {
        return Err(KellyError::InvalidParameter {
            name: "a,b",
            message: format!("beta shape parameters must be > 0, got ({a}, {b})"),
        });
    }
    if !x.is_finite() || !(0.0..=1.0).contains(&x) {
        return Err(KellyError::InvalidParameter {
            name: "x",
            message: format!("beta argument must be in [0, 1], got {x}"),
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == 1.0 {
        return Ok(1.0);
    }
    let ln_bt = ln_gamma(a + b)? - ln_gamma(a)? - ln_gamma(b)? + a * x.ln() + b * (-x).ln_1p();
    let bt = ln_bt.exp();
    let use_direct = x < (a + 1.0) / (a + b + 2.0);
    let cf = |xx: f64, aa: f64, bb: f64| -> f64 {
        let mut c = 1.0_f64;
        let mut d = 1.0 - (aa + bb) * xx / (aa + 1.0);
        if d.abs() < 1e-30 {
            d = 1e-30;
        }
        d = 1.0 / d;
        let mut h = d;
        for m in 1..=500 {
            let mf = m as f64;
            let m2 = 2.0 * mf;
            let num_even = mf * (bb - mf) * xx / ((aa + m2 - 1.0) * (aa + m2));
            d = 1.0 + num_even * d;
            if d.abs() < 1e-30 {
                d = 1e-30;
            }
            c = 1.0 + num_even / c;
            if c.abs() < 1e-30 {
                c = 1e-30;
            }
            d = 1.0 / d;
            h *= d * c;

            let num_odd = -(aa + mf) * (aa + bb + mf) * xx / ((aa + m2) * (aa + m2 + 1.0));
            d = 1.0 + num_odd * d;
            if d.abs() < 1e-30 {
                d = 1e-30;
            }
            c = 1.0 + num_odd / c;
            if c.abs() < 1e-30 {
                c = 1e-30;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1e-15 {
                break;
            }
        }
        h
    };
    if use_direct {
        Ok((bt * cf(x, a, b) / a).clamp(0.0, 1.0))
    } else {
        Ok((1.0 - bt * cf(1.0 - x, b, a) / b).clamp(0.0, 1.0))
    }
}

/// Chi-square cumulative distribution function `F_{chi^2}(x; df)` for `df > 0`.
pub fn chi2_cdf(x: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(KellyError::InvalidParameter {
            name: "df",
            message: format!("chi2 degrees of freedom must be > 0, got {df}"),
        });
    }
    if !x.is_finite() {
        return Err(KellyError::NonFiniteValue {
            context: "linalg::chi2_cdf",
            index: 0,
            value: x,
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    regularized_gamma_p(0.5 * df, 0.5 * x)
}

/// Student's t cumulative distribution function `F_t(x; df)` for `df > 0`.
pub fn student_t_cdf(x: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(KellyError::InvalidParameter {
            name: "df",
            message: format!("Student-t degrees of freedom must be > 0, got {df}"),
        });
    }
    if !x.is_finite() {
        return Err(KellyError::NonFiniteValue {
            context: "linalg::student_t_cdf",
            index: 0,
            value: x,
        });
    }
    if x == 0.0 {
        return Ok(0.5);
    }
    // For df >= 1e5, the 2-term Fisher (1925) / A&S 26.7.5 asymptotic expansion in 1/df
    // achieves full 53-bit machine precision (< 6e-16) while eliminating catastrophic
    // cancellation in ln_gamma(0.5 * df + 0.5) - ln_gamma(0.5 * df) and 1 - df/(df + x^2).
    if df >= 1e5 {
        let base = normal_cdf(x)?;
        if x.abs() >= 40.0 {
            return Ok(base);
        }
        const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
        let x2 = x * x;
        let phi = INV_SQRT_2PI * (-0.5 * x2).exp();
        let inv_df = 1.0 / df;
        let p1 = x * (x2 + 1.0) * 0.25;
        let p2 = x * (((3.0 * x2 - 7.0) * x2 - 5.0) * x2 - 3.0) / 96.0;
        return Ok((base - phi * inv_df * (p1 + p2 * inv_df)).clamp(0.0, 1.0));
    }
    let x2 = x * x;
    if !x2.is_finite() {
        return Ok(if x > 0.0 { 1.0 } else { 0.0 });
    }
    // Choose the cancellation-free half of the incomplete beta identity:
    // I_z(df/2, 1/2) = 1 - I_{1-z}(1/2, df/2) where 1 - z = x^2 / (df + x^2).
    if x2 < df {
        let u = x2 / (df + x2);
        let ib_comp = regularized_incomplete_beta(u, 0.5, 0.5 * df)?;
        if x > 0.0 {
            Ok((0.5 + 0.5 * ib_comp).clamp(0.0, 1.0))
        } else {
            Ok((0.5 - 0.5 * ib_comp).clamp(0.0, 1.0))
        }
    } else {
        let z = df / (df + x2);
        let ib = regularized_incomplete_beta(z, 0.5 * df, 0.5)?;
        if x > 0.0 {
            Ok((1.0 - 0.5 * ib).clamp(0.0, 1.0))
        } else {
            Ok((0.5 * ib).clamp(0.0, 1.0))
        }
    }
}

/// Snedecor's F cumulative distribution function `F(x; df1, df2)` for `df1, df2 > 0`.
pub fn f_cdf(x: f64, df1: f64, df2: f64) -> Result<f64> {
    if !df1.is_finite() || df1 <= 0.0 || !df2.is_finite() || df2 <= 0.0 {
        return Err(KellyError::InvalidParameter {
            name: "df1,df2",
            message: format!("F degrees of freedom must be > 0, got ({df1}, {df2})"),
        });
    }
    if !x.is_finite() {
        return Err(KellyError::NonFiniteValue {
            context: "linalg::f_cdf",
            index: 0,
            value: x,
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    let num = df1 * x;
    let denom = num + df2;
    let z = if num.is_finite() && num > 0.0 && denom.is_finite() {
        num / denom
    } else {
        // Overflow/underflow-safe logistic ratio in log space: df1*x / (df1*x + df2)
        let log_diff = df2.ln() - (df1.ln() + x.ln());
        if log_diff > 709.0 {
            0.0
        } else if log_diff < -709.0 {
            1.0
        } else {
            1.0 / (1.0 + log_diff.exp())
        }
    };
    regularized_incomplete_beta(z, 0.5 * df1, 0.5 * df2)
}
