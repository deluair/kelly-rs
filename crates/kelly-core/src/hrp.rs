//! Hierarchical Risk Parity (HRP; López de Prado 2016).
//!
//! Implements correlation-metric distance construction, agglomerative hierarchical
//! clustering (Single, Complete, Average, and Ward linkage), quasi-diagonalization
//! seriation, and `O(N^2)` recursive bisection without inverting the covariance matrix.

use std::thread;

use crate::covariance::covariance_to_correlation;
use crate::erc::risk_contributions;
use crate::error::{KellyError, Result};
use crate::linalg::{
    cholesky_factor_into, cholesky_solve_into, resolve_thread_count, split_upper_triangle_bands,
    sq_dist_unrolled4, Matrix, NeumaierSum,
};

/// Agglomerative hierarchical clustering linkage criterion (Lance-Williams recurrence).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinkageMethod {
    /// Minimum inter-cluster distance (López de Prado 2016 original default).
    Single,
    /// Maximum inter-cluster distance.
    Complete,
    /// Unweighted Pair Group Method with Arithmetic Mean (UPGMA).
    Average,
    /// Ward minimum-variance criterion (SciPy `ward` / R `ward.D2` convention).
    Ward,
}

/// Metric mapping a correlation matrix `rho` to a pairwise dissimilarity matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistanceMetric {
    /// Base correlation angular distance `d_ij = sqrt(0.5 * (1 - rho_ij))`
    /// (López de Prado 2016, Eq. 1; condensed `squareform(D)` convention).
    CorrelationAngular,
    /// Euclidean distance across columns of `D`: `d_tilde_ij = ||D_:,i - D_:,j||_2`
    /// (López de Prado 2016, Eq. 2; matches `scipy.cluster.hierarchy.linkage(D, method)`).
    CorrelationEuclidean,
}

/// Intra-cluster weighting scheme used to measure subcluster variance during recursive bisection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClusterVarianceMode {
    /// Inverse-variance portfolio weights `v_i ~ 1 / Sigma_ii` (López de Prado 2016 default).
    InverseVariance,
    /// Unconstrained minimum-variance weights `v ~ Sigma_S^{-1} * 1` inside each subcluster.
    MinimumVariance,
    /// Equal weights `v_i = 1 / |S|` inside each subcluster.
    EqualWeight,
}

/// Single merge step in an agglomerative clustering dendrogram (matching SciPy `Z` rows).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DendrogramNode {
    /// First merged cluster identifier (`0..N` for leaves, `N..2N-2` for internal clusters).
    pub left: usize,
    /// Second merged cluster identifier (`left < right`).
    pub right: usize,
    /// Merge dissimilarity height `Delta(left, right)`.
    pub distance: f64,
    /// Total number of original leaf assets contained in the newly formed cluster.
    pub cluster_size: usize,
}

/// Full agglomerative clustering tree of `N` assets containing `N - 1` merge nodes.
#[derive(Debug, Clone, PartialEq)]
pub struct LinkageTree {
    /// Number of original leaf assets `N`.
    pub n_leaves: usize,
    /// Ordered sequence of `N - 1` merge operations (index `m` defines cluster ID `N + m`).
    pub nodes: Vec<DendrogramNode>,
}

/// Configuration for Hierarchical Risk Parity allocation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HrpConfig {
    /// Hierarchical clustering linkage criterion.
    pub linkage: LinkageMethod,
    /// Distance transformation applied to the correlation matrix.
    pub distance_metric: DistanceMetric,
    /// Subcluster variance evaluation rule during recursive bisection.
    pub cluster_variance: ClusterVarianceMode,
    /// Maximum allowed covariance asymmetry `|Sigma_ij - Sigma_ji|`.
    pub symmetry_tol: f64,
}

impl Default for HrpConfig {
    fn default() -> Self {
        Self {
            linkage: LinkageMethod::Single,
            distance_metric: DistanceMetric::CorrelationEuclidean,
            cluster_variance: ClusterVarianceMode::InverseVariance,
            symmetry_tol: 1e-10,
        }
    }
}

/// Solved Hierarchical Risk Parity portfolio and structural artifacts.
#[derive(Debug, Clone, PartialEq)]
pub struct HrpResult {
    /// Optimal long-only HRP weights aligned to the original asset order (`sum(w) = 1`).
    pub weights: Vec<f64>,
    /// Quasi-diagonal leaf permutation `pi` produced by seriation.
    pub seriation_order: Vec<usize>,
    /// Complete agglomerative dendrogram (`N - 1` merge nodes).
    pub linkage_tree: LinkageTree,
    /// Realized portfolio volatility `sqrt(w^T * Sigma * w)`.
    pub portfolio_volatility: f64,
    /// Absolute risk contributions `RC_i = w_i * (Sigma * w)_i / sigma_p`.
    pub risk_contributions: Vec<f64>,
    /// Relative risk contributions `r_i = RC_i / sigma_p`.
    pub relative_risk_contributions: Vec<f64>,
}

/// Computes the symmetric pairwise distance matrix (`N x N`) from a correlation matrix.
pub fn correlation_distance_matrix(correlation: &Matrix, metric: DistanceMetric) -> Result<Matrix> {
    correlation_distance_matrix_parallel(correlation, metric, Some(1))
}

/// Computes the symmetric pairwise distance matrix (`N x N`) from a correlation matrix
/// using up to `n_threads` worker threads via `std::thread::scope`. Bit-exact with
/// [`correlation_distance_matrix`].
pub fn correlation_distance_matrix_parallel(
    correlation: &Matrix,
    metric: DistanceMetric,
    n_threads: Option<usize>,
) -> Result<Matrix> {
    if !correlation.is_square() {
        return Err(KellyError::InvalidDimension {
            context: "hrp::correlation_distance_matrix",
            expected: correlation.nrows(),
            actual: correlation.ncols(),
        });
    }
    let n = correlation.nrows();
    if n == 0 {
        return Err(KellyError::EmptyInput {
            context: "hrp::correlation_distance_matrix",
        });
    }
    correlation.validate_symmetric(1e-8)?;

    let corr = correlation.as_slice();
    let mut base = vec![0.0_f64; n * n];
    for i in 0..n {
        base[i * n + i] = 0.0;
        for j in (i + 1)..n {
            let rho = (0.5 * (corr[i * n + j] + corr[j * n + i])).clamp(-1.0, 1.0);
            let d = (0.5 * (1.0 - rho)).max(0.0).sqrt();
            base[i * n + j] = d;
            base[j * n + i] = d;
        }
    }

    match metric {
        DistanceMetric::CorrelationAngular => Matrix::new(n, n, base),
        DistanceMetric::CorrelationEuclidean => {
            // Because `base` is symmetric (`base[k, i] == base[i, k]`), column distances equal
            // contiguous row-to-row Euclidean distances.
            let mut euc = vec![0.0_f64; n * n];
            let threads = if n >= 64 {
                resolve_thread_count(n_threads, n)
            } else {
                1
            };
            if threads <= 1 {
                for i in 0..n {
                    euc[i * n + i] = 0.0;
                    let row_i = &base[i * n..(i + 1) * n];
                    for j in (i + 1)..n {
                        let row_j = &base[j * n..(j + 1) * n];
                        euc[i * n + j] = sq_dist_unrolled4(row_i, row_j).max(0.0).sqrt();
                    }
                }
            } else {
                let base_ref = base.as_slice();
                let bands = split_upper_triangle_bands(n, threads);
                thread::scope(|s| {
                    let mut rest = euc.as_mut_slice();
                    for &(row_start, row_end) in &bands {
                        let band_len = (row_end - row_start) * n;
                        let (band_out, next_rest) = rest.split_at_mut(band_len);
                        rest = next_rest;
                        s.spawn(move || {
                            for i in row_start..row_end {
                                let local_i = i - row_start;
                                band_out[local_i * n + i] = 0.0;
                                let row_i = &base_ref[i * n..(i + 1) * n];
                                for j in (i + 1)..n {
                                    let row_j = &base_ref[j * n..(j + 1) * n];
                                    band_out[local_i * n + j] =
                                        sq_dist_unrolled4(row_i, row_j).max(0.0).sqrt();
                                }
                            }
                        });
                    }
                });
            }
            for i in 0..n {
                for j in (i + 1)..n {
                    euc[j * n + i] = euc[i * n + j];
                }
            }
            Matrix::new(n, n, euc)
        }
    }
}

#[inline]
fn pair_key(dist: f64, id_a: usize, id_b: usize) -> (f64, usize, usize) {
    if id_a < id_b {
        (dist, id_a, id_b)
    } else {
        (dist, id_b, id_a)
    }
}

#[inline]
fn key_is_better(cand: (f64, usize, usize), cur: (f64, usize, usize)) -> bool {
    if cand.0 < cur.0 {
        true
    } else if cand.0 == cur.0 {
        (cand.1, cand.2) < (cur.1, cur.2)
    } else {
        false
    }
}

fn rescan_slot_best(
    sa: usize,
    active_slots: &[usize],
    slot_id: &[usize],
    d: &[f64],
    n: usize,
) -> (usize, (f64, usize, usize)) {
    let id_a = slot_id[sa];
    let row_a = sa * n;
    let mut best_partner = usize::MAX;
    let mut best_key = (f64::INFINITY, usize::MAX, usize::MAX);
    for &sb in active_slots {
        if sb == sa {
            continue;
        }
        let cand = pair_key(d[row_a + sb], id_a, slot_id[sb]);
        if key_is_better(cand, best_key) {
            best_key = cand;
            best_partner = sb;
        }
    }
    (best_partner, best_key)
}

/// Runs deterministic agglomerative hierarchical clustering on a symmetric `N x N`
/// distance matrix using the specified [`LinkageMethod`] with cached nearest-neighbor
/// tracking (`O(N^2)` average complexity, bit-exact tie-breaking).
pub fn hierarchical_clustering(distances: &Matrix, method: LinkageMethod) -> Result<LinkageTree> {
    if !distances.is_square() {
        return Err(KellyError::InvalidDimension {
            context: "hrp::hierarchical_clustering",
            expected: distances.nrows(),
            actual: distances.ncols(),
        });
    }
    let n = distances.nrows();
    if n == 0 {
        return Err(KellyError::EmptyInput {
            context: "hrp::hierarchical_clustering",
        });
    }
    distances.validate_symmetric(1e-8)?;

    let raw = distances.as_slice();
    for (idx, &v) in raw.iter().enumerate() {
        if v < -1e-12 {
            return Err(KellyError::InvalidParameter {
                name: "distances",
                message: format!("distance matrix entry at {idx} is negative ({v})"),
            });
        }
    }

    if n == 1 {
        return Ok(LinkageTree {
            n_leaves: 1,
            nodes: Vec::new(),
        });
    }

    let mut d = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in (i + 1)..n {
            let v = (0.5 * (raw[i * n + j] + raw[j * n + i])).max(0.0);
            d[i * n + j] = v;
            d[j * n + i] = v;
        }
    }

    let mut slot_id: Vec<usize> = (0..n).collect();
    let mut slot_size: Vec<usize> = vec![1; n];
    let mut active_slots: Vec<usize> = (0..n).collect();
    let mut best_partner: Vec<usize> = vec![usize::MAX; n];
    let mut best_key: Vec<(f64, usize, usize)> = vec![(f64::INFINITY, usize::MAX, usize::MAX); n];
    for s in 0..n {
        let (bp, bk) = rescan_slot_best(s, &active_slots, &slot_id, &d, n);
        best_partner[s] = bp;
        best_key[s] = bk;
    }

    let mut nodes: Vec<DendrogramNode> = Vec::with_capacity(n - 1);

    for step in 0..(n - 1) {
        let m_active = active_slots.len();
        let mut global_best = (f64::INFINITY, usize::MAX, usize::MAX);
        let mut pos_first = 0_usize;
        for (pa, &sa) in active_slots.iter().enumerate() {
            if key_is_better(best_key[sa], global_best) {
                global_best = best_key[sa];
                pos_first = pa;
            }
        }
        let s_first = active_slots[pos_first];
        let s_second = best_partner[s_first];
        let mut pos_second = 0_usize;
        for (idx, &s) in active_slots.iter().enumerate() {
            if s == s_second {
                pos_second = idx;
                break;
            }
        }
        debug_assert!(pos_first < m_active && pos_second < m_active && pos_first != pos_second);

        let (best_pos_a, best_pos_b) = if pos_first < pos_second {
            (pos_first, pos_second)
        } else {
            (pos_second, pos_first)
        };

        let sa = active_slots[best_pos_a];
        let sb = active_slots[best_pos_b];
        let (dab, best_left_id, best_right_id) = global_best;
        let na = slot_size[sa] as f64;
        let nb = slot_size[sb] as f64;
        let new_size = slot_size[sa] + slot_size[sb];
        let nu = new_size as f64;

        nodes.push(DendrogramNode {
            left: best_left_id,
            right: best_right_id,
            distance: dab,
            cluster_size: new_size,
        });

        // Update distances from merged cluster (stored in slot `sa`) to every other active slot `sk`
        for &sk in &active_slots {
            if sk == sa || sk == sb {
                continue;
            }
            let dak = d[sa * n + sk];
            let dbk = d[sb * n + sk];
            let new_dist = match method {
                LinkageMethod::Single => dak.min(dbk),
                LinkageMethod::Complete => dak.max(dbk),
                LinkageMethod::Average => (na * dak + nb * dbk) / nu,
                LinkageMethod::Ward => {
                    let nk = slot_size[sk] as f64;
                    let denom = nu + nk;
                    let d_sq =
                        ((na + nk) * dak * dak + (nb + nk) * dbk * dbk - nk * dab * dab) / denom;
                    d_sq.max(0.0).sqrt()
                }
            };
            d[sa * n + sk] = new_dist;
            d[sk * n + sa] = new_dist;
        }

        slot_id[sa] = n + step;
        slot_size[sa] = new_size;
        active_slots.swap_remove(best_pos_b);

        if active_slots.len() > 1 {
            let new_id = slot_id[sa];
            let (bp_a, bk_a) = rescan_slot_best(sa, &active_slots, &slot_id, &d, n);
            best_partner[sa] = bp_a;
            best_key[sa] = bk_a;

            for &sk in &active_slots {
                if sk == sa {
                    continue;
                }
                if best_partner[sk] == sa || best_partner[sk] == sb {
                    let (bp_k, bk_k) = rescan_slot_best(sk, &active_slots, &slot_id, &d, n);
                    best_partner[sk] = bp_k;
                    best_key[sk] = bk_k;
                } else {
                    let cand = pair_key(d[sk * n + sa], slot_id[sk], new_id);
                    if key_is_better(cand, best_key[sk]) {
                        best_key[sk] = cand;
                        best_partner[sk] = sa;
                    }
                }
            }
        }
    }

    Ok(LinkageTree { n_leaves: n, nodes })
}

/// Extracts the quasi-diagonal leaf ordering permutation from a [`LinkageTree`] in `O(N)`.
pub fn quasi_diagonalize(tree: &LinkageTree) -> Result<Vec<usize>> {
    let n = tree.n_leaves;
    if n == 0 {
        return Err(KellyError::EmptyInput {
            context: "hrp::quasi_diagonalize",
        });
    }
    if tree.nodes.len() != n - 1 {
        return Err(KellyError::InvalidDimension {
            context: "hrp::quasi_diagonalize nodes",
            expected: n - 1,
            actual: tree.nodes.len(),
        });
    }
    if n == 1 {
        return Ok(vec![0]);
    }

    let mut order = Vec::with_capacity(n);
    let mut stack = Vec::with_capacity(n);
    let root = 2 * n - 2;
    stack.push(root);

    while let Some(node_id) = stack.pop() {
        if node_id < n {
            order.push(node_id);
        } else {
            let idx = node_id - n;
            if idx >= tree.nodes.len() {
                return Err(KellyError::InvalidDimension {
                    context: "hrp::quasi_diagonalize node_id",
                    expected: 2 * n - 1,
                    actual: node_id,
                });
            }
            let node = tree.nodes[idx];
            // Push right first so left is popped first (left-before-right DFS)
            stack.push(node.right);
            stack.push(node.left);
        }
    }

    if order.len() != n {
        return Err(KellyError::InvalidParameter {
            name: "linkage_tree",
            message: format!(
                "malformed linkage tree produced {} leaves instead of {n}",
                order.len()
            ),
        });
    }
    Ok(order)
}

struct BisectionWorkspace {
    w_sub: Vec<f64>,
    sub_mat: Vec<f64>,
    chol_l: Vec<f64>,
    ones: Vec<f64>,
    y_scratch: Vec<f64>,
    z_sol: Vec<f64>,
}

impl BisectionWorkspace {
    fn new(n: usize, mode: ClusterVarianceMode) -> Self {
        let cap_mat = if mode == ClusterVarianceMode::MinimumVariance {
            n * n
        } else {
            0
        };
        let cap_vec = if mode == ClusterVarianceMode::MinimumVariance {
            n
        } else {
            0
        };
        Self {
            w_sub: vec![0.0_f64; n],
            sub_mat: vec![0.0_f64; cap_mat],
            chol_l: vec![0.0_f64; cap_mat],
            ones: vec![1.0_f64; cap_vec],
            y_scratch: vec![0.0_f64; cap_vec],
            z_sol: vec![0.0_f64; cap_vec],
        }
    }
}

fn subcluster_variance(
    covariance: &Matrix,
    indices: &[usize],
    mode: ClusterVarianceMode,
    ws: &mut BisectionWorkspace,
) -> Result<f64> {
    let k = indices.len();
    let n = covariance.nrows();
    let cov = covariance.as_slice();

    let var = match mode {
        ClusterVarianceMode::InverseVariance => {
            let w_buf = &mut ws.w_sub[..k];
            let mut sum_inv = NeumaierSum::new();
            for (pos, &idx) in indices.iter().enumerate() {
                let vii = cov[idx * n + idx];
                if !vii.is_finite() || vii <= 0.0 {
                    return Err(KellyError::ZeroVarianceAsset { asset_index: idx });
                }
                let inv = 1.0 / vii;
                w_buf[pos] = inv;
                sum_inv.add(inv);
            }
            let inv_denom = 1.0 / sum_inv.total();
            for v in w_buf.iter_mut() {
                *v *= inv_denom;
            }

            // Symmetric quadratic form exploiting Sigma_{ab} == Sigma_{ba} with 4x unrolled inner reduction
            let mut diag_acc = 0.0_f64;
            let mut off_acc = 0.0_f64;
            for a in 0..k {
                let row_a = &cov[indices[a] * n..(indices[a] + 1) * n];
                let wa = w_buf[a];
                diag_acc += wa * wa * row_a[indices[a]];

                let rem_idx = &indices[a + 1..k];
                let rem_w = &w_buf[a + 1..k];
                let (c_idx, r_idx) = rem_idx.as_chunks::<4>();
                let (c_w, r_w) = rem_w.as_chunks::<4>();
                let mut s0 = 0.0_f64;
                let mut s1 = 0.0_f64;
                let mut s2 = 0.0_f64;
                let mut s3 = 0.0_f64;
                for (ic, wc) in c_idx.iter().zip(c_w.iter()) {
                    s0 += wc[0] * row_a[ic[0]];
                    s1 += wc[1] * row_a[ic[1]];
                    s2 += wc[2] * row_a[ic[2]];
                    s3 += wc[3] * row_a[ic[3]];
                }
                let mut s_rem = 0.0_f64;
                for (&ib, &wb) in r_idx.iter().zip(r_w.iter()) {
                    s_rem += wb * row_a[ib];
                }
                off_acc += wa * (((s0 + s1) + (s2 + s3)) + s_rem);
            }
            diag_acc + 2.0 * off_acc
        }
        ClusterVarianceMode::MinimumVariance => {
            let kk = k * k;
            let sub = &mut ws.sub_mat[..kk];
            for (r, &ri) in indices.iter().enumerate() {
                let src_row = &cov[ri * n..(ri + 1) * n];
                let dst_row = &mut sub[r * k..(r + 1) * k];
                for (c, &cj) in indices.iter().enumerate() {
                    dst_row[c] = src_row[cj];
                }
            }
            let chol_l = &mut ws.chol_l[..kk];
            cholesky_factor_into(sub, chol_l, k)?;
            cholesky_solve_into(
                chol_l,
                k,
                &ws.ones[..k],
                &mut ws.y_scratch[..k],
                &mut ws.z_sol[..k],
            )?;
            let mut sum_z = NeumaierSum::new();
            for &zi in &ws.z_sol[..k] {
                sum_z.add(zi);
            }
            let denom = sum_z.total();
            if !denom.is_finite() || denom <= 0.0 {
                return Err(KellyError::NotPositiveDefinite {
                    context: "hrp::subcluster_variance MinimumVariance",
                    pivot_index: 0,
                    pivot_value: denom,
                });
            }
            1.0 / denom
        }
        ClusterVarianceMode::EqualWeight => {
            let mut diag_acc = 0.0_f64;
            let mut off_acc = 0.0_f64;
            for (a, &ia) in indices.iter().enumerate() {
                let row_a = &cov[ia * n..(ia + 1) * n];
                diag_acc += row_a[ia];
                let (chunks, rem) = indices[a + 1..k].as_chunks::<4>();
                let mut s0 = 0.0_f64;
                let mut s1 = 0.0_f64;
                let mut s2 = 0.0_f64;
                let mut s3 = 0.0_f64;
                for ic in chunks {
                    s0 += row_a[ic[0]];
                    s1 += row_a[ic[1]];
                    s2 += row_a[ic[2]];
                    s3 += row_a[ic[3]];
                }
                let mut s_rem = 0.0_f64;
                for &ib in rem {
                    s_rem += row_a[ib];
                }
                off_acc += ((s0 + s1) + (s2 + s3)) + s_rem;
            }
            let kf = k as f64;
            (diag_acc + 2.0 * off_acc) / (kf * kf)
        }
    };

    if !var.is_finite() || var <= 0.0 {
        return Err(KellyError::NotPositiveDefinite {
            context: "hrp::subcluster_variance",
            pivot_index: indices[0],
            pivot_value: var,
        });
    }
    Ok(var)
}

/// Runs top-down recursive bisection over the quasi-diagonalized leaf ordering `order`,
/// returning portfolio weights mapped back to original asset indices with zero inner-loop allocations.
pub fn recursive_bisection(
    covariance: &Matrix,
    order: &[usize],
    mode: ClusterVarianceMode,
) -> Result<Vec<f64>> {
    if !covariance.is_square() {
        return Err(KellyError::InvalidDimension {
            context: "hrp::recursive_bisection",
            expected: covariance.nrows(),
            actual: covariance.ncols(),
        });
    }
    let n = covariance.nrows();
    if n == 0 {
        return Err(KellyError::EmptyInput {
            context: "hrp::recursive_bisection",
        });
    }
    if order.len() != n {
        return Err(KellyError::InvalidDimension {
            context: "hrp::recursive_bisection order",
            expected: n,
            actual: order.len(),
        });
    }

    // Validate permutation of 0..N
    let mut seen = vec![false; n];
    for &idx in order {
        if idx >= n {
            return Err(KellyError::InvalidDimension {
                context: "hrp::recursive_bisection order element",
                expected: n,
                actual: idx,
            });
        }
        if seen[idx] {
            return Err(KellyError::InvalidParameter {
                name: "order",
                message: format!("duplicate asset index {idx} in seriation order"),
            });
        }
        seen[idx] = true;
    }

    if n == 1 {
        let v0 = covariance.as_slice()[0];
        if !v0.is_finite() || v0 <= 0.0 {
            return Err(KellyError::ZeroVarianceAsset { asset_index: 0 });
        }
        return Ok(vec![1.0]);
    }

    let mut weights = vec![1.0_f64; n];
    let mut ws = BisectionWorkspace::new(n, mode);
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(n);
    ranges.push((0, n));

    while let Some((start, end)) = ranges.pop() {
        let len = end - start;
        if len <= 1 {
            continue;
        }
        let mid = start + len / 2;
        let left = &order[start..mid];
        let right = &order[mid..end];

        let var_l = subcluster_variance(covariance, left, mode, &mut ws)?;
        let var_r = subcluster_variance(covariance, right, mode, &mut ws)?;
        let inv_sum = 1.0 / (var_l + var_r);
        let alpha = var_r * inv_sum;
        let one_minus_alpha = var_l * inv_sum;

        for &idx in left {
            weights[idx] *= alpha;
        }
        for &idx in right {
            weights[idx] *= one_minus_alpha;
        }

        if end - mid > 1 {
            ranges.push((mid, end));
        }
        if mid - start > 1 {
            ranges.push((start, mid));
        }
    }

    Ok(weights)
}

/// Runs the complete Hierarchical Risk Parity pipeline (distance, clustering,
/// quasi-diagonalization, recursive bisection, and risk contribution diagnostics).
pub fn solve_hrp(covariance: &Matrix, config: &HrpConfig) -> Result<HrpResult> {
    solve_hrp_parallel(covariance, config, Some(1))
}

/// Runs the complete Hierarchical Risk Parity pipeline using up to `n_threads` worker
/// threads via `std::thread::scope` for high-dimensional distance computation.
/// Produces bit-exact results identical to [`solve_hrp`].
pub fn solve_hrp_parallel(
    covariance: &Matrix,
    config: &HrpConfig,
    n_threads: Option<usize>,
) -> Result<HrpResult> {
    if !covariance.is_square() {
        return Err(KellyError::InvalidDimension {
            context: "hrp::solve_hrp",
            expected: covariance.nrows(),
            actual: covariance.ncols(),
        });
    }
    let n = covariance.nrows();
    if n == 0 {
        return Err(KellyError::EmptyInput {
            context: "hrp::solve_hrp",
        });
    }
    covariance.validate_symmetric(config.symmetry_tol)?;
    let sym_cov = covariance.symmetrize()?;

    let (corr, _vols) = covariance_to_correlation(&sym_cov)?;
    let dist = correlation_distance_matrix_parallel(&corr, config.distance_metric, n_threads)?;
    let linkage_tree = hierarchical_clustering(&dist, config.linkage)?;
    let seriation_order = quasi_diagonalize(&linkage_tree)?;
    let weights = recursive_bisection(&sym_cov, &seriation_order, config.cluster_variance)?;
    let decomp = risk_contributions(&sym_cov, &weights)?;

    Ok(HrpResult {
        weights,
        seriation_order,
        linkage_tree,
        portfolio_volatility: decomp.portfolio_volatility,
        risk_contributions: decomp.risk_contributions,
        relative_risk_contributions: decomp.relative_risk_contributions,
    })
}
