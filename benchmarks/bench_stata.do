* Independent StataNow 19.5 SE reference oracle & benchmark for kelly-rs (Stage 5b).
*
* Uses ONLY standard built-in Stata commands + compiled Mata (zero SSC packages).
* Implements the exact specification in docs/MATH_SPEC.md and benchmarks/bench_python.py:
*   - Sample covariance (ddof = 1)
*   - Ledoit & Wolf (2004b) constant-correlation shrinkage (ddof = 1)
*   - Equal Risk Contribution (Spinu 2013 log-barrier: Hybrid 5-sweep CCD + Damped Newton)
*   - Hierarchical Risk Parity (single & Ward linkage, Eq. 2 distance-of-distances,
*     canonical left-before-right DFS seriation, O(N^2) IVP recursive bisection)
*   - Multi-asset Fractional Kelly (quadratic & exact empirical CRRA on long-only simplex
*     via Bertsekas / reduced-KKT Projected Newton with Armijo + BB safeguard)
*   - Purged rolling walk-forward ERC backtest (LW-CC, drift, 5 bps TC, Sharpe & MDD)
*
* Writes clean valid JSON to benchmarks/stata_results.json via Stata `file write`.

clear all
set more off
set seed 42
timer clear

mata:
mata set matastrict on

struct PanelData {
    real matrix returns
    real colvector rf
    real scalar has_rf
    real scalar t_obs
    real scalar n_assets
}

struct CovResult {
    real colvector mu
    real matrix cov
    real scalar shrinkage
}

struct ErcResult {
    real colvector weights
    real scalar portfolio_volatility
    real scalar max_rc_error
    real scalar grad_norm_inf
    real scalar iterations
    real scalar converged
}

struct HrpResult {
    real colvector weights
    real colvector seriation_order
    real scalar portfolio_volatility
}

struct KellyResult {
    real colvector weights
    real scalar expected_log_growth
    real scalar quadratic_log_growth
    real scalar portfolio_volatility
    real scalar kkt_residual
    real scalar iterations
    real scalar converged
}

struct WfResult {
    real scalar n_folds
    real scalar n_oos_periods
    real scalar annualized_sharpe
    real scalar max_drawdown
}

struct BenchStageResult {
    real colvector stage_ms
    real scalar lw_shrinkage_intensity
    real scalar erc_portfolio_volatility
    real scalar erc_max_rc_error
    real scalar erc_iterations
    real scalar hrp_single_volatility
    real scalar hrp_ward_volatility
    real scalar kelly_quadratic_log_growth
    real scalar kelly_quadratic_kkt_residual
    real scalar kelly_empirical_log_growth
    real scalar kelly_empirical_kkt_residual
    real scalar walk_forward_folds
    real scalar walk_forward_annualized_sharpe
    real scalar walk_forward_max_drawdown
}

string scalar json_num(real scalar x)
{
    string scalar s
    if (missing(x)) {
        return("null")
    }
    if (x == 0) {
        return("0")
    }
    s = strtrim(strofreal(x, "%26.16e"))
    return(s)
}

string scalar json_int(real scalar x)
{
    if (missing(x)) {
        return("null")
    }
    return(strtrim(strofreal(round(x), "%18.0f")))
}

string scalar json_vec(real rowvector v)
{
    string scalar out
    real scalar i, n
    n = cols(v)
    if (n == 0) {
        return("[]")
    }
    out = "["
    for (i = 1; i <= n; i++) {
        if (i > 1) out = out + ", "
        out = out + json_num(v[i])
    }
    out = out + "]"
    return(out)
}

real matrix clamp_scalar_mat(real matrix M, real scalar lo, real scalar hi)
{
    real matrix R
    R = M
    if (any(R :< lo)) R = (R :>= lo) :* R + (R :< lo) :* lo
    if (any(R :> hi)) R = (R :<= hi) :* R + (R :> hi) :* hi
    return(R)
}

real colvector clamp_bounds_vec(real colvector z, real colvector lo, real colvector hi)
{
    real colvector R, m_lo, m_hi
    R = z
    m_lo = (R :< lo)
    if (any(m_lo)) R = (!m_lo) :* R + m_lo :* lo
    m_hi = (R :> hi)
    if (any(m_hi)) R = (!m_hi) :* R + m_hi :* hi
    return(R)
}

struct PanelData scalar load_panel_stata()
{
    struct PanelData scalar p
    real scalar k, j, date_idx, rf_idx
    string scalar nm
    real rowvector asset_idx
    real matrix raw
    real colvector rf_raw, keep_mask

    k = st_nvar()
    date_idx = 0
    rf_idx = 0
    for (j = 1; j <= k; j++) {
        nm = strtrim(strlower(st_varname(j)))
        if (date_idx == 0 & (nm == "date" | nm == "obs_date" | nm == "timestamp" | ///
            nm == "time" | nm == "period" | nm == "t" | nm == "index")) {
            date_idx = j
        }
        else if (rf_idx == 0 & (nm == "rf" | nm == "risk_free" | nm == "risk_free_rate")) {
            rf_idx = j
        }
    }

    asset_idx = J(1, 0, .)
    for (j = 1; j <= k; j++) {
        if (j != date_idx & j != rf_idx & !st_isstrvar(j)) {
            asset_idx = (asset_idx, j)
        }
    }

    raw = st_data(., asset_idx)
    if (rf_idx > 0 & !st_isstrvar(rf_idx)) {
        rf_raw = st_data(., rf_idx)
        p.has_rf = 1
    }
    else {
        rf_raw = J(rows(raw), 1, 0)
        p.has_rf = 0
    }

    if (hasmissing(raw) | (p.has_rf & hasmissing(rf_raw))) {
        keep_mask = (rowmissing(raw) :== 0)
        if (p.has_rf) {
            keep_mask = keep_mask :& (rowmissing(rf_raw) :== 0)
        }
        raw = select(raw, keep_mask)
        if (p.has_rf) {
            rf_raw = select(rf_raw, keep_mask)
        }
    }

    p.returns = raw
    p.rf = rf_raw
    p.t_obs = rows(raw)
    p.n_assets = cols(raw)
    return(p)
}

struct CovResult scalar est_sample_cov(real matrix R, real scalar ddof)
{
    struct CovResult scalar res
    real scalar t_obs
    real rowvector m_row
    real matrix X, S

    t_obs = rows(R)
    m_row = mean(R)
    X = R :- m_row
    S = cross(X, X) :/ (t_obs - ddof)
    S = 0.5 * (S + S')
    res.mu = m_row'
    res.cov = S
    res.shrinkage = .
    return(res)
}

struct CovResult scalar est_lw_constant_corr(real matrix R, real scalar ddof)
{
    struct CovResult scalar res
    real scalar t_obs, n, t_div, r_bar, gamma_hat, c_factor, pi_hat, rho_hat, kappa_hat, delta
    real rowvector m_row
    real colvector d, s_sqrt
    real matrix X, S, corr, target, Y, Z, pi_mat, theta_ii_ij, ratio, term, cov_mat

    t_obs = rows(R)
    n = cols(R)
    t_div = t_obs - ddof
    m_row = mean(R)
    X = R :- m_row
    S = cross(X, X) :/ t_div
    S = 0.5 * (S + S')

    if (n == 1) {
        res.mu = m_row'
        res.cov = S
        res.shrinkage = 0
        return(res)
    }

    d = diagonal(S)
    s_sqrt = sqrt(d)
    corr = clamp_scalar_mat(S :/ (s_sqrt * s_sqrt'), -1, 1)
    _diag(corr, J(n, 1, 1))
    r_bar = (sum(corr) - n) / (n * (n - 1))

    target = r_bar * (s_sqrt * s_sqrt')
    _diag(target, d)
    gamma_hat = sum((target - S) :^ 2)

    Y = X :* X
    Z = Y :* X
    c_factor = 2.0 - t_obs / t_div
    pi_mat = cross(Y, Y) :/ t_div - c_factor * (S :* S)
    if (any(pi_mat :< 0)) pi_mat = (pi_mat :> 0) :* pi_mat
    pi_hat = sum(pi_mat)

    theta_ii_ij = cross(Z, X) :/ t_div - c_factor * (d :* S)
    ratio = (1 :/ s_sqrt) * s_sqrt'
    term = ratio :* theta_ii_ij + (1 :/ ratio) :* theta_ii_ij'
    _diag(term, J(n, 1, 0))
    rho_hat = trace(pi_mat) + 0.5 * r_bar * sum(term)

    if (gamma_hat <= 0) {
        delta = 0
    }
    else {
        kappa_hat = (pi_hat - rho_hat) / gamma_hat
        delta = kappa_hat / t_div
        if (delta < 0) delta = 0
        if (delta > 1) delta = 1
    }

    cov_mat = delta * target + (1.0 - delta) * S
    cov_mat = 0.5 * (cov_mat + cov_mat')
    res.mu = m_row'
    res.cov = cov_mat
    res.shrinkage = delta
    return(res)
}

real matrix factor_spd_cholesky(real matrix A)
{
    real matrix L, A_reg
    real scalar n, max_d, scale, i
    real rowvector ridges

    L = cholesky(A)
    if (!hasmissing(L)) {
        return(L)
    }
    n = rows(A)
    max_d = max(abs(diagonal(A)))
    scale = (max_d > 1 ? max_d : 1)
    ridges = (1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2)
    for (i = 1; i <= cols(ridges); i++) {
        A_reg = A
        _diag(A_reg, diagonal(A) :+ (ridges[i] * scale))
        L = cholesky(A_reg)
        if (!hasmissing(L)) {
            return(L)
        }
    }
    return(L)
}

real colvector solve_lin_spd(real matrix A, real colvector b)
{
    real matrix L, A_reg
    real scalar n, max_d, scale
    L = factor_spd_cholesky(A)
    if (!hasmissing(L)) {
        return(solveupper(L', solvelower(L, b)))
    }
    n = rows(A)
    max_d = max(abs(diagonal(A)))
    scale = (max_d > 1 ? max_d : 1)
    A_reg = A
    _diag(A_reg, diagonal(A) :+ (1e-6 * scale))
    return(lusolve(A_reg, b))
}

struct ErcResult scalar solve_erc_mata(real matrix cov_mat, real scalar rc_tol, real scalar grad_tol)
{
    struct ErcResult scalar res
    real matrix sigma, H
    real colvector b, v, y, u, g, dy, s_dy, yt, ut, neg_idx, w, sw
    real scalar n, iters, done, sweep, i, sii, ci, disc, y_new, delta
    real scalar denom, rc_err, g_inf, rel_g, q_cur, phi_cur, nit, dir_d
    real scalar q1, q2, alpha, max_a, accepted, ls, q_t, phi_t, denom_t, rc_t, rel_g_t
    real scalar var_p

    sigma = 0.5 * (cov_mat + cov_mat')
    n = rows(sigma)
    if (n == 1) {
        res.weights = J(1, 1, 1)
        res.portfolio_volatility = sqrt(sigma[1, 1])
        res.max_rc_error = 0
        res.grad_norm_inf = 0
        res.iterations = 0
        res.converged = 1
        return(res)
    }

    b = J(n, 1, 1.0 / n)
    v = sqrt(b :/ diagonal(sigma))
    y = v / sqrt(v' * sigma * v)

    u = sigma * y
    iters = 0
    done = 0

    // 5 sweeps of O(N^2) Cyclical Coordinate Descent (Griveau-Billion et al. 2013)
    for (sweep = 1; sweep <= 5; sweep++) {
        for (i = 1; i <= n; i++) {
            sii = sigma[i, i]
            ci = u[i] - sii * y[i]
            disc = sqrt(ci * ci + 4.0 * sii * b[i])
            y_new = (ci <= 0 ? (-ci + disc) / (2.0 * sii) : (2.0 * b[i]) / (ci + disc))
            delta = y_new - y[i]
            if (delta != 0) {
                y[i] = y_new
                u = u + delta * sigma[, i]
            }
        }
        iters = iters + 1
        denom = y' * u
        rc_err = max(abs((y :* u) / denom - b))
        g_inf = max(abs(u - b :/ y))
        rel_g = g_inf / max((1e-15, max(abs(u))))
        if (rc_err <= rc_tol & rel_g <= grad_tol) {
            u = sigma * y
            denom = y' * u
            rc_err = max(abs((y :* u) / denom - b))
            g_inf = max(abs(u - b :/ y))
            rel_g = g_inf / max((1e-15, max(abs(u))))
            if (rc_err <= rc_tol & rel_g <= grad_tol) {
                done = 1
                break
            }
        }
    }

    // Damped Newton with Cholesky solves and fraction-to-the-boundary Armijo search
    if (!done) {
        u = sigma * y
        q_cur = y' * u
        phi_cur = 0.5 * q_cur - sum(b :* ln(y))
        for (nit = 1; nit <= 2000; nit++) {
            g = u - b :/ y
            denom = y' * u
            rc_err = max(abs((y :* u) / denom - b))
            g_inf = max(abs(g))
            rel_g = g_inf / max((1e-15, max(abs(u))))
            if (rc_err <= rc_tol & rel_g <= grad_tol) {
                done = 1
                break
            }

            H = sigma
            _diag(H, diagonal(sigma) + b :/ (y :* y))
            dy = solve_lin_spd(H, -g)
            dir_d = g' * dy
            if (missing(dir_d) | dir_d >= 0) {
                break
            }

            s_dy = sigma * dy
            q1 = dy' * u
            q2 = dy' * s_dy

            alpha = 1.0
            neg_idx = selectindex(dy :< 0)
            if (rows(neg_idx) > 0) {
                max_a = 0.99 * min(-y[neg_idx] :/ dy[neg_idx])
                if (max_a < alpha) alpha = max_a
            }

            accepted = 0
            for (ls = 1; ls <= 60; ls++) {
                yt = y + alpha * dy
                if (all(yt :> 0)) {
                    q_t = q_cur + alpha * (2.0 * q1 + alpha * q2)
                    phi_t = 0.5 * q_t - sum(b :* ln(yt))
                    ut = u + alpha * s_dy
                    denom_t = yt' * ut
                    rc_t = max(abs((yt :* ut) / denom_t - b))
                    rel_g_t = max(abs(ut - b :/ yt)) / max((1e-15, max(abs(ut))))
                    if (phi_t <= phi_cur + 1e-4 * alpha * dir_d | ///
                        (phi_t <= phi_cur + 1e-14 * (1 + abs(phi_cur)) & max((rc_t, rel_g_t)) < max((rc_err, rel_g)))) {
                        y = yt
                        u = ut
                        q_cur = q_t
                        phi_cur = phi_t
                        accepted = 1
                        break
                    }
                }
                alpha = alpha * 0.5
            }
            iters = iters + 1
            if (!accepted) {
                for (i = 1; i <= n; i++) {
                    sii = sigma[i, i]
                    ci = u[i] - sii * y[i]
                    disc = sqrt(ci * ci + 4.0 * sii * b[i])
                    y_new = (ci <= 0 ? (-ci + disc) / (2.0 * sii) : (2.0 * b[i]) / (ci + disc))
                    delta = y_new - y[i]
                    if (delta != 0) {
                        y[i] = y_new
                        u = u + delta * sigma[, i]
                    }
                }
                u = sigma * y
                q_cur = y' * u
                phi_cur = 0.5 * q_cur - sum(b :* ln(y))
            }
            else if (mod(nit, 10) == 0) {
                u = sigma * y
                q_cur = y' * u
            }
        }
    }

    w = y / sum(y)
    sw = sigma * w
    var_p = w' * sw
    res.weights = w
    res.portfolio_volatility = sqrt(max((0, var_p)))
    res.max_rc_error = max(abs((w :* sw) / var_p - b))
    res.grad_norm_inf = max(abs((sigma * y) - b :/ y))
    res.iterations = iters
    res.converged = done
    return(res)
}

void hrp_rescan_slot(
    real scalar sa,
    real matrix D,
    real colvector slot_id,
    real colvector best_partner,
    real colvector best_dist,
    real colvector best_l,
    real colvector best_r
)
{
    real scalar min_d, id_a, id_b, l_i, r_i, sb, best_sb, bl, br, k
    real colvector cands

    min_d = min(D[, sa])
    cands = selectindex(D[, sa] :== min_d)
    id_a = slot_id[sa]
    best_sb = 0
    bl = .
    br = .
    for (k = 1; k <= rows(cands); k++) {
        sb = cands[k]
        id_b = slot_id[sb]
        if (id_a < id_b) {
            l_i = id_a
            r_i = id_b
        }
        else {
            l_i = id_b
            r_i = id_a
        }
        if (best_sb == 0 | l_i < bl | (l_i == bl & r_i < br)) {
            best_sb = sb
            bl = l_i
            br = r_i
        }
    }
    best_partner[sa] = best_sb
    best_dist[sa] = min_d
    best_l[sa] = bl
    best_r[sa] = br
}

struct HrpResult scalar solve_hrp_mata(real matrix cov_mat, string scalar linkage_method, string scalar metric)
{
    struct HrpResult scalar res
    real matrix sigma, corr, d_sq, base_dist, D, diff, cov_l, cov_r
    real colvector vols, slot_id, slot_size, active, best_partner, best_dist, best_l, best_r
    real colvector node_left, node_right, act, cands, others, d_ak, d_bk, nk, d_new
    real colvector stack, order_idx, weights, ivp_l, ivp_r, left_idx, right_idx
    real colvector rng_start, rng_end
    real rowvector row_d
    real scalar n, i, step, g_min, sa, sb, bl, br, l_i, r_i, k, sk
    real scalar na, nb, new_size, nu, new_id, id_k, sp, cid, m_idx
    real scalar q_top, s_pos, e_pos, len_c, mid_pos, var_l, var_r, alpha

    sigma = 0.5 * (cov_mat + cov_mat')
    n = rows(sigma)
    if (n == 1) {
        res.weights = J(1, 1, 1)
        res.seriation_order = J(1, 1, 0)
        res.portfolio_volatility = sqrt(sigma[1, 1])
        return(res)
    }

    vols = sqrt(diagonal(sigma))
    corr = clamp_scalar_mat(sigma :/ (vols * vols'), -1, 1)
    _diag(corr, J(n, 1, 1))
    d_sq = 0.5 * (1.0 :- corr)
    if (any(d_sq :< 0)) d_sq = (d_sq :> 0) :* d_sq
    base_dist = sqrt(d_sq)
    _diag(base_dist, J(n, 1, 0))

    if (metric == "euclidean") {
        D = J(n, n, 0)
        for (i = 1; i < n; i++) {
            diff = base_dist[, (i + 1)..n] :- base_dist[, i]
            row_d = sqrt(colsum(diff :* diff))
            D[i, (i + 1)..n] = row_d
            D[(i + 1)..n, i] = row_d'
        }
    }
    else {
        D = base_dist
    }
    _diag(D, J(n, 1, .))

    slot_id = (0::(n - 1))
    slot_size = J(n, 1, 1)
    active = J(n, 1, 1)
    best_partner = J(n, 1, 0)
    best_dist = J(n, 1, .)
    best_l = J(n, 1, 0)
    best_r = J(n, 1, 0)
    for (i = 1; i <= n; i++) {
        hrp_rescan_slot(i, D, slot_id, best_partner, best_dist, best_l, best_r)
    }

    node_left = J(n - 1, 1, 0)
    node_right = J(n - 1, 1, 0)

    for (step = 1; step <= n - 1; step++) {
        act = selectindex(active)
        g_min = min(best_dist[act])
        cands = selectindex(active :& (best_dist :== g_min))

        sa = cands[1]
        bl = best_l[sa]
        br = best_r[sa]
        for (k = 2; k <= rows(cands); k++) {
            sk = cands[k]
            l_i = best_l[sk]
            r_i = best_r[sk]
            if (l_i < bl | (l_i == bl & r_i < br)) {
                sa = sk
                bl = l_i
                br = r_i
            }
        }
        sb = best_partner[sa]

        if (sb < sa) {
            k = sa
            sa = sb
            sb = k
        }

        node_left[step] = bl
        node_right[step] = br

        na = slot_size[sa]
        nb = slot_size[sb]
        new_size = na + nb
        nu = new_size

        others = selectindex(active :& ((1::n) :!= sa) :& ((1::n) :!= sb))
        if (rows(others) > 0) {
            d_ak = D[others, sa]
            d_bk = D[others, sb]
            if (linkage_method == "single") {
                d_new = rowmin((d_ak, d_bk))
            }
            else if (linkage_method == "complete") {
                d_new = rowmax((d_ak, d_bk))
            }
            else if (linkage_method == "average") {
                d_new = (na * d_ak + nb * d_bk) / nu
            }
            else {
                nk = slot_size[others]
                d_new = ((na :+ nk) :* (d_ak :* d_ak) :+ (nb :+ nk) :* (d_bk :* d_bk) :- nk :* (g_min * g_min)) :/ (nu :+ nk)
                if (any(d_new :< 0)) d_new = (d_new :> 0) :* d_new
                d_new = sqrt(d_new)
            }
            D[others, sa] = d_new
            D[sa, others] = d_new'
        }

        new_id = n + step - 1
        slot_id[sa] = new_id
        slot_size[sa] = new_size
        active[sb] = 0
        D[sb, .] = J(1, n, .)
        D[., sb] = J(n, 1, .)
        D[sa, sa] = .

        if (rows(others) > 0) {
            hrp_rescan_slot(sa, D, slot_id, best_partner, best_dist, best_l, best_r)
            for (k = 1; k <= rows(others); k++) {
                sk = others[k]
                if (best_partner[sk] == sa | best_partner[sk] == sb) {
                    hrp_rescan_slot(sk, D, slot_id, best_partner, best_dist, best_l, best_r)
                }
                else {
                    id_k = slot_id[sk]
                    if (id_k < new_id) {
                        l_i = id_k
                        r_i = new_id
                    }
                    else {
                        l_i = new_id
                        r_i = id_k
                    }
                    if (D[sk, sa] < best_dist[sk] | (D[sk, sa] == best_dist[sk] & (l_i < best_l[sk] | (l_i == best_l[sk] & r_i < best_r[sk])))) {
                        best_dist[sk] = D[sk, sa]
                        best_partner[sk] = sa
                        best_l[sk] = l_i
                        best_r[sk] = r_i
                    }
                }
            }
        }
    }

    // Canonical left-before-right DFS seriation (MATH_SPEC Sec 4.2)
    stack = J(2 * n, 1, 0)
    sp = 1
    stack[1] = 2 * n - 2
    order_idx = J(n, 1, 0)
    k = 0
    while (sp > 0) {
        cid = stack[sp]
        sp = sp - 1
        if (cid < n) {
            k = k + 1
            order_idx[k] = cid + 1
        }
        else {
            m_idx = cid - n + 1
            sp = sp + 1
            stack[sp] = node_right[m_idx]
            sp = sp + 1
            stack[sp] = node_left[m_idx]
        }
    }

    // O(N^2) recursive bisection with inverse-variance subcluster weights
    weights = J(n, 1, 1.0)
    rng_start = J(2 * n, 1, 0)
    rng_end = J(2 * n, 1, 0)
    q_top = 1
    rng_start[1] = 1
    rng_end[1] = n

    while (q_top > 0) {
        s_pos = rng_start[q_top]
        e_pos = rng_end[q_top]
        q_top = q_top - 1
        len_c = e_pos - s_pos + 1
        if (len_c <= 1) continue

        mid_pos = s_pos + floor(len_c / 2) - 1
        left_idx = order_idx[s_pos..mid_pos]
        right_idx = order_idx[(mid_pos + 1)..e_pos]

        cov_l = sigma[left_idx, left_idx]
        ivp_l = 1.0 :/ diagonal(cov_l)
        ivp_l = ivp_l / sum(ivp_l)
        var_l = ivp_l' * cov_l * ivp_l

        cov_r = sigma[right_idx, right_idx]
        ivp_r = 1.0 :/ diagonal(cov_r)
        ivp_r = ivp_r / sum(ivp_r)
        var_r = ivp_r' * cov_r * ivp_r

        alpha = var_r / (var_l + var_r)
        weights[left_idx] = weights[left_idx] * alpha
        weights[right_idx] = weights[right_idx] * (1.0 - alpha)

        if (e_pos - mid_pos > 1) {
            q_top = q_top + 1
            rng_start[q_top] = mid_pos + 1
            rng_end[q_top] = e_pos
        }
        if (mid_pos - s_pos + 1 > 1) {
            q_top = q_top + 1
            rng_start[q_top] = s_pos
            rng_end[q_top] = mid_pos
        }
    }

    res.weights = weights
    res.seriation_order = order_idx :- 1
    res.portfolio_volatility = sqrt(max((0, weights' * sigma * weights)))
    return(res)
}

real colvector project_box_simplex_with_lam(
    real colvector z,
    real colvector lo,
    real colvector hi,
    real scalar target,
    real scalar lam_out
)
{
    real scalar low_lam, high_lam, mid, val, lam, it, eps

    low_lam = min(z - hi)
    high_lam = max(z - lo)
    eps = epsilon(1)
    for (it = 1; it <= 100; it++) {
        mid = 0.5 * (low_lam + high_lam)
        val = sum(clamp_bounds_vec(z :- mid, lo, hi)) - target
        if (val > 0) {
            low_lam = mid
        }
        else {
            high_lam = mid
        }
        if (high_lam - low_lam <= 4.0 * eps * max((abs(mid), 1e-30))) break
    }
    lam = 0.5 * (low_lam + high_lam)
    lam_out = lam
    return(clamp_bounds_vec(z :- lam, lo, hi))
}

real colvector project_box_simplex(
    real colvector z,
    real colvector lo,
    real colvector hi,
    real scalar target
)
{
    real scalar lam_unused
    lam_unused = 0
    return(project_box_simplex_with_lam(z, lo, hi, target, lam_unused))
}

struct KellyResult scalar solve_kelly_quadratic_mata(
    real colvector mu,
    real matrix cov_mat,
    real scalar fraction,
    real scalar rf_rate,
    real scalar kkt_tol
)
{
    struct KellyResult scalar res
    real matrix sigma, H_const, Hf, L
    real colvector mu_ex, lo, hi, w, sw, g, w_pg, diff_v, interior, gt, free
    real colvector u, v, d, step_f, wt, s_vec, prev_w, prev_g, w_next, sw_t, gt_chk
    real scalar n, inv_k, it, f_cur, r_inf, eps_k, nu_hat, sv, d_nu, lam_proj
    real scalar have_dir, stepped, alpha, ls, directional, ft, rt
    real scalar sy, ss, gamma_bb, avg_diag, step_len, has_prev, iters, last_kkt, var_p, p_mean

    n = rows(mu)
    sigma = 0.5 * (cov_mat + cov_mat')
    mu_ex = mu :- rf_rate
    inv_k = 1.0 / fraction

    if (n == 1) {
        w = J(1, 1, 1)
        p_mean = rf_rate + mu_ex[1]
        var_p = max((0, sigma[1, 1]))
        res.weights = w
        res.expected_log_growth = p_mean - 0.5 * var_p
        res.quadratic_log_growth = res.expected_log_growth
        res.portfolio_volatility = sqrt(var_p)
        res.kkt_residual = 0
        res.iterations = 0
        res.converged = 1
        return(res)
    }

    lo = J(n, 1, 0)
    hi = J(n, 1, 1)
    w = J(n, 1, 1.0 / n)
    H_const = inv_k * sigma
    has_prev = 0
    prev_w = w
    prev_g = J(n, 1, 0)
    last_kkt = .
    iters = 0
    lam_proj = 0

    for (it = 0; it <= 500; it++) {
        sw = sigma * w
        f_cur = -rf_rate - (w' * mu_ex) + 0.5 * inv_k * (w' * sw)
        g = inv_k * sw - mu_ex
        w_pg = project_box_simplex_with_lam(w - g, lo, hi, 1.0, lam_proj)
        diff_v = w - w_pg
        r_inf = max(abs(diff_v))
        last_kkt = r_inf
        if (r_inf <= kkt_tol) {
            iters = it
            break
        }
        if (it == 500) {
            iters = 500
            break
        }
        iters = it + 1

        eps_k = min((1e-8, sqrt(sum(diff_v :* diff_v))))
        interior = selectindex((w :> (lo :+ eps_k)) :& (w :< (hi :- eps_k)))
        nu_hat = (rows(interior) > 0 ? -mean(g[interior]) : lam_proj)
        gt = g :+ nu_hat
        free = selectindex(!(((w :<= (lo :+ eps_k)) :& (gt :> 0)) :| ((w :>= (hi :- eps_k)) :& (gt :< 0))))

        d = J(n, 1, 0)
        have_dir = 0
        if (rows(free) >= 2) {
            Hf = H_const[free, free]
            L = factor_spd_cholesky(Hf)
            if (!hasmissing(L)) {
                u = solveupper(L', solvelower(L, g[free]))
                v = solveupper(L', solvelower(L, J(rows(free), 1, 1)))
                sv = sum(v)
                if (sv > 0 & !missing(sv)) {
                    d_nu = -sum(u) / sv
                    step_f = -(u + d_nu * v)
                    d[free] = step_f
                    have_dir = (max(abs(step_f)) > 1e-14)
                }
            }
        }

        stepped = 0
        w_next = w
        if (have_dir) {
            alpha = 1.0
            for (ls = 1; ls <= 50; ls++) {
                wt = project_box_simplex(w + alpha * d, lo, hi, 1.0)
                s_vec = wt - w
                directional = g' * s_vec
                if (max(abs(s_vec)) > 0 & directional < 0) {
                    sw_t = sigma * wt
                    ft = -rf_rate - (wt' * mu_ex) + 0.5 * inv_k * (wt' * sw_t)
                    if (!missing(ft)) {
                        if (ft <= f_cur + 1e-4 * directional) {
                            w_next = wt
                            stepped = 1
                            break
                        }
                        if (ft <= f_cur + 1e-14 * (1.0 + abs(f_cur))) {
                            gt_chk = inv_k * sw_t - mu_ex
                            rt = max(abs(wt - project_box_simplex(wt - gt_chk, lo, hi, 1.0)))
                            if (rt <= kkt_tol | rt < 0.95 * r_inf) {
                                w_next = wt
                                stepped = 1
                                break
                            }
                        }
                    }
                }
                alpha = alpha * 0.5
            }
        }

        if (!stepped) {
            if (has_prev) {
                sw_t = w - prev_w
                gt_chk = g - prev_g
                sy = sw_t' * gt_chk
                ss = sw_t' * sw_t
                gamma_bb = (sy > 1e-18 & ss > 0 ? min((1e6, max((1e-8, ss / sy)))) : 1.0)
            }
            else {
                avg_diag = max((mean(diagonal(H_const)), 1e-8))
                gamma_bb = min((1e6, max((1e-8, 1.0 / avg_diag))))
            }
            step_len = gamma_bb
            for (ls = 1; ls <= 60; ls++) {
                wt = project_box_simplex(w - step_len * g, lo, hi, 1.0)
                s_vec = wt - w
                directional = g' * s_vec
                if (max(abs(s_vec)) > 0 & directional < 0) {
                    ft = -rf_rate - (wt' * mu_ex) + 0.5 * inv_k * (wt' * sigma * wt)
                    if (!missing(ft) & ft <= f_cur + 1e-4 * directional) {
                        w_next = wt
                        stepped = 1
                        break
                    }
                }
                step_len = step_len * 0.5
            }
        }

        if (!stepped) break
        prev_w = w
        prev_g = g
        has_prev = 1
        w = w_next
    }

    p_mean = rf_rate + (w' * mu_ex)
    var_p = max((0, w' * sigma * w))
    res.weights = w
    res.expected_log_growth = p_mean - 0.5 * var_p
    res.quadratic_log_growth = res.expected_log_growth
    res.portfolio_volatility = sqrt(var_p)
    res.kkt_residual = last_kkt
    res.iterations = iters
    res.converged = (last_kkt <= kkt_tol)
    return(res)
}

struct KellyResult scalar solve_kelly_empirical_mata(
    real matrix R,
    real colvector rf,
    real scalar has_rf,
    real scalar fraction,
    real scalar default_rf,
    real scalar kkt_tol
)
{
    struct KellyResult scalar res
    struct CovResult scalar s_est
    real matrix ex_ret, ex_f, Hf, L
    real colvector rf_vec, lo, hi, w, x_v, s, l1p, inv_s, g_coef, h_coef, s_ng, g
    real colvector w_pg, diff_v, interior, gt, free, u, v, d, step_f, wt, s_vec
    real colvector xt, st, l1p_t, g_coef_t, gt_chk, prev_w, prev_g, w_next, h_diag
    real scalar t_obs, n, gamma, is_log, inv_t, it, f_cur, r_inf, eps_k, nu_hat, lam_proj
    real scalar sv, d_nu, have_dir, stepped, alpha, ls, directional, ft, rt
    real scalar has_prev, sy, ss, gamma_bb, avg_diag, step_len, iters, last_kkt
    real scalar exp_log_g, avg_rf, p_mean, var_p

    t_obs = rows(R)
    n = cols(R)
    rf_vec = (has_rf ? rf : J(t_obs, 1, default_rf))
    ex_ret = R :- rf_vec
    gamma = 1.0 / fraction
    is_log = (abs(gamma - 1.0) <= 1e-12)
    inv_t = 1.0 / t_obs

    lo = J(n, 1, 0)
    hi = J(n, 1, 1)
    w = J(n, 1, 1.0 / n)

    if (n == 1) {
        x_v = rf_vec :+ (ex_ret * w)
        exp_log_g = mean(ln1p(x_v))
        s_est = est_sample_cov(R, 1)
        avg_rf = mean(rf_vec)
        p_mean = avg_rf + (w' * (s_est.mu :- avg_rf))
        var_p = max((0, w' * s_est.cov * w))
        res.weights = w
        res.expected_log_growth = exp_log_g
        res.quadratic_log_growth = p_mean - 0.5 * var_p
        res.portfolio_volatility = sqrt(var_p)
        res.kkt_residual = 0
        res.iterations = 0
        res.converged = 1
        return(res)
    }

    has_prev = 0
    prev_w = w
    prev_g = J(n, 1, 0)
    last_kkt = .
    iters = 0
    lam_proj = 0

    for (it = 0; it <= 500; it++) {
        x_v = rf_vec :+ (ex_ret * w)
        s = 1.0 :+ x_v
        l1p = ln1p(x_v)
        if (is_log) {
            inv_s = 1.0 :/ s
            f_cur = -mean(l1p)
            g_coef = -inv_s * inv_t
            h_coef = (inv_s :* inv_s) * inv_t
        }
        else {
            s_ng = exp(-gamma * l1p)
            f_cur = -mean(expm1((1.0 - gamma) * l1p) / (1.0 - gamma))
            g_coef = -s_ng * inv_t
            h_coef = (gamma * (s_ng :/ s)) * inv_t
        }
        g = cross(ex_ret, g_coef)

        w_pg = project_box_simplex_with_lam(w - g, lo, hi, 1.0, lam_proj)
        diff_v = w - w_pg
        r_inf = max(abs(diff_v))
        last_kkt = r_inf
        if (r_inf <= kkt_tol) {
            iters = it
            break
        }
        if (it == 500) {
            iters = 500
            break
        }
        iters = it + 1

        eps_k = min((1e-8, sqrt(sum(diff_v :* diff_v))))
        interior = selectindex((w :> (lo :+ eps_k)) :& (w :< (hi :- eps_k)))
        nu_hat = (rows(interior) > 0 ? -mean(g[interior]) : lam_proj)
        gt = g :+ nu_hat
        free = selectindex(!(((w :<= (lo :+ eps_k)) :& (gt :> 0)) :| ((w :>= (hi :- eps_k)) :& (gt :< 0))))

        d = J(n, 1, 0)
        have_dir = 0
        if (rows(free) >= 2) {
            ex_f = ex_ret[, free]
            Hf = cross(ex_f, h_coef, ex_f)
            Hf = 0.5 * (Hf + Hf')
            L = factor_spd_cholesky(Hf)
            if (!hasmissing(L)) {
                u = solveupper(L', solvelower(L, g[free]))
                v = solveupper(L', solvelower(L, J(rows(free), 1, 1)))
                sv = sum(v)
                if (sv > 0 & !missing(sv)) {
                    d_nu = -sum(u) / sv
                    step_f = -(u + d_nu * v)
                    d[free] = step_f
                    have_dir = (max(abs(step_f)) > 1e-14)
                }
            }
        }

        stepped = 0
        w_next = w
        if (have_dir) {
            alpha = 1.0
            for (ls = 1; ls <= 50; ls++) {
                wt = project_box_simplex(w + alpha * d, lo, hi, 1.0)
                s_vec = wt - w
                directional = g' * s_vec
                if (max(abs(s_vec)) > 0 & directional < 0) {
                    xt = rf_vec :+ (ex_ret * wt)
                    st = 1.0 :+ xt
                    if (!hasmissing(st) & min(st) > 1e-12) {
                        l1p_t = ln1p(xt)
                        if (is_log) {
                            ft = -mean(l1p_t)
                        }
                        else {
                            ft = -mean(expm1((1.0 - gamma) * l1p_t) / (1.0 - gamma))
                        }
                        if (!missing(ft)) {
                            if (ft <= f_cur + 1e-4 * directional) {
                                w_next = wt
                                stepped = 1
                                break
                            }
                            if (ft <= f_cur + 1e-14 * (1.0 + abs(f_cur))) {
                                if (is_log) {
                                    g_coef_t = -(1.0 :/ st) * inv_t
                                }
                                else {
                                    g_coef_t = -exp(-gamma * l1p_t) * inv_t
                                }
                                gt_chk = cross(ex_ret, g_coef_t)
                                rt = max(abs(wt - project_box_simplex(wt - gt_chk, lo, hi, 1.0)))
                                if (rt <= kkt_tol | rt < 0.95 * r_inf) {
                                    w_next = wt
                                    stepped = 1
                                    break
                                }
                            }
                        }
                    }
                }
                alpha = alpha * 0.5
            }
        }

        if (!stepped) {
            if (has_prev) {
                s_vec = w - prev_w
                gt_chk = g - prev_g
                sy = s_vec' * gt_chk
                ss = s_vec' * s_vec
                gamma_bb = (sy > 1e-18 & ss > 0 ? min((1e6, max((1e-8, ss / sy)))) : 1.0)
            }
            else {
                h_diag = cross(ex_ret :* ex_ret, h_coef)
                avg_diag = max((mean(h_diag), 1e-8))
                gamma_bb = min((1e6, max((1e-8, 1.0 / avg_diag))))
            }
            step_len = gamma_bb
            for (ls = 1; ls <= 60; ls++) {
                wt = project_box_simplex(w - step_len * g, lo, hi, 1.0)
                s_vec = wt - w
                directional = g' * s_vec
                if (max(abs(s_vec)) > 0 & directional < 0) {
                    xt = rf_vec :+ (ex_ret * wt)
                    st = 1.0 :+ xt
                    if (!hasmissing(st) & min(st) > 1e-12) {
                        l1p_t = ln1p(xt)
                        if (is_log) {
                            ft = -mean(l1p_t)
                        }
                        else {
                            ft = -mean(expm1((1.0 - gamma) * l1p_t) / (1.0 - gamma))
                        }
                        if (!missing(ft) & ft <= f_cur + 1e-4 * directional) {
                            w_next = wt
                            stepped = 1
                            break
                        }
                    }
                }
                step_len = step_len * 0.5
            }
        }

        if (!stepped) break
        prev_w = w
        prev_g = g
        has_prev = 1
        w = w_next
    }

    x_v = rf_vec :+ (ex_ret * w)
    exp_log_g = mean(ln1p(x_v))
    s_est = est_sample_cov(R, 1)
    avg_rf = mean(rf_vec)
    p_mean = avg_rf + (w' * (s_est.mu :- avg_rf))
    var_p = max((0, w' * s_est.cov * w))

    res.weights = w
    res.expected_log_growth = exp_log_g
    res.quadratic_log_growth = p_mean - 0.5 * var_p
    res.portfolio_volatility = sqrt(var_p)
    res.kkt_residual = last_kkt
    res.iterations = iters
    res.converged = (last_kkt <= kkt_tol)
    return(res)
}

struct WfResult scalar run_walk_forward_erc_mata(
    real matrix R,
    real colvector rf,
    real scalar has_rf,
    real scalar train_w,
    real scalar step,
    real scalar purge,
    real scalar cost_bps,
    real scalar ppy,
    real scalar default_rf
)
{
    struct WfResult scalar res
    struct CovResult scalar lw_f
    struct ErcResult scalar erc_f
    real colvector drifted, w_target, w_pre, curr_w, r_row, net_rets, oos_rfs, er
    real scalar t_obs, n, t0, m_oos, c_prop, test_start, test_end, train_end, train_start
    real scalar wealth, peak, max_dd, n_folds, oos_pos, two_way, tc, curr_w0
    real scalar tau, rf_t, gross_r, gross_factor, net_factor, net_r, dd, mean_e, std_e, sr

    t_obs = rows(R)
    n = cols(R)
    t0 = train_w + purge
    if (t_obs <= t0 + 2) {
        res.n_folds = 0
        res.n_oos_periods = 0
        res.annualized_sharpe = .
        res.max_drawdown = .
        return(res)
    }

    m_oos = t_obs - t0
    net_rets = J(m_oos, 1, 0)
    oos_rfs = J(m_oos, 1, 0)
    c_prop = cost_bps * 1e-4

    test_start = t0 + 1
    drifted = J(n, 1, 0)
    wealth = 1.0
    peak = 1.0
    max_dd = 0.0
    n_folds = 0
    oos_pos = 1

    while (test_start <= t_obs) {
        test_end = min((test_start + step - 1, t_obs))
        train_end = test_start - purge - 1
        train_start = train_end - train_w + 1
        lw_f = est_lw_constant_corr(R[train_start..train_end, .], 1)
        erc_f = solve_erc_mata(lw_f.cov, 1e-12, 1e-12)
        w_target = erc_f.weights

        w_pre = (n_folds == 0 ? w_target : drifted)
        two_way = sum(abs(w_target - w_pre))
        tc = c_prop * two_way
        n_folds = n_folds + 1

        curr_w = w_target
        curr_w0 = 1.0 - sum(curr_w)

        for (tau = test_start; tau <= test_end; tau++) {
            rf_t = (has_rf ? rf[tau] : default_rf)
            r_row = R[tau, .]'
            gross_r = curr_w0 * rf_t + (curr_w' * r_row)
            gross_factor = 1.0 + gross_r
            net_factor = (tau == test_start ? (1.0 - tc) * gross_factor : gross_factor)
            net_r = net_factor - 1.0
            wealth = wealth * net_factor
            if (wealth >= peak) peak = wealth
            dd = min((1.0, max((0.0, 1.0 - wealth / peak))))
            if (dd > max_dd) max_dd = dd
            net_rets[oos_pos] = net_r
            oos_rfs[oos_pos] = rf_t
            oos_pos = oos_pos + 1
            curr_w = curr_w :* (1.0 :+ r_row) / gross_factor
            curr_w0 = curr_w0 * (1.0 + rf_t) / gross_factor
        }

        drifted = curr_w
        test_start = test_end + 1
    }

    er = net_rets - oos_rfs
    mean_e = mean(er)
    std_e = sqrt(variance(er))
    sr = (std_e > 0 ? mean_e / std_e : 0)

    res.n_folds = n_folds
    res.n_oos_periods = m_oos
    res.annualized_sharpe = sqrt(ppy) * sr
    res.max_drawdown = max_dd
    return(res)
}

void run_parity_suite_stata()
{
    struct PanelData scalar p
    struct CovResult scalar s1, lwcc
    struct ErcResult scalar erc_ref
    struct HrpResult scalar hrp_s, hrp_w
    struct KellyResult scalar kq_half, ke_half
    real matrix L_chk, ref_cov
    real colvector ref_mu
    real scalar mean_rf

    p = load_panel_stata()
    s1 = est_sample_cov(p.returns, 1)
    lwcc = est_lw_constant_corr(p.returns, 1)

    L_chk = cholesky(s1.cov)
    if (!hasmissing(L_chk)) {
        ref_mu = s1.mu
        ref_cov = s1.cov
    }
    else {
        ref_mu = lwcc.mu
        ref_cov = lwcc.cov
    }

    erc_ref = solve_erc_mata(ref_cov, 1e-12, 1e-12)
    hrp_s = solve_hrp_mata(ref_cov, "single", "euclidean")
    hrp_w = solve_hrp_mata(ref_cov, "ward", "euclidean")
    mean_rf = (p.has_rf ? mean(p.rf) : 0.0)
    kq_half = solve_kelly_quadratic_mata(ref_mu, ref_cov, 0.5, mean_rf, 1e-12)
    ke_half = solve_kelly_empirical_mata(p.returns, p.rf, p.has_rf, 0.5, 0.0, 1e-14)

    st_global("STATA_PAR_N_OBS", json_int(p.t_obs))
    st_global("STATA_PAR_N_ASSETS", json_int(p.n_assets))
    st_global("STATA_PAR_ERC_RC_ERR", json_num(erc_ref.max_rc_error))
    st_global("STATA_PAR_ERC_VOL", json_num(erc_ref.portfolio_volatility))
    st_global("STATA_PAR_HRP_S_VOL", json_num(hrp_s.portfolio_volatility))
    st_global("STATA_PAR_HRP_W_VOL", json_num(hrp_w.portfolio_volatility))
    st_global("STATA_PAR_KQ_GROWTH", json_num(kq_half.expected_log_growth))
    st_global("STATA_PAR_KE_GROWTH", json_num(ke_half.expected_log_growth))
    st_global("STATA_PAR_LW_DELTA", json_num(lwcc.shrinkage))
}

struct BenchStageResult scalar run_scale_pipeline_once_mata(real scalar ppy)
{
    struct PanelData scalar p
    struct CovResult scalar lw
    struct ErcResult scalar erc
    struct HrpResult scalar hrp_s, hrp_w
    struct KellyResult scalar kq, ke
    struct WfResult scalar wf
    struct BenchStageResult scalar out
    real scalar mean_rf, purge, train_w, step, t0, t1, t2, t3, t4, t5, t6, t7

    timer_clear(10)
    timer_on(10)
    p = load_panel_stata()
    mean_rf = (p.has_rf ? mean(p.rf) : 0.0)
    timer_off(10)
    t0 = timer_value(10)[1]

    timer_on(11)
    lw = est_lw_constant_corr(p.returns, 1)
    timer_off(11)
    t1 = timer_value(11)[1]

    timer_on(12)
    erc = solve_erc_mata(lw.cov, 1e-12, 1e-12)
    timer_off(12)
    t2 = timer_value(12)[1]

    timer_on(13)
    hrp_s = solve_hrp_mata(lw.cov, "single", "euclidean")
    timer_off(13)
    t3 = timer_value(13)[1]

    timer_on(14)
    hrp_w = solve_hrp_mata(lw.cov, "ward", "euclidean")
    timer_off(14)
    t4 = timer_value(14)[1]

    timer_on(15)
    kq = solve_kelly_quadratic_mata(lw.mu, lw.cov, 0.5, mean_rf, 1e-12)
    timer_off(15)
    t5 = timer_value(15)[1]

    timer_on(16)
    ke = solve_kelly_empirical_mata(p.returns, p.rf, p.has_rf, 0.5, 0.0, 1e-12)
    timer_off(16)
    t6 = timer_value(16)[1]

    purge = (p.t_obs >= 120 ? 5 : 1)
    train_w = (p.t_obs >= 300 ? 252 : max((20, min((floor(p.t_obs / 2), max((p.n_assets, floor(p.t_obs / 2))))))))
    step = (p.t_obs >= 300 ? 21 : max((1, floor(p.t_obs / 12))))

    timer_on(17)
    wf = run_walk_forward_erc_mata(p.returns, p.rf, p.has_rf, train_w, step, purge, 5.0, ppy, 0.0)
    timer_off(17)
    t7 = timer_value(17)[1]

    timer_clear(10); timer_clear(11); timer_clear(12); timer_clear(13)
    timer_clear(14); timer_clear(15); timer_clear(16); timer_clear(17)

    out.stage_ms = (t1, t2, t3, t4, t5, t6, t7)' * 1000.0
    out.lw_shrinkage_intensity = lw.shrinkage
    out.erc_portfolio_volatility = erc.portfolio_volatility
    out.erc_max_rc_error = erc.max_rc_error
    out.erc_iterations = erc.iterations
    out.hrp_single_volatility = hrp_s.portfolio_volatility
    out.hrp_ward_volatility = hrp_w.portfolio_volatility
    out.kelly_quadratic_log_growth = kq.expected_log_growth
    out.kelly_quadratic_kkt_residual = kq.kkt_residual
    out.kelly_empirical_log_growth = ke.expected_log_growth
    out.kelly_empirical_kkt_residual = ke.kkt_residual
    out.walk_forward_folds = wf.n_folds
    out.walk_forward_annualized_sharpe = wf.annualized_sharpe
    out.walk_forward_max_drawdown = wf.max_drawdown

    st_global("STATA_SCL_N_OBS", json_int(p.t_obs))
    st_global("STATA_SCL_N_ASSETS", json_int(p.n_assets))
    st_global("STATA_SCL_LW_DELTA", json_num(out.lw_shrinkage_intensity))
    st_global("STATA_SCL_ERC_VOL", json_num(out.erc_portfolio_volatility))
    st_global("STATA_SCL_ERC_ERR", json_num(out.erc_max_rc_error))
    st_global("STATA_SCL_ERC_ITERS", json_int(out.erc_iterations))
    st_global("STATA_SCL_HRP_S_VOL", json_num(out.hrp_single_volatility))
    st_global("STATA_SCL_HRP_W_VOL", json_num(out.hrp_ward_volatility))
    st_global("STATA_SCL_KQ_GROWTH", json_num(out.kelly_quadratic_log_growth))
    st_global("STATA_SCL_KQ_KKT", json_num(out.kelly_quadratic_kkt_residual))
    st_global("STATA_SCL_KE_GROWTH", json_num(out.kelly_empirical_log_growth))
    st_global("STATA_SCL_KE_KKT", json_num(out.kelly_empirical_kkt_residual))
    st_global("STATA_SCL_WF_FOLDS", json_int(out.walk_forward_folds))
    st_global("STATA_SCL_WF_SHARPE", json_num(out.walk_forward_annualized_sharpe))
    st_global("STATA_SCL_WF_MDD", json_num(out.walk_forward_max_drawdown))
    return(out)
}

real scalar median_row(real rowvector x)
{
    real colvector s
    real scalar n
    n = cols(x)
    s = sort(x', 1)
    if (mod(n, 2) == 1) {
        return(s[(n + 1) / 2])
    }
    return(0.5 * (s[n / 2] + s[n / 2 + 1]))
}

real scalar record_scale_step(
    real scalar r_idx,
    real scalar e2e_ms,
    struct BenchStageResult scalar sr,
    real rowvector scale_runs_ms,
    real rowvector scale_comp_ms,
    real matrix stage_mat,
    real scalar total_scale_ms
)
{
    string scalar note
    scale_runs_ms = (scale_runs_ms, e2e_ms)
    scale_comp_ms = (scale_comp_ms, sum(sr.stage_ms))
    stage_mat = (stage_mat, sr.stage_ms)
    total_scale_ms = total_scale_ms + e2e_ms
    if (r_idx == 1 & e2e_ms > 15000.0) {
        note = "Capped to 1 iteration because single scale.csv pass exceeded 15s (keeping total Stata runtime <60s)"
        st_global("STATA_SCALE_NOTE", note)
        return(1)
    }
    if (r_idx < 3 & (total_scale_ms + e2e_ms) > 55000.0) {
        note = sprintf("Capped at %g iterations to stay under 60s timeout", r_idx)
        st_global("STATA_SCALE_NOTE", note)
        return(1)
    }
    return(0)
}
end

* ---------------------------------------------------------------------------
* 0. Resolve paths cleanly whether invoked from repo root or benchmarks/
* ---------------------------------------------------------------------------
local parity_csv "benchmarks/data/parity.csv"
local scale_csv  "benchmarks/data/scale.csv"
local out_json   "benchmarks/stata_results.json"
capture confirm file "`parity_csv'"
if _rc != 0 {
    capture confirm file "data/parity.csv"
    if _rc == 0 {
        local parity_csv "data/parity.csv"
        local scale_csv  "data/scale.csv"
        local out_json   "stata_results.json"
    }
}
confirm file "`parity_csv'"
confirm file "`scale_csv'"

* ---------------------------------------------------------------------------
* 1. Parity suite on benchmarks/data/parity.csv
* ---------------------------------------------------------------------------
timer on 1
import delimited using "`parity_csv'", clear varnames(1) asdouble case(preserve)
mata: run_parity_suite_stata()
timer off 1
quietly timer list 1
mata: st_global("STATA_PARITY_MS", json_num(st_numscalar("r(t1)") * 1000.0))

* ---------------------------------------------------------------------------
* 2. Scale benchmark on benchmarks/data/scale.csv (up to 3 warm runs, <60s cap)
* ---------------------------------------------------------------------------
mata:
scale_runs_ms = J(1, 0, .)
scale_comp_ms = J(1, 0, .)
stage_mat = J(7, 0, .)
total_scale_ms = 0.0
st_global("STATA_SCALE_NOTE", "")
end

forvalues r = 1/3 {
    timer clear 2
    timer on 2
    import delimited using "`scale_csv'", clear varnames(1) asdouble case(preserve)
    mata: _sr = run_scale_pipeline_once_mata(252.0)
    timer off 2
    quietly timer list 2
    mata: st_numscalar("_stop_scale", record_scale_step(`r', st_numscalar("r(t2)") * 1000.0, _sr, scale_runs_ms, scale_comp_ms, stage_mat, total_scale_ms))
    if scalar(_stop_scale) == 1 {
        continue, break
    }
}

mata:
st_global("STATA_SCALE_MS_MEDIAN", json_num(median_row(scale_runs_ms)))
st_global("STATA_SCALE_COMP_MEDIAN", json_num(median_row(scale_comp_ms)))
st_global("STATA_SCALE_RUNS_JSON", json_vec(scale_runs_ms))
st_global("STATA_STG_COV", json_num(median_row(stage_mat[1, .])))
st_global("STATA_STG_ERC", json_num(median_row(stage_mat[2, .])))
st_global("STATA_STG_HRP_S", json_num(median_row(stage_mat[3, .])))
st_global("STATA_STG_HRP_W", json_num(median_row(stage_mat[4, .])))
st_global("STATA_STG_KQ", json_num(median_row(stage_mat[5, .])))
st_global("STATA_STG_KE", json_num(median_row(stage_mat[6, .])))
st_global("STATA_STG_WF", json_num(median_row(stage_mat[7, .])))
end

* ---------------------------------------------------------------------------
* 3. Write clean valid JSON via Stata `file open` / `file write`
* ---------------------------------------------------------------------------
local stata_ver "`c(stata_version)'"
local scale_note `"$STATA_SCALE_NOTE"'
local tmp_json "`out_json'.tmp"

capture file close fh
quietly {
    file open fh using "`tmp_json'", write replace
    file write fh "{" _n
    file write fh `"  "engine": "StataNow 19.5 SE","' _n
    file write fh `"  "stata_version": "`stata_ver'","' _n
    file write fh `"  "parity_metrics": {"' _n
    file write fh `"    "erc_max_rc_error": $STATA_PAR_ERC_RC_ERR,"' _n
    file write fh `"    "erc_portfolio_volatility": $STATA_PAR_ERC_VOL,"' _n
    file write fh `"    "hrp_single_volatility": $STATA_PAR_HRP_S_VOL,"' _n
    file write fh `"    "hrp_ward_volatility": $STATA_PAR_HRP_W_VOL,"' _n
    file write fh `"    "kelly_quad_half_log_growth": $STATA_PAR_KQ_GROWTH,"' _n
    file write fh `"    "kelly_emp_half_log_growth": $STATA_PAR_KE_GROWTH,"' _n
    file write fh `"    "lw_cc_shrinkage": $STATA_PAR_LW_DELTA"' _n
    file write fh "  }," _n
    file write fh `"  "parity_ms": $STATA_PARITY_MS,"' _n
    file write fh `"  "parity_n": $STATA_PAR_N_OBS,"' _n
    file write fh `"  "parity_p": $STATA_PAR_N_ASSETS,"' _n
    file write fh `"  "scale_ms_median": $STATA_SCALE_MS_MEDIAN,"' _n
    file write fh `"  "scale_runs_ms": $STATA_SCALE_RUNS_JSON,"' _n
    file write fh `"  "scale_n": $STATA_SCL_N_OBS,"' _n
    file write fh `"  "scale_p": $STATA_SCL_N_ASSETS,"' _n
    file write fh `"  "scale_compute_ms_median": $STATA_SCALE_COMP_MEDIAN,"' _n
    if `"`scale_note'"' != "" {
        file write fh `"  "scale_note": "`scale_note'","' _n
    }
    file write fh `"  "scale_stage_median_ms": {"' _n
    file write fh `"    "covariance": $STATA_STG_COV,"' _n
    file write fh `"    "erc": $STATA_STG_ERC,"' _n
    file write fh `"    "hrp_single": $STATA_STG_HRP_S,"' _n
    file write fh `"    "hrp_ward": $STATA_STG_HRP_W,"' _n
    file write fh `"    "kelly_quadratic": $STATA_STG_KQ,"' _n
    file write fh `"    "kelly_empirical": $STATA_STG_KE,"' _n
    file write fh `"    "walk_forward": $STATA_STG_WF"' _n
    file write fh "  }," _n
    file write fh `"  "scale_key_estimates": {"' _n
    file write fh `"    "lw_shrinkage_intensity": $STATA_SCL_LW_DELTA,"' _n
    file write fh `"    "erc_portfolio_volatility": $STATA_SCL_ERC_VOL,"' _n
    file write fh `"    "erc_max_rc_error": $STATA_SCL_ERC_ERR,"' _n
    file write fh `"    "erc_iterations": $STATA_SCL_ERC_ITERS,"' _n
    file write fh `"    "hrp_single_volatility": $STATA_SCL_HRP_S_VOL,"' _n
    file write fh `"    "hrp_ward_volatility": $STATA_SCL_HRP_W_VOL,"' _n
    file write fh `"    "kelly_quadratic_log_growth": $STATA_SCL_KQ_GROWTH,"' _n
    file write fh `"    "kelly_quadratic_kkt_residual": $STATA_SCL_KQ_KKT,"' _n
    file write fh `"    "kelly_empirical_log_growth": $STATA_SCL_KE_GROWTH,"' _n
    file write fh `"    "kelly_empirical_kkt_residual": $STATA_SCL_KE_KKT,"' _n
    file write fh `"    "walk_forward_folds": $STATA_SCL_WF_FOLDS,"' _n
    file write fh `"    "walk_forward_annualized_sharpe": $STATA_SCL_WF_SHARPE,"' _n
    file write fh `"    "walk_forward_max_drawdown": $STATA_SCL_WF_MDD"' _n
    file write fh "  }" _n
    file write fh "}" _n
    file close fh
    copy "`tmp_json'" "`out_json'", replace
    erase "`tmp_json'"
}
confirm file "`out_json'"
display as text "Wrote `out_json' (parity_ms=$STATA_PARITY_MS, scale_ms_median=$STATA_SCALE_MS_MEDIAN)"

exit, clear
