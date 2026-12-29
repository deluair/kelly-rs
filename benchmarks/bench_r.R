#!/usr/bin/env Rscript
# Independent R reference oracle & benchmark for kelly-rs (Stage 5a).
#
# Uses ONLY pre-installed packages on the benchmark host:
#   base, stats, utils, data.table
# Zero install.packages() calls and zero jsonlite dependency.
#
# Implements the exact mathematical specification in docs/MATH_SPEC.md and
# mirrors benchmarks/bench_python.py:
#   - Sample covariance (ddof = 1)
#   - Ledoit & Wolf (2004b) constant-correlation shrinkage (ddof = 1)
#   - Equal Risk Contribution (Spinu 2013 log-barrier via stats::optim L-BFGS-B
#     with exact damped Newton polish to 1e-12 RC/gradient residual)
#   - Hierarchical Risk Parity (stats::dist + stats::hclust single / ward.D2,
#     canonical MATH_SPEC Sec 4.2 left-before-right DFS seriation, IVP bisection)
#   - Multi-asset Fractional Kelly (quadratic & exact empirical CRRA on simplex
#     via Bertsekas active-set reduced-KKT projected Newton, matching MATH_SPEC
#     Sec 5.3; base R has no SLSQP solver)
#   - Purged rolling walk-forward ERC backtest (LW-CC, mark-to-market drift,
#     proportional turnover costs, PSR/DSR)
#
# Writes valid JSON to benchmarks/r_results.json with exact parity_metrics keys
# matching benchmarks/python_results.json (datasets.parity.parity_key_checks).

options(scipen = 999, digits = 17)

resolve_repo_root <- function() {
  if (file.exists("benchmarks/data/parity.csv")) {
    return(".")
  }
  if (file.exists("data/parity.csv")) {
    return("..")
  }
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_arg) > 0L) {
    script_path <- normalizePath(sub("^--file=", "", file_arg[1L]), winslash = "/", mustWork = FALSE)
    cand <- normalizePath(file.path(dirname(script_path), ".."), winslash = "/", mustWork = FALSE)
    if (file.exists(file.path(cand, "benchmarks", "data", "parity.csv"))) {
      return(cand)
    }
  }
  "."
}

resolve_output_path <- function(repo_root) {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) > 0L) {
    eq_arg <- grep("^--output=", args, value = TRUE)
    if (length(eq_arg) > 0L) {
      return(sub("^--output=", "", eq_arg[1L]))
    }
    idx <- match("--output", args)
    if (!is.na(idx) && idx < length(args)) {
      return(args[idx + 1L])
    }
  }
  file.path(repo_root, "benchmarks", "r_results.json")
}

# ---------------------------------------------------------------------------
# Minimal RFC 8259 JSON serializer (base R only, IEEE-754 %.17g precision)
# ---------------------------------------------------------------------------

json_escape_string <- function(s) {
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\b", "\\b", s, fixed = TRUE)
  s <- gsub("\f", "\\f", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  paste0("\"", s, "\"")
}

json_format_scalar_num <- function(x) {
  if (length(x) == 0L || is.na(x) || is.nan(x) || !is.finite(x)) {
    return("null")
  }
  if (is.integer(x)) {
    return(sprintf("%d", x))
  }
  val <- as.double(x)
  if (val == 0.0) {
    return("0")
  }
  # Preserve exact round-trip double precision
  sprintf("%.17g", val)
}

to_json <- function(x, indent = 0L) {
  pad <- strrep("  ", indent)
  pad_in <- strrep("  ", indent + 1L)

  if (is.null(x)) {
    return("null")
  }
  if (is.logical(x)) {
    if (length(x) == 1L) {
      if (is.na(x)) return("null")
      return(if (x) "true" else "false")
    }
    vals <- vapply(x, function(v) if (is.na(v)) "null" else if (v) "true" else "false", character(1L))
    return(paste0("[", paste(vals, collapse = ", "), "]"))
  }
  if (is.character(x)) {
    if (length(x) == 1L) {
      if (is.na(x)) return("null")
      return(json_escape_string(x))
    }
    vals <- vapply(x, function(v) if (is.na(v)) "null" else json_escape_string(v), character(1L))
    return(paste0("[", paste(vals, collapse = ", "), "]"))
  }
  if (is.integer(x) && !is.list(x)) {
    if (length(x) == 1L) {
      return(json_format_scalar_num(x))
    }
    if (length(x) == 0L) return("[]")
    vals <- vapply(x, json_format_scalar_num, character(1L))
    return(paste0("[", paste(vals, collapse = ", "), "]"))
  }
  if (is.numeric(x) && !is.list(x)) {
    if (length(x) == 1L) {
      return(json_format_scalar_num(x))
    }
    if (length(x) == 0L) return("[]")
    vals <- vapply(x, json_format_scalar_num, character(1L))
    return(paste0("[", paste(vals, collapse = ", "), "]"))
  }
  if (is.list(x)) {
    nms <- names(x)
    if (!is.null(nms)) {
      if (length(x) == 0L) return("{}")
      entries <- character(length(x))
      for (i in seq_along(x)) {
        entries[i] <- paste0(pad_in, json_escape_string(nms[i]), ": ", to_json(x[[i]], indent + 1L))
      }
      return(paste0("{\n", paste(entries, collapse = ",\n"), "\n", pad, "}"))
    } else {
      if (length(x) == 0L) return("[]")
      entries <- vapply(x, function(el) paste0(pad_in, to_json(el, indent + 1L)), character(1L))
      return(paste0("[\n", paste(entries, collapse = ",\n"), "\n", pad, "]"))
    }
  }
  stop(paste("Unsupported type in to_json:", typeof(x)))
}

# ---------------------------------------------------------------------------
# Data loading (data.table::fread matching kelly-cli / bench_python.py rules)
# ---------------------------------------------------------------------------

load_panel <- function(path) {
  if (requireNamespace("data.table", quietly = TRUE)) {
    df <- data.table::fread(path, data.table = FALSE, check.names = FALSE, showProgress = FALSE)
  } else {
    df <- utils::read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
  }

  cols <- colnames(df)
  cols_low <- tolower(trimws(cols))

  date_names <- c("date", "obs_date", "timestamp", "time", "period", "t", "index", "")
  date_idx <- which(cols_low %in% date_names)
  date_col <- if (length(date_idx) > 0L) cols[date_idx[1L]] else NULL

  rf_names <- c("rf", "risk_free", "risk_free_rate")
  rf_candidates <- which(cols_low %in% rf_names)
  if (!is.null(date_col)) {
    rf_candidates <- rf_candidates[cols[rf_candidates] != date_col]
  }
  rf_col <- if (length(rf_candidates) > 0L) cols[rf_candidates[1L]] else NULL

  exclude <- c(date_col, rf_col)
  asset_cols <- cols[!(cols %in% exclude)]
  keep_cols <- c(asset_cols, rf_col)

  complete_mask <- stats::complete.cases(df[, keep_cols, drop = FALSE])
  if (!all(complete_mask)) {
    df <- df[complete_mask, , drop = FALSE]
  }

  returns <- as.matrix(df[, asset_cols, drop = FALSE])
  storage.mode(returns) <- "double"
  rf <- if (!is.null(rf_col)) as.double(df[[rf_col]]) else NULL

  list(assets = asset_cols, returns = returns, rf = rf)
}

# ---------------------------------------------------------------------------
# Covariance estimators (MATH_SPEC Sec 2)
# ---------------------------------------------------------------------------

est_sample_cov <- function(returns, ddof = 1L) {
  t_obs <- nrow(returns)
  mu <- colMeans(returns)
  # Column-major subtraction: rep(mu, each = t_obs) aligns with column j
  x <- returns - rep(mu, each = t_obs)
  cov_mat <- crossprod(x) / as.double(t_obs - ddof)
  cov_mat <- 0.5 * (cov_mat + t(cov_mat))
  list(mean = mu, cov = cov_mat, shrinkage = NULL)
}

est_lw_constant_corr <- function(returns, ddof = 1L) {
  t_obs <- nrow(returns)
  n_assets <- ncol(returns)
  t_div <- as.double(t_obs - ddof)
  mu <- colMeans(returns)
  x <- returns - rep(mu, each = t_obs)
  s <- crossprod(x) / t_div
  s <- 0.5 * (s + t(s))

  if (n_assets == 1L) {
    return(list(mean = mu, cov = s, shrinkage = 0.0))
  }

  d <- diag(s)
  s_sqrt <- sqrt(d)
  corr <- s / tcrossprod(s_sqrt)
  corr[corr > 1.0] <- 1.0
  corr[corr < -1.0] <- -1.0
  r_bar <- sum(corr[upper.tri(corr)]) * 2.0 / (as.double(n_assets) * as.double(n_assets - 1L))

  target <- r_bar * tcrossprod(s_sqrt)
  diag(target) <- d
  gamma_hat <- sum((target - s)^2)

  y <- x * x
  z <- y * x
  c_factor <- 2.0 - as.double(t_obs) / t_div
  pi_mat <- crossprod(y) / t_div - c_factor * (s * s)
  pi_mat[pi_mat < 0.0] <- 0.0
  pi_hat <- sum(pi_mat)

  # theta_{ii, ij} = (1 / t_div) * (Z^T X)_{ij} - c_factor * s_ii * s_ij
  theta_ii_ij <- crossprod(z, x) / t_div - c_factor * (d * s)
  # ratio[i, j] = s_sqrt[j] / s_sqrt[i]
  ratio <- outer(1.0 / s_sqrt, s_sqrt)
  term <- ratio * theta_ii_ij + (1.0 / ratio) * t(theta_ii_ij)
  diag(term) <- 0.0
  rho_hat <- sum(diag(pi_mat)) + 0.5 * r_bar * sum(term)

  if (gamma_hat <= 0.0) {
    delta <- 0.0
  } else {
    kappa_hat <- (pi_hat - rho_hat) / gamma_hat
    delta <- kappa_hat / t_div
    if (delta < 0.0) delta <- 0.0
    if (delta > 1.0) delta <- 1.0
  }

  cov_mat <- delta * target + (1.0 - delta) * s
  cov_mat <- 0.5 * (cov_mat + t(cov_mat))
  list(mean = mu, cov = cov_mat, shrinkage = delta)
}

# ---------------------------------------------------------------------------
# Linear algebra & risk decomposition helpers
# ---------------------------------------------------------------------------

solve_lin_spd <- function(mat, rhs) {
  r_fac <- tryCatch(chol(mat), error = function(e) NULL)
  if (!is.null(r_fac)) {
    z <- forwardsolve(r_fac, rhs, upper.tri = TRUE, transpose = TRUE)
    return(as.double(backsolve(r_fac, z)))
  }
  mat_reg <- mat
  diag(mat_reg) <- diag(mat_reg) + 1e-10
  r_fac <- tryCatch(chol(mat_reg), error = function(e) NULL)
  if (!is.null(r_fac)) {
    z <- forwardsolve(r_fac, rhs, upper.tri = TRUE, transpose = TRUE)
    return(as.double(backsolve(r_fac, z)))
  }
  as.double(solve(mat_reg, rhs))
}

euler_risk_decomp <- function(sigma, weights) {
  sw <- drop(sigma %*% weights)
  var_p <- sum(weights * sw)
  vol_p <- sqrt(max(0.0, var_p))
  mrc <- sw / vol_p
  rc <- weights * mrc
  rel_rc <- (weights * sw) / var_p
  list(vol_p = vol_p, mrc = mrc, rc = rc, rel_rc = rel_rc)
}

# ---------------------------------------------------------------------------
# Equal Risk Contribution — Spinu (2013) via stats::optim L-BFGS-B + Newton
# ---------------------------------------------------------------------------

solve_erc_r <- function(cov_mat, budgets = NULL, rc_tol = 1e-12, grad_tol = 1e-12) {
  sigma <- 0.5 * (cov_mat + t(cov_mat))
  n <- nrow(sigma)
  if (is.null(budgets)) {
    b <- rep(1.0 / as.double(n), n)
  } else {
    b <- as.double(budgets)
    b <- b / sum(b)
  }

  if (n == 1L) {
    vol <- sqrt(sigma[1L, 1L])
    return(list(
      weights = 1.0,
      marginal_risk_contributions = vol,
      risk_contributions = vol,
      relative_risk_contributions = 1.0,
      portfolio_volatility = vol,
      max_rc_error = 0.0,
      grad_norm_inf = 0.0,
      iterations = 0L,
      converged = TRUE
    ))
  }

  # Diagonal-exact warm start matching Spinu (2013) & MATH_SPEC Sec 3.3
  v <- sqrt(b / diag(sigma))
  y0 <- v / sqrt(sum(v * drop(sigma %*% v)))

  # Compute sigma %*% yv directly; avoid identical() caching because optim()
  # L-BFGS-B C code may reuse and mutate its parameter buffer in place.
  obj_fn <- function(yv) {
    sy <- drop(sigma %*% yv)
    0.5 * sum(yv * sy) - sum(b * log(yv))
  }

  grad_fn <- function(yv) {
    sy <- drop(sigma %*% yv)
    sy - b / yv
  }

  res <- stats::optim(
    par = y0,
    fn = obj_fn,
    gr = grad_fn,
    method = "L-BFGS-B",
    lower = rep(1e-15, n),
    control = list(lmm = 10L, factr = 0.0, pgtol = 1e-12, maxit = 2000L)
  )
  y <- res$par
  fn_count <- res$counts["function"]
  iters <- if (length(fn_count) == 1L && !is.na(fn_count)) as.integer(fn_count) else 0L

  check_res <- function(yv) {
    sy <- drop(sigma %*% yv)
    g_inf <- max(abs(sy - b / yv))
    sy_inf <- max(max(abs(sy)), 1e-15)
    denom <- sum(yv * sy)
    rc_err <- max(abs((yv * sy) / denom - b))
    list(rc_err = rc_err, g_inf = g_inf, rel_g = g_inf / sy_inf)
  }

  st <- check_res(y)

  # Exact damped Newton polish when L-BFGS-B stops above tolerance
  if (st$rc_err > rc_tol || st$rel_g > grad_tol) {
    for (nit in seq_len(30L)) {
      sy <- drop(sigma %*% y)
      g <- sy - b / y
      st <- check_res(y)
      if (st$rc_err <= rc_tol && st$rel_g <= grad_tol) break
      h_mat <- sigma
      diag(h_mat) <- diag(h_mat) + b / (y * y)
      dy <- solve_lin_spd(h_mat, -g)
      neg <- dy < 0.0
      alpha <- 1.0
      if (any(neg)) {
        alpha <- min(1.0, 0.99 * min(-y[neg] / dy[neg]))
      }
      phi0 <- 0.5 * sum(y * sy) - sum(b * log(y))
      dir_d <- sum(g * dy)
      accepted <- FALSE
      for (ls in seq_len(60L)) {
        yt <- y + alpha * dy
        if (all(is.finite(yt)) && all(yt > 0.0)) {
          syt <- drop(sigma %*% yt)
          phit <- 0.5 * sum(yt * syt) - sum(b * log(yt))
          st_t <- check_res(yt)
          if (phit <= phi0 + 1e-4 * alpha * dir_d || max(st_t$rc_err, st_t$rel_g) < max(st$rc_err, st$rel_g)) {
            y <- yt
            accepted <- TRUE
            break
          }
        }
        alpha <- alpha * 0.5
      }
      iters <- iters + 1L
      if (!accepted) break
    }
    st <- check_res(y)
  }

  w <- y / sum(y)
  decomp <- euler_risk_decomp(sigma, w)
  list(
    weights = w,
    marginal_risk_contributions = decomp$mrc,
    risk_contributions = decomp$rc,
    relative_risk_contributions = decomp$rel_rc,
    portfolio_volatility = decomp$vol_p,
    max_rc_error = st$rc_err,
    grad_norm_inf = st$g_inf,
    iterations = iters,
    converged = isTRUE(st$rc_err <= rc_tol && st$rel_g <= grad_tol)
  )
}

# ---------------------------------------------------------------------------
# Hierarchical Risk Parity (stats::dist + stats::hclust single / ward.D2)
# ---------------------------------------------------------------------------

solve_hrp_r <- function(cov_mat, linkage_method = "single", metric = "euclidean") {
  sigma <- 0.5 * (cov_mat + t(cov_mat))
  n <- nrow(sigma)
  if (n == 1L) {
    vol <- sqrt(sigma[1L, 1L])
    return(list(
      weights = 1.0,
      seriation_order = 0L,
      portfolio_volatility = vol,
      risk_contributions = vol,
      relative_risk_contributions = 1.0,
      linkage_distances = numeric(0)
    ))
  }

  vols <- sqrt(diag(sigma))
  corr <- sigma / tcrossprod(vols)
  corr[corr > 1.0] <- 1.0
  corr[corr < -1.0] <- -1.0
  diag(corr) <- 1.0

  d_sq <- 0.5 * (1.0 - corr)
  d_sq[d_sq < 0.0] <- 0.0
  base_dist <- sqrt(d_sq)
  diag(base_dist) <- 0.0

  if (metric == "euclidean") {
    # Lopez de Prado (2016) Eq. 2: Euclidean distance-of-distances across rows of D
    dist_obj <- stats::dist(base_dist, method = "euclidean")
  } else if (metric == "angular") {
    dist_obj <- stats::as.dist(base_dist)
  } else {
    stop(paste("Unknown HRP metric:", metric))
  }

  # stats::hclust "ward.D2" implements Murtagh & Legendre (2014) squared-distance
  # Ward recurrence matching SciPy linkage(..., method="ward") and MATH_SPEC Sec 4.1.
  r_method <- if (linkage_method == "ward") "ward.D2" else linkage_method
  hc <- stats::hclust(dist_obj, method = r_method)

  # Canonical left-before-right DFS (MATH_SPEC Sec 4.2 / SciPy leaves_list):
  # 0-based IDs: singletons 0..n-1, merged clusters n..2n-2, ordered left <= right.
  m <- hc$merge
  stack <- integer(2L * n)
  sp <- 1L
  stack[1L] <- 2L * n - 2L
  order_idx <- integer(n)
  out_pos <- 1L
  while (sp > 0L) {
    cid <- stack[sp]
    sp <- sp - 1L
    if (cid < n) {
      order_idx[out_pos] <- cid + 1L
      out_pos <- out_pos + 1L
    } else {
      row_i <- cid - n + 1L
      a <- m[row_i, 1L]
      b <- m[row_i, 2L]
      ida <- if (a < 0L) (-a - 1L) else (n + a - 1L)
      idb <- if (b < 0L) (-b - 1L) else (n + b - 1L)
      if (ida <= idb) {
        left_id <- ida
        right_id <- idb
      } else {
        left_id <- idb
        right_id <- ida
      }
      sp <- sp + 1L
      stack[sp] <- right_id
      sp <- sp + 1L
      stack[sp] <- left_id
    }
  }

  # Recursive bisection with inverse-variance subcluster weights
  weights <- rep(1.0, n)
  clusters <- list(order_idx)
  while (length(clusters) > 0L) {
    next_clusters <- list()
    nc_pos <- 1L
    for (k in seq_along(clusters)) {
      cl <- clusters[[k]]
      len_c <- length(cl)
      if (len_c <= 1L) next
      mid <- len_c %/% 2L
      left <- cl[seq_len(mid)]
      right <- cl[(mid + 1L):len_c]

      cov_l <- sigma[left, left, drop = FALSE]
      ivp_l <- 1.0 / diag(cov_l)
      ivp_l <- ivp_l / sum(ivp_l)
      var_l <- sum(ivp_l * drop(cov_l %*% ivp_l))

      cov_r <- sigma[right, right, drop = FALSE]
      ivp_r <- 1.0 / diag(cov_r)
      ivp_r <- ivp_r / sum(ivp_r)
      var_r <- sum(ivp_r * drop(cov_r %*% ivp_r))

      alpha <- var_r / (var_l + var_r)
      weights[left] <- weights[left] * alpha
      weights[right] <- weights[right] * (1.0 - alpha)

      if (length(left) > 1L) {
        next_clusters[[nc_pos]] <- left
        nc_pos <- nc_pos + 1L
      }
      if (length(right) > 1L) {
        next_clusters[[nc_pos]] <- right
        nc_pos <- nc_pos + 1L
      }
    }
    clusters <- next_clusters
  }

  decomp <- euler_risk_decomp(sigma, weights)
  list(
    weights = weights,
    seriation_order = order_idx - 1L,
    portfolio_volatility = decomp$vol_p,
    risk_contributions = decomp$rc,
    relative_risk_contributions = decomp$rel_rc,
    linkage_distances = hc$height
  )
}

# ---------------------------------------------------------------------------
# Fractional Kelly (Quadratic & Exact Empirical CRRA) — MATH_SPEC Sec 5.3
# ---------------------------------------------------------------------------

project_box_simplex_with_lam <- function(z, lo, hi, target) {
  low_lam <- min(z - hi)
  high_lam <- max(z - lo)
  for (it in seq_len(100L)) {
    mid <- 0.5 * (low_lam + high_lam)
    clipped <- z - mid
    below <- clipped < lo
    above <- clipped > hi
    if (any(below)) clipped[below] <- lo[below]
    if (any(above)) clipped[above] <- hi[above]
    val <- sum(clipped) - target
    if (val > 0.0) {
      low_lam <- mid
    } else {
      high_lam <- mid
    }
    if (high_lam - low_lam <= 4.0 * .Machine$double.eps * max(abs(mid), 1e-30)) break
  }
  lam <- 0.5 * (low_lam + high_lam)
  res <- z - lam
  below <- res < lo
  above <- res > hi
  if (any(below)) res[below] <- lo[below]
  if (any(above)) res[above] <- hi[above]
  list(w = res, lam = lam)
}

project_box_capped_with_lam <- function(z, lo, hi, max_sum) {
  v <- z
  below <- v < lo
  above <- v > hi
  if (any(below)) v[below] <- lo[below]
  if (any(above)) v[above] <- hi[above]
  if (sum(v) <= max_sum) {
    return(list(w = v, lam = 0.0))
  }
  pr <- project_box_simplex_with_lam(z, lo, hi, max_sum)
  list(w = pr$w, lam = max(0.0, pr$lam))
}

projected_newton_kelly <- function(
  w0,
  lo,
  hi,
  budget_kind,
  budget_val,
  eval_f_g,
  eval_h_free,
  eval_f_only,
  h_diag_init,
  kkt_tol = 1e-12,
  max_iter = 500L
) {
  n <- length(w0)
  w <- as.double(w0)

  project_with_lam <- function(z) {
    if (budget_kind == "box") {
      v <- z
      below <- v < lo
      above <- v > hi
      if (any(below)) v[below] <- lo[below]
      if (any(above)) v[above] <- hi[above]
      return(list(w = v, lam = 0.0))
    }
    if (budget_kind == "eq") {
      return(project_box_simplex_with_lam(z, lo, hi, budget_val))
    }
    project_box_capped_with_lam(z, lo, hi, budget_val)
  }

  project <- function(z) {
    project_with_lam(z)$w
  }

  prev_w <- NULL
  prev_g <- NULL
  last_kkt <- Inf
  iters <- 0L

  for (it in 0L:max_iter) {
    fg <- eval_f_g(w)
    f_cur <- fg$f
    g <- fg$g
    pr_pg <- project_with_lam(w - g)
    w_pg <- pr_pg$w
    lam_proj <- pr_pg$lam
    diff_v <- w - w_pg
    r_inf <- max(abs(diff_v))
    last_kkt <- r_inf
    if (r_inf <= kkt_tol) {
      return(list(w = w, kkt = r_inf, iters = it, converged = TRUE))
    }
    if (it == max_iter) {
      iters <- max_iter
      break
    }
    iters <- it + 1L

    eps_k <- min(1e-8, sqrt(sum(diff_v * diff_v)))
    eq_active <- (budget_kind == "eq")
    if (budget_kind == "cap" && sum(w) >= budget_val - eps_k) {
      eq_active <- lam_proj > 0.0
    }

    d <- numeric(n)
    have_dir <- FALSE
    if (!eq_active) {
      bind_lo <- (w <= lo + eps_k) & (g > 0.0)
      bind_hi <- (w >= hi - eps_k) & (g < 0.0)
      bind <- bind_lo | bind_hi
      free <- which(!bind)
      if (any(bind)) {
        h_d <- h_diag_init(w, fg)
        d[bind] <- -g[bind] / pmax(h_d[bind], 1e-12)
      }
      if (length(free) > 0L) {
        hf <- eval_h_free(w, fg, free)
        step_f <- solve_lin_spd(hf, -g[free])
        d[free] <- step_f
        have_dir <- max(abs(step_f)) > 1e-15
      }
    } else {
      interior <- which((w > lo + eps_k) & (w < hi - eps_k))
      nu_hat <- if (length(interior) > 0L) -mean(g[interior]) else lam_proj
      gt <- g + nu_hat
      bind <- ((w <= lo + eps_k) & (gt > 0.0)) | ((w >= hi - eps_k) & (gt < 0.0))
      free <- which(!bind)
      if (length(free) >= 2L) {
        hf <- eval_h_free(w, fg, free)
        ones <- rep(1.0, length(free))
        u <- solve_lin_spd(hf, g[free])
        v <- solve_lin_spd(hf, ones)
        sv <- sum(v)
        if (is.finite(sv) && sv > 0.0) {
          d_nu <- -sum(u) / sv
          step_f <- -(u + d_nu * v)
          d[free] <- step_f
          have_dir <- max(abs(step_f)) > 1e-14
        }
      }
    }

    stepped <- FALSE
    w_next <- w
    if (have_dir) {
      alpha <- 1.0
      for (ls in seq_len(50L)) {
        wt <- project(w + alpha * d)
        s_vec <- wt - w
        directional <- sum(g * s_vec)
        if (max(abs(s_vec)) > 0.0 && directional < 0.0) {
          ft <- eval_f_only(wt)
          if (!is.null(ft)) {
            if (ft <= f_cur + 1e-4 * directional) {
              w_next <- wt
              stepped <- TRUE
              break
            }
            if (ft <= f_cur + 1e-14 * (1.0 + abs(f_cur))) {
              gt_chk <- eval_f_g(wt)$g
              rt <- max(abs(wt - project(wt - gt_chk)))
              if (rt <= kkt_tol || rt < 0.95 * r_inf) {
                w_next <- wt
                stepped <- TRUE
                break
              }
            }
          }
        }
        alpha <- alpha * 0.5
      }
    }

    if (!stepped) {
      if (!is.null(prev_w) && !is.null(prev_g)) {
        sw <- w - prev_w
        yg <- g - prev_g
        sy <- sum(sw * yg)
        ss <- sum(sw * sw)
        gamma_bb <- if (sy > 1e-18 && ss > 0.0) min(1e6, max(1e-8, ss / sy)) else 1.0
      } else {
        avg_diag <- max(mean(h_diag_init(w, fg)), 1e-8)
        gamma_bb <- min(1e6, max(1e-8, 1.0 / avg_diag))
      }
      step_len <- gamma_bb
      for (ls in seq_len(60L)) {
        wt <- project(w - step_len * g)
        s_vec <- wt - w
        directional <- sum(g * s_vec)
        if (max(abs(s_vec)) > 0.0 && directional < 0.0) {
          ft <- eval_f_only(wt)
          if (!is.null(ft) && ft <= f_cur + 1e-4 * directional) {
            w_next <- wt
            stepped <- TRUE
            break
          }
        }
        step_len <- step_len * 0.5
      }
    }

    if (!stepped) break
    prev_w <- w
    prev_g <- g
    w <- w_next
  }

  list(w = w, kkt = last_kkt, iters = iters, converged = isTRUE(last_kkt <= kkt_tol))
}

solve_kelly_quadratic_r <- function(
  mean_vec,
  cov_mat,
  fraction,
  rf,
  mode = "simplex",
  upper_cap = NULL,
  kkt_tol = 1e-12
) {
  n <- length(mean_vec)
  sigma <- 0.5 * (cov_mat + t(cov_mat))
  mu_ex <- mean_vec - rf
  inv_k <- 1.0 / fraction

  if (mode == "unconstrained") {
    w <- fraction * solve_lin_spd(sigma, mu_ex)
    g <- inv_k * drop(sigma %*% w) - mu_ex
    kkt <- max(abs(g))
    iters <- 1L
    converged <- isTRUE(kkt <= kkt_tol)
  } else if (n == 1L && mode == "simplex") {
    w <- 1.0
    kkt <- 0.0
    iters <- 0L
    converged <- TRUE
  } else {
    lo <- rep(0.0, n)
    hi <- if (is.null(upper_cap)) rep(1.0, n) else rep(upper_cap, n)
    w0 <- if (mode == "simplex") rep(1.0 / as.double(n), n) else numeric(n)
    budget_kind <- if (mode == "simplex") "eq" else "cap"
    h_const <- inv_k * sigma
    h_const_diag <- diag(h_const)

    eval_f_g <- function(wv) {
      sw <- drop(sigma %*% wv)
      list(
        f = -rf - sum(wv * mu_ex) + 0.5 * inv_k * sum(wv * sw),
        g = inv_k * sw - mu_ex
      )
    }
    eval_h_free <- function(wv, fg, free) {
      h_const[free, free, drop = FALSE]
    }
    eval_f_only <- function(wv) {
      sw <- drop(sigma %*% wv)
      val <- -rf - sum(wv * mu_ex) + 0.5 * inv_k * sum(wv * sw)
      if (is.finite(val)) val else NULL
    }
    h_diag_fn <- function(wv, fg) h_const_diag

    sol <- projected_newton_kelly(
      w0, lo, hi, budget_kind, 1.0,
      eval_f_g, eval_h_free, eval_f_only, h_diag_fn,
      kkt_tol = kkt_tol
    )
    w <- sol$w
    kkt <- sol$kkt
    iters <- sol$iters
    converged <- sol$converged
  }

  cash_w <- 1.0 - sum(w)
  ex_mean <- sum(w * mu_ex)
  p_mean <- rf + ex_mean
  var_p <- max(0.0, sum(w * drop(sigma %*% w)))
  p_vol <- sqrt(var_p)
  quad_g <- p_mean - 0.5 * var_p
  sharpe <- if (p_vol > 0.0) ex_mean / p_vol else 0.0

  list(
    fraction = fraction,
    weights = w,
    cash_weight = cash_w,
    expected_log_growth = quad_g,
    quadratic_log_growth = quad_g,
    portfolio_mean = p_mean,
    portfolio_volatility = p_vol,
    sharpe_ratio = sharpe,
    kkt_residual = kkt,
    iterations = iters,
    converged = converged
  )
}

solve_kelly_empirical_r <- function(
  returns,
  rf,
  fraction,
  default_rf = 0.0,
  kkt_tol = 1e-12,
  solvency_eps = 1e-12
) {
  t_obs <- nrow(returns)
  n <- ncol(returns)
  rf_vec <- if (is.null(rf)) rep(default_rf, t_obs) else as.double(rf)
  ex_ret <- returns - rf_vec
  gamma <- 1.0 / fraction
  is_log <- abs(gamma - 1.0) <= 1e-12
  inv_t <- 1.0 / as.double(t_obs)

  lo <- rep(0.0, n)
  hi <- rep(1.0, n)
  w0 <- rep(1.0 / as.double(n), n)

  eval_f_only <- function(wv) {
    x <- rf_vec + drop(ex_ret %*% wv)
    s <- 1.0 + x
    if (any(!is.finite(s)) || min(s) <= solvency_eps) {
      return(NULL)
    }
    l1p <- log1p(x)
    val <- if (is_log) {
      -mean(l1p)
    } else {
      -mean(expm1((1.0 - gamma) * l1p) / (1.0 - gamma))
    }
    if (is.finite(val)) val else NULL
  }

  eval_f_g <- function(wv) {
    x <- rf_vec + drop(ex_ret %*% wv)
    s <- 1.0 + x
    l1p <- log1p(x)
    if (is_log) {
      inv_s <- 1.0 / s
      f <- -mean(l1p)
      g_coef <- -inv_s * inv_t
      h_coef <- (inv_s * inv_s) * inv_t
    } else {
      s_ng <- exp(-gamma * l1p)
      f <- -mean(expm1((1.0 - gamma) * l1p) / (1.0 - gamma))
      g_coef <- -s_ng * inv_t
      h_coef <- (gamma * s_ng / s) * inv_t
    }
    g <- drop(crossprod(ex_ret, g_coef))
    list(f = f, g = g, h_coef = h_coef)
  }

  eval_h_free <- function(wv, fg, free) {
    ex_f <- ex_ret[, free, drop = FALSE]
    h_f <- crossprod(ex_f, ex_f * fg$h_coef)
    0.5 * (h_f + t(h_f))
  }

  h_diag_fn <- function(wv, fg) {
    drop(crossprod(ex_ret * ex_ret, fg$h_coef))
  }

  sol <- projected_newton_kelly(
    w0, lo, hi, "eq", 1.0,
    eval_f_g, eval_h_free, eval_f_only, h_diag_fn,
    kkt_tol = kkt_tol
  )
  w <- sol$w

  x_opt <- rf_vec + drop(ex_ret %*% w)
  exp_log_g <- mean(log1p(x_opt))
  avg_rf <- mean(rf_vec)
  s_est <- est_sample_cov(returns, ddof = 1L)
  ex_mean <- sum(w * (s_est$mean - avg_rf))
  p_mean <- avg_rf + ex_mean
  var_p <- max(0.0, sum(w * drop(s_est$cov %*% w)))
  p_vol <- sqrt(var_p)
  quad_g <- p_mean - 0.5 * var_p
  sharpe <- if (p_vol > 0.0) ex_mean / p_vol else 0.0

  list(
    fraction = fraction,
    weights = w,
    cash_weight = 1.0 - sum(w),
    expected_log_growth = exp_log_g,
    quadratic_log_growth = quad_g,
    portfolio_mean = p_mean,
    portfolio_volatility = p_vol,
    sharpe_ratio = sharpe,
    kkt_residual = sol$kkt,
    iterations = sol$iters,
    converged = sol$converged
  )
}

# ---------------------------------------------------------------------------
# Purged rolling walk-forward backtest (LW-CC + ERC, MATH_SPEC Sec 6)
# ---------------------------------------------------------------------------

run_walk_forward_erc_r <- function(
  returns,
  rf,
  train_window,
  rebalance_step,
  purge_window,
  cost_bps = 5.0,
  periods_per_year = 252.0,
  default_rf = 0.0,
  var_confidence = 0.95
) {
  t_obs <- nrow(returns)
  n <- ncol(returns)
  t0 <- train_window + purge_window
  if (t_obs <= t0 + 2L) {
    return(NULL)
  }

  c_prop <- cost_bps * 1e-4
  m_oos <- t_obs - t0
  net_rets <- numeric(m_oos)
  oos_rfs <- numeric(m_oos)
  dds <- numeric(m_oos)
  max_folds <- as.integer(ceiling(as.double(m_oos) / as.double(rebalance_step)))
  one_way_tos <- numeric(max_folds)

  test_start <- t0 + 1L
  drifted <- numeric(n)
  wealth <- 1.0
  peak <- 1.0
  max_dd <- 0.0
  cur_dd_dur <- 0L
  max_dd_dur <- 0L
  total_tc <- 0.0
  n_folds <- 0L
  oos_pos <- 1L

  while (test_start <= t_obs) {
    test_end <- min(test_start + rebalance_step - 1L, t_obs)
    train_end <- test_start - purge_window - 1L
    train_start <- train_end - train_window + 1L
    lw_f <- est_lw_constant_corr(returns[train_start:train_end, , drop = FALSE], ddof = 1L)
    erc_f <- solve_erc_r(lw_f$cov)
    w_target <- erc_f$weights

    w_pre <- if (n_folds == 0L) w_target else drifted
    two_way <- sum(abs(w_target - w_pre))
    one_way <- 0.5 * two_way
    tc <- c_prop * two_way
    n_folds <- n_folds + 1L
    one_way_tos[n_folds] <- one_way
    total_tc <- total_tc + tc

    curr_w <- w_target
    curr_w0 <- 1.0 - sum(curr_w)

    for (tau in test_start:test_end) {
      rf_t <- if (is.null(rf)) default_rf else rf[tau]
      r_row <- returns[tau, ]
      gross_r <- curr_w0 * rf_t + sum(curr_w * r_row)
      gross_factor <- 1.0 + gross_r
      net_factor <- if (tau == test_start) (1.0 - tc) * gross_factor else gross_factor
      net_r <- net_factor - 1.0
      wealth <- wealth * net_factor
      if (wealth >= peak) {
        peak <- wealth
        cur_dd_dur <- 0L
      } else {
        cur_dd_dur <- cur_dd_dur + 1L
        if (cur_dd_dur > max_dd_dur) max_dd_dur <- cur_dd_dur
      }
      dd <- min(1.0, max(0.0, 1.0 - wealth / peak))
      if (dd > max_dd) max_dd <- dd
      dds[oos_pos] <- dd
      net_rets[oos_pos] <- net_r
      oos_rfs[oos_pos] <- rf_t
      oos_pos <- oos_pos + 1L
      curr_w <- curr_w * (1.0 + r_row) / gross_factor
      curr_w0 <- curr_w0 * (1.0 + rf_t) / gross_factor
    }

    drifted <- curr_w
    test_start <- test_end + 1L
  }

  er <- net_rets - oos_rfs
  m <- length(net_rets)
  cum_ret <- wealth - 1.0
  cagr <- if (wealth > 0.0) wealth^(periods_per_year / as.double(m)) - 1.0 else -1.0
  ann_mean <- periods_per_year * mean(net_rets)
  ann_vol <- sqrt(periods_per_year * stats::var(net_rets))
  mean_e <- mean(er)
  std_e <- stats::sd(er)
  sr <- if (std_e > 0.0) mean_e / std_e else 0.0
  ann_sr <- sqrt(periods_per_year) * sr
  down_dev <- sqrt(mean(pmin(0.0, er)^2))
  ann_sortino <- if (down_dev > 0.0) sqrt(periods_per_year) * mean_e / down_dev else NA_real_
  calmar <- if (max_dd > 0.0) cagr / max_dd else NA_real_
  ulcer <- sqrt(mean(dds^2))

  losses <- sort(-net_rets)
  k_idx <- max(1L, min(m, as.integer(ceiling(var_confidence * as.double(m)))))
  var_val <- losses[k_idx]
  tail_sum <- if (k_idx < m) sum(losses[(k_idx + 1L):m]) else 0.0
  cvar_val <- (tail_sum + (as.double(k_idx) - var_confidence * as.double(m)) * losses[k_idx]) /
    ((1.0 - var_confidence) * as.double(m))

  centered_e <- er - mean_e
  mu2 <- mean(centered_e^2)
  skew <- if (mu2 > 0.0) mean(centered_e^3) / (mu2^1.5) else 0.0
  kurt <- if (mu2 > 0.0) mean(centered_e^4) / (mu2^2) else 3.0
  sr_var_num <- 1.0 - skew * sr + 0.25 * (kurt - 1.0) * sr * sr
  sigma_sr <- if (sr_var_num > 0.0) sqrt(sr_var_num / as.double(m - 1L)) else 0.0
  psr <- if (sigma_sr > 0.0) {
    stats::pnorm(sr / sigma_sr)
  } else if (sr > 0.0) {
    1.0
  } else if (sr < 0.0) {
    0.0
  } else {
    0.5
  }

  list(
    n_folds = n_folds,
    n_oos_periods = m,
    cumulative_return = cum_ret,
    cagr = cagr,
    annualized_mean = ann_mean,
    annualized_volatility = ann_vol,
    sharpe_ratio = sr,
    annualized_sharpe = ann_sr,
    annualized_sortino = ann_sortino,
    max_drawdown = max_dd,
    max_drawdown_duration = max_dd_dur,
    calmar_ratio = calmar,
    ulcer_index = ulcer,
    var = var_val,
    cvar = cvar_val,
    skewness = skew,
    kurtosis = kurt,
    probabilistic_sharpe_ratio = psr,
    deflated_sharpe_ratio = psr,
    average_one_way_turnover = mean(one_way_tos[seq_len(n_folds)]),
    total_transaction_cost = total_tc
  )
}

# ---------------------------------------------------------------------------
# Parity suite & benchmark pipeline
# ---------------------------------------------------------------------------

run_parity_checks <- function(parity_csv, rf_default = 0.0) {
  t0 <- proc.time()[["elapsed"]]
  panel <- load_panel(parity_csv)
  returns <- panel$returns
  rf <- panel$rf

  s1 <- est_sample_cov(returns, ddof = 1L)
  lwcc <- est_lw_constant_corr(returns, ddof = 1L)

  c_s1_pd <- tryCatch({ chol(s1$cov); TRUE }, error = function(e) FALSE)
  if (c_s1_pd) {
    ref_mean <- s1$mean
    ref_cov <- s1$cov
  } else {
    ref_mean <- lwcc$mean
    ref_cov <- lwcc$cov
  }

  erc_ref <- solve_erc_r(ref_cov)
  hrp_s <- solve_hrp_r(ref_cov, linkage_method = "single", metric = "euclidean")
  hrp_w <- solve_hrp_r(ref_cov, linkage_method = "ward", metric = "euclidean")
  mean_rf <- if (!is.null(rf)) mean(rf) else rf_default
  kq_half <- solve_kelly_quadratic_r(ref_mean, ref_cov, 0.5, mean_rf, mode = "simplex")
  ke_half <- solve_kelly_empirical_r(returns, rf, 0.5, default_rf = rf_default, kkt_tol = 1e-14)
  elapsed_ms <- round((proc.time()[["elapsed"]] - t0) * 1000.0, 6L)

  # Exact same keys as benchmarks/python_results.json datasets.parity.parity_key_checks
  parity_metrics <- list(
    erc_max_rc_error = erc_ref$max_rc_error,
    erc_portfolio_volatility = erc_ref$portfolio_volatility,
    hrp_single_volatility = hrp_s$portfolio_volatility,
    hrp_ward_volatility = hrp_w$portfolio_volatility,
    kelly_quad_half_log_growth = kq_half$expected_log_growth,
    kelly_emp_half_log_growth = ke_half$expected_log_growth,
    lw_cc_shrinkage = lwcc$shrinkage
  )

  list(
    parity_metrics = parity_metrics,
    parity_ms = elapsed_ms,
    n_periods = nrow(returns),
    n_assets = ncol(returns)
  )
}

run_scale_pipeline_once <- function(returns, rf, periods_per_year = 252.0, rf_default = 0.0) {
  t_obs <- nrow(returns)
  n_assets <- ncol(returns)
  mean_rf <- if (!is.null(rf)) mean(rf) else rf_default

  t0 <- proc.time()[["elapsed"]]
  lw <- est_lw_constant_corr(returns, ddof = 1L)
  t1 <- proc.time()[["elapsed"]]
  erc <- solve_erc_r(lw$cov)
  t2 <- proc.time()[["elapsed"]]
  hrp_s <- solve_hrp_r(lw$cov, linkage_method = "single", metric = "euclidean")
  t3 <- proc.time()[["elapsed"]]
  hrp_w <- solve_hrp_r(lw$cov, linkage_method = "ward", metric = "euclidean")
  t4 <- proc.time()[["elapsed"]]
  kq <- solve_kelly_quadratic_r(lw$mean, lw$cov, 0.5, mean_rf, mode = "simplex")
  t5 <- proc.time()[["elapsed"]]
  ke <- solve_kelly_empirical_r(returns, rf, 0.5, default_rf = rf_default, kkt_tol = 1e-12)
  t6 <- proc.time()[["elapsed"]]

  purge <- if (t_obs >= 120L) 5L else 1L
  train_w <- if (t_obs >= 300L) 252L else max(20L, min(t_obs %/% 2L, max(n_assets, t_obs %/% 2L)))
  step <- if (t_obs >= 300L) 21L else max(1L, t_obs %/% 12L)
  wf <- if (t_obs > train_w + purge + 2L) {
    run_walk_forward_erc_r(
      returns, rf,
      train_window = train_w,
      rebalance_step = step,
      purge_window = purge,
      cost_bps = 5.0,
      periods_per_year = periods_per_year,
      default_rf = rf_default
    )
  } else {
    NULL
  }
  t7 <- proc.time()[["elapsed"]]

  stage_ms <- list(
    covariance = round((t1 - t0) * 1000.0, 6L),
    erc = round((t2 - t1) * 1000.0, 6L),
    hrp_single = round((t3 - t2) * 1000.0, 6L),
    hrp_ward = round((t4 - t3) * 1000.0, 6L),
    kelly_quadratic = round((t5 - t4) * 1000.0, 6L),
    kelly_empirical = round((t6 - t5) * 1000.0, 6L),
    walk_forward = round((t7 - t6) * 1000.0, 6L)
  )

  key_estimates <- list(
    lw_shrinkage_intensity = lw$shrinkage,
    erc_portfolio_volatility = erc$portfolio_volatility,
    erc_max_rc_error = erc$max_rc_error,
    erc_iterations = erc$iterations,
    hrp_single_volatility = hrp_s$portfolio_volatility,
    hrp_ward_volatility = hrp_w$portfolio_volatility,
    kelly_quadratic_log_growth = kq$expected_log_growth,
    kelly_quadratic_kkt_residual = kq$kkt_residual,
    kelly_empirical_log_growth = ke$expected_log_growth,
    kelly_empirical_kkt_residual = ke$kkt_residual,
    walk_forward_folds = if (!is.null(wf)) wf$n_folds else 0L,
    walk_forward_annualized_sharpe = if (!is.null(wf)) wf$annualized_sharpe else NULL,
    walk_forward_max_drawdown = if (!is.null(wf)) wf$max_drawdown else NULL
  )

  list(
    compute_ms = round((t7 - t0) * 1000.0, 6L),
    stage_ms = stage_ms,
    key_estimates = key_estimates
  )
}

main <- function() {
  repo_root <- resolve_repo_root()
  parity_csv <- file.path(repo_root, "benchmarks", "data", "parity.csv")
  scale_csv <- file.path(repo_root, "benchmarks", "data", "scale.csv")
  out_json <- resolve_output_path(repo_root)

  if (!file.exists(parity_csv)) {
    stop(paste("Missing parity dataset:", parity_csv))
  }
  if (!file.exists(scale_csv)) {
    stop(paste("Missing scale dataset:", scale_csv))
  }

  # 1. Parity run on parity.csv
  parity_res <- run_parity_checks(parity_csv)

  # 2. Timed iterations on scale.csv (3 runs, or 1 if >15s per run, cap <60s total)
  scale_runs_ms <- numeric(0)
  scale_compute_runs_ms <- numeric(0)
  stage_names <- c(
    "covariance", "erc", "hrp_single", "hrp_ward",
    "kelly_quadratic", "kelly_empirical", "walk_forward"
  )
  stage_runs <- lapply(stage_names, function(nm) numeric(0))
  names(stage_runs) <- stage_names
  scale_n <- 0L
  scale_p <- 0L
  last_key_est <- NULL
  total_scale_ms <- 0.0

  for (r_idx in seq_len(3L)) {
    t_start <- proc.time()[["elapsed"]]
    panel_s <- load_panel(scale_csv)
    scale_n <- nrow(panel_s$returns)
    scale_p <- ncol(panel_s$returns)
    pipe_res <- run_scale_pipeline_once(panel_s$returns, panel_s$rf, periods_per_year = 252.0)
    e2e_ms <- round((proc.time()[["elapsed"]] - t_start) * 1000.0, 6L)

    scale_runs_ms <- c(scale_runs_ms, e2e_ms)
    scale_compute_runs_ms <- c(scale_compute_runs_ms, pipe_res$compute_ms)
    for (nm in stage_names) {
      stage_runs[[nm]] <- c(stage_runs[[nm]], pipe_res$stage_ms[[nm]])
    }
    last_key_est <- pipe_res$key_estimates
    total_scale_ms <- total_scale_ms + e2e_ms

    # Safety cap: stop after 1 run if >15s per run, or if cumulative runtime nears 60s
    if (r_idx == 1L && e2e_ms > 15000.0) break
    if (total_scale_ms + e2e_ms > 55000.0) break
  }

  stage_median_ms <- lapply(stage_runs, function(v) round(stats::median(v), 6L))

  result <- list(
    engine = "R",
    r_version = R.version.string,
    parity_metrics = parity_res$parity_metrics,
    parity_ms = parity_res$parity_ms,
    parity_n = parity_res$n_periods,
    parity_p = parity_res$n_assets,
    scale_ms_median = round(stats::median(scale_runs_ms), 6L),
    scale_runs_ms = as.list(unname(scale_runs_ms)),
    scale_n = scale_n,
    scale_p = scale_p,
    scale_compute_ms_median = round(stats::median(scale_compute_runs_ms), 6L),
    scale_stage_median_ms = stage_median_ms,
    scale_key_estimates = last_key_est
  )

  out_dir <- dirname(out_json)
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  json_text <- paste0(to_json(result), "\n")
  tmp_json <- file.path(out_dir, sprintf(".r_results.%d.tmp", Sys.getpid()))
  cat(json_text, file = tmp_json)
  if (!file.rename(tmp_json, out_json)) {
    file.copy(tmp_json, out_json, overwrite = TRUE)
    unlink(tmp_json)
  }
  cat(json_text)
}

main()
