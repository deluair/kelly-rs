# Zero-extra-crate R wrapper for the pure-Rust `kelly` CLI engine (`kelly-cli`).
#
# Marshals wide return panels (matrix, data.frame, data.table, or CSV path)
# through the compiled `kelly` binary via `data.table::fwrite` (with a base-R
# fallback) and a zero-dependency pure-base-R RFC 8259 JSON parser (no jsonlite
# required), returning tidy R lists and data.frames.
#
# Usage:
#   source("wrappers/r/kelly.R")
#   res <- kelly_estimate(returns_df, train_window = 126, rebalance_step = 21)
#   res$weights       # tidy data.frame comparing ERC, HRP, and Fractional Kelly
#   res$summary       # allocator-level diagnostics table
#   res$walk_forward  # purged walk-forward out-of-sample metrics

# ---------------------------------------------------------------------------
# Binary discovery
# ---------------------------------------------------------------------------

.kelly_script_dir <- local({
  dir_path <- NULL
  frames <- sys.frames()
  for (i in rev(seq_along(frames))) {
    ofile <- frames[[i]]$ofile
    if (!is.null(ofile) && is.character(ofile) && nzchar(ofile)) {
      dir_path <- dirname(normalizePath(ofile, winslash = "/", mustWork = FALSE))
      break
    }
  }
  if (is.null(dir_path)) {
    cmd_args <- commandArgs(trailingOnly = FALSE)
    file_arg <- grep("^--file=", cmd_args, value = TRUE)
    if (length(file_arg) > 0L) {
      script_path <- sub("^--file=", "", file_arg[1L])
      dir_path <- dirname(normalizePath(script_path, winslash = "/", mustWork = FALSE))
    }
  }
  dir_path
})

.kelly_is_executable <- function(path) {
  if (is.null(path) || !is.character(path) || length(path) != 1L || !nzchar(path)) {
    return(FALSE)
  }
  if (!file.exists(path) || dir.exists(path)) {
    return(FALSE)
  }
  if (.Platform$OS.type == "windows") {
    return(TRUE)
  }
  isTRUE(unname(file.access(path, mode = 1L)) == 0L)
}

#' Locate the compiled `kelly` Rust binary (`kelly-cli` crate).
#'
#' Search order:
#'   1. Explicit `bin` argument (file path or command on `PATH`).
#'   2. `KELLY_BIN` or `KELLY_CLI_BIN` environment variables.
#'   3. `CARGO_TARGET_DIR/{release,debug}/kelly[.exe]`.
#'   4. Repo-relative and working-directory `target/{release,debug}/kelly[.exe]`.
#'   5. `Sys.which("kelly")`, `Sys.which("kelly-cli")`, and `~/.cargo/bin/kelly`.
#'
#' @param bin Optional explicit path or executable name.
#' @return Normalized character path to the executable.
kelly_find_binary <- function(bin = NULL) {
  exe_names <- if (.Platform$OS.type == "windows") c("kelly.exe", "kelly") else "kelly"

  if (!is.null(bin)) {
    expanded <- path.expand(as.character(bin)[1L])
    if (.kelly_is_executable(expanded)) {
      return(normalizePath(expanded, winslash = "/", mustWork = TRUE))
    }
    w <- unname(Sys.which(expanded))
    if (nzchar(w) && .kelly_is_executable(w)) {
      return(normalizePath(w, winslash = "/", mustWork = TRUE))
    }
    stop(sprintf("Configured kelly binary not found or not executable: %s", bin), call. = FALSE)
  }

  candidates <- character(0L)
  for (env_name in c("KELLY_BIN", "KELLY_CLI_BIN")) {
    val <- Sys.getenv(env_name, unset = "")
    if (nzchar(val)) {
      candidates <- c(candidates, path.expand(val))
    }
  }

  cargo_target <- Sys.getenv("CARGO_TARGET_DIR", unset = "")
  if (nzchar(cargo_target)) {
    ct <- path.expand(cargo_target)
    for (prof in c("release", "debug")) {
      for (nm in exe_names) {
        candidates <- c(candidates, file.path(ct, prof, nm))
      }
    }
  }

  search_roots <- unique(c(
    if (!is.null(.kelly_script_dir)) file.path(.kelly_script_dir, "..", ".."),
    getwd(),
    file.path(getwd(), ".."),
    file.path(getwd(), "..", "..")
  ))
  for (root in search_roots) {
    for (prof in c("release", "debug")) {
      for (nm in exe_names) {
        candidates <- c(candidates, file.path(root, "target", prof, nm))
      }
    }
  }

  for (cand in unique(candidates)) {
    if (.kelly_is_executable(cand)) {
      return(normalizePath(cand, winslash = "/", mustWork = TRUE))
    }
  }

  for (cmd_name in c("kelly", "kelly-cli")) {
    w <- unname(Sys.which(cmd_name))
    if (nzchar(w) && .kelly_is_executable(w)) {
      return(normalizePath(w, winslash = "/", mustWork = TRUE))
    }
  }

  cargo_home <- Sys.getenv("CARGO_HOME", unset = path.expand("~/.cargo"))
  for (nm in exe_names) {
    cand <- file.path(cargo_home, "bin", nm)
    if (.kelly_is_executable(cand)) {
      return(normalizePath(cand, winslash = "/", mustWork = TRUE))
    }
  }

  stop(
    paste(
      "Could not locate compiled `kelly` binary.",
      "Run `cargo build --release` in kelly-rs, add `kelly` to PATH,",
      "or set KELLY_BIN=/path/to/kelly."
    ),
    call. = FALSE
  )
}

# ---------------------------------------------------------------------------
# Pure base-R RFC 8259 JSON parser (zero jsonlite dependency)
# ---------------------------------------------------------------------------

.kelly_unescape_json_string <- function(tok) {
  inner <- substr(tok, 2L, nchar(tok) - 1L)
  if (!grepl("\\", inner, fixed = TRUE)) {
    return(inner)
  }
  chars <- strsplit(inner, "", fixed = TRUE)[[1L]]
  n <- length(chars)
  out <- character(n)
  k <- 0L
  i <- 1L
  while (i <= n) {
    ch <- chars[i]
    if (ch == "\\" && i < n) {
      i <- i + 1L
      esc <- chars[i]
      k <- k + 1L
      if (esc == "\"") {
        out[k] <- "\""
      } else if (esc == "\\") {
        out[k] <- "\\"
      } else if (esc == "/") {
        out[k] <- "/"
      } else if (esc == "b") {
        out[k] <- "\b"
      } else if (esc == "f") {
        out[k] <- "\f"
      } else if (esc == "n") {
        out[k] <- "\n"
      } else if (esc == "r") {
        out[k] <- "\r"
      } else if (esc == "t") {
        out[k] <- "\t"
      } else if (esc == "u" && i + 4L <= n) {
        hex <- paste(chars[(i + 1L):(i + 4L)], collapse = "")
        code <- strtoi(hex, base = 16L)
        out[k] <- if (!is.na(code)) intToUtf8(code) else paste0("\\u", hex)
        i <- i + 4L
      } else {
        out[k] <- esc
      }
    } else {
      k <- k + 1L
      out[k] <- ch
    }
    i <- i + 1L
  }
  paste(out[seq_len(k)], collapse = "")
}

.kelly_simplify_array <- function(items) {
  n <- length(items)
  if (n == 0L) {
    return(numeric(0L))
  }
  non_null <- items[!vapply(items, is.null, logical(1L))]
  if (length(non_null) == 0L) {
    return(rep(NA_real_, n))
  }
  all_scalar <- all(vapply(non_null, function(x) is.atomic(x) && length(x) == 1L, logical(1L)))
  if (!all_scalar) {
    return(items)
  }
  if (all(vapply(non_null, is.numeric, logical(1L)))) {
    return(vapply(items, function(x) if (is.null(x)) NA_real_ else as.double(x), numeric(1L)))
  }
  if (all(vapply(non_null, is.character, logical(1L)))) {
    return(vapply(items, function(x) if (is.null(x)) NA_character_ else as.character(x), character(1L)))
  }
  if (all(vapply(non_null, is.logical, logical(1L)))) {
    return(vapply(items, function(x) if (is.null(x)) NA else as.logical(x), logical(1L)))
  }
  items
}

.kelly_parse_json <- function(text) {
  if (length(text) > 1L) {
    text <- paste(text, collapse = "\n")
  }
  pattern <- paste0(
    "\"(?:\\\\.|[^\"\\\\])*\"|",
    "-?(?:0|[1-9][0-9]*)(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?|",
    "\\btrue\\b|\\bfalse\\b|\\bnull\\b|",
    "[{}\\[\\]:,]"
  )
  m <- gregexpr(pattern, text, perl = TRUE)[[1L]]
  if (length(m) == 1L && m[1L] == -1L) {
    stop("Failed to parse JSON output from kelly CLI: empty or invalid payload", call. = FALSE)
  }
  starts <- as.integer(m)
  lens <- as.integer(attr(m, "match.length"))
  tokens <- regmatches(text, list(m))[[1L]]

  # Validate gaps between tokens contain only JSON whitespace
  prev_end <- 0L
  total_len <- nchar(text)
  for (i in seq_along(starts)) {
    if (starts[i] > prev_end + 1L) {
      gap <- substr(text, prev_end + 1L, starts[i] - 1L)
      if (grepl("[^ \t\r\n]", gap)) {
        stop(sprintf("Unexpected character in JSON output near offset %d", prev_end + 1L), call. = FALSE)
      }
    }
    prev_end <- starts[i] + lens[i] - 1L
  }
  if (prev_end < total_len) {
    tail_gap <- substr(text, prev_end + 1L, total_len)
    if (grepl("[^ \t\r\n]", tail_gap)) {
      stop("Unexpected trailing characters in JSON output", call. = FALSE)
    }
  }

  n_tok <- length(tokens)
  pos <- 1L

  parse_value <- function() {
    if (pos > n_tok) {
      stop("Unexpected end of JSON output", call. = FALSE)
    }
    tok <- tokens[pos]
    if (tok == "{") {
      return(parse_object())
    }
    if (tok == "[") {
      return(parse_array())
    }
    pos <<- pos + 1L
    if (tok == "null") {
      return(NULL)
    }
    if (tok == "true") {
      return(TRUE)
    }
    if (tok == "false") {
      return(FALSE)
    }
    if (startsWith(tok, "\"")) {
      return(.kelly_unescape_json_string(tok))
    }
    val <- suppressWarnings(as.double(tok))
    if (is.na(val)) {
      stop(sprintf("Invalid JSON number token: %s", tok), call. = FALSE)
    }
    val
  }

  parse_object <- function() {
    pos <<- pos + 1L # consume '{'
    res <- list()
    if (pos <= n_tok && tokens[pos] == "}") {
      pos <<- pos + 1L
      return(res)
    }
    keys <- character(0L)
    vals <- list()
    k <- 0L
    repeat {
      if (pos > n_tok || !startsWith(tokens[pos], "\"")) {
        stop("Expected string key in JSON object", call. = FALSE)
      }
      key <- .kelly_unescape_json_string(tokens[pos])
      pos <<- pos + 1L
      if (pos > n_tok || tokens[pos] != ":") {
        stop(sprintf("Expected ':' after JSON key '%s'", key), call. = FALSE)
      }
      pos <<- pos + 1L
      k <- k + 1L
      keys[k] <- key
      val <- parse_value()
      if (is.null(val)) {
        vals[k] <- list(NULL)
      } else {
        vals[[k]] <- val
      }
      if (pos > n_tok) {
        stop("Unterminated JSON object", call. = FALSE)
      }
      if (tokens[pos] == "}") {
        pos <<- pos + 1L
        break
      }
      if (tokens[pos] != ",") {
        stop(sprintf("Expected ',' or '}' in JSON object, got '%s'", tokens[pos]), call. = FALSE)
      }
      pos <<- pos + 1L
    }
    names(vals) <- keys
    vals
  }

  parse_array <- function() {
    pos <<- pos + 1L # consume '['
    if (pos <= n_tok && tokens[pos] == "]") {
      pos <<- pos + 1L
      return(numeric(0L))
    }
    items <- list()
    k <- 0L
    repeat {
      k <- k + 1L
      val <- parse_value()
      if (is.null(val)) {
        items[k] <- list(NULL)
      } else {
        items[[k]] <- val
      }
      if (pos > n_tok) {
        stop("Unterminated JSON array", call. = FALSE)
      }
      if (tokens[pos] == "]") {
        pos <<- pos + 1L
        break
      }
      if (tokens[pos] != ",") {
        stop(sprintf("Expected ',' or ']' in JSON array, got '%s'", tokens[pos]), call. = FALSE)
      }
      pos <<- pos + 1L
    }
    .kelly_simplify_array(items)
  }

  result <- parse_value()
  if (pos <= n_tok) {
    stop("Trailing tokens after root JSON value", call. = FALSE)
  }
  result
}

# ---------------------------------------------------------------------------
# CSV marshaling (data.table::fwrite preferred) and CLI execution
# ---------------------------------------------------------------------------

.kelly_write_csv <- function(df, path) {
  if (requireNamespace("data.table", quietly = TRUE)) {
    data.table::fwrite(df, file = path, na = "", quote = "auto")
  } else {
    # Pure base-R fallback preserving full IEEE-754 double precision
    formatted <- lapply(df, function(col) {
      if (is.numeric(col)) {
        out <- ifelse(is.finite(col), sprintf("%.17g", as.double(col)), "")
        return(out)
      }
      as.character(col)
    })
    out_df <- as.data.frame(formatted, stringsAsFactors = FALSE, check.names = FALSE)
    utils::write.csv(out_df, file = path, row.names = FALSE, quote = FALSE, na = "")
  }
}

.kelly_prepare_input <- function(returns,
                                 dates = NULL,
                                 rf = NULL,
                                 date_col = NULL,
                                 rf_col = NULL) {
  if (is.character(returns) && length(returns) == 1L) {
    if (!file.exists(returns)) {
      stop(sprintf("Return CSV file not found: %s", returns), call. = FALSE)
    }
    return(list(
      csv_path = normalizePath(returns, winslash = "/", mustWork = TRUE),
      is_temp = FALSE,
      date_col = date_col,
      rf_col = rf_col
    ))
  }

  reserved_rf <- c("rf", "risk_free", "risk_free_rate")
  eff_date_col <- "__kelly_date"
  eff_rf_col <- NULL

  if (is.matrix(returns)) {
    if (!is.numeric(returns) || nrow(returns) == 0L || ncol(returns) == 0L) {
      stop("`returns` matrix must be a non-empty numeric (T x N) matrix", call. = FALSE)
    }
    t_obs <- nrow(returns)
    n_assets <- ncol(returns)
    cn <- colnames(returns)
    if (is.null(cn) || any(!nzchar(cn))) {
      cn <- sprintf("A%03d", seq_len(n_assets))
    }
    date_vec <- if (!is.null(dates)) {
      as.character(dates)
    } else if (!is.null(rownames(returns))) {
      as.character(rownames(returns))
    } else {
      sprintf("T%06d", seq_len(t_obs))
    }
    if (length(date_vec) != t_obs) {
      stop("length(dates) must match nrow(returns)", call. = FALSE)
    }
    df <- as.data.frame(returns, stringsAsFactors = FALSE, check.names = FALSE)
    names(df) <- cn
    df <- cbind(setNames(list(date_vec), eff_date_col), df)
  } else if (is.data.frame(returns)) {
    if (nrow(returns) == 0L || ncol(returns) == 0L) {
      stop("`returns` data.frame must be non-empty", call. = FALSE)
    }
    t_obs <- nrow(returns)
    df <- as.data.frame(returns, stringsAsFactors = FALSE, check.names = FALSE)
    if (!is.null(date_col)) {
      if (!(date_col %in% names(df))) {
        stop(sprintf("date_col '%s' not found in returns data.frame", date_col), call. = FALSE)
      }
      eff_date_col <- date_col
    } else if (!is.null(dates)) {
      if (length(dates) != t_obs) {
        stop("length(dates) must match nrow(returns)", call. = FALSE)
      }
      df <- cbind(setNames(list(as.character(dates)), eff_date_col), df)
    } else {
      low_names <- tolower(trimws(names(df)))
      auto_date <- match(TRUE, low_names %in% c("date", "obs_date", "timestamp", "time", "period", "t", "index"))
      if (!is.na(auto_date)) {
        eff_date_col <- names(df)[auto_date]
      } else {
        rn <- rownames(df)
        date_vec <- if (!is.null(rn) && !identical(rn, as.character(seq_len(t_obs)))) rn else sprintf("T%06d", seq_len(t_obs))
        df <- cbind(setNames(list(as.character(date_vec)), eff_date_col), df)
      }
    }
    if (!is.null(rf_col)) {
      if (!(rf_col %in% names(df))) {
        stop(sprintf("rf_col '%s' not found in returns data.frame", rf_col), call. = FALSE)
      }
      eff_rf_col <- rf_col
    }
  } else {
    stop("`returns` must be a CSV path, numeric matrix, data.frame, or data.table", call. = FALSE)
  }

  if (!is.null(rf)) {
    rf_num <- as.double(rf)
    if (length(rf_num) != nrow(df)) {
      stop("length(rf) must match nrow(returns)", call. = FALSE)
    }
    eff_rf_col <- "__kelly_rf"
    df[[eff_rf_col]] <- rf_num
  } else if (is.null(eff_rf_col)) {
    # Check asset column names if matrix input collided with auto-detected rf names
    if (is.matrix(returns)) {
      asset_cols <- setdiff(names(df), eff_date_col)
      bad <- asset_cols[tolower(trimws(asset_cols)) %in% reserved_rf]
      if (length(bad) > 0L) {
        stop(
          sprintf(
            "Asset column '%s' conflicts with kelly CLI's auto-detected risk-free column name. Rename it or pass it via `rf =`.",
            bad[1L]
          ),
          call. = FALSE
        )
      }
    }
  }

  tmp_csv <- tempfile(pattern = "kelly_in_", fileext = ".csv")
  .kelly_write_csv(df, tmp_csv)

  list(
    csv_path = tmp_csv,
    is_temp = TRUE,
    date_col = eff_date_col,
    rf_col = eff_rf_col
  )
}

.kelly_exec <- function(subcommand,
                        returns,
                        extra_args = character(0L),
                        dates = NULL,
                        rf = NULL,
                        date_col = NULL,
                        rf_col = NULL,
                        missing = "drop-row",
                        threads = NULL,
                        bin = NULL) {
  exe <- kelly_find_binary(bin)
  inp <- .kelly_prepare_input(
    returns = returns,
    dates = dates,
    rf = rf,
    date_col = date_col,
    rf_col = rf_col
  )
  tmp_json <- tempfile(pattern = "kelly_out_", fileext = ".json")
  tmp_stdout <- tempfile(pattern = "kelly_stdout_", fileext = ".log")
  tmp_stderr <- tempfile(pattern = "kelly_stderr_", fileext = ".log")

  on.exit(
    {
      if (isTRUE(inp$is_temp) && file.exists(inp$csv_path)) unlink(inp$csv_path)
      if (file.exists(tmp_json)) unlink(tmp_json)
      if (file.exists(tmp_stdout)) unlink(tmp_stdout)
      if (file.exists(tmp_stderr)) unlink(tmp_stderr)
    },
    add = TRUE
  )

  cli_args <- c(
    subcommand,
    "--input", shQuote(inp$csv_path),
    "--missing", shQuote(as.character(missing)[1L]),
    "--output", shQuote(tmp_json)
  )
  if (!is.null(inp$date_col)) {
    cli_args <- c(cli_args, "--date-col", shQuote(inp$date_col))
  }
  if (!is.null(inp$rf_col)) {
    cli_args <- c(cli_args, "--rf-col", shQuote(inp$rf_col))
  }
  if (!is.null(threads)) {
    cli_args <- c(cli_args, "--threads", as.character(as.integer(threads)))
  }
  cli_args <- c(cli_args, extra_args)

  status <- system2(exe, args = cli_args, stdout = tmp_stdout, stderr = tmp_stderr)
  if (!identical(as.integer(status), 0L)) {
    err_lines <- if (file.exists(tmp_stderr)) readLines(tmp_stderr, warn = FALSE) else character(0L)
    err_msg <- paste(err_lines, collapse = "\n")
    stop(
      sprintf("kelly %s failed (exit %d): %s", subcommand, as.integer(status), err_msg),
      call. = FALSE
    )
  }
  if (!file.exists(tmp_json)) {
    stop(sprintf("kelly %s did not produce expected JSON output file", subcommand), call. = FALSE)
  }

  raw_text <- paste(readLines(tmp_json, warn = FALSE), collapse = "\n")
  .kelly_parse_json(raw_text)
}

.kelly_null_to_na <- function(x) {
  if (is.null(x)) NA_real_ else as.double(x)
}

.kelly_metrics_df <- function(m) {
  if (is.null(m)) {
    return(NULL)
  }
  data.frame(
    n_folds = as.integer(m$n_folds),
    n_oos_periods = as.integer(m$n_oos_periods),
    cumulative_return = .kelly_null_to_na(m$cumulative_return),
    cagr = .kelly_null_to_na(m$cagr),
    annualized_mean = .kelly_null_to_na(m$annualized_mean),
    annualized_volatility = .kelly_null_to_na(m$annualized_volatility),
    sharpe_ratio = .kelly_null_to_na(m$sharpe_ratio),
    annualized_sharpe = .kelly_null_to_na(m$annualized_sharpe),
    annualized_sortino = .kelly_null_to_na(m$annualized_sortino),
    max_drawdown = .kelly_null_to_na(m$max_drawdown),
    max_drawdown_duration = as.integer(m$max_drawdown_duration),
    calmar_ratio = .kelly_null_to_na(m$calmar_ratio),
    ulcer_index = .kelly_null_to_na(m$ulcer_index),
    var = .kelly_null_to_na(m$var),
    cvar = .kelly_null_to_na(m$cvar),
    skewness = .kelly_null_to_na(m$skewness),
    kurtosis = .kelly_null_to_na(m$kurtosis),
    probabilistic_sharpe_ratio = .kelly_null_to_na(m$probabilistic_sharpe_ratio),
    deflated_sharpe_ratio = .kelly_null_to_na(m$deflated_sharpe_ratio),
    average_one_way_turnover = .kelly_null_to_na(m$average_one_way_turnover),
    total_transaction_cost = .kelly_null_to_na(m$total_transaction_cost),
    stringsAsFactors = FALSE
  )
}

.kelly_bootstrap_df <- function(bs) {
  if (is.null(bs)) {
    return(NULL)
  }
  data.frame(
    metric = c("annualized_sharpe", "cagr", "max_drawdown"),
    lower = c(bs$sharpe_ann_ci[1L], bs$cagr_ci[1L], bs$max_drawdown_ci[1L]),
    median = c(bs$sharpe_ann_ci[2L], bs$cagr_ci[2L], bs$max_drawdown_ci[2L]),
    upper = c(bs$sharpe_ann_ci[3L], bs$cagr_ci[3L], bs$max_drawdown_ci[3L]),
    n_replicates = as.integer(bs$n_replicates),
    avg_block_len = as.double(bs$avg_block_len),
    confidence_level = as.double(bs$confidence_level),
    stringsAsFactors = FALSE
  )
}

# ---------------------------------------------------------------------------
# Public ergonomic wrappers
# ---------------------------------------------------------------------------

#' Estimate covariance and linear shrinkage via `kelly cov`.
kelly_cov <- function(returns,
                      estimator = c("lw-cc", "lw-id", "oas", "sample", "ewma"),
                      decay = NULL,
                      dates = NULL,
                      rf = NULL,
                      date_col = NULL,
                      rf_col = NULL,
                      missing = "drop-row",
                      threads = NULL,
                      bin = NULL) {
  estimator <- match.arg(estimator)
  extra <- c("--estimator", shQuote(estimator))
  if (!is.null(decay)) {
    extra <- c(extra, "--decay", sprintf("%.17g", as.double(decay)))
  }
  doc <- .kelly_exec(
    "cov", returns, extra,
    dates = dates, rf = rf, date_col = date_col, rf_col = rf_col,
    missing = missing, threads = threads, bin = bin
  )
  cobj <- doc$covariance
  assets_df <- data.frame(
    asset = as.character(doc$assets),
    mean = as.double(cobj$mean),
    volatility = as.double(cobj$volatilities),
    diag_variance = as.double(cobj$diag_variances),
    stringsAsFactors = FALSE
  )
  metrics_df <- data.frame(
    estimator = as.character(cobj$estimator),
    n_observations = as.integer(cobj$n_observations),
    n_assets = as.integer(cobj$n_assets),
    shrinkage_intensity = .kelly_null_to_na(cobj$shrinkage_intensity),
    trace = as.double(cobj$trace),
    frobenius_norm_sq = as.double(cobj$frobenius_norm_sq),
    elapsed_ms = as.double(doc$elapsed_ms),
    stringsAsFactors = FALSE
  )
  structure(
    list(command = "cov", assets = assets_df, metrics = metrics_df, raw = doc),
    class = c("kelly_cov", "kelly_result")
  )
}

#' Compute Equal Risk Contribution (Risk Parity) weights via `kelly erc`.
kelly_erc <- function(returns,
                      method = c("hybrid", "ccd", "newton"),
                      estimator = c("lw-cc", "lw-id", "oas", "sample", "ewma"),
                      decay = NULL,
                      dates = NULL,
                      rf = NULL,
                      date_col = NULL,
                      rf_col = NULL,
                      missing = "drop-row",
                      threads = NULL,
                      bin = NULL) {
  method <- match.arg(method)
  estimator <- match.arg(estimator)
  extra <- c("--method", shQuote(method), "--estimator", shQuote(estimator))
  if (!is.null(decay)) {
    extra <- c(extra, "--decay", sprintf("%.17g", as.double(decay)))
  }
  doc <- .kelly_exec(
    "erc", returns, extra,
    dates = dates, rf = rf, date_col = date_col, rf_col = rf_col,
    missing = missing, threads = threads, bin = bin
  )
  e <- doc$erc
  weights_df <- data.frame(
    asset = as.character(doc$assets),
    weight = as.double(e$weights),
    marginal_rc = as.double(e$marginal_risk_contributions),
    risk_contribution = as.double(e$risk_contributions),
    relative_rc = as.double(e$relative_risk_contributions),
    stringsAsFactors = FALSE
  )
  metrics_df <- data.frame(
    covariance_estimator = as.character(doc$covariance_estimator),
    portfolio_volatility = as.double(e$portfolio_volatility),
    max_rc_error = as.double(e$max_rc_error),
    grad_norm_inf = as.double(e$grad_norm_inf),
    iterations = as.integer(e$iterations),
    converged = isTRUE(e$converged),
    elapsed_ms = as.double(doc$elapsed_ms),
    stringsAsFactors = FALSE
  )
  structure(
    list(command = "erc", weights = weights_df, metrics = metrics_df, raw = doc),
    class = c("kelly_erc", "kelly_result")
  )
}

#' Compute Hierarchical Risk Parity weights via `kelly hrp`.
#'
#' Note: `seriation_order` is converted to 1-based R indexing (`1..N`) so
#' `res$weights$asset[res$seriation_order]` orders assets along the dendrogram.
kelly_hrp <- function(returns,
                      linkage = c("single", "complete", "average", "ward"),
                      metric = c("euclidean", "angular"),
                      estimator = c("lw-cc", "lw-id", "oas", "sample", "ewma"),
                      decay = NULL,
                      dates = NULL,
                      rf = NULL,
                      date_col = NULL,
                      rf_col = NULL,
                      missing = "drop-row",
                      threads = NULL,
                      bin = NULL) {
  linkage <- match.arg(linkage)
  metric <- match.arg(metric)
  estimator <- match.arg(estimator)
  extra <- c(
    "--linkage", shQuote(linkage),
    "--metric", shQuote(metric),
    "--estimator", shQuote(estimator)
  )
  if (!is.null(decay)) {
    extra <- c(extra, "--decay", sprintf("%.17g", as.double(decay)))
  }
  doc <- .kelly_exec(
    "hrp", returns, extra,
    dates = dates, rf = rf, date_col = date_col, rf_col = rf_col,
    missing = missing, threads = threads, bin = bin
  )
  h <- doc$hrp
  order_1based <- as.integer(h$seriation_order) + 1L
  seriation_rank <- integer(length(order_1based))
  seriation_rank[order_1based] <- seq_along(order_1based)

  weights_df <- data.frame(
    asset = as.character(doc$assets),
    weight = as.double(h$weights),
    risk_contribution = as.double(h$risk_contributions),
    relative_rc = as.double(h$relative_risk_contributions),
    seriation_rank = seriation_rank,
    stringsAsFactors = FALSE
  )
  metrics_df <- data.frame(
    covariance_estimator = as.character(doc$covariance_estimator),
    linkage = linkage,
    metric = metric,
    portfolio_volatility = as.double(h$portfolio_volatility),
    elapsed_ms = as.double(doc$elapsed_ms),
    stringsAsFactors = FALSE
  )
  structure(
    list(
      command = "hrp",
      weights = weights_df,
      seriation_order = order_1based,
      linkage_distances = as.double(h$linkage_distances),
      metrics = metrics_df,
      raw = doc
    ),
    class = c("kelly_hrp", "kelly_result")
  )
}

#' Compute multi-asset Fractional Kelly weights via `kelly kelly`.
kelly_allocate <- function(returns,
                           objective = c("empirical", "quad"),
                           fraction = 0.5,
                           max_weight = NULL,
                           rf_rate = NULL,
                           estimator = c("lw-cc", "lw-id", "oas", "sample", "ewma"),
                           decay = NULL,
                           dates = NULL,
                           rf = NULL,
                           date_col = NULL,
                           rf_col = NULL,
                           missing = "drop-row",
                           threads = NULL,
                           bin = NULL) {
  objective <- match.arg(objective)
  estimator <- match.arg(estimator)
  extra <- c(
    "--objective", shQuote(objective),
    "--fraction", sprintf("%.17g", as.double(fraction)),
    "--estimator", shQuote(estimator)
  )
  if (!is.null(max_weight)) {
    extra <- c(extra, "--max-weight", sprintf("%.17g", as.double(max_weight)))
  }
  if (!is.null(rf_rate)) {
    extra <- c(extra, "--rf", sprintf("%.17g", as.double(rf_rate)))
  }
  if (!is.null(decay)) {
    extra <- c(extra, "--decay", sprintf("%.17g", as.double(decay)))
  }
  doc <- .kelly_exec(
    "kelly", returns, extra,
    dates = dates, rf = rf, date_col = date_col, rf_col = rf_col,
    missing = missing, threads = threads, bin = bin
  )
  k <- doc$kelly
  weights_df <- data.frame(
    asset = as.character(doc$assets),
    weight = as.double(k$weights),
    stringsAsFactors = FALSE
  )
  metrics_df <- data.frame(
    objective = as.character(doc$objective),
    fraction = as.double(k$fraction),
    cash_weight = as.double(k$cash_weight),
    expected_log_growth = as.double(k$expected_log_growth),
    quadratic_log_growth = as.double(k$quadratic_log_growth),
    portfolio_mean = as.double(k$portfolio_mean),
    portfolio_volatility = as.double(k$portfolio_volatility),
    sharpe_ratio = as.double(k$sharpe_ratio),
    kkt_residual = as.double(k$kkt_residual),
    active_lower_count = as.integer(k$active_lower_count),
    active_upper_count = as.integer(k$active_upper_count),
    iterations = as.integer(k$iterations),
    converged = isTRUE(k$converged),
    elapsed_ms = as.double(doc$elapsed_ms),
    stringsAsFactors = FALSE
  )
  structure(
    list(command = "kelly", weights = weights_df, metrics = metrics_df, raw = doc),
    class = c("kelly_allocation", "kelly_result")
  )
}

#' Run purged and embargoed walk-forward backtest via `kelly backtest`.
kelly_backtest <- function(returns,
                           strategy = c("erc", "hrp", "hrp-single", "hrp-ward", "kelly", "kelly-quad", "kelly-emp", "ew", "iv"),
                           window = c("rolling", "expanding"),
                           train_window = NULL,
                           rebalance_step = NULL,
                           purge = NULL,
                           embargo = NULL,
                           cost_bps = NULL,
                           bootstrap = NULL,
                           periods_per_year = 252,
                           fraction = 0.5,
                           rf_rate = NULL,
                           estimator = c("lw-cc", "lw-id", "oas", "sample", "ewma"),
                           decay = NULL,
                           dates = NULL,
                           rf = NULL,
                           date_col = NULL,
                           rf_col = NULL,
                           missing = "drop-row",
                           threads = NULL,
                           bin = NULL) {
  strategy <- match.arg(strategy)
  window <- match.arg(window)
  estimator <- match.arg(estimator)
  extra <- c(
    "--strategy", shQuote(strategy),
    "--window", shQuote(window),
    "--estimator", shQuote(estimator),
    "--periods-per-year", sprintf("%.17g", as.double(periods_per_year)),
    "--fraction", sprintf("%.17g", as.double(fraction))
  )
  if (!is.null(train_window)) extra <- c(extra, "--train-window", as.character(as.integer(train_window)))
  if (!is.null(rebalance_step)) extra <- c(extra, "--rebalance-step", as.character(as.integer(rebalance_step)))
  if (!is.null(purge)) extra <- c(extra, "--purge", as.character(as.integer(purge)))
  if (!is.null(embargo)) extra <- c(extra, "--embargo", as.character(as.integer(embargo)))
  if (!is.null(cost_bps)) extra <- c(extra, "--cost-bps", sprintf("%.17g", as.double(cost_bps)))
  if (!is.null(bootstrap)) extra <- c(extra, "--bootstrap", as.character(as.integer(bootstrap)))
  if (!is.null(rf_rate)) extra <- c(extra, "--rf", sprintf("%.17g", as.double(rf_rate)))
  if (!is.null(decay)) extra <- c(extra, "--decay", sprintf("%.17g", as.double(decay)))

  doc <- .kelly_exec(
    "backtest", returns, extra,
    dates = dates, rf = rf, date_col = date_col, rf_col = rf_col,
    missing = missing, threads = threads, bin = bin
  )
  metrics_df <- .kelly_metrics_df(doc$metrics)
  metrics_df$strategy <- as.character(doc$strategy)
  metrics_df$elapsed_ms <- as.double(doc$elapsed_ms)
  bs_df <- .kelly_bootstrap_df(doc$metrics$bootstrap)

  structure(
    list(command = "backtest", metrics = metrics_df, bootstrap = bs_df, raw = doc),
    class = c("kelly_backtest", "kelly_result")
  )
}

#' Run the full portfolio optimization and purged walk-forward pipeline (`kelly estimate`).
#'
#' Returns a tidy list with:
#'   - `$weights`: asset-level `data.frame` comparing ERC, HRP-Single, HRP-Ward,
#'     Fractional Kelly (quadratic & empirical), ERC relative RC, sample mean & vol.
#'   - `$summary`: allocator-level diagnostics `data.frame`.
#'   - `$walk_forward`: 1-row `data.frame` of out-of-sample backtest metrics (or `NULL`).
#'   - `$bootstrap`: bootstrap CI `data.frame` when `bootstrap > 0` (else `NULL`).
#'   - `$raw`: full parsed JSON list.
kelly_estimate <- function(returns,
                           fraction = 0.5,
                           rf_rate = NULL,
                           periods_per_year = 252,
                           train_window = NULL,
                           rebalance_step = NULL,
                           purge = NULL,
                           embargo = NULL,
                           cost_bps = NULL,
                           bootstrap = NULL,
                           dates = NULL,
                           rf = NULL,
                           date_col = NULL,
                           rf_col = NULL,
                           missing = "drop-row",
                           threads = NULL,
                           bin = NULL) {
  extra <- c(
    "--fraction", sprintf("%.17g", as.double(fraction)),
    "--periods-per-year", sprintf("%.17g", as.double(periods_per_year))
  )
  if (!is.null(rf_rate)) extra <- c(extra, "--rf", sprintf("%.17g", as.double(rf_rate)))
  if (!is.null(train_window)) extra <- c(extra, "--train-window", as.character(as.integer(train_window)))
  if (!is.null(rebalance_step)) extra <- c(extra, "--rebalance-step", as.character(as.integer(rebalance_step)))
  if (!is.null(purge)) extra <- c(extra, "--purge", as.character(as.integer(purge)))
  if (!is.null(embargo)) extra <- c(extra, "--embargo", as.character(as.integer(embargo)))
  if (!is.null(cost_bps)) extra <- c(extra, "--cost-bps", sprintf("%.17g", as.double(cost_bps)))
  if (!is.null(bootstrap)) extra <- c(extra, "--bootstrap", as.character(as.integer(bootstrap)))

  doc <- .kelly_exec(
    "estimate", returns, extra,
    dates = dates, rf = rf, date_col = date_col, rf_col = rf_col,
    missing = missing, threads = threads, bin = bin
  )

  weights_df <- data.frame(
    asset = as.character(doc$assets),
    erc = as.double(doc$erc$weights),
    hrp_single = as.double(doc$hrp_single$weights),
    hrp_ward = as.double(doc$hrp_ward$weights),
    kelly_quadratic = as.double(doc$kelly_quadratic$weights),
    kelly_empirical = as.double(doc$kelly_empirical$weights),
    erc_rel_rc = as.double(doc$erc$relative_risk_contributions),
    mean = as.double(doc$covariance$mean),
    volatility = as.double(doc$covariance$volatilities),
    stringsAsFactors = FALSE
  )

  summary_df <- data.frame(
    allocator = c("erc", "hrp_single", "hrp_ward", "kelly_quadratic", "kelly_empirical"),
    portfolio_volatility = c(
      as.double(doc$erc$portfolio_volatility),
      as.double(doc$hrp_single$portfolio_volatility),
      as.double(doc$hrp_ward$portfolio_volatility),
      as.double(doc$kelly_quadratic$portfolio_volatility),
      as.double(doc$kelly_empirical$portfolio_volatility)
    ),
    expected_log_growth = c(
      NA_real_,
      NA_real_,
      NA_real_,
      as.double(doc$kelly_quadratic$expected_log_growth),
      as.double(doc$kelly_empirical$expected_log_growth)
    ),
    diagnostic_residual = c(
      as.double(doc$erc$max_rc_error),
      NA_real_,
      NA_real_,
      as.double(doc$kelly_quadratic$kkt_residual),
      as.double(doc$kelly_empirical$kkt_residual)
    ),
    iterations = c(
      as.integer(doc$erc$iterations),
      NA_integer_,
      NA_integer_,
      as.integer(doc$kelly_quadratic$iterations),
      as.integer(doc$kelly_empirical$iterations)
    ),
    converged = c(
      isTRUE(doc$erc$converged),
      TRUE,
      TRUE,
      isTRUE(doc$kelly_quadratic$converged),
      isTRUE(doc$kelly_empirical$converged)
    ),
    stage_ms = c(
      as.double(doc$stage_ms$erc),
      as.double(doc$stage_ms$hrp_single),
      as.double(doc$stage_ms$hrp_ward),
      as.double(doc$stage_ms$kelly_quadratic),
      as.double(doc$stage_ms$kelly_empirical)
    ),
    stringsAsFactors = FALSE
  )

  wf_df <- .kelly_metrics_df(doc$walk_forward)
  bs_df <- if (!is.null(doc$walk_forward)) .kelly_bootstrap_df(doc$walk_forward$bootstrap) else NULL
  meta <- list(
    version = as.character(doc$version),
    n_periods = as.integer(doc$n_periods),
    n_assets = as.integer(doc$n_assets),
    threads = as.integer(doc$threads),
    lw_shrinkage_intensity = .kelly_null_to_na(doc$covariance$shrinkage_intensity),
    elapsed_ms = as.double(doc$elapsed_ms),
    load_ms = as.double(doc$load_ms),
    compute_ms = as.double(doc$compute_ms)
  )

  structure(
    list(
      command = "estimate",
      weights = weights_df,
      summary = summary_df,
      walk_forward = wf_df,
      bootstrap = bs_df,
      meta = meta,
      raw = doc
    ),
    class = c("kelly_estimate", "kelly_result")
  )
}

#' Unified entry point dispatching to `kelly_estimate`, `kelly_erc`, `kelly_hrp`,
#' `kelly_allocate`, `kelly_backtest`, or `kelly_cov`.
kelly <- function(returns,
                  command = c("estimate", "erc", "hrp", "kelly", "backtest", "cov"),
                  ...) {
  command <- match.arg(command)
  switch(
    command,
    estimate = kelly_estimate(returns, ...),
    erc = kelly_erc(returns, ...),
    hrp = kelly_hrp(returns, ...),
    kelly = kelly_allocate(returns, ...),
    backtest = kelly_backtest(returns, ...),
    cov = kelly_cov(returns, ...)
  )
}

print.kelly_result <- function(x, ...) {
  cat(sprintf("<kelly_result: %s>\n", x$command))
  if (!is.null(x$meta)) {
    cat(sprintf(
      "Panel: %d periods x %d assets | LW-CC delta = %.6f | %.2f ms\n",
      x$meta$n_periods, x$meta$n_assets, x$meta$lw_shrinkage_intensity, x$meta$elapsed_ms
    ))
  }
  if (!is.null(x$summary)) {
    print(x$summary, row.names = FALSE)
  } else if (!is.null(x$metrics)) {
    print(x$metrics, row.names = FALSE)
  }
  if (!is.null(x$weights)) {
    cat("\nWeights (first 6 assets):\n")
    print(utils::head(x$weights, 6L), row.names = FALSE)
  }
  invisible(x)
}

# ---------------------------------------------------------------------------
# Runnable self-test when executed directly via `Rscript wrappers/r/kelly.R`
# ---------------------------------------------------------------------------

if (sys.nframe() == 0L) {
  set.seed(42L)
  t_obs <- 200L
  n_assets <- 6L
  mkt <- rnorm(t_obs, mean = 0.0004, sd = 0.011)
  ret_mat <- matrix(mkt, nrow = t_obs, ncol = n_assets) +
    matrix(rnorm(t_obs * n_assets, mean = 0, sd = 0.008), nrow = t_obs, ncol = n_assets)
  colnames(ret_mat) <- c("SP500", "EAFE", "UST10Y", "TIPS", "GOLD", "CMDTY")

  est <- kelly_estimate(
    ret_mat,
    fraction = 0.5,
    train_window = 100L,
    rebalance_step = 20L,
    purge = 3L,
    threads = 2L
  )
  print(est)
  stopifnot(
    is.data.frame(est$weights),
    nrow(est$weights) == n_assets,
    abs(sum(est$weights$erc) - 1.0) < 1e-12,
    abs(sum(est$weights$hrp_ward) - 1.0) < 1e-12,
    est$raw$erc$max_rc_error < 1e-10,
    !is.null(est$walk_forward),
    est$walk_forward$n_folds >= 4L
  )
  cat("\nR wrapper self-test PASSED.\n")
}
