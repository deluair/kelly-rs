*! version 0.1.0  29dec2026  Zero-dependency Stata wrapper for pure-Rust kelly-cli
*! Wraps the compiled `kelly` binary via temporary CSV + `shell` and returns
*! portfolio weights, risk contributions, shrinkage diagnostics, and purged
*! walk-forward backtest metrics in both e() and r().

program define kelly, eclass
    version 16.0

    syntax varlist(numeric min=2) [if] [in] [, ///
        SUBcmd(string)        /// estimate (default) | erc | hrp | kelly | backtest | cov
        DATE(varname)         /// optional date/time identifier variable
        RFVar(varname numeric) /// optional per-period risk-free return variable
        RF(real 0)            /// constant per-period risk-free rate (default 0)
        ESTimator(string)     /// lw-cc | lw-id | oas | sample | ewma
        DECay(real -1)        /// EWMA decay lambda in (0, 1)
        METHod(string)        /// ERC solver: hybrid | ccd | newton
        LINKage(string)       /// HRP linkage: single | complete | average | ward
        METRic(string)        /// HRP distance: euclidean | angular
        OBJective(string)     /// Kelly objective: empirical | quad
        FRACtion(real 0.5)    /// Fractional Kelly multiplier kappa in (0, 1]
        MAXWeight(real 1)     /// Upper per-asset weight bound for `kelly`
        STRATegy(string)      /// Backtest strategy: erc|hrp|hrp-ward|kelly|kelly-emp|ew|iv
        WINdow(string)        /// Backtest window: rolling | expanding
        TRAINwindow(integer 0)   /// Rolling/expanding training window length
        REBALancestep(integer 0) /// Rebalance horizon H
        PURge(integer -1)        /// Purge gap before each test fold
        EMBARgo(integer -1)      /// Embargo gap after each test fold
        COSTbps(real -1)         /// Proportional transaction cost (bps)
        BOOTstrap(integer 0)     /// Stationary block bootstrap replicates
        PERIODsperyear(real 252) /// Annualization factor (252 daily, 12 monthly)
        MISSing(string)          /// drop-row (default) | drop-col | error
        THReads(integer 0)       /// Worker threads (0 = auto)
        BIN(string)              /// Explicit path to compiled `kelly` binary
        SAVEjson(string)         /// Optional path to persist raw JSON output
        QUIet                    /// Suppress formatted summary table
    ]

    if "`subcmd'" == "" {
        local subcmd "estimate"
    }
    local subcmd = lower(trim("`subcmd'"))
    if !inlist("`subcmd'", "estimate", "erc", "hrp", "kelly", "backtest", "cov") {
        di as err "kelly: invalid subcmd(`subcmd'); expected estimate, erc, hrp, kelly, backtest, or cov"
        exit 198
    }

    if "`missing'" == "" {
        local missing "drop-row"
    }
    local missing = lower(trim("`missing'"))
    if !inlist("`missing'", "drop-row", "drop-col", "error") {
        di as err "kelly: invalid missing(`missing'); expected drop-row, drop-col, or error"
        exit 198
    }

    marksample touse, novarlist
    quietly count if `touse'
    if r(N) < 2 {
        di as err "kelly: insufficient observations (`r(N)' selected; need at least 2)"
        exit 2001
    }

    * Locate compiled `kelly` binary (zero external packages)
    local ado_dir ""
    capture quietly findfile kelly.ado
    if _rc == 0 {
        local ado_path `"`r(fn)'"'
        mata: st_local("ado_dir", _kelly_parent_dir(st_local("ado_path")))
    }

    local env_kelly : environment KELLY_BIN
    local env_kelly_cli : environment KELLY_CLI_BIN
    local env_cargo_target : environment CARGO_TARGET_DIR
    local env_cargo_home : environment CARGO_HOME
    local env_home : environment HOME
    local env_path : environment PATH

    local kelly_bin ""
    mata: st_local("kelly_bin", _kelly_find_binary(st_local("bin"), st_local("ado_dir")))
    if `"`kelly_bin'"' == "" {
        di as err "kelly: could not locate compiled `kelly` Rust binary."
        di as err "       Build with `cargo build --release` in kelly-rs, set KELLY_BIN, or pass bin(/path/to/kelly)."
        exit 601
    }

    tempfile tmpcsv tmpjson tmperr

    * Export selected observations to temporary CSV at full IEEE-754 precision
    mata: _kelly_write_csv(st_local("tmpcsv"), st_local("varlist"), st_local("touse"), st_local("date"), st_local("rfvar"))

    * Assemble CLI command arguments
    local cli_opts `"--input "`tmpcsv'" --output "`tmpjson'" --date-col _kelly_date --missing `missing'"'
    if "`rfvar'" != "" {
        local cli_opts `"`cli_opts' --rf-col _kelly_rf"'
    }
    if `threads' > 0 {
        local cli_opts `"`cli_opts' --threads `threads'"'
    }
    if "`estimator'" != "" {
        local cli_opts `"`cli_opts' --estimator `estimator'"'
    }
    if `decay' > 0 {
        local cli_opts `"`cli_opts' --decay `decay'"'
    }
    if "`subcmd'" == "erc" & "`method'" != "" {
        local cli_opts `"`cli_opts' --method `method'"'
    }
    if "`subcmd'" == "hrp" {
        if "`linkage'" != "" local cli_opts `"`cli_opts' --linkage `linkage'"'
        if "`metric'" != ""  local cli_opts `"`cli_opts' --metric `metric'"'
    }
    if "`subcmd'" == "kelly" {
        if "`objective'" != "" local cli_opts `"`cli_opts' --objective `objective'"'
        local cli_opts `"`cli_opts' --fraction `fraction' --rf `rf'"'
        if `maxweight' < 1 {
            local cli_opts `"`cli_opts' --max-weight `maxweight'"'
        }
    }
    if inlist("`subcmd'", "estimate", "backtest") {
        local cli_opts `"`cli_opts' --fraction `fraction' --rf `rf' --periods-per-year `periodsperyear'"'
        if `trainwindow' > 0    local cli_opts `"`cli_opts' --train-window `trainwindow'"'
        if `rebalancestep' > 0  local cli_opts `"`cli_opts' --rebalance-step `rebalancestep'"'
        if `purge' >= 0         local cli_opts `"`cli_opts' --purge `purge'"'
        if `embargo' >= 0       local cli_opts `"`cli_opts' --embargo `embargo'"'
        if `costbps' >= 0       local cli_opts `"`cli_opts' --cost-bps `costbps'"'
        if `bootstrap' > 0      local cli_opts `"`cli_opts' --bootstrap `bootstrap'"'
    }
    if "`subcmd'" == "backtest" {
        if "`strategy'" != "" local cli_opts `"`cli_opts' --strategy `strategy'"'
        if "`window'" != ""   local cli_opts `"`cli_opts' --window `window'"'
    }

    local null_dev "/dev/null"
    if "`c(os)'" == "Windows" {
        local null_dev "NUL"
    }

    local cmdline `""`kelly_bin'" `subcmd' `cli_opts' > "`null_dev'" 2> "`tmperr'""'
    quietly shell `cmdline'

    * Verify JSON output exists and is non-empty; surface Rust stderr on failure
    local json_ok = 0
    mata: st_local("json_ok", strofreal(_kelly_file_nonempty(st_local("tmpjson"))))
    if `json_ok' == 0 {
        di as err "kelly: Rust engine (`subcmd') failed."
        mata: _kelly_print_file_err(st_local("tmperr"))
        exit 198
    }

    if `"`savejson'"' != "" {
        quietly copy `"`tmpjson'"' `"`savejson'"', replace
    }

    * Parse JSON and store matrices/scalars/locals into e()
    ereturn clear
    mata: _kelly_publish_results(st_local("tmpjson"), st_local("subcmd"), st_local("kelly_bin"), 1)

    * Mirror scalars, macros, and primary matrices into r() without clearing e()
    _kelly_store_r, json(`"`tmpjson'"') subcmd("`subcmd'") bin(`"`kelly_bin'"')

    if "`quiet'" == "" {
        _kelly_display, subcmd("`subcmd'")
    }
end

program define _kelly_store_r, rclass
    version 16.0
    syntax, JSON(string) SUBcmd(string) BIN(string)
    mata: _kelly_publish_results(st_local("json"), st_local("subcmd"), st_local("bin"), 0)
end

program define _kelly_display
    version 16.0
    syntax, SUBcmd(string)

    di as txt _n "{hline 72}"
    di as txt "kelly-rs (pure Rust CLI) — subcommand: " as res "`subcmd'"
    if !missing(e(N)) & !missing(e(n_assets)) {
        di as txt "Panel: " as res %9.0fc e(N) as txt " periods x " as res e(n_assets) as txt " assets" ///
            "  |  Elapsed: " as res %6.2f e(elapsed_ms) as txt " ms"
    }
    else if !missing(e(elapsed_ms)) {
        di as txt "Elapsed: " as res %6.2f e(elapsed_ms) as txt " ms"
    }
    di as txt "{hline 72}"

    if "`subcmd'" == "estimate" {
        di as txt "  LW-CC Shrinkage delta     : " as res %12.6f e(lw_shrinkage)
        di as txt "  ERC Portfolio Volatility  : " as res %12.6f e(erc_vol) ///
            as txt "  (max RC err = " as res %9.2e e(erc_max_rc_err) as txt ")"
        di as txt "  HRP (Single) Volatility   : " as res %12.6f e(hrp_single_vol)
        di as txt "  HRP (Ward) Volatility     : " as res %12.6f e(hrp_ward_vol)
        di as txt "  Kelly (Quad) Log-Growth   : " as res %12.6f e(kelly_quad_log_growth) ///
            as txt "  (vol = " as res %8.6f e(kelly_quad_vol) as txt ")"
        di as txt "  Kelly (Emp.) Log-Growth   : " as res %12.6f e(kelly_emp_log_growth) ///
            as txt "  (vol = " as res %8.6f e(kelly_emp_vol) as txt ")"
        if !missing(e(wf_folds)) {
            di as txt "  Walk-Forward (" as res e(wf_folds) as txt " folds, " as res e(wf_oos_periods) as txt " OOS): " ///
                as txt "Ann. Sharpe = " as res %7.4f e(wf_sharpe) ///
                as txt "  Max DD = " as res %6.2f 100*e(wf_max_dd) as txt "%"
        }
    }
    else if "`subcmd'" == "erc" {
        di as txt "  Portfolio Volatility : " as res %12.6f e(erc_vol)
        di as txt "  Max RC Error         : " as res %12.3e e(erc_max_rc_err)
        di as txt "  Iterations           : " as res %12.0f e(erc_iters)
    }
    else if "`subcmd'" == "hrp" {
        di as txt "  Portfolio Volatility : " as res %12.6f e(hrp_vol)
    }
    else if "`subcmd'" == "kelly" {
        di as txt "  Expected Log-Growth  : " as res %12.6f e(kelly_log_growth)
        di as txt "  Portfolio Volatility : " as res %12.6f e(kelly_vol)
        di as txt "  Cash Weight          : " as res %12.6f e(kelly_cash)
        di as txt "  KKT Residual         : " as res %12.3e e(kelly_kkt)
    }
    else if "`subcmd'" == "backtest" {
        di as txt "  Strategy             : " as res e(strategy)
        di as txt "  Folds / OOS Periods  : " as res e(wf_folds) as txt " / " as res e(wf_oos_periods)
        di as txt "  CAGR                 : " as res %11.2f 100*e(wf_cagr) as txt "%"
        di as txt "  Annualized Sharpe    : " as res %12.4f e(wf_sharpe)
        di as txt "  Max Drawdown         : " as res %11.2f 100*e(wf_max_dd) as txt "%"
        di as txt "  PSR / DSR            : " as res %7.4f e(wf_psr) as txt " / " as res %7.4f e(wf_dsr)
    }
    else if "`subcmd'" == "cov" {
        di as txt "  Estimator            : " as res e(cov_estimator)
        di as txt "  Shrinkage Intensity  : " as res %12.6f e(cov_shrinkage)
        di as txt "  Trace                : " as res %12.6f e(cov_trace)
    }
    di as txt "{hline 72}"
end

* ===========================================================================
* Pure Mata helpers: binary discovery, lossless CSV writer, RFC 8259 JSON parser
* ===========================================================================

capture mata: mata drop _kelly_parent_dir() _kelly_file_nonempty() _kelly_print_file_err() ///
    _kelly_find_binary() _kelly_csv_escape() _kelly_write_csv() ///
    _kelly_j_skip_ws() _kelly_j_read_str() _kelly_j_read_num() ///
    _kelly_j_parse_val() _kelly_j_parse_obj() _kelly_j_parse_arr() ///
    _kelly_j_parse() _kelly_j_num() _kelly_j_str() _kelly_j_vec() _kelly_j_svec() ///
    _kelly_emit_scalar() _kelly_emit_local() _kelly_emit_mat() _kelly_publish_results()

mata:
mata set matastrict on

struct _KellyJsonState {
    string scalar s
    real scalar n
    real scalar pos
    string colvector num_keys
    real colvector num_vals
    real scalar n_num
    string colvector str_keys
    string colvector str_vals
    real scalar n_str
    string colvector vec_keys
    real colvector vec_start
    real colvector vec_len
    real rowvector vec_data
    real scalar n_vec
    string colvector svec_keys
    real colvector svec_start
    real colvector svec_len
    string rowvector svec_data
    real scalar n_svec
}

string scalar _kelly_parent_dir(string scalar filepath)
{
    string scalar d, f
    d = ""
    f = ""
    pathsplit(filepath, d, f)
    return(d)
}

real scalar _kelly_file_nonempty(string scalar filepath)
{
    real scalar fh, ok
    string scalar line
    if (!fileexists(filepath)) return(0)
    fh = _fopen(filepath, "r")
    if (fh < 0) return(0)
    line = fget(fh)
    ok = (line != J(0, 0, ""))
    fclose(fh)
    return(ok)
}

void _kelly_print_file_err(string scalar filepath)
{
    real scalar fh
    string scalar line
    if (!fileexists(filepath)) return
    fh = _fopen(filepath, "r")
    if (fh < 0) return
    while ((line = fget(fh)) != J(0, 0, "")) {
        errprintf("  %s\n", line)
    }
    fclose(fh)
}

string scalar _kelly_find_binary(string scalar explicit_bin, string scalar ado_dir)
{
    string scalar exe_name, cand, env_val, home_dir, cargo_home, path_env, sep
    string rowvector cands, pdirs
    real scalar i

    exe_name = (c("os") == "Windows" ? "kelly.exe" : "kelly")

    if (strtrim(explicit_bin) != "") {
        cand = strtrim(explicit_bin)
        if (fileexists(cand)) return(cand)
        return("")
    }

    cands = J(1, 0, "")

    env_val = st_local("env_kelly")
    if (env_val != "") cands = (cands, env_val)
    env_val = st_local("env_kelly_cli")
    if (env_val != "") cands = (cands, env_val)

    env_val = st_local("env_cargo_target")
    if (env_val != "") {
        cands = (cands, pathjoin(pathjoin(env_val, "release"), exe_name))
        cands = (cands, pathjoin(pathjoin(env_val, "debug"), exe_name))
    }

    if (ado_dir != "") {
        cands = (cands, pathjoin(ado_dir, "../../target/release/" + exe_name))
        cands = (cands, pathjoin(ado_dir, "../../target/debug/" + exe_name))
    }

    cands = (cands, pathjoin(pwd(), "target/release/" + exe_name))
    cands = (cands, pathjoin(pwd(), "target/debug/" + exe_name))

    path_env = st_local("env_path")
    if (path_env != "") {
        sep = (c("os") == "Windows" ? ";" : ":")
        pdirs = tokens(path_env, sep)
        for (i = 1; i <= cols(pdirs); i++) {
            if (pdirs[i] != sep && strtrim(pdirs[i]) != "") {
                cands = (cands, pathjoin(pdirs[i], exe_name))
                if (c("os") != "Windows") {
                    cands = (cands, pathjoin(pdirs[i], "kelly-cli"))
                }
            }
        }
    }

    cargo_home = st_local("env_cargo_home")
    if (cargo_home == "") {
        home_dir = st_local("env_home")
        if (home_dir != "") cargo_home = pathjoin(home_dir, ".cargo")
    }
    if (cargo_home != "") {
        cands = (cands, pathjoin(pathjoin(cargo_home, "bin"), exe_name))
    }

    for (i = 1; i <= cols(cands); i++) {
        if (cands[i] != "" && fileexists(cands[i])) {
            return(cands[i])
        }
    }
    return("")
}

string scalar _kelly_csv_escape(string scalar val)
{
    if (strpos(val, ",") > 0 || strpos(val, char(34)) > 0 || strpos(val, char(10)) > 0) {
        return(char(34) + subinstr(val, char(34), char(34) + char(34), .) + char(34))
    }
    return(val)
}

void _kelly_write_csv(
    string scalar filepath,
    string scalar varlist_str,
    string scalar touse_var,
    string scalar date_var,
    string scalar rf_var)
{
    string rowvector vars
    real matrix X
    real colvector rf_col, d_num
    string colvector d_str
    real scalar fh, n_obs, n_assets, t, j, has_rf, has_date, date_is_str
    string scalar hdr, line, cell

    vars = tokens(varlist_str)
    n_assets = cols(vars)
    X = st_data(., vars, touse_var)
    n_obs = rows(X)

    has_rf = (strtrim(rf_var) != "")
    if (has_rf) {
        rf_col = st_data(., rf_var, touse_var)
    }

    has_date = (strtrim(date_var) != "")
    date_is_str = 0
    if (has_date) {
        date_is_str = st_isstrvar(date_var)
        if (date_is_str) {
            d_str = st_sdata(., date_var, touse_var)
        }
        else {
            d_num = st_data(., date_var, touse_var)
        }
    }

    fh = fopen(filepath, "w")
    hdr = "_kelly_date"
    for (j = 1; j <= n_assets; j++) {
        hdr = hdr + "," + _kelly_csv_escape(vars[j])
    }
    if (has_rf) {
        hdr = hdr + ",_kelly_rf"
    }
    fput(fh, hdr)

    for (t = 1; t <= n_obs; t++) {
        if (has_date) {
            if (date_is_str) {
                line = _kelly_csv_escape(d_str[t])
            }
            else if (missing(d_num[t])) {
                line = strofreal(t)
            }
            else {
                line = strtrim(strofreal(d_num[t], "%20.0g"))
            }
        }
        else {
            line = "T" + strofreal(t)
        }

        for (j = 1; j <= n_assets; j++) {
            if (missing(X[t, j])) {
                line = line + ","
            }
            else {
                cell = strtrim(strofreal(X[t, j], "%26.16e"))
                line = line + "," + cell
            }
        }

        if (has_rf) {
            if (missing(rf_col[t])) {
                line = line + ","
            }
            else {
                line = line + "," + strtrim(strofreal(rf_col[t], "%26.16e"))
            }
        }
        fput(fh, line)
    }
    fclose(fh)
}

void _kelly_j_skip_ws(struct _KellyJsonState scalar st)
{
    string scalar ch
    while (st.pos <= st.n) {
        ch = substr(st.s, st.pos, 1)
        if (ch == " " || ch == char(9) || ch == char(10) || ch == char(13)) {
            st.pos = st.pos + 1
        }
        else {
            break
        }
    }
}

string scalar _kelly_j_read_str(struct _KellyJsonState scalar st)
{
    string scalar out, ch, esc
    out = ""
    st.pos = st.pos + 1 // consume opening '"'
    while (st.pos <= st.n) {
        ch = substr(st.s, st.pos, 1)
        st.pos = st.pos + 1
        if (ch == char(34)) {
            return(out)
        }
        if (ch == "\" && st.pos <= st.n) {
            esc = substr(st.s, st.pos, 1)
            st.pos = st.pos + 1
            if (esc == "n") out = out + char(10)
            else if (esc == "r") out = out + char(13)
            else if (esc == "t") out = out + char(9)
            else if (esc == "u" && st.pos + 3 <= st.n) {
                st.pos = st.pos + 4
            }
            else out = out + esc
        }
        else {
            out = out + ch
        }
    }
    return(out)
}

real scalar _kelly_j_read_num(struct _KellyJsonState scalar st)
{
    real scalar start_p
    string scalar ch, tok
    start_p = st.pos
    while (st.pos <= st.n) {
        ch = substr(st.s, st.pos, 1)
        if (strpos("0123456789+-eE.", ch) > 0) {
            st.pos = st.pos + 1
        }
        else {
            break
        }
    }
    tok = substr(st.s, start_p, st.pos - start_p)
    return(strtoreal(tok))
}

void _kelly_j_parse_obj(struct _KellyJsonState scalar st, string scalar prefix)
{
    string scalar key, full_key, ch
    st.pos = st.pos + 1 // consume '{'
    _kelly_j_skip_ws(st)
    if (st.pos <= st.n && substr(st.s, st.pos, 1) == "}") {
        st.pos = st.pos + 1
        return
    }
    while (st.pos <= st.n) {
        _kelly_j_skip_ws(st)
        key = _kelly_j_read_str(st)
        full_key = (prefix == "" ? key : prefix + "." + key)
        _kelly_j_skip_ws(st)
        if (st.pos <= st.n && substr(st.s, st.pos, 1) == ":") {
            st.pos = st.pos + 1
        }
        _kelly_j_parse_val(st, full_key)
        _kelly_j_skip_ws(st)
        if (st.pos > st.n) break
        ch = substr(st.s, st.pos, 1)
        if (ch == "}") {
            st.pos = st.pos + 1
            return
        }
        if (ch == ",") {
            st.pos = st.pos + 1
        }
        else {
            break
        }
    }
}

void _kelly_j_parse_arr(struct _KellyJsonState scalar st, string scalar prefix)
{
    real rowvector rbuf
    string rowvector sbuf
    real scalar kind, idx, v, start_idx
    string scalar ch, sv

    st.pos = st.pos + 1 // consume '['
    _kelly_j_skip_ws(st)
    if (st.pos <= st.n && substr(st.s, st.pos, 1) == "]") {
        st.pos = st.pos + 1
        return
    }

    rbuf = J(1, 0, .)
    sbuf = J(1, 0, "")
    kind = 0 // 0=unknown, 1=numeric, 2=string, 3=nested
    idx = 0

    while (st.pos <= st.n) {
        _kelly_j_skip_ws(st)
        if (st.pos > st.n) break
        ch = substr(st.s, st.pos, 1)
        idx = idx + 1
        if (ch == char(34)) {
            sv = _kelly_j_read_str(st)
            if (kind == 0 || kind == 2) {
                kind = 2
                sbuf = (sbuf, sv)
            }
        }
        else if (ch == "{" || ch == "[") {
            kind = 3
            _kelly_j_parse_val(st, prefix + "." + strofreal(idx))
        }
        else if (substr(st.s, st.pos, 4) == "null") {
            st.pos = st.pos + 4
            if (kind == 0 || kind == 1) {
                kind = 1
                rbuf = (rbuf, .)
            }
        }
        else if (substr(st.s, st.pos, 4) == "true") {
            st.pos = st.pos + 4
            if (kind == 0 || kind == 1) {
                kind = 1
                rbuf = (rbuf, 1)
            }
        }
        else if (substr(st.s, st.pos, 5) == "false") {
            st.pos = st.pos + 5
            if (kind == 0 || kind == 1) {
                kind = 1
                rbuf = (rbuf, 0)
            }
        }
        else {
            v = _kelly_j_read_num(st)
            if (kind == 0 || kind == 1) {
                kind = 1
                rbuf = (rbuf, v)
            }
        }

        _kelly_j_skip_ws(st)
        if (st.pos > st.n) break
        ch = substr(st.s, st.pos, 1)
        if (ch == "]") {
            st.pos = st.pos + 1
            break
        }
        if (ch == ",") {
            st.pos = st.pos + 1
        }
        else {
            break
        }
    }

    if (kind == 1 && cols(rbuf) > 0) {
        start_idx = cols(st.vec_data) + 1
        st.vec_data = (st.vec_data, rbuf)
        st.n_vec = st.n_vec + 1
        st.vec_keys = (st.vec_keys \ prefix)
        st.vec_start = (st.vec_start \ start_idx)
        st.vec_len = (st.vec_len \ cols(rbuf))
    }
    else if (kind == 2 && cols(sbuf) > 0) {
        start_idx = cols(st.svec_data) + 1
        st.svec_data = (st.svec_data, sbuf)
        st.n_svec = st.n_svec + 1
        st.svec_keys = (st.svec_keys \ prefix)
        st.svec_start = (st.svec_start \ start_idx)
        st.svec_len = (st.svec_len \ cols(sbuf))
    }
}

void _kelly_j_parse_val(struct _KellyJsonState scalar st, string scalar prefix)
{
    string scalar ch, sv
    real scalar v
    _kelly_j_skip_ws(st)
    if (st.pos > st.n) return
    ch = substr(st.s, st.pos, 1)
    if (ch == "{") {
        _kelly_j_parse_obj(st, prefix)
    }
    else if (ch == "[") {
        _kelly_j_parse_arr(st, prefix)
    }
    else if (ch == char(34)) {
        sv = _kelly_j_read_str(st)
        st.n_str = st.n_str + 1
        st.str_keys = (st.str_keys \ prefix)
        st.str_vals = (st.str_vals \ sv)
    }
    else if (substr(st.s, st.pos, 4) == "true") {
        st.pos = st.pos + 4
        st.n_num = st.n_num + 1
        st.num_keys = (st.num_keys \ prefix)
        st.num_vals = (st.num_vals \ 1)
    }
    else if (substr(st.s, st.pos, 5) == "false") {
        st.pos = st.pos + 5
        st.n_num = st.n_num + 1
        st.num_keys = (st.num_keys \ prefix)
        st.num_vals = (st.num_vals \ 0)
    }
    else if (substr(st.s, st.pos, 4) == "null") {
        st.pos = st.pos + 4
    }
    else {
        v = _kelly_j_read_num(st)
        st.n_num = st.n_num + 1
        st.num_keys = (st.num_keys \ prefix)
        st.num_vals = (st.num_vals \ v)
    }
}

struct _KellyJsonState scalar _kelly_j_parse(string scalar filepath)
{
    struct _KellyJsonState scalar st
    real scalar fh
    string scalar line, content

    fh = fopen(filepath, "r")
    content = ""
    while ((line = fget(fh)) != J(0, 0, "")) {
        content = content + line + char(10)
    }
    fclose(fh)

    st.s = content
    st.n = strlen(content)
    st.pos = 1
    st.num_keys = J(0, 1, "")
    st.num_vals = J(0, 1, .)
    st.n_num = 0
    st.str_keys = J(0, 1, "")
    st.str_vals = J(0, 1, "")
    st.n_str = 0
    st.vec_keys = J(0, 1, "")
    st.vec_start = J(0, 1, .)
    st.vec_len = J(0, 1, .)
    st.vec_data = J(1, 0, .)
    st.n_vec = 0
    st.svec_keys = J(0, 1, "")
    st.svec_start = J(0, 1, .)
    st.svec_len = J(0, 1, .)
    st.svec_data = J(1, 0, "")
    st.n_svec = 0

    _kelly_j_parse_val(st, "")
    return(st)
}

real scalar _kelly_j_num(struct _KellyJsonState scalar st, string scalar key)
{
    real scalar i
    for (i = 1; i <= st.n_num; i++) {
        if (st.num_keys[i] == key) return(st.num_vals[i])
    }
    return(.)
}

string scalar _kelly_j_str(struct _KellyJsonState scalar st, string scalar key)
{
    real scalar i
    for (i = 1; i <= st.n_str; i++) {
        if (st.str_keys[i] == key) return(st.str_vals[i])
    }
    return("")
}

real rowvector _kelly_j_vec(struct _KellyJsonState scalar st, string scalar key)
{
    real scalar i, s0, l0
    for (i = 1; i <= st.n_vec; i++) {
        if (st.vec_keys[i] == key) {
            s0 = st.vec_start[i]
            l0 = st.vec_len[i]
            return(st.vec_data[1, s0..(s0 + l0 - 1)])
        }
    }
    return(J(1, 0, .))
}

string rowvector _kelly_j_svec(struct _KellyJsonState scalar st, string scalar key)
{
    real scalar i, s0, l0
    for (i = 1; i <= st.n_svec; i++) {
        if (st.svec_keys[i] == key) {
            s0 = st.svec_start[i]
            l0 = st.svec_len[i]
            return(st.svec_data[1, s0..(s0 + l0 - 1)])
        }
    }
    return(J(1, 0, ""))
}

void _kelly_emit_scalar(real scalar is_eclass, string scalar name, real scalar val)
{
    string scalar cmd
    if (missing(val)) return
    cmd = (is_eclass ? "ereturn" : "return") + " scalar " + name + " = " + strtrim(strofreal(val, "%26.17g"))
    stata(cmd)
}

void _kelly_emit_local(real scalar is_eclass, string scalar name, string scalar val)
{
    string scalar cmd
    if (val == "") return
    cmd = (is_eclass ? "ereturn" : "return") + " local " + name + " " + char(96) + char(34) + val + char(34) + char(39)
    stata(cmd)
}

void _kelly_emit_mat(
    real scalar is_eclass,
    string scalar name,
    real matrix M,
    string rowvector cnames,
    string colvector rnames,
    real scalar do_post)
{
    string scalar tmp, cmd
    string matrix cstripe, rstripe

    if (rows(M) == 0 || cols(M) == 0) return
    tmp = st_tempname()
    st_matrix(tmp, M)
    if (cols(cnames) == cols(M)) {
        cstripe = (J(cols(M), 1, ""), cnames')
        st_matrixcolstripe(tmp, cstripe)
    }
    if (rows(rnames) == rows(M)) {
        rstripe = (J(rows(M), 1, ""), rnames)
        st_matrixrowstripe(tmp, rstripe)
    }
    if (do_post && is_eclass) {
        cmd = "ereturn post " + tmp
    }
    else {
        cmd = (is_eclass ? "ereturn" : "return") + " matrix " + name + " = " + tmp
    }
    stata(cmd)
}

void _kelly_publish_results(
    string scalar json_path,
    string scalar subcmd,
    string scalar bin_path,
    real scalar is_eclass)
{
    struct _KellyJsonState scalar doc
    string rowvector assets
    string scalar assets_str, wf_prefix
    real rowvector w1, w2, w3, w4, w5, ci
    real matrix W
    real scalar n_assets, n_obs, j

    doc = _kelly_j_parse(json_path)
    assets = _kelly_j_svec(doc, "assets")
    n_assets = cols(assets)
    assets_str = ""
    for (j = 1; j <= n_assets; j++) {
        assets_str = assets_str + (j > 1 ? " " : "") + assets[j]
    }

    // Post primary weight vector e(b) first (ereturn post clears prior e())
    if (subcmd == "estimate") {
        w1 = _kelly_j_vec(doc, "erc.weights")
        if (is_eclass && cols(w1) > 0) {
            _kelly_emit_mat(1, "b", w1, assets, ("erc"), 1)
        }
        w2 = _kelly_j_vec(doc, "hrp_single.weights")
        w3 = _kelly_j_vec(doc, "hrp_ward.weights")
        w4 = _kelly_j_vec(doc, "kelly_quadratic.weights")
        w5 = _kelly_j_vec(doc, "kelly_empirical.weights")
        if (cols(w1) == n_assets && cols(w2) == n_assets && cols(w3) == n_assets && cols(w4) == n_assets && cols(w5) == n_assets) {
            W = (w1 \ w2 \ w3 \ w4 \ w5)
            _kelly_emit_mat(is_eclass, "weights", W, assets, ("erc" \ "hrp_single" \ "hrp_ward" \ "kelly_quad" \ "kelly_emp"), 0)
        }
        _kelly_emit_mat(is_eclass, "w_erc", w1, assets, ("weight"), 0)
        _kelly_emit_mat(is_eclass, "w_hrp_single", w2, assets, ("weight"), 0)
        _kelly_emit_mat(is_eclass, "w_hrp_ward", w3, assets, ("weight"), 0)
        _kelly_emit_mat(is_eclass, "w_kelly_quad", w4, assets, ("weight"), 0)
        _kelly_emit_mat(is_eclass, "w_kelly_emp", w5, assets, ("weight"), 0)

        _kelly_emit_scalar(is_eclass, "N", _kelly_j_num(doc, "n_periods"))
        _kelly_emit_scalar(is_eclass, "n_assets", _kelly_j_num(doc, "n_assets"))
        _kelly_emit_scalar(is_eclass, "threads", _kelly_j_num(doc, "threads"))
        _kelly_emit_scalar(is_eclass, "elapsed_ms", _kelly_j_num(doc, "elapsed_ms"))
        _kelly_emit_scalar(is_eclass, "load_ms", _kelly_j_num(doc, "load_ms"))
        _kelly_emit_scalar(is_eclass, "compute_ms", _kelly_j_num(doc, "compute_ms"))

        _kelly_emit_scalar(is_eclass, "lw_shrinkage", _kelly_j_num(doc, "covariance.shrinkage_intensity"))
        _kelly_emit_scalar(is_eclass, "cov_trace", _kelly_j_num(doc, "covariance.trace"))
        _kelly_emit_scalar(is_eclass, "cov_frob_sq", _kelly_j_num(doc, "covariance.frobenius_norm_sq"))

        _kelly_emit_scalar(is_eclass, "erc_vol", _kelly_j_num(doc, "erc.portfolio_volatility"))
        _kelly_emit_scalar(is_eclass, "erc_max_rc_err", _kelly_j_num(doc, "erc.max_rc_error"))
        _kelly_emit_scalar(is_eclass, "erc_grad_norm", _kelly_j_num(doc, "erc.grad_norm_inf"))
        _kelly_emit_scalar(is_eclass, "erc_iters", _kelly_j_num(doc, "erc.iterations"))
        _kelly_emit_scalar(is_eclass, "erc_converged", _kelly_j_num(doc, "erc.converged"))

        _kelly_emit_scalar(is_eclass, "hrp_single_vol", _kelly_j_num(doc, "hrp_single.portfolio_volatility"))
        _kelly_emit_scalar(is_eclass, "hrp_ward_vol", _kelly_j_num(doc, "hrp_ward.portfolio_volatility"))

        _kelly_emit_scalar(is_eclass, "kelly_quad_log_growth", _kelly_j_num(doc, "kelly_quadratic.expected_log_growth"))
        _kelly_emit_scalar(is_eclass, "kelly_quad_vol", _kelly_j_num(doc, "kelly_quadratic.portfolio_volatility"))
        _kelly_emit_scalar(is_eclass, "kelly_quad_sharpe", _kelly_j_num(doc, "kelly_quadratic.sharpe_ratio"))
        _kelly_emit_scalar(is_eclass, "kelly_quad_cash", _kelly_j_num(doc, "kelly_quadratic.cash_weight"))
        _kelly_emit_scalar(is_eclass, "kelly_quad_kkt", _kelly_j_num(doc, "kelly_quadratic.kkt_residual"))
        _kelly_emit_scalar(is_eclass, "kelly_quad_iters", _kelly_j_num(doc, "kelly_quadratic.iterations"))

        _kelly_emit_scalar(is_eclass, "kelly_emp_log_growth", _kelly_j_num(doc, "kelly_empirical.expected_log_growth"))
        _kelly_emit_scalar(is_eclass, "kelly_emp_vol", _kelly_j_num(doc, "kelly_empirical.portfolio_volatility"))
        _kelly_emit_scalar(is_eclass, "kelly_emp_sharpe", _kelly_j_num(doc, "kelly_empirical.sharpe_ratio"))
        _kelly_emit_scalar(is_eclass, "kelly_emp_cash", _kelly_j_num(doc, "kelly_empirical.cash_weight"))
        _kelly_emit_scalar(is_eclass, "kelly_emp_kkt", _kelly_j_num(doc, "kelly_empirical.kkt_residual"))
        _kelly_emit_scalar(is_eclass, "kelly_emp_iters", _kelly_j_num(doc, "kelly_empirical.iterations"))
    }
    else if (subcmd == "erc") {
        w1 = _kelly_j_vec(doc, "erc.weights")
        if (is_eclass && cols(w1) > 0) {
            _kelly_emit_mat(1, "b", w1, assets, ("erc"), 1)
        }
        _kelly_emit_mat(is_eclass, "weights", w1, assets, ("weight"), 0)
        _kelly_emit_mat(is_eclass, "rc", _kelly_j_vec(doc, "erc.risk_contributions"), assets, ("rc"), 0)
        _kelly_emit_mat(is_eclass, "rel_rc", _kelly_j_vec(doc, "erc.relative_risk_contributions"), assets, ("rel_rc"), 0)
        _kelly_emit_mat(is_eclass, "mrc", _kelly_j_vec(doc, "erc.marginal_risk_contributions"), assets, ("mrc"), 0)
        _kelly_emit_scalar(is_eclass, "n_assets", n_assets)
        _kelly_emit_scalar(is_eclass, "elapsed_ms", _kelly_j_num(doc, "elapsed_ms"))
        _kelly_emit_scalar(is_eclass, "erc_vol", _kelly_j_num(doc, "erc.portfolio_volatility"))
        _kelly_emit_scalar(is_eclass, "erc_max_rc_err", _kelly_j_num(doc, "erc.max_rc_error"))
        _kelly_emit_scalar(is_eclass, "erc_grad_norm", _kelly_j_num(doc, "erc.grad_norm_inf"))
        _kelly_emit_scalar(is_eclass, "erc_iters", _kelly_j_num(doc, "erc.iterations"))
        _kelly_emit_scalar(is_eclass, "erc_converged", _kelly_j_num(doc, "erc.converged"))
        _kelly_emit_local(is_eclass, "cov_estimator", _kelly_j_str(doc, "covariance_estimator"))
    }
    else if (subcmd == "hrp") {
        w1 = _kelly_j_vec(doc, "hrp.weights")
        if (is_eclass && cols(w1) > 0) {
            _kelly_emit_mat(1, "b", w1, assets, ("hrp"), 1)
        }
        _kelly_emit_mat(is_eclass, "weights", w1, assets, ("weight"), 0)
        _kelly_emit_mat(is_eclass, "rc", _kelly_j_vec(doc, "hrp.risk_contributions"), assets, ("rc"), 0)
        _kelly_emit_mat(is_eclass, "rel_rc", _kelly_j_vec(doc, "hrp.relative_risk_contributions"), assets, ("rel_rc"), 0)
        w2 = _kelly_j_vec(doc, "hrp.seriation_order")
        if (cols(w2) > 0) {
            _kelly_emit_mat(is_eclass, "seriation", w2 :+ 1, J(1, 0, ""), ("order"), 0)
        }
        _kelly_emit_scalar(is_eclass, "n_assets", n_assets)
        _kelly_emit_scalar(is_eclass, "elapsed_ms", _kelly_j_num(doc, "elapsed_ms"))
        _kelly_emit_scalar(is_eclass, "hrp_vol", _kelly_j_num(doc, "hrp.portfolio_volatility"))
        _kelly_emit_local(is_eclass, "cov_estimator", _kelly_j_str(doc, "covariance_estimator"))
    }
    else if (subcmd == "kelly") {
        w1 = _kelly_j_vec(doc, "kelly.weights")
        if (is_eclass && cols(w1) > 0) {
            _kelly_emit_mat(1, "b", w1, assets, ("kelly"), 1)
        }
        _kelly_emit_mat(is_eclass, "weights", w1, assets, ("weight"), 0)
        _kelly_emit_scalar(is_eclass, "n_assets", n_assets)
        _kelly_emit_scalar(is_eclass, "elapsed_ms", _kelly_j_num(doc, "elapsed_ms"))
        _kelly_emit_scalar(is_eclass, "kelly_fraction", _kelly_j_num(doc, "kelly.fraction"))
        _kelly_emit_scalar(is_eclass, "kelly_cash", _kelly_j_num(doc, "kelly.cash_weight"))
        _kelly_emit_scalar(is_eclass, "kelly_log_growth", _kelly_j_num(doc, "kelly.expected_log_growth"))
        _kelly_emit_scalar(is_eclass, "kelly_quad_log_growth", _kelly_j_num(doc, "kelly.quadratic_log_growth"))
        _kelly_emit_scalar(is_eclass, "kelly_mean", _kelly_j_num(doc, "kelly.portfolio_mean"))
        _kelly_emit_scalar(is_eclass, "kelly_vol", _kelly_j_num(doc, "kelly.portfolio_volatility"))
        _kelly_emit_scalar(is_eclass, "kelly_sharpe", _kelly_j_num(doc, "kelly.sharpe_ratio"))
        _kelly_emit_scalar(is_eclass, "kelly_kkt", _kelly_j_num(doc, "kelly.kkt_residual"))
        _kelly_emit_scalar(is_eclass, "kelly_iters", _kelly_j_num(doc, "kelly.iterations"))
        _kelly_emit_scalar(is_eclass, "kelly_converged", _kelly_j_num(doc, "kelly.converged"))
        _kelly_emit_local(is_eclass, "objective", _kelly_j_str(doc, "objective"))
    }
    else if (subcmd == "cov") {
        n_obs = _kelly_j_num(doc, "covariance.n_observations")
        _kelly_emit_scalar(is_eclass, "N", n_obs)
        _kelly_emit_scalar(is_eclass, "n_assets", _kelly_j_num(doc, "covariance.n_assets"))
        _kelly_emit_scalar(is_eclass, "threads", _kelly_j_num(doc, "threads"))
        _kelly_emit_scalar(is_eclass, "elapsed_ms", _kelly_j_num(doc, "elapsed_ms"))
        _kelly_emit_scalar(is_eclass, "cov_shrinkage", _kelly_j_num(doc, "covariance.shrinkage_intensity"))
        _kelly_emit_scalar(is_eclass, "cov_trace", _kelly_j_num(doc, "covariance.trace"))
        _kelly_emit_scalar(is_eclass, "cov_frob_sq", _kelly_j_num(doc, "covariance.frobenius_norm_sq"))
        _kelly_emit_mat(is_eclass, "mean", _kelly_j_vec(doc, "covariance.mean"), assets, ("mean"), 0)
        _kelly_emit_mat(is_eclass, "vol", _kelly_j_vec(doc, "covariance.volatilities"), assets, ("vol"), 0)
        _kelly_emit_mat(is_eclass, "var", _kelly_j_vec(doc, "covariance.diag_variances"), assets, ("var"), 0)
        _kelly_emit_local(is_eclass, "cov_estimator", _kelly_j_str(doc, "covariance.estimator"))
    }
    else if (subcmd == "backtest") {
        _kelly_emit_scalar(is_eclass, "threads", _kelly_j_num(doc, "threads"))
        _kelly_emit_scalar(is_eclass, "elapsed_ms", _kelly_j_num(doc, "elapsed_ms"))
        _kelly_emit_local(is_eclass, "strategy", _kelly_j_str(doc, "strategy"))
    }

    // Walk-forward metrics (present under `walk_forward.*` in estimate or `metrics.*` in backtest)
    wf_prefix = (subcmd == "backtest" ? "metrics" : "walk_forward")
    if (subcmd == "estimate" || subcmd == "backtest") {
        if (!missing(_kelly_j_num(doc, wf_prefix + ".n_folds"))) {
            _kelly_emit_scalar(is_eclass, "wf_folds", _kelly_j_num(doc, wf_prefix + ".n_folds"))
            _kelly_emit_scalar(is_eclass, "wf_oos_periods", _kelly_j_num(doc, wf_prefix + ".n_oos_periods"))
            _kelly_emit_scalar(is_eclass, "wf_cum_return", _kelly_j_num(doc, wf_prefix + ".cumulative_return"))
            _kelly_emit_scalar(is_eclass, "wf_cagr", _kelly_j_num(doc, wf_prefix + ".cagr"))
            _kelly_emit_scalar(is_eclass, "wf_ann_mean", _kelly_j_num(doc, wf_prefix + ".annualized_mean"))
            _kelly_emit_scalar(is_eclass, "wf_ann_vol", _kelly_j_num(doc, wf_prefix + ".annualized_volatility"))
            _kelly_emit_scalar(is_eclass, "wf_sharpe_raw", _kelly_j_num(doc, wf_prefix + ".sharpe_ratio"))
            _kelly_emit_scalar(is_eclass, "wf_sharpe", _kelly_j_num(doc, wf_prefix + ".annualized_sharpe"))
            _kelly_emit_scalar(is_eclass, "wf_sortino", _kelly_j_num(doc, wf_prefix + ".annualized_sortino"))
            _kelly_emit_scalar(is_eclass, "wf_max_dd", _kelly_j_num(doc, wf_prefix + ".max_drawdown"))
            _kelly_emit_scalar(is_eclass, "wf_max_dd_dur", _kelly_j_num(doc, wf_prefix + ".max_drawdown_duration"))
            _kelly_emit_scalar(is_eclass, "wf_calmar", _kelly_j_num(doc, wf_prefix + ".calmar_ratio"))
            _kelly_emit_scalar(is_eclass, "wf_ulcer", _kelly_j_num(doc, wf_prefix + ".ulcer_index"))
            _kelly_emit_scalar(is_eclass, "wf_var", _kelly_j_num(doc, wf_prefix + ".var"))
            _kelly_emit_scalar(is_eclass, "wf_cvar", _kelly_j_num(doc, wf_prefix + ".cvar"))
            _kelly_emit_scalar(is_eclass, "wf_skewness", _kelly_j_num(doc, wf_prefix + ".skewness"))
            _kelly_emit_scalar(is_eclass, "wf_kurtosis", _kelly_j_num(doc, wf_prefix + ".kurtosis"))
            _kelly_emit_scalar(is_eclass, "wf_psr", _kelly_j_num(doc, wf_prefix + ".probabilistic_sharpe_ratio"))
            _kelly_emit_scalar(is_eclass, "wf_dsr", _kelly_j_num(doc, wf_prefix + ".deflated_sharpe_ratio"))
            _kelly_emit_scalar(is_eclass, "wf_turnover", _kelly_j_num(doc, wf_prefix + ".average_one_way_turnover"))
            _kelly_emit_scalar(is_eclass, "wf_tx_cost", _kelly_j_num(doc, wf_prefix + ".total_transaction_cost"))

            if (!missing(_kelly_j_num(doc, wf_prefix + ".bootstrap.n_replicates"))) {
                _kelly_emit_scalar(is_eclass, "wf_bs_reps", _kelly_j_num(doc, wf_prefix + ".bootstrap.n_replicates"))
                _kelly_emit_scalar(is_eclass, "wf_bs_block_len", _kelly_j_num(doc, wf_prefix + ".bootstrap.avg_block_len"))
                ci = _kelly_j_vec(doc, wf_prefix + ".bootstrap.sharpe_ann_ci")
                if (cols(ci) == 3) {
                    _kelly_emit_scalar(is_eclass, "wf_bs_sharpe_lo", ci[1])
                    _kelly_emit_scalar(is_eclass, "wf_bs_sharpe_med", ci[2])
                    _kelly_emit_scalar(is_eclass, "wf_bs_sharpe_hi", ci[3])
                }
                ci = _kelly_j_vec(doc, wf_prefix + ".bootstrap.cagr_ci")
                if (cols(ci) == 3) {
                    _kelly_emit_scalar(is_eclass, "wf_bs_cagr_lo", ci[1])
                    _kelly_emit_scalar(is_eclass, "wf_bs_cagr_med", ci[2])
                    _kelly_emit_scalar(is_eclass, "wf_bs_cagr_hi", ci[3])
                }
                ci = _kelly_j_vec(doc, wf_prefix + ".bootstrap.max_drawdown_ci")
                if (cols(ci) == 3) {
                    _kelly_emit_scalar(is_eclass, "wf_bs_mdd_lo", ci[1])
                    _kelly_emit_scalar(is_eclass, "wf_bs_mdd_med", ci[2])
                    _kelly_emit_scalar(is_eclass, "wf_bs_mdd_hi", ci[3])
                }
            }
        }
    }

    _kelly_emit_local(is_eclass, "cmd", "kelly")
    _kelly_emit_local(is_eclass, "subcmd", subcmd)
    _kelly_emit_local(is_eclass, "assets", assets_str)
    _kelly_emit_local(is_eclass, "binary", bin_path)
}

end
