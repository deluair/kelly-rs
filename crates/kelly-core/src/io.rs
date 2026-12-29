//! Zero-dependency CSV parsing/writing, date-aligned return panel loading, and
//! JSON serialization built strictly on the Rust standard library.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::thread;

use crate::error::{KellyError, Result};
use crate::linalg::{resolve_thread_count, Matrix};

/// Handling policy when non-numeric or empty cells appear in a numeric return CSV.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissingPolicy {
    /// Fail immediately with [`KellyError::ParseError`].
    Error,
    /// Drop any date row containing a missing or non-finite cell.
    DropRow,
    /// Drop any asset column containing a missing or non-finite cell.
    DropColumn,
}

/// In-memory string table parsed from an RFC-4180 CSV document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvTable {
    /// Column header names.
    pub headers: Vec<String>,
    /// Data rows (each matching `headers.len()`).
    pub rows: Vec<Vec<String>>,
}

impl CsvTable {
    /// Parses a CSV document from an in-memory string slice according to RFC 4180.
    pub fn parse_str(input: &str) -> Result<Self> {
        let content = input.strip_prefix('\u{FEFF}').unwrap_or(input);
        let bytes = content.as_bytes();
        let len = bytes.len();
        let mut records: Vec<(usize, Vec<String>)> = Vec::new();
        let mut pos = 0_usize;
        let mut line_no = 1_usize;

        while pos < len {
            // Skip completely blank trailing lines
            if bytes[pos] == b'\r' || bytes[pos] == b'\n' {
                if bytes[pos] == b'\r' && pos + 1 < len && bytes[pos + 1] == b'\n' {
                    pos += 2;
                } else {
                    pos += 1;
                }
                line_no += 1;
                continue;
            }

            let record_start_line = line_no;
            let mut fields: Vec<String> = Vec::new();
            let mut col_no = 1_usize;

            loop {
                if pos < len && bytes[pos] == b'"' {
                    // Quoted field
                    pos += 1;
                    let mut field = String::new();
                    let mut closed = false;
                    while pos < len {
                        let ch = content[pos..].chars().next();
                        let c = match ch {
                            Some(c) => c,
                            None => break,
                        };
                        if c == '"' {
                            pos += 1;
                            if pos < len && bytes[pos] == b'"' {
                                field.push('"');
                                pos += 1;
                            } else {
                                closed = true;
                                break;
                            }
                        } else {
                            if c == '\n' {
                                line_no += 1;
                            }
                            field.push(c);
                            pos += c.len_utf8();
                        }
                    }
                    if !closed {
                        return Err(KellyError::ParseError {
                            line: record_start_line,
                            column: col_no,
                            message: "unterminated quoted CSV field".to_string(),
                        });
                    }
                    fields.push(field);
                    // Expect comma, newline, or EOF after closing quote
                    if pos < len {
                        if bytes[pos] == b',' {
                            pos += 1;
                            col_no += 1;
                            continue;
                        } else if bytes[pos] == b'\r' {
                            pos += 1;
                            if pos < len && bytes[pos] == b'\n' {
                                pos += 1;
                            }
                            line_no += 1;
                            break;
                        } else if bytes[pos] == b'\n' {
                            pos += 1;
                            line_no += 1;
                            break;
                        } else {
                            return Err(KellyError::ParseError {
                                line: line_no,
                                column: col_no,
                                message: "unexpected character after closing quote in CSV"
                                    .to_string(),
                            });
                        }
                    } else {
                        break;
                    }
                } else {
                    // Unquoted field
                    let start = pos;
                    while pos < len
                        && bytes[pos] != b','
                        && bytes[pos] != b'\r'
                        && bytes[pos] != b'\n'
                    {
                        pos += 1;
                    }
                    fields.push(content[start..pos].to_string());
                    if pos < len {
                        if bytes[pos] == b',' {
                            pos += 1;
                            col_no += 1;
                            continue;
                        } else if bytes[pos] == b'\r' {
                            pos += 1;
                            if pos < len && bytes[pos] == b'\n' {
                                pos += 1;
                            }
                            line_no += 1;
                            break;
                        } else if bytes[pos] == b'\n' {
                            pos += 1;
                            line_no += 1;
                            break;
                        }
                    } else {
                        break;
                    }
                }
            }
            records.push((record_start_line, fields));
        }

        let mut iter = records.into_iter();
        let headers = match iter.next() {
            Some((_, hdr)) if !hdr.is_empty() => hdr,
            _ => {
                return Err(KellyError::EmptyInput {
                    context: "CsvTable::parse_str",
                });
            }
        };

        let ncols = headers.len();
        let mut rows = Vec::new();
        for (rec_line, fields) in iter {
            if fields.len() != ncols {
                return Err(KellyError::ParseError {
                    line: rec_line,
                    column: fields.len(),
                    message: format!(
                        "expected {ncols} CSV columns to match header, found {}",
                        fields.len()
                    ),
                });
            }
            rows.push(fields);
        }

        Ok(Self { headers, rows })
    }

    /// Reads and parses a CSV file from disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        Self::parse_str(&text)
    }

    /// Serializes the table back into RFC-4180 CSV text.
    pub fn to_csv_string(&self) -> String {
        let mut out = String::new();
        write_csv_row(&mut out, &self.headers);
        for row in &self.rows {
            write_csv_row(&mut out, row);
        }
        out
    }

    /// Writes the serialized CSV table to `path`.
    pub fn write_file(&self, path: &Path) -> Result<()> {
        fs::write(path, self.to_csv_string())?;
        Ok(())
    }

    /// Returns the number of data rows.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.rows.len()
    }

    /// Returns the number of columns.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.headers.len()
    }

    /// Finds the zero-based column index matching `name`.
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.headers.iter().position(|h| h == name)
    }

    /// Parses column `col_idx` into a vector of finite `f64` values.
    pub fn parse_f64_column(&self, col_idx: usize) -> Result<Vec<f64>> {
        if col_idx >= self.headers.len() {
            return Err(KellyError::InvalidDimension {
                context: "CsvTable::parse_f64_column",
                expected: self.headers.len(),
                actual: col_idx,
            });
        }
        let mut values = Vec::with_capacity(self.rows.len());
        for (r_idx, row) in self.rows.iter().enumerate() {
            let v = parse_finite_cell(&row[col_idx]).ok_or_else(|| KellyError::ParseError {
                line: r_idx + 2,
                column: col_idx + 1,
                message: format!("invalid f64 value `{}`", row[col_idx]),
            })?;
            values.push(v);
        }
        Ok(values)
    }

    /// Parses column `col_idx` into a vector of `i64` integers.
    pub fn parse_i64_column(&self, col_idx: usize) -> Result<Vec<i64>> {
        if col_idx >= self.headers.len() {
            return Err(KellyError::InvalidDimension {
                context: "CsvTable::parse_i64_column",
                expected: self.headers.len(),
                actual: col_idx,
            });
        }
        let mut values = Vec::with_capacity(self.rows.len());
        for (r_idx, row) in self.rows.iter().enumerate() {
            let trimmed = row[col_idx].trim();
            let v = trimmed.parse::<i64>().map_err(|_| KellyError::ParseError {
                line: r_idx + 2,
                column: col_idx + 1,
                message: format!("invalid i64 value `{trimmed}`"),
            })?;
            values.push(v);
        }
        Ok(values)
    }
}

fn write_csv_row(out: &mut String, fields: &[String]) {
    for (idx, field) in fields.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let needs_quotes = field.contains(',')
            || field.contains('"')
            || field.contains('\n')
            || field.contains('\r');
        if needs_quotes {
            out.push('"');
            for ch in field.chars() {
                if ch == '"' {
                    out.push_str("\"\"");
                } else {
                    out.push(ch);
                }
            }
            out.push('"');
        } else {
            out.push_str(field);
        }
    }
    out.push('\n');
}

fn parse_finite_cell(raw: &str) -> Option<f64> {
    let s = raw.trim();
    if s.is_empty()
        || s.eq_ignore_ascii_case("na")
        || s.eq_ignore_ascii_case("nan")
        || s.eq_ignore_ascii_case("null")
        || s.eq_ignore_ascii_case("none")
    {
        return None;
    }
    match s.parse::<f64>() {
        Ok(v) if v.is_finite() => Some(v),
        _ => None,
    }
}

/// Date-indexed cross-sectional panel of simple arithmetic asset returns (`T x N`).
#[derive(Debug, Clone, PartialEq)]
pub struct ReturnPanel {
    /// ISO-8601 observation dates (`len == T`).
    pub dates: Vec<String>,
    /// Asset column identifiers (`len == N`).
    pub assets: Vec<String>,
    /// Simple arithmetic return matrix (`T x N`).
    pub returns: Matrix,
    /// Optional per-period risk-free rate series (`len == T`).
    pub risk_free: Option<Vec<f64>>,
}

impl ReturnPanel {
    /// Constructs a validated [`ReturnPanel`] after checking matching dimensions.
    pub fn new(
        dates: Vec<String>,
        assets: Vec<String>,
        returns: Matrix,
        risk_free: Option<Vec<f64>>,
    ) -> Result<Self> {
        if returns.nrows() == 0 || returns.ncols() == 0 {
            return Err(KellyError::EmptyInput {
                context: "ReturnPanel::new",
            });
        }
        if dates.len() != returns.nrows() {
            return Err(KellyError::InvalidDimension {
                context: "ReturnPanel::dates",
                expected: returns.nrows(),
                actual: dates.len(),
            });
        }
        if assets.len() != returns.ncols() {
            return Err(KellyError::InvalidDimension {
                context: "ReturnPanel::assets",
                expected: returns.ncols(),
                actual: assets.len(),
            });
        }
        if let Some(rf) = &risk_free {
            if rf.len() != returns.nrows() {
                return Err(KellyError::InvalidDimension {
                    context: "ReturnPanel::risk_free",
                    expected: returns.nrows(),
                    actual: rf.len(),
                });
            }
            for (idx, &v) in rf.iter().enumerate() {
                if !v.is_finite() {
                    return Err(KellyError::NonFiniteValue {
                        context: "ReturnPanel::risk_free",
                        index: idx,
                        value: v,
                    });
                }
            }
        }
        Ok(Self {
            dates,
            assets,
            returns,
            risk_free,
        })
    }

    /// Loads a wide-format return CSV (`date,asset_1,...,asset_N[,rf_col]`) using a
    /// fast zero-copy line parser that avoids per-cell `String` heap allocations.
    pub fn from_wide_csv(
        path: &Path,
        date_col: &str,
        risk_free_col: Option<&str>,
        missing_policy: MissingPolicy,
    ) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        Self::parse_wide_csv_str(&text, Some(date_col), risk_free_col, missing_policy)
    }

    /// Loads a wide-format return CSV with automatic detection of date/index and optional
    /// risk-free columns when `date_col` or `risk_free_col` are `None`.
    pub fn from_wide_csv_auto(
        path: &Path,
        date_col: Option<&str>,
        risk_free_col: Option<&str>,
        missing_policy: MissingPolicy,
    ) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        Self::parse_wide_csv_str(&text, date_col, risk_free_col, missing_policy)
    }

    /// Parses a wide-format return CSV directly from an in-memory string slice into flat
    /// numeric buffers without allocating a `String` per numeric cell.
    pub fn parse_wide_csv_str(
        input: &str,
        date_col: Option<&str>,
        risk_free_col: Option<&str>,
        missing_policy: MissingPolicy,
    ) -> Result<Self> {
        let content = input.strip_prefix('\u{FEFF}').unwrap_or(input);
        let mut lines = content
            .lines()
            .enumerate()
            .filter(|(_, l)| !l.trim().is_empty());

        let (_, header_line) = match lines.next() {
            Some(pair) => pair,
            None => {
                return Err(KellyError::EmptyInput {
                    context: "ReturnPanel::parse_wide_csv_str",
                });
            }
        };

        // If header or body contains quoted fields with embedded newlines, fall back to full RFC-4180 parser
        if content.contains('"') {
            let table = CsvTable::parse_str(content)?;
            let (d_idx, rf_idx) = resolve_auto_columns(
                &table.headers,
                table.rows.first().map(|r| r.as_slice()),
                date_col,
                risk_free_col,
            )?;
            return Self::from_wide_table_indices(&table, d_idx, rf_idx, missing_policy);
        }

        let headers: Vec<String> = header_line
            .split(',')
            .map(|h| h.trim().to_string())
            .collect();
        let ncols = headers.len();
        if ncols == 0 {
            return Err(KellyError::EmptyInput {
                context: "ReturnPanel::parse_wide_csv_str headers",
            });
        }

        let data_lines: Vec<(usize, &str)> = lines.collect();
        if data_lines.is_empty() {
            return Err(KellyError::EmptyInput {
                context: "ReturnPanel::parse_wide_csv_str rows",
            });
        }

        let first_cells: Vec<String> = data_lines[0]
            .1
            .split(',')
            .map(|s| s.trim().to_string())
            .collect();
        if first_cells.len() != ncols {
            return Err(KellyError::ParseError {
                line: data_lines[0].0 + 1,
                column: first_cells.len(),
                message: format!(
                    "expected {ncols} CSV columns to match header, found {}",
                    first_cells.len()
                ),
            });
        }

        let (date_idx, rf_idx) = resolve_auto_columns(
            &headers,
            Some(first_cells.as_slice()),
            date_col,
            risk_free_col,
        )?;

        let mut candidate_cols: Vec<usize> = Vec::with_capacity(ncols);
        for col in 0..ncols {
            if Some(col) != date_idx && Some(col) != rf_idx {
                candidate_cols.push(col);
            }
        }
        if candidate_cols.is_empty() {
            return Err(KellyError::EmptyInput {
                context: "ReturnPanel::parse_wide_csv_str assets",
            });
        }

        let n_rows = data_lines.len();
        let n_cand = candidate_cols.len();
        let mut raw_dates: Vec<String> = vec![String::new(); n_rows];
        let mut parsed_assets: Vec<f64> = vec![f64::NAN; n_rows * n_cand];
        let mut parsed_rf: Vec<f64> = if rf_idx.is_some() {
            vec![f64::NAN; n_rows]
        } else {
            Vec::new()
        };

        // Precompute map from CSV col -> candidate index (or usize::MAX)
        let mut col_to_cand = vec![usize::MAX; ncols];
        for (cand_i, &col_i) in candidate_cols.iter().enumerate() {
            col_to_cand[col_i] = cand_i;
        }

        let parse_chunk = |lines_chunk: &[(usize, &str)],
                           row_offset: usize,
                           dates_out: &mut [String],
                           assets_out: &mut [f64],
                           mut rf_out: Option<&mut [f64]>|
         -> Result<()> {
            for (local_r, &(line_idx, line)) in lines_chunk.iter().enumerate() {
                let r_idx = row_offset + local_r;
                let mut col_count = 0_usize;
                let dst_row = &mut assets_out[local_r * n_cand..(local_r + 1) * n_cand];
                let mut row_date: Option<&str> = None;

                for cell in line.split(',') {
                    if col_count >= ncols {
                        return Err(KellyError::ParseError {
                            line: line_idx + 1,
                            column: col_count + 1,
                            message: format!("row exceeds header column count {ncols}"),
                        });
                    }
                    if Some(col_count) == date_idx {
                        row_date = Some(cell.trim());
                    } else if Some(col_count) == rf_idx {
                        let v = parse_finite_cell(cell);
                        if v.is_none() && missing_policy == MissingPolicy::Error {
                            return Err(KellyError::ParseError {
                                line: line_idx + 1,
                                column: col_count + 1,
                                message: format!(
                                    "missing or non-finite risk-free cell `{cell}` in column `{}`",
                                    headers[col_count]
                                ),
                            });
                        }
                        if let Some(rf_slice) = rf_out.as_deref_mut() {
                            rf_slice[local_r] = v.unwrap_or(f64::NAN);
                        }
                    } else {
                        let cand_i = col_to_cand[col_count];
                        let v = parse_finite_cell(cell);
                        if v.is_none() && missing_policy == MissingPolicy::Error {
                            return Err(KellyError::ParseError {
                                line: line_idx + 1,
                                column: col_count + 1,
                                message: format!(
                                    "missing or non-finite numeric cell `{cell}` in column `{}`",
                                    headers[col_count]
                                ),
                            });
                        }
                        dst_row[cand_i] = v.unwrap_or(f64::NAN);
                    }
                    col_count += 1;
                }
                if col_count != ncols {
                    return Err(KellyError::ParseError {
                        line: line_idx + 1,
                        column: col_count,
                        message: format!(
                            "expected {ncols} CSV columns to match header, found {col_count}"
                        ),
                    });
                }
                dates_out[local_r] = match row_date {
                    Some(d) => d.to_string(),
                    None => r_idx.to_string(),
                };
            }
            Ok(())
        };

        let total_cells = n_rows.saturating_mul(n_cand);
        let parse_threads = if total_cells >= 50_000 {
            resolve_thread_count(None, n_rows).min(8)
        } else {
            1
        };
        if parse_threads <= 1 {
            let rf_opt = if rf_idx.is_some() {
                Some(parsed_rf.as_mut_slice())
            } else {
                None
            };
            parse_chunk(&data_lines, 0, &mut raw_dates, &mut parsed_assets, rf_opt)?;
        } else {
            let rows_per = n_rows.div_ceil(parse_threads);
            let mut results: Vec<Result<()>> = Vec::with_capacity(parse_threads);
            thread::scope(|s| {
                let mut handles = Vec::with_capacity(parse_threads);
                let mut d_rest = raw_dates.as_mut_slice();
                let mut a_rest = parsed_assets.as_mut_slice();
                let mut rf_rest = if rf_idx.is_some() {
                    Some(parsed_rf.as_mut_slice())
                } else {
                    None
                };
                let mut start = 0_usize;
                while start < n_rows {
                    let end = (start + rows_per).min(n_rows);
                    let chunk_rows = end - start;
                    let lines_chunk = &data_lines[start..end];
                    let (d_chunk, d_next) = d_rest.split_at_mut(chunk_rows);
                    d_rest = d_next;
                    let (a_chunk, a_next) = a_rest.split_at_mut(chunk_rows * n_cand);
                    a_rest = a_next;
                    let rf_chunk = match rf_rest.take() {
                        Some(slice) => {
                            let (c, next) = slice.split_at_mut(chunk_rows);
                            rf_rest = Some(next);
                            Some(c)
                        }
                        None => None,
                    };
                    let row_off = start;
                    handles.push(s.spawn(move || {
                        parse_chunk(lines_chunk, row_off, d_chunk, a_chunk, rf_chunk)
                    }));
                    start = end;
                }
                for h in handles {
                    match h.join() {
                        Ok(r) => results.push(r),
                        Err(_) => results.push(Err(KellyError::InvalidParameter {
                            name: "csv_parse_thread",
                            message: "worker thread failed during CSV parsing".to_string(),
                        })),
                    }
                }
            });
            for res in results {
                res?;
            }
        }

        finalize_panel_from_dense(
            &headers,
            &candidate_cols,
            raw_dates,
            parsed_assets,
            if rf_idx.is_some() {
                Some(parsed_rf)
            } else {
                None
            },
            n_rows,
            n_cand,
            missing_policy,
        )
    }

    /// Builds a [`ReturnPanel`] from an already-parsed wide-format [`CsvTable`].
    pub fn from_wide_table(
        table: &CsvTable,
        date_col: &str,
        risk_free_col: Option<&str>,
        missing_policy: MissingPolicy,
    ) -> Result<Self> {
        let date_idx = table
            .column_index(date_col)
            .ok_or_else(|| KellyError::ParseError {
                line: 1,
                column: 0,
                message: format!("date column `{date_col}` not found in CSV header"),
            })?;
        let rf_idx = match risk_free_col {
            Some(name) => {
                let idx = table
                    .column_index(name)
                    .ok_or_else(|| KellyError::ParseError {
                        line: 1,
                        column: 0,
                        message: format!("risk-free column `{name}` not found in CSV header"),
                    })?;
                if idx == date_idx {
                    return Err(KellyError::InvalidParameter {
                        name: "risk_free_col",
                        message: "risk_free_col cannot equal date_col".to_string(),
                    });
                }
                Some(idx)
            }
            None => None,
        };
        Self::from_wide_table_indices(table, Some(date_idx), rf_idx, missing_policy)
    }

    fn from_wide_table_indices(
        table: &CsvTable,
        date_idx: Option<usize>,
        rf_idx: Option<usize>,
        missing_policy: MissingPolicy,
    ) -> Result<Self> {
        let mut candidate_cols: Vec<usize> = Vec::new();
        for col in 0..table.ncols() {
            if Some(col) != date_idx && Some(col) != rf_idx {
                candidate_cols.push(col);
            }
        }
        if candidate_cols.is_empty() {
            return Err(KellyError::EmptyInput {
                context: "ReturnPanel::from_wide_table assets",
            });
        }

        let n_rows = table.nrows();
        let n_cand = candidate_cols.len();
        let mut raw_dates: Vec<String> = Vec::with_capacity(n_rows);
        let mut parsed_assets: Vec<Option<f64>> = vec![None; n_rows * n_cand];
        let mut parsed_rf: Vec<Option<f64>> = if rf_idx.is_some() {
            vec![None; n_rows]
        } else {
            Vec::new()
        };

        for (r_idx, row) in table.rows.iter().enumerate() {
            match date_idx {
                Some(di) => raw_dates.push(row[di].trim().to_string()),
                None => raw_dates.push(r_idx.to_string()),
            }
            let row_off = r_idx * n_cand;
            for (cand_i, &c_idx) in candidate_cols.iter().enumerate() {
                let v = parse_finite_cell(&row[c_idx]);
                if v.is_none() && missing_policy == MissingPolicy::Error {
                    return Err(KellyError::ParseError {
                        line: r_idx + 2,
                        column: c_idx + 1,
                        message: format!(
                            "missing or non-finite numeric cell `{}` in column `{}`",
                            row[c_idx], table.headers[c_idx]
                        ),
                    });
                }
                parsed_assets[row_off + cand_i] = v;
            }
            if let Some(ri) = rf_idx {
                let rf_v = parse_finite_cell(&row[ri]);
                if rf_v.is_none() && missing_policy == MissingPolicy::Error {
                    return Err(KellyError::ParseError {
                        line: r_idx + 2,
                        column: ri + 1,
                        message: format!(
                            "missing or non-finite risk-free cell `{}` in column `{}`",
                            row[ri], table.headers[ri]
                        ),
                    });
                }
                parsed_rf[r_idx] = rf_v;
            }
        }

        finalize_panel_from_flat(
            &table.headers,
            &candidate_cols,
            &raw_dates,
            &parsed_assets,
            if rf_idx.is_some() {
                Some(&parsed_rf)
            } else {
                None
            },
            n_rows,
            n_cand,
            missing_policy,
        )
    }

    /// Loads a wide-format price CSV and computes simple period-over-period returns
    /// `r[t, i] = P[t, i] / P[t - 1, i] - 1`.
    pub fn from_price_csv(
        path: &Path,
        date_col: &str,
        missing_policy: MissingPolicy,
    ) -> Result<Self> {
        let table = CsvTable::from_file(path)?;
        let price_panel = Self::from_wide_table(&table, date_col, None, missing_policy)?;
        let t = price_panel.n_periods();
        let n = price_panel.n_assets();
        if t < 2 {
            return Err(KellyError::InsufficientObservations {
                context: "ReturnPanel::from_price_csv",
                required: 2,
                actual: t,
            });
        }
        let prices = price_panel.returns.as_slice();
        for i in 0..t {
            for j in 0..n {
                let p = prices[i * n + j];
                if p <= 0.0 {
                    return Err(KellyError::ParseError {
                        line: i + 2,
                        column: j + 2,
                        message: format!(
                            "non-positive price {p} encountered while computing returns"
                        ),
                    });
                }
            }
        }

        let mut ret_data = Vec::with_capacity((t - 1) * n);
        for row in 1..t {
            let prev_off = (row - 1) * n;
            let curr_off = row * n;
            for col in 0..n {
                ret_data.push(prices[curr_off + col] / prices[prev_off + col] - 1.0);
            }
        }
        let dates = price_panel.dates[1..].to_vec();
        let returns = Matrix::new(t - 1, n, ret_data)?;
        Self::new(dates, price_panel.assets, returns, None)
    }

    /// Returns the number of time observations `T`.
    #[inline]
    pub fn n_periods(&self) -> usize {
        self.returns.nrows()
    }

    /// Returns the number of assets `N`.
    #[inline]
    pub fn n_assets(&self) -> usize {
        self.returns.ncols()
    }

    /// Extracts a contiguous row range `[start..end)` as a new [`ReturnPanel`].
    pub fn slice_rows(&self, start: usize, end: usize) -> Result<Self> {
        if start >= end || end > self.n_periods() {
            return Err(KellyError::InvalidParameter {
                name: "row_range",
                message: format!(
                    "invalid row slice [{start}..{end}) for {} periods",
                    self.n_periods()
                ),
            });
        }
        let dates = self.dates[start..end].to_vec();
        let returns = self.returns.slice_rows(start, end)?;
        let risk_free = self.risk_free.as_ref().map(|rf| rf[start..end].to_vec());
        Self::new(dates, self.assets.clone(), returns, risk_free)
    }
}

fn resolve_auto_columns(
    headers: &[String],
    first_row: Option<&[String]>,
    date_col: Option<&str>,
    risk_free_col: Option<&str>,
) -> Result<(Option<usize>, Option<usize>)> {
    let date_idx =
        match date_col {
            Some(name) => {
                let idx = headers.iter().position(|h| h == name).ok_or_else(|| {
                    KellyError::ParseError {
                        line: 1,
                        column: 0,
                        message: format!("date column `{name}` not found in CSV header"),
                    }
                })?;
                Some(idx)
            }
            None => {
                let mut found = None;
                for (idx, h) in headers.iter().enumerate() {
                    let low = h.trim().to_ascii_lowercase();
                    if matches!(
                        low.as_str(),
                        "date" | "obs_date" | "timestamp" | "time" | "period" | "t" | "index" | ""
                    ) {
                        found = Some(idx);
                        break;
                    }
                }
                if found.is_none() {
                    if let Some(row0) = first_row {
                        if let Some(cell0) = row0.first() {
                            if parse_finite_cell(cell0).is_none() {
                                found = Some(0);
                            }
                        }
                    }
                }
                found
            }
        };

    let rf_idx =
        match risk_free_col {
            Some(name) => {
                let idx = headers.iter().position(|h| h == name).ok_or_else(|| {
                    KellyError::ParseError {
                        line: 1,
                        column: 0,
                        message: format!("risk-free column `{name}` not found in CSV header"),
                    }
                })?;
                if Some(idx) == date_idx {
                    return Err(KellyError::InvalidParameter {
                        name: "risk_free_col",
                        message: "risk_free_col cannot equal date_col".to_string(),
                    });
                }
                Some(idx)
            }
            None => {
                let mut found = None;
                for (idx, h) in headers.iter().enumerate() {
                    if Some(idx) == date_idx {
                        continue;
                    }
                    let low = h.trim().to_ascii_lowercase();
                    if matches!(low.as_str(), "rf" | "risk_free" | "risk_free_rate") {
                        found = Some(idx);
                        break;
                    }
                }
                found
            }
        };

    Ok((date_idx, rf_idx))
}

/// Zero-copy finalizer for dense `f64` buffers using `f64::NAN` as the missing sentinel.
/// Avoids copying `parsed_assets` or re-scanning finiteness when no rows/columns are dropped.
#[allow(clippy::too_many_arguments)]
fn finalize_panel_from_dense(
    headers: &[String],
    candidate_cols: &[usize],
    raw_dates: Vec<String>,
    parsed_assets: Vec<f64>,
    parsed_rf: Option<Vec<f64>>,
    n_rows: usize,
    n_cand: usize,
    missing_policy: MissingPolicy,
) -> Result<ReturnPanel> {
    let mut kept_rows: Vec<usize> = Vec::with_capacity(n_rows);
    let mut kept_cols: Vec<usize> = Vec::with_capacity(n_cand);

    match missing_policy {
        MissingPolicy::Error | MissingPolicy::DropRow => {
            kept_cols.extend(0..n_cand);
            for r in 0..n_rows {
                let row_slice = &parsed_assets[r * n_cand..(r + 1) * n_cand];
                let row_ok = row_slice.iter().all(|v| v.is_finite())
                    && parsed_rf.as_ref().is_none_or(|rf| rf[r].is_finite());
                if row_ok {
                    kept_rows.push(r);
                }
            }
        }
        MissingPolicy::DropColumn => {
            if let Some(ref rf) = parsed_rf {
                for (r, rf_val) in rf.iter().enumerate() {
                    if rf_val.is_finite() {
                        kept_rows.push(r);
                    }
                }
            } else {
                kept_rows.extend(0..n_rows);
            }
            kept_cols.extend((0..n_cand).filter(|&c| {
                kept_rows
                    .iter()
                    .all(|&r| parsed_assets[r * n_cand + c].is_finite())
            }));
        }
    }

    if kept_rows.is_empty() || kept_cols.is_empty() {
        return Err(KellyError::EmptyInput {
            context: "ReturnPanel::from_wide_table after missing filtering",
        });
    }

    let assets: Vec<String> = kept_cols
        .iter()
        .map(|&c| headers[candidate_cols[c]].clone())
        .collect();

    // Fast zero-copy path when every row and column survived missing filtering
    if kept_rows.len() == n_rows && kept_cols.len() == n_cand {
        let returns = Matrix::from_vec_unchecked_finite(n_rows, n_cand, parsed_assets);
        return ReturnPanel::new(raw_dates, assets, returns, parsed_rf);
    }

    let dates: Vec<String> = kept_rows.iter().map(|&r| raw_dates[r].clone()).collect();
    let mut data = Vec::with_capacity(kept_rows.len() * kept_cols.len());
    for &r in &kept_rows {
        let row_off = r * n_cand;
        for &c in &kept_cols {
            let v = parsed_assets[row_off + c];
            if !v.is_finite() {
                return Err(KellyError::EmptyInput {
                    context: "ReturnPanel::from_wide_table value extraction",
                });
            }
            data.push(v);
        }
    }
    let risk_free = match parsed_rf {
        Some(rf) => {
            let mut rf_out = Vec::with_capacity(kept_rows.len());
            for &r in &kept_rows {
                let v = rf[r];
                if !v.is_finite() {
                    return Err(KellyError::EmptyInput {
                        context: "ReturnPanel::from_wide_table rf extraction",
                    });
                }
                rf_out.push(v);
            }
            Some(rf_out)
        }
        None => None,
    };

    let returns = Matrix::from_vec_unchecked_finite(kept_rows.len(), kept_cols.len(), data);
    ReturnPanel::new(dates, assets, returns, risk_free)
}

#[allow(clippy::too_many_arguments)]
fn finalize_panel_from_flat(
    headers: &[String],
    candidate_cols: &[usize],
    raw_dates: &[String],
    parsed_assets: &[Option<f64>],
    parsed_rf: Option<&[Option<f64>]>,
    n_rows: usize,
    n_cand: usize,
    missing_policy: MissingPolicy,
) -> Result<ReturnPanel> {
    let mut kept_rows: Vec<usize> = Vec::with_capacity(n_rows);
    let mut kept_cols: Vec<usize> = Vec::with_capacity(n_cand);

    match missing_policy {
        MissingPolicy::Error | MissingPolicy::DropRow => {
            kept_cols.extend(0..n_cand);
            for r in 0..n_rows {
                let row_slice = &parsed_assets[r * n_cand..(r + 1) * n_cand];
                let row_ok = row_slice.iter().all(Option::is_some)
                    && parsed_rf.is_none_or(|rf| rf[r].is_some());
                if row_ok {
                    kept_rows.push(r);
                }
            }
        }
        MissingPolicy::DropColumn => {
            if let Some(rf) = parsed_rf {
                for (r, rf_val) in rf.iter().enumerate() {
                    if rf_val.is_some() {
                        kept_rows.push(r);
                    }
                }
            } else {
                kept_rows.extend(0..n_rows);
            }
            kept_cols.extend((0..n_cand).filter(|&c| {
                kept_rows
                    .iter()
                    .all(|&r| parsed_assets[r * n_cand + c].is_some())
            }));
        }
    }

    if kept_rows.is_empty() || kept_cols.is_empty() {
        return Err(KellyError::EmptyInput {
            context: "ReturnPanel::from_wide_table after missing filtering",
        });
    }

    let dates: Vec<String> = kept_rows.iter().map(|&r| raw_dates[r].clone()).collect();
    let assets: Vec<String> = kept_cols
        .iter()
        .map(|&c| headers[candidate_cols[c]].clone())
        .collect();
    let mut data = Vec::with_capacity(kept_rows.len() * kept_cols.len());
    for &r in &kept_rows {
        let row_off = r * n_cand;
        for &c in &kept_cols {
            let v = parsed_assets[row_off + c].ok_or(KellyError::EmptyInput {
                context: "ReturnPanel::from_wide_table value extraction",
            })?;
            data.push(v);
        }
    }
    let risk_free = match parsed_rf {
        Some(rf) => {
            let mut rf_out = Vec::with_capacity(kept_rows.len());
            for &r in &kept_rows {
                let v = rf[r].ok_or(KellyError::EmptyInput {
                    context: "ReturnPanel::from_wide_table rf extraction",
                })?;
                rf_out.push(v);
            }
            Some(rf_out)
        }
        None => None,
    };

    let returns = Matrix::new(kept_rows.len(), kept_cols.len(), data)?;
    ReturnPanel::new(dates, assets, returns, risk_free)
}

/// Minimal zero-dependency JSON value representation for deterministic CLI and
/// benchmark serialization.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean (`true` / `false`).
    Bool(bool),
    /// Finite IEEE-754 floating-point number (non-finite values serialize as `null`).
    Number(f64),
    /// UTF-8 JSON string (properly escaped on serialization).
    String(String),
    /// Ordered JSON array.
    Array(Vec<JsonValue>),
    /// Insertion-ordered JSON object key-value pairs.
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Serializes the value into compact single-line JSON text.
    pub fn to_compact_string(&self) -> Result<String> {
        let mut out = String::new();
        self.write_json(&mut out, None, 0);
        Ok(out)
    }

    /// Serializes the value into pretty-printed indented JSON text.
    pub fn to_pretty_string(&self, indent: usize) -> Result<String> {
        let mut out = String::new();
        self.write_json(&mut out, Some(indent), 0);
        Ok(out)
    }

    /// Writes pretty-printed JSON directly to `path`.
    pub fn write_file(&self, path: &Path) -> Result<()> {
        let text = self.to_pretty_string(2)?;
        fs::write(path, text)?;
        Ok(())
    }

    fn write_json(&self, out: &mut String, indent: Option<usize>, depth: usize) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Number(v) => {
                if !v.is_finite() {
                    out.push_str("null");
                } else if *v == 0.0 {
                    out.push('0');
                } else {
                    let _ = write!(out, "{v}");
                }
            }
            Self::String(s) => write_escaped_json_string(out, s),
            Self::Array(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push('[');
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    if let Some(ind) = indent {
                        out.push('\n');
                        push_indent(out, (depth + 1) * ind);
                    }
                    item.write_json(out, indent, depth + 1);
                }
                if let Some(ind) = indent {
                    out.push('\n');
                    push_indent(out, depth * ind);
                }
                out.push(']');
            }
            Self::Object(entries) => {
                if entries.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push('{');
                for (idx, (k, v)) in entries.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    if let Some(ind) = indent {
                        out.push('\n');
                        push_indent(out, (depth + 1) * ind);
                    }
                    write_escaped_json_string(out, k);
                    if indent.is_some() {
                        out.push_str(": ");
                    } else {
                        out.push(':');
                    }
                    v.write_json(out, indent, depth + 1);
                }
                if let Some(ind) = indent {
                    out.push('\n');
                    push_indent(out, depth * ind);
                }
                out.push('}');
            }
        }
    }
}

fn push_indent(out: &mut String, spaces: usize) {
    for _ in 0..spaces {
        out.push(' ');
    }
}

fn write_escaped_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}
