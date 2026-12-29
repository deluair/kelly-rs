//! Integration tests for the zero-dependency `kelly` CLI binary.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use kelly_core::io::CsvTable;
use kelly_core::rng::{generate_factor_return_panel, FactorPanelSpec};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "kelly_cli_test_{prefix}_{}_{}",
            std::process::id(),
            id
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { path: dir }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn kelly_bin() -> &'static str {
    env!("CARGO_BIN_EXE_kelly")
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(kelly_bin())
        .args(args)
        .output()
        .expect("execute kelly CLI binary")
}

fn write_synthetic_csv(path: &Path, n_assets: usize, n_periods: usize, seed: u64) {
    let spec = FactorPanelSpec {
        n_assets,
        n_periods,
        n_sectors: 3,
        seed,
        ..FactorPanelSpec::default()
    };
    let synth = generate_factor_return_panel(&spec).expect("synth panel");

    let mut headers = Vec::with_capacity(n_assets + 2);
    headers.push("date".to_string());
    for i in 0..n_assets {
        headers.push(format!("A{i:02}"));
    }
    headers.push("rf".to_string());

    let mut rows = Vec::with_capacity(n_periods);
    for t in 0..n_periods {
        let mut row = Vec::with_capacity(n_assets + 2);
        row.push(format!("2024-{:04}", t + 1));
        for i in 0..n_assets {
            let v = synth.returns.get(t, i).expect("val");
            row.push(format!("{v:.12e}"));
        }
        row.push("0.0001".to_string());
        rows.push(row);
    }

    let tbl = CsvTable { headers, rows };
    tbl.write_file(path).expect("write test csv");
}

#[test]
fn cli_demo_command_succeeds_and_writes_json() {
    let tmp = TempDir::new("demo");
    let out_json = tmp.file("demo.json");
    let out_str = out_json.to_str().expect("utf8 path");

    let out = run_cli(&["demo", "--threads", "2", "--output", out_str]);
    assert!(
        out.status.success(),
        "kelly demo failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("ERC (Hybrid CCD+Newton)"));
    assert!(stdout.contains("HRP (Single Linkage)"));
    assert!(stdout.contains("HRP (Ward Linkage)"));
    assert!(stdout.contains("Half-Kelly (Quadratic)"));
    assert!(stdout.contains("Half-Kelly (Empirical)"));
    assert!(stdout.contains("Purged Walk-Forward Backtest"));
    assert!(stdout.contains("Stationary Bootstrap"));

    let json_text = fs::read_to_string(&out_json).expect("read demo.json");
    assert!(json_text.contains(r#""command": "demo""#));
    assert!(json_text.contains(r#""erc":"#));
    assert!(json_text.contains(r#""hrp_single":"#));
    assert!(json_text.contains(r#""hrp_ward":"#));
    assert!(json_text.contains(r#""kelly_quadratic":"#));
    assert!(json_text.contains(r#""kelly_empirical":"#));
    assert!(json_text.contains(r#""walk_forward":"#));
}

#[test]
fn cli_estimate_command_produces_full_pipeline_json() {
    let tmp = TempDir::new("estimate");
    let csv_path = tmp.file("panel.csv");
    let out_json = tmp.file("estimate.json");
    write_synthetic_csv(&csv_path, 8, 120, 101);

    let out = run_cli(&[
        "estimate",
        "--input",
        csv_path.to_str().expect("path"),
        "--output",
        out_json.to_str().expect("path"),
        "--threads",
        "2",
        "--train-window",
        "60",
        "--rebalance-step",
        "20",
        "--purge",
        "3",
    ]);
    assert!(
        out.status.success(),
        "kelly estimate failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    let stdout = String::from_utf8_lossy(&out.stdout);
    let file_json = fs::read_to_string(&out_json).expect("read estimate.json");
    assert_eq!(stdout.trim(), file_json.trim());
    assert!(file_json.contains(r#""command": "estimate""#));
    assert!(file_json.contains(r#""n_periods": 120"#));
    assert!(file_json.contains(r#""n_assets": 8"#));
    assert!(file_json.contains(r#""covariance":"#));
    assert!(file_json.contains(r#""erc":"#));
    assert!(file_json.contains(r#""hrp_single":"#));
    assert!(file_json.contains(r#""hrp_ward":"#));
    assert!(file_json.contains(r#""kelly_quadratic":"#));
    assert!(file_json.contains(r#""kelly_empirical":"#));
    assert!(file_json.contains(r#""walk_forward":"#));
    assert!(file_json.contains(r#""converged": true"#));
}

#[test]
fn cli_parity_command_produces_parity_report() {
    let tmp = TempDir::new("parity");
    let csv_path = tmp.file("parity_panel.csv");
    let out_json = tmp.file("parity.json");
    write_synthetic_csv(&csv_path, 10, 150, 202);

    let out = run_cli(&[
        "parity",
        "--input",
        csv_path.to_str().expect("path"),
        "--output",
        out_json.to_str().expect("path"),
        "--threads",
        "2",
    ]);
    assert!(
        out.status.success(),
        "kelly parity failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    let json_text = fs::read_to_string(&out_json).expect("read parity.json");
    assert!(json_text.contains(r#""command": "parity""#));
    assert!(json_text.contains(r#""sample_ddof1":"#));
    assert!(json_text.contains(r#""sample_ddof0":"#));
    assert!(json_text.contains(r#""ledoit_wolf_identity":"#));
    assert!(json_text.contains(r#""ledoit_wolf_constant_correlation":"#));
    assert!(json_text.contains(r#""oas":"#));
    assert!(json_text.contains(r#""max_abs_diff_ccd_vs_newton":"#));
    assert!(json_text.contains(r#""single_euclidean":"#));
    assert!(json_text.contains(r#""ward_euclidean":"#));
    assert!(json_text.contains(r#""quadratic_full_simplex":"#));
    assert!(json_text.contains(r#""empirical_full_simplex":"#));
    assert!(json_text.contains(r#""walk_forward_erc":"#));
}

#[test]
fn cli_bench_command_reports_cold_and_warm_timings() {
    let tmp = TempDir::new("bench");
    let csv_path = tmp.file("bench_panel.csv");
    let out_json = tmp.file("bench.json");
    write_synthetic_csv(&csv_path, 8, 120, 303);

    let out = run_cli(&[
        "bench",
        "--input",
        csv_path.to_str().expect("path"),
        "--runs",
        "2",
        "--threads",
        "2",
        "--output",
        out_json.to_str().expect("path"),
    ]);
    assert!(
        out.status.success(),
        "kelly bench failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    let json_text = fs::read_to_string(&out_json).expect("read bench.json");
    assert!(json_text.contains(r#""command": "bench""#));
    assert!(json_text.contains(r#""runs": 2"#));
    assert!(json_text.contains(r#""scale_ms_median":"#));
    assert!(json_text.contains(r#""threads_scaling":"#));
    assert!(json_text.contains(r#""threads_1_ms":"#));
    assert!(json_text.contains(r#""threads_n_ms":"#));
    assert!(json_text.contains(r#""cold_end_to_end_ms":"#));
    assert!(json_text.contains(r#""median_end_to_end_ms":"#));
    assert!(json_text.contains(r#""median_compute_ms":"#));
    assert!(json_text.contains(r#""stage_median_ms":"#));
    assert!(json_text.contains(r#""key_estimates":"#));
}

#[test]
fn cli_component_subcommands_and_meta_commands() {
    let tmp = TempDir::new("components");
    let csv_path = tmp.file("comp.csv");
    write_synthetic_csv(&csv_path, 6, 90, 404);
    let csv_str = csv_path.to_str().expect("path");

    for args in [
        vec!["version"],
        vec!["--version"],
        vec!["help"],
        vec!["--help"],
        vec!["cov", "--input", csv_str, "--estimator", "lw-cc"],
        vec!["erc", "--input", csv_str, "--method", "newton"],
        vec![
            "hrp",
            "--input",
            csv_str,
            "--linkage",
            "ward",
            "--metric",
            "angular",
        ],
        vec![
            "kelly",
            "--input",
            csv_str,
            "--objective",
            "quad",
            "--fraction",
            "0.5",
        ],
        vec![
            "backtest",
            "--input",
            csv_str,
            "--strategy",
            "hrp-ward",
            "--window",
            "expanding",
            "--train-window",
            "40",
            "--rebalance-step",
            "15",
            "--purge",
            "2",
            "--bootstrap",
            "32",
        ],
    ] {
        let out = run_cli(&args);
        assert!(
            out.status.success(),
            "command {args:?} failed: stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn cli_invalid_arguments_return_nonzero_exit_codes() {
    let tmp = TempDir::new("errors");
    let csv_path = tmp.file("valid.csv");
    write_synthetic_csv(&csv_path, 5, 60, 505);
    let csv_str = csv_path.to_str().expect("path");

    let bad_csv = tmp.file("bad.csv");
    fs::write(
        &bad_csv,
        "date,A,B\n2024-01-01,0.01,NA\n2024-01-02,0.02,0.03\n",
    )
    .expect("write bad csv");
    let bad_csv_str = bad_csv.to_str().expect("path");

    let invalid_invocations: Vec<Vec<&str>> = vec![
        vec!["unknown_command"],
        vec!["estimate"],
        vec!["parity"],
        vec!["bench"],
        vec!["cov"],
        vec!["erc"],
        vec!["hrp"],
        vec!["kelly"],
        vec!["backtest"],
        vec!["estimate", "--input", "/nonexistent/kelly_missing_file.csv"],
        vec!["estimate", "--input", csv_str, "--threads", "0"],
        vec!["estimate", "--input", csv_str, "--threads", "abc"],
        vec!["estimate", "--input", csv_str, "--fraction", "-0.5"],
        vec!["estimate", "--input", csv_str, "--fraction", "nan"],
        vec!["estimate", "--input", csv_str, "--missing", "ignore"],
        vec!["estimate", "--input", csv_str, "unexpected_positional"],
        vec!["bench", "--input", csv_str, "--runs", "0"],
        vec!["cov", "--input", csv_str, "--estimator", "invalid-est"],
        vec!["erc", "--input", csv_str, "--method", "invalid-method"],
        vec!["hrp", "--input", csv_str, "--linkage", "invalid-link"],
        vec!["hrp", "--input", csv_str, "--metric", "invalid-metric"],
        vec!["kelly", "--input", csv_str, "--objective", "invalid-obj"],
        vec![
            "backtest",
            "--input",
            csv_str,
            "--strategy",
            "invalid-strat",
        ],
        vec!["backtest", "--input", csv_str, "--window", "invalid-win"],
        vec!["estimate", "--input", bad_csv_str, "--missing", "error"],
    ];

    for args in invalid_invocations {
        let out = run_cli(&args);
        assert!(
            !out.status.success(),
            "expected non-zero exit code for invalid args {args:?}, got success with stdout={}",
            String::from_utf8_lossy(&out.stdout)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("error:"),
            "expected structured `error:` message on stderr for {args:?}, got `{stderr}`"
        );
    }
}
