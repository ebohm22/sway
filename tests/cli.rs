use std::{
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

const PRIMES: &str = "2\n3\n5\n7\n11\n13\n17\n19\n";
const ARITH: &str = "7\n1\n2\n2.5\n2.5\nsway\nfalse\nfalse\n10\nbig\n";
static NEXT_FILE: AtomicU64 = AtomicU64::new(0);

struct TempFile(PathBuf);
impl TempFile {
    fn new(label: &str) -> Self {
        Self(std::env::temp_dir().join(format!(
            "sway-cli-{label}-{}-{}",
            std::process::id(),
            NEXT_FILE.fetch_add(1, Ordering::Relaxed)
        )))
    }
    fn write(&self, source: &str) {
        std::fs::write(&self.0, source).unwrap();
    }
    fn path(&self) -> &str {
        self.0.to_str().unwrap()
    }
}
impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sway"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(args)
        .output()
        .unwrap()
}
fn assert_output(output: &Output, code: i32, stdout: &str, diagnostic: Option<&str>) {
    assert_eq!(
        output.status.code(),
        Some(code),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout), stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if let Some(code) = diagnostic {
        assert!(stderr.contains(code), "{stderr}");
    } else {
        assert_eq!(stderr, "");
    }
    assert!(
        !stderr.contains('\u{1b}'),
        "redirected diagnostics must not use ANSI colors"
    );
}

#[test]
fn primes_scripted() {
    assert_output(
        &run(&[
            "run",
            "examples/primes.sway",
            "--judge-script",
            "examples/primes.judge.json",
        ]),
        0,
        PRIMES,
        Some("W001"),
    );
}
#[test]
fn primes_uniform() {
    assert_output(
        &run(&["run", "examples/primes.sway"]),
        0,
        PRIMES,
        Some("W001"),
    );
}
#[test]
fn scripted_trace() {
    let trace = TempFile::new("trace.jsonl");
    trace.write("this must be truncated\n");
    assert_output(
        &run(&[
            "run",
            "examples/primes.sway",
            "--judge-script",
            "examples/primes.judge.json",
            "--trace",
            trace.path(),
        ]),
        0,
        PRIMES,
        Some("W001"),
    );
    let text = std::fs::read_to_string(&trace.0).unwrap();
    assert!(text.ends_with('\n'));
    let records: Vec<serde_json::Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(records.len(), 20);
    for (index, record) in records.iter().enumerate() {
        assert_eq!(record["line"], 4);
        assert_eq!(record["subject"], (index + 1).to_string());
        assert_eq!(record["predicate"], "prime");
        assert_eq!(record["answers"], serde_json::json!(["yes", "no"]));
        assert_eq!(record["distribution"].as_array().unwrap().len(), 2);
    }
    let unsure: Vec<_> = records
        .iter()
        .filter(|r| r["chosen"] == "unsure")
        .map(|r| r["subject"].as_str().unwrap())
        .collect();
    assert_eq!(unsure, vec!["2", "9", "15"]);
}
#[test]
fn arithmetic() {
    assert_output(&run(&["run", "examples/arith.sway"]), 0, ARITH, None);
}
#[test]
fn error_examples() {
    for (file, code, exit) in [
        ("missing_unsure", "E001", 1),
        ("bad_threshold", "E002", 1),
        ("undefined", "E004", 1),
        ("runtime_div", "R001", 3),
        ("parse_error", "P002", 2),
    ] {
        let output = run(&["run", &format!("examples/errors/{file}.sway")]);
        assert_output(&output, exit, "", Some(code));
        if file == "missing_unsure" {
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(stderr.contains("missing_unsure.sway:2:"));
            assert!(stderr.contains("W001"));
        }
    }
}
#[test]
fn checker_commands() {
    assert_output(
        &run(&["check", "examples/errors/missing_unsure.sway"]),
        1,
        "",
        Some("E001"),
    );
    assert_output(
        &run(&["check", "examples/primes.sway"]),
        0,
        "",
        Some("W001"),
    );
    assert_output(&run(&["check", "examples/arith.sway"]), 0, "", None);
    assert_output(
        &run(&["check", "examples/errors/runtime_div.sway"]),
        0,
        "",
        None,
    );
}
#[test]
fn missing_script() {
    assert_output(
        &run(&[
            "run",
            "examples/primes.sway",
            "--judge-script",
            "missing.json",
        ]),
        4,
        "",
        Some("J001"),
    );
}
#[test]
fn parse_prints_ast_without_checking() {
    for path in ["examples/arith.sway", "examples/errors/missing_unsure.sway"] {
        let output = run(&["parse", path]);
        assert_eq!(output.status.code(), Some(0));
        assert!(String::from_utf8_lossy(&output.stdout).contains("Print"));
        assert!(output.stderr.is_empty());
    }
}
#[test]
fn source_and_trace_io_errors() {
    let missing = TempFile::new("missing");
    for command in ["parse", "check", "run"] {
        assert_output(&run(&[command, missing.path()]), 4, "", Some("IO01"));
    }
    let invalid_trace = missing.0.join("trace.jsonl");
    assert_output(
        &run(&[
            "run",
            "examples/arith.sway",
            "--trace",
            invalid_trace.to_str().unwrap(),
        ]),
        4,
        "",
        Some("IO01"),
    );
    let invalid_utf8 = TempFile::new("utf8");
    std::fs::write(&invalid_utf8.0, [0xff]).unwrap();
    assert_output(&run(&["parse", invalid_utf8.path()]), 4, "", Some("IO01"));
}
#[test]
fn malformed_scripts() {
    let script = TempFile::new("bad.json");
    for text in [
        "not JSON",
        r#"{"prime":{"7":{"yes":true}}}"#,
        r#"{"prime":{"7":{"yes":"0.99"}}}"#,
    ] {
        script.write(text);
        let output = run(&[
            "run",
            "examples/primes.sway",
            "--judge-script",
            script.path(),
        ]);
        assert_output(&output, 4, "", Some("J001"));
        assert!(String::from_utf8_lossy(&output.stderr).contains(script.path()));
    }
}
#[test]
fn lexical_and_parse_errors_across_commands() {
    let source = TempFile::new("bad.sway");
    for (text, code) in [("@", "L001"), ("print(", "P002"), ("print(true) ;", "L001")] {
        source.write(text);
        for command in ["parse", "check", "run"] {
            assert_output(&run(&[command, source.path()]), 2, "", Some(code));
        }
    }
}
#[test]
fn output_is_flushed_on_runtime_error() {
    let source = TempFile::new("runtime.sway");
    source.write("print(\"before\") print(1 / 0)");
    assert_output(&run(&["run", source.path()]), 3, "before\n", Some("R001"));
}
#[test]
fn trace_records_a_failing_arm() {
    let source = TempFile::new("arm.sway");
    let trace = TempFile::new("arm.jsonl");
    source.write("decide 1 is p { unsure -> print(1 / 0) }");
    assert_output(
        &run(&["run", source.path(), "--trace", trace.path()]),
        3,
        "",
        Some("R001"),
    );
    let record: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&trace.0).unwrap()).unwrap();
    assert_eq!(record["chosen"], "unsure");
    assert_eq!(record["distribution"], serde_json::json!([]));
}
#[test]
fn cli_usage_and_help() {
    for args in [vec![], vec!["wrong"], vec!["run"]] {
        assert_output(&run(&args), 2, "", Some("C001"));
    }
    for arg in ["--help", "--version"] {
        let output = run(&[arg]);
        assert_eq!(output.status.code(), Some(0));
        assert!(output.stderr.is_empty());
        assert!(!output.stdout.is_empty());
    }
}
#[test]
fn write_failure_is_io_error() {
    // /dev/full is available on Linux, but not on macOS.
    if Path::new("/dev/full").exists() {
        let source = TempFile::new("full.sway");
        source.write("decide 1 is p { unsure -> skip }");
        assert_output(
            &run(&["run", source.path(), "--trace", "/dev/full"]),
            4,
            "",
            Some("IO01"),
        );
    }
}
