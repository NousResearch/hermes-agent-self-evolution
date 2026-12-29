//! End-to-end contracts for `evolve pair-gate`.
//!
//! Fixtures are synthetic and local: no credentials, remote endpoints, or
//! production traces are used.

#![allow(
    clippy::expect_used,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::path::Path;

use hermes_evolve_cli::{ExitCode, parse_args, run};
use serde_json::{Value, json};

const MAX_PRIOR_FILE_BYTES: u64 = 16 * 1024 * 1024 + 1;

struct Outcome {
    code: i32,
    stdout: String,
    stderr: String,
}

fn invoke(args: &[&str]) -> Outcome {
    let owned: Vec<String> = args.iter().map(|arg| (*arg).to_owned()).collect();
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let code = match parse_args(&owned) {
        Ok(cli) => run(&cli, &mut stdout, &mut stderr),
        Err(error) => {
            let exit = error.exit_code();
            let mut text = error.to_string().into_bytes();
            if !text.ends_with(b"\n") {
                text.push(b'\n');
            }
            if exit == ExitCode::Success {
                stdout = text;
            } else {
                stderr = text;
            }
            exit.code()
        }
    };
    Outcome {
        code,
        stdout: String::from_utf8_lossy(&stdout).into_owned(),
        stderr: String::from_utf8_lossy(&stderr).into_owned(),
    }
}

fn temp_dir() -> tempfile::TempDir {
    match tempfile::tempdir() {
        Ok(directory) => directory,
        Err(error) => panic!("failed to create temporary directory: {error}"),
    }
}

fn write_fixture(path: &Path, text: &str) {
    assert!(
        std::fs::write(path, text).is_ok(),
        "failed to write fixture file"
    );
}

fn write_json(path: &Path, value: &Value) {
    write_fixture(path, &value.to_string());
}

fn path_text(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn parse_json(text: &str) -> Value {
    match serde_json::from_str(text) {
        Ok(value) => value,
        Err(error) => panic!("invalid JSON output: {error}\n{text}"),
    }
}

fn cases(name: &str, count: usize) -> Vec<(String, String)> {
    (0..count)
        .map(|index| (format!("{name}{index}"), format!("{name}-cluster{index}")))
        .collect()
}

fn request(cases: &[(String, String)]) -> Value {
    json!({
        "cases": cases,
        "baseline": "A",
        "candidate": "B",
        "environment": "host",
        "metric": "ms",
        "minimum": 1.1,
        "family": 1,
        "looks": [cases.len()],
    })
}

fn acquire(plan: &Value, value: f64) -> Value {
    let commitment = plan
        .get("commitment")
        .and_then(Value::as_str)
        .expect("plan commitment");
    let rows = plan
        .get("cases")
        .and_then(Value::as_array)
        .expect("plan cases");
    Value::Array(
        rows.iter()
            .map(|row| {
                let case = row.get(0).and_then(Value::as_str).unwrap_or_default();
                let cluster = row.get(1).and_then(Value::as_str).unwrap_or_default();
                json!({
                    "case": case,
                    "cluster": cluster,
                    "baseline": 10,
                    "candidate": value,
                    "equivalent": true,
                    "commitment": commitment,
                })
            })
            .collect(),
    )
}

fn combined(plan: &Value, rows: &Value) -> Value {
    json!({"plan": plan, "rows": rows})
}

fn freeze(root: &Path, name: &str, cases: &[(String, String)], prior_args: &[String]) -> Outcome {
    let request_path = root.join(format!("{name}-request.json"));
    write_json(&request_path, &request(cases));
    let mut args = vec!["pair-gate".to_owned(), path_text(&request_path)];
    args.extend(prior_args.iter().cloned());
    let borrowed: Vec<&str> = args.iter().map(String::as_str).collect();
    invoke(&borrowed)
}

fn freeze_ok(root: &Path, name: &str, cases: &[(String, String)], prior_args: &[String]) -> Value {
    let outcome = freeze(root, name, cases, prior_args);
    assert_eq!(outcome.code, 0, "{}", outcome.stderr);
    assert_eq!(outcome.stderr, "");
    parse_json(&outcome.stdout)
}

fn score(
    root: &Path,
    plan: &Value,
    rows: &Value,
    commitment: &str,
    prior_args: &[String],
) -> Outcome {
    let plan_path = root.join("frozen-plan.json");
    let rows_path = root.join("saved-rows.json");
    write_json(&plan_path, plan);
    write_json(&rows_path, rows);
    let mut args = vec![
        "pair-gate".to_owned(),
        path_text(&plan_path),
        path_text(&rows_path),
        "--commitment".to_owned(),
        commitment.to_owned(),
    ];
    args.extend(prior_args.iter().cloned());
    let borrowed: Vec<&str> = args.iter().map(String::as_str).collect();
    invoke(&borrowed)
}

#[test]
fn pair_gate_freezes_scores_and_refuses_reused_cases() {
    let temp = temp_dir();
    let root = temp.path();
    let old = freeze_ok(root, "old", &cases("a", 6), &[]);
    let old_rows = acquire(&old, 10.0);
    let old_path = root.join("old-run.json");
    write_json(&old_path, &combined(&old, &old_rows));
    let prior = vec!["--prior".to_owned(), path_text(&old_path)];

    let reused = freeze(root, "reused", &cases("a", 6), &prior);
    assert_eq!(reused.code, 2);
    assert_eq!(reused.stdout, "");
    assert!(reused.stderr.contains("already seen"), "{}", reused.stderr);

    let fresh = freeze_ok(root, "fresh", &cases("b", 6), &prior);
    let declared = fresh
        .get("prior")
        .and_then(Value::as_array)
        .expect("declared prior receipts");
    assert_eq!(declared.len(), 1);
    assert_eq!(
        declared[0].get("commitment").and_then(Value::as_str),
        old.get("commitment").and_then(Value::as_str)
    );

    let commitment = fresh
        .get("commitment")
        .and_then(Value::as_str)
        .expect("fresh commitment");
    let scored = score(root, &fresh, &acquire(&fresh, 5.0), commitment, &prior);
    assert_eq!(scored.code, 0, "{}", scored.stderr);
    assert_eq!(parse_json(&scored.stdout)["status"], json!("pass"));

    let missing = score(root, &fresh, &acquire(&fresh, 5.0), commitment, &[]);
    assert_eq!(missing.code, 1);
    assert!(
        missing.stderr.contains("prior evidence differs"),
        "{}",
        missing.stderr
    );

    let mut typed = request(&cases("b", 6));
    typed["prior"] = fresh["prior"].clone();
    let typed_path = root.join("typed.json");
    write_json(&typed_path, &typed);
    let outcome = invoke(&["pair-gate", path_text(&typed_path).as_str()]);
    assert_eq!(outcome.code, 2);
    assert!(outcome.stderr.contains("--prior"), "{}", outcome.stderr);
}

#[test]
fn pair_gate_fails_closed_on_every_declared_prior_path() {
    let temp = temp_dir();
    let root = temp.path();
    let old = freeze_ok(root, "old", &cases("a", 6), &[]);
    let good_path = root.join("good-prior.json");
    write_json(&good_path, &combined(&old, &acquire(&old, 10.0)));

    let missing = root.join("missing-prior.json");
    let directory = root.join("prior-directory");
    assert!(std::fs::create_dir_all(&directory).is_ok());
    let corrupt = root.join("corrupt-prior.json");
    write_fixture(&corrupt, "{");
    let empty = root.join("empty-prior.json");
    write_fixture(&empty, "");
    let blank = root.join("blank-prior.jsonl");
    write_fixture(&blank, "\n{}\n");
    let oversized = root.join("oversized-prior.json");
    let file = match std::fs::File::create(&oversized) {
        Ok(file) => file,
        Err(error) => panic!("failed to create oversized fixture: {error}"),
    };
    assert!(file.set_len(MAX_PRIOR_FILE_BYTES).is_ok());

    let bad_paths = {
        #[cfg(unix)]
        {
            let symlink = root.join("symlink-prior.json");
            assert!(std::os::unix::fs::symlink(&good_path, &symlink).is_ok());
            vec![
                missing, directory, corrupt, empty, blank, oversized, symlink,
            ]
        }
        #[cfg(not(unix))]
        {
            vec![missing, directory, corrupt, empty, blank, oversized]
        }
    };

    for (index, bad) in bad_paths.iter().enumerate() {
        let prior = vec!["--prior".to_owned(), path_text(bad)];
        let outcome = freeze(root, &format!("bad-{index}"), &cases("c", 6), &prior);
        assert_ne!(outcome.code, 0, "{}: {}", bad.display(), outcome.stderr);
        assert!(
            outcome.stderr.contains("prior"),
            "{}: {}",
            bad.display(),
            outcome.stderr
        );
    }

    let good = vec!["--prior".to_owned(), path_text(&good_path)];
    assert_eq!(freeze(root, "good", &cases("c", 6), &good).code, 0);
}

#[test]
fn pair_gate_accepts_multiple_prior_flags_and_disjoint_cases() {
    let temp = temp_dir();
    let root = temp.path();
    let first = freeze_ok(root, "first", &cases("a", 6), &[]);
    let second = freeze_ok(root, "second", &cases("b", 6), &[]);
    let first_path = root.join("first-run.json");
    let second_path = root.join("second-run.json");
    write_json(&first_path, &combined(&first, &acquire(&first, 10.0)));
    write_json(&second_path, &combined(&second, &acquire(&second, 10.0)));
    let mut prior = vec![
        "--prior".to_owned(),
        path_text(&first_path),
        "--prior".to_owned(),
        path_text(&second_path),
    ];
    let fresh = freeze_ok(root, "fresh", &cases("c", 6), &prior);
    let declared = fresh
        .get("prior")
        .and_then(Value::as_array)
        .expect("both receipts");
    assert_eq!(declared.len(), 2);

    prior.truncate(2);
    let outcome = freeze(root, "reused", &cases("a", 6), &prior);
    assert_eq!(outcome.code, 2);
    assert!(
        outcome.stderr.contains("already seen"),
        "{}",
        outcome.stderr
    );
}

#[test]
fn pair_gate_accepts_adjacent_plan_and_evidence_paths() {
    let temp = temp_dir();
    let root = temp.path();
    let old = freeze_ok(root, "old", &cases("a", 6), &[]);
    let plan_path = root.join("old-plan.json");
    let rows_path = root.join("old-rows.json");
    write_json(&plan_path, &old);
    write_json(&rows_path, &acquire(&old, 10.0));

    let pair = vec![
        "--prior".to_owned(),
        path_text(&plan_path),
        path_text(&rows_path),
    ];
    let fresh = freeze_ok(root, "fresh", &cases("b", 6), &pair);
    assert!(
        fresh
            .get("prior")
            .and_then(Value::as_array)
            .is_some_and(|entries| entries.len() == 1)
    );

    let repeated = vec![
        "--prior".to_owned(),
        path_text(&plan_path),
        "--prior".to_owned(),
        path_text(&rows_path),
    ];
    let scored = score(
        root,
        &fresh,
        &acquire(&fresh, 5.0),
        fresh
            .get("commitment")
            .and_then(Value::as_str)
            .expect("commitment"),
        &repeated,
    );
    assert_eq!(scored.code, 0, "{}", scored.stderr);
}

#[test]
fn pair_gate_accepts_jsonl_prior_runs() {
    let temp = temp_dir();
    let root = temp.path();
    let old = freeze_ok(root, "old", &cases("a", 6), &[]);
    let rows = acquire(&old, 10.0);
    let mut text = old.to_string();
    text.push('\n');
    for row in rows.as_array().expect("rows") {
        text.push_str(&row.to_string());
        text.push('\n');
    }
    let prior_path = root.join("old-run.jsonl");
    write_fixture(&prior_path, &text);
    let prior = vec!["--prior".to_owned(), path_text(&prior_path)];
    let fresh = freeze_ok(root, "fresh", &cases("b", 6), &prior);
    assert!(
        fresh
            .get("prior")
            .and_then(Value::as_array)
            .is_some_and(|entries| entries.len() == 1)
    );

    let corrupt_path = root.join("corrupt-run.jsonl");
    write_fixture(&corrupt_path, &format!("{old}\nnot-json\n"));
    let corrupt = freeze(
        root,
        "corrupt",
        &cases("c", 6),
        &["--prior".to_owned(), path_text(&corrupt_path)],
    );
    assert_eq!(corrupt.code, 2);
    assert!(corrupt.stderr.contains("prior"), "{}", corrupt.stderr);
}

#[test]
fn pair_gate_accepts_bounded_multi_run_document() {
    let temp = temp_dir();
    let root = temp.path();
    let old = freeze_ok(root, "old", &cases("a", 6), &[]);
    let rows = acquire(&old, 10.0);
    let prior_path = root.join("pair-document.json");
    write_json(&prior_path, &json!([old, rows]));
    let prior = vec!["--prior".to_owned(), path_text(&prior_path)];
    let fresh = freeze_ok(root, "fresh", &cases("b", 6), &prior);
    assert!(
        fresh
            .get("prior")
            .and_then(Value::as_array)
            .is_some_and(|entries| entries.len() == 1)
    );
}

#[test]
fn pair_gate_refuses_evidence_without_a_plan() {
    let temp = temp_dir();
    let root = temp.path();
    let old = freeze_ok(root, "old", &cases("a", 6), &[]);
    let rows_path = root.join("rows-only.json");
    write_json(&rows_path, &acquire(&old, 10.0));
    let outcome = freeze(
        root,
        "fresh",
        &cases("b", 6),
        &["--prior".to_owned(), path_text(&rows_path)],
    );
    assert_eq!(outcome.code, 2);
    assert!(
        outcome.stderr.contains("missing its plan"),
        "{}",
        outcome.stderr
    );
}

#[cfg(unix)]
#[test]
fn pair_gate_refuses_symlinked_prior_descendants() {
    let temp = temp_dir();
    let root = temp.path();
    let old = freeze_ok(root, "old", &cases("a", 6), &[]);
    let target = root.join("real-prior.json");
    write_json(&target, &combined(&old, &acquire(&old, 10.0)));
    let directory = root.join("linked-directory");
    assert!(std::os::unix::fs::symlink(root, &directory).is_ok());
    let nested = directory.join("real-prior.json");
    let outcome = freeze(
        root,
        "fresh",
        &cases("b", 6),
        &["--prior".to_owned(), path_text(&nested)],
    );
    assert_eq!(outcome.code, 2);
    assert!(outcome.stderr.contains("symlink"), "{}", outcome.stderr);
}
