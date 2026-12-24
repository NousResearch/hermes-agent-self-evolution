//! Integration contracts for the offline `evolve` command surface.
//!
//! Every fixture uses synthetic placeholders only: no API keys, provider
//! endpoints, LAN hosts, or real agent transcripts appear in test data.

#![allow(clippy::similar_names, clippy::too_many_lines)]

use std::path::{Path, PathBuf};

use hermes_evolve_cli::{CRATE_VERSION, CliError, Command, ExitCode, parse_args, run};
use serde_json::{Value, json};

const VALID_SKILL: &str = "---\nname: synthetic-skill\ndescription: Synthetic fixture skill\n---\n\n# Synthetic Skill\n\nFollow the synthetic checklist and report the final answer.\n";
const PLAIN_SKILL: &str = "Just markdown body without frontmatter.\n";
const NO_CHANGE_METRICS: &str = "{\"status\":\"no_change\",\"skill_name\":\"synthetic-skill\"}\n";
const TARGET_SUITE: &str = r#"{
  "target": {
    "kind": "tool_description",
    "name": "synthetic_tool",
    "label": "target",
    "text": "Synthetic baseline tool description for validation.",
    "max_chars": 600,
    "max_growth": 1.0,
    "protected": []
  },
  "labels": {
    "target": "Synthetic baseline tool description for validation.",
    "other": "Synthetic alternative description."
  },
  "alternatives": {
    "other": "Synthetic alternative description."
  },
  "examples": [
    {"id": "synthetic-1", "request": "Synthetic request one", "gold": "target"},
    {"id": "synthetic-2", "request": "Synthetic request two", "gold": "other"}
  ],
  "split": {"seed": 1, "train": 0.5, "val": 0.25}
}
"#;
const WORKLOAD_REACH_PANEL: &str = r#"{
  "unit": "synthetic_request",
  "total": 100,
  "eligible": 100,
  "matched": 10,
  "families": 2,
  "unknown": 0,
  "min_bps": 100,
  "min_families": 1
}
"#;
const PROBE_SKILL: &str = "---\nname: synthetic-probes\ndescription: Synthetic lesson-probe fixture\n---\n\n# Synthetic Probes\n\nNever force-push to a shared branch; open a revert commit instead.\n\nThis synthetic paragraph keeps the fixture readable.\n";
const DEAD_PROBE_SIDECAR: &str = r#"{"lesson_probes":{"version":1,"samples":2,"max_model_calls":6}}
{"lesson_id":"force-push-dead","anchor":"Never force-push to a shared branch; open a revert commit instead.","scenario":"Undo a bad commit on a shared branch.","must_not_include":["forbidden synthetic marker"]}
"#;
const COVERED_PROBE_SIDECAR: &str = r#"{"lesson_probes":{"version":1,"samples":2,"max_model_calls":12}}
{"lesson_id":"force-push-dead","anchor":"Never force-push to a shared branch; open a revert commit instead.","scenario":"Undo a bad commit on a shared branch.","must_not_include":["forbidden synthetic marker"]}
{"lesson_id":"force-push","anchor":"Never force-push to a shared branch; open a revert commit instead.","scenario":"My shared branch has a bad commit, how do I undo it?","must_include":["revert commit"]}
"#;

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

fn fixture_root(temp: &tempfile::TempDir) -> PathBuf {
    match temp.path().canonicalize() {
        Ok(path) => path,
        Err(_) => temp.path().to_path_buf(),
    }
}

fn path_text(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn write_fixture(path: &Path, text: &str) {
    if let Some(parent) = path.parent() {
        assert!(
            std::fs::create_dir_all(parent).is_ok(),
            "failed to create fixture parent directory"
        );
    }
    assert!(
        std::fs::write(path, text).is_ok(),
        "failed to write fixture file"
    );
}

fn parse_json(text: &str) -> Value {
    match serde_json::from_str(text) {
        Ok(value) => value,
        Err(error) => panic!("invalid JSON output: {error}\n{text}"),
    }
}

#[cfg(unix)]
fn make_symlink(target: &Path, link: &Path) {
    assert!(
        std::os::unix::fs::symlink(target, link).is_ok(),
        "failed to create fixture symlink"
    );
}

#[test]
fn help_lists_the_command_surface() {
    let out = invoke(&["--help"]);
    assert_eq!(out.code, 0);
    assert_eq!(out.stderr, "");
    for expected in [
        "evolve",
        "skill",
        "report",
        "validate",
        "verify",
        "continuation",
        "version",
    ] {
        assert!(
            out.stdout.contains(expected),
            "help output missing {expected}: {}",
            out.stdout
        );
    }
}

#[test]
fn version_flag_and_subcommand_report_status() {
    let expected = format!("evolve {CRATE_VERSION}");

    let flag = invoke(&["--version"]);
    assert_eq!(flag.code, 0);
    assert_eq!(flag.stderr, "");
    assert_eq!(flag.stdout.trim(), expected.as_str());

    let plain = invoke(&["version"]);
    assert_eq!(plain.code, 0);
    assert_eq!(plain.stderr, "");
    assert_eq!(plain.stdout.lines().next(), Some(expected.as_str()));
    assert!(plain.stdout.contains("crate_count: 20"));
    assert!(plain.stdout.contains("status: ok"));

    let json = invoke(&["version", "--json"]);
    assert_eq!(json.code, 0);
    assert_eq!(json.stderr, "");
    let value = parse_json(&json.stdout);
    assert_eq!(value["binary"].as_str(), Some("evolve"));
    assert_eq!(value["version"].as_str(), Some(CRATE_VERSION));
    assert_eq!(value["crate_count"].as_u64(), Some(20));
    assert_eq!(value["status"].as_str(), Some("ok"));
    assert_eq!(value["crates"].as_array().map_or(0, Vec::len), 8);
}

#[test]
fn unknown_flags_return_exit_code_two() {
    let top = invoke(&["--definitely-unknown"]);
    assert_eq!(top.code, 2);
    assert_eq!(top.stdout, "");
    assert!(top.stderr.contains("--definitely-unknown"));
    assert!(top.stderr.contains("error"));

    let nested = invoke(&["skill", "--unknown-skill-flag"]);
    assert_eq!(nested.code, 2);
    assert_eq!(nested.stdout, "");
    assert!(nested.stderr.contains("--unknown-skill-flag"));
}

#[test]
fn lesson_probes_cli_prints_unguarded_passages_before_the_verdict() {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let baseline = root.join("probes").join("SKILL.md");
    let candidate = root.join("probes-candidate.md");
    let sidecar = root.join("dead.probes.jsonl");
    let report_path = root.join("probe-report.json");
    write_fixture(&baseline, PROBE_SKILL);
    write_fixture(&candidate, PROBE_SKILL);
    write_fixture(&sidecar, DEAD_PROBE_SIDECAR);
    let baseline_text = path_text(&baseline);
    let candidate_text = path_text(&candidate);
    let sidecar_text = path_text(&sidecar);
    let report_text = path_text(&report_path);

    let out = invoke(&[
        "lesson-probes",
        "--baseline",
        baseline_text.as_str(),
        "--candidate",
        candidate_text.as_str(),
        "--probes",
        sidecar_text.as_str(),
        "--report",
        report_text.as_str(),
    ]);
    assert_eq!(out.code, 2);
    assert_eq!(out.stderr, "");
    let unguarded =
        "  unguarded: Never force-push to a shared branch; open a revert commit instead.";
    let Some(unguarded_index) = out.stdout.lines().position(|line| line == unguarded) else {
        panic!("missing unguarded line: {}", out.stdout);
    };
    let Some(verdict_index) = out
        .stdout
        .lines()
        .position(|line| line.starts_with("FAIL "))
    else {
        panic!("missing FAIL summary: {}", out.stdout);
    };
    assert!(
        unguarded_index < verdict_index,
        "unguarded line must precede the verdict: {}",
        out.stdout
    );

    let Ok(report_text) = std::fs::read_to_string(&report_path) else {
        panic!("missing report file at {}", report_path.display());
    };
    let report = parse_json(&report_text);
    assert_eq!(report["outcomes"][0]["status"], json!("dead"));
    assert_eq!(
        report["unguarded"],
        json!(["Never force-push to a shared branch; open a revert commit instead."])
    );
}

#[test]
fn lesson_probes_cli_second_discriminating_probe_covers_the_passage() {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let baseline = root.join("probes-covered").join("SKILL.md");
    let candidate = root.join("probes-covered-candidate.md");
    let sidecar = root.join("covered.probes.jsonl");
    write_fixture(&baseline, PROBE_SKILL);
    write_fixture(&candidate, PROBE_SKILL);
    write_fixture(&sidecar, COVERED_PROBE_SIDECAR);
    let baseline_text = path_text(&baseline);
    let candidate_text = path_text(&candidate);
    let sidecar_text = path_text(&sidecar);

    let out = invoke(&[
        "lesson-probes",
        "--baseline",
        baseline_text.as_str(),
        "--candidate",
        candidate_text.as_str(),
        "--probes",
        sidecar_text.as_str(),
        "--responder",
        "extractive",
    ]);
    assert_eq!(out.code, 0);
    assert_eq!(out.stderr, "");
    assert!(out.stdout.contains("  dead"));
    assert!(out.stdout.contains("  discriminating"));
    assert!(out.stdout.contains("PASS "));
    assert!(
        !out.stdout.contains("unguarded:"),
        "a second discriminating probe must cover the passage: {}",
        out.stdout
    );
}

#[test]
fn lesson_probes_cli_refuses_stale_report_when_no_sidecar_ran() {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let baseline = root.join("stale").join("SKILL.md");
    let candidate = root.join("stale-candidate.md");
    let sidecar = root.join("stale").join("SKILL.probes.jsonl");
    let report_path = root.join("stale-report.json");
    write_fixture(&baseline, PROBE_SKILL);
    write_fixture(&candidate, PROBE_SKILL);
    write_fixture(&sidecar, COVERED_PROBE_SIDECAR);
    let baseline_text = path_text(&baseline);
    let candidate_text = path_text(&candidate);
    let report_text = path_text(&report_path);

    let first = invoke(&[
        "lesson-probes",
        "--baseline",
        baseline_text.as_str(),
        "--candidate",
        candidate_text.as_str(),
        "--report",
        report_text.as_str(),
    ]);
    assert_eq!(first.code, 0);
    assert_eq!(first.stderr, "");
    let Ok(written) = std::fs::read(&report_path) else {
        panic!("missing report file at {}", report_path.display());
    };
    assert_ne!(written.len(), 0);

    assert!(
        std::fs::remove_file(&sidecar).is_ok(),
        "failed to remove fixture sidecar"
    );

    let refused = invoke(&[
        "lesson-probes",
        "--baseline",
        baseline_text.as_str(),
        "--candidate",
        candidate_text.as_str(),
        "--report",
        report_text.as_str(),
    ]);
    assert_eq!(refused.code, ExitCode::Usage.code());
    assert_eq!(refused.stderr, "");
    assert!(refused.stdout.contains("no probe sidecar at"));
    assert!(
        refused.stdout.contains("REFUSED no probes ran"),
        "missing refusal line: {}",
        refused.stdout
    );
    let Ok(unchanged) = std::fs::read(&report_path) else {
        panic!("missing report file at {}", report_path.display());
    };
    assert_eq!(unchanged, written);

    let json_refused = invoke(&[
        "--json",
        "lesson-probes",
        "--baseline",
        baseline_text.as_str(),
        "--candidate",
        candidate_text.as_str(),
        "--report",
        report_text.as_str(),
    ]);
    assert_eq!(json_refused.code, ExitCode::Usage.code());
    assert_eq!(json_refused.stderr, "");
    assert!(
        json_refused.stdout.contains("REFUSED no probes ran"),
        "missing refusal line: {}",
        json_refused.stdout
    );
    let Ok(json_unchanged) = std::fs::read(&report_path) else {
        panic!("missing report file at {}", report_path.display());
    };
    assert_eq!(json_unchanged, written);

    let fresh = root.join("fresh-report.json");
    let fresh_text = path_text(&fresh);
    let absent = invoke(&[
        "lesson-probes",
        "--baseline",
        baseline_text.as_str(),
        "--candidate",
        candidate_text.as_str(),
        "--report",
        fresh_text.as_str(),
    ]);
    assert_eq!(absent.code, 0);
    assert_eq!(absent.stderr, "");
    assert!(
        !fresh.exists(),
        "a run without a sidecar must not write a report at {}",
        fresh.display()
    );

    let plain = invoke(&[
        "lesson-probes",
        "--baseline",
        baseline_text.as_str(),
        "--candidate",
        candidate_text.as_str(),
    ]);
    assert_eq!(plain.code, 0);
    assert_eq!(plain.stderr, "");
    assert!(plain.stdout.contains("no probe sidecar at"));
}

#[test]
fn lesson_probes_cli_refuses_stale_report_for_missing_probes_path() {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let baseline = root.join("typo").join("SKILL.md");
    let candidate = root.join("typo-candidate.md");
    let sidecar = root.join("typo").join("SKILL.probes.jsonl");
    let typo = root.join("typo").join("SKILL.probes.json");
    let report_path = root.join("typo-report.json");
    write_fixture(&baseline, PROBE_SKILL);
    write_fixture(&candidate, PROBE_SKILL);
    write_fixture(&sidecar, COVERED_PROBE_SIDECAR);
    let baseline_text = path_text(&baseline);
    let candidate_text = path_text(&candidate);
    let typo_text = path_text(&typo);
    let report_text = path_text(&report_path);

    let first = invoke(&[
        "lesson-probes",
        "--baseline",
        baseline_text.as_str(),
        "--candidate",
        candidate_text.as_str(),
        "--report",
        report_text.as_str(),
    ]);
    assert_eq!(first.code, 0);
    assert_eq!(first.stderr, "");
    let Ok(written) = std::fs::read(&report_path) else {
        panic!("missing report file at {}", report_path.display());
    };
    assert_ne!(written.len(), 0);

    let refused = invoke(&[
        "lesson-probes",
        "--baseline",
        baseline_text.as_str(),
        "--candidate",
        candidate_text.as_str(),
        "--probes",
        typo_text.as_str(),
        "--report",
        report_text.as_str(),
    ]);
    assert_eq!(refused.code, ExitCode::Usage.code());
    assert_eq!(refused.stderr, "");
    assert!(refused.stdout.contains("no probe sidecar at"));
    assert!(
        refused.stdout.contains(typo_text.as_str()),
        "stdout must name the missing probes path: {}",
        refused.stdout
    );
    assert!(
        refused.stdout.contains("REFUSED no probes ran"),
        "missing refusal line: {}",
        refused.stdout
    );
    let Ok(unchanged) = std::fs::read(&report_path) else {
        panic!("missing report file at {}", report_path.display());
    };
    assert_eq!(unchanged, written);

    let typo_fresh = root.join("typo-fresh-report.json");
    let typo_fresh_text = path_text(&typo_fresh);
    let typo_absent = invoke(&[
        "lesson-probes",
        "--baseline",
        baseline_text.as_str(),
        "--candidate",
        candidate_text.as_str(),
        "--probes",
        typo_text.as_str(),
        "--report",
        typo_fresh_text.as_str(),
    ]);
    assert_eq!(typo_absent.code, 0);
    assert_eq!(typo_absent.stderr, "");
    assert!(
        !typo_fresh.exists(),
        "a typo probes path must not write a fresh report at {}",
        typo_fresh.display()
    );

    let typo_plain = invoke(&[
        "lesson-probes",
        "--baseline",
        baseline_text.as_str(),
        "--candidate",
        candidate_text.as_str(),
        "--probes",
        typo_text.as_str(),
    ]);
    assert_eq!(typo_plain.code, 0);
    assert_eq!(typo_plain.stderr, "");
    assert!(typo_plain.stdout.contains("no probe sidecar at"));
    assert!(
        typo_plain.stdout.contains(typo_text.as_str()),
        "stdout must name the missing probes path: {}",
        typo_plain.stdout
    );
}

#[cfg(unix)]
#[test]
fn lesson_probes_cli_refuses_dangling_symlink_report_without_creating_target() {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let baseline = root.join("dangling").join("SKILL.md");
    let candidate = root.join("dangling-candidate.md");
    let target = root.join("dangling-target.json");
    let report_path = root.join("dangling-report.json");
    write_fixture(&baseline, PROBE_SKILL);
    write_fixture(&candidate, PROBE_SKILL);
    make_symlink(&target, &report_path);
    let baseline_text = path_text(&baseline);
    let candidate_text = path_text(&candidate);
    let report_text = path_text(&report_path);

    let refused = invoke(&[
        "lesson-probes",
        "--baseline",
        baseline_text.as_str(),
        "--candidate",
        candidate_text.as_str(),
        "--report",
        report_text.as_str(),
    ]);
    assert_eq!(refused.code, ExitCode::Usage.code());
    assert_eq!(refused.stderr, "");
    assert!(refused.stdout.contains("no probe sidecar at"));
    assert!(
        refused.stdout.contains("REFUSED no probes ran"),
        "missing refusal line: {}",
        refused.stdout
    );

    let Ok(metadata) = std::fs::symlink_metadata(&report_path) else {
        panic!("missing report symlink at {}", report_path.display());
    };
    assert!(
        metadata.file_type().is_symlink(),
        "the report path must stay a symlink at {}",
        report_path.display()
    );
    assert_eq!(
        std::fs::read_link(&report_path).ok(),
        Some(target.clone()),
        "the report symlink must keep pointing at the dangling target"
    );
    assert!(
        !target.exists(),
        "the dangling target must not be created at {}",
        target.display()
    );
}

#[test]
fn skill_dry_run_rejects_missing_and_invalid_baseline() {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let valid = root.join("skills").join("synthetic-skill").join("SKILL.md");
    write_fixture(&valid, VALID_SKILL);
    let plain = root.join("plain.md");
    write_fixture(&plain, PLAIN_SKILL);
    let missing_path = root.join("missing").join("SKILL.md");
    let missing_text = path_text(&missing_path);
    let plain_text = path_text(&plain);

    let missing = invoke(&[
        "skill",
        "--dry-run",
        "--skill",
        missing_text.as_str(),
        "--no-lesson-probes",
    ]);
    assert_eq!(missing.code, 1);
    assert!(missing.stderr.contains("not found"));

    let invalid = invoke(&[
        "skill",
        "--dry-run",
        "--skill",
        plain_text.as_str(),
        "--no-lesson-probes",
    ]);
    assert_eq!(invalid.code, 1);
    assert!(invalid.stderr.contains("Invalid baseline"));
}

#[test]
fn skill_dry_run_rejects_invalid_metric_and_alpha() {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let valid = root.join("skills").join("synthetic-skill").join("SKILL.md");
    write_fixture(&valid, VALID_SKILL);
    let valid_text = path_text(&valid);

    let metric = invoke(&[
        "skill",
        "--dry-run",
        "--skill",
        valid_text.as_str(),
        "--metric",
        "bogus",
    ]);
    assert_eq!(metric.code, 2);
    assert!(metric.stderr.contains("bogus"));

    let alpha = invoke(&[
        "skill",
        "--dry-run",
        "--skill",
        valid_text.as_str(),
        "--significance-alpha",
        "1.5",
    ]);
    assert_eq!(alpha.code, 1);
    assert!(alpha.stderr.contains("significance_alpha"));

    let exact = invoke(&[
        "skill",
        "--dry-run",
        "--skill",
        valid_text.as_str(),
        "--metric",
        "exact",
        "--no-lesson-probes",
    ]);
    assert_eq!(exact.code, 1);
    assert!(exact.stderr.contains("--eval-source golden"));
}

#[test]
fn skill_dry_run_valid_path_emits_plain_and_json() {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let valid = root.join("skills").join("synthetic-skill").join("SKILL.md");
    write_fixture(&valid, VALID_SKILL);
    let valid_text = path_text(&valid);

    let plain = invoke(&[
        "skill",
        "--dry-run",
        "--skill",
        valid_text.as_str(),
        "--no-lesson-probes",
        "--metric",
        "heuristic",
        "--max-iterations",
        "2",
        "--seed",
        "7",
        "--significance-alpha",
        "0.05",
    ]);
    assert_eq!(plain.code, 0);
    assert_eq!(plain.stderr, "");
    assert!(plain.stdout.contains("status: dry_run"));
    assert!(plain.stdout.contains("SKILL.md"));

    let json = invoke(&[
        "--json",
        "skill",
        "--dry-run",
        "--skill",
        valid_text.as_str(),
        "--no-lesson-probes",
        "--metric",
        "heuristic",
    ]);
    assert_eq!(json.code, 0);
    assert_eq!(json.stderr, "");
    let value = parse_json(&json.stdout);
    assert_eq!(value["status"].as_str(), Some("dry_run"));
    assert!(
        value["skill_path"]
            .as_str()
            .is_some_and(|path| path.ends_with("SKILL.md"))
    );
}

#[test]
fn skill_refuses_live_and_test_command_execution() {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let valid = root.join("skills").join("synthetic-skill").join("SKILL.md");
    write_fixture(&valid, VALID_SKILL);
    let valid_text = path_text(&valid);

    let missing_models = invoke(&[
        "skill",
        "--skill",
        valid_text.as_str(),
        "--no-lesson-probes",
    ]);
    assert_eq!(missing_models.code, 1);
    assert!(missing_models.stderr.contains("--eval-model"));
    assert!(missing_models.stderr.contains("--optimizer-model"));

    let missing_endpoint = invoke(&[
        "skill",
        "--skill",
        valid_text.as_str(),
        "--no-lesson-probes",
        "--eval-model",
        "test/task",
        "--optimizer-model",
        "test/reflection",
    ]);
    assert_eq!(missing_endpoint.code, 1);
    assert!(missing_endpoint.stderr.contains("--api-base"));

    let unsafe_endpoint = invoke(&[
        "skill",
        "--skill",
        valid_text.as_str(),
        "--no-lesson-probes",
        "--eval-model",
        "test/task",
        "--optimizer-model",
        "test/reflection",
        "--api-base",
        "http://192.0.2.1/v1",
    ]);
    assert_eq!(unsafe_endpoint.code, 1);
    assert!(unsafe_endpoint.stderr.contains("--allow-remote-endpoint"));

    let test_cmd = invoke(&[
        "skill",
        "--dry-run",
        "--skill",
        valid_text.as_str(),
        "--no-lesson-probes",
        "--test-cmd",
        "echo synthetic-placeholder",
    ]);
    assert_eq!(test_cmd.code, 1);
    assert!(test_cmd.stderr.contains("--test-cmd"));
    assert!(test_cmd.stderr.contains("never executes subprocesses"));

    let run_tests = invoke(&[
        "skill",
        "--dry-run",
        "--skill",
        valid_text.as_str(),
        "--no-lesson-probes",
        "--run-tests",
    ]);
    assert_eq!(run_tests.code, 1);
    assert!(run_tests.stderr.contains("--run-tests"));
    assert!(run_tests.stderr.contains("never executes subprocesses"));
}

#[test]
fn skill_cap_task_starts_requires_gepa_before_effects() {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let valid = root.join("skills").join("synthetic-skill").join("SKILL.md");
    write_fixture(&valid, VALID_SKILL);
    let valid_text = path_text(&valid);
    let output = root.join("cap-must-not-run");
    let output_text = path_text(&output);

    let out = invoke(&[
        "skill",
        "--skill",
        valid_text.as_str(),
        "--optimizer",
        "mipro",
        "--cap-task-starts",
        "--dry-run",
        "--eval-model",
        "test/task",
        "--optimizer-model",
        "test/reflection",
        "--output-dir",
        output_text.as_str(),
        "--no-lesson-probes",
    ]);

    assert_eq!(out.code, 1);
    assert_eq!(out.stdout, "");
    assert!(
        out.stderr
            .contains("--cap-task-starts requires --optimizer gepa"),
        "{}",
        out.stderr
    );
    assert!(!output.exists());
}

#[test]
fn skill_parses_all_upstream_aliases_and_live_options() {
    let args: Vec<String> = [
        "skill",
        "--skill",
        "synthetic-skill",
        "--dry-run",
        "--iterations",
        "3",
        "--eval-source",
        "sessiondb",
        "--dataset-path",
        "dataset-output",
        "--hermes-repo",
        "repository",
        "--allow-session-data",
        "--run-tests",
        "--optimizer",
        "mipro",
        "--judge-model",
        "test/judge",
        "--api-base",
        "http://127.0.0.1:8000/v1",
        "--api-key-env",
        "LOCAL_TEST_KEY",
        "--reflection-api-base",
        "http://127.0.0.1:8001/v1",
        "--reflection-api-key-env",
        "LOCAL_REFLECTION_KEY",
        "--allow-remote-endpoint",
        "--request-timeout",
        "12.5",
        "--lm-retries",
        "4",
        "--max-lm-calls",
        "9",
        "--max-wall-seconds",
        "42.5",
        "--score-saved-task",
        "--claude-projects",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let Ok(cli) = parse_args(&args) else {
        panic!("expected all upstream aliases and flags to parse");
    };
    let Command::Skill(skill) = cli.command else {
        panic!("expected the skill subcommand");
    };
    let options = skill.pipeline_options();
    assert_eq!(options.iterations, 3);
    assert_eq!(
        options.eval_source,
        hermes_evolve_pipeline::EvalSource::SessionDb
    );
    assert_eq!(options.dataset_path, Some(PathBuf::from("dataset-output")));
    assert_eq!(options.hermes_repo, Some(PathBuf::from("repository")));
    assert!(options.allow_session_data);
    assert!(options.run_tests);
    assert_eq!(
        options.optimizer,
        hermes_evolve_pipeline::OptimizerKind::Mipro
    );
    assert_eq!(options.judge_model.as_deref(), Some("test/judge"));
    assert_eq!(
        options.api_base.as_deref(),
        Some("http://127.0.0.1:8000/v1")
    );
    assert_eq!(options.api_key_env.as_deref(), Some("LOCAL_TEST_KEY"));
    assert_eq!(
        options.reflection_api_base.as_deref(),
        Some("http://127.0.0.1:8001/v1")
    );
    assert_eq!(
        options.reflection_api_key_env.as_deref(),
        Some("LOCAL_REFLECTION_KEY")
    );
    assert!(options.allow_remote_endpoint);
    assert_eq!(options.request_timeout, 12.5);
    assert_eq!(options.lm_retries, 4);
    assert_eq!(options.max_lm_calls, Some(9));
    assert_eq!(options.max_wall_seconds, Some(42.5));
    assert!(options.score_saved_task);
    assert!(options.claude_projects);
}

#[test]
fn skill_validates_live_numeric_and_credential_options() {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let valid = root.join("skills").join("synthetic-skill").join("SKILL.md");
    write_fixture(&valid, VALID_SKILL);
    let valid_text = path_text(&valid);

    for (flag, value, expected) in [
        ("--request-timeout", "nan", "--request-timeout"),
        ("--request-timeout", "0", "--request-timeout"),
        ("--request-timeout", "301", "--request-timeout"),
        ("--max-wall-seconds", "inf", "--max-wall-seconds"),
        ("--max-wall-seconds", "-1", "--max-wall-seconds"),
        ("--max-lm-calls", "0", "--max-lm-calls"),
        ("--lm-retries", "9", "--lm-retries"),
        ("--api-key-env", "not-a-variable", "api_key_env"),
        (
            "--reflection-api-key-env",
            "also-not-a-variable",
            "api_key_env",
        ),
    ] {
        let out = invoke(&[
            "skill",
            "--dry-run",
            "--skill",
            valid_text.as_str(),
            "--no-lesson-probes",
            flag,
            value,
        ]);
        assert_eq!(out.code, 1, "{flag} {value}: {}", out.stderr);
        assert!(out.stderr.contains(expected), "{flag}: {}", out.stderr);
    }
}

#[test]
fn skill_rejects_conflicting_api_key_sources() {
    for (env_flag, file_flag) in [
        ("--api-key-env", "--api-key-file"),
        ("--reflection-api-key-env", "--reflection-api-key-file"),
    ] {
        let args: Vec<String> = [
            "skill",
            "--skill",
            "synthetic-skill",
            env_flag,
            "LOCAL_TEST_KEY",
            file_flag,
            "key-file",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let Err(error) = parse_args(&args) else {
            panic!("expected {env_flag} and {file_flag} to conflict");
        };
        let message = error.to_string();
        assert!(message.contains("cannot be used with"), "{message}");
        assert!(message.contains(env_flag), "{message}");
        assert!(message.contains(file_flag), "{message}");
    }
}

#[test]
fn skill_wires_upstream_role_cache_and_trial_flags() {
    let args: Vec<String> = [
        "skill",
        "--skill",
        "synthetic-skill",
        "--dry-run",
        "--no-lesson-probes",
        "--dataset-model",
        "openai/generator",
        "--no-response-cache",
        "--served-task-model",
        "served-task",
        "--served-judge-model",
        "served-judge",
        "--served-dataset-model",
        "served-dataset",
        "--served-relevance-model",
        "served-relevance",
        "--served-reflection-model",
        "served-reflection",
        "--trial-id",
        "panel-7",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let Ok(cli) = parse_args(&args) else {
        panic!("expected upstream role flags to parse");
    };
    let Command::Skill(skill) = cli.command else {
        panic!("expected the skill subcommand");
    };
    let options = skill.pipeline_options();
    assert_eq!(options.dataset_model.as_deref(), Some("openai/generator"));
    assert!(!options.response_cache);
    assert_eq!(options.served_task_model.as_deref(), Some("served-task"));
    assert_eq!(options.served_judge_model.as_deref(), Some("served-judge"));
    assert_eq!(
        options.served_dataset_model.as_deref(),
        Some("served-dataset")
    );
    assert_eq!(
        options.served_relevance_model.as_deref(),
        Some("served-relevance")
    );
    assert_eq!(
        options.served_reflection_model.as_deref(),
        Some("served-reflection")
    );
    assert_eq!(options.trial_id.as_deref(), Some("panel-7"));
}

#[test]
fn skill_preflight_rejects_misplaced_dataset_model_and_bad_trial_id() {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let valid = root.join("skills").join("synthetic-skill").join("SKILL.md");
    write_fixture(&valid, VALID_SKILL);
    let valid_text = path_text(&valid);

    let dataset = invoke(&[
        "skill",
        "--dry-run",
        "--skill",
        valid_text.as_str(),
        "--no-lesson-probes",
        "--dataset-mode",
        "sessiondb",
        "--dataset-model",
        "openai/generator",
    ]);
    assert_eq!(dataset.code, 1);
    assert!(
        dataset
            .stderr
            .contains("--dataset-model applies only to --eval-source synthetic"),
        "{}",
        dataset.stderr
    );

    let trial = invoke(&[
        "skill",
        "--dry-run",
        "--skill",
        valid_text.as_str(),
        "--no-lesson-probes",
        "--trial-id",
        "bad\u{202e}",
    ]);
    assert_eq!(trial.code, 1);
    assert!(
        trial.stderr.contains("trial id must be"),
        "{}",
        trial.stderr
    );
}

#[test]
fn report_inspects_no_change_run_and_refuses_missing_entries() {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let run_dir = root
        .join("output")
        .join("synthetic-skill")
        .join("20260101_000000_000000");
    write_fixture(&run_dir.join("metrics.json"), NO_CHANGE_METRICS);
    write_fixture(&run_dir.join("baseline_skill.md"), VALID_SKILL);
    write_fixture(&run_dir.join("evolved_skill.md"), VALID_SKILL);
    write_fixture(&run_dir.join("skill.diff"), "synthetic diff\n");
    let run_text = path_text(&run_dir);

    let plain = invoke(&["report", "--run-dir", run_text.as_str()]);
    assert_eq!(plain.code, 0);
    assert_eq!(plain.stderr, "");
    assert!(plain.stdout.contains("status: no_change"));
    assert!(plain.stdout.contains("baseline_skill.md=yes"));

    let json = invoke(&["report", "--run-dir", run_text.as_str(), "--json"]);
    assert_eq!(json.code, 0);
    assert_eq!(json.stderr, "");
    let value = parse_json(&json.stdout);
    assert_eq!(value["status"].as_str(), Some("no_change"));
    assert_eq!(
        value["artifacts"]["baseline_skill.md"].as_bool(),
        Some(true)
    );

    let missing_path = root.join("missing-run");
    let missing_text = path_text(&missing_path);
    let missing = invoke(&["report", "--run-dir", missing_text.as_str()]);
    assert_eq!(missing.code, 1);
    assert_eq!(missing.stdout, "");
    assert!(missing.stderr.contains("not found"));

    #[cfg(unix)]
    {
        let link = root.join("linked-run");
        make_symlink(&run_dir, &link);
        let link_text = path_text(&link);
        let linked = invoke(&["report", "--run-dir", link_text.as_str()]);
        assert_eq!(linked.code, 1);
        assert!(linked.stderr.contains("refusing symlink"));
    }
}

#[test]
fn validate_checks_skills_and_size_override() {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let valid = root.join("skills").join("synthetic-skill").join("SKILL.md");
    write_fixture(&valid, VALID_SKILL);
    let valid_text = path_text(&valid);

    let ok = invoke(&["validate", "--file", valid_text.as_str()]);
    assert_eq!(ok.code, 0);
    assert_eq!(ok.stderr, "");
    assert!(ok.stdout.contains("valid: true"));
    assert!(ok.stdout.contains("kind: skill"));

    let invalid = root.join("plain.md");
    write_fixture(&invalid, PLAIN_SKILL);
    let invalid_text = path_text(&invalid);
    let bad = invoke(&["validate", "--file", invalid_text.as_str()]);
    assert_eq!(bad.code, 1);
    assert!(bad.stdout.contains("valid: false"));
    assert!(bad.stdout.contains("skill_structure"));
    assert!(bad.stderr.contains("validation failed"));

    let oversized = invoke(&[
        "validate",
        "--file",
        valid_text.as_str(),
        "--max-skill-size",
        "10",
    ]);
    assert_eq!(oversized.code, 1);
    assert!(oversized.stdout.contains("size_limit"));
}

#[test]
fn validate_handles_target_suites_and_symlinks() {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let suite = root.join("suite.json");
    write_fixture(&suite, TARGET_SUITE);
    let suite_text = path_text(&suite);
    let target = invoke(&["validate", "--file", suite_text.as_str()]);
    assert_eq!(target.code, 0);
    assert_eq!(target.stderr, "");
    assert!(target.stdout.contains("valid: true"));
    assert!(target.stdout.contains("kind: target"));

    #[cfg(unix)]
    {
        let skill = root.join("skills").join("synthetic-skill").join("SKILL.md");
        write_fixture(&skill, VALID_SKILL);
        let link = root.join("linked-skill.md");
        make_symlink(&skill, &link);
        let link_text = path_text(&link);
        let refused = invoke(&["validate", "--file", link_text.as_str()]);
        assert_eq!(refused.code, 1);
        assert!(refused.stderr.contains("refusing symlink"));
    }
}

#[test]
fn continuation_reports_manifest_plain_and_json() {
    let plain = invoke(&["continuation"]);
    assert_eq!(plain.code, 0);
    assert_eq!(plain.stderr, "");
    assert!(plain.stdout.contains("status: ok"));
    assert!(plain.stdout.contains("generator: continuation-v1"));
    assert!(plain.stdout.contains("instances: 72"));
    assert!(plain.stdout.contains("dev: 36"));
    assert!(plain.stdout.contains("test: 36"));

    let json = invoke(&["continuation", "--json"]);
    assert_eq!(json.code, 0);
    assert_eq!(json.stderr, "");
    let value = parse_json(&json.stdout);
    assert_eq!(value["status"].as_str(), Some("ok"));
    assert_eq!(value["generator"].as_str(), Some("continuation-v1"));
    assert_eq!(value["instances"].as_u64(), Some(72));
    assert_eq!(value["dev"].as_u64(), Some(36));
    assert_eq!(value["test"].as_u64(), Some(36));
    assert_eq!(value["families"].as_array().map_or(0, Vec::len), 3);
}

#[test]
fn verify_delegates_offline_and_refuses_bad_usage() {
    let missing = invoke(&["verify"]);
    assert_eq!(missing.code, 2);
    assert_ne!(missing.stderr, "");

    let unknown = invoke(&["verify", "synthetic-unknown-command"]);
    assert_eq!(unknown.code, 2);
    assert!(unknown.stderr.contains("unknown command"));

    let temp = temp_dir();
    let root = fixture_root(&temp);
    let panel = root.join("workload-reach.json");
    write_fixture(&panel, WORKLOAD_REACH_PANEL);
    let panel_text = path_text(&panel);
    let ok = invoke(&["verify", "workload-reach", panel_text.as_str()]);
    assert_eq!(ok.code, 0);
    assert_eq!(ok.stderr, "");
    assert!(ok.stdout.contains("trial_candidate"));

    #[cfg(unix)]
    {
        let link = root.join("linked-panel.json");
        make_symlink(&panel, &link);
        let link_text = path_text(&link);
        let refused = invoke(&["verify", "workload-reach", link_text.as_str()]);
        assert_eq!(refused.code, 2);
        assert!(refused.stderr.contains("refusing symlink"));
    }
}

#[test]
fn skill_protected_flags_repeat_and_copy_into_pipeline_options() {
    let args: Vec<String> = [
        "skill",
        "--skill",
        "synthetic-skill",
        "--dry-run",
        "--protect-category",
        "safety",
        "--protect-category",
        "billing",
        "--protect-pass-threshold",
        "0.7",
        "--protect-min-units",
        "5",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let Ok(cli) = parse_args(&args) else {
        panic!("expected repeated protected-category flags to parse");
    };
    let Command::Skill(skill) = cli.command else {
        panic!("expected the skill subcommand");
    };
    let options = skill.pipeline_options();
    assert_eq!(
        options.protected_categories,
        vec!["safety".to_owned(), "billing".to_owned()]
    );
    assert_eq!(options.protected_pass_threshold, Some(0.7));
    assert_eq!(options.protected_min_units, Some(5));
}

#[test]
fn skill_invalid_protected_rules_fail_closed() {
    let temp = temp_dir();
    let root = fixture_root(&temp);
    let valid = root.join("skills").join("synthetic-skill").join("SKILL.md");
    write_fixture(&valid, VALID_SKILL);
    let valid_text = path_text(&valid);
    let cases: Vec<Vec<&str>> = vec![
        vec!["--protect-category", "safety"],
        vec![
            "--protect-category",
            "safety",
            "--protect-pass-threshold",
            "0.7",
        ],
        vec!["--protect-category", "safety", "--protect-min-units", "5"],
        vec![
            "--protect-pass-threshold",
            "0.7",
            "--protect-min-units",
            "5",
        ],
        vec!["--protect-min-units", "5"],
        vec![
            "--protect-category",
            " ",
            "--protect-pass-threshold",
            "0.7",
            "--protect-min-units",
            "5",
        ],
        vec![
            "--protect-category",
            "safety",
            "--protect-category",
            " safety ",
            "--protect-pass-threshold",
            "0.7",
            "--protect-min-units",
            "5",
        ],
    ];
    let invalid_thresholds = ["0", "-0.1", "1.1", "NaN", "inf", "-inf"];
    let mut cases = cases;
    for threshold in invalid_thresholds {
        cases.push(vec![
            "--protect-category",
            "safety",
            "--protect-pass-threshold",
            threshold,
            "--protect-min-units",
            "5",
        ]);
    }
    cases.push(vec![
        "--protect-category",
        "safety",
        "--protect-pass-threshold",
        "0.7",
        "--protect-min-units",
        "0",
    ]);

    for extra in cases {
        let mut args = vec![
            "skill",
            "--dry-run",
            "--skill",
            valid_text.as_str(),
            "--no-lesson-probes",
        ];
        args.extend(extra.iter().copied());
        let out = invoke(&args);
        assert_eq!(out.code, 1, "{extra:?}: {}", out.stderr);
        assert_eq!(out.stdout, "", "{extra:?}");
        assert!(
            out.stderr.to_ascii_lowercase().contains("protect"),
            "{extra:?}: {}",
            out.stderr
        );
    }
}

#[test]
fn parse_args_keeps_help_and_version_successful() {
    match parse_args(&["--help".to_owned()]) {
        Err(error) => {
            assert_eq!(error.exit_code(), ExitCode::Success);
            assert_ne!(error.to_string(), "");
        }
        Ok(_) => panic!("--help should short-circuit parsing"),
    }

    match parse_args(&["--version".to_owned()]) {
        Err(CliError::Version(text)) => assert!(text.contains("evolve")),
        Ok(_) | Err(_) => panic!("--version should produce version text"),
    }

    match parse_args(&["version".to_owned(), "--json".to_owned()]) {
        Ok(cli) => {
            assert!(cli.json);
            assert!(matches!(cli.command, Command::Version));
        }
        Err(error) => panic!("version --json should parse: {error}"),
    }
}
