//! CLI parsing, offline execution, live reports, and error codes.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::type_complexity)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use hermes_evolve_targets::cli::{
    CliParser, DESCRIPTION, LiveBackend, Mode, PROGRAM, build_parser, run, run_with_live_backend,
    run_with_writer,
};
use hermes_evolve_targets::error::TargetsError;
use hermes_evolve_targets::gate::{IMPROVED, INVALID, NO_IMPROVEMENT};
use hermes_evolve_targets::policy::{LlmRequest, LlmResponse, Lm};
use serde_json::{Value, json};
use tempfile::tempdir;

fn example_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../evolution/targets/examples/search_files_tool.json")
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

fn run_writer(items: &[&str]) -> (i32, String) {
    let argv = strings(items);
    let mut output: Vec<u8> = Vec::new();
    let code = run_with_writer(&argv, &mut output);
    (code, String::from_utf8(output).unwrap())
}

fn assert_invalid(items: &[&str], needle: &str) {
    let (code, stdout) = run_writer(items);
    assert_eq!(code, INVALID, "stdout: {stdout}");
    let document: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(document["decision"], "invalid", "{document}");
    assert!(
        document["error"].as_str().unwrap().contains(needle),
        "expected {needle:?} in {document}"
    );
}

struct FnLm {
    model: String,
    responder: Box<dyn Fn(&LlmRequest) -> Result<LlmResponse, TargetsError>>,
}

impl Lm for FnLm {
    fn model(&self) -> &str {
        &self.model
    }

    fn complete(&self, request: &LlmRequest) -> Result<LlmResponse, TargetsError> {
        (self.responder)(request)
    }
}

fn strip_first_prefix(model: &str) -> String {
    model.strip_prefix("openai/").unwrap_or(model).to_owned()
}

struct MockBackend;

impl LiveBackend for MockBackend {
    fn base_task_lm(&self, model: &str, _direct: bool) -> Result<Box<dyn Lm>, TargetsError> {
        let served = strip_first_prefix(model);
        Ok(Box::new(FnLm {
            model: model.to_owned(),
            responder: Box::new(move |_request| {
                let mut provider = BTreeMap::new();
                provider.insert("model".to_owned(), Value::String(served.clone()));
                Ok(LlmResponse {
                    text: Some("search_files".to_owned()),
                    finish_reason: "stop".to_owned(),
                    provider_data: Some(provider),
                })
            }),
        }))
    }

    fn base_reflection_lm(&self, model: &str) -> Result<Box<dyn Lm>, TargetsError> {
        let served = strip_first_prefix(model);
        Ok(Box::new(FnLm {
            model: model.to_owned(),
            responder: Box::new(move |_request| {
                let mut provider = BTreeMap::new();
                provider.insert("model".to_owned(), Value::String(served.clone()));
                Ok(LlmResponse {
                    text: Some(
                        "<text>Search files. Ripgrep-backed search, use instead of `rg` here.</text>"
                            .to_owned(),
                    ),
                    finish_reason: "stop".to_owned(),
                    provider_data: Some(provider),
                })
            }),
        }))
    }
}

fn run_live(items: &[&str]) -> (i32, String) {
    let argv = strings(items);
    let mut output: Vec<u8> = Vec::new();
    let code = run_with_live_backend(&argv, &MockBackend, &mut output);
    (code, String::from_utf8(output).unwrap())
}

#[test]
fn parser_handles_defaults_inline_values_and_errors() {
    assert_eq!(PROGRAM, "evolution.targets.cli");
    assert!(DESCRIPTION.contains("evolve one tool description"));
    let parser = build_parser();
    assert_eq!(parser.usage(), CliParser.usage());
    assert!(parser.usage().starts_with("usage: evolution.targets.cli"));
    let help = parser.help();
    assert!(help.contains(DESCRIPTION));
    assert!(help.contains("--max-metric-calls"));
    assert!(help.contains("--reflection-max-tokens"));

    let defaults = parser.parse_args(&strings(&["suite.json"])).unwrap();
    assert_eq!(defaults.suite, PathBuf::from("suite.json"));
    assert_eq!(defaults.mode, Mode::Offline);
    assert_eq!(defaults.max_metric_calls, 200);
    assert_eq!(defaults.seed, None);
    assert!(defaults.alpha > 0.049 && defaults.alpha < 0.051);
    assert_eq!(defaults.out, None);
    assert!(!defaults.direct);
    assert_eq!(Mode::Offline.as_str(), "offline");
    assert_eq!(Mode::Live.as_str(), "live");

    let parsed = parser
        .parse_args(&strings(&[
            "suite.json",
            "--mode=live",
            "--from-source",
            "a.py:SYM",
            "--max-metric-calls",
            "99",
            "--seed",
            "7",
            "--alpha",
            "0.1",
            "--out",
            "out",
            "--task-model",
            "t",
            "--direct",
            "--direct-max-tokens",
            "12",
            "--served-task-model",
            "ts",
            "--served-reflection-model",
            "rs",
            "--reflection-model",
            "r",
            "--reflection-max-tokens",
            "55",
            "--api-key-file",
            "shared-key",
            "--reflection-api-key-file",
            "reflection-key",
        ]))
        .unwrap();
    assert_eq!(parsed.suite, PathBuf::from("suite.json"));
    assert_eq!(parsed.mode, Mode::Live);
    assert_eq!(parsed.from_source.as_deref(), Some("a.py:SYM"));
    assert_eq!(parsed.max_metric_calls, 99);
    assert_eq!(parsed.seed, Some(7));
    assert!((parsed.alpha - 0.1).abs() < 1e-12);
    assert_eq!(parsed.out, Some(PathBuf::from("out")));
    assert_eq!(parsed.task_model.as_deref(), Some("t"));
    assert!(parsed.direct);
    assert_eq!(parsed.direct_max_tokens, Some(12));
    assert_eq!(parsed.served_task_model.as_deref(), Some("ts"));
    assert_eq!(parsed.served_reflection_model.as_deref(), Some("rs"));
    assert_eq!(parsed.reflection_model.as_deref(), Some("r"));
    assert_eq!(parsed.reflection_max_tokens, Some(55));
    assert_eq!(parsed.api_key_file, Some(PathBuf::from("shared-key")));
    assert_eq!(
        parsed.reflection_api_key_file,
        Some(PathBuf::from("reflection-key"))
    );

    let positional = parser
        .parse_args(&strings(&["--", "--weird.json"]))
        .unwrap();
    assert_eq!(positional.suite, PathBuf::from("--weird.json"));

    let empty: Vec<String> = Vec::new();
    assert!(
        parser
            .parse_args(&empty)
            .unwrap_err()
            .contains("required: suite")
    );
    for (arguments, needle) in [
        (
            vec!["--bogus".to_owned()],
            "unrecognized arguments: --bogus",
        ),
        (
            vec!["--mode".to_owned(), "weird".to_owned(), "s.json".to_owned()],
            "invalid choice",
        ),
        (
            vec!["--seed".to_owned(), "nope".to_owned(), "s.json".to_owned()],
            "invalid int value",
        ),
        (
            vec!["--alpha".to_owned(), "nope".to_owned(), "s.json".to_owned()],
            "invalid float value",
        ),
        (
            vec!["s.json".to_owned(), "--out".to_owned()],
            "expected one argument",
        ),
        (
            vec!["s.json".to_owned(), "--direct=1".to_owned()],
            "ignored explicit argument",
        ),
        (
            vec!["a.json".to_owned(), "b.json".to_owned()],
            "unrecognized arguments: b.json",
        ),
        (
            vec!["-x".to_owned(), "s.json".to_owned()],
            "unrecognized arguments: -x",
        ),
        (
            strings(&[
                "s.json",
                "--api-key-env",
                "LOCAL_TEST_KEY",
                "--api-key-file",
                "key",
            ]),
            "--api-key-env and --api-key-file conflict",
        ),
        (
            strings(&[
                "s.json",
                "--reflection-api-key-env",
                "LOCAL_TEST_KEY",
                "--reflection-api-key-file",
                "key",
            ]),
            "--reflection-api-key-env and --reflection-api-key-file conflict",
        ),
    ] {
        let error = parser.parse_args(&arguments).unwrap_err();
        assert!(error.contains(needle), "expected {needle:?} in {error}");
    }
}

#[test]
fn help_and_run_entry_wrappers() {
    let mut output: Vec<u8> = Vec::new();
    let code = run_with_writer(&strings(&["--help"]), &mut output);
    assert_eq!(code, 0);
    let text = String::from_utf8(output).unwrap();
    assert!(text.contains(DESCRIPTION));
    assert!(text.contains("--out OUT"));
    assert_eq!(run(&strings(&["--help"])), 0);
    let mut output: Vec<u8> = Vec::new();
    assert_eq!(
        run_with_writer(&strings(&["--bogus"]), &mut output),
        INVALID
    );
    assert_eq!(output, [] as [u8; 0]);
}

#[test]
fn offline_cli_example_seed_zero_and_one_exit_codes() {
    let directory = tempdir().unwrap();
    let out = directory.path().join("seed0");
    let suite = example_path().to_string_lossy().into_owned();
    let (code, stdout) = run_writer(&[
        suite.as_str(),
        "--seed",
        "0",
        "--out",
        out.to_str().unwrap(),
    ]);
    assert_eq!(code, IMPROVED, "stdout: {stdout}");
    let document: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(document["decision"], "improved");
    assert_eq!(document["target"], "search_files");
    assert_eq!(document["kind"], "tool_description");
    assert_eq!(document["mode"], "offline");
    assert_eq!(document["policy"], "lexical");
    assert_eq!(document["exit_code"], 0);
    assert_eq!(document["search"]["metric_limit"], 200);
    assert!(document["search"]["metric_calls"].as_u64().unwrap() <= 200);
    assert!(document.get("requested_models").is_none());
    let report_text = fs::read_to_string(out.join("report.json")).unwrap();
    assert_eq!(report_text, stdout);
    let report: Value = serde_json::from_str(&report_text).unwrap();
    assert_eq!(report["decision"], "improved");
    let evolved = report["evolved_text"].as_str().unwrap();
    let candidate = fs::read_to_string(out.join("candidate.txt")).unwrap();
    assert_eq!(candidate, format!("{evolved}\n"));
    assert!(out.join("gepa").join("gepa.log").exists());

    let negative_out = directory.path().join("seed1");
    let (code, stdout) = run_writer(&[
        suite.as_str(),
        "--seed",
        "1",
        "--out",
        negative_out.to_str().unwrap(),
    ]);
    assert_eq!(code, NO_IMPROVEMENT, "stdout: {stdout}");
    let negative: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(negative["decision"], "no_improvement");
    assert_eq!(negative["exit_code"], 1);
    assert!(negative_out.join("report.json").exists());
    assert!(!negative_out.join("candidate.txt").exists());
}

#[test]
fn cli_requires_room_for_one_search_iteration() {
    let directory = tempdir().unwrap();
    let out = directory.path().join("run");
    let suite = example_path().to_string_lossy().into_owned();
    let out_text = out.to_string_lossy().into_owned();
    let (code, stdout) = run_writer(&[
        suite.as_str(),
        "--out",
        out_text.as_str(),
        "--max-metric-calls",
        "43",
    ]);
    assert_eq!(code, INVALID, "stdout: {stdout}");
    let refusal: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(refusal["decision"], "invalid");
    assert!(
        refusal["error"]
            .as_str()
            .unwrap()
            .contains("--max-metric-calls 44")
    );
    assert!(!out.exists());
    let (code, stdout) = run_writer(&[
        suite.as_str(),
        "--out",
        out_text.as_str(),
        "--max-metric-calls",
        "44",
    ]);
    assert_ne!(code, INVALID, "stdout: {stdout}");
    let report: Value =
        serde_json::from_str(&fs::read_to_string(out.join("report.json")).unwrap()).unwrap();
    assert_eq!(report["search"]["metric_limit"], 44);
}

#[test]
fn offline_cli_from_source_and_invalid_contracts() {
    let directory = tempdir().unwrap();
    let source_path = directory.path().join("tool.py");
    fs::write(
        &source_path,
        "S_SCHEMA = {\"description\": \"Ripgrep search, use instead of `rg` in terminal.\"}\n",
    )
    .unwrap();
    let suite = example_path().to_string_lossy().into_owned();
    let from_source = format!("{}:S_SCHEMA", source_path.display());
    let (code, stdout) = run_writer(&[
        suite.as_str(),
        "--from-source",
        from_source.as_str(),
        "--max-metric-calls",
        "60",
    ]);
    assert!(
        code == IMPROVED || code == NO_IMPROVEMENT,
        "code={code} stdout={stdout}"
    );
    let document: Value = serde_json::from_str(&stdout).unwrap();
    assert!(
        document["evolved_text"]
            .as_str()
            .unwrap()
            .starts_with("Ripgrep search, use instead of `rg` in terminal.")
    );

    let raw: Value = serde_json::from_str(&fs::read_to_string(example_path()).unwrap()).unwrap();
    let mut broken = raw;
    broken["alternatives"] = json!({});
    let broken_path = directory.path().join("broken.json");
    fs::write(&broken_path, serde_json::to_string(&broken).unwrap()).unwrap();
    let broken_str = broken_path.to_string_lossy().into_owned();
    assert_invalid(&[broken_str.as_str()], "alternative");
    assert_invalid(
        &[broken_str.as_str(), "--max-metric-calls", "0"],
        "invalid alpha or budget",
    );
}

#[test]
fn offline_cli_rejects_invalid_options_and_stale_out() {
    let suite = example_path().to_string_lossy().into_owned();
    for alpha in ["0", "1", "nan", "inf"] {
        assert_invalid(
            &[suite.as_str(), "--alpha", alpha],
            "invalid alpha or budget",
        );
    }
    assert_invalid(
        &[suite.as_str(), "--max-metric-calls", "0"],
        "invalid alpha or budget",
    );
    assert_invalid(
        &[suite.as_str(), "--direct"],
        "--direct requires --mode live",
    );
    assert_invalid(
        &[suite.as_str(), "--direct-max-tokens", "1024"],
        "--direct-max-tokens requires --direct and a positive count",
    );
    assert_invalid(
        &[
            suite.as_str(),
            "--mode",
            "live",
            "--direct",
            "--direct-max-tokens",
            "0",
        ],
        "--direct-max-tokens requires --direct and a positive count",
    );
    assert_invalid(
        &[suite.as_str(), "--reflection-max-tokens", "8192"],
        "--reflection-max-tokens requires live mode and a positive count",
    );
    assert_invalid(
        &[suite.as_str(), "--reflection-max-tokens", "0"],
        "--reflection-max-tokens requires live mode and a positive count",
    );
    assert_invalid(
        &[suite.as_str(), "--served-task-model", "model"],
        "model pins require live mode and a model ID",
    );
    assert_invalid(
        &[
            suite.as_str(),
            "--mode",
            "live",
            "--task-model",
            "t",
            "--reflection-model",
            "r",
            "--served-task-model",
            "",
        ],
        "model pins require live mode and a model ID",
    );

    let directory = tempdir().unwrap();
    let out = directory.path().to_string_lossy().into_owned();
    let (code, stdout) = run_writer(&[suite.as_str(), "--out", out.as_str()]);
    assert_eq!(code, INVALID, "stdout: {stdout}");
    let document: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(document["decision"], "incomplete");
    assert!(document["error"].as_str().unwrap().contains("File exists"));
}

#[test]
fn live_cli_requires_models_and_backend() {
    let suite = example_path().to_string_lossy().into_owned();
    assert_invalid(
        &[suite.as_str(), "--mode", "live"],
        "live mode needs --task-model and --reflection-model",
    );
    let (code, stdout) = run_writer(&[
        suite.as_str(),
        "--mode",
        "live",
        "--task-model",
        "t",
        "--reflection-model",
        "r",
    ]);
    assert_eq!(code, INVALID);
    let document: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(document["decision"], "incomplete");
    assert!(
        document["error"]
            .as_str()
            .unwrap()
            .contains("live mode requires an LM backend")
    );
}

#[test]
fn live_cli_with_backend_reports_verified_models() {
    let directory = tempdir().unwrap();
    let suite = example_path().to_string_lossy().into_owned();
    let out = directory.path().join("live");
    let (code, stdout) = run_live(&[
        suite.as_str(),
        "--mode",
        "live",
        "--task-model",
        "openai/task-model",
        "--reflection-model",
        "openai/reflection-model",
        "--reflection-max-tokens",
        "512",
        "--max-metric-calls",
        "120",
        "--out",
        out.to_str().unwrap(),
    ]);
    assert!(
        code == IMPROVED || code == NO_IMPROVEMENT,
        "code={code} stdout={stdout}"
    );
    let document: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(document["mode"], "live");
    assert_eq!(document["policy"], "dspy");
    assert_eq!(document["reflection_max_tokens"], 512);
    assert_eq!(document["requested_models"]["task"], "openai/task-model");
    assert_eq!(
        document["requested_models"]["reflection"],
        "openai/reflection-model"
    );
    assert_eq!(document["verified_task_model"], "task-model");
    assert_eq!(document["verified_reflection_model"], "reflection-model");
    assert!(document.get("direct_max_tokens").is_none());
    assert!(out.join("report.json").exists());

    let direct_out = directory.path().join("direct");
    let (code, stdout) = run_live(&[
        suite.as_str(),
        "--mode",
        "live",
        "--direct",
        "--direct-max-tokens",
        "17",
        "--task-model",
        "openai/task-model",
        "--reflection-model",
        "openai/reflection-model",
        "--max-metric-calls",
        "120",
        "--out",
        direct_out.to_str().unwrap(),
    ]);
    assert!(
        code == IMPROVED || code == NO_IMPROVEMENT,
        "code={code} stdout={stdout}"
    );
    let document: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(document["policy"], "direct");
    assert_eq!(document["direct_max_tokens"], 17);
    assert_eq!(document["verified_task_model"], "task-model");
    assert_eq!(document["verified_reflection_model"], "reflection-model");
}

#[test]
fn live_cli_model_pin_mismatch_is_incomplete_and_writes_no_report() {
    let directory = tempdir().unwrap();
    let suite = example_path().to_string_lossy().into_owned();
    let out = directory.path().join("bad-task");
    let (code, stdout) = run_live(&[
        suite.as_str(),
        "--mode",
        "live",
        "--direct",
        "--served-task-model",
        "wrong-model",
        "--task-model",
        "openai/task-model",
        "--reflection-model",
        "openai/reflection-model",
        "--max-metric-calls",
        "120",
        "--out",
        out.to_str().unwrap(),
    ]);
    assert_eq!(code, INVALID, "stdout: {stdout}");
    let document: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(document["decision"], "incomplete");
    assert!(
        document["error"]
            .as_str()
            .unwrap()
            .contains("task model ID")
    );
    assert!(!out.join("report.json").exists());

    let bad_reflection_out = directory.path().join("bad-reflection");
    let (code, stdout) = run_live(&[
        suite.as_str(),
        "--mode",
        "live",
        "--served-reflection-model",
        "wrong-model",
        "--task-model",
        "openai/task-model",
        "--reflection-model",
        "openai/reflection-model",
        "--max-metric-calls",
        "120",
        "--out",
        bad_reflection_out.to_str().unwrap(),
    ]);
    assert_eq!(code, INVALID, "stdout: {stdout}");
    let document: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(document["decision"], "incomplete");
    assert!(
        document["error"]
            .as_str()
            .unwrap()
            .contains("reflection model ID")
    );
    assert!(!bad_reflection_out.join("report.json").exists());
}

#[test]
fn cli_rejects_empty_out_and_python_whitespace_pins() {
    let suite = example_path().to_string_lossy().into_owned();
    for out in ["", "   ", "\u{001c}\u{001f}"] {
        assert_invalid(
            &[suite.as_str(), "--out", out],
            "--out requires a non-empty path",
        );
    }
    assert_invalid(
        &[
            suite.as_str(),
            "--mode",
            "live",
            "--task-model",
            "t",
            "--reflection-model",
            "r",
            "--served-task-model",
            "\u{001c}\u{001f}",
        ],
        "model pins require live mode and a model ID",
    );
    assert_invalid(
        &[
            suite.as_str(),
            "--mode",
            "live",
            "--task-model",
            "t",
            "--reflection-model",
            "r",
            "--served-reflection-model",
            "   ",
        ],
        "model pins require live mode and a model ID",
    );
}

#[test]
fn invalid_variant_roster_fails_before_creating_output() {
    let directory = tempdir().unwrap();
    let mut document: Value =
        serde_json::from_str(&fs::read_to_string(example_path()).unwrap()).unwrap();
    document["required_variants"] = Value::Null;
    let suite = directory.path().join("suite.json");
    fs::write(&suite, serde_json::to_vec(&document).unwrap()).unwrap();
    let out = directory.path().join("out");
    let argv = strings(&[
        suite.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--max-metric-calls",
        "200",
    ]);
    let mut output = Vec::new();
    let code = run_with_writer(&argv, &mut output);
    assert_eq!(code, INVALID);
    let printed: Value = serde_json::from_slice(&output).unwrap();
    assert_eq!(printed["decision"], "invalid");
    assert!(
        printed["error"]
            .as_str()
            .unwrap()
            .contains("required_variants")
    );
    assert!(!out.exists());
}

#[test]
fn unsaved_result_is_incomplete_and_publishes_no_partial_files() {
    let directory = tempdir().unwrap();
    let out = directory.path().join("out");
    fs::create_dir_all(out.join("report.json")).unwrap();
    let argv = strings(&[
        example_path().to_str().unwrap(),
        "--seed",
        "0",
        "--out",
        out.to_str().unwrap(),
    ]);
    let mut output = Vec::new();
    let code = run_with_writer(&argv, &mut output);
    assert_eq!(code, INVALID);
    let printed: Value = serde_json::from_slice(&output).unwrap();
    assert_eq!(printed["decision"], "incomplete");
    assert!(!out.join("candidate.txt").exists());
    assert!(out.join("report.json").is_dir());
}

#[test]
fn cli_validates_options_before_touching_the_suite() {
    // An invalid flag combination is reported even when the suite path does
    // not exist, proving option validation runs before any suite loading or
    // split preparation.
    let missing = "/nonexistent/routing-suite.json";
    assert_invalid(&[missing, "--direct"], "--direct requires --mode live");
    assert_invalid(
        &[missing, "--out", "   "],
        "--out requires a non-empty path",
    );
}

#[test]
fn cli_rejects_nonpositive_live_numeric_flags() {
    let suite = example_path().to_string_lossy().into_owned();
    for (flag, value) in [
        ("--request-timeout", "0"),
        ("--request-timeout", "nan"),
        ("--request-timeout", "-5"),
        ("--max-wall-seconds", "-1"),
        ("--max-wall-seconds", "inf"),
    ] {
        assert_invalid(
            &[suite.as_str(), flag, value],
            "requires a positive number of seconds",
        );
    }
}

#[cfg(unix)]
#[test]
fn cli_symlinked_suite_exits_invalid_without_wrong_exit_code() {
    // Pins the targets-crate half of the exit-code contract: the internal
    // entry point maps the suite symlink refusal (a TargetsError::Contract
    // "refusing symlink" error serialized into the "invalid" report) to
    // INVALID (2), and the outer evolve CLI maps that integer to its
    // invalid/usage code. The wrapper's own validate_target_paths pre-check
    // still reports the same refusal with exit code 1 through a plain
    // message error; flipping that mapping and the wrapper contract tests
    // that pin 1 belongs to the CLI lane that owns the wrapper.
    let directory = tempdir().unwrap();
    let real = directory.path().join("real-suite.json");
    fs::copy(example_path(), &real).unwrap();
    let linked = directory.path().join("linked-suite.json");
    std::os::unix::fs::symlink(&real, &linked).unwrap();
    let (code, stdout) = run_writer(&[linked.to_str().unwrap()]);
    assert_eq!(code, INVALID, "stdout: {stdout}");
    let document: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(document["decision"], "invalid", "{document}");
    assert!(
        document["error"]
            .as_str()
            .unwrap()
            .contains("refusing symlink"),
        "{document}"
    );
}
