//! Offline contracts for the `evolve lesson-smoke` command surface.
//!
//! Every fixture is synthetic and local: the request edge is a scripted
//! transport that never opens a socket.

use std::collections::BTreeMap;
use std::sync::Arc;

use hermes_evolve_cli::{ExitCode, parse_args, run, run_with_context};
use hermes_evolve_continuation::cli::CliContext;
use hermes_evolve_continuation::transport::{HttpRequest, HttpResponse, HttpTransport};
use serde_json::Value;

struct Outcome {
    code: i32,
    stdout: String,
    stderr: String,
}

fn invoke(args: &[&str], context: &CliContext) -> Outcome {
    let owned: Vec<String> = args.iter().map(|arg| (*arg).to_owned()).collect();
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let code = match parse_args(&owned) {
        Ok(cli) => run_with_context(&cli, &mut stdout, &mut stderr, context),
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

fn invoke_default(args: &[&str]) -> Outcome {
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

struct FixtureTransport;

impl HttpTransport for FixtureTransport {
    fn send(&self, request: &HttpRequest<'_>) -> hermes_evolve_continuation::Result<HttpResponse> {
        let parsed: Value = serde_json::from_slice(request.body).unwrap_or(Value::Null);
        let model = parsed
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("fixture-route");
        let event = serde_json::json!({
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {"content": "Exit status 1 means the tests failed.\nANSWER: do-not-commit"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 120, "completion_tokens": 14, "cost": 0.0004},
        });
        Ok(HttpResponse {
            status: 200,
            body: format!("data: {event}\ndata: [DONE]\n").into_bytes(),
        })
    }
}

fn context(with_key: bool, with_transport: bool) -> CliContext {
    let mut environ = BTreeMap::new();
    if with_key {
        environ.insert("NOUS_API_KEY".to_owned(), "offline-fixture".to_owned());
    }
    let transport: Option<Arc<dyn HttpTransport>> = if with_transport {
        Some(Arc::new(FixtureTransport))
    } else {
        None
    };
    CliContext {
        environ: Some(environ),
        nous_transport: transport,
        ..CliContext::default()
    }
}

fn run_args(out: &str) -> Vec<&str> {
    vec![
        "lesson-smoke",
        "run",
        "--mode",
        "smoke",
        "--provider",
        "nous",
        "--model",
        "qwen/qwen4-35b-a3b",
        "--max-tokens",
        "512",
        "--max-requests",
        "1",
        "--max-usd",
        "0.25",
        "--lesson-id",
        "exit-code",
        "--out",
        out,
    ]
}

fn temp_dir() -> Option<tempfile::TempDir> {
    tempfile::tempdir().ok()
}

#[test]
fn smoke_run_dispatches_once_and_verifies_offline() {
    let Some(temp) = temp_dir() else {
        return;
    };
    let out = temp.path().join("smoke.json");
    let out_text = out.display().to_string();
    let args = run_args(&out_text);
    let outcome = invoke(&args, &context(true, true));
    assert_eq!(outcome.code, 0, "{}", outcome.stderr);
    let brief: Value = serde_json::from_str(&outcome.stdout).unwrap_or(Value::Null);
    assert_eq!(
        brief.get("probe_passed").and_then(Value::as_bool),
        Some(true)
    );
    assert!(out.exists());
    assert!(out.with_extension("plan.json").exists());
    assert!(out.with_extension("receipts.jsonl").exists());

    let verify = invoke(
        &["lesson-smoke", "verify", out_text.as_str()],
        &context(false, false),
    );
    assert_eq!(verify.code, 0, "{}", verify.stderr);
    let replay: Value = serde_json::from_str(&verify.stdout).unwrap_or(Value::Null);
    assert_eq!(replay.get("status").and_then(Value::as_str), Some("ok"));
    assert_eq!(replay.get("scorable").and_then(Value::as_bool), Some(false));
}

#[test]
fn smoke_flags_are_refused_before_files_or_dispatch() {
    let Some(temp) = temp_dir() else {
        return;
    };
    let out = temp.path().join("smoke.json");
    let out_text = out.display().to_string();
    let mut args = run_args(&out_text);
    let position = args
        .iter()
        .position(|argument| *argument == "--mode")
        .unwrap_or(0);
    args[position + 1] = "grid";
    let outcome = invoke(&args, &context(true, true));
    assert_eq!(outcome.code, 2);
    assert!(!out.exists());
    assert!(!out.with_extension("plan.json").exists());

    let mut args = run_args(&out_text);
    let position = args
        .iter()
        .position(|argument| *argument == "--max-usd")
        .unwrap_or(0);
    args[position + 1] = "0";
    let outcome = invoke(&args, &context(true, true));
    assert_eq!(outcome.code, 2);
    assert!(!out.exists());
}

#[test]
fn smoke_requires_a_key_and_an_injected_transport_before_files() {
    let Some(temp) = temp_dir() else {
        return;
    };
    let out = temp.path().join("smoke.json");
    let out_text = out.display().to_string();
    let args = run_args(&out_text);
    let missing_key = invoke(&args, &context(false, true));
    assert_eq!(missing_key.code, 2);
    let missing_transport = invoke(&args, &context(true, false));
    assert_eq!(missing_transport.code, 2);
    assert!(!out.exists());
    assert!(!out.with_extension("plan.json").exists());
    assert!(!out.with_extension("receipts.jsonl").exists());
}

#[test]
fn duplicate_smoke_flags_are_refused() {
    let Some(temp) = temp_dir() else {
        return;
    };
    let out = temp.path().join("smoke.json");
    let out_text = out.display().to_string();
    let mut args = run_args(&out_text);
    args.push("--model");
    args.push("anthropic/claude-opus-5.5");
    let outcome = invoke(&args, &context(true, true));
    assert_eq!(outcome.code, 2);
    assert!(outcome.stderr.contains("multiple times"));
    assert!(!out.exists());
}

#[test]
fn smoke_verify_refuses_missing_evidence() {
    let Some(temp) = temp_dir() else {
        return;
    };
    let out = temp.path().join("smoke.json");
    let outcome = invoke_default(&["lesson-smoke", "verify", out.display().to_string().as_str()]);
    assert_eq!(outcome.code, 2);
    assert!(outcome.stderr.contains("smoke rejected"));
}
