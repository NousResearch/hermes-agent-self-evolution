//! Offline contracts for the `evolve lesson-smoke` command surface.
//!
//! Every fixture is synthetic and local: the request edge is a scripted
//! transport that never opens a socket.

use std::collections::BTreeMap;
use std::sync::Arc;

use hermes_evolve_cli::{ExitCode, parse_args, run, run_with_context};
use hermes_evolve_continuation::cli::CliContext;
use hermes_evolve_continuation::transport::{
    HttpRequest, HttpResponse, HttpTransport, parse_http_response,
};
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
            framing: hermes_evolve_continuation::transport::HttpBodyFraming::Eof,
        })
    }
}

struct RawTransport {
    raw: Vec<u8>,
}

impl HttpTransport for RawTransport {
    fn send(&self, _request: &HttpRequest<'_>) -> hermes_evolve_continuation::Result<HttpResponse> {
        parse_http_response(&self.raw)
    }
}

fn raw_context(raw: Vec<u8>) -> CliContext {
    let mut environ = BTreeMap::new();
    environ.insert("NOUS_API_KEY".to_owned(), "offline-fixture".to_owned());
    CliContext {
        environ: Some(environ),
        nous_transport: Some(Arc::new(RawTransport { raw })),
        ..CliContext::default()
    }
}

fn sse_body() -> String {
    let model = hermes_evolve_continuation::nous::LESSON_SMOKE_MODELS[0];
    let event = serde_json::json!({
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {"content": "Exit status 1 means the tests failed.\nANSWER: do-not-commit"},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 120, "completion_tokens": 14, "cost": 0.0004},
    });
    format!("data: {event}\ndata: [DONE]\n")
}

fn chunked_response(body: &[u8], end: &[u8]) -> Vec<u8> {
    let mut raw = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
    raw.extend_from_slice(format!("{:x}\r\n", body.len()).as_bytes());
    raw.extend_from_slice(body);
    raw.extend_from_slice(b"\r\n");
    raw.extend_from_slice(end);
    raw
}

fn content_length_response(body: &[u8], declared: Option<usize>) -> Vec<u8> {
    let declared = declared.unwrap_or(body.len());
    let mut raw = format!("HTTP/1.1 200 OK\r\nContent-Length: {declared}\r\n\r\n").into_bytes();
    raw.extend_from_slice(body);
    raw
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

    let mut leading_json = vec!["--json"];
    leading_json.extend(args);
    let outcome = invoke(&leading_json, &context(true, true));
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

#[test]
fn complete_chunked_and_length_framing_are_accepted() {
    let Some(temp) = temp_dir() else {
        return;
    };
    let body = sse_body();
    let cases = [
        chunked_response(body.as_bytes(), b"0\r\n\r\n"),
        content_length_response(body.as_bytes(), None),
        content_length_response(body.as_bytes(), Some(body.len())),
        b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n"
            .iter()
            .copied()
            .chain(body.bytes())
            .collect(),
    ];
    for (index, raw) in cases.into_iter().enumerate() {
        let out = temp.path().join(format!("smoke-{index}.json"));
        let out_text = out.display().to_string();
        let args = run_args(&out_text);
        let outcome = invoke(&args, &raw_context(raw));
        assert_eq!(outcome.code, 0, "case {index}: {}", outcome.stderr);
        let row: Value = serde_json::from_str(&outcome.stdout).unwrap_or(Value::Null);
        assert_eq!(row.get("cost").and_then(Value::as_f64), Some(0.0004));
        assert!(out.exists());
    }
}

#[test]
fn content_length_whitespace_is_normalized_before_acceptance() {
    let Some(temp) = temp_dir() else {
        return;
    };
    let body = sse_body();
    let mut raw = format!(
        "HTTP/1.1 200 OK\r\nContent-Length: \t{} \t\r\n\r\n",
        body.len()
    )
    .into_bytes();
    raw.extend_from_slice(body.as_bytes());
    let out = temp.path().join("smoke-padded.json");
    let out_text = out.display().to_string();
    let outcome = invoke(&run_args(&out_text), &raw_context(raw));
    assert_eq!(outcome.code, 0, "{}", outcome.stderr);
}

#[test]
fn every_cut_after_done_is_billing_only() {
    let Some(temp) = temp_dir() else {
        return;
    };
    let body = sse_body();
    let raw = chunked_response(body.as_bytes(), b"0\r\n\r\n");
    let done = raw
        .windows(6)
        .position(|window| window == b"[DONE]")
        .unwrap_or(0);
    for cut in (done + 6)..raw.len() {
        let out = temp.path().join(format!("smoke-cut-{cut}.json"));
        let out_text = out.display().to_string();
        let outcome = invoke(&run_args(&out_text), &raw_context(raw[..cut].to_vec()));
        assert_eq!(outcome.code, 3, "cut {cut}: {}", outcome.stderr);
        // The charge survives the refusal: row and receipt keep the observed
        // cost while the reply itself is refused.
        let row: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap_or_default())
            .unwrap_or(Value::Null);
        assert_eq!(
            row.get("cost").and_then(Value::as_f64),
            Some(0.0004),
            "cut {cut}"
        );
        let receipt: Value = serde_json::from_str(
            &std::fs::read_to_string(out.with_extension("receipts.jsonl")).unwrap_or_default(),
        )
        .unwrap_or(Value::Null);
        assert_eq!(
            receipt.get("cost").and_then(Value::as_f64),
            Some(0.0004),
            "cut {cut}"
        );
        assert_eq!(
            receipt.get("stream_failed"),
            Some(&Value::Bool(true)),
            "cut {cut}"
        );
        let verify = invoke(
            &["lesson-smoke", "verify", out_text.as_str()],
            &context(false, false),
        );
        assert_eq!(verify.code, 4, "cut {cut}: {}", verify.stderr);
    }
    let out = temp.path().join("smoke-whole.json");
    let out_text = out.display().to_string();
    let outcome = invoke(&run_args(&out_text), &raw_context(raw));
    assert_eq!(outcome.code, 0, "{}", outcome.stderr);
}

#[test]
fn unusable_and_truncated_framing_are_billing_only() {
    let Some(temp) = temp_dir() else {
        return;
    };
    let body = sse_body();
    // A declared length that overstates the body refuses the reply while the
    // observed charge survives in the row and the receipt.
    let overstated = content_length_response(body.as_bytes(), Some(body.len() + 100));
    let out = temp.path().join("smoke-overstated.json");
    let out_text = out.display().to_string();
    let outcome = invoke(&run_args(&out_text), &raw_context(overstated));
    assert_eq!(outcome.code, 3, "{}", outcome.stderr);
    let row: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap_or_default())
        .unwrap_or(Value::Null);
    assert_eq!(row.get("cost").and_then(Value::as_f64), Some(0.0004));
    assert!(
        row.get("reason")
            .and_then(Value::as_str)
            .is_some_and(|reason| reason.contains("cut short"))
    );
    let receipt: Value = serde_json::from_str(
        &std::fs::read_to_string(out.with_extension("receipts.jsonl")).unwrap_or_default(),
    )
    .unwrap_or(Value::Null);
    assert_eq!(receipt.get("cost").and_then(Value::as_f64), Some(0.0004));

    let mut raw_with_both = chunked_response(body.as_bytes(), b"0\r\n\r\n");
    let insert_at = raw_with_both
        .windows(2)
        .position(|window| window == b"\r\n\r\n")
        .unwrap_or(0);
    raw_with_both.splice(
        insert_at..insert_at,
        b"Content-Length: 9\r\n".iter().copied(),
    );
    let cases = [
        raw_with_both,
        content_length_response(body.as_bytes(), None)
            .into_iter()
            .take(50)
            .collect::<Vec<u8>>(),
    ];
    for (index, raw) in cases.into_iter().enumerate() {
        let out = temp.path().join(format!("smoke-bad-{index}.json"));
        let out_text = out.display().to_string();
        let outcome = invoke(&run_args(&out_text), &raw_context(raw));
        assert_eq!(outcome.code, 3, "case {index}: {}", outcome.stderr);
    }
}

#[test]
fn oversized_tail_after_done_is_refused_but_charge_survives() {
    let Some(temp) = temp_dir() else {
        return;
    };
    let mut body = sse_body();
    body.push_str(&"x".repeat(70_000));
    let raw = content_length_response(body.as_bytes(), None);
    let out = temp.path().join("smoke-tail.json");
    let out_text = out.display().to_string();
    let outcome = invoke(&run_args(&out_text), &raw_context(raw));
    assert_eq!(outcome.code, 3, "{}", outcome.stderr);
    let row: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap_or_default())
        .unwrap_or(Value::Null);
    assert_eq!(row.get("cost").and_then(Value::as_f64), Some(0.0004));
    assert!(
        row.get("reason")
            .and_then(Value::as_str)
            .is_some_and(|reason| reason.contains("kept going"))
    );
}
