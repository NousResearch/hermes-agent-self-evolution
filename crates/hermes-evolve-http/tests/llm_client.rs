//! Integration tests for `HttpLlmClient` against a loopback HTTP server.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::fmt::Write as _;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;
use std::time::Duration;

use hermes_evolve_http::HttpLlmClient;
use hermes_evolve_lm::LmError;
use hermes_evolve_lm::client::{ChatMessage, LlmClient, LlmRequest};
use hermes_evolve_lm::roles::{Endpoint, Role, RoleBinding, SecretKey};
use serde_json::Value;

const SUCCESS_BODY: &str = r#"{
    "model": "served/completion",
    "choices": [{
        "message": {"role": "assistant", "content": "completed text"},
        "finish_reason": "stop"
    }],
    "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
}"#;
const REQUEST_LIMIT_BYTES: usize = 4 * 1024 * 1024;

/// A 200 status whose header promises more body bytes than are ever written:
/// the connection delivers a short prefix and then closes.
const TRUNCATED_200_RESPONSE: &[u8] = b"HTTP/1.1 200 OK\r\n\
    Content-Type: application/json\r\n\
    Content-Length: 1000\r\n\
    Connection: close\r\n\
    \r\n\
    {\"partial\":";

struct TestServer {
    base_url: String,
    requests: Receiver<String>,
    thread: JoinHandle<()>,
}

impl TestServer {
    fn start(replies: Vec<Reply>) -> Self {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback listener");
        let address = listener.local_addr().expect("read loopback address");
        let (sender, requests) = channel();
        let thread = std::thread::spawn(move || serve(&listener, &sender, replies));
        Self {
            base_url: format!("http://{address}/v1"),
            requests,
            thread,
        }
    }

    fn finish(self) -> Vec<String> {
        self.thread.join().expect("join loopback server");
        self.requests.try_iter().collect()
    }
}

struct Reply {
    status: u16,
    body: Vec<u8>,
    headers: Vec<(String, String)>,
    delay: Duration,
}

impl Reply {
    fn new(status: u16, body: impl Into<Vec<u8>>) -> Self {
        Self {
            status,
            body: body.into(),
            headers: Vec::new(),
            delay: Duration::ZERO,
        }
    }

    fn success() -> Self {
        Self::new(200, SUCCESS_BODY.as_bytes().to_vec())
    }

    fn with_header(mut self, name: &str, value: String) -> Self {
        self.headers.push((name.to_owned(), value));
        self
    }

    fn with_delay(mut self, delay: Duration) -> Self {
        self.delay = delay;
        self
    }

    fn write(self, stream: &mut TcpStream) {
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        let mut head = format!(
            "HTTP/1.1 {} test\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
            self.status,
            self.body.len()
        );
        for (name, value) in self.headers {
            let _ = write!(head, "{name}: {value}\r\n");
        }
        head.push_str("\r\n");
        let _ = stream.write_all(head.as_bytes());
        let _ = stream.write_all(&self.body);
        let _ = stream.flush();
    }
}

fn serve(listener: &TcpListener, sender: &Sender<String>, replies: Vec<Reply>) {
    for reply in replies {
        let (mut stream, _) = listener.accept().expect("accept loopback request");
        let request = read_request(&mut stream);
        sender.send(request).expect("record loopback request");
        reply.write(&mut stream);
    }
}

/// Answers every connection with the truncated 200 response and records the
/// request it carried. Unlike `serve`, the accept loop is not bounded by the
/// number of prepared replies, so every replayed attempt is recorded; the loop
/// ends when the control connection arrives and reads back an empty request.
fn serve_truncated_responses(listener: &TcpListener, sender: &Sender<String>) {
    loop {
        let (mut stream, _) = listener.accept().expect("accept loopback request");
        let request = read_request(&mut stream);
        if request.is_empty() {
            return;
        }
        sender.send(request).expect("record loopback request");
        let _ = stream.write_all(TRUNCATED_200_RESPONSE);
        let _ = stream.flush();
    }
}

fn read_request(stream: &mut TcpStream) -> String {
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .expect("set server read timeout");
    let mut bytes = Vec::new();
    let mut buffer = [0_u8; 4096];
    let mut expected_length = None;
    loop {
        let count = stream.read(&mut buffer).expect("read loopback request");
        if count == 0 {
            break;
        }
        bytes.extend_from_slice(&buffer[..count]);
        if expected_length.is_none()
            && let Some(body_start) = header_end(&bytes)
        {
            let head = String::from_utf8_lossy(&bytes[..body_start]);
            expected_length = Some(body_start.saturating_add(content_length(&head)));
        }
        if expected_length.is_some_and(|length| bytes.len() >= length) {
            break;
        }
    }
    String::from_utf8(bytes).expect("request is UTF-8")
}

fn header_end(bytes: &[u8]) -> Option<usize> {
    bytes
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|position| position.saturating_add(4))
}

fn content_length(head: &str) -> usize {
    head.split("\r\n")
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length").then(|| {
                value
                    .trim()
                    .parse::<usize>()
                    .expect("numeric content length")
            })
        })
        .expect("request content length")
}

fn binding(base_url: &str, key_env: Option<&str>, api_key: Option<SecretKey>) -> RoleBinding {
    RoleBinding {
        role: Role::Task,
        model: "test/completion".to_owned(),
        timeout_seconds: 2.0,
        num_retries: 0,
        cache: false,
        trial_id: None,
        expected_served_model: None,
        temperature: None,
        max_tokens: None,
        endpoint: Some(Endpoint::new(base_url, key_env, false).expect("validated endpoint")),
        api_key,
        model_type: Some("chat".to_owned()),
    }
}

fn request() -> LlmRequest {
    LlmRequest::new("test/completion", vec![ChatMessage::user("bounded input")])
}

fn request_header<'a>(request: &'a str, expected_name: &str) -> Option<&'a str> {
    request.split("\r\n").find_map(|line| {
        let (name, value) = line.split_once(':')?;
        name.eq_ignore_ascii_case(expected_name)
            .then_some(value.trim())
    })
}

fn request_json(request: &str) -> Value {
    let (_, body) = request.split_once("\r\n\r\n").expect("request body");
    serde_json::from_str(body).expect("JSON request body")
}

#[test]
fn http_client_maps_success_response() {
    let server = TestServer::start(vec![Reply::success()]);
    let mut binding = binding(&server.base_url, None, None);
    binding.num_retries = 0;
    let client = HttpLlmClient::from_binding(&binding).expect("HTTP client");
    let request = request()
        .with_max_tokens(64)
        .with_temperature(0.25)
        .with_reasoning_effort("medium")
        .with_stream(true);

    let response = client.complete(&request).expect("completion response");

    assert_eq!(response.text, "completed text");
    assert_eq!(response.model.as_deref(), Some("served/completion"));
    assert_eq!(
        response.provider_model.as_deref(),
        Some("served/completion")
    );
    assert_eq!(response.finish_reason.as_deref(), Some("stop"));
    assert_eq!(response.provider_finish_reason.as_deref(), Some("stop"));
    assert_eq!(response.usage.prompt_tokens, 11);
    assert_eq!(response.usage.completion_tokens, 7);
    assert_eq!(response.usage.total_tokens, 18);
    assert!(response.usage.prompt_reported);
    assert!(response.usage.completion_reported);

    let requests = server.finish();
    assert_eq!(requests.len(), 1);
    let raw = &requests[0];
    assert!(raw.starts_with("POST /v1/chat/completions HTTP/1.1\r\n"));
    let json = request_json(raw);
    assert_eq!(json["model"], "test/completion");
    assert_eq!(json["messages"][0]["role"], "user");
    assert_eq!(json["messages"][0]["content"], "bounded input");
    assert_eq!(json["stream"], false);
    assert_eq!(json["max_tokens"], 64);
    assert_eq!(json["temperature"], 0.25);
    assert_eq!(json["reasoning_effort"], "medium");
    assert!(json.get("api_base").is_none());
    assert!(json.get("rollout_id").is_none());
}

#[test]
fn http_client_sends_bearer_from_binding() {
    let server = TestServer::start(vec![Reply::success()]);
    let binding = binding(
        &server.base_url,
        Some("TEST_COMPLETION_KEY"),
        Some(SecretKey::new("test-secret-key")),
    );
    let client = HttpLlmClient::from_binding(&binding).expect("HTTP client");

    client.complete(&request()).expect("completion response");

    let requests = server.finish();
    assert_eq!(
        request_header(&requests[0], "Authorization"),
        Some("Bearer test-secret-key")
    );
}

#[test]
fn http_client_sends_placeholder_when_no_key_variable() {
    let server = TestServer::start(vec![Reply::success()]);
    let binding = binding(&server.base_url, None, None);
    let client = HttpLlmClient::from_binding(&binding).expect("HTTP client");

    client.complete(&request()).expect("completion response");

    let requests = server.finish();
    assert_eq!(
        request_header(&requests[0], "Authorization"),
        Some("Bearer sk-local-no-key")
    );
}

#[test]
fn http_client_never_exposes_key_in_errors_or_debug() {
    let secret = "test-sensitive-key";
    let server = TestServer::start(vec![Reply::new(401, format!(r#"{{"error":"{secret}"}}"#))]);
    let binding = binding(
        &server.base_url,
        Some("TEST_COMPLETION_KEY"),
        Some(SecretKey::new(secret)),
    );
    let client = HttpLlmClient::from_binding(&binding).expect("HTTP client");

    let debug = format!("{client:?}");
    let error = client.complete(&request()).expect_err("401 response");

    assert!(debug.contains("<redacted>"));
    assert!(!debug.contains(secret));
    assert!(!debug.contains("http://"));
    assert!(!debug.contains("/v1"));
    assert!(matches!(
        &error,
        LmError::HttpStatus {
            provider,
            status: 401
        } if provider == "127.0.0.1"
    ));
    let message = error.to_string();
    assert!(!message.contains(secret));
    assert!(!message.contains("http://"));
    assert!(!message.contains("/v1"));
    server.finish();
}

#[test]
fn http_client_retries_on_503_then_succeeds() {
    let server = TestServer::start(vec![
        Reply::new(503, r#"{"error":"unavailable"}"#),
        Reply::success(),
    ]);
    let mut binding = binding(&server.base_url, None, None);
    binding.num_retries = 1;
    let client = HttpLlmClient::from_binding(&binding).expect("HTTP client");

    let response = client.complete(&request()).expect("retried completion");

    assert_eq!(response.text, "completed text");
    assert_eq!(server.finish().len(), 2);
}

#[test]
fn http_client_does_not_retry_on_401() {
    let server = TestServer::start(vec![Reply::new(401, r#"{"error":"denied"}"#)]);
    let mut binding = binding(&server.base_url, None, None);
    binding.num_retries = 3;
    let client = HttpLlmClient::from_binding(&binding).expect("HTTP client");

    let error = client.complete(&request()).expect_err("401 response");

    assert!(matches!(&error, LmError::HttpStatus { status: 401, .. }));
    assert_eq!(server.finish().len(), 1);
}

#[test]
fn http_client_does_not_retry_on_truncated_200_body() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback listener");
    let address = listener.local_addr().expect("read loopback address");
    let (sender, requests) = channel();
    let thread = std::thread::spawn(move || serve_truncated_responses(&listener, &sender));
    let mut binding = binding(&format!("http://{address}/v1"), None, None);
    binding.num_retries = 2;
    let client = HttpLlmClient::from_binding(&binding).expect("HTTP client");

    let error = client.complete(&request()).expect_err("truncated 200 body");

    assert!(matches!(&error, LmError::Client(_)));
    // The upstream already committed to the request once the 200 status line
    // arrived, so a replay could duplicate its completion.
    drop(TcpStream::connect(address).expect("signal loopback server to stop"));
    thread.join().expect("join loopback server");
    let received: Vec<String> = requests.try_iter().collect();
    assert_eq!(received.len(), 1, "a truncated body must not be replayed");
    assert!(received[0].starts_with("POST /v1/chat/completions HTTP/1.1\r\n"));
}

#[test]
fn http_client_refuses_redirect() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("reserve redirect port");
    let address = listener.local_addr().expect("redirect address");
    drop(listener);
    let server = TestServer::start(vec![
        Reply::new(302, Vec::new())
            .with_header("Location", format!("http://{address}/v1/chat/completions")),
    ]);
    let mut binding = binding(&server.base_url, None, None);
    binding.num_retries = 3;
    let client = HttpLlmClient::from_binding(&binding).expect("HTTP client");

    let error = client.complete(&request()).expect_err("redirect response");

    assert!(matches!(&error, LmError::HttpStatus { status: 302, .. }));
    assert_eq!(server.finish().len(), 1);
}

#[test]
fn http_client_caps_response_size() {
    let body = vec![b' '; (8 * 1024 * 1024) + 1];
    let server = TestServer::start(vec![Reply::new(200, body)]);
    let binding = binding(&server.base_url, None, None);
    let client = HttpLlmClient::from_binding(&binding).expect("HTTP client");

    let error = client.complete(&request()).expect_err("oversized response");

    assert!(matches!(&error, LmError::Client(_)));
    assert!(error.to_string().contains("8388608 bytes"));
    server.finish();
}

#[test]
fn http_client_rejects_oversized_request_before_sending() {
    let binding = binding("http://127.0.0.1:9/v1", None, None);
    let client = HttpLlmClient::from_binding(&binding).expect("HTTP client");
    let request = LlmRequest::new(
        "test/completion",
        vec![ChatMessage::user("x".repeat(REQUEST_LIMIT_BYTES))],
    );

    let error = client.complete(&request).expect_err("oversized request");

    assert!(matches!(&error, LmError::Client(_)));
    assert!(error.to_string().contains("4194304"));
}

#[test]
fn http_client_allows_local_plaintext_when_remote_is_allowed() {
    // A local loopback HTTP endpoint stays usable when remote permission is
    // set, so mixed local-HTTP plus remote-HTTPS configurations work.
    let server = TestServer::start(vec![Reply::success()]);
    let mut binding = binding(&server.base_url, None, None);
    binding.endpoint =
        Some(Endpoint::new(&server.base_url, None, true).expect("validated endpoint"));

    let client = HttpLlmClient::from_binding(&binding).expect("HTTP client");
    let response = client.complete(&request()).expect("completion response");

    assert_eq!(response.text, "completed text");
    assert_eq!(server.finish().len(), 1);
}

#[test]
fn http_client_builds_remote_https_and_rejects_remote_plaintext() {
    // Remote HTTPS with remote permission builds a client pinned to HTTPS and
    // public DNS answers; no request is needed to prove construction works.
    let mut binding = binding("http://127.0.0.1:9/v1", None, None);
    binding.endpoint =
        Some(Endpoint::new("https://192.0.2.1/v1", None, true).expect("remote https endpoint"));
    let client = HttpLlmClient::from_binding(&binding).expect("HTTP client");
    drop(client);

    // Remote plaintext is refused during endpoint construction, and the same
    // URL surfaces the refusal when routed through a binding.
    let error = Endpoint::new("http://192.0.2.1/v1", None, true).expect_err("remote plaintext");
    assert!(
        error
            .to_string()
            .contains("remote endpoints must use https"),
        "{error}"
    );
}

#[test]
fn http_client_sends_stripped_openai_model_on_the_wire() {
    // The configured name keeps its `openai/` provider hint for cache keys and
    // identity checks, but the serialized request carries the bare identifier
    // the OpenAI-compatible endpoint expects.
    let server = TestServer::start(vec![Reply::success()]);
    let binding = binding(&server.base_url, None, None);
    let client = HttpLlmClient::from_binding(&binding).expect("HTTP client");
    let request = LlmRequest::new(
        "openai/moonshotai/Kimi-K3.1-Pro",
        vec![ChatMessage::user("bounded input")],
    );

    client.complete(&request).expect("completion response");

    let requests = server.finish();
    assert_eq!(
        request_json(&requests[0])["model"],
        "moonshotai/Kimi-K3.1-Pro"
    );
}

#[test]
fn http_client_times_out() {
    let server = TestServer::start(vec![
        Reply::success().with_delay(Duration::from_millis(200)),
    ]);
    let mut binding = binding(&server.base_url, None, None);
    binding.timeout_seconds = 0.05;
    let client = HttpLlmClient::from_binding(&binding).expect("HTTP client");

    let error = client.complete(&request()).expect_err("request timeout");

    assert!(matches!(&error, LmError::Timeout(_)));
    server.finish();
}
