//! Integration tests for `HttpsTransport` request and error validation.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::io::ErrorKind;
use std::net::TcpListener;

use hermes_evolve_continuation::ContinuationError;
use hermes_evolve_continuation::transport::{HttpRequest, HttpTransport, MAX_REQUEST_BYTES};
use hermes_evolve_http::HttpsTransport;

fn request_for<'a>(
    host: &'a str,
    scheme: &'a str,
    port: u16,
    path: &'a str,
    headers: &'a BTreeMap<String, String>,
    body: &'a [u8],
) -> HttpRequest<'a> {
    HttpRequest {
        scheme,
        host,
        port,
        path,
        headers,
        body,
        timeout_seconds: 0.25,
    }
}

fn request<'a>(
    scheme: &'a str,
    port: u16,
    headers: &'a BTreeMap<String, String>,
    body: &'a [u8],
) -> HttpRequest<'a> {
    request_for(
        "127.0.0.1",
        scheme,
        port,
        "/private/path?query=private",
        headers,
        body,
    )
}

#[test]
fn https_transport_refuses_plain_http() {
    let transport = HttpsTransport::new().expect("HTTPS transport");
    let headers = BTreeMap::new();
    let request = request("http", 9, &headers, b"{}");

    let error = transport.send(&request).expect_err("plain HTTP refusal");

    assert!(matches!(&error, ContinuationError::Value(_)));
    assert_eq!(error.to_string(), "only HTTPS requests are supported");
}

#[test]
fn https_transport_rejects_oversized_request() {
    let transport = HttpsTransport::new().expect("HTTPS transport");
    let headers = BTreeMap::new();
    let body = vec![0_u8; MAX_REQUEST_BYTES + 1];
    let request = request("https", 9, &headers, &body);

    let error = transport.send(&request).expect_err("oversized request");

    assert!(matches!(&error, ContinuationError::FileTooLarge(_)));
    assert!(error.to_string().contains("4194304 bytes"));
}

#[test]
fn https_transport_rejects_non_public_targets_before_connecting() {
    let transport = HttpsTransport::new().expect("HTTPS transport");
    for host in [
        "127.0.0.1",
        "169.254.169.254",
        "[::1]",
        "[fec0::1]",
        "[5f00::1]",
        "[4000::1]",
        "[2001:2::1]",
        "[2001:10::1]",
        "[3fff::1]",
        "[::ffff:169.254.169.254]",
        "0.0.0.0",
        "10.0.0.1",
        "localhost",
        "worker.localhost",
        "metadata.google.internal",
    ] {
        let headers = BTreeMap::new();
        let request = request_for(host, "https", 443, "/v1", &headers, b"{}");
        let error = transport
            .send(&request)
            .expect_err("non-public target must be rejected");
        assert!(
            matches!(&error, ContinuationError::Value(_)),
            "{host}: {error}"
        );
    }
}

#[test]
fn https_transport_rejects_loopback_before_connecting_and_hides_headers() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback listener");
    let port = listener.local_addr().expect("listener address").port();
    listener
        .set_nonblocking(true)
        .expect("nonblocking listener");
    let transport = HttpsTransport::new().expect("HTTPS transport");
    let headers = BTreeMap::from([
        (
            "Authorization".to_owned(),
            "Bearer test-sensitive-header-token".to_owned(),
        ),
        (
            "X-Private".to_owned(),
            "another-sensitive-header-value".to_owned(),
        ),
    ]);
    let request = request("https", port, &headers, b"{}");

    let error = transport.send(&request).expect_err("loopback refusal");
    let message = error.to_string();

    assert!(matches!(&error, ContinuationError::Value(_)));
    assert!(!message.contains("test-sensitive-header-token"));
    assert!(!message.contains("another-sensitive-header-value"));
    assert!(!message.contains("Authorization"));
    assert!(!message.contains("X-Private"));
    assert!(!message.contains("/private/path"));
    assert!(!message.contains("query=private"));
    assert!(!message.contains("https://"));
    match listener.accept() {
        Err(error) if error.kind() == ErrorKind::WouldBlock => {}
        Ok(_) => panic!("transport connected before rejecting a loopback target"),
        Err(error) => panic!("listener check failed: {error}"),
    }
}

#[test]
fn https_transport_rejects_forbidden_headers() {
    let transport = HttpsTransport::new().expect("HTTPS transport");
    for name in [
        "Host",
        "Transfer-Encoding",
        "Content-Length",
        "Connection",
        "Keep-Alive",
        "TE",
        "Trailer",
        "Upgrade",
        "Proxy-Authorization",
    ] {
        let headers = BTreeMap::from([(name.to_owned(), "value".to_owned())]);
        let request = request_for("example.com", "https", 443, "/v1", &headers, b"{}");
        let error = transport
            .send(&request)
            .expect_err("forbidden header must be rejected");
        assert!(
            matches!(&error, ContinuationError::Value(_)),
            "{name}: {error}"
        );
    }
}

#[test]
fn https_transport_rejects_header_control_characters() {
    let transport = HttpsTransport::new().expect("HTTPS transport");
    for (name, value) in [
        ("X-Test\r\nInjected", "value"),
        ("X-Test\0", "value"),
        ("X-Test", "value\r\nInjected: yes"),
        ("X-Test", "value\0"),
        ("X-\tTest", "value"),
    ] {
        let headers = BTreeMap::from([(name.to_owned(), value.to_owned())]);
        let request = request_for("example.com", "https", 443, "/v1", &headers, b"{}");
        let error = transport
            .send(&request)
            .expect_err("control characters must be rejected");
        assert!(
            matches!(&error, ContinuationError::Value(_)),
            "{name:?}: {error}"
        );
    }
}

#[test]
fn https_transport_rejects_path_traversal_and_fragment_injection() {
    let transport = HttpsTransport::new().expect("HTTPS transport");
    let headers = BTreeMap::new();
    for path in [
        "/safe/../etc/passwd",
        "/..",
        "/safe/..?next=/admin",
        "//evil.example/path",
        "/safe#fragment",
    ] {
        let request = request_for("example.com", "https", 443, path, &headers, b"{}");
        let error = transport
            .send(&request)
            .expect_err("unsafe path must be rejected");
        assert!(
            matches!(&error, ContinuationError::Value(_)),
            "{path}: {error}"
        );
    }
}
