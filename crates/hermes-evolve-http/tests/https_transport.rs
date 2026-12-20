//! Integration tests for `HttpsTransport` request and error validation.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::net::TcpListener;

use hermes_evolve_continuation::ContinuationError;
use hermes_evolve_continuation::transport::{HttpRequest, HttpTransport, MAX_REQUEST_BYTES};
use hermes_evolve_http::HttpsTransport;

fn request<'a>(
    scheme: &'a str,
    port: u16,
    headers: &'a BTreeMap<String, String>,
    body: &'a [u8],
) -> HttpRequest<'a> {
    HttpRequest {
        scheme,
        host: "127.0.0.1",
        port,
        path: "/private/path?query=private",
        headers,
        body,
        timeout_seconds: 0.25,
    }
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
fn https_transport_connect_failure_hides_headers() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("reserve closed port");
    let port = listener.local_addr().expect("closed port address").port();
    drop(listener);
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

    let error = transport.send(&request).expect_err("connection failure");
    let message = error.to_string();

    assert!(matches!(&error, ContinuationError::Runtime(_)));
    assert!(message.contains("127.0.0.1"));
    assert!(!message.contains("test-sensitive-header-token"));
    assert!(!message.contains("another-sensitive-header-value"));
    assert!(!message.contains("Authorization"));
    assert!(!message.contains("X-Private"));
    assert!(!message.contains("/private/path"));
    assert!(!message.contains("query=private"));
    assert!(!message.contains("https://"));
}
