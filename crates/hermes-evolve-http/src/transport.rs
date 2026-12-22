//! HTTPS implementation of the continuation transport contract.

use std::collections::BTreeMap;
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::Arc;
use std::time::Duration;

use hermes_evolve_continuation::error::ContinuationError;
use hermes_evolve_continuation::transport::{
    HttpRequest, HttpResponse, HttpTransport, MAX_HTTP_RESPONSE_BYTES, MAX_REQUEST_BYTES,
};
use ureq::tls::TlsConfig;

use crate::{build_agent, is_public_ip, native_tls_config};

const MAX_TIMEOUT_SECONDS: f64 = 300.0;

/// A direct HTTPS transport with bounded request and response bodies.
#[derive(Clone)]
pub struct HttpsTransport {
    tls_config: TlsConfig,
}

impl HttpsTransport {
    /// Load platform trust roots for subsequent HTTPS requests.
    pub fn new() -> hermes_evolve_continuation::Result<Self> {
        let tls_config = native_tls_config().map_err(|_| {
            ContinuationError::Runtime("could not load platform trust roots".to_owned())
        })?;
        Ok(Self { tls_config })
    }

    fn send_request(
        &self,
        request: &HttpRequest<'_>,
        target: &RequestTarget,
    ) -> hermes_evolve_continuation::Result<HttpResponse> {
        let timeout = request_timeout(request.timeout_seconds)?;
        // The continuation transport is public-internet only: no hostname is
        // ever allowlisted to resolve to private addresses.
        let agent = build_agent(&self.tls_config, timeout, true, true, Arc::from(Vec::new()));
        let mut builder = agent.post(target.url.as_str());
        for (name, value) in request.headers {
            builder = builder.header(name.as_str(), value.as_str());
        }
        let mut response = builder.send(request.body).map_err(|_| {
            ContinuationError::Runtime(format!(
                "request to {} failed because of a transport error",
                target.host
            ))
        })?;
        let status = response.status().as_u16();
        let body = response
            .body_mut()
            .with_config()
            .limit(MAX_HTTP_RESPONSE_BYTES as u64)
            .read_to_vec()
            .map_err(|error| match error {
                ureq::Error::BodyExceedsLimit(_) => ContinuationError::FileTooLarge(format!(
                    "HTTP response exceeds {MAX_HTTP_RESPONSE_BYTES} bytes"
                )),
                _ => ContinuationError::Runtime(format!(
                    "response from {} could not be read",
                    target.host
                )),
            })?;
        Ok(HttpResponse { status, body })
    }
}

impl fmt::Debug for HttpsTransport {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HttpsTransport")
            .finish_non_exhaustive()
    }
}

impl HttpTransport for HttpsTransport {
    fn send(&self, request: &HttpRequest<'_>) -> hermes_evolve_continuation::Result<HttpResponse> {
        if request.body.len() > MAX_REQUEST_BYTES {
            return Err(ContinuationError::FileTooLarge(format!(
                "HTTP request body exceeds {MAX_REQUEST_BYTES} bytes"
            )));
        }
        if request.scheme != "https" {
            return Err(ContinuationError::Value(
                "only HTTPS requests are supported".to_owned(),
            ));
        }
        validate_headers(request.headers)?;
        let target = RequestTarget::new(request)?;
        self.send_request(request, &target)
    }
}

struct RequestTarget {
    url: String,
    host: String,
}

impl RequestTarget {
    fn new(request: &HttpRequest<'_>) -> hermes_evolve_continuation::Result<Self> {
        let authority = validated_authority(request.host)?;
        if request.port == 0 {
            return Err(invalid_target());
        }
        if !valid_path(request.path) {
            return Err(invalid_target());
        }
        let url = format!("https://{authority}:{}{}", request.port, request.path);
        let uri: ureq::http::Uri = url.parse().map_err(|_| invalid_target())?;
        let host = uri
            .authority()
            .map(|authority| authority.host().to_owned())
            .filter(|host| !host.is_empty())
            .ok_or_else(invalid_target)?;
        if uri.scheme_str() != Some("https") {
            return Err(invalid_target());
        }
        Ok(Self { url, host })
    }
}

fn validated_authority(host: &str) -> hermes_evolve_continuation::Result<String> {
    if host.is_empty()
        || host.chars().any(|character| {
            character.is_whitespace()
                || character.is_ascii_control()
                || matches!(character, '\\' | '/' | '@' | '?' | '#')
        })
    {
        return Err(invalid_target());
    }
    let normalized = host.trim_end_matches('.').to_ascii_lowercase();
    if normalized.is_empty() {
        return Err(invalid_target());
    }
    if let Some(bracketed) = normalized.strip_prefix('[') {
        let address = bracketed.strip_suffix(']').ok_or_else(invalid_target)?;
        let address = address.parse::<Ipv6Addr>().map_err(|_| invalid_target())?;
        if !is_public_ip(IpAddr::V6(address)) {
            return Err(invalid_target());
        }
        return Ok(format!("[{address}]"));
    }
    if normalized.contains(':') {
        let address = normalized
            .parse::<Ipv6Addr>()
            .map_err(|_| invalid_target())?;
        if !is_public_ip(IpAddr::V6(address)) {
            return Err(invalid_target());
        }
        return Ok(format!("[{address}]"));
    }
    if let Ok(address) = normalized.parse::<Ipv4Addr>() {
        if !is_public_ip(IpAddr::V4(address)) {
            return Err(invalid_target());
        }
        return Ok(address.to_string());
    }
    if is_internal_hostname(&normalized) {
        return Err(invalid_target());
    }
    Ok(normalized)
}

fn is_internal_hostname(host: &str) -> bool {
    matches!(
        host,
        "localhost"
            | "localhost.localdomain"
            | "metadata"
            | "metadata.google.internal"
            | "instance-data"
    ) || host.ends_with(".localhost")
        || host.ends_with(".localdomain")
        || host.ends_with(".internal")
}

fn valid_path(path: &str) -> bool {
    if !path.starts_with('/')
        || path
            .chars()
            .any(|character| character.is_whitespace() || character.is_ascii_control())
        || path.contains('#')
        || path.contains("//")
    {
        return false;
    }
    let path_only = path.split_once('?').map_or(path, |(path, _)| path);
    if path_only.contains('\\') {
        return false;
    }
    !path_only.split('/').any(is_forbidden_segment)
}

/// Report whether one path segment is unsafe once percent escapes decode.
///
/// A segment is forbidden when its percent encoding is malformed (a `%` not
/// followed by two hexadecimal digits), when it decodes to a dot segment
/// (`.` or `..`) that normalizes the path, or when it decodes to a hidden
/// separator or NUL byte that could change how the target routes the
/// request. Only the path portion is inspected; query strings keep their
/// ordinary percent-encoded form.
fn is_forbidden_segment(segment: &str) -> bool {
    let bytes = segment.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        if byte == b'%' {
            match percent_escape(bytes, index) {
                Some(value) => {
                    decoded.push(value);
                    index += 3;
                }
                None => return true,
            }
        } else {
            decoded.push(byte);
            index += 1;
        }
    }
    decoded == b"."
        || decoded == b".."
        || decoded.contains(&b'/')
        || decoded.contains(&b'\\')
        || decoded.contains(&b'\0')
}

/// Decode the percent escape at `index`, requiring two hexadecimal digits.
fn percent_escape(bytes: &[u8], index: usize) -> Option<u8> {
    let high = hex_value(*bytes.get(index + 1)?)?;
    let low = hex_value(*bytes.get(index + 2)?)?;
    Some(high * 16 + low)
}

/// Decode one hexadecimal digit.
fn hex_value(digit: u8) -> Option<u8> {
    match digit {
        b'0'..=b'9' => Some(digit - b'0'),
        b'a'..=b'f' => Some(digit - b'a' + 10),
        b'A'..=b'F' => Some(digit - b'A' + 10),
        _ => None,
    }
}

fn validate_headers(headers: &BTreeMap<String, String>) -> hermes_evolve_continuation::Result<()> {
    for (name, value) in headers {
        if !is_header_name(name)
            || is_forbidden_header(name)
            || value.chars().any(|character| character.is_ascii_control())
        {
            return Err(invalid_header());
        }
    }
    Ok(())
}

fn is_header_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&byte))
}

fn is_forbidden_header(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    name.starts_with("proxy-")
        || matches!(
            name.as_str(),
            "host"
                | "content-length"
                | "transfer-encoding"
                | "connection"
                | "keep-alive"
                | "te"
                | "trailer"
                | "upgrade"
        )
}

fn request_timeout(seconds: f64) -> hermes_evolve_continuation::Result<Duration> {
    if !seconds.is_finite() || seconds <= 0.0 {
        return Err(ContinuationError::Value(
            "request timeout must be a positive finite number".to_owned(),
        ));
    }
    Duration::try_from_secs_f64(seconds.min(MAX_TIMEOUT_SECONDS)).map_err(|_| {
        ContinuationError::Value("request timeout must be a positive finite number".to_owned())
    })
}

fn invalid_target() -> ContinuationError {
    ContinuationError::Value("invalid HTTPS request target".to_owned())
}

fn invalid_header() -> ContinuationError {
    ContinuationError::Value("invalid HTTPS request header".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request_with_path<'a>(
        path: &'a str,
        headers: &'a BTreeMap<String, String>,
    ) -> HttpRequest<'a> {
        HttpRequest {
            scheme: "https",
            host: "example.com",
            port: 443,
            path,
            headers,
            body: b"",
            timeout_seconds: 1.0,
        }
    }

    #[test]
    fn valid_path_accepts_well_formed_paths() {
        for path in [
            "/",
            "/v1",
            "/v1/",
            "/v1/chat/completions",
            "/v1/models",
            "/v1/models?limit=10",
            "/v1/models?q=a%20b",
            "/v1/models?next=/admin",
            "/api/report%20final.pdf",
            "/caf%C3%A9/menu",
        ] {
            assert!(valid_path(path), "{path}");
        }
    }

    #[test]
    fn valid_path_rejects_traversal_and_encoded_separator_bypasses() {
        for path in [
            // Existing refusals stay in force: no leading slash, whitespace,
            // control bytes, fragments, empty segments, and dot segments.
            "v1/models",
            "/v1/models ",
            "/v1/mod\tels",
            "/v1/mo\x00dels",
            "/safe#fragment",
            "//evil.example/path",
            "/safe/../etc/passwd",
            "/..",
            "/a/./b",
            // Backslashes act as separators on some upstreams.
            "/v1\\admin",
            "/v1/admin\\",
            // Encoded separators split segments after upstream decoding.
            "/v1/%2Fadmin",
            "/v1/%2fadmin",
            "/..%2fadmin",
            "/..%2Fadmin",
            "/v1/%5cadmin",
            "/v1/%5Cadmin",
            // Encoded dot segments normalize to traversal.
            "/%2e%2e/admin",
            "/%2E%2E/admin",
            "/.%2e/admin",
            "/%2e/admin",
            "/%2e/foo",
            "/v1/%2e",
            "/v1/%2e%2e",
            "/v1/.%2e",
            // Encoded NUL bytes terminate strings in C-based upstreams.
            "/v1/%00foo",
            "/v1/foo%00",
            "/%00",
            // Malformed percent escapes fail closed.
            "/v1/%",
            "/v1/%2",
            "/v1/%ZZ",
            "/v1/%zz",
            "/v1/foo%2",
            "/v1/%-1",
        ] {
            assert!(!valid_path(path), "{path}");
        }
    }

    #[test]
    fn request_target_refuses_unsafe_paths_before_connecting() {
        for path in [
            "/%2e%2e/admin",
            "/..%2fadmin",
            "/.%2e/admin",
            "/v1/%2Fadmin",
            "/v1\\admin",
            "/v1/%5cadmin",
            "/v1/%00foo",
            "/%2e/foo",
        ] {
            let headers = BTreeMap::new();
            let request = request_with_path(path, &headers);
            assert!(
                matches!(
                    RequestTarget::new(&request),
                    Err(ContinuationError::Value(_))
                ),
                "unsafe path was accepted: {path}"
            );
        }
    }

    #[test]
    fn request_target_accepts_well_formed_paths() {
        for path in [
            "/v1/chat/completions",
            "/v1/models?limit=10",
            "/v1/models?q=a%20b",
        ] {
            let headers = BTreeMap::new();
            let request = request_with_path(path, &headers);
            let target = match RequestTarget::new(&request) {
                Ok(target) => target,
                Err(error) => panic!("safe path was rejected: {path}: {error}"),
            };
            assert_eq!(target.host, "example.com", "{path}");
        }
    }
}
