//! HTTPS implementation of the continuation transport contract.

use std::collections::BTreeMap;
use std::fmt;
use std::io::{self, Read, Write as _};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::Arc;
use std::time::{Duration, Instant};

use hermes_evolve_continuation::error::ContinuationError;
use hermes_evolve_continuation::transport::{
    HttpBodyFraming, HttpRequest, HttpResponse, HttpTransport, MAX_HTTP_RESPONSE_BYTES,
    MAX_REQUEST_BYTES, parse_http_response,
};
use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};

use crate::is_public_ip;

const MAX_TIMEOUT_SECONDS: f64 = 300.0;
/// Read buffer size used while assembling the response body.
const READ_BUFFER_BYTES: usize = 8192;
/// Additional encoded response space for headers, chunk frames, and trailers.
const MAX_RESPONSE_ENVELOPE_BYTES: usize = 1024 * 1024;
const MAX_RAW_RESPONSE_BYTES: usize = MAX_HTTP_RESPONSE_BYTES + MAX_RESPONSE_ENVELOPE_BYTES;

type TlsStream = StreamOwned<ClientConnection, TcpStream>;

/// A direct HTTPS transport with bounded request and response bodies.
#[derive(Clone)]
pub struct HttpsTransport {
    tls_config: Arc<ClientConfig>,
}

impl HttpsTransport {
    /// Load platform trust roots for subsequent HTTPS requests.
    pub fn new() -> hermes_evolve_continuation::Result<Self> {
        let tls_config = native_rustls_config().map_err(|_| {
            ContinuationError::Runtime("could not load platform trust roots".to_owned())
        })?;
        Ok(Self {
            tls_config: Arc::new(tls_config),
        })
    }

    fn send_request(
        &self,
        request: &HttpRequest<'_>,
        target: &RequestTarget,
    ) -> hermes_evolve_continuation::Result<HttpResponse> {
        let timeout = request_timeout(request.timeout_seconds)?;
        let deadline = Instant::now()
            .checked_add(timeout)
            .ok_or_else(|| ContinuationError::Value("request timeout is too large".to_owned()))?;
        let mut stream = connect_tls(&self.tls_config, target, request.port, deadline)?;
        let head = build_request_head(request, target);
        stream
            .sock
            .set_write_timeout(Some(
                remaining(deadline).map_err(|_| transport_failed(&target.host))?,
            ))
            .map_err(|_| transport_failed(&target.host))?;
        stream
            .write_all(head.as_bytes())
            .and_then(|()| stream.write_all(request.body))
            .and_then(|()| stream.flush())
            .map_err(|_| transport_failed(&target.host))?;
        let mut reader = DeadlineReader {
            stream: &mut stream,
            deadline,
        };
        match read_response_bytes(&mut reader) {
            ResponseRead::Complete(bytes) => parse_transport_response(&bytes, true),
            ResponseRead::Truncated(bytes) => parse_transport_response(&bytes, false),
            ResponseRead::TooLarge => Err(response_too_large()),
        }
    }
}

fn native_rustls_config() -> io::Result<ClientConfig> {
    let loaded = rustls_native_certs::load_native_certs();
    if loaded.certs.is_empty() {
        return Err(io::Error::other("the platform trust store is empty"));
    }
    let mut roots = RootCertStore::empty();
    for certificate in loaded.certs {
        roots.add(certificate).map_err(io::Error::other)?;
    }
    #[allow(deprecated)]
    let provider = rustls::crypto::ring::default_provider();
    Ok(ClientConfig::builder_with_provider(Arc::new(provider))
        .with_safe_default_protocol_versions()
        .map_err(io::Error::other)?
        .with_root_certificates(roots)
        .with_no_client_auth())
}

fn transport_failed(host: &str) -> ContinuationError {
    ContinuationError::Runtime(format!(
        "request to {host} failed because of a transport error"
    ))
}

fn remaining(deadline: Instant) -> io::Result<Duration> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "HTTPS request deadline exceeded",
        ));
    }
    Ok(remaining)
}

fn connect_tls(
    config: &Arc<ClientConfig>,
    target: &RequestTarget,
    port: u16,
    deadline: Instant,
) -> hermes_evolve_continuation::Result<TlsStream> {
    let addresses = (target.connect_host.as_str(), port)
        .to_socket_addrs()
        .map_err(|_| transport_failed(&target.host))?;
    let addresses: Vec<SocketAddr> = addresses
        .filter(|address| is_public_ip(address.ip()))
        .take(32)
        .collect();
    if addresses.is_empty() {
        return Err(transport_failed(&target.host));
    }
    let server_name = rustls::pki_types::ServerName::try_from(target.connect_host.clone())
        .map_err(|_| invalid_target())?;
    let mut socket = None;
    for address in addresses {
        let timeout = remaining(deadline).map_err(|_| transport_failed(&target.host))?;
        if let Ok(stream) = TcpStream::connect_timeout(&address, timeout) {
            socket = Some(stream);
            break;
        }
    }
    let Some(socket) = socket else {
        return Err(transport_failed(&target.host));
    };
    let read_timeout = remaining(deadline).map_err(|_| transport_failed(&target.host))?;
    let write_timeout = remaining(deadline).map_err(|_| transport_failed(&target.host))?;
    socket
        .set_read_timeout(Some(read_timeout))
        .and_then(|()| socket.set_write_timeout(Some(write_timeout)))
        .map_err(|_| transport_failed(&target.host))?;
    let connection = ClientConnection::new(config.clone(), server_name)
        .map_err(|_| transport_failed(&target.host))?;
    let mut stream = StreamOwned::new(connection, socket);
    while stream.conn.is_handshaking() {
        stream
            .sock
            .set_read_timeout(Some(
                remaining(deadline).map_err(|_| transport_failed(&target.host))?,
            ))
            .map_err(|_| transport_failed(&target.host))?;
        stream
            .conn
            .complete_io(&mut stream.sock)
            .map_err(|_| transport_failed(&target.host))?;
    }
    Ok(stream)
}

fn build_request_head(request: &HttpRequest<'_>, target: &RequestTarget) -> String {
    let mut head = String::new();
    head.push_str("POST ");
    head.push_str(request.path);
    head.push_str(" HTTP/1.1\r\nHost: ");
    head.push_str(&target.authority);
    head.push(':');
    head.push_str(&request.port.to_string());
    head.push_str("\r\nConnection: close\r\nContent-Length: ");
    head.push_str(&request.body.len().to_string());
    head.push_str("\r\n");
    for (name, value) in request.headers {
        head.push_str(name);
        head.push_str(": ");
        head.push_str(value);
        head.push_str("\r\n");
    }
    head.push_str("\r\n");
    head
}

struct DeadlineReader<'a> {
    stream: &'a mut TlsStream,
    deadline: Instant,
}

impl Read for DeadlineReader<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.stream
            .sock
            .set_read_timeout(Some(remaining(self.deadline)?))?;
        self.stream.read(buffer)
    }
}

enum ResponseRead {
    Complete(Vec<u8>),
    Truncated(Vec<u8>),
    TooLarge,
}

fn read_response_bytes<R: Read>(reader: &mut R) -> ResponseRead {
    let mut bytes = Vec::new();
    let mut buffer = [0_u8; READ_BUFFER_BYTES];
    loop {
        let available = MAX_RAW_RESPONSE_BYTES
            .saturating_add(1)
            .saturating_sub(bytes.len())
            .min(buffer.len());
        if available == 0 {
            return ResponseRead::TooLarge;
        }
        match reader.read(&mut buffer[..available]) {
            Ok(0) => return ResponseRead::Complete(bytes),
            Ok(count) => {
                bytes.extend_from_slice(&buffer[..count]);
                if bytes.len() > MAX_RAW_RESPONSE_BYTES {
                    return ResponseRead::TooLarge;
                }
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => return ResponseRead::Truncated(bytes),
        }
    }
}

fn parse_transport_response(
    bytes: &[u8],
    stream_complete: bool,
) -> hermes_evolve_continuation::Result<HttpResponse> {
    let mut response = parse_http_response(bytes)?;
    if !stream_complete {
        response.framing = HttpBodyFraming::Truncated;
    } else if let HttpBodyFraming::ContentLength { declared } = response.framing
        && response.body.len() != declared
    {
        response.framing = HttpBodyFraming::Truncated;
    }
    if response.body.len() > MAX_HTTP_RESPONSE_BYTES {
        return Err(response_too_large());
    }
    Ok(response)
}

fn response_too_large() -> ContinuationError {
    ContinuationError::FileTooLarge(format!(
        "HTTP response exceeds {MAX_HTTP_RESPONSE_BYTES} bytes"
    ))
}

/// Recover declared framing from the HTTPS response headers.
#[cfg(test)]
fn response_framing(headers: &ureq::http::HeaderMap) -> HttpBodyFraming {
    let transfer_encodings = header_values(headers, "transfer-encoding");
    let content_lengths = header_values(headers, "content-length");
    if !transfer_encodings.is_empty() {
        let single_chunked = transfer_encodings.len() == 1
            && content_lengths.is_empty()
            && transfer_encodings
                .first()
                .is_some_and(|encoding| encoding.eq_ignore_ascii_case("chunked"));
        return if single_chunked {
            HttpBodyFraming::Chunked
        } else {
            HttpBodyFraming::Unusable
        };
    }
    let Some(first) = content_lengths.first() else {
        return HttpBodyFraming::Eof;
    };
    let identical = content_lengths.iter().all(|value| value == first)
        && !first.is_empty()
        && first.bytes().all(|byte| byte.is_ascii_digit());
    if !identical {
        return HttpBodyFraming::Unusable;
    }
    let Some(declared) = first.parse::<usize>().ok() else {
        return HttpBodyFraming::Unusable;
    };
    HttpBodyFraming::ContentLength { declared }
}

/// Collect every value of one header, trimmed of optional framing whitespace.
#[cfg(test)]
fn header_values(headers: &ureq::http::HeaderMap, name: &str) -> Vec<String> {
    headers
        .get_all(name)
        .iter()
        .map(|value| {
            value.to_str().map_or_else(
                |_| String::new(),
                |text| {
                    text.trim_matches(|character| character == ' ' || character == '\t')
                        .to_owned()
                },
            )
        })
        .collect()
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
    authority: String,
    connect_host: String,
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
        let connect_host = host
            .strip_prefix('[')
            .and_then(|host| host.strip_suffix(']'))
            .unwrap_or(&host)
            .to_owned();
        Ok(Self {
            authority,
            connect_host,
            host,
        })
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
    if hermes_evolve_lm::roles::is_non_canonical_ipv4_literal(&normalized)
        || is_internal_hostname(&normalized)
    {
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
#[allow(clippy::expect_used)]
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

    fn response_with_headers(name: &'static str, values: &[&str]) -> ureq::http::HeaderMap {
        let mut headers = ureq::http::HeaderMap::new();
        for value in values {
            let parsed = match ureq::http::HeaderValue::from_str(value) {
                Ok(parsed) => parsed,
                Err(error) => panic!("invalid test header {value}: {error}"),
            };
            headers.append(name, parsed);
        }
        headers
    }

    #[test]
    fn repeated_or_non_chunked_transfer_encoding_is_unusable() {
        let headers = response_with_headers("transfer-encoding", &["chunked", "chunked"]);
        assert_eq!(response_framing(&headers), HttpBodyFraming::Unusable);
        let headers = response_with_headers("transfer-encoding", &["gzip, chunked"]);
        assert_eq!(response_framing(&headers), HttpBodyFraming::Unusable);
        let headers = response_with_headers("transfer-encoding", &["identity"]);
        assert_eq!(response_framing(&headers), HttpBodyFraming::Unusable);
        let mut headers = response_with_headers("transfer-encoding", &["chunked"]);
        headers.append("content-length", ureq::http::HeaderValue::from_static("9"));
        assert_eq!(response_framing(&headers), HttpBodyFraming::Unusable);
        let headers = response_with_headers("transfer-encoding", &["Chunked"]);
        assert_eq!(response_framing(&headers), HttpBodyFraming::Chunked);
    }

    #[test]
    fn content_length_values_must_match_textually() {
        // `5` and `05` are numerically equal but textually different.
        let headers = response_with_headers("content-length", &["5", "05"]);
        assert_eq!(response_framing(&headers), HttpBodyFraming::Unusable);
        let headers = response_with_headers("content-length", &["5", "6"]);
        assert_eq!(response_framing(&headers), HttpBodyFraming::Unusable);
        let headers = response_with_headers("content-length", &["many"]);
        assert_eq!(response_framing(&headers), HttpBodyFraming::Unusable);
        let headers = response_with_headers("content-length", &["5.0"]);
        assert_eq!(response_framing(&headers), HttpBodyFraming::Unusable);
        // Identical duplicates (after optional space/tab trimming) stay usable.
        let headers = response_with_headers("content-length", &["5", " 5 "]);
        assert_eq!(
            response_framing(&headers),
            HttpBodyFraming::ContentLength { declared: 5 }
        );
        let headers = response_with_headers("content-length", &["5"]);
        assert_eq!(
            response_framing(&headers),
            HttpBodyFraming::ContentLength { declared: 5 }
        );
        let headers = ureq::http::HeaderMap::new();
        assert_eq!(response_framing(&headers), HttpBodyFraming::Eof);
    }

    #[test]
    fn request_target_rejects_non_canonical_ipv4_literals() {
        for host in [
            "167772161",
            "0x0a000001",
            "012.0.0.1",
            "10.1",
            "example.123",
            "example.0x7f",
        ] {
            assert!(validated_authority(host).is_err(), "{host}");
        }
        assert!(validated_authority("8.8.8.8").is_ok());
        assert!(validated_authority("api.example.com").is_ok());
    }

    #[test]
    fn strict_chunked_parser_requires_the_final_trailer_terminator() {
        let truncated = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nWiki\r\n0\r\n";
        let response = parse_transport_response(truncated, true)
            .expect("a cut trailer retains the decoded body");
        assert_eq!(response.body, b"Wiki");
        assert_eq!(response.framing, HttpBodyFraming::Truncated);

        let complete =
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nWiki\r\n0\r\n\r\n";
        let response = parse_transport_response(complete, true).expect("complete chunked body");
        assert_eq!(response.body, b"Wiki");
        assert_eq!(response.framing, HttpBodyFraming::Chunked);
    }

    #[test]
    fn declared_length_mismatch_is_truncated() {
        let bytes = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nabc";
        let response = parse_transport_response(bytes, true).expect("partial declared body");
        assert_eq!(response.body, b"abc");
        assert_eq!(response.framing, HttpBodyFraming::Truncated);
    }

    struct InterruptOnce<'a> {
        bytes: &'a [u8],
        position: usize,
        interrupted: bool,
    }

    impl std::io::Read for InterruptOnce<'_> {
        fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
            if !self.interrupted {
                self.interrupted = true;
                return Err(std::io::Error::new(
                    std::io::ErrorKind::Interrupted,
                    "test interruption",
                ));
            }
            if self.position == self.bytes.len() {
                return Ok(0);
            }
            let count = (self.bytes.len() - self.position).min(buffer.len()).min(3);
            buffer[..count].copy_from_slice(&self.bytes[self.position..self.position + count]);
            self.position += count;
            Ok(count)
        }
    }

    #[test]
    fn response_reads_retry_after_interruption() {
        let wire = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nWiki\r\n0\r\n\r\n";
        let mut reader = InterruptOnce {
            bytes: wire,
            position: 0,
            interrupted: false,
        };
        let read = read_response_bytes(&mut reader);
        let ResponseRead::Complete(bytes) = read else {
            panic!("an interrupted response read must be retried");
        };
        let response = parse_transport_response(&bytes, true).expect("complete response");
        assert_eq!(response.body, b"Wiki");
        assert_eq!(response.framing, HttpBodyFraming::Chunked);
        assert!(reader.interrupted);
    }
}
