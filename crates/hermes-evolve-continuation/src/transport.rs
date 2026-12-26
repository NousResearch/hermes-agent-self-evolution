//! Direct HTTP transport for route clients.
//!
//! The built-in transport connects directly to the loopback Ollama endpoint
//! over plain HTTP (`127.0.0.1`, `localhost`, or `[::1]`), ignores proxy
//! settings, and never follows redirects. It intentionally links no TLS stack:
//! remote HTTPS endpoints such as the Nous route require an HTTPS `Transport`
//! implementation supplied by the caller.

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream};
use std::time::{Duration, Instant};

use crate::error::{ContinuationError, Result};

/// Maximum request body size accepted before transmission.
pub const MAX_REQUEST_BYTES: usize = 4 * 1024 * 1024;
/// Maximum response body size accepted by the transport.
pub const MAX_HTTP_RESPONSE_BYTES: usize = 64 * 1024 * 1024;
/// Maximum wall-clock timeout accepted by the transport.
const MAX_HTTP_TIMEOUT_SECONDS: f64 = 3600.0;
/// Read buffer size used while enforcing the response deadline.
const READ_BUFFER_BYTES: usize = 8192;
/// Explicit error for remote HTTPS endpoints reached through the loopback transport.
pub(crate) const HTTPS_TRANSPORT_REQUIRED_MESSAGE: &str = "remote HTTPS endpoints require an HTTPS Transport implementation supplied by the caller \
     (BuiltinTransport is loopback-only for Ollama and no TLS crate is linked)";

/// One HTTP request sent to an inference route.
#[derive(Clone)]
pub struct HttpRequest<'a> {
    /// URL scheme (`http` or `https`).
    pub scheme: &'a str,
    /// Destination host name or address.
    pub host: &'a str,
    /// Destination port.
    pub port: u16,
    /// Request path.
    pub path: &'a str,
    /// Request headers.
    pub headers: &'a BTreeMap<String, String>,
    /// Request body bytes.
    pub body: &'a [u8],
    /// Request timeout in seconds.
    pub timeout_seconds: f64,
}

impl fmt::Debug for HttpRequest<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HttpRequest")
            .field("scheme", &self.scheme)
            .field("host", &self.host)
            .field("port", &self.port)
            .field("path", &self.path)
            .field("header_names", &self.headers.keys().collect::<Vec<_>>())
            .field("body_bytes", &self.body.len())
            .field("timeout_seconds", &self.timeout_seconds)
            .finish()
    }
}

/// Complete-body framing proven by an HTTP transport.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HttpBodyFraming {
    /// No length or chunk framing was declared; the body ended at EOF.
    #[default]
    Eof,
    /// A single `Content-Length` header declared the complete body length.
    ContentLength {
        /// Declared body length in bytes.
        declared: usize,
    },
    /// A single `Transfer-Encoding: chunked` header framed the body.
    Chunked,
    /// A declared framing existed but the body did not arrive whole; the
    /// response still carries the bytes that did arrive so observed usage
    /// can be billed while the reply is refused.
    Truncated,
    /// The transport could not prove a safe, unambiguous framing.
    Unusable,
}

/// One HTTP response returned by a transport.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpResponse {
    /// HTTP status code.
    pub status: u16,
    /// Response body bytes.
    pub body: Vec<u8>,
    /// Framing that proves the body arrived whole, when it was declared.
    pub framing: HttpBodyFraming,
}

/// Synchronous transport used by route clients.
pub trait HttpTransport: Send + Sync {
    /// Send one request and return the status and full body.
    fn send(&self, request: &HttpRequest<'_>) -> Result<HttpResponse>;
}

/// Direct loopback transport that never follows redirects or uses proxies.
#[derive(Clone, Copy, Debug, Default)]
pub struct BuiltinTransport;

impl HttpTransport for BuiltinTransport {
    fn send(&self, request: &HttpRequest<'_>) -> Result<HttpResponse> {
        ensure_request_size(request.body.len())?;
        if request.scheme == "https" {
            return Err(ContinuationError::runtime(HTTPS_TRANSPORT_REQUIRED_MESSAGE));
        }
        if request.scheme != "http" {
            return Err(ContinuationError::value(format!(
                "only direct loopback HTTP is supported, got {}://{}:{}",
                request.scheme, request.host, request.port
            )));
        }
        let Some(addresses) = loopback_addresses(request.host) else {
            return Err(ContinuationError::value(format!(
                "only direct loopback HTTP is supported, got {}://{}:{}",
                request.scheme, request.host, request.port
            )));
        };
        send_loopback_http(request, addresses)
    }
}

/// Reject request bodies larger than [`MAX_REQUEST_BYTES`] before transmission.
pub(crate) fn ensure_request_size(len: usize) -> Result<()> {
    if len > MAX_REQUEST_BYTES {
        return Err(ContinuationError::FileTooLarge(format!(
            "HTTP request body exceeds {MAX_REQUEST_BYTES} bytes"
        )));
    }
    Ok(())
}

/// Map the allowed loopback host spellings to their direct socket addresses.
fn loopback_addresses(host: &str) -> Option<&'static [IpAddr]> {
    const IPV4_LOOPBACK: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);
    const IPV6_LOOPBACK: IpAddr = IpAddr::V6(Ipv6Addr::LOCALHOST);
    const IPV4: [IpAddr; 1] = [IPV4_LOOPBACK];
    const IPV6: [IpAddr; 1] = [IPV6_LOOPBACK];
    const BOTH: [IpAddr; 2] = [IPV4_LOOPBACK, IPV6_LOOPBACK];
    match host {
        "127.0.0.1" => Some(&IPV4),
        "localhost" => Some(&BOTH),
        "[::1]" | "::1" => Some(&IPV6),
        _ => None,
    }
}

/// Validate and convert a positive finite timeout.
fn request_timeout(seconds: f64) -> Result<Duration> {
    if !seconds.is_finite() || seconds <= 0.0 {
        return Err(ContinuationError::value(
            "request timeout must be a positive finite number",
        ));
    }
    Duration::try_from_secs_f64(seconds.min(MAX_HTTP_TIMEOUT_SECONDS))
        .map_err(|_| ContinuationError::value("request timeout must be a positive finite number"))
}

/// Connect directly to one of the validated loopback addresses.
fn connect_loopback(addresses: &[IpAddr], port: u16, timeout: Duration) -> Result<TcpStream> {
    let mut last_error = None;
    for address in addresses {
        match TcpStream::connect_timeout(&SocketAddr::new(*address, port), timeout) {
            Ok(stream) => return Ok(stream),
            Err(error) => last_error = Some(error),
        }
    }
    let error = last_error.unwrap_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "no loopback address")
    });
    Err(error.into())
}

/// Send one HTTP/1.1 request directly to the loopback address.
fn send_loopback_http(request: &HttpRequest<'_>, addresses: &[IpAddr]) -> Result<HttpResponse> {
    ensure_request_size(request.body.len())?;
    let timeout = request_timeout(request.timeout_seconds)?;
    let mut stream = connect_loopback(addresses, request.port, timeout)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    let head = build_request_head(request)?;
    stream.write_all(head.as_bytes())?;
    stream.write_all(request.body)?;
    stream.flush()?;
    let response_bytes = read_bounded_response(stream, timeout)?;
    parse_response(&response_bytes)
}

/// Build the request line and headers for one loopback request.
fn build_request_head(request: &HttpRequest<'_>) -> Result<String> {
    if !request.path.starts_with('/') || contains_whitespace_or_control(request.path) {
        return Err(ContinuationError::value(
            "request path must start with '/' and contain no whitespace or control characters",
        ));
    }
    if request.host.is_empty()
        || request.host.chars().any(|character| {
            character.is_whitespace()
                || character.is_ascii_control()
                || matches!(character, '\\' | '/' | '@' | '?' | '#')
        })
    {
        return Err(ContinuationError::value("request host is invalid"));
    }
    let host = if request.host == "::1" {
        "[::1]"
    } else {
        request.host
    };
    let mut head = String::new();
    let _ = write!(head, "POST {} HTTP/1.1\r\n", request.path);
    let _ = write!(head, "Host: {host}:{}\r\n", request.port);
    head.push_str("Connection: close\r\n");
    for (name, value) in request.headers {
        if !is_header_name_token(name) {
            return Err(ContinuationError::value(
                "request header names must be RFC 9110 tokens",
            ));
        }
        if value.bytes().any(|byte| byte <= 0x1f || byte == 0x7f) {
            return Err(ContinuationError::value(
                "request header values must not contain control characters",
            ));
        }
        let lowered = name.to_ascii_lowercase();
        if matches!(
            lowered.as_str(),
            "host" | "content-length" | "transfer-encoding" | "connection"
        ) {
            return Err(ContinuationError::value(format!(
                "request header '{name}' is managed by the transport"
            )));
        }
        let _ = write!(head, "{name}: {value}\r\n");
    }
    let _ = write!(head, "Content-Length: {}\r\n\r\n", request.body.len());
    Ok(head)
}

/// Report whether text contains whitespace or an ASCII control character.
fn contains_whitespace_or_control(text: &str) -> bool {
    text.chars()
        .any(|character| character.is_whitespace() || character.is_ascii_control())
}

/// Validate an RFC 9110 token used as a header field name.
fn is_header_name_token(name: &str) -> bool {
    !name.is_empty() && name.bytes().all(is_tchar)
}

/// Report whether a byte is an RFC 9110 `tchar`.
fn is_tchar(byte: u8) -> bool {
    byte.is_ascii_alphanumeric()
        || matches!(
            byte,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

/// Read the full response with a hard byte cap and one wall-clock deadline.
fn read_bounded_response(mut stream: TcpStream, timeout: Duration) -> Result<Vec<u8>> {
    let deadline = Instant::now()
        .checked_add(timeout)
        .ok_or_else(|| ContinuationError::value("request timeout is too large"))?;
    let mut bytes = Vec::new();
    let mut buffer = [0_u8; READ_BUFFER_BYTES];
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(ContinuationError::runtime(
                "HTTP response read deadline exceeded",
            ));
        }
        stream.set_read_timeout(Some(remaining))?;
        let available = MAX_HTTP_RESPONSE_BYTES
            .saturating_add(1)
            .saturating_sub(bytes.len())
            .min(buffer.len());
        if available == 0 {
            return Err(ContinuationError::FileTooLarge(format!(
                "HTTP response exceeds {MAX_HTTP_RESPONSE_BYTES} bytes"
            )));
        }
        match stream.read(&mut buffer[..available]) {
            Ok(0) => break,
            Ok(count) => {
                bytes.extend_from_slice(&buffer[..count]);
                if bytes.len() > MAX_HTTP_RESPONSE_BYTES {
                    return Err(ContinuationError::FileTooLarge(format!(
                        "HTTP response exceeds {MAX_HTTP_RESPONSE_BYTES} bytes"
                    )));
                }
            }
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                return Err(ContinuationError::runtime(
                    "HTTP response read deadline exceeded",
                ));
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error.into()),
        }
    }
    Ok(bytes)
}

/// Parse a complete HTTP/1.1 response, including chunked bodies.
fn parse_response(bytes: &[u8]) -> Result<HttpResponse> {
    let Some(boundary) = find_boundary(bytes) else {
        return Err(ContinuationError::runtime(
            "invalid HTTP response: missing header terminator",
        ));
    };
    let head_bytes = bytes.get(..boundary).unwrap_or(&[]);
    let head_text = std::str::from_utf8(head_bytes)
        .map_err(|_| ContinuationError::runtime("invalid HTTP response: headers are not UTF-8"))?;
    let mut lines = head_text.split("\r\n");
    let status_line = lines
        .next()
        .ok_or_else(|| ContinuationError::runtime("invalid HTTP response: missing status line"))?;
    let Some((protocol, status_and_reason)) = status_line.split_once(' ') else {
        return Err(ContinuationError::runtime(
            "invalid HTTP response: malformed status line",
        ));
    };
    if protocol != "HTTP/1.1"
        || status_and_reason
            .bytes()
            .any(|byte| (byte < 0x20 && byte != b'\t') || byte == 0x7f)
    {
        return Err(ContinuationError::runtime(
            "invalid HTTP response: unsupported protocol",
        ));
    }
    let status_text = status_and_reason.get(..3).unwrap_or("");
    if status_text.len() != 3
        || !status_text.bytes().all(|byte| byte.is_ascii_digit())
        || status_and_reason
            .as_bytes()
            .get(3)
            .is_some_and(|byte| *byte != b' ')
    {
        return Err(ContinuationError::runtime(
            "invalid HTTP response: invalid status code",
        ));
    }
    let status = status_text
        .parse::<u16>()
        .ok()
        .filter(|status| (100..=599).contains(status))
        .ok_or_else(|| ContinuationError::runtime("invalid HTTP response: invalid status code"))?;
    let mut transfer_encodings: Vec<String> = Vec::new();
    let mut content_lengths: Vec<String> = Vec::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(ContinuationError::runtime(
                "invalid HTTP response: malformed header field",
            ));
        };
        if !is_header_name_token(name) {
            return Err(ContinuationError::runtime(
                "invalid HTTP response: malformed header name",
            ));
        }
        if value
            .bytes()
            .any(|byte| (byte < 0x20 && byte != b'\t') || byte == 0x7f)
        {
            return Err(ContinuationError::runtime(
                "invalid HTTP response: control in header value",
            ));
        }
        let lowered = name.to_ascii_lowercase();
        // HTTP field values permit optional leading and trailing space/tab.
        // Only those two bytes are framing whitespace; anything else stays
        // literal and is rejected by the token/grammar checks below.
        let trimmed = value.trim_matches(|character| character == ' ' || character == '\t');
        if lowered == "transfer-encoding" {
            transfer_encodings.push(trimmed.to_owned());
        } else if lowered == "content-length" {
            content_lengths.push(trimmed.to_owned());
        }
    }
    let framing = if !transfer_encodings.is_empty() {
        if !content_lengths.is_empty() || transfer_encodings.len() != 1 {
            return Err(ContinuationError::runtime(
                "invalid HTTP response: unusable body framing",
            ));
        }
        let encoding = transfer_encodings.first().map_or("", String::as_str);
        if !encoding.eq_ignore_ascii_case("chunked") {
            return Err(ContinuationError::runtime(
                "invalid HTTP response: unusable body framing",
            ));
        }
        HttpBodyFraming::Chunked
    } else if let Some(first) = content_lengths.first() {
        if content_lengths.iter().any(|value| value != first)
            || first.is_empty()
            || !first.bytes().all(|byte| byte.is_ascii_digit())
        {
            return Err(ContinuationError::runtime(
                "invalid HTTP response: unusable body framing",
            ));
        }
        let declared = first.parse::<usize>().map_err(|_| {
            ContinuationError::runtime("invalid HTTP response: unusable body framing")
        })?;
        HttpBodyFraming::ContentLength { declared }
    } else {
        HttpBodyFraming::Eof
    };
    let raw_body = bytes.get(boundary.saturating_add(4)..).unwrap_or(&[]);
    // An incomplete chunked body or a length that does not match the
    // received bytes keeps those bytes: the caller can still bill observed
    // usage while the framing metadata proves the body was not whole.
    let (body, framing) = if framing == HttpBodyFraming::Chunked {
        let (decoded, complete) = decode_chunked(raw_body);
        let proven = if complete {
            HttpBodyFraming::Chunked
        } else {
            HttpBodyFraming::Truncated
        };
        (decoded, proven)
    } else {
        (raw_body.to_vec(), framing)
    };
    Ok(HttpResponse {
        status,
        body,
        framing,
    })
}

/// Parse one complete HTTP/1.1 response, including declared framing.
///
/// Exposed for offline transport fixtures: the caller supplies the exact bytes
/// a server would send. Contradictory framing headers are refused before any
/// body content is accepted; an incomplete body is returned with
/// [`HttpBodyFraming::Truncated`] (or a mismatched declared length) so its
/// observed content can still be billed.
pub fn parse_http_response(bytes: &[u8]) -> Result<HttpResponse> {
    parse_response(bytes)
}

/// Find the header terminator sequence.
fn find_boundary(bytes: &[u8]) -> Option<usize> {
    bytes.windows(4).position(|window| window == b"\r\n\r\n")
}

/// Decode a chunked transfer-encoded body, keeping the bytes decoded so far.
///
/// Returns the decoded bytes and whether the chunked stream terminated
/// cleanly; a truncated or malformed stream keeps its partial payload for
/// billing instead of discarding it.
fn decode_chunked(data: &[u8]) -> (Vec<u8>, bool) {
    let mut out = Vec::new();
    let mut position = 0_usize;
    loop {
        let rest = data.get(position..).unwrap_or(&[]);
        let Some(line_end) = rest.windows(2).position(|window| window == b"\r\n") else {
            return (out, false);
        };
        let size_line = rest.get(..line_end).unwrap_or(&[]);
        let Ok(size_text) = std::str::from_utf8(size_line) else {
            return (out, false);
        };
        let size_token = size_text.split(';').next().unwrap_or("");
        if size_token.is_empty() || !size_token.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return (out, false);
        }
        let Ok(size) = usize::from_str_radix(size_token, 16) else {
            return (out, false);
        };
        let Some(next) = position
            .checked_add(line_end)
            .and_then(|value| value.checked_add(2))
        else {
            return (out, false);
        };
        position = next;
        if size == 0 {
            return (out, finish_chunked(data, position));
        }
        let Some(end) = position.checked_add(size) else {
            return (out, false);
        };
        // A chunk cut short keeps the bytes that did arrive so complete
        // lines inside the prefix can still be billed.
        let Some(chunk) = data.get(position..end) else {
            out.extend_from_slice(data.get(position..).unwrap_or(&[]));
            return (out, false);
        };
        out.extend_from_slice(chunk);
        let terminator = data.get(end..end.saturating_add(2)).unwrap_or(&[]);
        if terminator != b"\r\n" {
            return (out, false);
        }
        let Some(next) = end.checked_add(2) else {
            return (out, false);
        };
        position = next;
    }
}

/// Require a chunked stream to end with an empty or valid trailer terminator.
///
/// Returns whether the terminator (and any trailer) was well formed.
fn finish_chunked(data: &[u8], position: usize) -> bool {
    let Some(rest) = data.get(position..) else {
        return false;
    };
    if rest == b"\r\n" {
        return true;
    }
    let Some(terminator) = rest.windows(4).position(|window| window == b"\r\n\r\n") else {
        return false;
    };
    if terminator.saturating_add(4) != rest.len() {
        return false;
    }
    let Some(trailer_bytes) = rest.get(..terminator) else {
        return false;
    };
    let Ok(trailer_text) = std::str::from_utf8(trailer_bytes) else {
        return false;
    };
    if trailer_text.is_empty() {
        return false;
    }
    for line in trailer_text.split("\r\n") {
        let Some((name, value)) = line.split_once(':') else {
            return false;
        };
        if !is_header_name_token(name) || value.bytes().any(|byte| byte <= 0x1f || byte == 0x7f) {
            return false;
        }
    }
    true
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    fn request(headers: &BTreeMap<String, String>) -> HttpRequest<'_> {
        HttpRequest {
            scheme: "http",
            host: "127.0.0.1",
            port: 11_434,
            path: "/api/chat",
            headers,
            body: b"{}",
            timeout_seconds: 30.0,
        }
    }

    #[test]
    fn request_path_must_be_absolute_and_single_line() {
        let headers = BTreeMap::new();
        for path in [
            "api/chat",
            "/api chat",
            "/api\tchat",
            "/api\rchat",
            "/api\0chat",
        ] {
            let mut request = request(&headers);
            request.path = path;
            assert!(build_request_head(&request).is_err(), "{path:?}");
        }
        assert!(build_request_head(&request(&headers)).is_ok());
    }

    #[test]
    fn request_headers_enforce_tokens_controls_and_transport_ownership() {
        for (name, value) in [
            ("Bad Header", "value"),
            ("Bad\r\nName", "value"),
            ("X-Test", "bad\0value"),
            ("X-Test", "bad\rvalue"),
        ] {
            let headers = BTreeMap::from([(name.to_owned(), value.to_owned())]);
            assert!(build_request_head(&request(&headers)).is_err(), "{name:?}");
        }
        for managed in ["Host", "content-length", "Transfer-Encoding", "connection"] {
            let headers = BTreeMap::from([(managed.to_owned(), "caller".to_owned())]);
            assert!(build_request_head(&request(&headers)).is_err(), "{managed}");
        }
        let headers = BTreeMap::from([("Authorization".to_owned(), "Bearer token".to_owned())]);
        assert!(build_request_head(&request(&headers)).is_ok());
        let debug = format!("{:?}", request(&headers));
        assert!(debug.contains("Authorization"));
        assert!(!debug.contains("Bearer token"));
        assert!(!debug.contains("request body"));
    }

    #[test]
    fn response_headers_and_chunk_sizes_use_strict_grammars() {
        for raw in [
            &b"HTTP/1.2 200 OK\r\n\r\n"[..],
            b"HTTP/1.1 200 OK\r\nX-Test: bad\nvalue\r\n\r\n",
        ] {
            assert!(parse_http_response(raw).is_err(), "{raw:?}");
        }
        for raw in [
            &b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n+5\r\nhello\r\n0\r\n\r\n"[..],
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n 5\r\nhello\r\n0\r\n\r\n",
        ] {
            let response = parse_http_response(raw).expect("partial response");
            assert_eq!(response.framing, HttpBodyFraming::Truncated);
        }
    }

    #[test]
    fn response_rejects_transfer_encoding_with_content_length() {
        let raw =
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n0\r\n\r\n";
        assert!(parse_response(raw).is_err());
    }

    #[test]
    fn response_rejects_conflicting_content_lengths_and_inexact_bodies() {
        let conflict = b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\nx";
        assert!(parse_response(conflict).is_err());

        // A length that does not match the received body keeps the received
        // bytes so observed usage can be billed; the framing metadata still
        // proves the body was not whole.
        let short = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nx";
        let response = parse_response(short).expect("short body is kept");
        assert_eq!(response.body, b"x".to_vec());
        assert_eq!(
            response.framing,
            HttpBodyFraming::ContentLength { declared: 2 }
        );
        let long = b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\nxy";
        let response = parse_response(long).expect("long body is kept");
        assert_eq!(response.body, b"xy".to_vec());
        assert_eq!(
            response.framing,
            HttpBodyFraming::ContentLength { declared: 1 }
        );
        let exact = b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\nx";
        let response = parse_response(exact).expect("exact body");
        assert_eq!(response.body, b"x".to_vec());
        assert_eq!(
            response.framing,
            HttpBodyFraming::ContentLength { declared: 1 }
        );
    }

    #[test]
    fn chunked_response_requires_a_clean_terminator() {
        let valid = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nWiki\r\n5\r\npedia\r\n0\r\n\r\n";
        assert_eq!(
            parse_response(valid).expect("valid chunks").body,
            b"Wikipedia".to_vec()
        );
        // A cut or malformed terminator keeps the decoded bytes for billing
        // while the truncated framing proves the stream was not whole.
        let missing = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n";
        let response = parse_response(missing).expect("cut terminator keeps the body");
        assert_eq!(response.framing, HttpBodyFraming::Truncated);
        let trailing = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nWiki\r\n5\r\npedia\r\n0\r\n\r\njunk";
        let response = parse_response(trailing).expect("junk after the terminator is unproven");
        assert_eq!(response.framing, HttpBodyFraming::Truncated);
        assert_eq!(response.body, b"Wikipedia".to_vec());
        let trailer =
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nX-Checksum: abc\r\n\r\n";
        assert!(parse_response(trailer).is_ok());
        let invalid_trailer =
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nnot-a-header\r\n\r\n";
        let response = parse_response(invalid_trailer).expect("invalid trailer keeps the body");
        assert_eq!(response.framing, HttpBodyFraming::Truncated);
    }

    #[test]
    fn truncated_chunked_body_keeps_decoded_content_for_billing() {
        let mut cut = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
        // One complete chunk carrying the terminal SSE line, then the final
        // zero chunk cut before its terminator: the decoded prefix survives.
        cut.extend_from_slice(b"d\r\ndata: [DONE]\n\r\n0");
        let response = parse_response(&cut).expect("cut chunked stream keeps its prefix");
        assert_eq!(response.body, b"data: [DONE]\n".to_vec());
        assert_eq!(response.framing, HttpBodyFraming::Truncated);
    }

    #[test]
    fn chunk_cut_mid_data_keeps_the_arrived_prefix() {
        let mut cut = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
        // A chunk declared longer than the bytes that arrived keeps the
        // prefix that did arrive so complete lines can still be billed.
        cut.extend_from_slice(b"5\r\nhel");
        let response = parse_response(&cut).expect("cut chunk keeps its prefix");
        assert_eq!(response.body, b"hel".to_vec());
        assert_eq!(response.framing, HttpBodyFraming::Truncated);
    }

    #[test]
    fn content_length_whitespace_and_duplicates_are_normalized() {
        let padded = b"HTTP/1.1 200 OK\r\nContent-Length: \t5 \t\r\n\r\nhello";
        let response = parse_http_response(padded).expect("padded length");
        assert_eq!(response.body, b"hello".to_vec());
        assert_eq!(
            response.framing,
            HttpBodyFraming::ContentLength { declared: 5 }
        );

        let duplicate = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nContent-Length:\t5 \r\n\r\nhello";
        let response = parse_http_response(duplicate).expect("equal duplicates");
        assert_eq!(
            response.framing,
            HttpBodyFraming::ContentLength { declared: 5 }
        );
    }

    #[test]
    fn unusable_body_framing_is_refused() {
        let cases: [&[u8]; 9] = [
            &b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nContent-Length: 6\r\n\r\nhello"[..],
            b"HTTP/1.1 200 OK\r\nContent-Length: many\r\n\r\nhello",
            b"HTTP/1.1 200 OK\r\nContent-Length: 5.0\r\n\r\nhello",
            b"HTTP/1.1 200 OK\r\nContent-Length: \r\n\r\nhello",
            b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nContent-Length: 5\r\n\r\nhello",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n0\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip, chunked\r\n\r\n0\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip\r\n\r\nhello",
        ];
        for raw in cases {
            assert!(parse_http_response(raw).is_err(), "{raw:?}");
        }
    }

    #[test]
    fn chunked_framing_is_reported_and_case_insensitive() {
        let raw = b"HTTP/1.1 200 OK\r\ntransfer-encoding: Chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n";
        let response = parse_http_response(raw).expect("chunked");
        assert_eq!(response.body, b"hello".to_vec());
        assert_eq!(response.framing, HttpBodyFraming::Chunked);
        let eof = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\nhello";
        assert_eq!(
            parse_http_response(eof).expect("eof").framing,
            HttpBodyFraming::Eof
        );
    }

    #[test]
    fn request_timeout_is_capped() {
        assert_eq!(
            request_timeout(10_000.0).expect("capped timeout"),
            Duration::from_secs(3600)
        );
    }

    #[test]
    fn final_chunked_framing_wait_counts_toward_the_deadline() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("listener");
        let address = listener.local_addr().expect("address");
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n",
                )
                .expect("write");
            stream.flush().expect("flush");
            std::thread::sleep(Duration::from_millis(500));
        });
        let stream = TcpStream::connect(address).expect("client");
        let started = Instant::now();
        let error = read_bounded_response(stream, Duration::from_millis(50))
            .expect_err("final framing wait must count toward the deadline");
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(error.to_string().contains("deadline"));
        server.join().expect("server");
    }

    #[test]
    fn response_read_enforces_total_wall_clock_deadline() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("listener");
        let address = listener.local_addr().expect("address");
        let server = std::thread::spawn(move || {
            let (_stream, _) = listener.accept().expect("accept");
            std::thread::sleep(Duration::from_millis(500));
        });
        let stream = TcpStream::connect(address).expect("client");
        let started = Instant::now();
        let error = read_bounded_response(stream, Duration::from_millis(50))
            .expect_err("read must time out");
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(error.to_string().contains("deadline"));
        server.join().expect("server");
    }
}
