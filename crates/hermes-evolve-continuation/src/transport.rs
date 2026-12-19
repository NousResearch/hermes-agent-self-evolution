//! Direct HTTP transport for route clients.
//!
//! The built-in transport connects directly to the loopback Ollama endpoint
//! over plain HTTP (`127.0.0.1`, `localhost`, or `[::1]`), ignores proxy
//! settings, and never follows redirects. It intentionally links no TLS stack:
//! remote HTTPS endpoints such as the Nous route require an HTTPS `Transport`
//! implementation supplied by the caller.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream};
use std::time::Duration;

use crate::error::{ContinuationError, Result};

/// Maximum request body size accepted before transmission.
pub const MAX_REQUEST_BYTES: usize = 4 * 1024 * 1024;
/// Maximum response body size accepted by the transport.
pub const MAX_HTTP_RESPONSE_BYTES: usize = 64 * 1024 * 1024;
/// Explicit error for remote HTTPS endpoints reached through the loopback transport.
pub(crate) const HTTPS_TRANSPORT_REQUIRED_MESSAGE: &str = "remote HTTPS endpoints require an HTTPS Transport implementation supplied by the caller \
     (BuiltinTransport is loopback-only for Ollama and no TLS crate is linked)";

/// One HTTP request sent to an inference route.
#[derive(Clone, Debug)]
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

/// One HTTP response returned by a transport.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpResponse {
    /// HTTP status code.
    pub status: u16,
    /// Response body bytes.
    pub body: Vec<u8>,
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
    Duration::try_from_secs_f64(seconds)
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
    let response_bytes = read_bounded_response(stream)?;
    parse_response(&response_bytes)
}

/// Build the request line and headers for one loopback request.
fn build_request_head(request: &HttpRequest<'_>) -> Result<String> {
    if has_line_break(request.path) {
        return Err(ContinuationError::value(
            "request path must not contain line breaks",
        ));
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
        if has_line_break(name) || has_line_break(value) {
            return Err(ContinuationError::value(
                "request headers must not contain line breaks",
            ));
        }
        let _ = write!(head, "{name}: {value}\r\n");
    }
    let _ = write!(head, "Content-Length: {}\r\n\r\n", request.body.len());
    Ok(head)
}

/// Reports whether text contains a carriage return or line feed.
fn has_line_break(text: &str) -> bool {
    text.chars()
        .any(|character| character == '\r' || character == '\n')
}

/// Read the full response with a hard byte cap.
fn read_bounded_response(stream: TcpStream) -> Result<Vec<u8>> {
    let limit = u64::try_from(MAX_HTTP_RESPONSE_BYTES).unwrap_or(u64::MAX);
    let mut limited = stream.take(limit.saturating_add(1));
    let mut bytes = Vec::new();
    limited.read_to_end(&mut bytes)?;
    if bytes.len() > MAX_HTTP_RESPONSE_BYTES {
        return Err(ContinuationError::FileTooLarge(format!(
            "HTTP response exceeds {MAX_HTTP_RESPONSE_BYTES} bytes"
        )));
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
    let mut status_parts = status_line.split_whitespace();
    let protocol = status_parts.next().unwrap_or("");
    if !protocol.starts_with("HTTP/") {
        return Err(ContinuationError::runtime(
            "invalid HTTP response: unsupported protocol",
        ));
    }
    let status = status_parts
        .next()
        .and_then(|text| text.parse::<u16>().ok())
        .ok_or_else(|| ContinuationError::runtime("invalid HTTP response: invalid status code"))?;
    let mut chunked = false;
    let mut content_length: Option<usize> = None;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        let lowered = name.trim().to_ascii_lowercase();
        let trimmed = value.trim();
        if lowered == "transfer-encoding" && trimmed.to_ascii_lowercase().contains("chunked") {
            chunked = true;
        } else if lowered == "content-length" {
            content_length = trimmed.parse::<usize>().ok();
        }
    }
    let raw_body = bytes.get(boundary.saturating_add(4)..).unwrap_or(&[]);
    let body = if chunked {
        decode_chunked(raw_body)?
    } else if let Some(length) = content_length {
        let Some(truncated) = raw_body.get(..length) else {
            return Err(ContinuationError::runtime(
                "invalid HTTP response: incomplete body",
            ));
        };
        truncated.to_vec()
    } else {
        raw_body.to_vec()
    };
    Ok(HttpResponse { status, body })
}

/// Find the header terminator sequence.
fn find_boundary(bytes: &[u8]) -> Option<usize> {
    bytes.windows(4).position(|window| window == b"\r\n\r\n")
}

/// Decode a chunked transfer-encoded body.
fn decode_chunked(data: &[u8]) -> Result<Vec<u8>> {
    let invalid = || ContinuationError::runtime("invalid HTTP response: malformed chunked body");
    let mut out = Vec::new();
    let mut position = 0_usize;
    loop {
        let rest = data.get(position..).unwrap_or(&[]);
        let Some(line_end) = rest.windows(2).position(|window| window == b"\r\n") else {
            return Err(invalid());
        };
        let size_line = rest.get(..line_end).unwrap_or(&[]);
        let size_text = std::str::from_utf8(size_line).map_err(|_| invalid())?;
        let size_token = size_text.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_token, 16).map_err(|_| invalid())?;
        position = position
            .checked_add(line_end)
            .and_then(|value| value.checked_add(2))
            .ok_or_else(invalid)?;
        if size == 0 {
            break;
        }
        let end = position.checked_add(size).ok_or_else(invalid)?;
        let chunk = data.get(position..end).ok_or_else(invalid)?;
        out.extend_from_slice(chunk);
        let terminator = data.get(end..end.saturating_add(2)).unwrap_or(&[]);
        if terminator != b"\r\n" {
            return Err(invalid());
        }
        position = end.checked_add(2).ok_or_else(invalid)?;
    }
    Ok(out)
}
