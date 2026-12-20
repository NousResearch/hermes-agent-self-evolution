//! HTTPS implementation of the continuation transport contract.

use std::fmt;
use std::net::Ipv6Addr;
use std::time::Duration;

use hermes_evolve_continuation::error::ContinuationError;
use hermes_evolve_continuation::transport::{
    HttpRequest, HttpResponse, HttpTransport, MAX_HTTP_RESPONSE_BYTES, MAX_REQUEST_BYTES,
};
use ureq::tls::TlsConfig;

use crate::{build_agent, native_tls_config};

const MAX_TIMEOUT_SECONDS: f64 = 3600.0;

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
        let agent = build_agent(&self.tls_config, timeout, true);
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
        if !request.path.starts_with('/')
            || request
                .path
                .chars()
                .any(|character| character.is_whitespace() || character.is_ascii_control())
        {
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
    if let Some(bracketed) = host.strip_prefix('[') {
        let address = bracketed.strip_suffix(']').ok_or_else(invalid_target)?;
        address.parse::<Ipv6Addr>().map_err(|_| invalid_target())?;
        return Ok(host.to_owned());
    }
    if host.contains(':') {
        host.parse::<Ipv6Addr>().map_err(|_| invalid_target())?;
        return Ok(format!("[{host}]"));
    }
    Ok(host.to_owned())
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
