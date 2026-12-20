//! Blocking HTTP implementations for chat completions and HTTPS transports.
//!
//! Both implementations use direct connections, refuse redirects, apply bounded
//! timeouts, and use the platform trust store for TLS certificate verification.

#![forbid(unsafe_code)]

use std::sync::Arc;
use std::time::Duration;

use ureq::tls::{TlsConfig, TlsProvider};

pub mod llm;
pub mod transport;

pub use llm::HttpLlmClient;
pub use transport::HttpsTransport;

pub(crate) fn native_tls_config() -> std::io::Result<TlsConfig> {
    let loaded = rustls_native_certs::load_native_certs();
    if loaded.certs.is_empty() {
        return Err(std::io::Error::other("the platform trust store is empty"));
    }
    let owned: Vec<ureq::tls::Certificate<'static>> = loaded
        .certs
        .iter()
        .map(|certificate| ureq::tls::Certificate::from_der(certificate.as_ref()).to_owned())
        .collect();

    // Keep the explicit provider local to this configuration; no process-wide default is needed.
    #[allow(deprecated)]
    let provider = rustls::crypto::ring::default_provider();

    Ok(TlsConfig::builder()
        .provider(TlsProvider::Rustls)
        .root_certs(ureq::tls::RootCerts::new_with_certs(&owned))
        .unversioned_rustls_crypto_provider(Arc::new(provider))
        .build())
}

pub(crate) fn build_agent(
    tls_config: &TlsConfig,
    timeout: Duration,
    https_only: bool,
) -> ureq::Agent {
    ureq::Agent::new_with_config(
        ureq::Agent::config_builder()
            .tls_config(tls_config.clone())
            .http_status_as_error(false)
            .https_only(https_only)
            .proxy(None)
            .max_redirects(0)
            .redirect_auth_headers(ureq::config::RedirectAuthHeaders::Never)
            .timeout_global(Some(timeout))
            .timeout_connect(Some(timeout))
            .timeout_recv_body(Some(timeout))
            .build(),
    )
}
