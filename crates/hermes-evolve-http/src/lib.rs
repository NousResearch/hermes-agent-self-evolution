//! Blocking HTTP implementations for chat completions and HTTPS transports.
//!
//! Both implementations use direct connections, refuse redirects, apply bounded
//! timeouts, and use the platform trust store for TLS certificate verification.

#![forbid(unsafe_code)]

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::Arc;
use std::time::Duration;

use ureq::config::Config;
use ureq::http::Uri;
use ureq::tls::{TlsConfig, TlsProvider};
use ureq::unversioned::resolver::{DefaultResolver, ResolvedSocketAddrs, Resolver};
use ureq::unversioned::transport::{DefaultConnector, NextTimeout};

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
    require_public_ip: bool,
) -> ureq::Agent {
    let config = ureq::Agent::config_builder()
        .tls_config(tls_config.clone())
        .http_status_as_error(false)
        .https_only(https_only)
        .proxy(None)
        .max_redirects(0)
        .redirect_auth_headers(ureq::config::RedirectAuthHeaders::Never)
        .timeout_global(Some(timeout))
        .timeout_connect(Some(timeout))
        .timeout_recv_body(Some(timeout))
        .build();
    ureq::Agent::with_parts(
        config,
        DefaultConnector::default(),
        FilteringResolver {
            require_public_ip,
            inner: DefaultResolver::default(),
        },
    )
}

/// Report whether an address is globally routable and safe to contact remotely.
pub(crate) fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(address) => is_public_ipv4(address),
        IpAddr::V6(address) => {
            if let Some(mapped) = address.to_ipv4_mapped() {
                return is_public_ipv4(mapped);
            }
            is_public_ipv6(address)
        }
    }
}

/// Reject IPv4 special-purpose, private, shared, documentation, and reserved ranges.
fn is_public_ipv4(address: Ipv4Addr) -> bool {
    if address.is_unspecified()
        || address.is_loopback()
        || address.is_private()
        || address.is_link_local()
        || address.is_broadcast()
        || address.is_documentation()
        || address.is_multicast()
    {
        return false;
    }
    let [first, second, third, _] = address.octets();
    if first == 0 || first >= 224 {
        return false;
    }
    if first == 100 && (64..=127).contains(&second) {
        return false;
    }
    if first == 192 && second == 0 && third == 0 {
        return false;
    }
    if first == 192 && second == 88 && third == 99 {
        return false;
    }
    if first == 198 && matches!(second, 18 | 19) {
        return false;
    }
    true
}

/// Allow only global unicast IPv6 addresses that are not special-purpose ranges.
fn is_public_ipv6(address: Ipv6Addr) -> bool {
    if let Some(mapped) = address.to_ipv4_mapped() {
        return is_public_ipv4(mapped);
    }

    let segments = address.segments();
    if (segments[0] & 0xe000) != 0x2000 {
        return false;
    }
    if segments[0] == 0x2001 {
        if segments[1] == 0x0000 || segments[1] == 0x0db8 || (segments[1] & 0xfff0) == 0x0010 {
            return false;
        }
        if segments[1] == 0x0002 && segments[2] == 0x0000 {
            return false;
        }
    }
    if segments[0] == 0x2002 {
        return false;
    }
    if segments[0] == 0x3fff && (segments[1] & 0xf000) == 0 {
        return false;
    }
    true
}

/// Allow only loopback and private addresses for explicitly local endpoints.
fn is_local_endpoint_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(address) => address.is_loopback() || address.is_private(),
        IpAddr::V6(address) => {
            if let Some(mapped) = address.to_ipv4_mapped() {
                return mapped.is_loopback() || mapped.is_private();
            }
            address.is_loopback() || (address.octets()[0] & 0xfe) == 0xfc
        }
    }
}

/// Resolver that filters every DNS answer before ureq can connect.
#[derive(Debug)]
struct FilteringResolver {
    require_public_ip: bool,
    inner: DefaultResolver,
}

impl FilteringResolver {
    fn permits(&self, ip: IpAddr) -> bool {
        if self.require_public_ip {
            is_public_ip(ip)
        } else {
            is_local_endpoint_ip(ip)
        }
    }
}

impl Resolver for FilteringResolver {
    fn resolve(
        &self,
        uri: &Uri,
        config: &Config,
        timeout: NextTimeout,
    ) -> std::result::Result<ResolvedSocketAddrs, ureq::Error> {
        let addresses = self.inner.resolve(uri, config, timeout)?;
        let mut allowed = <Self as Resolver>::empty(self);
        for address in addresses.iter().copied() {
            if self.permits(address.ip()) {
                allowed.push(address);
            }
        }
        if allowed.is_empty() {
            Err(ureq::Error::HostNotFound)
        } else {
            Ok(allowed)
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    fn ip(raw: &str) -> IpAddr {
        raw.parse().expect("test IP address")
    }

    #[test]
    fn public_address_filter_rejects_special_ranges_and_mapped_private_ips() {
        for raw in [
            "127.0.0.1",
            "10.0.0.1",
            "172.16.0.1",
            "192.168.0.1",
            "169.254.169.254",
            "0.0.0.0",
            "100.64.0.1",
            "192.0.2.1",
            "198.51.100.1",
            "203.0.113.1",
            "198.18.0.1",
            "224.0.0.1",
            "240.0.0.1",
            "255.255.255.255",
            "::1",
            "::",
            "fe80::1",
            "fc00::1",
            "fec0::1",
            "ff02::1",
            "5f00::1",
            "4000::1",
            "2001:db8::1",
            "2002::1",
            "2001::1",
            "2001:2::1",
            "2001:10::1",
            "3fff::1",
            "64:ff9b::8.8.8.8",
            "::ffff:169.254.169.254",
            "::127.0.0.1",
        ] {
            assert!(!is_public_ip(ip(raw)), "{raw}");
        }
        for raw in [
            "8.8.8.8",
            "1.1.1.1",
            "2606:4700:4700::1111",
            "2001:4860:4860::8888",
            "::ffff:8.8.8.8",
        ] {
            assert!(is_public_ip(ip(raw)), "{raw}");
        }
    }

    #[test]
    fn dns_answer_filter_rejects_non_global_unicast_ipv6() {
        let resolver = FilteringResolver {
            require_public_ip: true,
            inner: DefaultResolver::default(),
        };
        for raw in [
            "fec0::1",
            "5f00::1",
            "4000::1",
            "2001:2::1",
            "2001:10::1",
            "3fff::1",
        ] {
            assert!(!is_public_ip(ip(raw)), "{raw}");
            assert!(!resolver.permits(ip(raw)), "{raw}");
        }
        for raw in ["2606:4700:4700::1111", "2001:4860:4860::8888"] {
            assert!(is_public_ip(ip(raw)), "{raw}");
            assert!(resolver.permits(ip(raw)), "{raw}");
        }
    }

    #[test]
    fn local_filter_allows_loopback_and_private_but_not_metadata_ranges() {
        for raw in ["127.0.0.1", "10.0.0.1", "172.16.0.1", "192.168.0.1", "::1"] {
            assert!(is_local_endpoint_ip(ip(raw)), "{raw}");
        }
        for raw in [
            "169.254.169.254",
            "0.0.0.0",
            "8.8.8.8",
            "::ffff:169.254.169.254",
        ] {
            assert!(!is_local_endpoint_ip(ip(raw)), "{raw}");
        }
    }
}
