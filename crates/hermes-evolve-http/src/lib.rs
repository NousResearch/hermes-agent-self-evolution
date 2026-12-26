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

use hermes_evolve_lm::roles::{IPV6_CLOUD_METADATA, is_loopback_only_hostname};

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
    allow_private_hosts: Arc<[String]>,
    loopback_only: bool,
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
            allow_private_hosts,
            loopback_only,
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
            if address == IPV6_CLOUD_METADATA {
                return false;
            }
            if let Some(mapped) = address.to_ipv4_mapped() {
                return mapped.is_loopback() || mapped.is_private();
            }
            address.is_loopback() || (address.octets()[0] & 0xfe) == 0xfc
        }
    }
}

/// Addresses an explicitly allowlisted private host may resolve to.
///
/// Only RFC1918 and IPv6 unique-local space is permitted: loopback
/// (`127.0.0.0/8`, `::1`), link-local (`169.254.0.0/16`, `fe80::/10`), and the
/// cloud metadata endpoints (`169.254.169.254`, `fd00:ec2::254`) stay strictly
/// refused even for listed hosts, so an allowlist entry can never be turned
/// into an SSRF probe of local services.
fn is_allowlisted_private_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(address) => address.is_private(),
        IpAddr::V6(address) => {
            if let Some(mapped) = address.to_ipv4_mapped() {
                return mapped.is_private();
            }
            (address.octets()[0] & 0xfe) == 0xfc && address != IPV6_CLOUD_METADATA
        }
    }
}

/// Outcome of filtering one resolved address set.
#[derive(Debug, PartialEq, Eq)]
enum Resolution {
    /// At least one address passed the policy.
    Allowed(Vec<std::net::SocketAddr>),
    /// DNS returned no answers at all.
    NoAnswers,
    /// DNS answered but every address was refused by endpoint policy.
    Refused,
}

/// Resolver that filters every DNS answer before ureq can connect.
#[derive(Debug)]
struct FilteringResolver {
    require_public_ip: bool,
    allow_private_hosts: Arc<[String]>,
    loopback_only: bool,
    inner: DefaultResolver,
}

impl FilteringResolver {
    /// Exact match of the resolved host against one allowlisted entry.
    ///
    /// DNS hostnames are case-insensitive; the allowlist is validated to
    /// lowercase ASCII, so the comparison stays an exact string match with no
    /// wildcard or suffix behavior.
    fn lists(&self, host: &str) -> bool {
        let host = host.to_ascii_lowercase();
        self.allow_private_hosts.contains(&host)
    }

    fn permits(&self, host: &str, ip: IpAddr) -> bool {
        if self.loopback_only || is_loopback_only_hostname(host) {
            return match ip {
                IpAddr::V4(address) => address.is_loopback(),
                IpAddr::V6(address) => {
                    address.is_loopback()
                        || address
                            .to_ipv4_mapped()
                            .is_some_and(|mapped| mapped.is_loopback())
                }
            };
        }
        let base = if self.require_public_ip {
            is_public_ip(ip)
        } else {
            is_local_endpoint_ip(ip)
        };
        base || (self.lists(host) && is_allowlisted_private_ip(ip))
    }

    /// Apply the address policy to one resolved set, deterministically.
    fn filter_addresses(&self, host: &str, addresses: &[std::net::SocketAddr]) -> Resolution {
        let mut allowed = Vec::new();
        for address in addresses {
            if self.permits(host, address.ip()) {
                allowed.push(*address);
            }
        }
        if !allowed.is_empty() {
            Resolution::Allowed(allowed)
        } else if addresses.is_empty() {
            Resolution::NoAnswers
        } else {
            Resolution::Refused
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
        let host = uri.host().unwrap_or_default().to_ascii_lowercase();
        let addresses = self.inner.resolve(uri, config, timeout)?;
        let filtered: Vec<std::net::SocketAddr> = addresses.iter().copied().collect();
        let mut allowed = <Self as Resolver>::empty(self);
        match self.filter_addresses(&host, &filtered) {
            Resolution::Allowed(permitted) => {
                for address in permitted {
                    allowed.push(address);
                }
                Ok(allowed)
            }
            Resolution::NoAnswers => Err(ureq::Error::HostNotFound),
            // Every DNS answer was blocked by policy: surface a distinct,
            // non-retryable permission refusal instead of a host-not-found
            // transport error that would be replayed.
            Resolution::Refused => Err(policy_refused(&host)),
        }
    }
}

/// Build the transport error signalling an endpoint-policy refusal.
fn policy_refused(host: &str) -> ureq::Error {
    ureq::Error::Io(std::io::Error::new(
        std::io::ErrorKind::PermissionDenied,
        format!("endpoint policy refused every resolved address of {host}"),
    ))
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use std::net::SocketAddr;

    fn ip(raw: &str) -> IpAddr {
        raw.parse().expect("test IP address")
    }

    fn resolver(require_public_ip: bool, allow_private_hosts: &[&str]) -> FilteringResolver {
        FilteringResolver {
            require_public_ip,
            allow_private_hosts: Arc::from(
                allow_private_hosts
                    .iter()
                    .map(|host| (*host).to_owned())
                    .collect::<Vec<_>>(),
            ),
            loopback_only: false,
            inner: DefaultResolver::default(),
        }
    }

    fn socket(raw: &str) -> SocketAddr {
        SocketAddr::new(ip(raw), 443)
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
            "64:ff9b:1::1",
            "::ffff:0:0:0",
            "::ffff:0:0:1",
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
        let subject = resolver(true, &[]);
        for raw in [
            "fec0::1",
            "5f00::1",
            "4000::1",
            "2001:2::1",
            "2001:10::1",
            "3fff::1",
        ] {
            assert!(!is_public_ip(ip(raw)), "{raw}");
            assert!(!subject.permits("api.example.com", ip(raw)), "{raw}");
        }
        for raw in ["2606:4700:4700::1111", "2001:4860:4860::8888"] {
            assert!(is_public_ip(ip(raw)), "{raw}");
            assert!(subject.permits("api.example.com", ip(raw)), "{raw}");
        }
    }

    #[test]
    fn local_filter_allows_loopback_and_private_but_not_metadata_ranges() {
        for raw in [
            "127.0.0.1",
            "10.0.0.1",
            "172.16.0.1",
            "192.168.0.1",
            "::1",
            "fd12:3456:789a::1",
        ] {
            assert!(is_local_endpoint_ip(ip(raw)), "{raw}");
        }
        for raw in [
            "169.254.169.254",
            "0.0.0.0",
            "8.8.8.8",
            "fd00:ec2::254",
            "::ffff:169.254.169.254",
        ] {
            assert!(!is_local_endpoint_ip(ip(raw)), "{raw}");
        }
    }

    #[test]
    fn localhost_names_accept_only_loopback_answers() {
        let subject = resolver(false, &["worker.localhost"]);
        for host in [
            "localhost",
            "LOCALHOST.",
            "localhost.localdomain",
            "worker.localhost",
        ] {
            for raw in ["127.0.0.1", "127.0.0.8", "::1", "::ffff:127.0.0.1"] {
                assert!(subject.permits(host, ip(raw)), "{host} at {raw}");
            }
            for raw in [
                "10.0.0.1",
                "192.168.0.1",
                "8.8.8.8",
                "fd12:3456:789a::1",
                "fd00:ec2::254",
            ] {
                assert!(!subject.permits(host, ip(raw)), "{host} at {raw}");
            }
        }
        assert_eq!(
            subject.filter_addresses("worker.localhost", &[socket("10.0.0.1")]),
            Resolution::Refused
        );
    }

    #[test]
    fn allowlisted_host_resolves_private_but_not_loopback_or_metadata() {
        let host = "mad-router.mad-proxy.svc.cluster.local";
        let listed = resolver(true, &[host]);

        // A listed host resolving to an RFC1918 address is allowed.
        assert!(
            listed.permits(host, ip("10.96.0.10")),
            "listed at 10.96.0.10"
        );
        assert!(
            listed.permits(host, ip("::ffff:10.96.0.10")),
            "listed at mapped 10.96.0.10"
        );

        // The same listed host stays refused at loopback, link-local, and
        // cloud metadata addresses, IPv4 and IPv6 alike.
        for raw in [
            "127.0.0.1",
            "127.0.0.8",
            "::1",
            "169.254.0.10",
            "169.254.169.254",
            "fe80::1",
            "fd00:ec2::254",
            "::ffff:127.0.0.1",
            "::ffff:169.254.169.254",
        ] {
            assert!(!listed.permits(host, ip(raw)), "listed host at {raw}");
            assert!(!is_allowlisted_private_ip(ip(raw)), "{raw}");
        }

        // Public answers keep working for the listed host.
        assert!(listed.permits(host, ip("8.8.8.8")));

        // Matching is exact: suffix look-alikes of the listed host gain
        // nothing from the allowlist.
        for other in [
            "evil.mad-proxy.svc.cluster.local",
            "mad-router.mad-proxy.svc.cluster.loca",
            "mad-router.mad-proxy.svc.cluster.local.",
        ] {
            assert!(
                !listed.permits(other, ip("10.96.0.10")),
                "unlisted look-alike {other}"
            );
        }

        // Unlisted hosts gain nothing from the allowlist.
        let unlisted = resolver(true, &["other.internal"]);
        assert!(
            !unlisted.permits(host, ip("10.96.0.10")),
            "unlisted host at 10.96.0.10"
        );
    }

    #[test]
    fn allowlisted_private_space_excludes_only_metadata_ula() {
        for raw in [
            "10.0.0.1",
            "172.16.0.1",
            "192.168.0.1",
            "fd12:3456:789a::1",
            "fc00::1",
        ] {
            assert!(is_allowlisted_private_ip(ip(raw)), "{raw}");
        }
        for raw in [
            "127.0.0.1",
            "169.254.1.1",
            "169.254.169.254",
            "::1",
            "fe80::1",
            "fd00:ec2::254",
            "8.8.8.8",
            "::ffff:169.254.169.254",
        ] {
            assert!(!is_allowlisted_private_ip(ip(raw)), "{raw}");
        }
    }

    #[test]
    fn refused_answers_surface_as_policy_not_host_not_found() {
        let host = "mad-router.mad-proxy.svc.cluster.local";
        let unlisted = resolver(true, &["other.internal"]);

        // An unlisted host at a private address is refused by policy.
        assert_eq!(
            unlisted.filter_addresses(host, &[socket("10.96.0.10")]),
            Resolution::Refused
        );
        // A listed host at the same address is allowed through.
        let listed = resolver(true, &[host]);
        assert_eq!(
            listed.filter_addresses(host, &[socket("10.96.0.10")]),
            Resolution::Allowed(vec![socket("10.96.0.10")])
        );
        // Mixed answers keep the permitted subset.
        assert_eq!(
            listed.filter_addresses(
                host,
                &[
                    socket("10.96.0.10"),
                    socket("169.254.169.254"),
                    socket("8.8.8.8")
                ]
            ),
            Resolution::Allowed(vec![socket("10.96.0.10"), socket("8.8.8.8")])
        );
        // No DNS answers at all stays a plain host-not-found outcome.
        assert_eq!(unlisted.filter_addresses(host, &[]), Resolution::NoAnswers);

        // The refusal error is the permission-denied marker the transport
        // layer classifies as a distinct, non-retryable policy failure.
        let error = policy_refused(host);
        assert!(matches!(
            error,
            ureq::Error::Io(ref io) if io.kind() == std::io::ErrorKind::PermissionDenied
        ));
    }
}
