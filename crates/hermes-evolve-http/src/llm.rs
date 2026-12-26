//! Blocking chat-completions client with bounded responses and retries.

use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

use hermes_evolve_lm::budget::{MAX_NUM_RETRIES, UsageSnapshot, validate_timeout_seconds};
use hermes_evolve_lm::client::{ChatMessage, LlmClient, LlmRequest, LlmResponse};
use hermes_evolve_lm::roles::{
    Endpoint, LOCAL_PLACEHOLDER_KEY, RoleBinding, is_loopback_only_hostname,
};
use hermes_evolve_lm::{LmError, Result};
use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

use crate::{build_agent, native_tls_config};

const MAX_RESPONSE_BYTES: u64 = 8 * 1024 * 1024;
const MAX_REQUEST_BYTES: usize = 4 * 1024 * 1024;
const RETRY_BASE_MILLIS: u64 = 50;
const RETRY_MAX_MILLIS: u64 = 2_000;

/// A direct HTTP client bound to one validated endpoint and resolved credential.
pub struct HttpLlmClient {
    agent: ureq::Agent,
    url: String,
    host: String,
    api_key: Zeroizing<String>,
    timeout_seconds: f64,
    total_timeout: Duration,
    num_retries: u32,
}

impl HttpLlmClient {
    /// Build a client from a role binding without consulting the process environment.
    pub fn from_binding(binding: &RoleBinding) -> Result<Self> {
        let configured = binding.endpoint.as_ref().ok_or_else(|| {
            LmError::Config("an explicit endpoint is required for the HTTP client".to_owned())
        })?;
        let endpoint = Endpoint::with_private_hosts(
            configured.api_base(),
            configured.api_key_env(),
            configured.allow_remote(),
            configured.allow_private_hosts(),
        )?;
        let timeout_seconds = validate_timeout_seconds(binding.timeout_seconds)?;
        if binding.num_retries > MAX_NUM_RETRIES {
            return Err(LmError::Config(format!(
                "retries must be an integer in [0, {MAX_NUM_RETRIES}]"
            )));
        }
        let timeout = Duration::try_from_secs_f64(timeout_seconds)
            .map_err(|_| LmError::Config("invalid request timeout".to_owned()))?;
        let uri: ureq::http::Uri = endpoint
            .api_base()
            .parse()
            .map_err(|_| LmError::Config("endpoint URL could not be parsed".to_owned()))?;
        if endpoint.api_base().contains('@') {
            return Err(LmError::Config(
                "endpoint URL must not embed credentials".to_owned(),
            ));
        }
        if uri.query().is_some()
            || endpoint.api_base().contains('?')
            || endpoint.api_base().contains('#')
        {
            return Err(LmError::Config(
                "endpoint URL must not contain a query string or fragment".to_owned(),
            ));
        }
        let (https_only, require_public_ip) =
            transport_policy(uri.scheme_str(), endpoint.is_local())?;
        let host = uri
            .authority()
            .map(|authority| authority.host().to_owned())
            .filter(|host| !host.is_empty())
            .ok_or_else(|| LmError::Config("endpoint URL has no host".to_owned()))?;
        let api_key = match binding.api_key.as_ref() {
            Some(key) => Zeroizing::new(key.expose().to_owned()),
            None if endpoint.api_key_env().is_none() => {
                Zeroizing::new(LOCAL_PLACEHOLDER_KEY.to_owned())
            }
            None => {
                return Err(LmError::Config(
                    "the resolved endpoint credential is missing".to_owned(),
                ));
            }
        };
        let url = format!(
            "{}/chat/completions",
            endpoint.api_base().trim_end_matches('/')
        );
        let tls_config = native_tls_config().map_err(|_| {
            LmError::Client(format!(
                "could not load platform trust roots for requests to {host}"
            ))
        })?;

        Ok(Self {
            agent: build_agent(
                &tls_config,
                timeout,
                https_only,
                require_public_ip,
                Arc::from(endpoint.allow_private_hosts().to_vec()),
                is_loopback_only_hostname(&host),
            ),
            url,
            host,
            api_key,
            timeout_seconds,
            total_timeout: timeout,
            num_retries: binding.num_retries,
        })
    }

    fn complete_attempt(
        &self,
        body: &[u8],
        total_deadline: Instant,
    ) -> std::result::Result<LlmResponse, AttemptError> {
        let remaining = total_deadline
            .checked_duration_since(Instant::now())
            .filter(|remaining| !remaining.is_zero())
            .ok_or(AttemptError::Deadline)?;
        let authorization = Zeroizing::new(format!("Bearer {}", self.api_key.as_str()));
        let mut response = self
            .agent
            .post(self.url.as_str())
            .config()
            .timeout_global(Some(remaining))
            .build()
            .header("Authorization", authorization.as_str())
            .content_type("application/json")
            .send(body)
            .map_err(|error| classify_transport(&error))?;
        let status = response.status().as_u16();
        if !(200..300).contains(&status) {
            return Err(AttemptError::Status(status));
        }
        let bytes = response
            .body_mut()
            .with_config()
            .limit(MAX_RESPONSE_BYTES)
            .read_to_vec()
            .map_err(|error| match error {
                ureq::Error::BodyExceedsLimit(_) => AttemptError::ResponseTooLarge,
                error if is_retryable_body_read(&error) => AttemptError::Timeout,
                _ => AttemptError::Transport,
            })?;
        parse_response(&bytes).map_err(|()| AttemptError::InvalidResponse)
    }

    fn request_body(&self, request: &LlmRequest) -> Result<Vec<u8>> {
        let outbound = OutboundRequest {
            model: wire_model(&request.model),
            messages: &request.messages,
            stream: false,
            max_tokens: request.max_tokens,
            temperature: request.temperature,
            reasoning_effort: request.reasoning_effort.as_deref(),
        };
        let body = serde_json::to_vec(&outbound).map_err(|_| {
            LmError::Client(format!("could not encode the request for {}", self.host))
        })?;
        if body.len() > MAX_REQUEST_BYTES {
            return Err(LmError::Client(format!(
                "request to {} exceeds {MAX_REQUEST_BYTES} bytes",
                self.host
            )));
        }
        Ok(body)
    }

    fn error(&self, error: AttemptError) -> LmError {
        match error {
            AttemptError::Status(status) => LmError::HttpStatus {
                provider: self.host.clone(),
                status,
            },
            AttemptError::PolicyRefused => LmError::PolicyRefused {
                host: self.host.clone(),
            },
            AttemptError::ResponseTooLarge => LmError::Client(format!(
                "response from {} exceeds {MAX_RESPONSE_BYTES} bytes",
                self.host
            )),
            AttemptError::InvalidResponse => LmError::Client(format!(
                "response from {} is not a valid completion",
                self.host
            )),
            AttemptError::RetryableTransport | AttemptError::Transport => LmError::Client(format!(
                "request to {} failed because of a transport error",
                self.host
            )),
            AttemptError::Deadline => LmError::Timeout(format!(
                "request to {} exceeded its total timeout",
                self.host
            )),
            AttemptError::Timeout => {
                LmError::Timeout(format!("request to {} timed out", self.host))
            }
        }
    }
}

impl fmt::Debug for HttpLlmClient {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HttpLlmClient")
            .field("host", &self.host)
            .field("api_key", &"<redacted>")
            .field("timeout_seconds", &self.timeout_seconds)
            .field("num_retries", &self.num_retries)
            .finish_non_exhaustive()
    }
}

impl LlmClient for HttpLlmClient {
    fn complete(&self, request: &LlmRequest) -> Result<LlmResponse> {
        let body = self.request_body(request)?;
        let total_deadline = Instant::now()
            .checked_add(self.total_timeout)
            .ok_or_else(|| LmError::Config("request timeout overflow".to_owned()))?;
        for attempt in 0..=self.num_retries {
            match self.complete_attempt(&body, total_deadline) {
                Ok(response) => return Ok(response),
                Err(error) => {
                    if !is_retryable_attempt(error) || attempt == self.num_retries {
                        return Err(self.error(error));
                    }
                    let delay = retry_delay(attempt);
                    let Some(remaining) = total_deadline.checked_duration_since(Instant::now())
                    else {
                        return Err(self.error(AttemptError::Deadline));
                    };
                    if remaining <= delay {
                        return Err(self.error(AttemptError::Deadline));
                    }
                    std::thread::sleep(delay);
                }
            }
        }
        Err(LmError::Client(format!(
            "request to {} failed because of a transport error",
            self.host
        )))
    }
}

#[derive(Serialize)]
struct OutboundRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'a str>,
}

#[derive(Deserialize)]
struct CompletionResponse {
    model: Option<String>,
    choices: Vec<CompletionChoice>,
    usage: Option<CompletionUsage>,
}

#[derive(Deserialize)]
struct CompletionChoice {
    message: CompletionMessage,
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct CompletionMessage {
    content: String,
}

#[derive(Deserialize)]
#[allow(clippy::struct_field_names)]
struct CompletionUsage {
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    total_tokens: Option<u64>,
}

#[derive(Clone, Copy)]
enum AttemptError {
    RetryableTransport,
    Transport,
    Timeout,
    Status(u16),
    ResponseTooLarge,
    InvalidResponse,
    Deadline,
    PolicyRefused,
}

fn parse_response(bytes: &[u8]) -> std::result::Result<LlmResponse, ()> {
    let completion: CompletionResponse = serde_json::from_slice(bytes).map_err(|_| ())?;
    let choice = completion.choices.into_iter().next().ok_or(())?;
    let usage = completion
        .usage
        .map_or_else(UsageSnapshot::default, |usage| {
            let mut snapshot =
                UsageSnapshot::from_token_counts(usage.prompt_tokens, usage.completion_tokens);
            if let Some(total) = usage.total_tokens {
                snapshot.total_tokens = total;
            }
            snapshot
        });
    let mut response = LlmResponse::new(choice.message.content, usage);
    if let Some(model) = completion.model {
        response = response.with_model(model);
    }
    Ok(response.with_optional_finish_reason(choice.finish_reason))
}

/// The model identifier sent on the wire to OpenAI-compatible endpoints.
///
/// At most one leading `openai/` provider prefix is stripped, because the
/// provider hint exists for route selection and identity checks, while the
/// endpoint expects the bare identifier: `openai/foo` is sent as `foo` and
/// `openai/moonshotai/Kimi-K3.1-Pro` as `moonshotai/Kimi-K3.1-Pro`. Other
/// prefixed names such as `azure/foo` pass through unchanged, and a doubled
/// prefix keeps its remainder.
fn wire_model(model: &str) -> &str {
    model.strip_prefix("openai/").unwrap_or(model)
}

/// Transport failures observed before the response status line arrived: the
/// upstream has not committed to the request, so replaying the attempt is safe.
fn is_retryable_transport(error: &ureq::Error) -> bool {
    matches!(
        error,
        ureq::Error::Io(_)
            | ureq::Error::Timeout(_)
            | ureq::Error::HostNotFound
            | ureq::Error::ConnectionFailed
    )
}

/// Report whether a transport error is an endpoint-policy refusal.
///
/// The filtering resolver signals blocked addresses with a
/// `PermissionDenied` I/O error, which ordinary transport failures never use.
fn is_policy_refusal(error: &ureq::Error) -> bool {
    matches!(
        error,
        ureq::Error::Io(io) if io.kind() == std::io::ErrorKind::PermissionDenied
    )
}

/// Map one transport failure to its attempt category.
///
/// Policy refusals are classified before the retryable-transport check so an
/// SSRF refusal can never be replayed. Timeouts keep their own category so
/// callers can attribute them by class after retries are exhausted.
fn classify_transport(error: &ureq::Error) -> AttemptError {
    if is_policy_refusal(error) {
        AttemptError::PolicyRefused
    } else if matches!(error, ureq::Error::Timeout(_)) {
        AttemptError::Timeout
    } else if is_retryable_transport(error) {
        AttemptError::RetryableTransport
    } else {
        AttemptError::Transport
    }
}

/// Report whether one failed attempt may be replayed.
///
/// Policy refusals are deliberately absent: a blocked address is refused
/// without any retry.
fn is_retryable_attempt(error: AttemptError) -> bool {
    matches!(
        error,
        AttemptError::RetryableTransport
            | AttemptError::Timeout
            | AttemptError::Status(408 | 429 | 500..=599)
    )
}

/// Failures observed while reading the response body, after the status line
/// arrived. The upstream already processed the request, so only a read
/// timeout may be replayed; any other body-read failure (reset connection,
/// truncated body) surfaces because a replay could duplicate a completion
/// the upstream already produced.
fn is_retryable_body_read(error: &ureq::Error) -> bool {
    matches!(error, ureq::Error::Timeout(_))
}

fn retry_delay(attempt: u32) -> Duration {
    let multiplier = 1_u64 << attempt.min(6);
    Duration::from_millis(
        RETRY_BASE_MILLIS
            .saturating_mul(multiplier)
            .min(RETRY_MAX_MILLIS),
    )
}

/// Resolve the transport policy for one endpoint URL.
///
/// Returns `(https_only, require_public_ip)`. Only `http` and `https` schemes
/// are accepted, even for local endpoint hosts, so URLs like
/// `ftp://127.0.0.1/...`, `file://localhost/...`, or scheme-less bases fail
/// closed at client construction time. Plain HTTP is reserved for local
/// endpoint hosts (loopback or RFC1918/ULA literals and `localhost` names), so
/// a local HTTP endpoint stays usable when `--allow-remote-endpoint` is set
/// for a mixed local-HTTP plus remote-HTTPS configuration. Every non-local
/// host must use HTTPS regardless of the flag, and remote URLs additionally
/// pin the agent to HTTPS and require public DNS answers.
fn transport_policy(
    scheme: Option<&str>,
    endpoint_is_local: bool,
) -> std::result::Result<(bool, bool), LmError> {
    if !matches!(scheme, Some("http" | "https")) {
        return Err(LmError::Config(
            "endpoint URLs must use an http or https scheme".to_owned(),
        ));
    }
    let scheme_is_https = scheme == Some("https");
    if !scheme_is_https && !endpoint_is_local {
        return Err(LmError::Config(
            "remote endpoints must use https".to_owned(),
        ));
    }
    let https_only = scheme_is_https || !endpoint_is_local;
    let require_public_ip = !endpoint_is_local;
    Ok((https_only, require_public_ip))
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use hermes_evolve_lm::roles::Role;

    fn binding(api_base: &str, allow_remote: bool) -> RoleBinding {
        RoleBinding {
            role: Role::Task,
            model: "test/completion".to_owned(),
            timeout_seconds: 2.0,
            num_retries: 0,
            cache: false,
            trial_id: None,
            expected_served_model: None,
            temperature: None,
            max_tokens: None,
            endpoint: Some(
                Endpoint::new(api_base, None, allow_remote).expect("validated endpoint"),
            ),
            api_key: None,
            model_type: Some("chat".to_owned()),
        }
    }

    #[test]
    fn transport_policy_keeps_local_plaintext_usable_with_remote_permission() {
        // Local endpoints keep plain HTTP with or without remote permission,
        // so mixed local-HTTP plus remote-HTTPS configurations work.
        assert_eq!(transport_policy(Some("http"), true), Ok((false, false)));
        assert_eq!(transport_policy(Some("https"), true), Ok((true, false)));

        // Remote endpoints require HTTPS and public DNS answers.
        assert_eq!(transport_policy(Some("https"), false), Ok((true, true)));

        // Remote plaintext is refused with the same error surfaced by the
        // endpoint guard.
        let error = transport_policy(Some("http"), false).expect_err("remote plaintext");
        assert!(matches!(error, LmError::Config(_)));
        assert!(
            error
                .to_string()
                .contains("remote endpoints must use https"),
            "{error}"
        );
    }

    #[test]
    fn transport_policy_rejects_non_http_schemes_even_for_local_endpoints() {
        // A local host never opens the door to other schemes: ftp, file, and
        // scheme-less URLs fail closed at client construction time.
        for scheme in [Some("ftp"), Some("file"), Some("gopher"), None] {
            for endpoint_is_local in [true, false] {
                let error = transport_policy(scheme, endpoint_is_local).expect_err("scheme guard");
                assert!(matches!(error, LmError::Config(_)), "{scheme:?}: {error}");
                assert!(
                    error
                        .to_string()
                        .contains("must use an http or https scheme"),
                    "{scheme:?}: {error}"
                );
            }
        }
    }

    #[test]
    fn from_binding_accepts_http_local_and_https_remote_endpoints() {
        let local = binding("http://127.0.0.1:8000/v1", false);
        let local_client = HttpLlmClient::from_binding(&local).expect("local HTTP client");
        assert!(format!("{local_client:?}").contains("127.0.0.1"));

        let remote = binding("https://api.example.com/v1", true);
        let remote_client = HttpLlmClient::from_binding(&remote).expect("remote HTTPS client");
        assert!(format!("{remote_client:?}").contains("api.example.com"));
    }

    #[test]
    fn from_binding_fails_closed_for_non_http_schemes_and_scheme_less_bases() {
        // Endpoint validation refuses these bases before a binding can carry
        // them, and `from_binding` re-runs that validation on every call, so
        // they can never reach agent construction.
        for (api_base, scheme) in [
            ("ftp://127.0.0.1:8000/v1", Some("ftp")),
            ("file://localhost/etc/passwd", Some("file")),
            ("127.0.0.1:8000/v1", None),
        ] {
            let error = Endpoint::new(api_base, None, true).expect_err("invalid api base");
            assert!(matches!(error, LmError::Config(_)), "{api_base}: {error}");

            // The transport policy gate inside `from_binding` also fails
            // closed for these schemes even when the host is local.
            let error = transport_policy(scheme, true).expect_err("scheme guard");
            assert!(matches!(error, LmError::Config(_)), "{api_base}: {error}");
        }
    }

    #[test]
    fn from_binding_rejects_local_bases_that_smuggle_credentials() {
        // A stray `@` outside the authority survives endpoint validation,
        // and the client constructor still refuses the base.
        let binding = binding("http://127.0.0.1:8000/v1@user", false);
        let error = HttpLlmClient::from_binding(&binding).expect_err("smuggled credentials");
        assert!(matches!(error, LmError::Config(_)));
    }

    #[test]
    fn wire_model_strips_exactly_one_leading_openai_prefix() {
        assert_eq!(wire_model("openai/foo"), "foo");
        assert_eq!(
            wire_model("openai/moonshotai/Kimi-K3.1-Pro"),
            "moonshotai/Kimi-K3.1-Pro"
        );
        // A doubled prefix keeps its remainder: only one is stripped.
        assert_eq!(wire_model("openai/openai/foo"), "openai/foo");
        // Names without the provider hint pass through unchanged.
        assert_eq!(wire_model("test/completion"), "test/completion");
        assert_eq!(wire_model("azure/foo"), "azure/foo");
        assert_eq!(wire_model("task"), "task");
        assert_eq!(wire_model(""), "");
    }

    #[test]
    fn policy_refusals_are_distinct_and_never_retried() {
        // An unlisted private host is refused by the resolver with a
        // permission-denied I/O error; the classifier maps it to a distinct
        // policy category before any retryable-transport matching.
        let refused = ureq::Error::Io(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "endpoint policy refused every resolved address",
        ));
        assert!(is_policy_refusal(&refused));
        assert!(matches!(
            classify_transport(&refused),
            AttemptError::PolicyRefused
        ));
        assert!(
            !is_retryable_attempt(AttemptError::PolicyRefused),
            "a refused address must not be replayed"
        );

        // Ordinary transport failures keep their retry behavior.
        let not_found = ureq::Error::HostNotFound;
        assert!(!is_policy_refusal(&not_found));
        assert!(matches!(
            classify_transport(&not_found),
            AttemptError::RetryableTransport
        ));
        assert!(is_retryable_attempt(AttemptError::RetryableTransport));
        assert!(!is_retryable_attempt(AttemptError::Transport));
        assert!(!is_retryable_attempt(AttemptError::Status(404)));
        assert!(is_retryable_attempt(AttemptError::Status(503)));

        // The surfaced error names the SSRF policy refusal distinctly.
        let remote = binding("https://192.0.2.1/v1", true);
        let client = HttpLlmClient::from_binding(&remote).expect("remote HTTPS client");
        match client.error(AttemptError::PolicyRefused) {
            LmError::PolicyRefused { host } => assert_eq!(host, "192.0.2.1"),
            other => panic!("expected a policy refusal error, got {other:?}"),
        }
    }

    #[test]
    fn from_binding_carries_the_private_host_allowlist() {
        // The allowlist lives on the validated endpoint, so a client built
        // from the binding re-validates and keeps the same entries.
        let host = "mad-router.mad-proxy.svc.cluster.local";
        let mut spec = binding(&format!("https://{host}/v1"), true);
        spec.endpoint = Some(
            Endpoint::with_private_hosts(
                format!("https://{host}/v1"),
                None,
                true,
                &[host.to_owned()],
            )
            .expect("listed https endpoint"),
        );
        let client = HttpLlmClient::from_binding(&spec).expect("client with allowlist");
        drop(client);
    }
}
