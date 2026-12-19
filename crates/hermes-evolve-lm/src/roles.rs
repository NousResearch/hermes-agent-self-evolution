//! Role definitions, endpoint validation, credential handling, and role routing.

use std::collections::BTreeMap;
use std::fmt;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::str::FromStr;

use hermes_evolve_core::local_probe::local_probe_model_from;
use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

use crate::budget::{BudgetGuard, CallBudget, validate_timeout_seconds};
pub use crate::budget::{
    DEFAULT_NUM_RETRIES, DEFAULT_TIMEOUT_SECONDS, MAX_NUM_RETRIES, MAX_TIMEOUT_SECONDS, RetryPolicy,
};
use crate::client::{LlmClient, LlmRequest, LlmResponse};
use crate::error::{LmError, Result};

/// Local placeholder key sent to endpoints configured without a key variable.
pub const LOCAL_PLACEHOLDER_KEY: &str = "sk-local-no-key";
/// Canonical role names in upstream order.
pub const ROLES: [&str; 5] = ["task", "judge", "reflection", "dataset", "relevance"];
/// Default output token ceiling for the reflection role.
pub const DEFAULT_REFLECTION_MAX_TOKENS: u32 = 32_000;
/// Loopback host used by local diagnostics.
pub const LOCAL_PROBE_HOST: &str = "127.0.0.1";
/// Loopback port used by local diagnostics.
pub const LOCAL_PROBE_PORT: u16 = 11_434;
/// Fixed request path used by local diagnostics.
pub const LOCAL_PROBE_PATH: &str = "/api/chat";
/// Fixed timeout in seconds used by local diagnostics.
pub const LOCAL_PROBE_TIMEOUT_SECONDS: u64 = 120;

/// A named inference role in the evolution pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// Runs the program being optimized.
    Task,
    /// Scores candidate fitness at temperature zero.
    Judge,
    /// Produces optimization proposals.
    Reflection,
    /// Generates synthetic evaluation examples.
    Dataset,
    /// Scores session-history relevance.
    Relevance,
}

impl Role {
    /// All roles in canonical order.
    pub const ALL: [Self; 5] = [
        Self::Task,
        Self::Judge,
        Self::Reflection,
        Self::Dataset,
        Self::Relevance,
    ];

    /// Return the upstream role name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Task => "task",
            Self::Judge => "judge",
            Self::Reflection => "reflection",
            Self::Dataset => "dataset",
            Self::Relevance => "relevance",
        }
    }

    /// Parse an upstream role name.
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "task" => Ok(Self::Task),
            "judge" => Ok(Self::Judge),
            "reflection" => Ok(Self::Reflection),
            "dataset" => Ok(Self::Dataset),
            "relevance" => Ok(Self::Relevance),
            other => Err(LmError::Config(format!("unknown model role(s): {other}"))),
        }
    }
}

impl fmt::Display for Role {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for Role {
    type Err = LmError;

    fn from_str(value: &str) -> Result<Self> {
        Self::parse(value)
    }
}

/// API credential held in memory and zeroized on drop.
pub struct SecretKey(Zeroizing<String>);

impl SecretKey {
    /// Wrap a credential value.
    pub fn new(value: impl Into<String>) -> Self {
        Self(Zeroizing::new(value.into()))
    }

    /// Expose the credential value for authorization headers.
    pub fn expose(&self) -> &str {
        self.0.as_str()
    }

    /// Report whether the credential is empty.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl Clone for SecretKey {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl PartialEq for SecretKey {
    fn eq(&self, other: &Self) -> bool {
        self.expose() == other.expose()
    }
}

impl Eq for SecretKey {}

impl fmt::Debug for SecretKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("SecretKey([REDACTED])")
    }
}

impl From<String> for SecretKey {
    fn from(value: String) -> Self {
        Self::new(value)
    }
}

impl From<&str> for SecretKey {
    fn from(value: &str) -> Self {
        Self::new(value)
    }
}

/// A validated OpenAI-compatible chat-completions endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Endpoint {
    api_base: String,
    api_key_env: Option<String>,
    allow_remote: bool,
}

#[derive(Deserialize)]
struct RawEndpoint {
    api_base: String,
    #[serde(default)]
    api_key_env: Option<String>,
    #[serde(default)]
    allow_remote: bool,
}

impl<'de> Deserialize<'de> for Endpoint {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = RawEndpoint::deserialize(deserializer)?;
        Self::new(
            raw.api_base.as_str(),
            raw.api_key_env.as_deref(),
            raw.allow_remote,
        )
        .map_err(<D::Error as serde::de::Error>::custom)
    }
}

impl Endpoint {
    /// Validate explicit endpoint settings.
    pub fn new(
        api_base: impl Into<String>,
        api_key_env: Option<&str>,
        allow_remote: bool,
    ) -> Result<Self> {
        let api_base = api_base.into();
        validate_api_base(&api_base, allow_remote)?;
        let api_key_env = match api_key_env {
            Some(name) => {
                if !is_env_var_name(name) {
                    return Err(LmError::Config(
                        "api_key_env must be an environment variable name".to_owned(),
                    ));
                }
                Some(name.to_owned())
            }
            None => None,
        };
        Ok(Self {
            api_base,
            api_key_env,
            allow_remote,
        })
    }

    /// Return the configured base URL.
    pub fn api_base(&self) -> &str {
        &self.api_base
    }

    /// Return the configured environment variable name.
    pub fn api_key_env(&self) -> Option<&str> {
        self.api_key_env.as_deref()
    }

    /// Report whether remote hosts were explicitly permitted.
    pub fn allow_remote(&self) -> bool {
        self.allow_remote
    }

    /// Report whether the host is loopback, private, or link-local.
    pub fn is_local(&self) -> bool {
        parse_host(&self.api_base).is_some_and(|host| is_local_host(&host))
    }

    /// Resolve the credential from an explicit variable lookup.
    pub fn resolve_key_from(&self, lookup: impl Fn(&str) -> Option<String>) -> Result<SecretKey> {
        let Some(name) = self.api_key_env.as_deref() else {
            return Ok(SecretKey::new(LOCAL_PLACEHOLDER_KEY));
        };
        match lookup(name) {
            Some(value) if !value.is_empty() => Ok(SecretKey::new(value)),
            _ => Err(LmError::Config(format!(
                "environment variable {name} is unset or empty"
            ))),
        }
    }

    /// Resolve the credential from the process environment.
    pub fn resolve_key(&self) -> Result<SecretKey> {
        self.resolve_key_from(|name| std::env::var(name).ok())
    }

    /// Return a metrics-safe description.
    pub fn describe(&self) -> EndpointDescription {
        EndpointDescription {
            api_base: self.api_base.clone(),
            api_key_env: self.api_key_env.clone(),
            local: self.is_local(),
        }
    }
}

/// Validate explicit endpoint settings without reading the process environment.
pub fn resolve_endpoint_from(
    api_base: &str,
    api_key_env: Option<&str>,
    allow_remote: bool,
) -> Result<Endpoint> {
    Endpoint::new(api_base, api_key_env, allow_remote)
}

/// Resolve an endpoint credential from an explicit variable lookup.
pub fn resolve_key_from(
    endpoint: &Endpoint,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<SecretKey> {
    endpoint.resolve_key_from(lookup)
}

/// A validated local diagnostic target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalProbeTarget {
    /// Allowlisted loopback tag.
    pub model: &'static str,
    /// Fixed loopback endpoint.
    pub endpoint: Endpoint,
}

/// Resolve the fixed loopback target from an explicit local tag selection.
pub fn resolve_local_probe_from(value: Option<&str>) -> Result<LocalProbeTarget> {
    let model =
        local_probe_model_from(value).map_err(|error| LmError::InvalidValue(error.to_string()))?;
    let api_base = format!("http://{LOCAL_PROBE_HOST}:{LOCAL_PROBE_PORT}{LOCAL_PROBE_PATH}");
    let endpoint = Endpoint::new(api_base, None, false)?;
    Ok(LocalProbeTarget { model, endpoint })
}

/// Resolve the fixed loopback target from the process environment selection.
pub fn resolve_local_probe() -> Result<LocalProbeTarget> {
    let configured = std::env::var("EVOLUTION_LOCAL_MODEL").ok();
    resolve_local_probe_from(configured.as_deref())
}

/// Per-role settings applied to one route.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoleSpec {
    /// Configured identifier sent to the endpoint.
    pub model: String,
    /// Sampling temperature when set.
    pub temperature: Option<f64>,
    /// Output token ceiling when set.
    pub max_tokens: Option<u32>,
    /// Endpoint override for this role.
    pub endpoint: Option<Endpoint>,
}

impl RoleSpec {
    /// Create a role specification with only an identifier.
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            temperature: None,
            max_tokens: None,
            endpoint: None,
        }
    }

    /// Set the sampling temperature.
    pub fn with_temperature(mut self, temperature: f64) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Set the output token ceiling.
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Set the role-specific endpoint.
    pub fn with_endpoint(mut self, endpoint: Endpoint) -> Self {
        self.endpoint = Some(endpoint);
        self
    }
}

/// Metrics-safe endpoint description.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EndpointDescription {
    /// Configured base URL.
    pub api_base: String,
    /// Environment variable name, never key material.
    pub api_key_env: Option<String>,
    /// Whether the host is loopback, private, or link-local.
    pub local: bool,
}

/// Metrics-safe role description.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoleDescription {
    /// Configured identifier.
    pub model: String,
    /// Sampling temperature when set.
    pub temperature: Option<f64>,
    /// Output token ceiling when set.
    pub max_tokens: Option<u32>,
    /// Endpoint description when set.
    pub endpoint: Option<EndpointDescription>,
}

/// Metrics-safe factory description.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FactoryDescription {
    /// Per-role descriptions keyed by upstream role name.
    pub roles: BTreeMap<String, RoleDescription>,
    /// Per-request timeout in seconds.
    pub timeout_seconds: f64,
    /// Retry count for transient failures.
    pub num_retries: u32,
}

/// Resolved settings for one role, including credential material.
#[derive(Debug, Clone)]
pub struct RoleBinding {
    /// Role represented by these settings.
    pub role: Role,
    /// Configured identifier.
    pub model: String,
    /// Per-request timeout in seconds.
    pub timeout_seconds: f64,
    /// Retry count for transient failures.
    pub num_retries: u32,
    /// Whether upstream caching is enabled.
    pub cache: bool,
    /// Sampling temperature when set.
    pub temperature: Option<f64>,
    /// Output token ceiling when set.
    pub max_tokens: Option<u32>,
    /// Explicit endpoint when set.
    pub endpoint: Option<Endpoint>,
    /// Resolved key or local placeholder when an endpoint is set.
    pub api_key: Option<SecretKey>,
    /// Upstream request mode when an endpoint is set.
    pub model_type: Option<String>,
}

/// Timeout, retry, budget, cache, and environment settings for a factory.
#[derive(Clone)]
pub struct FactoryOptions {
    endpoint: Option<Endpoint>,
    timeout_seconds: f64,
    num_retries: u32,
    budget: CallBudget,
    cache: bool,
    environ: Option<BTreeMap<String, String>>,
}

impl FactoryOptions {
    /// Create options with the upstream defaults: 120 s timeout, 2 retries, unbounded budget, caching on.
    pub fn new() -> Self {
        Self {
            endpoint: None,
            timeout_seconds: DEFAULT_TIMEOUT_SECONDS,
            num_retries: DEFAULT_NUM_RETRIES,
            budget: CallBudget::unbounded(),
            cache: true,
            environ: None,
        }
    }

    /// Apply an explicit default endpoint.
    pub fn with_endpoint(mut self, endpoint: Endpoint) -> Self {
        self.endpoint = Some(endpoint);
        self
    }

    /// Set the request timeout in seconds.
    pub fn with_timeout_seconds(mut self, timeout_seconds: f64) -> Self {
        self.timeout_seconds = timeout_seconds;
        self
    }

    /// Set the retry count for transient failures.
    pub fn with_num_retries(mut self, num_retries: u32) -> Self {
        self.num_retries = num_retries;
        self
    }

    /// Set the shared call budget.
    pub fn with_budget(mut self, budget: CallBudget) -> Self {
        self.budget = budget;
        self
    }

    /// Set whether upstream caching is enabled.
    pub fn with_cache(mut self, cache: bool) -> Self {
        self.cache = cache;
        self
    }

    /// Set explicit environment values for key lookup.
    pub fn with_environ(mut self, environ: BTreeMap<String, String>) -> Self {
        self.environ = Some(environ);
        self
    }

    /// Return the default endpoint.
    pub fn endpoint(&self) -> Option<&Endpoint> {
        self.endpoint.as_ref()
    }

    /// Return the request timeout in seconds.
    pub fn timeout_seconds(&self) -> f64 {
        self.timeout_seconds
    }

    /// Return the retry count.
    pub fn num_retries(&self) -> u32 {
        self.num_retries
    }

    /// Return the shared call budget.
    pub fn budget(&self) -> &CallBudget {
        &self.budget
    }

    /// Return whether upstream caching is enabled.
    pub fn cache(&self) -> bool {
        self.cache
    }

    /// Return the explicit environment map, when configured.
    pub fn environ(&self) -> Option<&BTreeMap<String, String>> {
        self.environ.as_ref()
    }
}

impl fmt::Debug for FactoryOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("FactoryOptions")
            .field("endpoint", &self.endpoint)
            .field("timeout_seconds", &self.timeout_seconds)
            .field("num_retries", &self.num_retries)
            .field("budget", &self.budget)
            .field("cache", &self.cache)
            .field("environ", &self.environ.as_ref().map(|_| "[REDACTED]"))
            .finish()
    }
}

impl Default for FactoryOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// Builds validated per-role bindings from explicit settings.
#[derive(Debug, Clone)]
pub struct ModelFactory {
    roles: BTreeMap<Role, RoleSpec>,
    options: FactoryOptions,
}

impl ModelFactory {
    /// Validate role specifications and factory settings.
    pub fn new(roles: BTreeMap<Role, RoleSpec>, options: FactoryOptions) -> Result<Self> {
        validate_timeout_seconds(options.timeout_seconds)?;
        if options.num_retries > MAX_NUM_RETRIES {
            return Err(LmError::Config(format!(
                "retries must be an integer in [0, {MAX_NUM_RETRIES}]"
            )));
        }
        for (role, spec) in &roles {
            validate_role_spec(*role, spec, options.endpoint.as_ref())?;
        }
        Ok(Self { roles, options })
    }

    /// Build the standard five-role factory from explicit settings.
    pub fn evolution(spec: &EvolutionSpec, options: FactoryOptions) -> Result<Self> {
        Self::new(spec.role_specs(), options)
    }

    /// Return the configured role specifications.
    pub fn roles(&self) -> &BTreeMap<Role, RoleSpec> {
        &self.roles
    }

    /// Return the factory options.
    pub fn options(&self) -> &FactoryOptions {
        &self.options
    }

    /// Return the shared call budget.
    pub fn budget(&self) -> &CallBudget {
        self.options.budget()
    }

    /// Resolve constructor settings for a role, including credential material.
    pub fn kwargs_for(&self, role: Role) -> Result<RoleBinding> {
        let spec = self
            .roles
            .get(&role)
            .ok_or_else(|| LmError::Config(format!("no model configured for role '{role}'")))?;
        let endpoint = self.endpoint_for(spec).cloned();
        let api_key = match &endpoint {
            Some(endpoint) => Some(self.resolve_endpoint_key(endpoint)?),
            None => None,
        };
        let model_type = endpoint.as_ref().map(|_| "chat".to_owned());
        Ok(RoleBinding {
            role,
            model: spec.model.clone(),
            timeout_seconds: self.options.timeout_seconds,
            num_retries: self.options.num_retries,
            cache: self.options.cache,
            temperature: spec.temperature,
            max_tokens: spec.max_tokens,
            endpoint,
            api_key,
            model_type,
        })
    }

    /// Return a copy with one role specification replaced, sharing the budget.
    pub fn with_role(&self, role: Role, spec: RoleSpec) -> Result<Self> {
        let mut roles = self.roles.clone();
        roles.insert(role, spec);
        Self::new(roles, self.options.clone())
    }

    /// Wrap a client for a role with the factory's shared call budget.
    pub fn lm<C: LlmClient>(&self, role: Role, client: C) -> Result<BudgetedLm<C>> {
        self.kwargs_for(role)?;
        let guard = BudgetGuard::new(self.options.budget.clone(), None)?;
        Ok(BudgetedLm::new(client, role, guard))
    }

    /// Return a metrics-safe description with no key material.
    pub fn describe(&self) -> FactoryDescription {
        let mut roles = BTreeMap::new();
        for (role, spec) in &self.roles {
            let endpoint = self.endpoint_for(spec).map(Endpoint::describe);
            roles.insert(
                role.as_str().to_owned(),
                RoleDescription {
                    model: spec.model.clone(),
                    temperature: spec.temperature,
                    max_tokens: spec.max_tokens,
                    endpoint,
                },
            );
        }
        FactoryDescription {
            roles,
            timeout_seconds: self.options.timeout_seconds,
            num_retries: self.options.num_retries,
        }
    }

    fn endpoint_for<'a>(&'a self, spec: &'a RoleSpec) -> Option<&'a Endpoint> {
        spec.endpoint.as_ref().or(self.options.endpoint.as_ref())
    }

    fn resolve_endpoint_key(&self, endpoint: &Endpoint) -> Result<SecretKey> {
        match &self.options.environ {
            Some(environ) => endpoint.resolve_key_from(|name| environ.get(name).cloned()),
            None => endpoint.resolve_key(),
        }
    }
}

/// Inputs for the standard five-role layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvolutionSpec {
    /// Identifier for the optimizer role.
    pub optimizer_model: String,
    /// Identifier for the evaluation role.
    pub eval_model: String,
    /// Optional judge override.
    pub judge_model: Option<String>,
    /// Optional synthetic dataset override.
    pub dataset_model: Option<String>,
    /// Optional endpoint override for reflection.
    pub reflection_endpoint: Option<Endpoint>,
    /// Output token ceiling for reflection.
    pub reflection_max_tokens: u32,
}

impl EvolutionSpec {
    /// Create a layout from required optimizer and evaluation identifiers.
    pub fn new(optimizer_model: impl Into<String>, eval_model: impl Into<String>) -> Self {
        Self {
            optimizer_model: optimizer_model.into(),
            eval_model: eval_model.into(),
            judge_model: None,
            dataset_model: None,
            reflection_endpoint: None,
            reflection_max_tokens: DEFAULT_REFLECTION_MAX_TOKENS,
        }
    }

    /// Set the judge override.
    pub fn with_judge_model(mut self, judge_model: impl Into<String>) -> Self {
        self.judge_model = Some(judge_model.into());
        self
    }

    /// Set the synthetic dataset override.
    pub fn with_dataset_model(mut self, dataset_model: impl Into<String>) -> Self {
        self.dataset_model = Some(dataset_model.into());
        self
    }

    /// Set the reflection endpoint override.
    pub fn with_reflection_endpoint(mut self, endpoint: Endpoint) -> Self {
        self.reflection_endpoint = Some(endpoint);
        self
    }

    /// Set the reflection output token ceiling.
    pub fn with_reflection_max_tokens(mut self, max_tokens: u32) -> Self {
        self.reflection_max_tokens = max_tokens;
        self
    }

    /// Build the default per-role specifications.
    pub fn role_specs(&self) -> BTreeMap<Role, RoleSpec> {
        let judge = non_empty_or(self.judge_model.as_deref(), &self.eval_model);
        let dataset = non_empty_or(self.dataset_model.as_deref(), &judge);
        let mut roles = BTreeMap::new();
        roles.insert(Role::Task, RoleSpec::new(self.eval_model.clone()));
        roles.insert(Role::Judge, RoleSpec::new(judge).with_temperature(0.0));
        let mut reflection = RoleSpec::new(self.optimizer_model.clone())
            .with_temperature(1.0)
            .with_max_tokens(self.reflection_max_tokens);
        if let Some(endpoint) = &self.reflection_endpoint {
            reflection = reflection.with_endpoint(endpoint.clone());
        }
        roles.insert(Role::Reflection, reflection);
        roles.insert(Role::Dataset, RoleSpec::new(dataset));
        roles.insert(
            Role::Relevance,
            RoleSpec::new(self.eval_model.clone()).with_temperature(0.0),
        );
        roles
    }
}

/// Build the standard five-role factory from explicit settings.
pub fn evolution_factory(spec: &EvolutionSpec, options: FactoryOptions) -> Result<ModelFactory> {
    ModelFactory::new(spec.role_specs(), options)
}

/// Client wrapper that charges a shared budget before each request.
#[derive(Debug, Clone)]
pub struct BudgetedLm<C> {
    client: C,
    role: Role,
    budget: BudgetGuard,
}

impl<C> BudgetedLm<C> {
    /// Wrap a client with role-specific budget accounting.
    pub fn new(client: C, role: Role, budget: BudgetGuard) -> Self {
        Self {
            client,
            role,
            budget,
        }
    }

    /// Return the role charged for each request.
    pub fn role(&self) -> Role {
        self.role
    }

    /// Return the shared guard.
    pub fn budget(&self) -> &BudgetGuard {
        &self.budget
    }

    /// Return the wrapped client.
    pub fn inner(&self) -> &C {
        &self.client
    }

    /// Consume the wrapper and return the inner client.
    pub fn into_inner(self) -> C {
        self.client
    }
}

impl<C: LlmClient> LlmClient for BudgetedLm<C> {
    fn complete(&self, request: &LlmRequest) -> Result<LlmResponse> {
        self.budget.charge(self.role.as_str())?;
        let response = self.client.complete(request).inspect_err(|error| {
            self.budget
                .call_budget()
                .record_error(self.role.as_str(), error);
        })?;
        self.budget.record_usage(&response.usage);
        if let Err(error) = response.check_complete() {
            self.budget
                .call_budget()
                .record_error(self.role.as_str(), &error);
            return Err(error);
        }
        Ok(response)
    }
}

fn validate_role_spec(
    role: Role,
    spec: &RoleSpec,
    default_endpoint: Option<&Endpoint>,
) -> Result<()> {
    if spec.model.is_empty() {
        return Err(LmError::Config(format!(
            "{role} model must be a non-empty string"
        )));
    }
    if spec.max_tokens == Some(0) {
        return Err(LmError::Config(format!(
            "{role} max_tokens must be positive"
        )));
    }
    let has_endpoint = spec.endpoint.is_some() || default_endpoint.is_some();
    if has_endpoint && !spec.model.contains('/') {
        let model = spec.model.as_str();
        return Err(LmError::Config(format!(
            "{role} model '{model}' needs a provider prefix with a custom endpoint, e.g. openai/{model}"
        )));
    }
    Ok(())
}

fn non_empty_or(value: Option<&str>, fallback: &str) -> String {
    let Some(text) = value else {
        return fallback.to_owned();
    };
    if text.is_empty() {
        fallback.to_owned()
    } else {
        text.to_owned()
    }
}

fn invalid_url(raw: &str) -> LmError {
    LmError::Config(format!("api_base must be an http(s) URL, got '{raw}'"))
}

fn validate_api_base(raw: &str, allow_remote: bool) -> Result<()> {
    let Some((scheme, remainder)) = raw.split_once("://") else {
        return Err(invalid_url(raw));
    };
    let scheme = scheme.to_ascii_lowercase();
    let authority = authority_of(remainder);
    let (userinfo, host_port) = authority
        .rsplit_once('@')
        .map_or((None, authority), |(userinfo, host_port)| {
            (Some(userinfo), host_port)
        });
    let Some(host) = host_from_host_port(host_port) else {
        return Err(invalid_url(raw));
    };
    if !matches!(scheme.as_str(), "http" | "https") {
        return Err(invalid_url(raw));
    }
    if has_credentials(userinfo) {
        return Err(LmError::Config(
            "api_base must not embed credentials; use --api-key-env".to_owned(),
        ));
    }
    if has_query_or_fragment(remainder) {
        return Err(LmError::Config(
            "api_base must not carry a query string or fragment".to_owned(),
        ));
    }
    if !is_local_host(host.as_str()) {
        if !allow_remote {
            return Err(LmError::Config(format!(
                "{host} is not a loopback/private host; pass --allow-remote-endpoint to use it"
            )));
        }
        if scheme != "https" {
            return Err(LmError::Config(
                "remote endpoints must use https".to_owned(),
            ));
        }
    }
    Ok(())
}

fn authority_of(remainder: &str) -> &str {
    remainder
        .find(['/', '?', '#'])
        .map_or(remainder, |index| &remainder[..index])
}

fn host_from_host_port(host_port: &str) -> Option<String> {
    let host = if let Some(rest) = host_port.strip_prefix('[') {
        let (host, _) = rest.split_once(']')?;
        host
    } else {
        host_port
            .split_once(':')
            .map_or(host_port, |(host, _)| host)
    };
    if host.is_empty() {
        None
    } else {
        Some(host.to_ascii_lowercase())
    }
}

fn has_credentials(userinfo: Option<&str>) -> bool {
    let Some(userinfo) = userinfo else {
        return false;
    };
    let (username, password) = userinfo
        .split_once(':')
        .map_or((userinfo, None), |(username, password)| {
            (username, Some(password))
        });
    !username.is_empty() || password.is_some_and(|value| !value.is_empty())
}

fn has_query_or_fragment(remainder: &str) -> bool {
    let (before_fragment, fragment) = if let Some((before, fragment)) = remainder.split_once('#') {
        (before, fragment)
    } else {
        (remainder, "")
    };
    let query = before_fragment
        .split_once('?')
        .map_or("", |(_, query)| query);
    !query.is_empty() || !fragment.is_empty()
}

fn is_env_var_name(name: &str) -> bool {
    let mut saw_alphanumeric = false;
    for character in name.chars() {
        if character == '_' {
            continue;
        }
        if !character.is_alphanumeric() {
            return false;
        }
        saw_alphanumeric = true;
    }
    saw_alphanumeric
}

fn parse_host(raw: &str) -> Option<String> {
    let (_, remainder) = raw.split_once("://")?;
    let authority = authority_of(remainder);
    let host_port = authority
        .rsplit_once('@')
        .map_or(authority, |(_, host_port)| host_port);
    host_from_host_port(host_port)
}

fn is_local_host(host: &str) -> bool {
    if matches!(host, "localhost" | "localhost.localdomain") || host.ends_with(".localhost") {
        return true;
    }
    if let Ok(address) = host.parse::<Ipv4Addr>() {
        return ipv4_is_local(address);
    }
    if let Ok(address) = host.parse::<Ipv6Addr>() {
        return ipv6_is_local(address);
    }
    false
}

fn ipv4_is_local(address: Ipv4Addr) -> bool {
    let octets = address.octets();
    address.is_loopback() || address.is_private() || address.is_link_local() || octets[0] == 0
}

fn ipv6_is_local(address: Ipv6Addr) -> bool {
    let octets = address.octets();
    if address.is_loopback() || address.is_unspecified() {
        return true;
    }
    if (octets[0] & 0xfe) == 0xfc {
        return true;
    }
    if octets[0] == 0xfe && (octets[1] & 0xc0) == 0x80 {
        return true;
    }
    let mapped_v4 =
        octets[..10].iter().all(|byte| *byte == 0) && octets[10] == 0xff && octets[11] == 0xff;
    if mapped_v4 {
        let mapped = Ipv4Addr::new(octets[12], octets[13], octets[14], octets[15]);
        return ipv4_is_local(mapped);
    }
    false
}
