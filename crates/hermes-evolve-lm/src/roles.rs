//! Role definitions, endpoint validation, credential handling, and role routing.

use std::collections::BTreeMap;
use std::fmt;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::str::FromStr;
use std::sync::{Arc, Mutex, MutexGuard};

use hermes_evolve_core::local_probe::local_probe_model_from;

use crate::cache::{CacheKey, CacheRoute, ResponseCache, provider_for_model};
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
    #[serde(skip_serializing_if = "Vec::is_empty")]
    allow_private_hosts: Vec<String>,
}

#[derive(Deserialize)]
struct RawEndpoint {
    api_base: String,
    #[serde(default)]
    api_key_env: Option<String>,
    #[serde(default)]
    allow_remote: bool,
    #[serde(default)]
    allow_private_hosts: Vec<String>,
}

impl<'de> Deserialize<'de> for Endpoint {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = RawEndpoint::deserialize(deserializer)?;
        Self::with_private_hosts(
            raw.api_base.as_str(),
            raw.api_key_env.as_deref(),
            raw.allow_remote,
            &raw.allow_private_hosts,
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
        Self::with_private_hosts(api_base, api_key_env, allow_remote, &[])
    }

    /// Validate explicit endpoint settings with private-host allowlist entries.
    ///
    /// Each entry must be an exact lowercase ASCII hostname; wildcards, ports,
    /// IP literals, and local hostnames are rejected. Because every listed
    /// host is by construction non-local, endpoint validation keeps the
    /// allowlist HTTPS-only: plain HTTP for a listed host is refused.
    pub fn with_private_hosts(
        api_base: impl Into<String>,
        api_key_env: Option<&str>,
        allow_remote: bool,
        allow_private_hosts: &[String],
    ) -> Result<Self> {
        let api_base = api_base.into();
        validate_api_base(&api_base, allow_remote)?;
        let mut hosts: Vec<String> = Vec::with_capacity(allow_private_hosts.len());
        for host in allow_private_hosts {
            validate_private_host(host)?;
            if !hosts.contains(host) {
                hosts.push(host.clone());
            }
        }
        let api_key_env = match api_key_env {
            Some(name) => {
                validate_api_key_env(name)?;
                Some(name.to_owned())
            }
            None => None,
        };
        Ok(Self {
            api_base,
            api_key_env,
            allow_remote,
            allow_private_hosts: hosts,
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

    /// Return the exact hostnames allowed to resolve to private addresses.
    pub fn allow_private_hosts(&self) -> &[String] {
        &self.allow_private_hosts
    }

    /// Report whether the host is loopback or private (RFC1918 / IPv6 ULA).
    ///
    /// Link-local, cloud-metadata, and other special-purpose ranges are never
    /// local: they are refused unconditionally by endpoint validation.
    pub fn is_local(&self) -> bool {
        parse_host(&self.api_base).is_some_and(|host| is_local_host(&host))
    }

    /// Resolve the credential from an explicit variable lookup.
    pub fn resolve_key_from(&self, lookup: impl Fn(&str) -> Option<String>) -> Result<SecretKey> {
        let Some(name) = self.api_key_env.as_deref() else {
            return Ok(SecretKey::new(LOCAL_PLACEHOLDER_KEY));
        };
        validate_api_key_env(name)?;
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
    /// Exact provider-reported identifier required on every fresh or cached response.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_served_model: Option<String>,
}

impl RoleSpec {
    /// Create a role specification with only an identifier.
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            temperature: None,
            max_tokens: None,
            endpoint: None,
            expected_served_model: None,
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

    /// Require an exact provider-reported model identifier on every response.
    pub fn with_expected_served_model(mut self, expected: impl Into<String>) -> Self {
        self.expected_served_model = Some(expected.into());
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
    /// Whether the host is loopback or private (RFC1918 / IPv6 ULA).
    pub local: bool,
}

/// Metrics-safe snapshot of the currently selected route, not a dispatch receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouteDescription {
    /// `explicit`, `environment`, `provider-default`, or `unknown`.
    pub source: String,
    /// Native provider label when one was resolved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    /// Literal-host locality classification without DNS resolution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local: Option<bool>,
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
    /// Route classification at report time.
    pub route: RouteDescription,
    /// Exact provider identifier required for this role, when pinned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_served_model: Option<String>,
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
    /// Whether response cache reads and writes are enabled.
    pub response_cache_enabled: bool,
    /// Optional cache-only trial tag.
    pub trial_id: Option<String>,
    /// Roles to which the trial tag applies.
    pub trial_roles: Vec<String>,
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
    /// Cache-only trial tag applied to this role, when selected.
    pub trial_id: Option<String>,
    /// Exact provider-reported identifier required on every response.
    pub expected_served_model: Option<String>,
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

/// Timeout, retry, budget, cache, trial, and environment settings for a factory.
#[derive(Clone)]
pub struct FactoryOptions {
    endpoint: Option<Endpoint>,
    timeout_seconds: f64,
    num_retries: u32,
    budget: CallBudget,
    cache: bool,
    response_cache: ResponseCache,
    trial_id: Option<String>,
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
            response_cache: ResponseCache::shared(),
            trial_id: None,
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

    /// Use an isolated or explicitly shared response cache.
    pub fn with_response_cache(mut self, cache: ResponseCache) -> Self {
        self.response_cache = cache;
        self
    }

    /// Set the optional cache-only trial tag, validated with factory construction.
    pub fn with_trial_id(mut self, trial_id: impl Into<String>) -> Self {
        self.trial_id = Some(trial_id.into());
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

    /// Return the shared response cache.
    pub fn response_cache(&self) -> &ResponseCache {
        &self.response_cache
    }

    /// Return the optional cache-only trial tag.
    pub fn trial_id(&self) -> Option<&str> {
        self.trial_id.as_deref()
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
            .field("response_cache", &self.response_cache)
            .field("trial_id", &self.trial_id)
            .field("environ", &self.environ.as_ref().map(|_| "[REDACTED]"))
            .finish()
    }
}

impl Default for FactoryOptions {
    fn default() -> Self {
        Self::new()
    }
}

type BuiltConfig = (RoleSpec, Option<Endpoint>);

/// Builds validated per-role bindings from explicit settings.
#[derive(Debug, Clone)]
pub struct ModelFactory {
    roles: BTreeMap<Role, RoleSpec>,
    options: FactoryOptions,
    built: Arc<Mutex<BTreeMap<Role, BuiltConfig>>>,
}

impl ModelFactory {
    /// Validate role specifications and factory settings.
    pub fn new(roles: BTreeMap<Role, RoleSpec>, options: FactoryOptions) -> Result<Self> {
        validate_timeout_seconds(options.timeout_seconds)?;
        validate_trial_id(options.trial_id.as_deref())?;
        if options.num_retries > MAX_NUM_RETRIES {
            return Err(LmError::Config(format!(
                "retries must be an integer in [0, {MAX_NUM_RETRIES}]"
            )));
        }
        for (role, spec) in &roles {
            validate_role_spec(*role, spec, options.endpoint.as_ref())?;
        }
        Ok(Self {
            roles,
            options,
            built: Arc::new(Mutex::new(BTreeMap::new())),
        })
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

    /// Mutate role settings; reuse rejects any non-pin change after client construction.
    pub fn roles_mut(&mut self) -> &mut BTreeMap<Role, RoleSpec> {
        &mut self.roles
    }

    /// Mutate route and cache options without rebuilding the factory or its budget.
    pub fn options_mut(&mut self) -> &mut FactoryOptions {
        &mut self.options
    }

    /// Change response-cache reads and writes for subsequently requested clients.
    pub fn set_cache(&mut self, cache: bool) {
        self.options.cache = cache;
    }

    /// Validate and change the cache-only trial tag without rebuilding the factory.
    pub fn set_trial_id(&mut self, trial_id: Option<&str>) -> Result<()> {
        validate_trial_id(trial_id)?;
        self.options.trial_id = trial_id.map(str::to_owned);
        Ok(())
    }

    /// Return the shared call budget.
    pub fn budget(&self) -> &CallBudget {
        self.options.budget()
    }

    /// Resolve constructor settings for a role, including credential material.
    pub fn kwargs_for(&self, role: Role) -> Result<RoleBinding> {
        validate_timeout_seconds(self.options.timeout_seconds)?;
        if self.options.num_retries > MAX_NUM_RETRIES {
            return Err(LmError::Config(format!(
                "retries must be an integer in [0, {MAX_NUM_RETRIES}]"
            )));
        }
        let spec = self.checked_role(role)?;
        let endpoint = self.endpoint_for(spec).cloned();
        let api_key = match &endpoint {
            Some(endpoint) => Some(self.resolve_endpoint_key(endpoint)?),
            None => None,
        };
        let model_type = endpoint.as_ref().map(|_| "chat".to_owned());
        let trial_id = matches!(role, Role::Task | Role::Judge)
            .then(|| self.options.trial_id.clone())
            .flatten();
        Ok(RoleBinding {
            role,
            model: spec.model.clone(),
            timeout_seconds: self.options.timeout_seconds,
            num_retries: self.options.num_retries,
            cache: self.options.cache,
            trial_id,
            expected_served_model: spec.expected_served_model.clone(),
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

    /// Wrap a client for a role with shared budget and scoped response caching.
    pub fn lm<C: LlmClient>(&self, role: Role, client: C) -> Result<BudgetedLm<C>> {
        let binding = self.kwargs_for(role)?;
        let route = CacheRoute::new(
            &binding.model,
            binding
                .endpoint
                .as_ref()
                .map(|endpoint| endpoint.api_base().to_owned()),
            self.options.environ.clone(),
        );
        let spec = self
            .roles
            .get(&role)
            .ok_or_else(|| LmError::Config(format!("no model configured for role '{role}'")))?;
        self.built_config()
            .insert(role, (spec.clone(), self.endpoint_for(spec).cloned()));
        let guard = BudgetGuard::new(self.options.budget.clone(), None)?;
        Ok(BudgetedLm::new(client, role, guard).configured(
            binding,
            route,
            self.options.response_cache.clone(),
        ))
    }

    /// Return a metrics-safe description with no keys or environment URLs.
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
                    route: self.route(spec),
                    expected_served_model: spec.expected_served_model.clone(),
                },
            );
        }
        FactoryDescription {
            roles,
            timeout_seconds: self.options.timeout_seconds,
            num_retries: self.options.num_retries,
            response_cache_enabled: self.options.cache,
            trial_id: self.options.trial_id.clone(),
            trial_roles: if self.options.trial_id.is_some() {
                vec!["task".to_owned(), "judge".to_owned()]
            } else {
                Vec::new()
            },
        }
    }

    fn checked_role(&self, role: Role) -> Result<&RoleSpec> {
        validate_trial_id(self.options.trial_id.as_deref())?;
        let spec = self
            .roles
            .get(&role)
            .ok_or_else(|| LmError::Config(format!("no model configured for role '{role}'")))?;
        validate_role_spec(role, spec, self.options.endpoint.as_ref())?;
        let built = self.built_config();
        if let Some((previous, previous_endpoint)) = built.get(&role) {
            let mut current = spec.clone();
            current
                .expected_served_model
                .clone_from(&previous.expected_served_model);
            if previous.model != spec.model
                || previous != &current
                || previous_endpoint.as_ref() != self.endpoint_for(spec)
            {
                return Err(LmError::Config(format!(
                    "{role} configuration changed after construction; use with_role or a new factory"
                )));
            }
        }
        Ok(spec)
    }

    fn built_config(&self) -> MutexGuard<'_, BTreeMap<Role, BuiltConfig>> {
        match self.built.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn route(&self, spec: &RoleSpec) -> RouteDescription {
        if let Some(endpoint) = self.endpoint_for(spec) {
            return RouteDescription {
                source: "explicit".to_owned(),
                provider: None,
                local: Some(endpoint.is_local()),
            };
        }
        let provider = provider_for_model(&spec.model);
        let known_provider = matches!(
            provider.as_str(),
            "openai" | "azure" | "anthropic" | "openrouter"
        );
        let route = CacheRoute::new(&spec.model, None, self.options.environ.clone());
        let Some(base) = route.ambient_base() else {
            if provider == "openai" {
                return RouteDescription {
                    source: "provider-default".to_owned(),
                    provider: Some(provider),
                    local: None,
                };
            }
            return unknown_route();
        };
        let valid_scheme = base
            .split_once("://")
            .is_some_and(|(scheme, _)| matches!(scheme, "http" | "https"));
        if !known_provider || !valid_scheme {
            return unknown_route();
        }
        let Some(host) = parse_host(&base) else {
            return unknown_route();
        };
        RouteDescription {
            source: "environment".to_owned(),
            provider: Some(provider),
            local: Some(is_local_host(&host)),
        }
    }

    fn endpoint_for<'a>(&'a self, spec: &'a RoleSpec) -> Option<&'a Endpoint> {
        spec.endpoint.as_ref().or(self.options.endpoint.as_ref())
    }

    fn resolve_endpoint_key(&self, endpoint: &Endpoint) -> Result<SecretKey> {
        if let Some(name) = endpoint.api_key_env() {
            validate_api_key_env(name)?;
        }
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

fn unknown_route() -> RouteDescription {
    RouteDescription {
        source: "unknown".to_owned(),
        provider: None,
        local: None,
    }
}

/// Client wrapper that charges budgets and checks fresh and cached responses.
#[derive(Debug, Clone)]
pub struct BudgetedLm<C> {
    client: C,
    role: Role,
    budget: BudgetGuard,
    cache: bool,
    response_cache: ResponseCache,
    route: Option<CacheRoute>,
    trial_id: Option<String>,
    expected_served_model: Option<String>,
    role_model: Option<String>,
    role_temperature: Option<f64>,
    role_max_tokens: Option<u32>,
    api_base_override: Option<String>,
    allow_remote_endpoint: bool,
    default_rollout_id: Option<String>,
}

impl<C> BudgetedLm<C> {
    /// Wrap a client with budget accounting and no implicit response caching.
    pub fn new(client: C, role: Role, budget: BudgetGuard) -> Self {
        Self {
            client,
            role,
            budget,
            cache: false,
            response_cache: ResponseCache::new(),
            route: None,
            trial_id: None,
            expected_served_model: None,
            role_model: None,
            role_temperature: None,
            role_max_tokens: None,
            api_base_override: None,
            allow_remote_endpoint: false,
            default_rollout_id: None,
        }
    }

    pub(crate) fn configured(
        mut self,
        binding: RoleBinding,
        route: CacheRoute,
        response_cache: ResponseCache,
    ) -> Self {
        self.allow_remote_endpoint = binding
            .endpoint
            .as_ref()
            .is_some_and(Endpoint::allow_remote);
        self.cache = binding.cache;
        self.trial_id = binding.trial_id;
        self.expected_served_model = binding.expected_served_model;
        self.role_model = Some(binding.model);
        self.role_temperature = binding.temperature;
        self.role_max_tokens = binding.max_tokens;
        self.route = Some(route);
        self.response_cache = response_cache;
        self
    }

    /// Return the role charged for each request.
    pub fn role(&self) -> Role {
        self.role
    }

    /// Return the shared guard.
    pub fn budget(&self) -> &BudgetGuard {
        &self.budget
    }

    /// Return this client's effective trial tag.
    pub fn trial_id(&self) -> Option<&str> {
        self.trial_id.as_deref()
    }

    /// Return the exact provider identity required by this client.
    pub fn expected_served_model(&self) -> Option<&str> {
        self.expected_served_model.as_deref()
    }

    /// Return the wrapped client.
    pub fn inner(&self) -> &C {
        &self.client
    }

    /// Consume the wrapper and return the inner client.
    pub fn into_inner(self) -> C {
        self.client
    }

    /// Copy this client with an endpoint override that is validated before dispatch.
    pub fn with_api_base(mut self, api_base: impl Into<String>) -> Self {
        let api_base = api_base.into();
        self.api_base_override = if api_base.is_empty() {
            None
        } else {
            Some(api_base)
        };
        let endpoint = self.api_base_override.clone().unwrap_or_default();
        if let Some(route) = self.route.take() {
            self.route = Some(route.with_endpoint(endpoint));
        }
        self
    }

    /// Validate and set a trial tag on a copied client.
    pub fn with_trial_id(mut self, trial_id: Option<&str>) -> Result<Self> {
        validate_trial_id(trial_id)?;
        self.trial_id = trial_id.map(str::to_owned);
        Ok(self)
    }

    /// Set a caller rollout partition composed with any trial and endpoint scopes.
    pub fn with_default_rollout_id(mut self, rollout_id: impl Into<String>) -> Self {
        self.default_rollout_id = Some(rollout_id.into());
        self
    }

    fn effective_request(&self, request: &LlmRequest) -> Result<LlmRequest> {
        let mut effective = request.clone();
        if let Some(model) = &self.role_model {
            effective.model.clone_from(model);
        }
        if self.role_temperature.is_some() {
            effective.temperature = self.role_temperature;
        }
        if self.role_max_tokens.is_some() {
            effective.max_tokens = self.role_max_tokens;
        }
        if effective.api_base.is_none() {
            effective.api_base.clone_from(&self.api_base_override);
        }
        for api_base in [effective.api_base.as_deref(), effective.base_url.as_deref()]
            .into_iter()
            .flatten()
        {
            validate_api_base(api_base, self.allow_remote_endpoint)?;
        }
        Ok(effective)
    }

    fn validate_response(&self, response: LlmResponse) -> Result<LlmResponse> {
        let checked = response.check_complete().and_then(|()| {
            if let Some(expected) = &self.expected_served_model {
                response.check_identity(self.role.as_str(), expected)?;
            }
            Ok(())
        });
        if let Err(error) = checked {
            self.budget
                .call_budget()
                .record_error(self.role.as_str(), &error);
            return Err(error);
        }
        Ok(response)
    }
}

impl<C: LlmClient> LlmClient for BudgetedLm<C> {
    fn complete(&self, request: &LlmRequest) -> Result<LlmResponse> {
        let request = self.effective_request(request)?;
        self.budget.charge(self.role.as_str())?;
        let role = crate::cache::RoleCacheIdentity::new(
            self.role,
            self.role_model.as_deref().unwrap_or_default(),
            self.role_temperature,
            self.role_max_tokens,
        );
        let key = if self.cache {
            self.route.as_ref().map(|route| {
                CacheKey::new(
                    &request,
                    route,
                    role,
                    self.trial_id.as_deref(),
                    self.default_rollout_id.as_deref(),
                )
            })
        } else {
            None
        };
        if let Some(response) = key.as_ref().and_then(|key| self.response_cache.get(key)) {
            return self.validate_response(response);
        }
        let response = self.client.complete(&request).inspect_err(|error| {
            self.budget
                .call_budget()
                .record_error(self.role.as_str(), error);
        })?;
        self.budget.record_usage(&response.usage);
        self.budget
            .call_budget()
            .record_usage(self.role.as_str(), &response.usage);
        if let Some(key) = &key {
            self.response_cache.insert(key, response.clone());
        }
        self.validate_response(response)
    }
}

/// Maximum character length accepted for a trial tag.
pub const MAX_TRIAL_ID_LENGTH: usize = 128;
/// Roles whose response caches are partitioned by a trial tag.
pub const TRIAL_ROLES: [&str; 2] = ["task", "judge"];

/// Validate a short printable cache-only trial tag before any client I/O.
pub fn validate_trial_id(trial_id: Option<&str>) -> Result<()> {
    let Some(trial_id) = trial_id else {
        return Ok(());
    };
    let trimmed = trial_id.trim_matches(|character: char| {
        character.is_whitespace() || matches!(character, '\u{001C}'..='\u{001F}')
    });
    let printable = trial_id.chars().all(is_printable_trial_character);
    if trial_id.is_empty()
        || trimmed != trial_id
        || trial_id.chars().count() > MAX_TRIAL_ID_LENGTH
        || !printable
    {
        return Err(LmError::Config(
            "trial id must be 1-128 printable characters without surrounding whitespace".to_owned(),
        ));
    }
    Ok(())
}

/// Reject every code point Python's `str.isprintable` rejects.
///
/// The predicate excludes controls (`Cc`), format controls (`Cf`), private use
/// (`Co`), separators (`Zl`, `Zp`, and `Zs` other than ASCII space), Unicode
/// noncharacters, and unassigned (`Cn`) scalar values.
fn is_printable_trial_character(character: char) -> bool {
    if character == ' ' {
        return true;
    }
    if character.is_control() || character.is_whitespace() {
        return false;
    }
    let code = u32::from(character);
    if code & 0xffff >= 0xfffe
        || matches!(code, 0xfdd0..=0xfdef)
        || crate::unicode::is_unassigned(character)
    {
        return false;
    }
    !matches!(
        code,
        0x00ad
            | 0x0600..=0x0605
            | 0x061c
            | 0x06dd
            | 0x070f
            | 0x0890..=0x0891
            | 0x08e2
            | 0x180e
            | 0x200b..=0x200f
            | 0x202a..=0x202e
            | 0x2060..=0x2064
            | 0x2066..=0x206f
            | 0xfeff
            | 0xfff9..=0xfffb
            | 0x110bd
            | 0x110cd
            | 0x13430..=0x1343f
            | 0x1bca0..=0x1bca3
            | 0x1d173..=0x1d17a
            | 0xe0001
            | 0xe0020..=0xe007f
            | 0xe000..=0xf8ff
            | 0xf0000..=0xffffd
            | 0x0010_0000..=0x0010_fffd
    )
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
    if spec
        .expected_served_model
        .as_ref()
        .is_some_and(|pin| pin.is_empty() || pin.trim() != pin)
    {
        return Err(LmError::Config(format!(
            "{role} served model ID must be nonempty without surrounding whitespace"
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
    LmError::Config(format!(
        "api_base must be an http(s) URL, got '{}'",
        redact_userinfo(raw)
    ))
}

fn redact_userinfo(raw: &str) -> String {
    let (prefix, remainder) = raw
        .split_once("://")
        .map_or((String::new(), raw), |(scheme, remainder)| {
            (format!("{scheme}://"), remainder)
        });
    let authority_end = remainder.find(['/', '?', '#']).unwrap_or(remainder.len());
    let authority = remainder.get(..authority_end).unwrap_or(remainder);
    let Some(at) = authority.rfind('@') else {
        return raw.to_owned();
    };
    format!("{prefix}[redacted]{}", &remainder[at..])
}

fn validate_api_base(raw: &str, allow_remote: bool) -> Result<()> {
    let Some((scheme, remainder)) = raw.split_once("://") else {
        return Err(invalid_url(raw));
    };
    if raw.chars().any(|character| {
        character == '\\' || character.is_ascii_control() || character.is_whitespace()
    }) {
        return Err(invalid_url(raw));
    }
    let scheme = scheme.to_ascii_lowercase();
    if !matches!(scheme.as_str(), "http" | "https") {
        return Err(invalid_url(raw));
    }
    let authority_end = remainder.find(['/', '?', '#']).unwrap_or(remainder.len());
    let raw_authority = remainder.get(..authority_end).unwrap_or(remainder);
    if has_credentials(raw_authority.split_once('@').map(|(userinfo, _)| userinfo)) {
        return Err(LmError::Config(
            "api_base must not embed credentials; use --api-key-env".to_owned(),
        ));
    }
    let authority = authority_of(remainder).ok_or_else(|| invalid_url(raw))?;
    let Some(host) = host_from_host_port(authority) else {
        return Err(invalid_url(raw));
    };
    if is_forbidden_special_host(host.as_str()) {
        return Err(LmError::Config(format!(
            "{host} uses a disallowed special-purpose or transition IP address"
        )));
    }
    if remainder.contains(['?', '#']) {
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

fn authority_of(remainder: &str) -> Option<&str> {
    let authority = remainder
        .find(['/', '?', '#'])
        .map_or(remainder, |index| &remainder[..index]);
    if authority.is_empty()
        || authority.contains('@')
        || authority.chars().any(|character| {
            character == '\\' || character.is_ascii_control() || character.is_whitespace()
        })
    {
        None
    } else {
        Some(authority)
    }
}

fn host_from_host_port(host_port: &str) -> Option<String> {
    let host = if let Some(rest) = host_port.strip_prefix('[') {
        let (host, after_bracket) = rest.split_once(']')?;
        if host.is_empty() || host.contains('%') || host.parse::<Ipv6Addr>().is_err() {
            return None;
        }
        if !after_bracket.is_empty() {
            let port = after_bracket.strip_prefix(':')?;
            valid_port(port)?;
        }
        host
    } else {
        if host_port.contains('@') || host_port.contains('%') {
            return None;
        }
        match host_port.split_once(':') {
            Some((host, port)) => {
                valid_port(port)?;
                host
            }
            None => host_port,
        }
    };
    let host = host.trim_end_matches('.');
    if host.is_empty() {
        None
    } else {
        Some(host.to_ascii_lowercase())
    }
}

fn valid_port(port: &str) -> Option<u16> {
    let parsed = port.parse::<u16>().ok()?;
    (parsed != 0).then_some(parsed)
}

fn has_credentials(userinfo: Option<&str>) -> bool {
    userinfo.is_some()
}

const DANGEROUS_ENV_EXACT: [&str; 10] = [
    "PATH",
    "HOME",
    "SHELL",
    "USER",
    "SSLKEYLOGFILE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "KUBECONFIG",
];

const DANGEROUS_ENV_PREFIXES: [&str; 12] = [
    "AWS_", "GCP_", "GOOGLE_", "AZURE_", "GITHUB_", "GH_", "GITLAB_", "SSH_", "KUBE", "DOCKER_",
    "LD_", "CI_",
];

/// Credential-value prefixes refused by `--api-key-env` style options.
///
/// Values shaped like provider credentials are rejected before any
/// environment lookup so a pasted secret is neither echoed nor persisted.
const CREDENTIAL_VALUE_PREFIXES: [&str; 18] = [
    "AKIA",
    "ASIA",
    "AIDA",
    "AROA",
    "AIza",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "sk_",
    "pk_",
    "rk_",
    "xoxb_",
    "xoxp_",
    "xoxa_",
    "glpat_",
];

/// Credential prefixes additionally matched case-insensitively.
const CASE_INSENSITIVE_CREDENTIAL_PREFIXES: [&str; 5] =
    ["sk_live_", "sk_test_", "ghp_", "github_pat_", "glpat_"];

/// Report whether `name` is shaped like a credential value rather than a
/// variable name. Prefixes are matched case-sensitively except for the
/// well-known case-insensitive families listed above.
fn looks_like_credential_value(name: &str) -> bool {
    if CREDENTIAL_VALUE_PREFIXES
        .iter()
        .any(|prefix| name.starts_with(prefix))
    {
        return true;
    }
    let normalized = name.to_ascii_lowercase();
    CASE_INSENSITIVE_CREDENTIAL_PREFIXES
        .iter()
        .any(|prefix| normalized.starts_with(prefix))
}

fn validate_api_key_env(name: &str) -> Result<()> {
    if !is_env_var_name(name) {
        return Err(LmError::Config(
            "api_key_env must be an environment variable name".to_owned(),
        ));
    }
    if looks_like_credential_value(name) {
        return Err(LmError::Config(
            "api_key_env looks like a credential value; pass an environment variable name instead"
                .to_owned(),
        ));
    }
    let normalized = name.to_ascii_uppercase();
    if normalized.starts_with("DYLD_")
        || DANGEROUS_ENV_EXACT.contains(&normalized.as_str())
        || DANGEROUS_ENV_PREFIXES
            .iter()
            .any(|prefix| normalized.starts_with(*prefix))
    {
        return Err(LmError::Config(
            "api_key_env must not reference ambient host, cloud, CI, or credential variables"
                .to_owned(),
        ));
    }
    Ok(())
}

fn is_env_var_name(name: &str) -> bool {
    let mut characters = name.chars();
    let Some(first) = characters.next() else {
        return false;
    };
    if first != '_' && !first.is_ascii_alphabetic() {
        return false;
    }
    let mut saw_alphanumeric = first.is_ascii_alphanumeric();
    for character in characters {
        if character == '_' {
            continue;
        }
        if !character.is_ascii_alphanumeric() {
            return false;
        }
        saw_alphanumeric = true;
    }
    saw_alphanumeric
}

/// IPv6 cloud instance-metadata endpoint used by some providers.
pub const IPV6_CLOUD_METADATA: Ipv6Addr = Ipv6Addr::new(0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x0254);

/// Report whether `host` is a localhost name that must resolve only to loopback.
pub fn is_loopback_only_hostname(host: &str) -> bool {
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    matches!(host.as_str(), "localhost" | "localhost.localdomain") || host.ends_with(".localhost")
}

/// Report whether `host` uses a non-canonical IPv4-literal spelling.
///
/// Canonical dotted-quad literals remain available for endpoint locality
/// classification. Integer, hexadecimal, octal, and shorthand forms are
/// rejected, as are names whose final label is entirely numeric or `0x` hex.
pub fn is_non_canonical_ipv4_literal(host: &str) -> bool {
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    if host.parse::<Ipv4Addr>().is_ok() || host.parse::<Ipv6Addr>().is_ok() {
        return false;
    }
    let final_label = host.rsplit('.').next().unwrap_or_default();
    if final_label
        .strip_prefix("0x")
        .is_some_and(|hex| !hex.is_empty() && hex.bytes().all(|byte| byte.is_ascii_hexdigit()))
    {
        return true;
    }
    !final_label.is_empty() && final_label.bytes().all(|byte| byte.is_ascii_digit())
}

/// Validate one `--allow-private-host` entry.
///
/// Entries must be exact lowercase ASCII hostnames: no wildcards, ports,
/// schemes, or surrounding whitespace, and no IP literals or already-local
/// names (those never need the allowlist). Matching against a resolved host is
/// a plain string comparison, so nothing looser than a hostname can be
/// expressed here.
fn validate_private_host(host: &str) -> Result<()> {
    let invalid = || {
        LmError::Config(format!(
            "allow-private-host entries must be exact lowercase ASCII hostnames without wildcards, ports, or IP literals, got '{host}'"
        ))
    };
    if host.is_empty() || host.len() > 253 || !host.is_ascii() {
        return Err(invalid());
    }
    if host.chars().any(|character| {
        !(character.is_ascii_lowercase()
            || character.is_ascii_digit()
            || matches!(character, '-' | '.'))
    }) {
        return Err(invalid());
    }
    for label in host.split('.') {
        if label.is_empty() || label.len() > 63 {
            return Err(invalid());
        }
        if label.starts_with('-') || label.ends_with('-') {
            return Err(invalid());
        }
    }
    if host.parse::<Ipv4Addr>().is_ok()
        || host.parse::<Ipv6Addr>().is_ok()
        || is_non_canonical_ipv4_literal(host)
    {
        return Err(invalid());
    }
    if is_local_host(host) {
        return Err(LmError::Config(format!(
            "allow-private-host entry '{host}' is already a local host; only remote hostnames need the allowlist"
        )));
    }
    Ok(())
}

fn parse_host(raw: &str) -> Option<String> {
    let (_, remainder) = raw.split_once("://")?;
    let authority = authority_of(remainder)?;
    if authority.contains('@') {
        return None;
    }
    host_from_host_port(authority)
}

fn is_local_host(host: &str) -> bool {
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    if host.is_empty() || host.contains('%') {
        return false;
    }
    if is_loopback_only_hostname(&host) {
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

fn is_forbidden_special_host(host: &str) -> bool {
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    if host.is_empty() || host.contains('%') {
        return false;
    }
    if is_non_canonical_ipv4_literal(&host) {
        return true;
    }
    if let Ok(address) = host.parse::<Ipv4Addr>() {
        return ipv4_is_forbidden(address);
    }
    if let Ok(address) = host.parse::<Ipv6Addr>() {
        return ipv6_is_forbidden(address);
    }
    false
}

fn ipv4_is_forbidden(address: Ipv4Addr) -> bool {
    let [first, second, _, _] = address.octets();
    first == 0 || (first & 0xf0) == 224 || (first & 0xf0) == 240 || (first == 169 && second == 254)
}

fn ipv4_is_local(address: Ipv4Addr) -> bool {
    address.is_loopback() || address.is_private()
}

fn ipv6_is_forbidden(address: Ipv6Addr) -> bool {
    let octets = address.octets();
    if address == IPV6_CLOUD_METADATA || address.is_unspecified() {
        return true;
    }
    if octets[..12].iter().all(|byte| *byte == 0) && !address.is_loopback() {
        return true;
    }
    if octets[0] == 0xff {
        return true;
    }
    if octets[0] == 0xfe && (octets[1] & 0xc0) == 0x80 {
        return true;
    }
    if octets[0] == 0x20 && octets[1] == 0x02 {
        return true;
    }
    if octets[0] == 0x20 && octets[1] == 0x01 && octets[2] == 0 && octets[3] == 0 {
        return true;
    }
    if octets[..12] == [0u8, 0x64, 0xff, 0x9b, 0, 0, 0, 0, 0, 0, 0, 0] {
        return true;
    }
    if octets[0] == 0
        && octets[1] == 0x64
        && octets[2] == 0xff
        && octets[3] == 0x9b
        && octets[4] == 0
        && octets[5] == 1
    {
        return true;
    }
    if octets[..8].iter().all(|byte| *byte == 0)
        && octets[8] == 0xff
        && octets[9] == 0xff
        && octets[10] == 0
        && octets[11] == 0
    {
        return true;
    }
    let mapped_v4 =
        octets[..10].iter().all(|byte| *byte == 0) && octets[10] == 0xff && octets[11] == 0xff;
    if mapped_v4 {
        let mapped = Ipv4Addr::new(octets[12], octets[13], octets[14], octets[15]);
        return ipv4_is_forbidden(mapped);
    }
    false
}

fn ipv6_is_local(address: Ipv6Addr) -> bool {
    let octets = address.octets();
    if address.is_loopback() {
        return true;
    }
    if address == IPV6_CLOUD_METADATA {
        return false;
    }
    if (octets[0] & 0xfe) == 0xfc {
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

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use crate::client::{ChatMessage, LlmRequest, MockLlm};
    use crate::error::LmError;

    fn request() -> LlmRequest {
        LlmRequest::new(
            "openai/test-model",
            vec![ChatMessage::user("bounded input")],
        )
    }

    fn guard() -> BudgetGuard {
        BudgetGuard::new(CallBudget::unbounded(), None).expect("guard")
    }

    #[test]
    fn ipv6_cloud_metadata_is_forbidden_and_never_local() {
        assert!(ipv6_is_forbidden(IPV6_CLOUD_METADATA));
        assert!(!ipv6_is_local(IPV6_CLOUD_METADATA));
        assert!(!is_local_host("fd00:ec2::254"));
        assert!(is_forbidden_special_host("fd00:ec2::254"));
        for (scheme, allow_remote) in [
            ("http", false),
            ("http", true),
            ("https", false),
            ("https", true),
        ] {
            let api_base = api_base_url("fd00:ec2::254", scheme);
            assert!(
                validate_api_base(&api_base, allow_remote).is_err(),
                "{api_base} allow_remote={allow_remote}"
            );
        }
    }

    #[test]
    fn non_canonical_ipv4_literals_fail_closed() {
        for host in [
            "167772161",
            "0x0a000001",
            "012.0.0.1",
            "10.1",
            "example.123",
            "example.0x7f",
        ] {
            assert!(is_non_canonical_ipv4_literal(host), "{host}");
            assert!(is_forbidden_special_host(host), "{host}");
            assert!(validate_private_host(host).is_err(), "{host}");
        }
        assert!(!is_non_canonical_ipv4_literal("10.0.0.1"));
        assert!(!is_non_canonical_ipv4_literal("api.example.com"));
        assert!(validate_private_host("api.example.com").is_ok());
    }

    #[test]
    fn ipv6_translation_and_nat64_local_ranges_are_forbidden() {
        for host in [
            "64:ff9b:1::1",
            "64:ff9b:1:abcd::1",
            "::ffff:0:0:0",
            "::ffff:0:0:1",
        ] {
            assert!(is_forbidden_special_host(host), "{host}");
            assert!(!is_local_host(host), "{host}");
        }
    }

    #[test]
    fn localhost_name_classification_handles_trailing_dots_and_subdomains() {
        for host in [
            "localhost",
            "LOCALHOST.",
            "localhost.localdomain",
            "worker.localhost",
            "worker.localhost.",
        ] {
            assert!(is_loopback_only_hostname(host), "{host}");
        }
        assert!(!is_loopback_only_hostname("localhost.example.com"));
    }

    #[test]
    fn endpoint_validation_rejects_unsafe_authority_characters() {
        for raw in [
            "http://local\\host/v1",
            "http://local host/v1",
            "http://local\nhost/v1",
            "http://local\thost/v1",
            "http://@localhost/v1",
            "http://:@localhost/v1",
            "http://user:secret@localhost/v1",
            "http://localhost/v1?",
            "http://localhost/v1#",
        ] {
            assert!(validate_api_base(raw, false).is_err(), "{raw}");
        }
    }

    #[test]
    fn invalid_url_errors_redact_userinfo() {
        for raw in [
            "http://user:secret@bad\\host/v1",
            "user:secret@bad\\host/v1",
        ] {
            let error = validate_api_base(raw, false)
                .expect_err("must reject")
                .to_string();
            assert!(!error.contains("secret"), "{raw}");
            assert!(error.contains("[redacted]"), "{raw}");
        }
    }

    #[test]
    fn host_port_validation_bounds_brackets_and_ports() {
        assert_eq!(host_from_host_port("[::1]:443").as_deref(), Some("::1"));
        assert_eq!(
            host_from_host_port("LOCALHOST.:443").as_deref(),
            Some("localhost")
        );
        for invalid in [
            "[::1]evil.com",
            "[::1]:",
            "[::1]:0",
            "[::1]:abc",
            "[::1]:65536",
            "[fe80::1%eth0]",
            "localhost:",
            "localhost:0",
            "localhost:65536",
            "localhost:not-a-port",
        ] {
            assert!(host_from_host_port(invalid).is_none(), "{invalid}");
        }
    }

    #[test]
    fn trailing_dot_hostnames_are_local() {
        assert!(is_local_host("localhost."));
        assert!(Endpoint::new("http://localhost.:8080/v1", None, false).is_ok());
    }

    fn api_base_url(host: &str, scheme: &str) -> String {
        if host.contains(':') {
            format!("{scheme}://[{host}]/v1")
        } else {
            format!("{scheme}://{host}/v1")
        }
    }

    #[test]
    fn strict_local_hosts_are_local_and_accepted_over_plain_http() {
        for host in [
            "127.0.0.1",
            "10.0.0.1",
            "172.16.0.1",
            "192.168.1.1",
            "::1",
            "fc00::1",
            "fd00::1",
            "::ffff:10.0.0.1",
            "localhost",
            "localhost.",
            "localhost.localdomain",
            "worker.localhost",
        ] {
            assert!(is_local_host(host), "{host}");
            let api_base = api_base_url(host, "http");
            assert!(validate_api_base(&api_base, false).is_ok(), "{api_base}");
        }
        for host in [
            "8.8.8.8",
            "203.0.113.1",
            "100.128.0.1",
            "198.20.0.1",
            "2001:db8::1",
            "2003::1",
            "2606:4700:4700::1111",
        ] {
            assert!(!is_local_host(host), "{host}");
        }
    }

    #[test]
    fn link_local_and_metadata_hosts_are_forbidden_regardless_of_flags() {
        for host in [
            "169.254.1.1",
            "169.254.169.254",
            "fe80::1",
            "fe80::",
            "::ffff:169.254.1.1",
            "::ffff:169.254.169.254",
        ] {
            assert!(!is_local_host(host), "{host}");
            assert!(is_forbidden_special_host(host), "{host}");
            for (scheme, allow_remote) in [
                ("http", false),
                ("http", true),
                ("https", false),
                ("https", true),
            ] {
                let api_base = api_base_url(host, scheme);
                assert!(
                    validate_api_base(&api_base, allow_remote).is_err(),
                    "{api_base} allow_remote={allow_remote}"
                );
            }
        }
    }

    #[test]
    fn forbidden_special_hosts_fail_closed_across_scheme_and_remote_flags() {
        for host in [
            "0.0.0.0",
            "224.0.0.1",
            "240.0.0.1",
            "255.255.255.255",
            "::",
            "::c000:201",
            "::ffff:0.0.0.0",
            "::ffff:224.0.0.1",
            "ff02::1",
            "2002::1",
            "2002:0808:0808::1",
            "2001::1",
            "64:ff9b::8.8.8.8",
        ] {
            assert!(!is_local_host(host), "{host}");
            assert!(is_forbidden_special_host(host), "{host}");
            for (scheme, allow_remote) in [
                ("http", false),
                ("http", true),
                ("https", false),
                ("https", true),
            ] {
                let api_base = api_base_url(host, scheme);
                assert!(
                    validate_api_base(&api_base, allow_remote).is_err(),
                    "{api_base}"
                );
            }
        }
    }

    #[test]
    fn non_private_special_hosts_require_https_and_remote_permission() {
        for host in [
            "192.0.0.9",
            "192.0.0.10",
            "100.64.0.1",
            "198.18.0.1",
            "::ffff:192.0.0.9",
            "::ffff:100.64.0.1",
        ] {
            assert!(!is_local_host(host), "{host}");
            assert!(!is_forbidden_special_host(host), "{host}");
            assert!(
                validate_api_base(&api_base_url(host, "http"), true).is_err(),
                "{host}"
            );
            assert!(
                validate_api_base(&api_base_url(host, "https"), false).is_err(),
                "{host}"
            );
            assert!(
                validate_api_base(&api_base_url(host, "https"), true).is_ok(),
                "{host}"
            );
        }
    }

    #[test]
    fn api_key_env_rejects_ambient_host_and_ci_variables() {
        for name in [
            "AWS_SECRET_ACCESS_KEY",
            "GCP_TOKEN",
            "GOOGLE_APPLICATION_CREDENTIALS",
            "AZURE_CLIENT_SECRET",
            "GITHUB_TOKEN",
            "GH_TOKEN",
            "GITLAB_TOKEN",
            "SSH_AUTH_SOCK",
            "KUBECONFIG",
            "KUBERNETES_SERVICE_HOST",
            "DOCKER_HOST",
            "LD_PRELOAD",
            "DYLD_INSERT_LIBRARIES",
            "CI_JOB_TOKEN",
            "CI_JOB_JWT",
            "CI_REGISTRY_PASSWORD",
            "PATH",
            "HOME",
            "SHELL",
            "USER",
            "SSLKEYLOGFILE",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "NO_PROXY",
        ] {
            assert!(
                Endpoint::new("http://localhost:8080/v1", Some(name), false).is_err(),
                "{name}"
            );
        }
        for name in [
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "OPENROUTER_API_KEY",
            "TEST_KEY",
            "LOCAL_LLM_KEY",
            "CIRCUIT_BREAKER_KEY",
        ] {
            assert!(
                Endpoint::new("http://localhost:8080/v1", Some(name), false).is_ok(),
                "{name}"
            );
        }
    }

    #[test]
    fn api_key_env_rejects_credential_shaped_values_without_echoing_them() {
        for secret in [
            "sk_live_fake_12345",
            "sk_test_fake_12345",
            "SK_LIVE_FAKE_12345",
            "GhP_fakeTokenValue123456",
            "ghp_fakeTokenValue123456",
            "GHP_fakeTokenValue123456",
            "gho_fakeTokenValue123456",
            "ghu_fakeTokenValue123456",
            "ghs_fakeTokenValue123456",
            "ghr_fakeTokenValue123456",
            "github_pat_fake_1234567890",
            "GitHub_Pat_fake_1234567890",
            "glpat_fake_1234567890abcdef",
            "GLPAT_fake_1234567890abcdef",
            "AKIAIOSFODNN7EXAMPLE",
            "ASIAIOSFODNN7EXAMPLE",
            "AIDAIOSFODNN7EXAMPLE",
            "AROAIOSFODNN7EXAMPLE",
            "AIzaSyA_fake_1234567890",
            "sk_fake_12345",
            "pk_fake_12345",
            "rk_fake_12345",
            "xoxb_fake_12345678901234",
            "xoxp_fake_12345678901234",
            "xoxa_fake_12345678901234",
        ] {
            let error = Endpoint::new("http://localhost:8080/v1", Some(secret), false)
                .expect_err("credential-shaped value must be rejected");
            let message = error.to_string();
            assert!(message.contains("credential value"), "{secret}: {message}");
            assert!(!message.contains(secret), "{secret}: {message}");
            assert!(matches!(error, LmError::Config(_)), "{secret}");
        }
    }

    #[test]
    fn credential_resolution_rejects_secret_shaped_names_before_lookup() {
        let endpoint = Endpoint {
            api_base: "http://localhost:8080/v1".to_owned(),
            api_key_env: Some("sk_live_fake_12345".to_owned()),
            allow_remote: false,
            allow_private_hosts: Vec::new(),
        };
        let error = endpoint
            .resolve_key_from(|_| Some("must-not-be-read".to_owned()))
            .expect_err("credential-shaped variable name must fail before lookup");
        let message = error.to_string();
        assert!(message.contains("credential value"), "{message}");
        assert!(!message.contains("sk_live_fake_12345"), "{message}");
        assert!(!message.contains("must-not-be-read"), "{message}");
    }

    #[test]
    fn credential_resolution_revalidates_environment_names() {
        let endpoint = Endpoint {
            api_base: "http://localhost:8080/v1".to_owned(),
            api_key_env: Some("AWS_SECRET_ACCESS_KEY".to_owned()),
            allow_remote: false,
            allow_private_hosts: Vec::new(),
        };
        let error = endpoint
            .resolve_key_from(|_| Some("must-not-be-read".to_owned()))
            .expect_err("ambient variable must be rejected");
        assert!(matches!(error, LmError::Config(_)));
    }

    #[test]
    fn kwargs_for_revalidates_mutated_timeout_and_retry_bounds() {
        let roles = BTreeMap::from([(Role::Task, RoleSpec::new("openai/test-model"))]);
        let mut factory = ModelFactory::new(roles, FactoryOptions::new()).expect("factory");
        factory.options_mut().timeout_seconds = 0.0;
        assert!(matches!(
            factory.kwargs_for(Role::Task),
            Err(LmError::Config(_))
        ));
        factory.options_mut().timeout_seconds = DEFAULT_TIMEOUT_SECONDS;
        factory.options_mut().num_retries = MAX_NUM_RETRIES.saturating_add(1);
        assert!(matches!(
            factory.kwargs_for(Role::Task),
            Err(LmError::Config(_))
        ));
    }

    #[test]
    fn budgeted_client_validates_request_and_override_endpoints() {
        let client = MockLlm::default();
        let lm = BudgetedLm::new(client, Role::Task, guard());
        let bad_request = request().with_api_base("http://[::1]evil.example/v1");
        assert!(matches!(lm.complete(&bad_request), Err(LmError::Config(_))));
        assert_eq!(lm.inner().requests(), [] as [LlmRequest; 0]);

        let lm = lm.with_api_base("http://user:secret@localhost/v1");
        assert!(matches!(lm.complete(&request()), Err(LmError::Config(_))));
        assert_eq!(lm.inner().requests(), [] as [LlmRequest; 0]);

        let lm = lm.with_api_base("http://127.0.0.1:11434/v1");
        assert!(lm.effective_request(&request()).is_ok());
    }

    #[test]
    fn authority_credentials_and_zone_ids_fail_closed() {
        assert!(authority_of("local host").is_none());
        assert!(authority_of("local\\host").is_none());
        assert!(authority_of("user@host").is_none());
        assert!(has_credentials(Some("")));
        assert!(!has_credentials(None));
        assert!(!is_local_host("fe80::1%eth0"));
        assert!(parse_host("http://user:secret@localhost/v1").is_none());
    }

    #[test]
    fn private_host_allowlist_accepts_exact_remote_hostnames() {
        let host = "mad-router.mad-proxy.svc.cluster.local";
        let endpoint = Endpoint::with_private_hosts(
            format!("https://{host}/v1"),
            None,
            true,
            &[host.to_owned()],
        )
        .expect("listed https endpoint");
        assert_eq!(endpoint.allow_private_hosts().len(), 1);
        assert_eq!(endpoint.allow_private_hosts()[0], host);
        // Duplicates collapse and the endpoint itself still validates.
        let endpoint = Endpoint::with_private_hosts(
            format!("https://{host}/v1"),
            None,
            true,
            &[host.to_owned(), host.to_owned()],
        )
        .expect("listed https endpoint");
        assert_eq!(endpoint.allow_private_hosts().len(), 1);
        assert_eq!(endpoint.allow_private_hosts()[0], host);
    }

    #[test]
    fn private_host_allowlist_is_https_only_for_listed_hosts() {
        let host = "mad-router.mad-proxy.svc.cluster.local";
        // Plain HTTP for a listed host is refused: a listed host is never
        // local, so the remote-HTTPS rule applies.
        let error = Endpoint::with_private_hosts(
            format!("http://{host}/v1"),
            None,
            true,
            &[host.to_owned()],
        )
        .expect_err("listed host over plain http");
        let message = error.to_string();
        assert!(
            message.contains("remote endpoints must use https"),
            "{message}"
        );
        // And without remote permission the same host is refused up front.
        assert!(
            Endpoint::with_private_hosts(
                format!("https://{host}/v1"),
                None,
                false,
                &[host.to_owned()]
            )
            .is_err()
        );
    }

    #[test]
    fn private_host_allowlist_rejects_wildcards_and_non_hostnames() {
        for bad in [
            "*.lan",
            "mad-router.*",
            "",
            "Mad-Router.internal",
            "MAD-ROUTER.INTERNAL",
            "mad router",
            "mad-router.internal:443",
            "https://mad-router.internal",
            "mad-router.internal/",
            "10.96.0.10",
            "::1",
            "localhost",
            "worker.localhost",
            "127.0.0.1",
            "-leading.example",
            "trailing-.example",
            "a..b",
            ".mad-router.internal",
            "mad-router.internal.",
        ] {
            let error = Endpoint::with_private_hosts(
                "https://api.example.com/v1",
                None,
                true,
                &[bad.to_owned()],
            )
            .expect_err("invalid allowlist entry");
            assert!(matches!(error, LmError::Config(_)), "{bad}: {error}");
        }
        // The wildcard refusal names the flag contract.
        let error = Endpoint::with_private_hosts(
            "https://api.example.com/v1",
            None,
            true,
            &["*.lan".to_owned()],
        )
        .expect_err("wildcard entry");
        assert!(error.to_string().contains("without wildcards"), "{}", error);
    }

    #[test]
    fn local_http_endpoints_stay_usable_while_the_allowlist_is_set() {
        // Mixed local-HTTP plus remote-HTTPS setups keep working: the
        // allowlist does not turn a local loopback endpoint into a refused
        // one, because the listed hosts only ever describe remote names.
        let endpoint = Endpoint::with_private_hosts(
            "http://127.0.0.1:8000/v1",
            None,
            true,
            &["mad-router.mad-proxy.svc.cluster.local".to_owned()],
        )
        .expect("local http endpoint with allowlist");
        assert!(endpoint.is_local());
    }
}
