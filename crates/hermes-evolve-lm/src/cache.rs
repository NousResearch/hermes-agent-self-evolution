//! Response caching scoped by role, selected endpoints, trial, and caller rollout.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use hermes_evolve_core::digest::sha256_str;
use serde::Serialize;

use crate::client::{LlmRequest, LlmResponse};
use crate::roles::Role;

/// Default maximum number of cached responses per cache instance.
pub const DEFAULT_MAX_ENTRIES: usize = 4_096;
/// Default maximum tracked serialized response bytes per cache instance.
pub const DEFAULT_MAX_BYTES: usize = 64 * 1024 * 1024;

#[derive(Default)]
struct CacheState {
    entries: BTreeMap<String, CacheEntry>,
    order: VecDeque<String>,
    bytes: usize,
}

struct CacheEntry {
    response: LlmResponse,
    bytes: usize,
}

/// Bounded response cache used by factories unless an isolated cache is supplied.
#[derive(Clone)]
pub struct ResponseCache {
    state: Arc<Mutex<CacheState>>,
    max_entries: usize,
    max_bytes: usize,
}

impl ResponseCache {
    /// Create an empty isolated cache with default entry and byte limits.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create an empty isolated cache with explicit entry and byte limits.
    pub fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            state: Arc::new(Mutex::new(CacheState::default())),
            max_entries,
            max_bytes,
        }
    }

    /// Return the bounded cache shared by default factory options.
    pub fn shared() -> Self {
        static CACHE: OnceLock<ResponseCache> = OnceLock::new();
        CACHE.get_or_init(Self::new).clone()
    }

    /// Remove every entry and reset tracked memory use.
    pub fn clear(&self) {
        let mut state = self.lock_state();
        state.entries.clear();
        state.order.clear();
        state.bytes = 0;
    }

    /// Return the number of cached responses.
    pub fn len(&self) -> usize {
        self.lock_state().entries.len()
    }

    /// Report whether the cache contains no responses.
    pub fn is_empty(&self) -> bool {
        self.lock_state().entries.is_empty()
    }

    /// Return tracked serialized response and key bytes used for byte eviction.
    pub fn tracked_bytes(&self) -> usize {
        self.lock_state().bytes
    }

    /// Return a cached response and mark its key as most recently used.
    pub(crate) fn get(&self, key: &CacheKey) -> Option<LlmResponse> {
        let mut state = self.lock_state();
        let response = state.entries.get(&key.digest)?.response.clone();
        touch_key(&mut state.order, &key.digest);
        Some(response)
    }

    /// Store one response and deterministically evict least recently used entries.
    pub(crate) fn insert(&self, key: &CacheKey, response: LlmResponse) {
        let bytes = cached_size(key, &response);
        if self.max_entries == 0 || bytes > self.max_bytes {
            return;
        }
        let mut state = self.lock_state();
        if let Some(previous) = state.entries.remove(&key.digest) {
            state.bytes = state.bytes.saturating_sub(previous.bytes);
            remove_key(&mut state.order, &key.digest);
        }
        state.order.push_back(key.digest.clone());
        state.bytes = state.bytes.saturating_add(bytes);
        state
            .entries
            .insert(key.digest.clone(), CacheEntry { response, bytes });
        while state.entries.len() > self.max_entries || state.bytes > self.max_bytes {
            let Some(oldest) = state.order.pop_front() else {
                break;
            };
            if let Some(removed) = state.entries.remove(&oldest) {
                state.bytes = state.bytes.saturating_sub(removed.bytes);
            }
        }
    }

    fn lock_state(&self) -> MutexGuard<'_, CacheState> {
        match self.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

impl Default for ResponseCache {
    fn default() -> Self {
        Self::with_limits(DEFAULT_MAX_ENTRIES, DEFAULT_MAX_BYTES)
    }
}

impl fmt::Debug for ResponseCache {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.lock_state();
        formatter
            .debug_struct("ResponseCache")
            .field("entries", &state.entries.len())
            .field("bytes", &state.bytes)
            .field("max_entries", &self.max_entries)
            .field("max_bytes", &self.max_bytes)
            .finish_non_exhaustive()
    }
}

fn cached_size(key: &CacheKey, response: &LlmResponse) -> usize {
    serde_json::to_vec(response).map_or(usize::MAX, |serialized| {
        key.digest.len().saturating_add(serialized.len())
    })
}

fn touch_key(order: &mut VecDeque<String>, digest: &str) {
    remove_key(order, digest);
    order.push_back(digest.to_owned());
}

fn remove_key(order: &mut VecDeque<String>, digest: &str) {
    if let Some(position) = order.iter().position(|key| key == digest) {
        order.remove(position);
    }
}

/// Environment lookup used for endpoint selection without exposing its values.
#[derive(Clone, Default)]
pub(crate) struct RouteEnvironment {
    values: Option<Arc<BTreeMap<String, String>>>,
}

impl RouteEnvironment {
    pub(crate) fn new(values: Option<BTreeMap<String, String>>) -> Self {
        Self {
            values: values.map(Arc::new),
        }
    }

    fn get(&self, name: &str) -> Option<String> {
        match &self.values {
            Some(values) => values.get(name).cloned(),
            None => std::env::var(name).ok(),
        }
    }

    fn selected_base(&self, provider: &str) -> Option<String> {
        let upper = provider
            .chars()
            .map(|character| {
                if character.is_ascii_alphanumeric() {
                    character.to_ascii_uppercase()
                } else {
                    '_'
                }
            })
            .collect::<String>();
        for name in [format!("{upper}_API_BASE"), format!("{upper}_BASE_URL")] {
            if let Some(value) = self.get(&name).filter(|value| !value.is_empty()) {
                return Some(value);
            }
        }
        None
    }
}

impl fmt::Debug for RouteEnvironment {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RouteEnvironment")
            .field("explicit", &self.values.is_some())
            .finish()
    }
}

/// Route settings whose ambient endpoint is resolved at each call.
#[derive(Debug, Clone)]
pub(crate) struct CacheRoute {
    explicit_endpoint: Option<String>,
    provider: String,
    environment: RouteEnvironment,
}

impl CacheRoute {
    pub(crate) fn new(
        model: &str,
        explicit_endpoint: Option<String>,
        environment: Option<BTreeMap<String, String>>,
    ) -> Self {
        Self {
            explicit_endpoint,
            provider: provider_for_model(model),
            environment: RouteEnvironment::new(environment),
        }
    }

    pub(crate) fn with_endpoint(mut self, endpoint: String) -> Self {
        if endpoint.is_empty() {
            self.explicit_endpoint = None;
        } else {
            self.explicit_endpoint = Some(endpoint);
        }
        self
    }

    pub(crate) fn ambient_base(&self) -> Option<String> {
        self.environment.selected_base(&self.provider)
    }

    fn endpoints(&self, request: &LlmRequest) -> (Option<String>, Option<String>) {
        let request_override = request.api_base.is_some() || request.base_url.is_some();
        if request_override {
            let api_base = request
                .api_base
                .as_ref()
                .filter(|base| !base.is_empty())
                .cloned();
            let base_url = request
                .base_url
                .as_ref()
                .filter(|base| !base.is_empty())
                .cloned();
            if api_base.is_none() && base_url.is_none() {
                return (self.ambient_base(), None);
            }
            return (api_base, base_url);
        }
        (
            self.explicit_endpoint
                .clone()
                .or_else(|| self.ambient_base()),
            None,
        )
    }

    fn scope(&self, request: &LlmRequest) -> Option<String> {
        let (api_base, base_url) = self.endpoints(request);
        if api_base.is_none() && base_url.is_none() {
            return None;
        }
        let api_base = api_base.unwrap_or_default();
        let base_url = base_url.unwrap_or_default();
        Some(sha256_str(&format!(
            "api_base:{}:{api_base}base_url:{}:{base_url}",
            api_base.len(),
            base_url.len(),
        )))
    }
}

/// Provider prefix used for native environment endpoint selection.
pub(crate) fn provider_for_model(model: &str) -> String {
    let provider = model
        .split_once('/')
        .map_or("openai", |(provider, _)| provider)
        .to_ascii_lowercase();
    if provider == "openai-chat" {
        "openai".to_owned()
    } else {
        provider
    }
}

/// Effective role settings that must participate in response cache identity.
#[derive(Debug, Clone, Copy, Serialize)]
pub(crate) struct RoleCacheIdentity<'a> {
    role: Role,
    model: &'a str,
    temperature: Option<f64>,
    max_tokens: Option<u32>,
}

impl<'a> RoleCacheIdentity<'a> {
    pub(crate) const fn new(
        role: Role,
        model: &'a str,
        temperature: Option<f64>,
        max_tokens: Option<u32>,
    ) -> Self {
        Self {
            role,
            model,
            temperature,
            max_tokens,
        }
    }
}

/// Digest-only cache key. Trial and rollout values never enter the request body.
#[derive(Debug, Clone)]
pub(crate) struct CacheKey {
    digest: String,
}

impl CacheKey {
    pub(crate) fn new(
        request: &LlmRequest,
        route: &CacheRoute,
        role: RoleCacheIdentity<'_>,
        trial_id: Option<&str>,
        default_rollout_id: Option<&str>,
    ) -> Self {
        let serialized = serde_json::to_string(request).unwrap_or_else(|_| String::new());
        let role_scope = serde_json::to_string(&role).unwrap_or_else(|_| String::new());
        let endpoint_scope = route.scope(request).unwrap_or_default();
        let rollout = request
            .rollout_id
            .as_deref()
            .or(default_rollout_id)
            .unwrap_or_default();
        let material = format!(
            "request:{}:role:{}:endpoint:{}:trial:{}:rollout:{}",
            serialized.len(),
            role_scope.len(),
            endpoint_scope.len(),
            trial_id.map_or(0, str::len),
            rollout.len(),
        );
        let material = format!(
            "{material}{serialized}{role_scope}{endpoint_scope}{}{rollout}",
            trial_id.unwrap_or_default()
        );
        Self {
            digest: sha256_str(&material),
        }
    }
}
