//! Cooperative call budgets, retry policy, and usage accounting.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::error::{LmError, Result};

/// Default per-request timeout in seconds.
pub const DEFAULT_TIMEOUT_SECONDS: f64 = 120.0;
/// Maximum supported request timeout in seconds.
pub const MAX_TIMEOUT_SECONDS: f64 = 1800.0;
/// Default retry count for transient request failures.
pub const DEFAULT_NUM_RETRIES: u32 = 2;
/// Maximum supported retry count.
pub const MAX_NUM_RETRIES: u32 = 8;
/// Default base delay in seconds before the first retry.
pub const DEFAULT_RETRY_BASE_DELAY_SECONDS: f64 = 0.5;
/// Default multiplier between consecutive retry delays.
pub const DEFAULT_RETRY_BACKOFF_MULTIPLIER: f64 = 2.0;
/// Default ceiling in seconds for any single retry delay.
pub const DEFAULT_RETRY_MAX_DELAY_SECONDS: f64 = 30.0;

/// Validate a request timeout in seconds.
pub fn validate_timeout_seconds(seconds: f64) -> Result<f64> {
    if !seconds.is_finite() || seconds <= 0.0 || seconds > MAX_TIMEOUT_SECONDS {
        return Err(LmError::Config(format!(
            "request timeout must be in (0, {MAX_TIMEOUT_SECONDS}] seconds"
        )));
    }
    Ok(seconds)
}

/// Retry and exponential backoff settings for route calls.
#[derive(Debug, Clone, PartialEq)]
pub struct RetryPolicy {
    max_retries: u32,
    base_delay_seconds: f64,
    backoff_multiplier: f64,
    max_delay_seconds: f64,
}

impl RetryPolicy {
    /// Create a retry policy with bounded exponential backoff.
    pub fn new(
        max_retries: u32,
        base_delay_seconds: f64,
        backoff_multiplier: f64,
        max_delay_seconds: f64,
    ) -> Result<Self> {
        if max_retries > MAX_NUM_RETRIES {
            return Err(LmError::Config(format!(
                "retries must be an integer in [0, {MAX_NUM_RETRIES}]"
            )));
        }
        if !base_delay_seconds.is_finite() || base_delay_seconds < 0.0 {
            return Err(LmError::Config(
                "retry base delay must be a finite nonnegative number".to_owned(),
            ));
        }
        if !backoff_multiplier.is_finite() || backoff_multiplier < 1.0 {
            return Err(LmError::Config(
                "retry backoff multiplier must be a finite number >= 1".to_owned(),
            ));
        }
        if !max_delay_seconds.is_finite() || max_delay_seconds < 0.0 {
            return Err(LmError::Config(
                "retry max delay must be a finite nonnegative number".to_owned(),
            ));
        }
        Ok(Self {
            max_retries,
            base_delay_seconds,
            backoff_multiplier,
            max_delay_seconds,
        })
    }

    /// Create a retry policy for a retry count using default backoff settings.
    pub fn from_retries(max_retries: u32) -> Result<Self> {
        Self::new(
            max_retries,
            DEFAULT_RETRY_BASE_DELAY_SECONDS,
            DEFAULT_RETRY_BACKOFF_MULTIPLIER,
            DEFAULT_RETRY_MAX_DELAY_SECONDS,
        )
    }

    /// Configured retry count.
    pub fn max_retries(&self) -> u32 {
        self.max_retries
    }

    /// Total attempts including the initial request.
    pub fn max_attempts(&self) -> u32 {
        self.max_retries.saturating_add(1)
    }

    /// Base delay in seconds.
    pub fn base_delay_seconds(&self) -> f64 {
        self.base_delay_seconds
    }

    /// Backoff multiplier applied per retry.
    pub fn backoff_multiplier(&self) -> f64 {
        self.backoff_multiplier
    }

    /// Maximum delay in seconds.
    pub fn max_delay_seconds(&self) -> f64 {
        self.max_delay_seconds
    }

    /// Delay before a retry, indexed from zero.
    pub fn delay_for_retry(&self, retry_index: u32) -> f64 {
        let mut delay = self.base_delay_seconds;
        for _ in 0..retry_index.min(32) {
            if delay >= self.max_delay_seconds {
                return self.max_delay_seconds;
            }
            delay *= self.backoff_multiplier;
        }
        delay.min(self.max_delay_seconds)
    }

    /// Report whether an HTTP status is eligible for a bounded retry.
    pub const fn is_retryable_status(status: u16) -> bool {
        matches!(status, 408 | 425 | 429 | 500..=599)
    }
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_retries: DEFAULT_NUM_RETRIES,
            base_delay_seconds: DEFAULT_RETRY_BASE_DELAY_SECONDS,
            backoff_multiplier: DEFAULT_RETRY_BACKOFF_MULTIPLIER,
            max_delay_seconds: DEFAULT_RETRY_MAX_DELAY_SECONDS,
        }
    }
}

type Clock = Arc<dyn Fn() -> f64 + Send + Sync>;

#[derive(Debug)]
struct BudgetState {
    calls: BTreeMap<String, u64>,
    observed_usage: BTreeMap<String, ObservedUsage>,
    failures: BTreeMap<String, BTreeMap<String, u64>>,
    exhausted_reason: Option<String>,
    refused: u64,
    identity_failed: bool,
}

/// Cooperative, thread-safe cap on calls and wall-clock time.
#[derive(Clone)]
pub struct CallBudget {
    max_calls: Option<u64>,
    max_seconds: Option<f64>,
    clock: Clock,
    start: f64,
    stop_on_identity_error: Arc<AtomicBool>,
    state: Arc<Mutex<BudgetState>>,
}

impl CallBudget {
    /// Create a budget with optional call and wall-clock limits.
    pub fn new(max_calls: Option<u64>, max_seconds: Option<f64>) -> Result<Self> {
        validate_limits(max_calls, max_seconds)?;
        let clock = monotonic_clock();
        let start = clock();
        Ok(Self::build(max_calls, max_seconds, clock, start))
    }

    /// Create a budget with an injected clock in seconds.
    pub fn with_clock(
        max_calls: Option<u64>,
        max_seconds: Option<f64>,
        clock: impl Fn() -> f64 + Send + Sync + 'static,
    ) -> Result<Self> {
        validate_limits(max_calls, max_seconds)?;
        let clock: Clock = Arc::new(clock);
        let start = clock();
        Ok(Self::build(max_calls, max_seconds, clock, start))
    }

    /// Create a budget with no call or wall-clock limits.
    pub fn unbounded() -> Self {
        let clock = monotonic_clock();
        let start = clock();
        Self::build(None, None, clock, start)
    }

    fn build(max_calls: Option<u64>, max_seconds: Option<f64>, clock: Clock, start: f64) -> Self {
        Self {
            max_calls,
            max_seconds,
            clock,
            start,
            stop_on_identity_error: Arc::new(AtomicBool::new(false)),
            state: Arc::new(Mutex::new(BudgetState {
                calls: BTreeMap::new(),
                observed_usage: BTreeMap::new(),
                failures: BTreeMap::new(),
                exhausted_reason: None,
                refused: 0,
                identity_failed: false,
            })),
        }
    }

    /// Seconds elapsed on the budget clock since construction.
    pub fn elapsed(&self) -> f64 {
        (self.clock)() - self.start
    }

    /// Report whether the budget is exhausted.
    pub fn exhausted(&self) -> bool {
        self.state().exhausted_reason.is_some()
    }

    /// Return the recorded exhaustion reason.
    pub fn exhausted_reason(&self) -> Option<String> {
        self.state().exhausted_reason.clone()
    }

    /// Configure whether one identity failure refuses later calls on this budget.
    pub fn set_stop_on_identity_error(&self, stop: bool) {
        self.stop_on_identity_error.store(stop, Ordering::SeqCst);
    }

    /// Report whether identity failures stop later calls on this budget.
    pub fn stop_on_identity_error(&self) -> bool {
        self.stop_on_identity_error.load(Ordering::SeqCst)
    }

    /// Charge one call to a role, failing closed when the budget is spent.
    pub fn charge(&self, role: &str) -> Result<()> {
        let elapsed = self.elapsed();
        let mut state = self.state();
        if state.identity_failed {
            return Err(LmError::ModelIdentityCheckFailed);
        }
        let total_calls = state
            .calls
            .values()
            .copied()
            .fold(0_u64, u64::saturating_add);
        let wall_reason = self
            .max_seconds
            .filter(|max_seconds| elapsed >= *max_seconds)
            .map(|max_seconds| format!("wall clock {max_seconds}s"));
        let call_reason = self
            .max_calls
            .filter(|max_calls| total_calls >= *max_calls)
            .map(|max_calls| format!("{max_calls} LM calls"));
        if state.exhausted_reason.is_none() {
            state.exhausted_reason = wall_reason.or(call_reason);
        }
        if let Some(reason) = state.exhausted_reason.clone() {
            state.refused = state.refused.saturating_add(1);
            return Err(LmError::budget_exhausted(reason, role));
        }
        let count = state.calls.entry(role.to_owned()).or_insert(0);
        *count = count.saturating_add(1);
        Ok(())
    }

    /// Record a classified failure against a role.
    pub fn record_failure(&self, role: &str, kind: &str) {
        let mut state = self.state();
        let count = state
            .failures
            .entry(role.to_owned())
            .or_default()
            .entry(kind.to_owned())
            .or_insert(0);
        *count = count.saturating_add(1);
    }

    /// Record observed token counters while retaining per-counter coverage.
    pub fn record_usage(&self, role: &str, usage: &UsageSnapshot) {
        if !usage.has_entry() {
            return;
        }
        let mut state = self.state();
        let totals = state.observed_usage.entry(role.to_owned()).or_default();
        totals.entries = totals.entries.saturating_add(1);
        if usage.prompt_is_reported() {
            totals.prompt_tokens = totals.prompt_tokens.saturating_add(usage.prompt_tokens);
            totals.prompt_tokens_entries = totals.prompt_tokens_entries.saturating_add(1);
        }
        if usage.completion_is_reported() {
            totals.completion_tokens = totals
                .completion_tokens
                .saturating_add(usage.completion_tokens);
            totals.completion_tokens_entries = totals.completion_tokens_entries.saturating_add(1);
        }
        if let Some(tokens) = usage.cached_tokens {
            totals.cache_read_tokens = totals.cache_read_tokens.saturating_add(tokens);
            totals.cache_read_tokens_entries = totals.cache_read_tokens_entries.saturating_add(1);
        }
        if let Some(tokens) = usage.cache_write_tokens {
            totals.cache_write_tokens = totals.cache_write_tokens.saturating_add(tokens);
            totals.cache_write_tokens_entries = totals.cache_write_tokens_entries.saturating_add(1);
        }
    }

    /// Record an error against a role using its upstream error class name.
    pub fn record_error(&self, role: &str, error: &LmError) {
        if matches!(error, LmError::ModelIdentity { .. }) && self.stop_on_identity_error() {
            self.state().identity_failed = true;
        }
        self.record_failure(role, error.kind());
    }

    /// Return a metrics-safe snapshot of the budget.
    pub fn snapshot(&self) -> BudgetSnapshot {
        let state = self.state();
        let calls = state.calls.clone();
        let total_calls = calls.values().copied().fold(0_u64, u64::saturating_add);
        let failures = state.failures.clone();
        let observed_usage = state.observed_usage.clone();
        let refused_calls = state.refused;
        let exhausted_reason = state.exhausted_reason.clone();
        drop(state);
        BudgetSnapshot {
            max_calls: self.max_calls,
            max_seconds: self.max_seconds,
            calls,
            observed_usage,
            total_calls,
            failures,
            refused_calls,
            elapsed_seconds: round_millis(self.elapsed()),
            exhausted: exhausted_reason.is_some(),
            exhausted_reason,
        }
    }

    fn state(&self) -> MutexGuard<'_, BudgetState> {
        match self.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

impl fmt::Debug for CallBudget {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let snapshot = self.snapshot();
        formatter
            .debug_struct("CallBudget")
            .field("max_calls", &self.max_calls)
            .field("max_seconds", &self.max_seconds)
            .field("clock", &"<clock>")
            .field("start", &self.start)
            .field("state", &snapshot)
            .finish_non_exhaustive()
    }
}

impl Default for CallBudget {
    fn default() -> Self {
        Self::unbounded()
    }
}

fn validate_limits(max_calls: Option<u64>, max_seconds: Option<f64>) -> Result<()> {
    if max_calls == Some(0) {
        return Err(LmError::Config(
            "max LM calls must be a positive integer".to_owned(),
        ));
    }
    if max_seconds.is_some_and(|seconds| !seconds.is_finite() || seconds <= 0.0) {
        return Err(LmError::Config(
            "max wall seconds must be a positive finite number".to_owned(),
        ));
    }
    Ok(())
}

fn monotonic_clock() -> Clock {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    let origin = *ORIGIN.get_or_init(Instant::now);
    Arc::new(move || origin.elapsed().as_secs_f64())
}

fn round_millis(seconds: f64) -> f64 {
    (seconds * 1000.0).round() / 1000.0
}

/// Observed provider token totals and the number of entries reporting each counter.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservedUsage {
    /// Responses carrying any provider usage object.
    pub entries: u64,
    /// Sum of reported prompt tokens.
    pub prompt_tokens: u64,
    /// Responses carrying the prompt token counter.
    pub prompt_tokens_entries: u64,
    /// Sum of reported completion tokens.
    pub completion_tokens: u64,
    /// Responses carrying the completion token counter.
    pub completion_tokens_entries: u64,
    /// Sum of reported cached prompt tokens.
    pub cache_read_tokens: u64,
    /// Responses carrying the cached prompt counter, including explicit zero.
    pub cache_read_tokens_entries: u64,
    /// Sum of reported cache-write tokens.
    pub cache_write_tokens: u64,
    /// Responses carrying the cache-write counter, including explicit zero.
    pub cache_write_tokens_entries: u64,
}

/// Metrics-safe view of a call budget.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BudgetSnapshot {
    /// Maximum number of calls, when bounded.
    pub max_calls: Option<u64>,
    /// Maximum wall-clock seconds, when bounded.
    pub max_seconds: Option<f64>,
    /// Calls charged per role.
    pub calls: BTreeMap<String, u64>,
    /// Provider token usage and field coverage by role.
    pub observed_usage: BTreeMap<String, ObservedUsage>,
    /// Total calls across all roles.
    pub total_calls: u64,
    /// Failure counts per role and upstream error class.
    pub failures: BTreeMap<String, BTreeMap<String, u64>>,
    /// Calls refused after exhaustion.
    pub refused_calls: u64,
    /// Elapsed wall-clock seconds rounded to milliseconds.
    pub elapsed_seconds: f64,
    /// Whether the budget is exhausted.
    pub exhausted: bool,
    /// Recorded exhaustion reason.
    pub exhausted_reason: Option<String>,
}

/// Token and cost usage reported for one request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct UsageSnapshot {
    /// Prompt tokens consumed.
    pub prompt_tokens: u64,
    /// Completion tokens produced.
    pub completion_tokens: u64,
    /// Total tokens consumed.
    pub total_tokens: u64,
    /// Cached prompt tokens when reported.
    pub cached_tokens: Option<u64>,
    /// Cache-write prompt tokens when reported.
    pub cache_write_tokens: Option<u64>,
    /// Reported cost when available.
    pub cost: Option<f64>,
    /// Whether the prompt token counter was present.
    #[serde(default)]
    pub prompt_reported: bool,
    /// Whether the completion token counter was present.
    #[serde(default)]
    pub completion_reported: bool,
    /// Legacy combined presence flag for callers predating independent counters.
    #[serde(default, skip_serializing)]
    pub reported: bool,
}

impl UsageSnapshot {
    /// Create usage from prompt and completion counts.
    pub fn new(prompt_tokens: u64, completion_tokens: u64) -> Self {
        Self::from_token_counts(Some(prompt_tokens), Some(completion_tokens))
    }

    /// Create usage while preserving independent prompt and completion presence.
    pub fn from_token_counts(prompt_tokens: Option<u64>, completion_tokens: Option<u64>) -> Self {
        let prompt_value = prompt_tokens.unwrap_or_default();
        let completion_value = completion_tokens.unwrap_or_default();
        Self {
            prompt_tokens: prompt_value,
            completion_tokens: completion_value,
            total_tokens: prompt_value.saturating_add(completion_value),
            prompt_reported: prompt_tokens.is_some(),
            completion_reported: completion_tokens.is_some(),
            reported: prompt_tokens.is_some() && completion_tokens.is_some(),
            ..Self::default()
        }
    }

    /// Set the reported cost.
    pub fn with_cost(mut self, cost: f64) -> Self {
        self.cost = Some(cost);
        self
    }

    /// Set reported cache counters.
    pub fn with_cache(mut self, cached_tokens: u64, cache_write_tokens: u64) -> Self {
        self.cached_tokens = Some(cached_tokens);
        self.cache_write_tokens = Some(cache_write_tokens);
        self
    }

    /// Return the normalized token total.
    pub fn token_total(&self) -> u64 {
        self.total_tokens
            .max(self.prompt_tokens.saturating_add(self.completion_tokens))
    }

    pub(crate) fn prompt_is_reported(&self) -> bool {
        self.prompt_reported || self.reported
    }

    pub(crate) fn completion_is_reported(&self) -> bool {
        self.completion_reported || self.reported
    }

    pub(crate) fn has_entry(&self) -> bool {
        self.prompt_is_reported()
            || self.completion_is_reported()
            || self.cached_tokens.is_some()
            || self.cache_write_tokens.is_some()
            || self.cost.is_some()
    }

    /// Report whether no tokens, cache counters, or cost were reported.
    pub fn is_empty(&self) -> bool {
        self.token_total() == 0
            && self.cached_tokens.is_none_or(|value| value == 0)
            && self.cache_write_tokens.is_none_or(|value| value == 0)
            && self.cost.is_none_or(|cost| cost.abs() <= 0.0)
    }
}

#[derive(Debug)]
struct TokenState {
    usage: UsageSnapshot,
    tokens_used: u64,
    refused: u64,
    exhausted_reason: Option<String>,
}

/// Guard that charges calls and accumulated usage against shared limits.
#[derive(Clone)]
pub struct BudgetGuard {
    calls: CallBudget,
    max_tokens: Option<u64>,
    state: Arc<Mutex<TokenState>>,
}

impl BudgetGuard {
    /// Create a guard from a call budget and an optional token ceiling.
    pub fn new(calls: CallBudget, max_tokens: Option<u64>) -> Result<Self> {
        if max_tokens == Some(0) {
            return Err(LmError::Config(
                "max LM tokens must be a positive integer".to_owned(),
            ));
        }
        Ok(Self {
            calls,
            max_tokens,
            state: new_token_state(),
        })
    }

    /// Create a guard with no call or token limits.
    pub fn unlimited() -> Self {
        Self {
            calls: CallBudget::unbounded(),
            max_tokens: None,
            state: new_token_state(),
        }
    }

    /// Return the shared call budget.
    pub fn call_budget(&self) -> &CallBudget {
        &self.calls
    }

    /// Return the configured token ceiling.
    pub fn max_tokens(&self) -> Option<u64> {
        self.max_tokens
    }

    /// Return total tokens charged against the guard.
    pub fn tokens_used(&self) -> u64 {
        self.token_state().tokens_used
    }

    /// Return remaining tokens when a ceiling is configured.
    pub fn remaining_tokens(&self) -> Option<u64> {
        let max_tokens = self.max_tokens?;
        Some(max_tokens.saturating_sub(self.tokens_used()))
    }

    /// Return cumulative usage recorded through the guard.
    pub fn usage(&self) -> UsageSnapshot {
        self.token_state().usage
    }

    /// Report whether any guard dimension is exhausted.
    pub fn exhausted(&self) -> bool {
        self.calls.exhausted() || self.token_state().exhausted_reason.is_some()
    }

    /// Return the recorded exhaustion reason, preferring the call budget.
    pub fn exhausted_reason(&self) -> Option<String> {
        if let Some(reason) = self.calls.exhausted_reason() {
            return Some(reason);
        }
        self.token_state().exhausted_reason.clone()
    }

    /// Charge one call to a role, failing closed when calls or tokens are spent.
    pub fn charge(&self, role: &str) -> Result<()> {
        let mut state = self.token_state();
        if let Some(reason) = state.exhausted_reason.clone() {
            state.refused = state.refused.saturating_add(1);
            return Err(LmError::budget_exhausted(reason, role));
        }
        drop(state);
        self.calls.charge(role)
    }

    /// Account one response's usage and mark token exhaustion when reached.
    pub fn record_usage(&self, usage: &UsageSnapshot) {
        let mut state = self.token_state();
        let tokens = usage.token_total();
        state.tokens_used = state.tokens_used.saturating_add(tokens);
        state.usage.prompt_tokens = state
            .usage
            .prompt_tokens
            .saturating_add(usage.prompt_tokens);
        state.usage.completion_tokens = state
            .usage
            .completion_tokens
            .saturating_add(usage.completion_tokens);
        state.usage.total_tokens = state.usage.total_tokens.saturating_add(tokens);
        state.usage.prompt_reported |= usage.prompt_is_reported();
        state.usage.completion_reported |= usage.completion_is_reported();
        state.usage.reported = state.usage.prompt_reported && state.usage.completion_reported;
        state.usage.cached_tokens =
            combine_optional(state.usage.cached_tokens, usage.cached_tokens);
        state.usage.cache_write_tokens =
            combine_optional(state.usage.cache_write_tokens, usage.cache_write_tokens);
        state.usage.cost = combine_cost(state.usage.cost, usage.cost);
        let tokens_used = state.tokens_used;
        if state.exhausted_reason.is_none() {
            state.exhausted_reason = self
                .max_tokens
                .filter(|max_tokens| tokens_used >= *max_tokens)
                .map(|max_tokens| format!("{max_tokens} tokens"));
        }
    }

    /// Return a metrics-safe snapshot of the guard.
    pub fn snapshot(&self) -> GuardSnapshot {
        let (usage, tokens_used, refused_token_calls, token_exhausted_reason) = {
            let state = self.token_state();
            (
                state.usage,
                state.tokens_used,
                state.refused,
                state.exhausted_reason.clone(),
            )
        };
        let budget = self.calls.snapshot();
        let exhausted = budget.exhausted || token_exhausted_reason.is_some();
        GuardSnapshot {
            budget,
            usage,
            max_tokens: self.max_tokens,
            tokens_used,
            refused_token_calls,
            token_exhausted_reason,
            exhausted,
        }
    }

    fn token_state(&self) -> MutexGuard<'_, TokenState> {
        match self.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

impl fmt::Debug for BudgetGuard {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let snapshot = self.snapshot();
        formatter
            .debug_struct("BudgetGuard")
            .field("calls", &snapshot.budget)
            .field("max_tokens", &self.max_tokens)
            .field("state", &snapshot)
            .finish()
    }
}

impl Default for BudgetGuard {
    fn default() -> Self {
        Self::unlimited()
    }
}

/// Metrics-safe view of a guard, including token accounting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuardSnapshot {
    /// Call-budget snapshot.
    pub budget: BudgetSnapshot,
    /// Cumulative usage recorded through the guard.
    pub usage: UsageSnapshot,
    /// Maximum tokens, when bounded.
    pub max_tokens: Option<u64>,
    /// Total tokens charged against the guard.
    pub tokens_used: u64,
    /// Calls refused because the token ceiling was reached.
    pub refused_token_calls: u64,
    /// Token exhaustion reason.
    pub token_exhausted_reason: Option<String>,
    /// Whether any guard dimension is exhausted.
    pub exhausted: bool,
}

fn new_token_state() -> Arc<Mutex<TokenState>> {
    Arc::new(Mutex::new(TokenState {
        usage: UsageSnapshot::default(),
        tokens_used: 0,
        refused: 0,
        exhausted_reason: None,
    }))
}

fn combine_optional(current: Option<u64>, added: Option<u64>) -> Option<u64> {
    match (current, added) {
        (Some(left), Some(right)) => Some(left.saturating_add(right)),
        (Some(left), None) => Some(left),
        (None, Some(right)) => Some(right),
        (None, None) => None,
    }
}

fn combine_cost(current: Option<f64>, added: Option<f64>) -> Option<f64> {
    match (current, added) {
        (Some(left), Some(right)) if right.is_finite() => Some(left + right),
        (Some(left), _) => Some(left),
        (None, Some(right)) if right.is_finite() => Some(right),
        (None, _) => None,
    }
}
