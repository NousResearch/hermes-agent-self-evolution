//! Native request and response types, the synchronous client trait, and deterministic replay fixtures.

use std::collections::VecDeque;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::budget::UsageSnapshot;
use crate::error::{LmError, Result};

/// One chat message with a role and text content.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    /// Message role such as `system` or `user`.
    pub role: String,
    /// Message text.
    pub content: String,
}

impl ChatMessage {
    /// Create a message with an explicit role and content.
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }

    /// Create a system message.
    pub fn system(content: impl Into<String>) -> Self {
        Self::new("system", content)
    }

    /// Create a user message.
    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }
}

/// A native chat-completions request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlmRequest {
    /// Configured identifier sent to the endpoint.
    pub model: String,
    /// Ordered conversation messages.
    pub messages: Vec<ChatMessage>,
    /// Output token ceiling when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// Sampling temperature when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// Whether the response is streamed.
    #[serde(default)]
    pub stream: bool,
    /// Reasoning effort setting when set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// Per-call endpoint override used only for cache scoping and client dispatch.
    #[serde(default, skip_serializing)]
    pub api_base: Option<String>,
    /// Alternate per-call endpoint override used only for cache scoping and dispatch.
    #[serde(default, skip_serializing)]
    pub base_url: Option<String>,
    /// Caller-owned cache partition; never sent in the model request.
    #[serde(default, skip_serializing)]
    pub rollout_id: Option<String>,
}

impl LlmRequest {
    /// Create a non-streaming request for one identifier and message list.
    pub fn new(model: impl Into<String>, messages: Vec<ChatMessage>) -> Self {
        Self {
            model: model.into(),
            messages,
            max_tokens: None,
            temperature: None,
            stream: false,
            reasoning_effort: None,
            api_base: None,
            base_url: None,
            rollout_id: None,
        }
    }

    /// Set the output token ceiling.
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Set the sampling temperature.
    pub fn with_temperature(mut self, temperature: f64) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Set the streaming flag.
    pub fn with_stream(mut self, stream: bool) -> Self {
        self.stream = stream;
        self
    }

    /// Set the reasoning effort value.
    pub fn with_reasoning_effort(mut self, effort: impl Into<String>) -> Self {
        self.reasoning_effort = Some(effort.into());
        self
    }

    /// Override the endpoint for this call's route and cache scope.
    pub fn with_api_base(mut self, api_base: impl Into<String>) -> Self {
        self.api_base = Some(api_base.into());
        self
    }

    /// Override the alternate endpoint setting for this call's cache scope.
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    /// Compose a caller rollout partition with any factory trial partition.
    pub fn with_rollout_id(mut self, rollout_id: impl Into<String>) -> Self {
        self.rollout_id = Some(rollout_id.into());
        self
    }
}

/// A normalized completion response with independent raw provider provenance.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LlmResponse {
    /// Normalized identifier when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Assembled text content.
    #[serde(default)]
    pub text: String,
    /// Normalized finish reason when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    /// Identifier copied only from the raw provider payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_model: Option<String>,
    /// Finish reason copied only from the raw provider payload's first choice.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_finish_reason: Option<String>,
    /// Token and cost usage for the response.
    #[serde(default)]
    pub usage: UsageSnapshot,
    /// Receipt digest when the route records one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt_sha256: Option<String>,
    /// Elapsed request seconds when recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f64>,
    /// Whether this is a legacy string-style response without provider metadata.
    #[serde(default, skip_serializing)]
    pub legacy: bool,
}

impl LlmResponse {
    /// Create a legacy response with text and optional usage and no provider metadata.
    pub fn new(text: impl Into<String>, usage: UsageSnapshot) -> Self {
        Self {
            text: text.into(),
            usage,
            legacy: true,
            ..Self::default()
        }
    }

    /// Set normalized and raw identifiers observed in the provider payload.
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.provider_model = Some(model.into());
        self.model.clone_from(&self.provider_model);
        self.legacy = false;
        self
    }

    /// Set normalized and raw finish reasons observed in the provider payload.
    pub fn with_finish_reason(mut self, finish_reason: impl Into<String>) -> Self {
        self.provider_finish_reason = Some(finish_reason.into());
        self.finish_reason.clone_from(&self.provider_finish_reason);
        self.legacy = false;
        self
    }

    /// Set an optional raw finish reason while retaining normalized response checks.
    pub fn with_optional_finish_reason(mut self, finish_reason: Option<String>) -> Self {
        self.provider_finish_reason = finish_reason;
        self.finish_reason.clone_from(&self.provider_finish_reason);
        self.legacy = false;
        self
    }

    /// Set raw provider provenance independently of normalized response fields.
    pub fn with_provider_provenance(
        mut self,
        provider_model: Option<String>,
        provider_finish_reason: Option<String>,
    ) -> Self {
        self.provider_model = provider_model;
        self.provider_finish_reason = provider_finish_reason;
        self.legacy = false;
        self
    }

    /// Set the receipt digest.
    pub fn with_receipt_sha256(mut self, digest: impl Into<String>) -> Self {
        self.receipt_sha256 = Some(digest.into());
        self
    }

    /// Set the elapsed request seconds.
    pub fn with_seconds(mut self, seconds: f64) -> Self {
        self.seconds = Some(seconds);
        self
    }

    /// Fail closed unless raw provider provenance reports a normal stop.
    pub fn check_complete(&self) -> Result<()> {
        if self.legacy {
            return Ok(());
        }
        match self.provider_finish_reason.as_deref() {
            Some("stop") => Ok(()),
            Some("length") => Err(LmError::IncompleteGeneration),
            _ => Err(LmError::IncompleteResponse),
        }
    }

    /// Require an exact raw provider identifier for a pinned role.
    pub fn check_identity(&self, role: &str, expected: &str) -> Result<()> {
        if self.provider_model.as_deref() == Some(expected) {
            Ok(())
        } else {
            Err(LmError::ModelIdentity {
                role: role.to_owned(),
            })
        }
    }
}

/// Synchronous client that executes one native request at a time.
pub trait LlmClient {
    /// Execute a request and return a normalized response.
    fn complete(&self, request: &LlmRequest) -> Result<LlmResponse>;
}

impl<T: LlmClient + ?Sized> LlmClient for &T {
    fn complete(&self, request: &LlmRequest) -> Result<LlmResponse> {
        T::complete(*self, request)
    }
}

#[derive(Debug)]
struct MockState {
    queue: VecDeque<Result<LlmResponse>>,
    requests: Vec<LlmRequest>,
}

/// Deterministic replayer that returns scripted outcomes in first-in, first-out order.
#[derive(Debug)]
pub struct MockLlm {
    state: Mutex<MockState>,
}

impl MockLlm {
    /// Create a replayer from scripted responses.
    pub fn new(responses: impl IntoIterator<Item = LlmResponse>) -> Self {
        Self::from_outcomes(responses.into_iter().map(Ok))
    }

    /// Create a replayer from scripted successes and failures.
    pub fn from_outcomes(outcomes: impl IntoIterator<Item = Result<LlmResponse>>) -> Self {
        let state = MockState {
            queue: outcomes.into_iter().collect(),
            requests: Vec::new(),
        };
        Self {
            state: Mutex::new(state),
        }
    }

    /// Append one scripted response to the queue.
    pub fn push(&self, response: LlmResponse) {
        self.lock_state().queue.push_back(Ok(response));
    }

    /// Append one scripted failure to the queue.
    pub fn push_error(&self, error: LmError) {
        self.lock_state().queue.push_back(Err(error));
    }

    /// Return the number of queued outcomes.
    pub fn remaining(&self) -> usize {
        self.lock_state().queue.len()
    }

    /// Return a copy of all recorded requests in call order.
    pub fn requests(&self) -> Vec<LlmRequest> {
        self.lock_state().requests.clone()
    }

    /// Remove and return all recorded requests in call order.
    pub fn take_requests(&self) -> Vec<LlmRequest> {
        let mut state = self.lock_state();
        std::mem::take(&mut state.requests)
    }

    /// Execute one request against the FIFO queue, recording it first.
    pub fn complete(&self, request: &LlmRequest) -> Result<LlmResponse> {
        self.replay(request)
    }

    fn replay(&self, request: &LlmRequest) -> Result<LlmResponse> {
        let mut state = self.lock_state();
        state.requests.push(request.clone());
        let Some(outcome) = state.queue.pop_front() else {
            return Err(LmError::MockExhausted);
        };
        outcome
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, MockState> {
        match self.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

impl Default for MockLlm {
    fn default() -> Self {
        Self::from_outcomes(Vec::new())
    }
}

impl LlmClient for MockLlm {
    fn complete(&self, request: &LlmRequest) -> Result<LlmResponse> {
        self.replay(request)
    }
}
