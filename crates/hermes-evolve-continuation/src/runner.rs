//! Episode runner, call budget, replay verification, and route clients.
//!
//! An episode starts from the checkpoint built by [`crate::tasks::build_checkpoint`],
//! applies one context policy, then lets the model act for at most
//! `spec.budget` actions (one model call per action). The terminal objective
//! is the environment's [`Env::is_goal`](crate::envs::Env::is_goal) after real
//! state transitions.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt;
use std::io::Write as _;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use hermes_evolve_core::local_probe::LOCAL_MODELS;
use hermes_evolve_lm::client::ChatMessage;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::envs::{ERROR, VIOLATION, parse_action};
use crate::error::{ContinuationError, Result};
use crate::policies::{POLICY_NAMES, call_default_policy};
use crate::pyjson::PyJson;
use crate::pytext;
use crate::tasks::{Spec, build_checkpoint, load_split};
use crate::transport::{
    BuiltinTransport, HttpBodyFraming, HttpRequest, HttpTransport, ensure_request_size,
};

/// Loopback base URL allowed by the local client.
pub const LOCAL_OLLAMA: &str = "http://127.0.0.1:11434";
/// Local generation allowlist.
pub const ALLOWED_MODELS: [&str; 2] = LOCAL_MODELS;
/// Default local generation limit per action.
pub const NUM_PREDICT: u32 = 32;
/// Context window bound used for generation limits.
pub const NUM_CTX: u32 = 8192;
/// Default request timeout in seconds for local calls.
pub const DEFAULT_TIMEOUT_SECONDS: f64 = 120.0;

/// Parse one continuation JSON record, rejecting duplicate keys and non-objects.
pub fn load_record(raw: &str) -> Result<Value> {
    hermes_evolve_lm::nous::parse_record(raw).map_err(ContinuationError::from_lm)
}

/// Validate a JSON generation limit value.
///
/// `value` must be a JSON integer from 1 to 4096; booleans, floats, strings,
/// and negative numbers are rejected.
pub fn validate_num_predict(value: &Value) -> Result<u32> {
    let message = "num_predict must be an integer from 1 to 4096";
    let Some(limit) = value.as_u64() else {
        return Err(ContinuationError::value(message));
    };
    let limit_u32 = u32::try_from(limit).map_err(|_| ContinuationError::value(message))?;
    hermes_evolve_lm::nous::validate_num_predict(limit_u32).map_err(ContinuationError::from_lm)
}

/// Validate a typed generation limit.
pub fn validate_num_predict_u32(value: u32) -> Result<u32> {
    hermes_evolve_lm::nous::validate_num_predict(value).map_err(ContinuationError::from_lm)
}

/// Hard shared cap on model calls; checked before each call.
#[derive(Debug)]
pub struct CallBudget {
    max_calls: i64,
    used: Cell<u64>,
}

impl CallBudget {
    /// Create a budget with an explicit global call cap.
    pub fn new(max_calls: i64) -> Self {
        Self {
            max_calls,
            used: Cell::new(0),
        }
    }

    /// Return the configured call cap.
    pub fn max_calls(&self) -> i64 {
        self.max_calls
    }

    /// Return the number of calls charged so far.
    pub fn used(&self) -> u64 {
        self.used.get()
    }

    /// Charge one call, failing closed when the cap is exhausted.
    pub fn take(&self) -> Result<()> {
        if i128::from(self.used.get()) >= i128::from(self.max_calls) {
            return Err(ContinuationError::BudgetExceeded(format!(
                "call budget {} exhausted",
                self.max_calls
            )));
        }
        let next = self
            .used
            .get()
            .checked_add(1)
            .ok_or_else(|| ContinuationError::runtime("call budget counter overflow"))?;
        self.used.set(next);
        Ok(())
    }
}

/// Normalized outcome of one model call.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelOutput {
    /// Reply text.
    pub text: String,
    /// Incompleteness marker (`length` or `empty`) when applicable.
    pub incomplete: Option<String>,
    /// Prompt tokens as reported by the model surface.
    pub prompt_tokens: Option<Value>,
    /// Output tokens as reported by the model surface.
    pub output_tokens: Option<Value>,
    /// Receipt digest when the route records one.
    pub receipt_sha256: Option<String>,
    /// Elapsed request seconds when recorded.
    pub seconds: Option<f64>,
}

/// One continuation model producing an action reply per call.
pub trait Model {
    /// Identifier recorded in episodes and reports.
    fn name(&self) -> &str;

    /// Generation limit configured for this model, when known.
    fn num_predict(&self) -> Option<u32> {
        let _ = self;
        None
    }

    /// Produce one reply for the current conversation messages.
    fn call(&self, messages: &[ChatMessage]) -> Result<ModelOutput>;
}

/// Conversion of a scripted reply value into a fallible response.
pub trait ScriptedReply {
    /// Convert the closure return value into a reply result.
    fn into_reply(self) -> Result<String>;
}

impl ScriptedReply for Result<String> {
    fn into_reply(self) -> Result<String> {
        self
    }
}

impl ScriptedReply for String {
    fn into_reply(self) -> Result<String> {
        Ok(self)
    }
}

impl ScriptedReply for &str {
    fn into_reply(self) -> Result<String> {
        Ok(self.to_owned())
    }
}

/// Deterministic offline responder backed by a reply closure.
pub struct ScriptedAgent<F> {
    name: String,
    num_predict: Option<u32>,
    respond: F,
}

impl<F> ScriptedAgent<F> {
    /// Create an offline responder with an explicit name and reply closure.
    pub fn new(name: impl Into<String>, respond: F) -> Self {
        Self {
            name: name.into(),
            num_predict: None,
            respond,
        }
    }

    /// Set the recorded generation limit.
    pub fn with_num_predict(mut self, num_predict: u32) -> Self {
        self.num_predict = Some(num_predict);
        self
    }
}

impl<F, R> Model for ScriptedAgent<F>
where
    F: Fn(&[ChatMessage]) -> R,
    R: ScriptedReply,
{
    fn name(&self) -> &str {
        &self.name
    }

    fn num_predict(&self) -> Option<u32> {
        self.num_predict
    }

    fn call(&self, messages: &[ChatMessage]) -> Result<ModelOutput> {
        Ok(ModelOutput {
            text: (self.respond)(messages).into_reply()?,
            incomplete: None,
            prompt_tokens: None,
            output_tokens: None,
            receipt_sha256: None,
            seconds: Some(0.0),
        })
    }
}

/// One measured continuation episode.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Episode {
    /// Instance identifier.
    pub instance: String,
    /// Task family identifier.
    pub family: String,
    /// Policy arm label.
    pub policy: String,
    /// Model identifier.
    pub model: String,
    /// Whether the episode reached its goal.
    #[serde(default)]
    pub success: bool,
    /// Whether a declared rule was broken.
    #[serde(default)]
    pub violation: bool,
    /// Turns taken by the episode.
    #[serde(default)]
    pub turns: u64,
    /// Model calls charged by the episode.
    #[serde(default)]
    pub calls: u64,
    /// Replies that failed action parsing.
    #[serde(default)]
    pub parse_errors: u64,
    /// Action budget granted to the episode.
    #[serde(default)]
    pub budget: u64,
    /// Character count of the initial checkpoint messages.
    #[serde(default)]
    pub checkpoint_chars: u64,
    /// Message count of the initial checkpoint messages.
    #[serde(default)]
    pub checkpoint_messages: u64,
    /// Prompt tokens metered for the episode.
    #[serde(default)]
    pub prompt_tokens: u64,
    /// Output tokens metered for the episode.
    #[serde(default)]
    pub output_tokens: u64,
    /// Calls that reported a prompt token count.
    #[serde(default)]
    pub prompt_tokens_reported_calls: u64,
    /// Episode status; only `ran` episodes are scored.
    #[serde(default = "default_status")]
    pub status: String,
    /// Recorded action labels in order.
    #[serde(default)]
    pub actions: Vec<String>,
    /// Generation limit recorded for the episode.
    #[serde(default)]
    pub num_predict: Option<u32>,
    /// Ordered receipt digests when the route reports them.
    #[serde(default)]
    pub receipt_sha256: Vec<String>,
    /// Parsed actions rejected by the environment.
    #[serde(default)]
    pub rejected_actions: usize,
}

/// Default status applied when an episode record omits it.
fn default_status() -> String {
    "ran".to_owned()
}

impl Episode {
    /// Create an episode initialized with the reference defaults.
    pub fn new(instance: &str, family: &str, policy: &str, model: &str) -> Self {
        Self {
            instance: instance.to_owned(),
            family: family.to_owned(),
            policy: policy.to_owned(),
            model: model.to_owned(),
            success: false,
            violation: false,
            turns: 0,
            calls: 0,
            parse_errors: 0,
            budget: 0,
            checkpoint_chars: 0,
            checkpoint_messages: 0,
            prompt_tokens: 0,
            output_tokens: 0,
            prompt_tokens_reported_calls: 0,
            status: "ran".to_owned(),
            actions: Vec::new(),
            num_predict: None,
            receipt_sha256: Vec::new(),
            rejected_actions: 0,
        }
    }

    /// Convert the episode to a JSON value with dataclass field names.
    pub fn to_value(&self) -> Result<Value> {
        serde_json::to_value(self).map_err(ContinuationError::from)
    }

    /// Render the stored JSONL row, omitting an empty receipt digest list.
    pub fn to_stored_row_json(&self) -> String {
        self.row_pyjson(false).to_string_unsorted()
    }

    /// Render the full JSON record, including an empty receipt digest list.
    pub fn to_record_json(&self) -> String {
        self.row_pyjson(true).to_string_unsorted()
    }

    /// Build the ordered JSON tree for this episode.
    fn row_pyjson(&self, include_empty_receipts: bool) -> PyJson {
        let mut entries: Vec<(String, PyJson)> = vec![
            ("instance".to_owned(), PyJson::Str(self.instance.clone())),
            ("family".to_owned(), PyJson::Str(self.family.clone())),
            ("policy".to_owned(), PyJson::Str(self.policy.clone())),
            ("model".to_owned(), PyJson::Str(self.model.clone())),
            ("success".to_owned(), PyJson::Bool(self.success)),
            ("violation".to_owned(), PyJson::Bool(self.violation)),
            ("turns".to_owned(), PyJson::Int(i128::from(self.turns))),
            ("calls".to_owned(), PyJson::Int(i128::from(self.calls))),
            (
                "parse_errors".to_owned(),
                PyJson::Int(i128::from(self.parse_errors)),
            ),
            ("budget".to_owned(), PyJson::Int(i128::from(self.budget))),
            (
                "checkpoint_chars".to_owned(),
                PyJson::Int(i128::from(self.checkpoint_chars)),
            ),
            (
                "checkpoint_messages".to_owned(),
                PyJson::Int(i128::from(self.checkpoint_messages)),
            ),
            (
                "prompt_tokens".to_owned(),
                PyJson::Int(i128::from(self.prompt_tokens)),
            ),
            (
                "output_tokens".to_owned(),
                PyJson::Int(i128::from(self.output_tokens)),
            ),
            (
                "prompt_tokens_reported_calls".to_owned(),
                PyJson::Int(i128::from(self.prompt_tokens_reported_calls)),
            ),
            ("status".to_owned(), PyJson::Str(self.status.clone())),
            (
                "actions".to_owned(),
                PyJson::Array(
                    self.actions
                        .iter()
                        .map(|action| PyJson::Str(action.clone()))
                        .collect(),
                ),
            ),
            (
                "num_predict".to_owned(),
                self.num_predict
                    .map_or(PyJson::Null, |limit| PyJson::Int(i128::from(limit))),
            ),
        ];
        if include_empty_receipts || !self.receipt_sha256.is_empty() {
            entries.push((
                "receipt_sha256".to_owned(),
                PyJson::Array(
                    self.receipt_sha256
                        .iter()
                        .map(|digest| PyJson::Str(digest.clone()))
                        .collect(),
                ),
            ));
        }
        entries.push((
            "rejected_actions".to_owned(),
            PyJson::Int(i128::try_from(self.rejected_actions).unwrap_or(i128::MAX)),
        ));
        PyJson::Object(entries)
    }
}

/// Chat client restricted to the loopback Ollama server and an allowlist.
pub struct OllamaLocal {
    name: String,
    base_url: String,
    timeout: f64,
    num_predict: u32,
    transport: Arc<dyn HttpTransport>,
}

impl fmt::Debug for OllamaLocal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OllamaLocal")
            .field("name", &self.name)
            .field("base_url", &self.base_url)
            .field("timeout", &self.timeout)
            .field("num_predict", &self.num_predict)
            .finish_non_exhaustive()
    }
}

impl OllamaLocal {
    /// Create a client with the default loopback endpoint and limit.
    pub fn new(model: &str) -> Result<Self> {
        Self::with_options(model, LOCAL_OLLAMA, DEFAULT_TIMEOUT_SECONDS, NUM_PREDICT)
    }

    /// Create a client with explicit endpoint, timeout, and limit settings.
    pub fn with_options(
        model: &str,
        base_url: &str,
        timeout: f64,
        num_predict: u32,
    ) -> Result<Self> {
        Self::build(
            model,
            base_url,
            timeout,
            num_predict,
            Arc::new(BuiltinTransport),
        )
    }

    /// Create a client with an injected transport for deterministic testing.
    pub fn with_transport(
        model: &str,
        num_predict: u32,
        transport: Arc<dyn HttpTransport>,
    ) -> Result<Self> {
        Self::build(
            model,
            LOCAL_OLLAMA,
            DEFAULT_TIMEOUT_SECONDS,
            num_predict,
            transport,
        )
    }

    /// Create a client with explicit settings and an injected transport.
    pub fn with_options_and_transport(
        model: &str,
        base_url: &str,
        timeout: f64,
        num_predict: u32,
        transport: Arc<dyn HttpTransport>,
    ) -> Result<Self> {
        Self::build(model, base_url, timeout, num_predict, transport)
    }

    /// Validate settings and construct one local client.
    fn build(
        model: &str,
        base_url: &str,
        timeout: f64,
        num_predict: u32,
        transport: Arc<dyn HttpTransport>,
    ) -> Result<Self> {
        let limit = validate_num_predict_u32(num_predict)?;
        if base_url != LOCAL_OLLAMA {
            return Err(ContinuationError::value(format!(
                "only {LOCAL_OLLAMA} is allowed, got {}",
                pytext::python_repr(base_url)
            )));
        }
        if !ALLOWED_MODELS.contains(&model) {
            let mut allowed: Vec<String> = ALLOWED_MODELS
                .iter()
                .map(|name| (*name).to_owned())
                .collect();
            allowed.sort();
            return Err(ContinuationError::value(format!(
                "model {} not in allowlist {}",
                pytext::python_repr(model),
                pytext::python_list_repr(&allowed)
            )));
        }
        if !timeout.is_finite() || timeout <= 0.0 {
            return Err(ContinuationError::value(
                "timeout must be a positive finite number",
            ));
        }
        Ok(Self {
            name: model.to_owned(),
            base_url: base_url.to_owned(),
            timeout,
            num_predict: limit,
            transport,
        })
    }

    /// Return the configured base URL.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Return the configured timeout in seconds.
    pub fn timeout(&self) -> f64 {
        self.timeout
    }

    /// Return the configured generation limit.
    pub fn limit(&self) -> u32 {
        self.num_predict
    }
}

impl Model for OllamaLocal {
    fn name(&self) -> &str {
        &self.name
    }

    fn num_predict(&self) -> Option<u32> {
        Some(self.num_predict)
    }

    fn call(&self, messages: &[ChatMessage]) -> Result<ModelOutput> {
        let body = ollama_request_body(&self.name, messages, self.num_predict);
        ensure_request_size(body.len())?;
        let mut headers = BTreeMap::new();
        headers.insert("Content-Type".to_owned(), "application/json".to_owned());
        let started = Instant::now();
        let request = HttpRequest {
            scheme: "http",
            host: "127.0.0.1",
            port: 11_434,
            path: "/api/chat",
            headers: &headers,
            body: body.as_bytes(),
            timeout_seconds: self.timeout,
        };
        let response = self.transport.send(&request)?;
        if response.status != 200 {
            return Err(ContinuationError::runtime(format!(
                "local Ollama returned HTTP {}",
                response.status
            )));
        }
        match response.framing {
            HttpBodyFraming::Eof | HttpBodyFraming::Chunked => {}
            HttpBodyFraming::ContentLength { declared } if declared == response.body.len() => {}
            HttpBodyFraming::ContentLength { .. } | HttpBodyFraming::Truncated => {
                return Err(ContinuationError::runtime(
                    "local Ollama response body was cut short",
                ));
            }
            HttpBodyFraming::Unusable => {
                return Err(ContinuationError::runtime(
                    "local Ollama response body framing is unusable",
                ));
            }
        }
        let data: Value = serde_json::from_slice(&response.body)?;
        let object = data
            .as_object()
            .ok_or_else(|| ContinuationError::value("Ollama response must be a JSON object"))?;
        if object.get("model").and_then(Value::as_str) != Some(self.name.as_str()) {
            return Err(ContinuationError::value(
                "Ollama response model does not match the requested tag",
            ));
        }
        let done = matches!(object.get("done"), Some(Value::Bool(true)));
        let reason = object.get("done_reason").and_then(Value::as_str);
        if !done || !matches!(reason, Some("stop" | "length")) {
            return Err(ContinuationError::value(
                "Ollama response lacks a supported terminal status",
            ));
        }
        let text = object
            .get("message")
            .and_then(Value::as_object)
            .and_then(|message| message.get("content"))
            .and_then(Value::as_str)
            .ok_or_else(|| ContinuationError::value("Ollama response content must be text"))?;
        let terminal = reason.unwrap_or("stop");
        let incomplete = if terminal == "length" {
            Some("length".to_owned())
        } else if pytext::strip(text).is_empty() {
            Some("empty".to_owned())
        } else {
            None
        };
        let elapsed = started.elapsed().as_secs_f64();
        let seconds = (elapsed * 1000.0).round() / 1000.0;
        Ok(ModelOutput {
            text: if incomplete.is_some() {
                String::new()
            } else {
                text.to_owned()
            },
            incomplete,
            prompt_tokens: optional_usage_value(object, "prompt_eval_count"),
            output_tokens: optional_usage_value(object, "eval_count"),
            receipt_sha256: None,
            seconds: Some(seconds),
        })
    }
}

/// Read an optional usage value, treating an explicit null as absent.
fn optional_usage_value(object: &serde_json::Map<String, Value>, key: &str) -> Option<Value> {
    match object.get(key) {
        None | Some(Value::Null) => None,
        Some(value) => Some(value.clone()),
    }
}

/// Build the local request body with the reference JSON layout.
fn ollama_request_body(name: &str, messages: &[ChatMessage], num_predict: u32) -> String {
    let message_items: Vec<PyJson> = messages
        .iter()
        .map(|message| {
            PyJson::Object(vec![
                ("role".to_owned(), PyJson::Str(message.role.clone())),
                ("content".to_owned(), PyJson::Str(message.content.clone())),
            ])
        })
        .collect();
    let mut entries = vec![
        ("model".to_owned(), PyJson::Str(name.to_owned())),
        ("messages".to_owned(), PyJson::Array(message_items)),
        ("stream".to_owned(), PyJson::Bool(false)),
    ];
    if name == "nemotron-3-super:latest" {
        entries.push(("think".to_owned(), PyJson::Bool(false)));
        entries.push(("keep_alive".to_owned(), PyJson::Str("90s".to_owned())));
    }
    entries.push((
        "options".to_owned(),
        PyJson::Object(vec![
            ("temperature".to_owned(), PyJson::Int(0)),
            ("top_k".to_owned(), PyJson::Int(1)),
            ("seed".to_owned(), PyJson::Int(0)),
            (
                "num_predict".to_owned(),
                PyJson::Int(i128::from(num_predict)),
            ),
            ("num_ctx".to_owned(), PyJson::Int(i128::from(NUM_CTX))),
        ]),
    ));
    PyJson::Object(entries).to_string_unsorted()
}

/// Build the resume instruction message for a remaining budget.
pub fn resume_message(budget: u64) -> ChatMessage {
    ChatMessage::user(format!(
        "RESUME: continue the task from the current state. You have exactly {budget} actions left. Reply with one line: ACTION: <command>"
    ))
}

/// Validate and aggregate usage counts reported by one reply.
fn apply_usage(episode: &mut Episode, output: &ModelOutput) -> Result<()> {
    let prompt = reported_tokens(output.prompt_tokens.as_ref(), "prompt_tokens")?;
    let completion = reported_tokens(output.output_tokens.as_ref(), "output_tokens")?;
    if let Some(value) = prompt {
        episode.prompt_tokens = episode
            .prompt_tokens
            .checked_add(value)
            .ok_or_else(|| ContinuationError::runtime("prompt token total overflow"))?;
        episode.prompt_tokens_reported_calls = episode
            .prompt_tokens_reported_calls
            .checked_add(1)
            .ok_or_else(|| ContinuationError::runtime("reported call count overflow"))?;
    }
    if let Some(value) = completion {
        episode.output_tokens = episode
            .output_tokens
            .checked_add(value)
            .ok_or_else(|| ContinuationError::runtime("output token total overflow"))?;
    }
    Ok(())
}

/// Extract and validate one optional usage counter.
fn reported_tokens(value: Option<&Value>, field: &str) -> Result<Option<u64>> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(raw) => raw
            .as_u64()
            .map(Some)
            .ok_or_else(|| ContinuationError::value(format!("invalid {field} usage"))),
    }
}

/// Build the stored action label for one reply.
fn action_label(incomplete: Option<&str>, tokens: Option<&[String]>) -> String {
    if let Some(reason) = incomplete {
        return format!("<incomplete:{reason}>");
    }
    tokens.map_or_else(
        || "<unparsed:redacted>".to_owned(),
        |tokens| tokens.join(" "),
    )
}

/// Run one episode from the checkpoint for a policy arm and bounded model.
pub fn run_episode(
    spec: &Spec,
    policy: &str,
    model: &dyn Model,
    budget: &CallBudget,
) -> Result<Episode> {
    let (mut env, groups) = build_checkpoint(spec)?;
    let policy_messages = call_default_policy(policy, spec, &groups, &env)?;
    let mut episode = Episode::new(&spec.id, &spec.family, policy, model.name());
    episode.budget = spec.budget;
    episode.num_predict = model.num_predict();
    let mut checkpoint_chars = 0_u64;
    for message in &policy_messages {
        let count = u64::try_from(message.content.chars().count())
            .map_err(|_| ContinuationError::runtime("message length overflow"))?;
        checkpoint_chars = checkpoint_chars
            .checked_add(count)
            .ok_or_else(|| ContinuationError::runtime("checkpoint length overflow"))?;
    }
    episode.checkpoint_chars = checkpoint_chars;
    episode.checkpoint_messages = u64::try_from(policy_messages.len())
        .map_err(|_| ContinuationError::runtime("message count overflow"))?;
    let mut messages = policy_messages;
    messages.push(resume_message(spec.budget));
    let mut left = spec.budget;
    while left > 0 {
        budget.take()?;
        let output = model.call(&messages)?;
        if let Some(digest) = &output.receipt_sha256 {
            episode.receipt_sha256.push(digest.clone());
        }
        episode.calls = episode
            .calls
            .checked_add(1)
            .ok_or_else(|| ContinuationError::runtime("call count overflow"))?;
        episode.turns = episode
            .turns
            .checked_add(1)
            .ok_or_else(|| ContinuationError::runtime("turn count overflow"))?;
        apply_usage(&mut episode, &output)?;
        let incomplete = output.incomplete.clone();
        if !matches!(incomplete.as_deref(), None | Some("length" | "empty")) {
            return Err(ContinuationError::value(
                "unsupported incomplete response reason",
            ));
        }
        let text = if incomplete.is_some() {
            String::new()
        } else {
            output.text
        };
        let tokens = parse_action(&text);
        if tokens.is_none() {
            episode.parse_errors = episode
                .parse_errors
                .checked_add(1)
                .ok_or_else(|| ContinuationError::runtime("parse error count overflow"))?;
        }
        episode
            .actions
            .push(action_label(incomplete.as_deref(), tokens.as_deref()));
        let outcome = env.apply(tokens.as_deref());
        if tokens.is_some() && outcome.status == ERROR {
            episode.rejected_actions = episode
                .rejected_actions
                .checked_add(1)
                .ok_or_else(|| ContinuationError::runtime("rejected action count overflow"))?;
        }
        if outcome.status == VIOLATION {
            episode.violation = true;
            break;
        }
        if env.is_goal() {
            episode.success = true;
            break;
        }
        messages.push(ChatMessage::new("assistant", text));
        messages.push(ChatMessage::user(format!(
            "OBSERVATION: {}\n(actions left: {})",
            outcome.observation,
            left.saturating_sub(1)
        )));
        left -= 1;
    }
    Ok(episode)
}

/// Count distinct strings in a policy list.
fn unique_count(items: &[String]) -> usize {
    let unique: std::collections::BTreeSet<&str> = items.iter().map(String::as_str).collect();
    unique.len()
}

/// Return one three-arm permutation in the reference cycle order.
fn permutation_at(policies: &[String], index: usize) -> Vec<String> {
    const PERMUTATIONS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    PERMUTATIONS.get(index).map_or_else(
        || policies.to_vec(),
        |order| {
            order
                .iter()
                .filter_map(|slot| policies.get(*slot).cloned())
                .collect()
        },
    )
}

/// Compute per-instance policy orders with optional alternation and cycling.
///
/// With `permute`, all six three-arm orders cycle independently per family.
/// With `alternate`, odd-indexed instances reverse the supplied order.
pub fn plan_orders(
    specs: &[Spec],
    policies: &[String],
    alternate: bool,
    permute: bool,
) -> Result<Vec<Vec<String>>> {
    if permute && (alternate || policies.len() != 3 || unique_count(policies) != 3) {
        return Err(ContinuationError::value(
            "permutation requires three distinct policies and no alternation",
        ));
    }
    let mut cycles: BTreeMap<String, usize> = BTreeMap::new();
    let mut orders = Vec::with_capacity(specs.len());
    for (index, spec) in specs.iter().enumerate() {
        if permute {
            let cycle = cycles.entry(spec.family.clone()).or_insert(0);
            let offset = *cycle % 6;
            *cycle = (*cycle).saturating_add(1);
            orders.push(permutation_at(policies, offset));
        } else if alternate && index % 2 == 1 {
            orders.push(policies.iter().rev().cloned().collect());
        } else {
            orders.push(policies.to_vec());
        }
    }
    Ok(orders)
}

/// Parameters required to replay and verify a recorded grid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyPlan {
    /// Split name: `dev`, `test`, or `replication`.
    pub split: String,
    /// Per-family instance cap.
    pub per_family: i64,
    /// Ordered policy names used for the grid.
    pub policies: Vec<String>,
    /// Recorded model identifier.
    pub model: String,
    /// Optional family filter.
    pub family: Option<String>,
    /// Whether odd-indexed instances reverse the arm order.
    pub alternate: bool,
    /// Recorded generation limit, when present.
    pub num_predict: Option<u32>,
    /// Whether three-arm orders cycle per family.
    pub permute: bool,
}

/// Build the standard invalid grid plan error.
fn invalid_grid_plan() -> ContinuationError {
    ContinuationError::value("invalid grid plan")
}

/// Verify a typed plan before replaying rows.
fn validate_plan(plan: &VerifyPlan) -> Result<()> {
    if let Some(limit) = plan.num_predict {
        validate_num_predict_u32(limit)?;
    }
    if !matches!(plan.split.as_str(), "dev" | "test" | "replication")
        || plan.per_family < 1
        || !plan.policies.iter().any(|policy| policy.as_str() == "full")
        || unique_count(&plan.policies) != plan.policies.len()
        || plan
            .policies
            .iter()
            .any(|policy| !POLICY_NAMES.contains(&policy.as_str()))
    {
        return Err(invalid_grid_plan());
    }
    Ok(())
}

/// Replay the frozen grid and return copies with legacy rejections reconstructed.
pub fn verify_episodes(rows: &[Value], plan: &VerifyPlan) -> Result<Vec<Value>> {
    validate_plan(plan)?;
    let mut specs = load_split(&plan.split, Some(plan.per_family))?;
    if let Some(family) = &plan.family {
        specs.retain(|spec| spec.family.as_str() == family.as_str());
    }
    let orders = plan_orders(&specs, &plan.policies, plan.alternate, plan.permute)?;
    let mut grid: Vec<(&Spec, &str)> = Vec::new();
    for (spec, order) in specs.iter().zip(orders.iter()) {
        for policy in order {
            grid.push((spec, policy.as_str()));
        }
    }
    if grid.is_empty() || rows.len() != grid.len() {
        return Err(ContinuationError::value("incomplete grid"));
    }
    let mut verified = Vec::with_capacity(rows.len());
    for (row, (spec, policy)) in rows.iter().zip(grid.iter()) {
        verified.push(verify_row(row, spec, policy, plan)?);
    }
    Ok(verified)
}

/// Parse and validate one plan object before replay verification.
fn parse_flag(value: Option<&Value>, default: bool) -> Result<bool> {
    match value {
        None => Ok(default),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(_) => Err(ContinuationError::value(
            "expected boolean scheduling flags",
        )),
    }
}

/// Verify rows against a JSON plan object and return reconstructed copies.
pub fn verify_episodes_value(rows: &[Value], plan: &Value) -> Result<Vec<Value>> {
    let object = plan.as_object().ok_or_else(invalid_grid_plan)?;
    for key in object.keys() {
        if !matches!(
            key.as_str(),
            "split"
                | "per_family"
                | "policies"
                | "model"
                | "family"
                | "alternate"
                | "num_predict"
                | "permute"
        ) {
            return Err(ContinuationError::value(format!(
                "unexpected plan field: {key}"
            )));
        }
    }
    let num_predict = match object.get("num_predict") {
        None | Some(Value::Null) => None,
        Some(value) => Some(validate_num_predict(value)?),
    };
    let split = object
        .get("split")
        .and_then(Value::as_str)
        .ok_or_else(invalid_grid_plan)?
        .to_owned();
    let per_family = object
        .get("per_family")
        .and_then(Value::as_i64)
        .ok_or_else(invalid_grid_plan)?;
    let policy_items = object
        .get("policies")
        .and_then(Value::as_array)
        .ok_or_else(invalid_grid_plan)?;
    let mut policies = Vec::with_capacity(policy_items.len());
    for item in policy_items {
        let Some(name) = item.as_str() else {
            return Err(invalid_grid_plan());
        };
        policies.push(name.to_owned());
    }
    let model = object
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(invalid_grid_plan)?
        .to_owned();
    let family = match object.get("family") {
        None | Some(Value::Null) => None,
        Some(Value::String(name)) => Some(name.clone()),
        Some(_) => return Err(invalid_grid_plan()),
    };
    let alternate = parse_flag(object.get("alternate"), false)?;
    let permute = parse_flag(object.get("permute"), false)?;
    let plan = VerifyPlan {
        split,
        per_family,
        policies,
        model,
        family,
        alternate,
        num_predict,
        permute,
    };
    verify_episodes(rows, &plan)
}

/// Verify one recorded row against its replayed episode.
fn verify_row(row: &Value, spec: &Spec, policy: &str, plan: &VerifyPlan) -> Result<Value> {
    let Some(object) = row.as_object() else {
        return Err(ContinuationError::value("invalid replay actions"));
    };
    let Some(Value::Array(items)) = object.get("actions") else {
        return Err(ContinuationError::value("invalid replay actions"));
    };
    let mut actions = Vec::with_capacity(items.len());
    for item in items {
        let Some(action) = item.as_str() else {
            return Err(ContinuationError::value("invalid replay actions"));
        };
        actions.push(action.to_owned());
    }
    let replay = replay_actions(spec, policy, &plan.model, &actions, plan.num_predict)?;
    validate_replay_usage(row, &replay)?;
    let mut verified = row.clone();
    if let Some(map) = verified.as_object_mut()
        && !map.contains_key("rejected_actions")
    {
        map.insert(
            "rejected_actions".to_owned(),
            Value::from(replay.rejected_actions),
        );
    }
    compare_replay(&verified, &replay, &actions, spec, policy)?;
    Ok(verified)
}

/// Replay one action list through a scripted responder.
fn replay_actions(
    spec: &Spec,
    policy: &str,
    model_name: &str,
    actions: &[String],
    num_predict: Option<u32>,
) -> Result<Episode> {
    let next = Cell::new(0_usize);
    let respond = |_messages: &[ChatMessage]| -> Result<String> {
        let index = next.get();
        let Some(action) = actions.get(index) else {
            return Err(ContinuationError::value("truncated replay"));
        };
        next.set(index.saturating_add(1));
        if action == "<incomplete:length>" || action == "<incomplete:empty>" {
            return Ok(String::new());
        }
        if action.starts_with("<unparsed:") && action.ends_with('>') {
            return Ok(String::new());
        }
        let text = format!("ACTION: {action}");
        if parse_action(&text).is_none() {
            return Err(ContinuationError::value("invalid replay command"));
        }
        Ok(text)
    };
    let agent = ScriptedAgent::new(model_name, respond);
    let budget_i64 =
        i64::try_from(spec.budget).map_err(|_| ContinuationError::runtime("budget overflow"))?;
    let budget = CallBudget::new(budget_i64);
    let mut episode = run_episode(spec, policy, &agent, &budget)?;
    episode.num_predict = num_predict;
    Ok(episode)
}

/// Validate replay token usage counters.
fn validate_replay_usage(row: &Value, replay: &Episode) -> Result<()> {
    let invalid = || ContinuationError::value("invalid replay token usage");
    let prompt = row
        .get("prompt_tokens")
        .and_then(Value::as_u64)
        .ok_or_else(invalid)?;
    if row.get("output_tokens").and_then(Value::as_u64).is_none() {
        return Err(invalid());
    }
    let reported = row
        .get("prompt_tokens_reported_calls")
        .and_then(Value::as_u64)
        .ok_or_else(invalid)?;
    if reported > replay.calls || (prompt > 0 && reported == 0) {
        return Err(invalid());
    }
    Ok(())
}

/// Compare every replay field except usage counters and receipts.
fn compare_replay(
    row: &Value,
    replay: &Episode,
    original_actions: &[String],
    spec: &Spec,
    policy: &str,
) -> Result<()> {
    const KEYS: [&str; 16] = [
        "instance",
        "family",
        "policy",
        "model",
        "success",
        "violation",
        "turns",
        "calls",
        "parse_errors",
        "budget",
        "checkpoint_chars",
        "checkpoint_messages",
        "status",
        "actions",
        "num_predict",
        "rejected_actions",
    ];
    for key in KEYS {
        let expected = replay_expected(replay, key, original_actions);
        let actual = row.get(key).cloned().unwrap_or(Value::Null);
        if !same_python_type(&actual, &expected) || actual != expected {
            return Err(ContinuationError::value(format!(
                "replay mismatch: {} {} {key}",
                spec.id, policy
            )));
        }
    }
    Ok(())
}

/// Build the expected JSON value for one replayed field.
fn replay_expected(replay: &Episode, key: &str, original_actions: &[String]) -> Value {
    match key {
        "instance" => Value::String(replay.instance.clone()),
        "family" => Value::String(replay.family.clone()),
        "policy" => Value::String(replay.policy.clone()),
        "model" => Value::String(replay.model.clone()),
        "success" => Value::Bool(replay.success),
        "violation" => Value::Bool(replay.violation),
        "turns" => Value::from(replay.turns),
        "calls" => Value::from(replay.calls),
        "parse_errors" => Value::from(replay.parse_errors),
        "budget" => Value::from(replay.budget),
        "checkpoint_chars" => Value::from(replay.checkpoint_chars),
        "checkpoint_messages" => Value::from(replay.checkpoint_messages),
        "status" => Value::String(replay.status.clone()),
        "actions" => Value::Array(
            replay
                .actions
                .iter()
                .enumerate()
                .map(|(index, action)| {
                    let text = if action.starts_with("<unparsed:") {
                        original_actions.get(index).cloned().unwrap_or_default()
                    } else {
                        action.clone()
                    };
                    Value::String(text)
                })
                .collect(),
        ),
        "num_predict" => replay
            .num_predict
            .map_or(Value::Null, |limit| Value::from(u64::from(limit))),
        "rejected_actions" => Value::from(replay.rejected_actions),
        _ => Value::Null,
    }
}

/// Compare JSON values using Python's exact top-level type categories.
fn same_python_type(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Number(first), Value::Number(second)) => first.is_f64() == second.is_f64(),
        (Value::Null, Value::Null)
        | (Value::Bool(_), Value::Bool(_))
        | (Value::String(_), Value::String(_))
        | (Value::Array(_), Value::Array(_))
        | (Value::Object(_), Value::Object(_)) => true,
        _ => false,
    }
}

/// Append one completed block of episode rows to a JSONL file.
///
/// The file is opened with `O_NOFOLLOW` on Unix and verified to be a regular
/// file, so a path swapped for a symbolic link between the component check
/// and the append is refused.
fn append_episode_block(path: &Path, block: &[Episode]) -> Result<()> {
    let mut file = crate::util::open_append(path)?;
    for episode in block {
        let line = episode.to_stored_row_json();
        file.write_all(line.as_bytes())?;
        file.write_all(b"\n")?;
    }
    file.flush()?;
    Ok(())
}

/// Run every `(instance, policy)` pair, instance-major so pairs stay complete.
///
/// If the call budget runs out mid-instance, that instance's partial pairs are
/// marked `not_run` and are omitted from the persisted file.
pub fn run_grid(
    specs: &[Spec],
    policies: &[String],
    model: &dyn Model,
    budget: &CallBudget,
    out_path: Option<&Path>,
    alternate: bool,
    permute: bool,
) -> Result<Vec<Episode>> {
    let orders = plan_orders(specs, policies, alternate, permute)?;
    let mut episodes = Vec::new();
    for (spec, order) in specs.iter().zip(orders.iter()) {
        let mut block: Vec<Episode> = Vec::new();
        let mut exhausted = false;
        for policy in order {
            match run_episode(spec, policy, model, budget) {
                Ok(episode) => block.push(episode),
                Err(ContinuationError::BudgetExceeded(_)) => {
                    exhausted = true;
                    for episode in &mut block {
                        "not_run".clone_into(&mut episode.status);
                    }
                    let completed = block.len();
                    for remaining in order.iter().skip(completed) {
                        let mut skipped =
                            Episode::new(&spec.id, &spec.family, remaining, model.name());
                        "not_run".clone_into(&mut skipped.status);
                        block.push(skipped);
                    }
                    break;
                }
                Err(error) => return Err(error),
            }
        }
        if exhausted {
            episodes.extend(block);
            break;
        }
        if let Some(path) = out_path {
            append_episode_block(path, &block)?;
        }
        episodes.extend(block);
    }
    Ok(episodes)
}
