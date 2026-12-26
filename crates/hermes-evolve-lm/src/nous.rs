//! Pure request and response validation helpers for the explicit continuation route
//! and loopback diagnostics.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use hermes_evolve_core::digest::sha256_str;
use hermes_evolve_core::local_probe::local_probe_model_from;
use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Number, Value};

use crate::client::ChatMessage;
use crate::error::{LmError, Result};
use crate::roles::SecretKey;

/// Supported route identifiers.
pub const MODELS: [&str; 2] = ["anthropic/claude-opus-5.5", "openai/gpt-6.3-astra"];
/// Exact route identifiers approved for the one-request lesson smoke.
///
/// Continuation and routing keep [`MODELS`]; only the smoke scope accepts
/// these four identifiers.
pub const LESSON_SMOKE_MODELS: [&str; 4] = [
    "qwen/qwen4-35b-a3b",
    "deepseek/deepseek-v4.1-flash-1214",
    "openai/gpt-6.3-astra",
    "anthropic/claude-opus-5.5",
];
/// Finish reasons accepted by the closed lesson-smoke stream grammar.
pub const SMOKE_FINISHES: [&str; 2] = ["stop", "length"];
/// Cache detail keys retained by the lesson-smoke receipt.
pub const SMOKE_CACHE_KEYS: [&str; 2] = ["cached_tokens", "cache_write_tokens"];
/// Provider label recorded in receipts.
pub const PROVIDER: &str = "nous";
/// Protocol label recorded with linked action evidence.
pub const PROTOCOL: &str = "action-v1";
/// Environment variable holding the route credential.
pub const NOUS_API_KEY_ENV: &str = "NOUS_API_KEY";
/// Fixed route host.
pub const NOUS_HOST: &str = "inference-api.nousresearch.com";
/// Fixed chat-completions path.
pub const NOUS_PATH: &str = "/v1/chat/completions";
/// Fixed route timeout in seconds.
pub const NOUS_TIMEOUT_SECONDS: u64 = 140;
/// HTTP header value sent with route requests.
pub const USER_AGENT: &str = "hermes-agent-self-evolution/continuation";
/// Reasoning effort sent with route requests.
pub const REASONING_EFFORT: &str = "medium";
/// Context window bound used for output limits.
pub const NUM_CTX: u32 = 8_192;
/// Maximum supported output token limit.
pub const MAX_NUM_PREDICT: u32 = NUM_CTX / 2;

/// Validate an output token limit against the continuation contract.
pub fn validate_num_predict(value: u32) -> Result<u32> {
    if (1..=MAX_NUM_PREDICT).contains(&value) {
        Ok(value)
    } else {
        Err(invalid(format!(
            "num_predict must be an integer from 1 to {MAX_NUM_PREDICT}"
        )))
    }
}

/// Build the JSON request body with upstream field order and spacing.
///
/// The body depends only on the route identifier, the output limit and the
/// messages, so it can be reproduced offline for an exact digest comparison.
pub fn request_body(model: &str, num_predict: u32, messages: &[ChatMessage]) -> String {
    let mut body = String::new();
    body.push_str("{\"model\": ");
    body.push_str(&python_json_string(model));
    body.push_str(", \"messages\": [");
    for (index, message) in messages.iter().enumerate() {
        if index > 0 {
            body.push_str(", ");
        }
        body.push_str("{\"role\": ");
        body.push_str(&python_json_string(&message.role));
        body.push_str(", \"content\": ");
        body.push_str(&python_json_string(&message.content));
        body.push('}');
    }
    body.push_str("], \"max_tokens\": ");
    body.push_str(&num_predict.to_string());
    body.push_str(", \"reasoning_effort\": ");
    body.push_str(&python_json_string(REASONING_EFFORT));
    body.push_str(", \"stream\": true, \"stream_options\": {\"include_usage\": true}}");
    body
}

/// Report whether a value is a bounded route identifier.
///
/// Accepted identifiers start with an ASCII letter or digit and continue with
/// letters, digits, `.`, `_`, `:`, `/`, `@` or `-`, up to 128 characters.
pub fn is_model_id(value: &Value) -> bool {
    let Some(text) = value.as_str() else {
        return false;
    };
    let mut characters = text.chars();
    let Some(first) = characters.next() else {
        return false;
    };
    if !first.is_ascii_alphanumeric() || text.chars().count() > 128 {
        return false;
    }
    characters.all(|character| {
        character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | ':' | '/' | '@' | '-')
    })
}

/// Report whether a value is a nonnegative JSON integer token count.
pub fn is_count(value: &Value) -> bool {
    let Some(number) = value.as_number() else {
        return false;
    };
    if number.is_f64() {
        return false;
    }
    number.as_u64().is_some() || number.as_i64().is_some_and(|count| count >= 0)
}

/// Report whether a value is a nonnegative finite JSON charge.
pub fn is_charge(value: &Value) -> bool {
    value
        .as_f64()
        .is_some_and(|charge| charge.is_finite() && charge >= 0.0)
}

/// Return why a smoke charge cap cannot cover a worst-case reservation.
///
/// `None` means the cap is a positive finite number and covers the
/// nonnegative finite reservation.
pub fn smoke_cap_error(max_usd: f64, worst: f64) -> Option<String> {
    if !max_usd.is_finite() || max_usd <= 0.0 {
        return Some("--max-usd must be a positive finite charge cap".to_owned());
    }
    if !worst.is_finite() || worst < 0.0 {
        return Some("worst-case charge is not a finite reservation".to_owned());
    }
    if worst > max_usd {
        return Some(format!(
            "worst-case charge ${worst:.6} exceeds --max-usd {max_usd}"
        ));
    }
    None
}

/// Validated settings for one explicit continuation route.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NousRoute {
    model: String,
    num_predict: u32,
}

impl NousRoute {
    /// Validate a supported route identifier and output limit.
    pub fn new(model: &str, num_predict: u32) -> Result<Self> {
        Self::new_with_models(model, num_predict, &MODELS)
    }

    /// Validate a route identifier against an explicit approved list.
    ///
    /// The lesson-smoke scope passes [`LESSON_SMOKE_MODELS`]; every other
    /// caller keeps the continuation list through [`NousRoute::new`].
    pub fn new_with_models(model: &str, num_predict: u32, models: &[&str]) -> Result<Self> {
        let num_predict = validate_num_predict(num_predict)?;
        if !models.contains(&model) {
            return Err(invalid("choose a supported Nous model"));
        }
        Ok(Self {
            model: model.to_owned(),
            num_predict,
        })
    }

    /// Return the validated route identifier.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Return the validated output limit.
    pub fn num_predict(&self) -> u32 {
        self.num_predict
    }

    /// Build the JSON request body with upstream field order and spacing.
    pub fn request_body(&self, messages: &[ChatMessage]) -> String {
        request_body(&self.model, self.num_predict, messages)
    }

    /// Return the SHA-256 digest of the request body.
    pub fn request_sha256(&self, messages: &[ChatMessage]) -> String {
        sha256_str(&self.request_body(messages))
    }

    /// Return the request body and its SHA-256 digest.
    pub fn request_body_and_hash(&self, messages: &[ChatMessage]) -> (String, String) {
        let body = self.request_body(messages);
        let digest = sha256_str(&body);
        (body, digest)
    }

    /// Assemble and validate streamed lines into a receipt and normalized result.
    pub fn complete_stream<'a>(
        &self,
        lines: impl IntoIterator<Item = &'a str>,
        request_hash: &str,
        elapsed_seconds: f64,
    ) -> Result<(Receipt, NousResult)> {
        let completion = assemble_stream(lines)?;
        finish_completion(self, &completion, request_hash, elapsed_seconds)
    }
}

/// Trim and validate an explicit `NOUS_API_KEY` value.
pub fn resolve_nous_key_from(value: Option<&str>) -> Result<SecretKey> {
    match value.map(str::trim) {
        Some(key) if !key.is_empty() => Ok(SecretKey::new(key.to_owned())),
        _ => Err(invalid("set NOUS_API_KEY for --provider nous")),
    }
}

/// Resolve and trim the route credential from the process environment.
pub fn resolve_nous_key() -> Result<SecretKey> {
    let value = std::env::var(NOUS_API_KEY_ENV).ok();
    resolve_nous_key_from(value.as_deref())
}

/// Build request headers for one authenticated call.
///
/// The returned map retains ownership of the credential for the downstream
/// transport contract; its scoped construction adds no plain formatted copy.
pub fn request_headers(key: &SecretKey) -> BTreeMap<String, String> {
    let mut headers = BTreeMap::new();
    headers.insert("Content-Type".to_owned(), "application/json".to_owned());
    headers.insert("User-Agent".to_owned(), USER_AGENT.to_owned());
    let mut authorization = zeroize::Zeroizing::new(String::with_capacity(
        "Bearer ".len().saturating_add(key.expose().len()),
    ));
    authorization.push_str("Bearer ");
    authorization.push_str(key.expose());
    headers.insert(
        "Authorization".to_owned(),
        std::mem::take(&mut *authorization),
    );
    headers
}

/// Validate a Nous HTTP status before reading the response body.
pub fn validate_nous_status(status: u16) -> Result<()> {
    if status == 200 {
        Ok(())
    } else {
        Err(LmError::HttpStatus {
            provider: "Nous".to_owned(),
            status,
        })
    }
}

/// Validate a local diagnostics HTTP status before reading the response body.
pub fn validate_local_probe_status(status: u16) -> Result<()> {
    if status == 200 {
        Ok(())
    } else {
        Err(LmError::HttpStatus {
            provider: "local Ollama".to_owned(),
            status,
        })
    }
}

/// Result of assembling streamed completion events.
#[derive(Debug, Clone, PartialEq)]
pub struct AssembledCompletion {
    /// Sorted distinct identifiers observed in events.
    pub models: Vec<String>,
    /// Concatenated text deltas.
    pub text: String,
    /// Finish reasons observed in order.
    pub finishes: Vec<String>,
    /// Merged truthy usage snapshots observed in the stream.
    pub usage: Value,
}

/// Tolerant assembly result that retains billing evidence across failures.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamAssembly {
    /// Fully validated completion when the stream assembled without error.
    pub completion: Option<AssembledCompletion>,
    /// Last merged non-empty usage object observed before any failure.
    pub usage: Option<Value>,
    /// Distinct non-negative reported costs in first-seen order.
    pub costs: Vec<f64>,
    /// Model identifiers observed before any failure.
    pub models: Vec<String>,
    /// Finish reasons observed before any failure.
    pub finishes: Vec<String>,
    /// Concatenated text observed before any failure.
    pub text: String,
    /// Error that stopped assembly, if any.
    pub error: Option<LmError>,
}

impl StreamAssembly {
    /// Return the completed assembly or its first failure.
    pub fn into_result(self) -> Result<AssembledCompletion> {
        let Self {
            completion, error, ..
        } = self;
        completion.ok_or_else(|| {
            error.unwrap_or_else(|| invalid("missing Nous usage; check billing before retrying"))
        })
    }
}

/// Parse SSE lines and assemble one streamed completion.
pub fn assemble_stream<'a>(
    lines: impl IntoIterator<Item = &'a str>,
) -> Result<AssembledCompletion> {
    assemble_stream_tracking(lines).into_result()
}

/// Assemble a stream while retaining usage and costs observed before a failure.
///
/// A stream error, an explicit `event: error`, a missing usage object, or more
/// than one distinct reported cost fails the completion. The partial usage,
/// models, text, finishes, and costs remain available for a billing receipt.
pub fn assemble_stream_tracking<'a>(lines: impl IntoIterator<Item = &'a str>) -> StreamAssembly {
    let mut models = BTreeSet::new();
    let mut text = String::new();
    let mut finishes = Vec::new();
    let mut usage = None;
    let mut costs = Vec::new();
    let mut error = None;
    for line in lines {
        if line
            .strip_prefix("event:")
            .is_some_and(|rest| rest.trim() == "error")
        {
            error = Some(invalid("Nous stream reported an error"));
            break;
        }
        let Some(rest) = line.strip_prefix("data:") else {
            continue;
        };
        let payload = rest.trim();
        if payload == "[DONE]" {
            break;
        }
        let parsed = serde_json::from_str::<Value>(payload)
            .map_err(|parse| invalid(parse.to_string()))
            .and_then(|event| {
                let object = event
                    .as_object()
                    .ok_or_else(|| invalid("expected a completion event object"))?;
                collect_usage(object, &mut usage, &mut costs);
                collect_model(object, &mut models)?;
                collect_choices(object, &mut text, &mut finishes)
            });
        if let Err(failure) = parsed {
            error = Some(failure);
            break;
        }
    }
    if error.is_none() && usage.is_none() {
        error = Some(invalid("missing Nous usage; check billing before retrying"));
    }
    if error.is_none() && costs.len() > 1 {
        error = Some(invalid(
            "conflicting Nous charges; reconcile billing before retrying",
        ));
    }
    let models: Vec<String> = models.into_iter().collect();
    let completion = error.is_none().then(|| AssembledCompletion {
        models: models.clone(),
        text: text.clone(),
        finishes: finishes.clone(),
        usage: usage.clone().unwrap_or(Value::Null),
    });
    StreamAssembly {
        completion,
        usage,
        costs,
        models,
        finishes,
        text,
        error,
    }
}

fn collect_model(object: &Map<String, Value>, models: &mut BTreeSet<String>) -> Result<()> {
    let Some(value) = object.get("model") else {
        return Ok(());
    };
    if !is_truthy(value) {
        return Ok(());
    }
    let model = value
        .as_str()
        .ok_or_else(|| invalid("expected a string event identifier"))?;
    models.insert(model.to_owned());
    Ok(())
}

fn collect_usage(
    object: &Map<String, Value>,
    usage: &mut Option<Value>,
    observed_costs: &mut Vec<f64>,
) {
    let Some(value) = object.get("usage") else {
        return;
    };
    if !is_truthy(value) {
        return;
    }
    let Some(snapshot) = value.as_object() else {
        *usage = Some(value.clone());
        return;
    };
    if let Some(cost) = snapshot
        .get("cost")
        .and_then(Value::as_f64)
        .filter(|cost| cost.is_finite() && *cost >= 0.0)
        && !observed_costs.contains(&cost)
    {
        observed_costs.push(cost);
    }
    let mut merged = match usage.take() {
        Some(Value::Object(existing)) => existing,
        _ => Map::new(),
    };
    for (key, item) in snapshot {
        merged.insert(key.clone(), item.clone());
    }
    *usage = Some(Value::Object(merged));
}

fn collect_choices(
    object: &Map<String, Value>,
    text: &mut String,
    finishes: &mut Vec<String>,
) -> Result<()> {
    let Some(choices) = object.get("choices") else {
        return Ok(());
    };
    let choices = choices
        .as_array()
        .ok_or_else(|| invalid("expected completion choices"))?;
    for choice in choices {
        let choice = choice
            .as_object()
            .ok_or_else(|| invalid("expected one completion"))?;
        if !is_zero_index(choice.get("index")) {
            return Err(invalid("expected one completion"));
        }
        append_delta(choice, text)?;
        let Some(reason) = choice.get("finish_reason") else {
            continue;
        };
        if !is_truthy(reason) {
            continue;
        }
        let reason = reason
            .as_str()
            .ok_or_else(|| invalid("unsupported Nous finish status"))?;
        finishes.push(reason.to_owned());
    }
    Ok(())
}

fn append_delta(choice: &Map<String, Value>, text: &mut String) -> Result<()> {
    let Some(delta) = choice.get("delta") else {
        return Ok(());
    };
    let delta = delta
        .as_object()
        .ok_or_else(|| invalid("expected a delta object"))?;
    let Some(content) = delta.get("content") else {
        return Ok(());
    };
    if !is_truthy(content) {
        return Ok(());
    }
    let content = content
        .as_str()
        .ok_or_else(|| invalid("expected text delta content"))?;
    text.push_str(content);
    Ok(())
}

fn is_zero_index(value: Option<&Value>) -> bool {
    if let Some(Value::Number(number)) = value {
        number.as_u64() == Some(0)
            || number.as_i64() == Some(0)
            || number.as_f64().is_some_and(|value| value.abs() <= 0.0)
    } else {
        false
    }
}

fn is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|value| value.abs() > 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// One validated metered receipt record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Receipt {
    /// Provider label; always `nous`.
    pub provider: String,
    /// Sorted distinct identifiers observed in the stream.
    pub models: Vec<String>,
    /// Prompt token count.
    pub prompt: u64,
    /// Completion token count.
    pub output: u64,
    /// Reported cost.
    pub cost: f64,
    /// Cache detail object.
    pub cache: Value,
    /// Finish reasons observed in order.
    pub finish: Vec<String>,
    /// Configured output limit.
    pub num_predict: u32,
    /// SHA-256 digest of the request body.
    pub request_sha256: String,
}

impl Receipt {
    /// Convert the receipt to a JSON object.
    pub fn to_value(&self) -> Result<Value> {
        serde_json::to_value(self).map_err(|error| LmError::Client(error.to_string()))
    }

    /// Return the sorted-key SHA-256 digest of the receipt.
    pub fn digest(&self) -> Result<String> {
        Ok(receipt_hash(&self.to_value()?))
    }
}

/// Normalized outcome of one completed Nous request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NousResult {
    /// Reply text; empty when the completion is incomplete.
    pub text: String,
    /// Incompleteness marker (`length` or `empty`) when applicable.
    pub incomplete: Option<String>,
    /// SHA-256 digest of the receipt.
    pub receipt_sha256: String,
    /// Prompt token count from the receipt.
    pub prompt_tokens: u64,
    /// Output token count from the receipt.
    pub output_tokens: u64,
    /// Elapsed request seconds rounded to milliseconds.
    pub seconds: f64,
}

/// Build and validate a receipt from an assembled completion.
pub fn receipt_from_completion(
    route: &NousRoute,
    completion: &AssembledCompletion,
    request_hash: &str,
) -> Result<Receipt> {
    let usage = completion
        .usage
        .as_object()
        .ok_or_else(|| invalid("invalid usage object"))?;
    if completion.models.len() != 1
        || completion.models.first().map(String::as_str) != Some(route.model())
    {
        return Err(invalid("missing or mismatched request model"));
    }
    let prompt = required_token_count(usage, "prompt_tokens")?;
    let output = required_token_count(usage, "completion_tokens")?;
    let cost = required_cost(usage)?;
    let cache = required_cache(usage, prompt)?;
    Ok(Receipt {
        provider: PROVIDER.to_owned(),
        models: completion.models.clone(),
        prompt,
        output,
        cost,
        cache,
        finish: completion.finishes.clone(),
        num_predict: route.num_predict(),
        request_sha256: request_hash.to_owned(),
    })
}

/// Build a receipt and normalize a completed stream into a route result.
pub fn finish_completion(
    route: &NousRoute,
    completion: &AssembledCompletion,
    request_hash: &str,
    elapsed_seconds: f64,
) -> Result<(Receipt, NousResult)> {
    let receipt = receipt_from_completion(route, completion, request_hash)?;
    let is_stop = is_single_finish(&completion.finishes, "stop");
    let is_length = is_single_finish(&completion.finishes, "length");
    if !is_stop && !is_length {
        return Err(invalid("unsupported Nous finish status"));
    }
    let receipt_sha256 = receipt.digest()?;
    let incomplete = if is_length {
        Some("length".to_owned())
    } else if completion.text.trim().is_empty() {
        Some("empty".to_owned())
    } else {
        None
    };
    let text = if incomplete.is_some() {
        String::new()
    } else {
        completion.text.clone()
    };
    let result = NousResult {
        text,
        incomplete,
        receipt_sha256,
        prompt_tokens: receipt.prompt,
        output_tokens: receipt.output,
        seconds: round_millis(elapsed_seconds),
    };
    Ok((receipt, result))
}

fn is_single_finish(finishes: &[String], expected: &str) -> bool {
    finishes.len() == 1 && finishes.first().map(String::as_str) == Some(expected)
}

fn required_token_count(usage: &Map<String, Value>, key: &str) -> Result<u64> {
    usage
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| invalid("invalid token count"))
}

fn required_cost(usage: &Map<String, Value>) -> Result<f64> {
    usage
        .get("cost")
        .and_then(Value::as_f64)
        .filter(|cost| cost.is_finite() && *cost >= 0.0)
        .ok_or_else(|| invalid("invalid reported cost"))
}

fn required_cache(usage: &Map<String, Value>, prompt: u64) -> Result<Value> {
    let Some(details) = usage.get("prompt_tokens_details") else {
        return Ok(Value::Object(Map::new()));
    };
    if !is_truthy(details) {
        return Ok(Value::Object(Map::new()));
    }
    let cache = details.clone();
    validate_cache_details(&cache, prompt)?;
    Ok(cache)
}

fn validate_cached_count(map: &Map<String, Value>, prompt: u64) -> Result<u64> {
    let Some(value) = map.get("cached_tokens") else {
        return Ok(0);
    };
    let count = value
        .as_u64()
        .ok_or_else(|| invalid("invalid cached prompt count"))?;
    if count > prompt {
        return Err(invalid("invalid cached prompt count"));
    }
    Ok(count)
}

fn validate_cache_details(cache: &Value, prompt: u64) -> Result<()> {
    let map = cache
        .as_object()
        .ok_or_else(|| invalid("invalid cache details"))?;
    let cached = validate_cached_count(map, prompt)?;
    if let Some(written) = map.get("cache_write_tokens") {
        let writes = written
            .as_u64()
            .ok_or_else(|| invalid("invalid cache writes"))?;
        let total = writes
            .checked_add(cached)
            .ok_or_else(|| invalid("invalid cache writes"))?;
        if total > prompt {
            return Err(invalid("invalid cache writes"));
        }
    }
    Ok(())
}

fn optional_cache_count(map: &Map<String, Value>, key: &str) -> Result<u64> {
    let Some(value) = map.get(key) else {
        return Ok(0);
    };
    value
        .as_u64()
        .ok_or_else(|| invalid("invalid cache writes"))
}

fn validate_cache_writes(cache: &Value, prompt: u64) -> Result<()> {
    let map = cache
        .as_object()
        .ok_or_else(|| invalid("invalid cache details"))?;
    let writes = optional_cache_count(map, "cache_write_tokens")?;
    let cached = optional_cache_count(map, "cached_tokens")?;
    let total = writes
        .checked_add(cached)
        .ok_or_else(|| invalid("invalid cache writes"))?;
    if total > prompt {
        return Err(invalid("invalid cache writes"));
    }
    Ok(())
}

fn python_json_number(number: &serde_json::Number) -> String {
    if number.is_i64() || number.is_u64() {
        return number.to_string();
    }
    let Some(float) = number.as_f64() else {
        return number.to_string();
    };
    if float.is_nan() {
        return "NaN".to_owned();
    }
    if float.is_infinite() {
        return if float.is_sign_negative() {
            "-Infinity".to_owned()
        } else {
            "Infinity".to_owned()
        };
    }
    let text = format!("{float}");
    let abs = float.abs();
    if abs != 0.0 && !(1e-4..1e16).contains(&abs) {
        let sci = format!("{float:e}");
        if let Some((mantissa, exp)) = sci.split_once('e') {
            let (sign, digits) = if let Some(rest) = exp.strip_prefix('-') {
                ('-', rest)
            } else if let Some(rest) = exp.strip_prefix('+') {
                ('+', rest)
            } else {
                ('+', exp)
            };
            let padded = if digits.len() == 1 {
                format!("0{digits}")
            } else {
                digits.to_owned()
            };
            return format!("{mantissa}e{sign}{padded}");
        }
    }
    if !text.contains('.') && !text.contains('e') && !text.contains('E') {
        format!("{text}.0")
    } else {
        text
    }
}

/// Return the SHA-256 digest of a receipt serialized with sorted keys.
pub fn receipt_hash(receipt: &Value) -> String {
    let mut sorted = String::new();
    write_sorted_json(receipt, &mut sorted);
    sha256_str(&sorted)
}

/// Return the SHA-256 link for one captured action record.
///
/// The hashed payload is the protocol label, the receipt position, the request
/// and response digests, the finish list, the normalized action and the strict
/// format verdict, serialized with sorted keys.
pub fn action_link(
    request_sha256: &str,
    output_sha256: &str,
    finish: &Value,
    action: &Value,
    strict_action: bool,
    position: usize,
) -> String {
    receipt_hash(&Value::Array(vec![
        Value::String(PROTOCOL.to_owned()),
        Value::from(position),
        Value::String(request_sha256.to_owned()),
        Value::String(output_sha256.to_owned()),
        finish.clone(),
        action.clone(),
        Value::Bool(strict_action),
    ]))
}

fn write_sorted_json(value: &Value, output: &mut String) {
    match value {
        Value::Null => output.push_str("null"),
        Value::Bool(true) => output.push_str("true"),
        Value::Bool(false) => output.push_str("false"),
        Value::Number(number) => output.push_str(&python_json_number(number)),
        Value::String(text) => output.push_str(&python_json_string(text)),
        Value::Array(items) => {
            output.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    output.push_str(", ");
                }
                write_sorted_json(item, output);
            }
            output.push(']');
        }
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_unstable_by(|left, right| left.0.cmp(right.0));
            output.push('{');
            for (index, (key, item)) in entries.into_iter().enumerate() {
                if index > 0 {
                    output.push_str(", ");
                }
                output.push_str(&python_json_string(key));
                output.push_str(": ");
                write_sorted_json(item, output);
            }
            output.push('}');
        }
    }
}

fn python_json_string(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len() + 2);
    escaped.push('"');
    for character in value.chars() {
        match character {
            '"' => escaped.push_str("\\\""),
            '\\' => escaped.push_str("\\\\"),
            '\u{08}' => escaped.push_str("\\b"),
            '\u{0c}' => escaped.push_str("\\f"),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            character => push_json_character(character, &mut escaped),
        }
    }
    escaped.push('"');
    escaped
}

fn push_json_character(character: char, output: &mut String) {
    match u32::from(character) {
        code @ (0x00..=0x1f | 0x7f) => {
            let Ok(unit) = u16::try_from(code) else {
                return;
            };
            push_unicode_escape(unit, output);
        }
        0x20..=0x7e => output.push(character),
        _ => {
            let mut units = [0_u16; 2];
            for unit in character.encode_utf16(&mut units) {
                push_unicode_escape(*unit, output);
            }
        }
    }
}

fn push_unicode_escape(unit: u16, output: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let code = u32::from(unit);
    output.push_str("\\u");
    for shift in [12_u32, 8, 4, 0] {
        let Ok(index) = usize::try_from((code >> shift) & 0x000f) else {
            continue;
        };
        output.push(char::from(HEX[index]));
    }
}

/// Parse one continuation JSON record, rejecting duplicate keys and non-objects.
pub fn parse_record(raw: &str) -> Result<Value> {
    let mut deserializer = serde_json::Deserializer::from_str(raw);
    let StrictRecord(value) = StrictRecord::deserialize(&mut deserializer)
        .map_err(|error| invalid(record_error_message(&error)))?;
    deserializer
        .end()
        .map_err(|error| invalid(record_error_message(&error)))?;
    if value.is_object() {
        Ok(value)
    } else {
        Err(invalid("expected a continuation record"))
    }
}

fn record_error_message(error: &serde_json::Error) -> String {
    let message = error.to_string();
    if message.starts_with("duplicate continuation field") {
        "duplicate continuation field".to_owned()
    } else {
        message
    }
}

struct StrictRecord(Value);

impl<'de> Deserialize<'de> for StrictRecord {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(RecordVisitor)
    }
}

struct RecordVisitor;

impl<'de> Visitor<'de> for RecordVisitor {
    type Value = StrictRecord;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a continuation JSON record")
    }

    fn visit_bool<E>(self, value: bool) -> std::result::Result<Self::Value, E> {
        Ok(StrictRecord(Value::Bool(value)))
    }

    fn visit_i64<E>(self, value: i64) -> std::result::Result<Self::Value, E> {
        Ok(StrictRecord(Value::Number(value.into())))
    }

    fn visit_u64<E>(self, value: u64) -> std::result::Result<Self::Value, E> {
        Ok(StrictRecord(Value::Number(value.into())))
    }

    fn visit_f64<E>(self, value: f64) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        match Number::from_f64(value) {
            Some(number) => Ok(StrictRecord(Value::Number(number))),
            None => Err(E::custom("invalid JSON number")),
        }
    }

    fn visit_str<E>(self, value: &str) -> std::result::Result<Self::Value, E> {
        Ok(StrictRecord(Value::String(value.to_owned())))
    }

    fn visit_string<E>(self, value: String) -> std::result::Result<Self::Value, E> {
        Ok(StrictRecord(Value::String(value)))
    }

    fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
        Ok(StrictRecord(Value::Null))
    }

    fn visit_none<E>(self) -> std::result::Result<Self::Value, E> {
        Ok(StrictRecord(Value::Null))
    }

    fn visit_some<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        StrictRecord::deserialize(deserializer)
    }

    fn visit_seq<A>(self, mut sequence: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut values = Vec::new();
        while let Some(StrictRecord(value)) = sequence.next_element::<StrictRecord>()? {
            values.push(value);
        }
        Ok(StrictRecord(Value::Array(values)))
    }

    fn visit_map<A>(self, mut access: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut object = Map::new();
        while let Some(key) = access.next_key::<String>()? {
            if object.contains_key(&key) {
                return Err(de::Error::custom("duplicate continuation field"));
            }
            let StrictRecord(value) = access.next_value::<StrictRecord>()?;
            object.insert(key, value);
        }
        Ok(StrictRecord(Value::Object(object)))
    }
}

/// Summary returned after reconciling episode rows with receipt records.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeterSummary {
    /// Number of receipts whose reply was one strict action line, when the
    /// receipts carry linked action evidence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format_pass_calls: Option<usize>,
    /// Summed reported cost across receipts.
    pub cost: f64,
    /// Number of receipt records.
    pub requests: usize,
    /// Whether request or receipt digests bind the records.
    pub bound: bool,
}

/// Refuse failed-stream receipts and receipts without one unambiguous cost.
fn reject_unbillable_receipts(receipts: &[Value]) -> Result<()> {
    if receipts
        .iter()
        .any(|receipt| receipt.get("stream_failed").is_some_and(is_truthy))
    {
        return Err(invalid(
            "failed stream: retain usage for billing, not episode scoring",
        ));
    }
    let ambiguous = receipts.iter().any(|receipt| {
        receipt.get("reported_costs").is_some() || receipt.get("cost").is_none_or(Value::is_null)
    });
    if ambiguous {
        return Err(invalid("ambiguous reported cost; check provider billing"));
    }
    Ok(())
}

/// Reconcile episode rows with ordered receipt records.
pub fn verify_meter(rows: &[Value], receipts: &[Value]) -> Result<MeterSummary> {
    let expected_calls = rows.iter().try_fold(0_usize, |total, row| {
        let calls = row_calls(row)?;
        Ok::<usize, LmError>(total.saturating_add(calls))
    })?;
    if receipts.len() != expected_calls {
        return Err(invalid("incomplete or extra Nous receipts"));
    }
    reject_unbillable_receipts(receipts)?;
    let bound = receipts
        .iter()
        .any(|receipt| receipt.get("request_sha256").is_some())
        || rows.iter().any(|row| row.get("receipt_sha256").is_some());
    let witnessed = receipts.iter().any(|receipt| {
        receipt.get("action_link").is_some() || receipt.get("strict_action").is_some()
    });
    if witnessed && !bound {
        return Err(invalid("action protocol disagrees with receipts"));
    }
    let mut offset = 0_usize;
    let mut costs = Vec::with_capacity(receipts.len());
    for row in rows {
        let calls = row_calls(row)?;
        let calls_u64 =
            u64::try_from(calls).map_err(|_| invalid("invalid continuation call count"))?;
        let start = offset;
        let end = offset
            .checked_add(calls)
            .ok_or_else(|| invalid("invalid continuation call count"))?;
        let group = receipts
            .get(offset..end)
            .ok_or_else(|| invalid("incomplete or extra Nous receipts"))?;
        offset = end;
        if bound {
            verify_binding(row, group)?;
        }
        let model = row
            .get("model")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("expected one model"))?;
        let (prompt_total, output_total) = summarize_group(model, group)?;
        let row_prompt = row.get("prompt_tokens").and_then(Value::as_u64);
        let row_output = row.get("output_tokens").and_then(Value::as_u64);
        let reported_calls = row
            .get("prompt_tokens_reported_calls")
            .and_then(Value::as_u64);
        if row_prompt != Some(prompt_total)
            || row_output != Some(output_total)
            || reported_calls != Some(calls_u64)
        {
            return Err(invalid("episode usage differs from receipts"));
        }
        verify_group_actions(row, group, start, witnessed)?;
        for receipt in group {
            let cost = receipt
                .get("cost")
                .and_then(Value::as_f64)
                .filter(|cost| cost.is_finite() && *cost >= 0.0)
                .ok_or_else(|| invalid("invalid reported cost"))?;
            costs.push(cost);
        }
    }
    let format_pass_calls = if witnessed {
        let mut passes = 0_usize;
        for receipt in receipts {
            if matches!(receipt.get("strict_action"), Some(Value::Bool(true))) {
                passes = passes
                    .checked_add(1)
                    .ok_or_else(|| invalid("action witness count overflow"))?;
            }
        }
        Some(passes)
    } else {
        None
    };
    Ok(MeterSummary {
        format_pass_calls,
        cost: sum_f64(&costs),
        requests: receipts.len(),
        bound,
    })
}

/// Parse JSONL documents and reconcile episode rows with receipt records.
pub fn verify_meter_jsonl(rows: &str, receipts: &str) -> Result<MeterSummary> {
    let rows = parse_records(rows)?;
    let receipts = parse_records(receipts)?;
    verify_meter(&rows, &receipts)
}

fn parse_records(raw: &str) -> Result<Vec<Value>> {
    raw.lines().map(parse_record).collect()
}

fn row_calls(row: &Value) -> Result<usize> {
    let calls = row
        .get("calls")
        .and_then(Value::as_u64)
        .ok_or_else(|| invalid("invalid continuation call count"))?;
    usize::try_from(calls).map_err(|_| invalid("invalid continuation call count"))
}

fn verify_binding(row: &Value, group: &[Value]) -> Result<()> {
    for receipt in group {
        let valid = receipt
            .get("request_sha256")
            .and_then(Value::as_str)
            .is_some_and(is_sha256_hex);
        if !valid {
            return Err(invalid("missing or malformed continuation request hash"));
        }
    }
    let expected: Vec<String> = group.iter().map(receipt_hash).collect();
    let matches = row
        .get("receipt_sha256")
        .and_then(Value::as_array)
        .is_some_and(|items| {
            items.len() == expected.len()
                && items
                    .iter()
                    .zip(expected.iter())
                    .all(|(item, digest)| item.as_str() == Some(digest.as_str()))
        });
    if !matches {
        return Err(invalid("ordered receipts differ from episode"));
    }
    Ok(())
}

fn summarize_group(model: &str, group: &[Value]) -> Result<(u64, u64)> {
    if model.trim().is_empty() {
        return Err(invalid("expected one model"));
    }
    if group.is_empty() {
        return Err(invalid("each attempt needs an ID and at least one receipt"));
    }
    let mut prompt_total = 0_u64;
    let mut output_total = 0_u64;
    for receipt in group {
        let object = receipt
            .as_object()
            .ok_or_else(|| invalid("invalid receipt record"))?;
        let models_ok = object
            .get("models")
            .and_then(Value::as_array)
            .is_some_and(|models| {
                models.len() == 1 && models.first().and_then(Value::as_str) == Some(model)
            });
        if !models_ok {
            return Err(invalid("missing or mismatched request model"));
        }
        let prompt = object
            .get("prompt")
            .and_then(Value::as_u64)
            .ok_or_else(|| invalid("invalid token count"))?;
        let output = object
            .get("output")
            .and_then(Value::as_u64)
            .ok_or_else(|| invalid("invalid token count"))?;
        let valid_cost = object
            .get("cost")
            .and_then(Value::as_f64)
            .is_some_and(|cost| cost.is_finite() && cost >= 0.0);
        if !valid_cost {
            return Err(invalid("invalid reported cost"));
        }
        let cache = object
            .get("cache")
            .ok_or_else(|| invalid("invalid cache details"))?;
        validate_cache_details(cache, prompt)?;
        prompt_total = prompt_total
            .checked_add(prompt)
            .ok_or_else(|| invalid("token total overflow"))?;
        output_total = output_total
            .checked_add(output)
            .ok_or_else(|| invalid("token total overflow"))?;
    }
    Ok((prompt_total, output_total))
}

fn verify_group_actions(row: &Value, group: &[Value], start: usize, witnessed: bool) -> Result<()> {
    let actions = row
        .get("actions")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("expected continuation actions"))?;
    if actions.len() != group.len() {
        return Err(invalid("action count differs from receipts"));
    }
    let row_num_predict = row.get("num_predict").and_then(Value::as_u64);
    for (index, (receipt, action)) in group.iter().zip(actions.iter()).enumerate() {
        if witnessed {
            verify_action_witness(receipt, action, start.saturating_add(index))?;
        }
        let receipt_num_predict = receipt
            .get("num_predict")
            .and_then(Value::as_u64)
            .ok_or_else(|| invalid("num_predict must be an integer from 1 to 4096"))?;
        let num_predict_u32 = u32::try_from(receipt_num_predict)
            .map_err(|_| invalid("num_predict must be an integer from 1 to 4096"))?;
        let num_predict = validate_num_predict(num_predict_u32)?;
        let expected = if action.as_str() == Some("<incomplete:length>") {
            "length"
        } else {
            "stop"
        };
        let provider_ok = receipt.get("provider").and_then(Value::as_str) == Some(PROVIDER);
        let limit_ok = row_num_predict == Some(u64::from(num_predict));
        let finish_ok = receipt
            .get("finish")
            .and_then(Value::as_array)
            .is_some_and(|finishes| {
                finishes.len() == 1 && finishes.first().and_then(Value::as_str) == Some(expected)
            });
        if !provider_ok || !limit_ok || !finish_ok {
            return Err(invalid(
                "receipt route, limit or finish differs from episode",
            ));
        }
        let cache = receipt
            .get("cache")
            .ok_or_else(|| invalid("invalid cache details"))?;
        let prompt = receipt
            .get("prompt")
            .and_then(Value::as_u64)
            .ok_or_else(|| invalid("invalid token count"))?;
        validate_cache_writes(cache, prompt)?;
    }
    Ok(())
}

/// Check one receipt's captured action link against its episode action.
fn verify_action_witness(receipt: &Value, action: &Value, position: usize) -> Result<()> {
    let mismatch = || invalid("action witness mismatch");
    let Some(strict_action) = receipt.get("strict_action").and_then(Value::as_bool) else {
        return Err(mismatch());
    };
    let Some(output_sha256) = receipt.get("output_sha256").and_then(Value::as_str) else {
        return Err(mismatch());
    };
    if !is_sha256_hex(output_sha256) {
        return Err(mismatch());
    }
    let Some(request_sha256) = receipt.get("request_sha256").and_then(Value::as_str) else {
        return Err(mismatch());
    };
    let Some(finish) = receipt.get("finish") else {
        return Err(mismatch());
    };
    let expected = action_link(
        request_sha256,
        output_sha256,
        finish,
        action,
        strict_action,
        position,
    );
    if receipt.get("action_link").and_then(Value::as_str) != Some(expected.as_str()) {
        return Err(mismatch());
    }
    Ok(())
}

fn is_sha256_hex(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

fn sum_f64(values: &[f64]) -> f64 {
    let mut sum = 0.0;
    let mut compensation = 0.0;
    for &value in values {
        let next = sum + value;
        if sum.abs() >= value.abs() {
            compensation += (sum - next) + value;
        } else {
            compensation += (value - next) + sum;
        }
        sum = next;
    }
    sum + compensation
}

fn round_millis(seconds: f64) -> f64 {
    (seconds * 1000.0).round() / 1000.0
}

/// Validate a local diagnostics request packet against an explicit tag selection.
pub fn validate_local_probe_packet_from(
    packet: &Value,
    configured_model: Option<&str>,
) -> Result<&'static str> {
    let expected = local_probe_model_from(configured_model)
        .map_err(|error| LmError::InvalidValue(error.to_string()))?;
    let valid = packet.as_object().is_some_and(|object| {
        object.get("model").and_then(Value::as_str) == Some(expected)
            && matches!(object.get("stream"), Some(Value::Bool(false)))
    });
    if valid {
        Ok(expected)
    } else {
        Err(invalid(
            "Expected the configured local model and a non-streaming request",
        ))
    }
}

/// Validate a local diagnostics request packet against the process selection.
pub fn validate_local_probe_packet(packet: &Value) -> Result<&'static str> {
    let configured = std::env::var("EVOLUTION_LOCAL_MODEL").ok();
    validate_local_probe_packet_from(packet, configured.as_deref())
}

/// Validate a local diagnostics response object and return its text content.
pub fn validate_local_probe_response<'a>(
    data: &'a Value,
    requested_model: &str,
) -> Result<&'a str> {
    let object = data
        .as_object()
        .ok_or_else(|| invalid("local probe returned a different or missing model"))?;
    if object.get("model").and_then(Value::as_str) != Some(requested_model) {
        return Err(invalid("local probe returned a different or missing model"));
    }
    let text = object
        .get("message")
        .and_then(Value::as_object)
        .and_then(|message| message.get("content"))
        .and_then(Value::as_str);
    let done = matches!(object.get("done"), Some(Value::Bool(true)));
    let done_reason = object.get("done_reason").and_then(Value::as_str) == Some("stop");
    let Some(content) = text else {
        return Err(invalid("incomplete model decision"));
    };
    if done && done_reason && !content.trim().is_empty() {
        Ok(content)
    } else {
        Err(invalid("incomplete model decision"))
    }
}

fn invalid(message: impl Into<String>) -> LmError {
    LmError::InvalidValue(message.into())
}
