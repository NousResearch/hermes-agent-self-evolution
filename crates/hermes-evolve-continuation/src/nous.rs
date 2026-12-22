//! Explicit, metered route helpers for public continuation fixtures.
//!
//! Shared route validation, stream assembly, receipt hashing, and reconciliation
//! are re-exported from `hermes_evolve_lm::nous`. This module adds the
//! receipt-writing client wrapper and the file-backed meter check.
//!
//! # Remote HTTPS transport requirement
//!
//! The explicit Nous route targets a remote HTTPS endpoint. This crate links no
//! TLS implementation, and [`crate::transport::BuiltinTransport`] is strictly a
//! loopback-only HTTP transport for the local Ollama client (`http://127.0.0.1`,
//! `http://localhost`, or `http://[::1]`). Callers using the remote route must
//! supply an HTTPS [`crate::transport::HttpTransport`] implementation through
//! [`crate::nous::Nous::with_transport`] or [`crate::nous::Nous::from_env_with_transport`]. The built-in
//! constructors [`crate::nous::Nous::new`] and [`crate::nous::Nous::with_key`] validate their inputs and
//! then return an explicit [`ContinuationError`] stating that an HTTPS
//! `Transport` implementation must be supplied by the caller.
//!
//! # Failed streams
//!
//! If a stream fails after usage arrives, the client records the reported usage
//! with `stream_failed: true` and propagates the error. Keep that receipt for
//! cost reconciliation; the report refuses to score it. A final partial update
//! retains earlier billing fields, including cache counts, but cannot
//! authorize scoring. Duplicate keys invalidate the event for scoring; the
//! receipt keeps only unambiguous fields from that event, and a missing cost
//! is not a zero charge. Conflicting charges across events are retained as
//! `reported_costs` with no selected cost; check provider billing instead of
//! summing them. Explicit stream errors fail even after a stop. Clean EOF
//! after a valid finish and usage is still accepted without a `[DONE]` marker.
//! If no usage arrived, check provider billing before retrying; missing usage
//! is not a zero charge.

use std::cell::Cell;
use std::collections::BTreeSet;
use std::fmt;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use hermes_evolve_core::digest::sha256_str;
use hermes_evolve_lm::client::ChatMessage;
use hermes_evolve_lm::roles::SecretKey;
use hermes_evolve_stats::economics::summarize;
use serde::de::{MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Number, Value};

use crate::envs::parse_action;
use crate::error::{ContinuationError, Result};
use crate::pyjson::PyJson;
use crate::pytext;
use crate::runner::{Model, ModelOutput, load_record};
use crate::transport::{
    HTTPS_TRANSPORT_REQUIRED_MESSAGE, HttpRequest, HttpTransport, ensure_request_size,
};
use crate::util::{MAX_RECORD_BYTES, read_text_bounded};

pub use hermes_evolve_lm::nous::{
    MAX_NUM_PREDICT, MODELS, MeterSummary, NOUS_API_KEY_ENV, NOUS_HOST, NOUS_PATH,
    NOUS_TIMEOUT_SECONDS, NUM_CTX, NousResult, NousRoute, PROTOCOL, PROVIDER, REASONING_EFFORT,
    Receipt, USER_AGENT, action_link, assemble_stream, finish_completion, parse_record,
    receipt_hash, request_headers, resolve_nous_key, resolve_nous_key_from, validate_nous_status,
    validate_num_predict, verify_meter as verify_meter_records, verify_meter_jsonl,
};

/// Receipt-backed client for the explicit Nous route.
pub struct Nous {
    route: NousRoute,
    key: SecretKey,
    receipts: PathBuf,
    transport: Arc<dyn HttpTransport>,
    bind_output: bool,
    action_position: Option<Cell<usize>>,
}

impl fmt::Debug for Nous {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Nous")
            .field("route", &self.route)
            .field("receipts", &self.receipts)
            .finish_non_exhaustive()
    }
}

impl Nous {
    /// Create a client from the process environment credential.
    ///
    /// The remote Nous endpoint uses HTTPS, while the built-in transport is
    /// strictly loopback-only for Ollama. After validating the model, limit, and
    /// credential this returns an explicit [`ContinuationError`] explaining that
    /// an HTTPS `Transport` implementation must be supplied by the caller; use
    /// [`Self::from_env_with_transport`] for the remote route.
    pub fn new(model: &str, limit: u32, receipts: impl Into<PathBuf>) -> Result<Self> {
        let _route = NousRoute::new(model, limit).map_err(ContinuationError::from_lm)?;
        let _key = resolve_nous_key().map_err(ContinuationError::from_lm)?;
        let _receipts: PathBuf = receipts.into();
        Err(ContinuationError::runtime(HTTPS_TRANSPORT_REQUIRED_MESSAGE))
    }

    /// Create a client with an explicit credential.
    ///
    /// The remote Nous endpoint uses HTTPS, while the built-in transport is
    /// strictly loopback-only for Ollama. After validating the model, limit, and
    /// credential this returns an explicit [`ContinuationError`] explaining that
    /// an HTTPS `Transport` implementation must be supplied by the caller; use
    /// [`Self::with_transport`] for the remote route.
    pub fn with_key(
        model: &str,
        limit: u32,
        receipts: impl Into<PathBuf>,
        key: &str,
    ) -> Result<Self> {
        let _route = NousRoute::new(model, limit).map_err(ContinuationError::from_lm)?;
        let _key = resolve_nous_key_from(Some(key)).map_err(ContinuationError::from_lm)?;
        let _receipts: PathBuf = receipts.into();
        Err(ContinuationError::runtime(HTTPS_TRANSPORT_REQUIRED_MESSAGE))
    }

    /// Create a client with an explicit credential and injected transport.
    ///
    /// The caller-supplied transport must implement HTTPS for the remote Nous
    /// endpoint; [`crate::transport::BuiltinTransport`] is loopback-only for
    /// Ollama and is not used here.
    pub fn with_transport(
        model: &str,
        limit: u32,
        receipts: impl Into<PathBuf>,
        key: &str,
        transport: Arc<dyn HttpTransport>,
    ) -> Result<Self> {
        let route = NousRoute::new(model, limit).map_err(ContinuationError::from_lm)?;
        let key = resolve_nous_key_from(Some(key)).map_err(ContinuationError::from_lm)?;
        Ok(Self::build(route, key, receipts.into(), transport))
    }

    /// Create a client from the process environment credential and injected transport.
    ///
    /// The caller-supplied transport must implement HTTPS for the remote Nous
    /// endpoint; [`crate::transport::BuiltinTransport`] is loopback-only for
    /// Ollama and is not used here.
    pub fn from_env_with_transport(
        model: &str,
        limit: u32,
        receipts: impl Into<PathBuf>,
        transport: Arc<dyn HttpTransport>,
    ) -> Result<Self> {
        let route = NousRoute::new(model, limit).map_err(ContinuationError::from_lm)?;
        let key = resolve_nous_key().map_err(ContinuationError::from_lm)?;
        Ok(Self::build(route, key, receipts.into(), transport))
    }

    /// Assemble validated parts into a client.
    fn build(
        route: NousRoute,
        key: SecretKey,
        receipts: PathBuf,
        transport: Arc<dyn HttpTransport>,
    ) -> Self {
        Self {
            route,
            key,
            receipts,
            transport,
            bind_output: false,
            action_position: None,
        }
    }

    /// Return the validated route settings.
    pub fn route(&self) -> &NousRoute {
        &self.route
    }

    /// Return the receipt file path.
    pub fn receipts_path(&self) -> &Path {
        &self.receipts
    }

    /// Set whether successful stop replies add an output digest to their receipt.
    ///
    /// The digest binds the scored reply text to the retained receipt.
    pub fn with_bind_output(mut self, bind: bool) -> Self {
        self.bind_output = bind;
        self
    }

    /// Return whether successful stop replies add an output digest.
    pub fn binds_output(&self) -> bool {
        self.bind_output
    }

    /// Record linked action evidence with every stop or length receipt.
    ///
    /// The first captured response uses position zero; each later captured
    /// response increments the position in receipt order. Captured receipts
    /// carry the response digest, the strict format verdict and an action link
    /// over the request digest, response digest, position, finish reason,
    /// normalized action and verdict.
    pub fn with_action_protocol(mut self) -> Self {
        self.action_position = Some(Cell::new(0));
        self
    }

    /// Return whether receipts record linked action evidence.
    pub fn records_action_protocol(&self) -> bool {
        self.action_position.is_some()
    }

    /// Return the exact serialized request body for these messages.
    ///
    /// Callers may digest the returned body before dispatching it.
    pub fn body(&self, messages: &[ChatMessage]) -> String {
        self.route.request_body(messages)
    }

    /// Validate the streamed reply, append its receipt, and return the reply.
    ///
    /// Observed usage is persisted even when the stream later fails; the
    /// retained receipt carries `stream_failed: true` and is rejected by
    /// [`verify_meter`] for episode scoring.
    pub fn call_stream<'a>(
        &self,
        lines: impl IntoIterator<Item = &'a str>,
        request_hash: &str,
        elapsed_seconds: f64,
    ) -> Result<ModelOutput> {
        if !elapsed_seconds.is_finite() || elapsed_seconds < 0.0 {
            return Err(ContinuationError::value(
                "elapsed seconds must be a finite nonnegative number",
            ));
        }
        let mut state = StreamState::default();
        let read = self.read_stream(&mut state, lines, request_hash);
        let mut receipt_line: Option<String> = None;
        if !state.usage.is_empty() {
            // A later parse or transport failure must not erase reported spend.
            let line = stream_receipt_json(&state, self.route.num_predict(), request_hash)
                .to_string_unsorted();
            {
                // Persist reported spend even when the stream later fails: the
                // receipts file is opened without following symbolic links.
                let mut file = crate::util::open_append(&self.receipts)?;
                file.write_all(line.as_bytes())?;
                file.write_all(b"\n")?;
                file.flush()?;
            }
            receipt_line = Some(line);
        }
        read?;
        let Some(line) = receipt_line else {
            return Err(ContinuationError::value(
                "missing Nous usage; check billing before retrying",
            ));
        };
        let receipt_value: Value = serde_json::from_str(&line)?;
        let attempts = serde_json::json!({"action": [receipt_value.clone()]});
        let verified: [String; 0] = [];
        summarize(self.route.model(), &attempts, &verified)
            .map_err(ContinuationError::from_stats)?;
        if !is_single_finish(&state.finishes, "stop")
            && !is_single_finish(&state.finishes, "length")
        {
            return Err(ContinuationError::value("unsupported Nous finish status"));
        }
        let incomplete = if is_single_finish(&state.finishes, "length") {
            Some("length".to_owned())
        } else if pytext::strip(&state.text).is_empty() {
            Some("empty".to_owned())
        } else {
            None
        };
        Ok(ModelOutput {
            text: if incomplete.is_some() {
                String::new()
            } else {
                state.text.clone()
            },
            incomplete,
            prompt_tokens: reported_field(&receipt_value, "prompt"),
            output_tokens: reported_field(&receipt_value, "output"),
            receipt_sha256: Some(receipt_hash(&receipt_value)),
            seconds: Some(round_millis(elapsed_seconds)),
        })
    }

    /// Assemble one streamed reply, retaining usage across stream failures.
    fn read_stream<'a>(
        &self,
        state: &mut StreamState,
        lines: impl IntoIterator<Item = &'a str>,
        request_hash: &str,
    ) -> Result<()> {
        for line in lines {
            if line
                .strip_prefix("event:")
                .is_some_and(|rest| rest.trim() == "error")
            {
                state.event_error = true;
            }
            let Some(rest) = line.strip_prefix("data:") else {
                continue;
            };
            let payload = rest.trim();
            if payload == "[DONE]" {
                break;
            }
            let (event, duplicate) = stream_event(payload)?;
            let object = event
                .as_object()
                .ok_or_else(|| invalid_value("expected a Nous stream object"))?;
            merge_usage(state, object)?;
            if duplicate {
                return Err(invalid_value(
                    "duplicate Nous stream field; check billing before retrying",
                ));
            }
            if state.event_error || object.get("error").is_some_and(|value| !value.is_null()) {
                return Err(invalid_value("Nous stream reported an error"));
            }
            if let Some(model) = object.get("model").filter(|value| is_truthy(value)) {
                let name = model
                    .as_str()
                    .ok_or_else(|| invalid_value("invalid Nous model"))?;
                state.models.insert(name.to_owned());
            }
            collect_choices(state, object)?;
        }
        if state.event_error {
            return Err(invalid_value("Nous stream reported an error"));
        }
        if state.costs.len() > 1 {
            return Err(invalid_value(
                "conflicting Nous charges; reconcile billing before retrying",
            ));
        }
        if state.partial {
            return Err(invalid_value(
                "partial Nous usage update; check billing before retrying",
            ));
        }
        let stop = is_single_finish(&state.finishes, "stop");
        let length = is_single_finish(&state.finishes, "length");
        if let Some(position) = &self.action_position
            && (stop || length)
        {
            let evidence =
                capture_action(&state.text, &state.finishes, request_hash, position.get());
            state.action_evidence = Some(evidence);
            position.set(position.get().saturating_add(1));
        } else if stop && self.bind_output {
            state.output_digest = Some(sha256_str(&state.text));
        }
        state.complete = true;
        Ok(())
    }
}

impl Model for Nous {
    fn name(&self) -> &str {
        self.route.model()
    }

    fn num_predict(&self) -> Option<u32> {
        Some(self.route.num_predict())
    }

    fn call(&self, messages: &[ChatMessage]) -> Result<ModelOutput> {
        let body = self.body(messages);
        let request_hash = sha256_str(&body);
        ensure_request_size(body.len())?;
        let headers = request_headers(&self.key);
        let timeout_seconds = f64::from(u32::try_from(NOUS_TIMEOUT_SECONDS).unwrap_or(140));
        let request = HttpRequest {
            scheme: "https",
            host: NOUS_HOST,
            port: 443,
            path: NOUS_PATH,
            headers: &headers,
            body: body.as_bytes(),
            timeout_seconds,
        };
        let started = Instant::now();
        let response = self.transport.send(&request)?;
        validate_nous_status(response.status).map_err(ContinuationError::from_lm)?;
        let text = String::from_utf8(response.body).map_err(|error| {
            ContinuationError::value(format!("invalid UTF-8 response: {error}"))
        })?;
        let elapsed = started.elapsed().as_secs_f64();
        self.call_stream(text.split('\n'), &request_hash, elapsed)
    }
}

/// Linked action evidence captured from one completed response.
struct ActionEvidence {
    output_sha256: String,
    strict_action: bool,
    action_link: String,
}

/// Assembled state of one Nous stream, retained across stream failures.
#[derive(Default)]
struct StreamState {
    models: BTreeSet<String>,
    text: String,
    finishes: Vec<Value>,
    usage: Map<String, Value>,
    costs: Vec<Value>,
    partial: bool,
    event_error: bool,
    complete: bool,
    output_digest: Option<String>,
    action_evidence: Option<ActionEvidence>,
}

/// One parsed stream event with its duplicate-key flag.
struct StreamEvent {
    value: Value,
    duplicate: bool,
}

impl StreamEvent {
    /// Wrap a scalar value that cannot hold duplicate keys.
    fn scalar(value: Value) -> Self {
        Self {
            value,
            duplicate: false,
        }
    }
}

impl<'de> Deserialize<'de> for StreamEvent {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(EventVisitor)
    }
}

struct EventVisitor;

impl<'de> Visitor<'de> for EventVisitor {
    type Value = StreamEvent;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a Nous stream event")
    }

    fn visit_bool<E>(self, value: bool) -> std::result::Result<Self::Value, E> {
        Ok(StreamEvent::scalar(Value::Bool(value)))
    }

    fn visit_i64<E>(self, value: i64) -> std::result::Result<Self::Value, E> {
        Ok(StreamEvent::scalar(Value::Number(value.into())))
    }

    fn visit_u64<E>(self, value: u64) -> std::result::Result<Self::Value, E> {
        Ok(StreamEvent::scalar(Value::Number(value.into())))
    }

    fn visit_f64<E>(self, value: f64) -> std::result::Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        match Number::from_f64(value) {
            Some(number) => Ok(StreamEvent::scalar(Value::Number(number))),
            None => Err(E::custom("invalid JSON number")),
        }
    }

    fn visit_str<E>(self, value: &str) -> std::result::Result<Self::Value, E> {
        Ok(StreamEvent::scalar(Value::String(value.to_owned())))
    }

    fn visit_string<E>(self, value: String) -> std::result::Result<Self::Value, E> {
        Ok(StreamEvent::scalar(Value::String(value)))
    }

    fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
        Ok(StreamEvent::scalar(Value::Null))
    }

    fn visit_none<E>(self) -> std::result::Result<Self::Value, E> {
        Ok(StreamEvent::scalar(Value::Null))
    }

    fn visit_some<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        StreamEvent::deserialize(deserializer)
    }

    fn visit_seq<A>(self, mut sequence: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut values = Vec::new();
        let mut duplicate = false;
        while let Some(event) = sequence.next_element::<StreamEvent>()? {
            duplicate |= event.duplicate;
            values.push(event.value);
        }
        Ok(StreamEvent {
            value: Value::Array(values),
            duplicate,
        })
    }

    fn visit_map<A>(self, mut access: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut object = Map::new();
        let mut seen = BTreeSet::new();
        let mut duplicate = false;
        while let Some(key) = access.next_key::<String>()? {
            let event = access.next_value::<StreamEvent>()?;
            duplicate |= event.duplicate;
            if seen.contains(&key) {
                duplicate = true;
                object.remove(&key);
            } else {
                seen.insert(key.clone());
                object.insert(key, event.value);
            }
        }
        Ok(StreamEvent {
            value: Value::Object(object),
            duplicate,
        })
    }
}

/// Parse one stream data payload, discarding keys that appear more than once.
///
/// Duplicate keys invalidate the event for scoring, but the independently
/// readable fields are still returned so reported spend can be retained.
fn stream_event(payload: &str) -> Result<(Value, bool)> {
    let mut deserializer = serde_json::Deserializer::from_str(payload);
    let event = StreamEvent::deserialize(&mut deserializer)
        .map_err(|error| invalid_value(error.to_string()))?;
    deserializer
        .end()
        .map_err(|error| invalid_value(error.to_string()))?;
    Ok((event.value, event.duplicate))
}

/// Merge one event's usage snapshot into the accumulated usage fields.
fn merge_usage(state: &mut StreamState, object: &Map<String, Value>) -> Result<()> {
    let Some(reported) = object.get("usage").filter(|value| !value.is_null()) else {
        return Ok(());
    };
    let snapshot_object = reported
        .as_object()
        .ok_or_else(|| invalid_value("invalid Nous usage"))?;
    let mut snapshot = usage_snapshot(snapshot_object);
    if let Some((_, cost)) = snapshot.iter().find(|(key, _)| *key == "cost")
        && !state.costs.contains(cost)
    {
        state.costs.push(cost.clone());
    }
    // Only a single complete snapshot can authorize scoring; keep the last
    // reported billing fields even if a later update omits them.
    let snapshot_keys: Vec<&str> = snapshot.iter().map(|(key, _)| *key).collect();
    state.partial = !state
        .usage
        .keys()
        .all(|key| snapshot_keys.contains(&key.as_str()));
    let details = match snapshot
        .iter()
        .position(|(key, _)| *key == "prompt_tokens_details")
    {
        Some(index) => snapshot.remove(index).1,
        None => Value::Object(Map::new()),
    };
    for (key, value) in snapshot {
        state.usage.insert(key.to_owned(), value);
    }
    merge_cache_details(state, &details)
}

/// Extract the billing fields reported as non-null in one usage object.
fn usage_snapshot(reported: &Map<String, Value>) -> Vec<(&'static str, Value)> {
    const FIELDS: [&str; 4] = [
        "prompt_tokens",
        "completion_tokens",
        "cost",
        "prompt_tokens_details",
    ];
    FIELDS
        .iter()
        .filter_map(|field| {
            reported
                .get(*field)
                .filter(|value| !value.is_null())
                .map(|value| (*field, value.clone()))
        })
        .collect()
}

/// Merge one event's cache detail snapshot into the accumulated cache counts.
fn merge_cache_details(state: &mut StreamState, details: &Value) -> Result<()> {
    let details_map = details
        .as_object()
        .ok_or_else(|| invalid_value("invalid Nous cache details"))?;
    let reported: Map<String, Value> = details_map
        .iter()
        .filter(|(_, value)| !value.is_null())
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    let previous = match state.usage.get("prompt_tokens_details") {
        None => Map::new(),
        Some(value) => value
            .as_object()
            .ok_or_else(|| invalid_value("invalid Nous cache details"))?
            .clone(),
    };
    if previous.is_empty() && reported.is_empty() {
        return Ok(());
    }
    state.partial |= !previous.keys().all(|key| reported.contains_key(key));
    let mut merged = previous;
    for (key, value) in reported {
        merged.insert(key, value);
    }
    state
        .usage
        .insert("prompt_tokens_details".to_owned(), Value::Object(merged));
    Ok(())
}

/// Assemble text deltas and finish reasons from one event's choices.
fn collect_choices(state: &mut StreamState, object: &Map<String, Value>) -> Result<()> {
    let Some(choices) = object.get("choices") else {
        return Ok(());
    };
    let choices = choices
        .as_array()
        .ok_or_else(|| invalid_value("expected completion choices"))?;
    for choice in choices {
        let choice = choice
            .as_object()
            .ok_or_else(|| invalid_value("expected one completion"))?;
        if !python_eq_zero(choice.get("index")) {
            return Err(invalid_value("expected one completion"));
        }
        append_delta(state, choice)?;
        if let Some(reason) = choice.get("finish_reason").filter(|value| is_truthy(value)) {
            state.finishes.push(reason.clone());
        }
    }
    Ok(())
}

/// Append one choice's text delta when present and stringly typed.
fn append_delta(state: &mut StreamState, choice: &Map<String, Value>) -> Result<()> {
    let delta = match choice.get("delta") {
        None => return Ok(()),
        Some(delta) => delta
            .as_object()
            .ok_or_else(|| invalid_value("expected a delta object"))?,
    };
    let Some(content) = delta.get("content") else {
        return Ok(());
    };
    if content.is_null() {
        return Ok(());
    }
    let text = content
        .as_str()
        .ok_or_else(|| invalid_value("invalid Nous content"))?;
    state.text.push_str(text);
    Ok(())
}

/// Build the ordered JSON tree for one retained receipt record.
fn stream_receipt_json(state: &StreamState, num_predict: u32, request_hash: &str) -> PyJson {
    let usage = &state.usage;
    let models = state
        .models
        .iter()
        .map(|model| PyJson::Str(model.clone()))
        .collect();
    let finishes = state.finishes.iter().map(PyJson::from_value).collect();
    let field = |key: &str| usage.get(key).map_or(PyJson::Null, PyJson::from_value);
    let cost = if state.costs.len() > 1 {
        PyJson::Null
    } else {
        field("cost")
    };
    let cache = usage
        .get("prompt_tokens_details")
        .filter(|value| is_truthy(value))
        .map_or_else(|| PyJson::Object(Vec::new()), PyJson::from_value);
    let mut entries = vec![
        ("provider".to_owned(), PyJson::Str(PROVIDER.to_owned())),
        ("models".to_owned(), PyJson::Array(models)),
        ("prompt".to_owned(), field("prompt_tokens")),
        ("output".to_owned(), field("completion_tokens")),
        ("cost".to_owned(), cost),
        ("cache".to_owned(), cache),
        ("finish".to_owned(), PyJson::Array(finishes)),
        (
            "num_predict".to_owned(),
            PyJson::Int(i128::from(num_predict)),
        ),
        (
            "request_sha256".to_owned(),
            PyJson::Str(request_hash.to_owned()),
        ),
    ];
    if state.costs.len() > 1 {
        let reported = state.costs.iter().map(PyJson::from_value).collect();
        entries.push(("reported_costs".to_owned(), PyJson::Array(reported)));
    }
    if !state.complete {
        entries.push(("stream_failed".to_owned(), PyJson::Bool(true)));
    } else if let Some(evidence) = &state.action_evidence {
        entries.push((
            "output_sha256".to_owned(),
            PyJson::Str(evidence.output_sha256.clone()),
        ));
        entries.push((
            "strict_action".to_owned(),
            PyJson::Bool(evidence.strict_action),
        ));
        entries.push((
            "action_link".to_owned(),
            PyJson::Str(evidence.action_link.clone()),
        ));
    } else if let Some(digest) = &state.output_digest {
        entries.push(("output_sha256".to_owned(), PyJson::Str(digest.clone())));
    }
    PyJson::Object(entries)
}

/// Capture linked action evidence from one completed response.
///
/// The normalized action mirrors the stored episode label: incomplete replies
/// keep their marker and unparsed replies omit the response snippet.
fn capture_action(
    answer: &str,
    finish: &[Value],
    request_hash: &str,
    position: usize,
) -> ActionEvidence {
    let tokens = if is_single_finish(finish, "stop") {
        parse_action(answer)
    } else {
        None
    };
    let action = if is_single_finish(finish, "length") {
        "<incomplete:length>".to_owned()
    } else if pytext::strip(answer).is_empty() {
        "<incomplete:empty>".to_owned()
    } else {
        tokens.map_or_else(
            || "<unparsed:redacted>".to_owned(),
            |tokens| tokens.join(" "),
        )
    };
    let strict_action = is_single_finish(finish, "stop") && is_strict_action(answer);
    let output_sha256 = sha256_str(answer);
    let link = action_link(
        request_hash,
        &output_sha256,
        &Value::Array(finish.to_vec()),
        &Value::String(action),
        strict_action,
        position,
    );
    ActionEvidence {
        output_sha256,
        strict_action,
        action_link: link,
    }
}

/// Report whether a stop reply is exactly one strict action line.
///
/// The line is `ACTION: ` followed by one to four single-space-separated ASCII
/// tokens of letters, digits, `_` or `-`, each one to 24 characters long.
fn is_strict_action(answer: &str) -> bool {
    let Some(rest) = answer.strip_prefix("ACTION: ") else {
        return false;
    };
    let mut count = 0_usize;
    for token in rest.split(' ') {
        count = count.saturating_add(1);
        if count > 4 || !is_strict_token(token) {
            return false;
        }
    }
    count > 0
}

/// Report whether one token matches the strict action-token grammar.
fn is_strict_token(token: &str) -> bool {
    (1..=24).contains(&token.len())
        && token
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
}

/// Copy one optional receipt field, treating an explicit null as absent.
fn reported_field(receipt: &Value, key: &str) -> Option<Value> {
    receipt.get(key).filter(|value| !value.is_null()).cloned()
}

/// Report whether a JSON value equals integer zero under Python semantics.
fn python_eq_zero(value: Option<&Value>) -> bool {
    match value {
        Some(Value::Bool(flag)) => !flag,
        Some(Value::Number(number)) => number.as_f64().is_some_and(|value| value == 0.0),
        _ => false,
    }
}

/// Report a JSON value's Python truthiness.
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

/// Report whether the finish list is exactly one occurrence of a reason.
fn is_single_finish(finishes: &[Value], expected: &str) -> bool {
    finishes.len() == 1 && finishes[0].as_str() == Some(expected)
}

/// Round request seconds to milliseconds.
fn round_millis(seconds: f64) -> f64 {
    (seconds * 1000.0).round() / 1000.0
}

/// Build the standard invalid stream value error.
fn invalid_value(message: impl Into<String>) -> ContinuationError {
    ContinuationError::value(message)
}

/// Reconcile episode rows with receipt records stored in a file.
///
/// Receipts retained from failed streams are rejected before scoring; keep
/// them for cost reconciliation against provider billing instead.
pub fn verify_meter(rows: &[Value], receipts_path: &Path) -> Result<MeterSummary> {
    let raw = read_text_bounded(receipts_path, MAX_RECORD_BYTES)?;
    let mut receipts = Vec::new();
    for line in pytext::split_lines(&raw) {
        receipts.push(load_record(line)?);
    }
    reject_failed_streams(&receipts)?;
    verify_meter_records(rows, &receipts).map_err(ContinuationError::from_lm)
}

/// Reconcile episode rows with parsed receipt records.
///
/// Receipts retained from failed streams are rejected before scoring; keep
/// them for cost reconciliation against provider billing instead.
pub fn verify_meter_values(rows: &[Value], receipts: &[Value]) -> Result<MeterSummary> {
    reject_failed_streams(receipts)?;
    verify_meter_records(rows, receipts).map_err(ContinuationError::from_lm)
}

/// Refuse to score receipts retained from failed streams.
fn reject_failed_streams(receipts: &[Value]) -> Result<()> {
    if receipts
        .iter()
        .any(|receipt| receipt.get("stream_failed").is_some_and(is_truthy))
    {
        return Err(invalid_value(
            "failed stream: retain usage for billing, not episode scoring",
        ));
    }
    Ok(())
}
