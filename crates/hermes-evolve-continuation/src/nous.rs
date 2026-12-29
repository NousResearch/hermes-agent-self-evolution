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

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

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
    HTTPS_TRANSPORT_REQUIRED_MESSAGE, HttpBodyFraming, HttpRequest, HttpTransport,
    ensure_request_size,
};
use crate::util::{MAX_RECORD_BYTES, read_text_bounded};

pub use hermes_evolve_lm::nous::{
    LESSON_SMOKE_MODELS, MAX_NUM_PREDICT, MODELS, MeterSummary, NOUS_API_KEY_ENV, NOUS_HOST,
    NOUS_PATH, NOUS_TIMEOUT_SECONDS, NUM_CTX, NousResult, NousRoute, PROTOCOL, PROVIDER,
    REASONING_EFFORT, Receipt, SMOKE_CACHE_KEYS, SMOKE_FINISHES, USER_AGENT, action_link,
    assemble_stream, finish_completion, is_charge, is_count, is_model_id, parse_record,
    receipt_hash, request_body, request_headers, resolve_nous_key, resolve_nous_key_from,
    smoke_cap_error, validate_nous_status, validate_num_predict,
    verify_meter as verify_meter_records, verify_meter_jsonl,
};

/// Named request scopes accepted by [`Nous`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NousScope {
    /// The default continuation scope over [`MODELS`].
    Continuation,
    /// The one-request lesson-smoke scope over [`LESSON_SMOKE_MODELS`].
    LessonSmoke,
}

/// Authorization for the single lesson-smoke request.
///
/// The caller pins the exact request body digest and a charge cap that covers
/// the planned worst case. [`Nous::with_transport_scope`] refuses a cap that
/// does not cover the reservation, and the client call refuses any body whose
/// digest differs before a transport is created.
#[derive(Debug, Clone, PartialEq)]
pub struct SmokeAuthorization {
    /// SHA-256 digest of the planned request body.
    pub request_sha256: String,
    /// Positive finite charge cap in USD.
    pub max_usd: f64,
    /// Nonnegative finite worst-case reservation in USD.
    pub worst_case_usd: f64,
}

impl SmokeAuthorization {
    /// Validate a pinned digest and a cap covering the worst-case reservation.
    pub fn new(
        request_sha256: impl Into<String>,
        max_usd: f64,
        worst_case_usd: f64,
    ) -> Result<Self> {
        let authorization = Self {
            request_sha256: request_sha256.into(),
            max_usd,
            worst_case_usd,
        };
        authorization.validate()?;
        Ok(authorization)
    }

    /// Re-check the pinned digest and the reservation cap.
    fn validate(&self) -> Result<()> {
        if self.request_sha256.len() != 64
            || !self
                .request_sha256
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        {
            return Err(ContinuationError::value(
                "the lesson smoke scope needs a lowercase SHA-256 request digest",
            ));
        }
        if let Some(error) = smoke_cap_error(self.max_usd, self.worst_case_usd) {
            return Err(ContinuationError::value(format!(
                "lesson smoke scope: {error}"
            )));
        }
        Ok(())
    }
}

/// Receipt-backed client for the explicit Nous route.
pub struct Nous {
    route: NousRoute,
    key: SecretKey,
    receipts: PathBuf,
    transport: Arc<dyn HttpTransport>,
    bind_output: bool,
    action_position: Option<Mutex<usize>>,
    scope: NousScope,
    authorized: Option<SmokeAuthorization>,
    claim_lock: Mutex<()>,
    claimed: AtomicBool,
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
        let key = resolve_nous_key_from(Some(key)).map_err(ContinuationError::from_lm)?;
        Self::with_transport_scope(
            model,
            limit,
            receipts,
            key,
            transport,
            NousScope::Continuation,
            None,
        )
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
        let key = resolve_nous_key().map_err(ContinuationError::from_lm)?;
        Self::with_transport_scope(
            model,
            limit,
            receipts,
            key,
            transport,
            NousScope::Continuation,
            None,
        )
    }

    /// Create a client for one named scope with an already-resolved credential.
    ///
    /// Only two scopes exist, and each accepts exactly its own identifiers. The
    /// continuation scope takes no authorization. The lesson-smoke scope needs
    /// a pinned body digest and a cap covering its worst-case reservation; a
    /// caller cannot widen either list or pass its own.
    pub fn with_transport_scope(
        model: &str,
        limit: u32,
        receipts: impl Into<PathBuf>,
        key: SecretKey,
        transport: Arc<dyn HttpTransport>,
        scope: NousScope,
        authorize: Option<SmokeAuthorization>,
    ) -> Result<Self> {
        let models: &[&str] = match scope {
            NousScope::Continuation => &MODELS,
            NousScope::LessonSmoke => &LESSON_SMOKE_MODELS,
        };
        let route =
            NousRoute::new_with_models(model, limit, models).map_err(ContinuationError::from_lm)?;
        let authorized = match (scope, authorize) {
            (NousScope::LessonSmoke, Some(authorization)) => {
                authorization.validate()?;
                Some(authorization)
            }
            (NousScope::LessonSmoke, None) => {
                return Err(ContinuationError::value(
                    "the lesson smoke scope needs authorize=dict(request_sha256=..., max_usd=...)",
                ));
            }
            (NousScope::Continuation, Some(_)) => {
                return Err(ContinuationError::value(
                    "authorize applies only to the lesson smoke scope",
                ));
            }
            (NousScope::Continuation, None) => None,
        };
        Ok(Self::build(
            route,
            key,
            receipts.into(),
            transport,
            scope,
            authorized,
        ))
    }

    /// Create a lesson-smoke client with an explicit credential and transport.
    pub fn with_lesson_smoke_transport(
        model: &str,
        limit: u32,
        receipts: impl Into<PathBuf>,
        key: &str,
        transport: Arc<dyn HttpTransport>,
        authorization: SmokeAuthorization,
    ) -> Result<Self> {
        let key = resolve_nous_key_from(Some(key)).map_err(ContinuationError::from_lm)?;
        Self::with_transport_scope(
            model,
            limit,
            receipts,
            key,
            transport,
            NousScope::LessonSmoke,
            Some(authorization),
        )
    }

    /// Assemble validated parts into a client.
    fn build(
        route: NousRoute,
        key: SecretKey,
        receipts: PathBuf,
        transport: Arc<dyn HttpTransport>,
        scope: NousScope,
        authorized: Option<SmokeAuthorization>,
    ) -> Self {
        Self {
            route,
            key,
            receipts,
            transport,
            bind_output: false,
            action_position: None,
            scope,
            authorized,
            claim_lock: Mutex::new(()),
            claimed: AtomicBool::new(false),
        }
    }

    /// Return the named request scope this client was built for.
    pub fn scope(&self) -> NousScope {
        self.scope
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
        self.action_position = Some(Mutex::new(0));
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

    /// Atomically spend the lesson-smoke allowance before a transport exists.
    ///
    /// The digest comparison and the spend happen under one lock. An unrelated
    /// body is refused without consuming the allowance; concurrent callers on
    /// one authorized client cannot both pass.
    fn claim(&self, request_hash: &str) -> Result<()> {
        let _guard = self
            .claim_lock
            .lock()
            .map_err(|_| ContinuationError::runtime("lesson smoke claim lock is unusable"))?;
        let Some(authorization) = self.authorized.as_ref() else {
            return Err(ContinuationError::value(
                "the lesson smoke scope is not authorized",
            ));
        };
        if request_hash != authorization.request_sha256.as_str() {
            return Err(ContinuationError::value(
                "request body differs from the authorized lesson smoke; nothing sent",
            ));
        }
        if self
            .claimed
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return Err(ContinuationError::runtime(
                "the lesson smoke scope authorizes exactly one request",
            ));
        }
        Ok(())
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
        self.call_stream_with(lines, request_hash, elapsed_seconds, 0, None)
    }

    /// Validate one streamed reply with explicit HTTP framing evidence.
    #[allow(clippy::cognitive_complexity)]
    fn call_stream_with<'a>(
        &self,
        lines: impl IntoIterator<Item = &'a str>,
        request_hash: &str,
        elapsed_seconds: f64,
        tail_bytes: usize,
        framing_error: Option<&str>,
    ) -> Result<ModelOutput> {
        if !elapsed_seconds.is_finite() || elapsed_seconds < 0.0 {
            return Err(ContinuationError::value(
                "elapsed seconds must be a finite nonnegative number",
            ));
        }
        let mut position =
            if self.scope == NousScope::Continuation {
                match &self.action_position {
                    Some(position) => Some(position.lock().map_err(|_| {
                        ContinuationError::runtime("action position lock is unusable")
                    })?),
                    None => None,
                }
            } else {
                None
            };
        let current_position = position.as_ref().map(|position| **position);
        let mut state = StreamState::default();
        let read = match self.scope {
            NousScope::Continuation => self.read_stream(
                &mut state,
                lines,
                request_hash,
                framing_error,
                current_position,
            ),
            NousScope::LessonSmoke => self.read_smoke_stream_with(
                &mut state,
                lines,
                SmokeLimits::default(),
                tail_bytes,
                framing_error,
            ),
        };
        let mut receipt_line: Option<String> = None;
        if !state.usage.is_empty() || !state.costs.is_empty() {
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
        if state.partial {
            return Err(ContinuationError::value(
                "partial Nous usage update; check billing before retrying",
            ));
        }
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
        if let Some(position) = position.as_mut() {
            **position = (**position).saturating_add(1);
        }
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
    ///
    /// A transport framing error is raised after usage collection so reported
    /// spend is still retained on the receipt.
    fn read_stream<'a>(
        &self,
        state: &mut StreamState,
        lines: impl IntoIterator<Item = &'a str>,
        request_hash: &str,
        framing_error: Option<&str>,
        action_position: Option<usize>,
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
            let event = stream_event(payload)?;
            let duplicate = event.duplicate;
            let duplicate_charge = event.keys.contains("usage")
                || event
                    .child_keys
                    .get("usage")
                    .is_some_and(|keys| keys.contains("cost"));
            let object = event
                .value
                .as_object()
                .ok_or_else(|| invalid_value("expected a Nous stream object"))?;
            merge_usage(state, object)?;
            if duplicate_charge && !state.costs.contains(&Value::Null) {
                state.costs.push(Value::Null);
            }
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
        if let Some(error) = framing_error {
            return Err(invalid_value(format!(
                "{error}; check billing before retrying"
            )));
        }
        let stop = is_single_finish(&state.finishes, "stop");
        let length = is_single_finish(&state.finishes, "length");
        if let Some(position) = action_position
            && (stop || length)
        {
            let evidence = capture_action(&state.text, &state.finishes, request_hash, position);
            state.action_evidence = Some(evidence);
        } else if stop && self.bind_output {
            state.output_digest = Some(sha256_str(&state.text));
        }
        state.complete = true;
        Ok(())
    }

    /// Read one lesson-smoke stream under its closed grammar.
    ///
    /// `[DONE]` is the terminal sentinel: nothing after it is interpreted.
    /// Every nonempty `choices` list must hold exactly one index-0 choice whose
    /// finish reason is absent, null, `stop` or `length`; no choice may follow
    /// the finish, while usage-only trailers may. The first violation is kept
    /// and raised after usage has been collected up to `[DONE]`, EOF or the
    /// billing bounds.
    #[allow(clippy::cognitive_complexity)]
    fn read_smoke_stream_with<'a>(
        &self,
        state: &mut StreamState,
        lines: impl IntoIterator<Item = &'a str>,
        limits: SmokeLimits,
        tail_bytes: usize,
        framing_error: Option<&str>,
    ) -> Result<()> {
        let mut violation: Option<ContinuationError> = None;
        let mut done = false;
        let mut counted = 0_usize;
        let mut deadline: Option<Instant> = None;
        for line in lines {
            if line
                .strip_prefix("event:")
                .is_some_and(|rest| rest.trim() == "error")
            {
                smoke_refuse(&mut violation, "Nous stream reported an error");
            } else if let Some(rest) = line.strip_prefix("data:") {
                let payload = rest.trim();
                if payload == "[DONE]" {
                    done = true;
                    break;
                }
                smoke_event(state, payload, &mut violation);
            }
            if !state.finishes.is_empty() || violation.is_some() {
                counted = counted.saturating_add(1);
                let deadline = *deadline
                    .get_or_insert_with(|| Instant::now() + Duration::from_secs(limits.seconds));
                if counted > limits.lines || Instant::now() > deadline {
                    smoke_refuse(&mut violation, "Nous stream kept going without [DONE]");
                    break;
                }
            }
        }
        if let Some(failure) = violation {
            return Err(failure);
        }
        if done && state.finishes.is_empty() {
            return Err(ContinuationError::value(
                "Nous stream reached [DONE] without a finish; check billing before retrying",
            ));
        }
        if !done {
            return Err(ContinuationError::value(
                "Nous stream ended without [DONE]; check billing before retrying",
            ));
        }
        if tail_bytes > SMOKE_TAIL_BYTES {
            smoke_refuse(&mut violation, "Nous response kept going after [DONE]");
        }
        if violation.is_none()
            && let Some(error) = framing_error
        {
            smoke_refuse(&mut violation, error);
        }
        if let Some(failure) = violation {
            return Err(failure);
        }
        if state.costs.len() > 1 {
            return Err(ContinuationError::value(
                "conflicting Nous charges; reconcile billing before retrying",
            ));
        }
        if state.partial {
            return Err(ContinuationError::value(
                "partial Nous usage update; check billing before retrying",
            ));
        }
        state.complete = true;
        if is_single_finish(&state.finishes, "stop") && self.bind_output {
            state.output_digest = Some(sha256_str(&state.text));
        }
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
        if self.scope == NousScope::LessonSmoke {
            // Spend the single allowance before any transport exists.
            self.claim(&request_hash)?;
        }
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
        let framing = response.framing;
        let body_len = response.body.len();
        let text = String::from_utf8(response.body).map_err(|error| {
            ContinuationError::value(format!("invalid UTF-8 response: {error}"))
        })?;
        let elapsed = started.elapsed().as_secs_f64();
        let tail_bytes = smoke_tail_bytes(&text);
        let framing_error = smoke_framing_error(framing, body_len);
        self.call_stream_with(
            text.split('\n'),
            &request_hash,
            elapsed,
            tail_bytes,
            framing_error,
        )
    }
}

/// Maximum lines counted after a smoke reply ends while waiting for `[DONE]`.
pub const SMOKE_BILLING_LINES: usize = 16_384;
/// Maximum seconds spent after a smoke reply ends while waiting for `[DONE]`.
pub const SMOKE_BILLING_SECONDS: u64 = 60;
/// Maximum bytes accepted after the terminal `[DONE]` line.
pub const SMOKE_TAIL_BYTES: usize = 65_536;

/// Billing collection bounds for one lesson-smoke stream.
#[derive(Debug, Clone, Copy)]
struct SmokeLimits {
    lines: usize,
    seconds: u64,
}

impl Default for SmokeLimits {
    fn default() -> Self {
        Self {
            lines: SMOKE_BILLING_LINES,
            seconds: SMOKE_BILLING_SECONDS,
        }
    }
}

/// Keep the first smoke violation, bound to the billing warning.
fn smoke_refuse(violation: &mut Option<ContinuationError>, message: &str) {
    if violation.is_none() {
        *violation = Some(ContinuationError::value(format!(
            "{message}; check billing before retrying"
        )));
    }
}

/// Count decoded body bytes after the terminal `[DONE]` line.
///
/// The returned byte count excludes the line break that ends `[DONE]` itself,
/// matching the reference reader that stops after consuming that line.
fn smoke_tail_bytes(text: &str) -> usize {
    let mut consumed = 0_usize;
    for line in text.split_inclusive('\n') {
        let content = line.trim_end_matches('\n').trim_end_matches('\r');
        if content
            .strip_prefix("data:")
            .is_some_and(|rest| rest.trim() == "[DONE]")
        {
            return text
                .len()
                .saturating_sub(consumed.saturating_add(line.len()));
        }
        consumed = consumed.saturating_add(line.len());
    }
    0
}

/// Refuse a declared framing whose body did not arrive whole.
fn smoke_framing_error(framing: HttpBodyFraming, body_len: usize) -> Option<&'static str> {
    match framing {
        HttpBodyFraming::Unusable => Some("Nous response body framing is unusable"),
        HttpBodyFraming::Eof | HttpBodyFraming::Chunked => None,
        HttpBodyFraming::Truncated => Some("Nous response body was cut short"),
        HttpBodyFraming::ContentLength { declared } => {
            (declared != body_len).then_some("Nous response body was cut short")
        }
    }
}

/// Record one normally priced charge, keeping first-seen order.
#[allow(clippy::float_cmp)]
fn smoke_charge(state: &mut StreamState, cost: Option<Value>) {
    let duplicate = state.costs.iter().any(|seen| match (seen, &cost) {
        (Value::Number(left), Some(Value::Number(right))) => {
            left.as_f64().is_some() && left.as_f64() == right.as_f64()
        }
        (Value::Null, None) => true,
        _ => false,
    });
    if !duplicate {
        state.costs.push(cost.unwrap_or(Value::Null));
    }
}

/// Process one lesson-smoke data payload under the closed grammar.
fn smoke_event(state: &mut StreamState, payload: &str, violation: &mut Option<ContinuationError>) {
    let Ok(event) = stream_event(payload) else {
        smoke_refuse(violation, "malformed Nous stream event");
        return;
    };
    let reported = event.value.get("usage");
    let usage_duplicate = event.keys.contains("usage");
    let cost_duplicate = event
        .child_keys
        .get("usage")
        .is_some_and(|keys| keys.contains("cost"));
    if usage_duplicate || cost_duplicate {
        // Contradictory within one event: never pick one.
        smoke_charge(state, None);
    }
    smoke_usage(state, reported, violation);
    if event.duplicate {
        smoke_refuse(violation, "duplicate Nous stream field");
    }
    if event
        .value
        .get("error")
        .is_some_and(|value| !value.is_null())
    {
        smoke_refuse(violation, "Nous stream reported an error");
    }
    if violation.is_none() {
        smoke_reply(state, &event.value, violation);
    }
}

/// Merge the billing fields of one reported usage object.
#[allow(clippy::cognitive_complexity)]
fn smoke_usage(
    state: &mut StreamState,
    reported: Option<&Value>,
    violation: &mut Option<ContinuationError>,
) {
    let Some(reported) = reported.filter(|value| !value.is_null()) else {
        return;
    };
    let Some(snapshot) = reported.as_object() else {
        smoke_charge(state, None);
        smoke_refuse(violation, "invalid Nous usage");
        return;
    };
    let mut seen = BTreeSet::new();
    for key in ["prompt_tokens", "completion_tokens", "cost"] {
        let Some(value) = snapshot.get(key).filter(|value| !value.is_null()) else {
            continue;
        };
        seen.insert(key);
        let valid = if key == "cost" {
            is_charge(value)
        } else {
            is_count(value)
        };
        if !valid {
            smoke_refuse(violation, &format!("invalid Nous {key}"));
            if key == "cost" {
                smoke_charge(state, None);
            }
            continue;
        }
        state.usage.insert(key.to_owned(), value.clone());
        if key == "cost" {
            smoke_charge(state, Some(value.clone()));
        }
    }
    let mut details = snapshot
        .get("prompt_tokens_details")
        .filter(|value| !value.is_null());
    if details.is_some_and(|value| !value.is_object()) {
        smoke_refuse(violation, "invalid Nous cache details");
        details = None;
    }
    // Other detail keys (audio and so on) are not metered here and are not stored.
    let mut cache = Map::new();
    if let Some(details) = details.and_then(Value::as_object) {
        for key in SMOKE_CACHE_KEYS {
            if let Some(value) = details.get(key).filter(|value| !value.is_null()) {
                cache.insert(key.to_owned(), value.clone());
            }
        }
    }
    let previous = state
        .usage
        .get("prompt_tokens_details")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    state.partial = state
        .usage
        .keys()
        .any(|key| key.as_str() != "prompt_tokens_details" && !seen.contains(key.as_str()))
        || previous.keys().any(|key| !cache.contains_key(key.as_str()));
    if !cache.values().all(is_count) {
        smoke_refuse(violation, "invalid Nous cache details");
    }
    let valid: Map<String, Value> = cache
        .into_iter()
        .filter(|(_, value)| is_count(value))
        .collect();
    if !previous.is_empty() || !valid.is_empty() {
        let mut merged = previous;
        for (key, value) in valid {
            merged.insert(key, value);
        }
        state
            .usage
            .insert("prompt_tokens_details".to_owned(), Value::Object(merged));
    }
}

/// Record the model, text and finish reason of one reply event.
#[allow(clippy::cognitive_complexity)]
fn smoke_reply(state: &mut StreamState, event: &Value, violation: &mut Option<ContinuationError>) {
    if let Some(model) = event.get("model").filter(|value| !value.is_null()) {
        if !is_model_id(model) {
            smoke_refuse(violation, "invalid Nous model");
            return;
        }
        if let Some(name) = model.as_str() {
            state.models.insert(name.to_owned());
        }
    }
    let choices = match event.get("choices") {
        None => return,
        Some(Value::Array(choices)) => choices,
        Some(_) => {
            smoke_refuse(violation, "invalid Nous choices");
            return;
        }
    };
    if choices.is_empty() {
        // Usage-only (or empty) chunk: legal before and after the finish.
        return;
    }
    if !state.finishes.is_empty() {
        smoke_refuse(violation, "Nous stream sent a choice after its finish");
        return;
    }
    if choices.len() != 1 {
        smoke_refuse(
            violation,
            "expected exactly one choice per Nous smoke chunk",
        );
        return;
    }
    let Some(choice) = choices[0].as_object() else {
        smoke_refuse(
            violation,
            "expected exactly one choice per Nous smoke chunk",
        );
        return;
    };
    let delta = match choice.get("delta") {
        None => None,
        Some(Value::Object(delta)) => Some(delta),
        Some(_) => {
            smoke_refuse(violation, "expected one index-0 Nous choice");
            return;
        }
    };
    if !is_integer_zero(choice.get("index")) {
        smoke_refuse(violation, "expected one index-0 Nous choice");
        return;
    }
    // Checked before the text is kept: false, "", 0, objects and unknown strings are not open.
    let finish = choice.get("finish_reason").filter(|value| !value.is_null());
    if let Some(finish) = finish {
        let supported = finish
            .as_str()
            .is_some_and(|reason| SMOKE_FINISHES.contains(&reason));
        if !supported {
            smoke_refuse(violation, "unsupported Nous finish_reason");
            return;
        }
    }
    if let Some(delta) = delta
        && let Some(content) = delta.get("content").filter(|value| !value.is_null())
    {
        let Some(text) = content.as_str() else {
            smoke_refuse(violation, "invalid Nous content");
            return;
        };
        state.text.push_str(text);
    }
    if let Some(finish) = finish {
        state.finishes.push(finish.clone());
    }
}

/// Report whether a JSON value is the integer zero, excluding booleans.
fn is_integer_zero(value: Option<&Value>) -> bool {
    let Some(number) = value.and_then(Value::as_number) else {
        return false;
    };
    !number.is_f64() && (number.as_i64() == Some(0) || number.as_u64() == Some(0))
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

/// One parsed stream event with its duplicate-key audit.
struct StreamEvent {
    value: Value,
    duplicate: bool,
    /// Keys repeated directly in this object, with later values dropped.
    keys: BTreeSet<String>,
    /// Repeated keys of direct object-valued children, such as `usage`.
    child_keys: BTreeMap<String, BTreeSet<String>>,
}

impl StreamEvent {
    /// Wrap a scalar value that cannot hold duplicate keys.
    fn scalar(value: Value) -> Self {
        Self {
            value,
            duplicate: false,
            keys: BTreeSet::new(),
            child_keys: BTreeMap::new(),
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
            keys: BTreeSet::new(),
            child_keys: BTreeMap::new(),
        })
    }

    fn visit_map<A>(self, mut access: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut object = Map::new();
        let mut seen = BTreeSet::new();
        let mut keys = BTreeSet::new();
        let mut child_keys = BTreeMap::new();
        let mut duplicate = false;
        while let Some(key) = access.next_key::<String>()? {
            let event = access.next_value::<StreamEvent>()?;
            duplicate |= event.duplicate;
            if seen.contains(&key) {
                duplicate = true;
                keys.insert(key.clone());
                object.remove(&key);
                child_keys.remove(&key);
            } else {
                seen.insert(key.clone());
                if !event.keys.is_empty() {
                    child_keys.insert(key.clone(), event.keys);
                }
                object.insert(key, event.value);
            }
        }
        Ok(StreamEvent {
            value: Value::Object(object),
            duplicate,
            keys,
            child_keys,
        })
    }
}

/// Parse one stream data payload, discarding keys that appear more than once.
///
/// Duplicate keys invalidate the event for scoring, but the independently
/// readable fields are still returned so reported spend can be retained. The
/// returned audit names keys repeated at the root and within direct object
/// children, so a caller can tell `usage.cost` from an unrelated `cost`.
fn stream_event(payload: &str) -> Result<StreamEvent> {
    let mut deserializer = serde_json::Deserializer::from_str(payload);
    let event = StreamEvent::deserialize(&mut deserializer)
        .map_err(|error| invalid_value(error.to_string()))?;
    deserializer
        .end()
        .map_err(|error| invalid_value(error.to_string()))?;
    Ok(event)
}

#[allow(clippy::float_cmp)]
fn same_metered_value(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Number(left), Value::Number(right)) => left
            .as_f64()
            .zip(right.as_f64())
            .is_some_and(|(left, right)| left == right),
        _ => left == right,
    }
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
        && !state
            .costs
            .iter()
            .any(|seen| same_metered_value(seen, cost))
    {
        state.costs.push(cost.clone());
    }
    // Only a single complete snapshot can authorize scoring; keep the last
    // reported billing fields even if a later update omits them.
    let snapshot_keys: Vec<&str> = snapshot.iter().map(|(key, _)| *key).collect();
    state.partial |= !state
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

#[cfg(test)]
mod smoke_scope_tests {
    #![allow(
        clippy::float_cmp,
        clippy::items_after_statements,
        clippy::similar_names,
        clippy::too_many_lines,
        clippy::type_complexity
    )]

    use std::cell::Cell;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    use hermes_evolve_lm::client::ChatMessage;
    use hermes_evolve_lm::roles::SecretKey;

    use super::*;
    use crate::transport::HttpResponse;

    struct NoopTransport;

    impl HttpTransport for NoopTransport {
        fn send(&self, _request: &HttpRequest<'_>) -> Result<HttpResponse> {
            Err(ContinuationError::runtime("unused transport"))
        }
    }

    struct CountingTransport {
        sends: AtomicUsize,
        body: String,
    }

    impl HttpTransport for CountingTransport {
        fn send(&self, _request: &HttpRequest<'_>) -> Result<HttpResponse> {
            self.sends.fetch_add(1, Ordering::SeqCst);
            Ok(HttpResponse {
                status: 200,
                body: self.body.clone().into_bytes(),
                framing: HttpBodyFraming::Eof,
            })
        }
    }

    fn authorization() -> Option<SmokeAuthorization> {
        SmokeAuthorization::new("0".repeat(64), 1.0, 0.0).ok()
    }

    fn smoke_client(model: &str, receipts: &Path) -> Option<Nous> {
        Nous::with_lesson_smoke_transport(
            model,
            512,
            receipts.to_path_buf(),
            "offline-fixture",
            Arc::new(NoopTransport),
            authorization()?,
        )
        .ok()
    }

    fn line(value: &Value) -> String {
        format!("data: {value}")
    }

    fn reply(model: &str, content: &str, finish: Option<&str>, usage: Option<Value>) -> String {
        let mut event = serde_json::json!({
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {"content": content},
                "finish_reason": finish,
            }],
        });
        if let Some(usage) = usage
            && let Some(object) = event.as_object_mut()
        {
            object.insert("usage".to_owned(), usage);
        }
        line(&event)
    }

    fn usage(cost: f64) -> Value {
        serde_json::json!({
            "prompt_tokens": 120,
            "completion_tokens": 14,
            "cost": cost,
        })
    }

    fn receipts(path: &Path) -> Vec<Value> {
        let Ok(raw) = std::fs::read_to_string(path) else {
            return Vec::new();
        };
        raw.lines()
            .filter_map(|line| serde_json::from_str(line).ok())
            .collect()
    }

    fn hash() -> String {
        "0".repeat(64)
    }

    #[test]
    fn scopes_are_exact_and_authorization_is_not_widened() {
        assert_eq!(LESSON_SMOKE_MODELS.len(), 4);
        assert_eq!(
            MODELS,
            ["anthropic/claude-opus-5.5", "openai/gpt-6.3-astra"]
        );
        assert!(!MODELS.contains(&LESSON_SMOKE_MODELS[0]));

        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let receipts = temp.path().join("receipts.jsonl");
        let Some(auth) = authorization() else {
            return;
        };
        assert!(
            Nous::with_transport_scope(
                LESSON_SMOKE_MODELS[0],
                512,
                &receipts,
                resolve_nous_key_from(Some("offline-fixture"))
                    .unwrap_or_else(|_| { SecretKey::new("offline-fixture".to_owned()) }),
                Arc::new(NoopTransport),
                NousScope::Continuation,
                None,
            )
            .is_err()
        );
        assert!(
            Nous::with_transport_scope(
                LESSON_SMOKE_MODELS[0],
                512,
                &receipts,
                resolve_nous_key_from(Some("offline-fixture"))
                    .unwrap_or_else(|_| { SecretKey::new("offline-fixture".to_owned()) }),
                Arc::new(NoopTransport),
                NousScope::LessonSmoke,
                None,
            )
            .is_err()
        );
        assert!(
            Nous::with_transport_scope(
                MODELS[0],
                512,
                &receipts,
                resolve_nous_key_from(Some("offline-fixture"))
                    .unwrap_or_else(|_| { SecretKey::new("offline-fixture".to_owned()) }),
                Arc::new(NoopTransport),
                NousScope::Continuation,
                Some(auth),
            )
            .is_err()
        );
    }

    #[test]
    fn one_authorized_client_dispatches_once_under_concurrency() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let model = LESSON_SMOKE_MODELS[0];
        let messages = vec![
            ChatMessage::new("system", "pinned public probe"),
            ChatMessage::new("user", "answer the pinned question"),
        ];
        let body = request_body(model, 512, &messages);
        let Some(auth) = SmokeAuthorization::new(sha256_str(&body), 1.0, 0.0).ok() else {
            return;
        };
        let transport = Arc::new(CountingTransport {
            sends: AtomicUsize::new(0),
            body: format!(
                "{}\n{}\n",
                reply(
                    model,
                    "ANSWER: do-not-commit",
                    Some("stop"),
                    Some(usage(0.0004))
                ),
                "data: [DONE]"
            ),
        });
        let receipts_path = temp.path().join("receipts.jsonl");
        let Ok(client) = Nous::with_lesson_smoke_transport(
            model,
            512,
            &receipts_path,
            "offline-fixture",
            Arc::clone(&transport) as Arc<dyn HttpTransport>,
            auth,
        ) else {
            return;
        };
        let mut results = Vec::new();
        std::thread::scope(|scope| {
            let first = scope.spawn(|| client.call(&messages));
            let second = scope.spawn(|| client.call(&messages));
            if let Ok(first) = first.join() {
                results.push(first);
            }
            if let Ok(second) = second.join() {
                results.push(second);
            }
        });
        assert_eq!(transport.sends.load(Ordering::SeqCst), 1);
        assert_eq!(results.iter().filter(|result| result.is_ok()).count(), 1);
        assert!(results.iter().any(|result| {
            result
                .as_ref()
                .err()
                .is_some_and(|error| error.to_string().contains("exactly one request"))
        }));
        assert_eq!(receipts(&receipts_path).len(), 1);
    }

    #[test]
    fn tail_bytes_are_counted_after_the_terminal_done_line() {
        assert_eq!(smoke_tail_bytes("data: [DONE]\n"), 0);
        assert_eq!(smoke_tail_bytes("data: [DONE]\nrest"), 4);
        assert_eq!(smoke_tail_bytes("data: [DONE]"), 0);
        assert_eq!(smoke_tail_bytes("data: {}\n"), 0);
        assert_eq!(
            smoke_tail_bytes("data: [DONE]\nrest\nmore"),
            "rest\nmore".len()
        );
    }

    #[test]
    fn oversized_tail_and_incomplete_framing_are_billing_only() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let model = LESSON_SMOKE_MODELS[0];
        let path = temp.path().join("receipts.jsonl");
        let Some(client) = smoke_client(model, &path) else {
            return;
        };
        let lines = [
            reply(
                model,
                "ANSWER: do-not-commit",
                Some("stop"),
                Some(usage(0.0004)),
            ),
            "data: [DONE]".to_owned(),
        ];
        let result = client.call_stream_with(
            lines.iter().map(String::as_str),
            &hash(),
            0.0,
            SMOKE_TAIL_BYTES + 1,
            None,
        );
        let error = match result {
            Ok(_) => String::new(),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("kept going"), "{error}");
        let records = receipts(&path);
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].get("cost").and_then(Value::as_f64), Some(0.0004));

        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let path = temp.path().join("receipts.jsonl");
        let Some(client) = smoke_client(model, &path) else {
            return;
        };
        let result = client.call_stream_with(
            lines.iter().map(String::as_str),
            &hash(),
            0.0,
            0,
            Some("Nous response body was cut short"),
        );
        let error = match result {
            Ok(_) => String::new(),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("cut short"), "{error}");
        let records = receipts(&path);
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].get("cost").and_then(Value::as_f64), Some(0.0004));
    }

    #[test]
    fn choice_after_finish_is_billing_only() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let model = LESSON_SMOKE_MODELS[0];
        let Some(client) = smoke_client(model, &temp.path().join("receipts.jsonl")) else {
            return;
        };
        let lines = [
            reply(model, "ANSWER: ", Some("stop"), Some(usage(0.0004))),
            reply(model, "commit", None, None),
            "data: [DONE]".to_owned(),
        ];
        let result = client.call_stream(lines.iter().map(String::as_str), &hash(), 0.0);
        let error = match result {
            Ok(_) => String::new(),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("after its finish"));
        let records = receipts(client.receipts_path());
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].get("stream_failed"), Some(&Value::Bool(true)));
        assert_eq!(records[0].get("cost").and_then(Value::as_f64), Some(0.0004));
        assert!(records[0].get("output_sha256").is_none());
    }

    #[test]
    fn usage_only_trailers_are_legal_and_bind_the_output_digest() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let model = LESSON_SMOKE_MODELS[0];
        let path = temp.path().join("receipts.jsonl");
        let Some(client) = smoke_client(model, &path).map(|client| client.with_bind_output(true))
        else {
            return;
        };
        let trailer = line(&serde_json::json!({"choices": [], "usage": usage(0.0004)}));
        let lines = [
            reply(
                model,
                "ANSWER: do-not-commit",
                Some("stop"),
                Some(usage(0.0004)),
            ),
            trailer,
            "data: [DONE]".to_owned(),
        ];
        let Ok(output) = client.call_stream(lines.iter().map(String::as_str), &hash(), 0.0) else {
            return;
        };
        assert_eq!(output.text, "ANSWER: do-not-commit");
        let records = receipts(&path);
        assert_eq!(records[0].get("finish"), Some(&serde_json::json!(["stop"])));
        assert_eq!(
            records[0].get("output_sha256").and_then(Value::as_str),
            Some(sha256_str(&output.text).as_str())
        );
        assert!(records[0].get("stream_failed").is_none());
    }

    #[test]
    fn done_is_terminal_and_nothing_after_it_is_read() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let model = LESSON_SMOKE_MODELS[0];
        let Some(client) = smoke_client(model, &temp.path().join("receipts.jsonl")) else {
            return;
        };
        let consumed = Cell::new(0_usize);
        let lines = [
            reply(
                model,
                "ANSWER: do-not-commit",
                Some("stop"),
                Some(usage(0.0004)),
            ),
            "data: [DONE]".to_owned(),
            reply(model, "later", None, Some(usage(0.12))),
        ];
        struct CountedLines<'a> {
            lines: &'a [String],
            consumed: &'a Cell<usize>,
            index: usize,
        }
        impl<'a> Iterator for CountedLines<'a> {
            type Item = &'a str;
            fn next(&mut self) -> Option<Self::Item> {
                let line = self.lines.get(self.index)?;
                self.index = self.index.saturating_add(1);
                self.consumed.set(self.consumed.get().saturating_add(1));
                Some(line.as_str())
            }
        }
        let iterator = CountedLines {
            lines: &lines,
            consumed: &consumed,
            index: 0,
        };
        let Ok(output) = client.call_stream(iterator, &hash(), 0.0) else {
            return;
        };
        assert_eq!(output.text, "ANSWER: do-not-commit");
        assert_eq!(consumed.get(), 2);
    }

    #[test]
    fn malformed_finish_is_billing_only_and_never_stored() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let model = LESSON_SMOKE_MODELS[0];
        for finish in [
            Value::Bool(false),
            Value::from(0_u64),
            Value::String(String::new()),
            Value::String(" stop".to_owned()),
            Value::String("STOP".to_owned()),
            Value::String("tool_calls".to_owned()),
            Value::String("ANSWER: do-not-commit".to_owned()),
        ] {
            let path = temp.path().join("receipts.jsonl");
            let _ = std::fs::remove_file(&path);
            let Some(client) = smoke_client(model, &path) else {
                return;
            };
            let bad = line(&serde_json::json!({
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": {"content": "ANSWER: do-not-commit"},
                    "finish_reason": finish,
                }],
                "usage": usage(0.0004),
            }));
            let lines = [bad, "data: [DONE]".to_owned()];
            let result = client.call_stream(lines.iter().map(String::as_str), &hash(), 0.0);
            let error = match result {
                Ok(_) => String::new(),
                Err(error) => error.to_string(),
            };
            assert!(error.contains("finish_reason"));
            let records = receipts(&path);
            assert_eq!(records.len(), 1);
            assert_eq!(records[0].get("finish"), Some(&serde_json::json!([])));
            assert_eq!(records[0].get("cost").and_then(Value::as_f64), Some(0.0004));
            assert!(!records[0].to_string().contains("do-not-commit"));
        }
    }

    #[test]
    fn conflicting_charges_are_never_priced() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let model = LESSON_SMOKE_MODELS[0];
        let path = temp.path().join("receipts.jsonl");
        let Some(client) = smoke_client(model, &path) else {
            return;
        };
        let first = line(&serde_json::json!({
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {"content": "ANSWER: do-not-commit"},
                "finish_reason": "stop",
            }],
            "usage": usage(0.0004),
        }));
        let second = line(&serde_json::json!({"choices": [], "usage": usage(0.1)}));
        let third = line(&serde_json::json!({
            "choices": [{
                "index": 0,
                "delta": {"content": "later"},
                "finish_reason": null,
            }],
        }));
        let lines = [first, third, second, "data: [DONE]".to_owned()];
        let result = client.call_stream(lines.iter().map(String::as_str), &hash(), 0.0);
        assert!(result.is_err());
        let records = receipts(&path);
        assert_eq!(records.len(), 1);
        assert!(records[0].get("cost").is_some_and(Value::is_null));
        assert_eq!(
            records[0].get("reported_costs"),
            Some(&serde_json::json!([0.0004, 0.1]))
        );
        assert_eq!(records[0].get("stream_failed"), Some(&Value::Bool(true)));

        let clean_path = temp.path().join("clean.jsonl");
        let Some(clean) = smoke_client(model, &clean_path) else {
            return;
        };
        let clean_lines = [
            reply(
                model,
                "ANSWER: do-not-commit",
                Some("stop"),
                Some(usage(0.0004)),
            ),
            line(&serde_json::json!({"choices": [], "usage": usage(0.1)})),
            "data: [DONE]".to_owned(),
        ];
        let result = clean.call_stream(clean_lines.iter().map(String::as_str), &hash(), 0.0);
        let error = match result {
            Ok(_) => String::new(),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("conflicting"));
        let records = receipts(&clean_path);
        assert_eq!(records.len(), 1);
        assert!(records[0].get("cost").is_some_and(Value::is_null));
        assert_eq!(
            records[0].get("reported_costs"),
            Some(&serde_json::json!([0.0004, 0.1]))
        );
        assert_eq!(records[0].get("stream_failed"), Some(&Value::Bool(true)));
    }

    #[test]
    fn duplicates_outside_the_charge_path_stay_priced() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let model = LESSON_SMOKE_MODELS[0];
        let path = temp.path().join("receipts.jsonl");
        let Some(client) = smoke_client(model, &path) else {
            return;
        };
        let lines = [
            reply(
                model,
                "ANSWER: do-not-commit",
                Some("stop"),
                Some(usage(0.0004)),
            ),
            "data: {\"metadata\":{\"cost\":1,\"cost\":2}}".to_owned(),
            "data: [DONE]".to_owned(),
        ];
        let result = client.call_stream(lines.iter().map(String::as_str), &hash(), 0.0);
        let error = match result {
            Ok(_) => String::new(),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("duplicate"));
        let records = receipts(&path);
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].get("cost").and_then(Value::as_f64), Some(0.0004));
        assert!(records[0].get("reported_costs").is_none());
    }

    #[test]
    fn duplicates_on_the_charge_path_are_never_priced() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let model = LESSON_SMOKE_MODELS[0];
        let path = temp.path().join("receipts.jsonl");
        let Some(client) = smoke_client(model, &path) else {
            return;
        };
        let lines = [
            reply(
                model,
                "ANSWER: do-not-commit",
                Some("stop"),
                Some(usage(0.0004)),
            ),
            "data: {\"usage\":{\"cost\":0.1,\"cost\":0.2}}".to_owned(),
            "data: [DONE]".to_owned(),
        ];
        let result = client.call_stream(lines.iter().map(String::as_str), &hash(), 0.0);
        let error = match result {
            Ok(_) => String::new(),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("duplicate"));
        let records = receipts(&path);
        assert_eq!(records.len(), 1);
        assert!(records[0].get("cost").is_some_and(Value::is_null));
        assert_eq!(
            records[0].get("reported_costs"),
            Some(&serde_json::json!([0.0004, null]))
        );
    }

    #[test]
    fn missing_done_is_billing_only() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let model = LESSON_SMOKE_MODELS[0];
        let path = temp.path().join("receipts.jsonl");
        let Some(client) = smoke_client(model, &path) else {
            return;
        };
        let lines = [reply(
            model,
            "ANSWER: do-not-commit",
            Some("stop"),
            Some(usage(0.00001)),
        )];
        let result = client.call_stream(lines.iter().map(String::as_str), &hash(), 0.0);
        let error = match result {
            Ok(_) => String::new(),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("[DONE]"));
        let records = receipts(&path);
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].get("stream_failed"), Some(&Value::Bool(true)));
        assert_eq!(
            records[0].get("cost").and_then(Value::as_f64),
            Some(0.00001)
        );
    }

    #[test]
    fn billing_collection_is_bounded_after_the_reply_ends() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let model = LESSON_SMOKE_MODELS[0];
        let Some(client) = smoke_client(model, &temp.path().join("receipts.jsonl")) else {
            return;
        };
        let mut lines = vec![reply(
            model,
            "ANSWER: do-not-commit",
            Some("stop"),
            Some(usage(0.0004)),
        )];
        for _ in 0..50 {
            lines.push(": keep-alive".to_owned());
        }
        let mut state = StreamState::default();
        let result = client.read_smoke_stream_with(
            &mut state,
            lines.iter().map(String::as_str),
            SmokeLimits {
                lines: 5,
                seconds: 60,
            },
            0,
            None,
        );
        let error = match result {
            Ok(()) => String::new(),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("without [DONE]"));
        assert_eq!(state.costs.len(), 1);
    }

    #[test]
    fn continuation_scope_keeps_its_inherited_reader() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let model = MODELS[0];
        let Ok(client) = Nous::with_transport(
            model,
            512,
            temp.path().join("receipts.jsonl"),
            "offline-fixture",
            Arc::new(NoopTransport),
        ) else {
            return;
        };
        let lines = [
            reply(model, "ACTION: ", Some("stop"), Some(usage(0.0))),
            reply(model, "look", None, None),
            "data: [DONE]".to_owned(),
        ];
        let Ok(output) = client.call_stream(lines.iter().map(String::as_str), &hash(), 0.0) else {
            return;
        };
        assert_eq!(output.text, "ACTION: look");
    }

    #[test]
    fn numeric_zero_costs_do_not_create_conflicts() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let model = MODELS[0];
        let Ok(client) = Nous::with_transport(
            model,
            512,
            temp.path().join("receipts.jsonl"),
            "offline-fixture",
            Arc::new(NoopTransport),
        ) else {
            return;
        };
        let lines = [
            reply(model, "done", Some("stop"), Some(usage(0.0))),
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":14,\"cost\":0}}".to_owned(),
            "data: [DONE]".to_owned(),
        ];
        assert!(
            client
                .call_stream(lines.iter().map(String::as_str), &hash(), 0.0)
                .is_ok()
        );
    }

    #[test]
    fn duplicate_charge_fields_are_retained_as_unknown_cost() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let model = MODELS[0];
        let path = temp.path().join("receipts.jsonl");
        let Ok(client) = Nous::with_transport(
            model,
            512,
            &path,
            "offline-fixture",
            Arc::new(NoopTransport),
        ) else {
            return;
        };
        let lines = [
            reply(model, "done", Some("stop"), Some(usage(0.0004))),
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":14,\"cost\":0.1,\"cost\":0.2}}".to_owned(),
        ];
        assert!(
            client
                .call_stream(lines.iter().map(String::as_str), &hash(), 0.0)
                .is_err()
        );
        let records = receipts(&path);
        assert_eq!(records.len(), 1);
        assert!(records[0].get("cost").is_some_and(Value::is_null));
        assert_eq!(
            records[0].get("reported_costs"),
            Some(&serde_json::json!([0.0004, null]))
        );
    }

    #[test]
    fn failed_stream_does_not_advance_action_position() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let model = MODELS[0];
        let path = temp.path().join("receipts.jsonl");
        let Ok(client) = Nous::with_transport(
            model,
            512,
            &path,
            "offline-fixture",
            Arc::new(NoopTransport),
        ) else {
            return;
        };
        let client = client.with_action_protocol();
        let missing = [reply(model, "ACTION: go", Some("stop"), None)];
        assert!(
            client
                .call_stream(missing.iter().map(String::as_str), &hash(), 0.0)
                .is_err()
        );
        let complete = [reply(model, "ACTION: go", Some("stop"), Some(usage(0.0)))];
        assert!(
            client
                .call_stream(complete.iter().map(String::as_str), &hash(), 0.0)
                .is_ok()
        );
        let records = receipts(&path);
        assert_eq!(records.len(), 1);
        let expected = action_link(
            &hash(),
            &sha256_str("ACTION: go"),
            &serde_json::json!(["stop"]),
            &serde_json::Value::String("go".to_owned()),
            true,
            0,
        );
        assert_eq!(
            records[0].get("action_link").and_then(Value::as_str),
            Some(expected.as_str())
        );
    }
}
