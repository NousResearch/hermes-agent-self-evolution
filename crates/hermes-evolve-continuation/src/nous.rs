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
//! supply an HTTPS [`HttpTransport`] implementation through
//! [`Nous::with_transport`] or [`Nous::from_env_with_transport`]. The built-in
//! constructors [`Nous::new`] and [`Nous::with_key`] validate their inputs and
//! then return an explicit [`ContinuationError`] stating that an HTTPS
//! `Transport` implementation must be supplied by the caller.

use std::fmt;
use std::fs::OpenOptions;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use hermes_evolve_lm::client::ChatMessage;
use hermes_evolve_lm::roles::SecretKey;
use hermes_evolve_stats::economics::summarize;
use serde_json::Value;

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
    NOUS_TIMEOUT_SECONDS, NUM_CTX, NousResult, NousRoute, PROVIDER, REASONING_EFFORT, Receipt,
    USER_AGENT, assemble_stream, finish_completion, parse_record, receipt_hash, request_headers,
    resolve_nous_key, resolve_nous_key_from, validate_nous_status, validate_num_predict,
    verify_meter as verify_meter_records, verify_meter_jsonl,
};

/// Receipt-backed client for the explicit Nous route.
pub struct Nous {
    route: NousRoute,
    key: SecretKey,
    receipts: PathBuf,
    transport: Arc<dyn HttpTransport>,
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

    /// Validate and append a receipt, then return the normalized reply.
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
        let (receipt, result) = self
            .route
            .complete_stream(lines, request_hash, elapsed_seconds)
            .map_err(ContinuationError::from_lm)?;
        let receipt_json = receipt_pyjson(&receipt).to_string_unsorted();
        {
            let mut file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.receipts)?;
            file.write_all(receipt_json.as_bytes())?;
            file.write_all(b"\n")?;
            file.flush()?;
        }
        let receipt_value: Value = serde_json::from_str(&receipt_json)?;
        let attempts = serde_json::json!({"action": [receipt_value]});
        let verified: [String; 0] = [];
        summarize(self.route.model(), &attempts, &verified)
            .map_err(ContinuationError::from_stats)?;
        Ok(ModelOutput {
            text: result.text,
            incomplete: result.incomplete,
            prompt_tokens: Some(Value::from(result.prompt_tokens)),
            output_tokens: Some(Value::from(result.output_tokens)),
            receipt_sha256: Some(result.receipt_sha256),
            seconds: Some(result.seconds),
        })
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
        let (body, request_hash) = self.route.request_body_and_hash(messages);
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

/// Build an ordered JSON tree for one receipt record.
fn receipt_pyjson(receipt: &Receipt) -> PyJson {
    let models = receipt
        .models
        .iter()
        .map(|model| PyJson::Str(model.clone()))
        .collect();
    let finishes = receipt
        .finish
        .iter()
        .map(|reason| PyJson::Str(reason.clone()))
        .collect();
    PyJson::Object(vec![
        ("provider".to_owned(), PyJson::Str(receipt.provider.clone())),
        ("models".to_owned(), PyJson::Array(models)),
        ("prompt".to_owned(), PyJson::Int(i128::from(receipt.prompt))),
        ("output".to_owned(), PyJson::Int(i128::from(receipt.output))),
        ("cost".to_owned(), PyJson::Float(receipt.cost)),
        ("cache".to_owned(), PyJson::from_value(&receipt.cache)),
        ("finish".to_owned(), PyJson::Array(finishes)),
        (
            "num_predict".to_owned(),
            PyJson::Int(i128::from(receipt.num_predict)),
        ),
        (
            "request_sha256".to_owned(),
            PyJson::Str(receipt.request_sha256.clone()),
        ),
    ])
}

/// Reconcile episode rows with receipt records stored in a file.
pub fn verify_meter(rows: &[Value], receipts_path: &Path) -> Result<MeterSummary> {
    let raw = read_text_bounded(receipts_path, MAX_RECORD_BYTES)?;
    let mut receipts = Vec::new();
    for line in pytext::split_lines(&raw) {
        receipts.push(load_record(line)?);
    }
    verify_meter_records(rows, &receipts).map_err(ContinuationError::from_lm)
}

/// Reconcile episode rows with parsed receipt records.
pub fn verify_meter_values(rows: &[Value], receipts: &[Value]) -> Result<MeterSummary> {
    verify_meter_records(rows, receipts).map_err(ContinuationError::from_lm)
}
