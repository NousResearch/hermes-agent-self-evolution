//! One metered remote routing request: an N=1 smoke, never a collection grid.
//!
//! The prompt is the exact [`crate::selectors::selection_prompt`] for one pinned public test
//! request, the same bytes the order study's `original` arm sends. Every route
//! field is required; anything missing or unsupported fails before a file or a
//! request exists. There are no retries. The serialized body digest is written
//! to `PATH.plan.json` before dispatch, the receipt is appended before the reply
//! is validated, and a result row is written only when exactly one receipt binds
//! to the planned request.
//!
//! The remote HTTPS transport is supplied by the caller through
//! [`crate::smoke::SmokeTransport`], so this crate links no TLS stack and tests can inject a
//! deterministic fixture.

use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use hermes_evolve_core::digest::sha256_str;
use hermes_evolve_lm::client::ChatMessage;
use hermes_evolve_lm::nous::{
    MODELS, NousRoute, StreamAssembly, assemble_stream_tracking, parse_record, receipt_hash,
    validate_num_predict, verify_meter,
};
use serde_json::{Map, Value, json};

use crate::catalog::SkillCatalog;
use crate::dataset::RoutingDataset;
use crate::error::{Result, RoutingError};
use crate::selectors::{parse_selection, selection_prompt};
use crate::util::{parse_unique_json, read_bounded_lines, read_bounded_text};

/// Roles accepted by the smoke command.
pub const ROLES: &[&str] = &["selector"];
/// Provider label accepted by the smoke command.
pub const PROVIDER: &str = "nous";
/// Pinned public catalog digest.
pub const CATALOG_PIN: &str = "96adc9a5f48fd92d";
/// Pinned public test-split digest.
pub const DATASET_PIN: &str = "cfa1b3841ac4bf9a42e8fe3c3ebc9653c8e49ebc0584bd571d7884192281bd02";

/// Maximum size of one smoke result or plan record.
const MAX_SMOKE_RECORD_BYTES: usize = 8 * 1024 * 1024;
/// Maximum size of the smoke receipt journal.
const MAX_SMOKE_RECEIPTS_BYTES: usize = 8 * 1024 * 1024;
/// Maximum size of one receipt JSONL line.
const MAX_SMOKE_LINE_BYTES: usize = 1024 * 1024;
/// Maximum physical lines accepted in one receipt journal.
const MAX_SMOKE_RECEIPT_ROWS: usize = 1000;

/// Digests that pin the public catalog and test split.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pins {
    /// Catalog digest the request must resolve against.
    pub catalog: String,
    /// Dataset digest the request must resolve against.
    pub dataset: String,
}

impl Pins {
    /// Returns the pinned public digests.
    pub fn pinned() -> Self {
        Self {
            catalog: CATALOG_PIN.to_owned(),
            dataset: DATASET_PIN.to_owned(),
        }
    }
}

impl Default for Pins {
    fn default() -> Self {
        Self::pinned()
    }
}

/// One validated N=1 smoke configuration.
#[derive(Clone, Debug)]
pub struct SmokeConfig {
    /// Selector role; must be `selector`.
    pub role: String,
    /// Provider; must be `nous`.
    pub provider: String,
    /// Model identifier; must be one of the supported routes.
    pub model: String,
    /// Output token ceiling.
    pub max_tokens: u32,
    /// Request budget; must be exactly one.
    pub max_requests: u32,
    /// Pinned test request identifier.
    pub request_id: String,
    /// Result row path; the plan and receipt paths derive from it.
    pub out: PathBuf,
    /// Catalog and dataset pins.
    pub pins: Pins,
}

impl SmokeConfig {
    /// Builds a configuration with the pinned public digests.
    pub fn new(
        model: impl Into<String>,
        max_tokens: u32,
        request_id: impl Into<String>,
        out: impl Into<PathBuf>,
    ) -> Self {
        Self {
            role: "selector".to_owned(),
            provider: PROVIDER.to_owned(),
            model: model.into(),
            max_tokens,
            max_requests: 1,
            request_id: request_id.into(),
            out: out.into(),
            pins: Pins::pinned(),
        }
    }
}

/// One transport response with its HTTP status and streamed body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SmokeResponse {
    /// HTTP status code.
    pub status: u16,
    /// Raw response body, including `data:` stream lines.
    pub body: String,
}

/// Caller-supplied transport for the single remote dispatch.
///
/// Implementations may reach the remote HTTPS endpoint or return a
/// deterministic fixture. The command calls [`SmokeTransport::send`] exactly
/// once and never retries.
pub trait SmokeTransport {
    /// Sends one serialized request body and returns the response.
    fn send(&self, body: &str) -> Result<SmokeResponse>;
}

/// Returns the result, plan, and receipt paths derived from `out`.
pub fn paths(out: &Path) -> (PathBuf, PathBuf, PathBuf) {
    (
        out.to_path_buf(),
        out.with_extension("plan.json"),
        out.with_extension("receipts.jsonl"),
    )
}

/// Resolves one pinned test request and its exact selection prompt.
fn resolve_request(
    skills: &Path,
    dataset: &RoutingDataset,
    request_id: &str,
    pins: &Pins,
) -> Result<(SkillCatalog, String)> {
    let catalog = SkillCatalog::from_skills_dir(skills)?;
    if catalog.digest() != pins.catalog || dataset.digest() != pins.dataset {
        return Err(RoutingError::Value(
            "requires the pinned public skill listing and test split".to_owned(),
        ));
    }
    let mut matches = dataset
        .examples
        .iter()
        .filter(|example| example.id.as_str() == request_id);
    let Some(example) = matches.next() else {
        return Err(RoutingError::Value(format!(
            "unknown pinned test request {request_id:?}"
        )));
    };
    if matches.next().is_some() {
        return Err(RoutingError::Value(format!(
            "unknown pinned test request {request_id:?}"
        )));
    }
    let prompt = selection_prompt(&example.query, &catalog);
    Ok((catalog, prompt))
}

/// Validates every route field before any file or request is created.
fn validate_route(config: &SmokeConfig) -> Result<NousRoute> {
    if config.max_requests != 1 {
        return Err(RoutingError::Value(
            "--max-requests must be 1: this command is an N=1 smoke, not a grid".to_owned(),
        ));
    }
    if !MODELS.contains(&config.model.as_str()) {
        return Err(RoutingError::Value(format!(
            "--model must be one of: {}",
            MODELS.join(", ")
        )));
    }
    let route = NousRoute::new(&config.model, config.max_tokens)
        .map_err(|error| RoutingError::Value(error.to_string()))?;
    if !ROLES.contains(&config.role.as_str()) {
        return Err(RoutingError::Value(
            "--role must be one of: selector".to_owned(),
        ));
    }
    if config.provider != PROVIDER {
        return Err(RoutingError::Value(format!(
            "--provider must be {PROVIDER}"
        )));
    }
    Ok(route)
}

/// Runs one metered smoke request over the supplied transport.
///
/// Returns the result row on success. A transport or validation failure leaves
/// the plan and any receipt in place, matching the offline evidence trail.
pub fn run(
    config: &SmokeConfig,
    skills: &Path,
    dataset: &RoutingDataset,
    transport: &dyn SmokeTransport,
) -> Result<Value> {
    let key = std::env::var("NOUS_API_KEY").ok();
    run_with_key(config, skills, dataset, transport, key.as_deref())
}

/// Runs one smoke request with an explicit credential.
///
/// Passing `None` exercises the same missing-key failure as an unset
/// `NOUS_API_KEY`.
pub fn run_with_key(
    config: &SmokeConfig,
    skills: &Path,
    dataset: &RoutingDataset,
    transport: &dyn SmokeTransport,
    key: Option<&str>,
) -> Result<Value> {
    let route = validate_route(config)?;
    validate_key(key)?;
    let (catalog, prompt) = resolve_request(skills, dataset, &config.request_id, &config.pins)?;
    let (out, plan_path, receipts_path) = paths(&config.out);
    if out.exists() || plan_path.exists() || receipts_path.exists() {
        return Err(RoutingError::Value(format!(
            "refusing to reuse existing smoke outputs for {}",
            out.display()
        )));
    }
    let messages = [ChatMessage::user(prompt.clone())];
    let body = route.request_body(&messages);
    let plan = plan_value(config, &catalog, &prompt, &body);
    create_json(&plan_path, &plan).map_err(|error| {
        RoutingError::Value(format!(
            "cannot create smoke files; no request sent: {error}"
        ))
    })?;
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&receipts_path)
        .map_err(|error| {
            RoutingError::Value(format!(
                "cannot create smoke files; no request sent: {error}"
            ))
        })?;
    let expected_request = sha256_str(&body);
    let started = Instant::now();
    let response = transport.send(&body)?;
    let elapsed = started.elapsed().as_secs_f64();
    let seconds = ((elapsed * 1000.0).round() / 1000.0).max(0.0);
    if response.status != 200 {
        return Err(RoutingError::Value(format!(
            "smoke failed, no retry: unexpected HTTP status {}",
            response.status
        )));
    }
    let assembly = assemble_stream_tracking(response.body.split('\n'));
    let Some(completion) = assembly.completion.as_ref() else {
        if assembly.usage.is_some() {
            let receipt = failed_receipt(&assembly, &expected_request, config.max_tokens);
            append_json_line(&receipts_path, &receipt)?;
        }
        let message = assembly
            .error
            .as_ref()
            .map_or_else(|| "stream assembly failed".to_owned(), ToString::to_string);
        return Err(RoutingError::Value(format!(
            "smoke failed, no retry: {message}"
        )));
    };
    let receipt = match build_receipt(
        completion,
        &assembly.costs,
        &expected_request,
        config.max_tokens,
    ) {
        Ok(receipt) => receipt,
        Err(error) => {
            if assembly.usage.is_some() {
                let receipt = failed_receipt(&assembly, &expected_request, config.max_tokens);
                append_json_line(&receipts_path, &receipt)?;
            }
            return Err(error);
        }
    };
    let receipt_sha256 = receipt_hash(&receipt);
    append_json_line(&receipts_path, &receipt)?;
    validate_reply(config, completion, &receipt)?;
    let row = row_value(
        config,
        &catalog,
        &plan,
        &receipt,
        &receipt_sha256,
        &completion.text,
        seconds,
    );
    create_json(&out, &row)?;
    Ok(row)
}

/// Validates the receipt-bound reply and fails closed on any inconsistency.
fn validate_reply(
    config: &SmokeConfig,
    completion: &hermes_evolve_lm::nous::AssembledCompletion,
    receipt: &Value,
) -> Result<()> {
    if completion.models.len() != 1
        || completion.models.first().map(String::as_str) != Some(config.model.as_str())
    {
        return Err(RoutingError::Value(
            "smoke failed: receipt missing, duplicated or bound to another request".to_owned(),
        ));
    }
    if !matches!(completion.finishes.as_slice(), [finish] if finish.as_str() == "stop") {
        return Err(RoutingError::Value(format!(
            "smoke failed: incomplete reply ({:?}); receipt kept",
            completion.finishes
        )));
    }
    if completion.text.trim().is_empty() {
        return Err(RoutingError::Value(
            "smoke failed: incomplete reply (empty); receipt kept".to_owned(),
        ));
    }
    let output_tokens = receipt
        .get("output")
        .and_then(Value::as_u64)
        .unwrap_or_default();
    if output_tokens > u64::from(config.max_tokens) {
        return Err(RoutingError::Value(
            "smoke failed: output exceeds cap or differs from receipt".to_owned(),
        ));
    }
    let digest = receipt
        .get("output_sha256")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if digest != sha256_str(&completion.text) {
        return Err(RoutingError::Value(
            "smoke failed: output exceeds cap or differs from receipt".to_owned(),
        ));
    }
    Ok(())
}

/// Builds the plan record written before dispatch.
fn plan_value(config: &SmokeConfig, catalog: &SkillCatalog, prompt: &str, body: &str) -> Value {
    let mut plan = BTreeMap::new();
    plan.insert("role".to_owned(), Value::String(config.role.clone()));
    plan.insert(
        "provider".to_owned(),
        Value::String(config.provider.clone()),
    );
    plan.insert("model".to_owned(), Value::String(config.model.clone()));
    plan.insert("max_tokens".to_owned(), Value::from(config.max_tokens));
    plan.insert("max_requests".to_owned(), Value::from(1));
    plan.insert("retries".to_owned(), Value::from(0));
    plan.insert(
        "request_id".to_owned(),
        Value::String(config.request_id.clone()),
    );
    plan.insert("catalog".to_owned(), Value::String(catalog.digest()));
    plan.insert(
        "dataset".to_owned(),
        Value::String(config.pins.dataset.clone()),
    );
    plan.insert(
        "prompt_sha256".to_owned(),
        Value::String(sha256_str(prompt)),
    );
    plan.insert(
        "expected_request_sha256".to_owned(),
        Value::String(sha256_str(body)),
    );
    Value::Object(plan.into_iter().collect())
}

/// Builds the receipt record, including the exact answer digest for `stop`.
fn build_receipt(
    completion: &hermes_evolve_lm::nous::AssembledCompletion,
    costs: &[f64],
    request_sha256: &str,
    max_tokens: u32,
) -> Result<Value> {
    let usage = completion
        .usage
        .as_object()
        .ok_or_else(|| RoutingError::Value("smoke failed: invalid usage object".to_owned()))?;
    let prompt = required_u64(usage, "prompt_tokens")?;
    let output = required_u64(usage, "completion_tokens")?;
    let cost_value = if costs.len() > 1 {
        Value::Null
    } else {
        let reported = usage
            .get("cost")
            .and_then(Value::as_f64)
            .filter(|value| value.is_finite() && *value >= 0.0)
            .ok_or_else(|| RoutingError::Value("smoke failed: invalid reported cost".to_owned()))?;
        serde_json::Number::from_f64(reported).map_or(Value::Null, Value::Number)
    };
    let cache = usage
        .get("prompt_tokens_details")
        .filter(|value| value.as_object().is_some_and(|map| !map.is_empty()))
        .cloned()
        .unwrap_or_else(|| Value::Object(Map::new()));
    let models = completion
        .models
        .iter()
        .map(|model| Value::String(model.clone()))
        .collect();
    let finishes = completion
        .finishes
        .iter()
        .map(|finish| Value::String(finish.clone()))
        .collect();
    let mut receipt = BTreeMap::new();
    receipt.insert("provider".to_owned(), Value::String(PROVIDER.to_owned()));
    receipt.insert("models".to_owned(), Value::Array(models));
    receipt.insert("prompt".to_owned(), Value::from(prompt));
    receipt.insert("output".to_owned(), Value::from(output));
    receipt.insert("cost".to_owned(), cost_value);
    receipt.insert("cache".to_owned(), cache);
    receipt.insert("finish".to_owned(), Value::Array(finishes));
    receipt.insert("num_predict".to_owned(), Value::from(max_tokens));
    receipt.insert(
        "request_sha256".to_owned(),
        Value::String(request_sha256.to_owned()),
    );
    if costs.len() > 1 {
        receipt.insert("reported_costs".to_owned(), reported_costs(costs));
    } else if matches!(
        completion.finishes.as_slice(),
        [finish] if finish.as_str() == "stop"
    ) {
        receipt.insert(
            "output_sha256".to_owned(),
            Value::String(sha256_str(&completion.text)),
        );
    }
    Ok(Value::Object(receipt.into_iter().collect()))
}

/// Builds a billing receipt from usage observed before a stream failure.
fn failed_receipt(assembly: &StreamAssembly, request_sha256: &str, max_tokens: u32) -> Value {
    let usage = assembly.usage.as_ref().and_then(Value::as_object);
    let field = |key: &str| {
        usage
            .and_then(|map| map.get(key))
            .cloned()
            .unwrap_or(Value::Null)
    };
    let cache = usage
        .and_then(|map| map.get("prompt_tokens_details"))
        .filter(|value| value.as_object().is_some_and(|map| !map.is_empty()))
        .cloned()
        .unwrap_or_else(|| Value::Object(Map::new()));
    let models = assembly
        .models
        .iter()
        .map(|model| Value::String(model.clone()))
        .collect();
    let finishes = assembly
        .finishes
        .iter()
        .map(|finish| Value::String(finish.clone()))
        .collect();
    let mut receipt = BTreeMap::new();
    receipt.insert("provider".to_owned(), Value::String(PROVIDER.to_owned()));
    receipt.insert("models".to_owned(), Value::Array(models));
    receipt.insert("prompt".to_owned(), field("prompt_tokens"));
    receipt.insert("output".to_owned(), field("completion_tokens"));
    receipt.insert(
        "cost".to_owned(),
        if assembly.costs.len() > 1 {
            Value::Null
        } else {
            field("cost")
        },
    );
    receipt.insert("cache".to_owned(), cache);
    receipt.insert("finish".to_owned(), Value::Array(finishes));
    receipt.insert("num_predict".to_owned(), Value::from(max_tokens));
    receipt.insert(
        "request_sha256".to_owned(),
        Value::String(request_sha256.to_owned()),
    );
    if assembly.costs.len() > 1 {
        receipt.insert("reported_costs".to_owned(), reported_costs(&assembly.costs));
    }
    receipt.insert("stream_failed".to_owned(), Value::Bool(true));
    Value::Object(receipt.into_iter().collect())
}

/// Renders distinct reported costs for an ambiguous-charge receipt.
fn reported_costs(costs: &[f64]) -> Value {
    Value::Array(
        costs
            .iter()
            .map(|cost| serde_json::Number::from_f64(*cost).map_or(Value::Null, Value::Number))
            .collect(),
    )
}

/// Builds the result row persisted only after every check passes.
fn row_value(
    config: &SmokeConfig,
    catalog: &SkillCatalog,
    plan: &Value,
    receipt: &Value,
    receipt_sha256: &str,
    text: &str,
    seconds: f64,
) -> Value {
    let returned = receipt
        .get("models")
        .and_then(Value::as_array)
        .and_then(|models| models.first())
        .cloned()
        .unwrap_or(Value::Null);
    let finish = receipt
        .get("finish")
        .and_then(Value::as_array)
        .and_then(|finishes| finishes.first())
        .cloned()
        .unwrap_or(Value::Null);
    let mut row = BTreeMap::new();
    row.insert("role".to_owned(), Value::String(config.role.clone()));
    row.insert(
        "provider".to_owned(),
        Value::String(config.provider.clone()),
    );
    row.insert("model".to_owned(), Value::String(config.model.clone()));
    row.insert("returned".to_owned(), returned);
    row.insert(
        "request_id".to_owned(),
        Value::String(config.request_id.clone()),
    );
    row.insert(
        "prompt_sha256".to_owned(),
        plan.get("prompt_sha256").cloned().unwrap_or(Value::Null),
    );
    row.insert(
        "request_sha256".to_owned(),
        receipt
            .get("request_sha256")
            .cloned()
            .unwrap_or(Value::Null),
    );
    row.insert(
        "receipt_sha256".to_owned(),
        Value::String(receipt_sha256.to_owned()),
    );
    row.insert("finish".to_owned(), finish);
    row.insert("max_tokens".to_owned(), Value::from(config.max_tokens));
    row.insert(
        "input_tokens".to_owned(),
        receipt.get("prompt").cloned().unwrap_or(Value::Null),
    );
    row.insert(
        "output_tokens".to_owned(),
        receipt.get("output").cloned().unwrap_or(Value::Null),
    );
    row.insert(
        "cost".to_owned(),
        receipt.get("cost").cloned().unwrap_or(Value::Null),
    );
    row.insert("seconds".to_owned(), Value::from(seconds));
    row.insert("output".to_owned(), Value::String(text.to_owned()));
    row.insert(
        "decision".to_owned(),
        Value::String(parse_selection(text, catalog).outcome_label()),
    );
    Value::Object(row.into_iter().collect())
}

/// Validates the row's integer token counts and finite non-negative meter fields.
fn validate_row(row: &Value) -> Result<()> {
    for key in ["max_tokens", "input_tokens", "output_tokens"] {
        if row.get(key).and_then(Value::as_u64).is_none() {
            return Err(RoutingError::Value(
                "expected integer token counts and limit".to_owned(),
            ));
        }
    }
    for key in ["cost", "seconds"] {
        let valid = row
            .get(key)
            .and_then(Value::as_f64)
            .is_some_and(|value| value.is_finite() && value >= 0.0);
        if !valid {
            return Err(RoutingError::Value(format!("invalid {key}")));
        }
    }
    Ok(())
}

/// Offline replay: recomputes the prompt and body, then binds plan, receipt, and row.
pub fn verify(skills: &Path, out: &Path, dataset: &RoutingDataset, pins: &Pins) -> Result<Value> {
    let (out, plan_path, receipts_path) = paths(out);
    let plan = read_record(&plan_path)?;
    let row = read_record(&out)?;
    let plan_max_tokens = plan
        .get("max_tokens")
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| {
            RoutingError::Value("num_predict must be an integer from 1 to 4096".to_owned())
        })?;
    validate_num_predict(plan_max_tokens)
        .map_err(|error| RoutingError::Value(error.to_string()))?;
    validate_row(&row)?;
    let role_ok = plan
        .get("role")
        .and_then(Value::as_str)
        .is_some_and(|role| ROLES.contains(&role));
    let provider_ok = plan.get("provider").and_then(Value::as_str) == Some(PROVIDER);
    let model = plan
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(|| RoutingError::Value("plan route is not a supported N=1 smoke".to_owned()))?;
    let model_ok = MODELS.contains(&model);
    let max_requests_ok = plan.get("max_requests").and_then(Value::as_u64) == Some(1);
    let retries_ok = plan.get("retries").and_then(Value::as_u64) == Some(0);
    let pins_ok = plan.get("catalog").and_then(Value::as_str) == Some(pins.catalog.as_str())
        && plan.get("dataset").and_then(Value::as_str) == Some(pins.dataset.as_str());
    if !(role_ok && provider_ok && model_ok && max_requests_ok && retries_ok && pins_ok) {
        return Err(RoutingError::Value(
            "plan route is not a supported N=1 smoke".to_owned(),
        ));
    }
    let request_id = plan
        .get("request_id")
        .and_then(Value::as_str)
        .ok_or_else(|| RoutingError::Value("plan route is not a supported N=1 smoke".to_owned()))?;
    let (catalog, prompt) = resolve_request(skills, dataset, request_id, pins)?;
    let route = NousRoute::new(model, plan_max_tokens)
        .map_err(|error| RoutingError::Value(error.to_string()))?;
    let body = route.request_body(&[ChatMessage::user(prompt.clone())]);
    if plan.get("prompt_sha256").and_then(Value::as_str) != Some(sha256_str(&prompt).as_str())
        || plan.get("expected_request_sha256").and_then(Value::as_str)
            != Some(sha256_str(&body).as_str())
    {
        return Err(RoutingError::Value(
            "plan does not match the pinned request".to_owned(),
        ));
    }
    for key in [
        "role",
        "provider",
        "model",
        "request_id",
        "prompt_sha256",
        "max_tokens",
    ] {
        if row.get(key) != plan.get(key) {
            return Err(RoutingError::Value(format!(
                "result {key} differs from plan"
            )));
        }
    }
    let receipts = read_receipts(&receipts_path)?;
    if receipts.len() != 1
        || receipts[0].get("request_sha256").and_then(Value::as_str)
            != Some(sha256_str(&body).as_str())
    {
        return Err(RoutingError::Value(
            "expected exactly one receipt bound to the planned request".to_owned(),
        ));
    }
    if row.get("request_sha256").and_then(Value::as_str) != Some(sha256_str(&body).as_str())
        || row.get("returned").and_then(Value::as_str) != Some(model)
    {
        return Err(RoutingError::Value(
            "result is not bound to the planned request and model".to_owned(),
        ));
    }
    let meter_row = json!({
        "model": model,
        "calls": 1,
        "actions": ["decision"],
        "num_predict": plan_max_tokens,
        "prompt_tokens": row.get("input_tokens"),
        "output_tokens": row.get("output_tokens"),
        "prompt_tokens_reported_calls": 1,
        "receipt_sha256": [row.get("receipt_sha256")],
    });
    let meter = verify_meter(&[meter_row], &receipts)
        .map_err(|error| RoutingError::Value(error.to_string()))?;
    let row_cost = row.get("cost").and_then(Value::as_f64).unwrap_or(f64::NAN);
    if meter.cost.to_bits() != row_cost.to_bits() {
        return Err(RoutingError::Value(
            "result cost differs from receipt".to_owned(),
        ));
    }
    if row.get("finish").and_then(Value::as_str) != Some("stop") {
        return Err(RoutingError::Value(
            "missing or incomplete result".to_owned(),
        ));
    }
    let Some(output) = row.get("output").and_then(Value::as_str) else {
        return Err(RoutingError::Value(
            "missing or incomplete result".to_owned(),
        ));
    };
    if output.trim().is_empty() {
        return Err(RoutingError::Value(
            "missing or incomplete result".to_owned(),
        ));
    }
    let output_tokens = row
        .get("output_tokens")
        .and_then(Value::as_u64)
        .unwrap_or_default();
    if output_tokens > u64::from(plan_max_tokens)
        || receipts[0].get("output_sha256").and_then(Value::as_str)
            != Some(sha256_str(output).as_str())
    {
        return Err(RoutingError::Value(
            "output exceeds cap or differs from receipt".to_owned(),
        ));
    }
    let decision = parse_selection(output, &catalog).outcome_label();
    if row.get("decision").and_then(Value::as_str) != Some(decision.as_str()) {
        return Err(RoutingError::Value(
            "decision differs from recorded output".to_owned(),
        ));
    }
    let mut summary = serde_json::to_value(&meter)?;
    if let Some(object) = summary.as_object_mut() {
        object.insert("decision".to_owned(), Value::String(decision));
    }
    Ok(summary)
}

/// Ensures a credential is present before any request is built.
fn validate_key(key: Option<&str>) -> Result<()> {
    hermes_evolve_lm::nous::resolve_nous_key_from(key)
        .map(|_| ())
        .map_err(|error| RoutingError::Value(error.to_string()))
}

/// Reads one required JSON integer field.
fn required_u64(object: &Map<String, Value>, key: &str) -> Result<u64> {
    object
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| RoutingError::Value("invalid token count".to_owned()))
}

/// Reads one JSON record, rejecting duplicate keys and non-objects.
fn read_record(path: &Path) -> Result<Value> {
    let raw = read_bounded_text(path, MAX_SMOKE_RECORD_BYTES)?;
    let value = parse_unique_json(&raw)?;
    if value.is_object() {
        Ok(value)
    } else {
        Err(RoutingError::Value(
            "expected a continuation record".to_owned(),
        ))
    }
}

/// Reads receipt JSONL records under byte, line, and row caps.
fn read_receipts(path: &Path) -> Result<Vec<Value>> {
    let mut rows = Vec::new();
    read_bounded_lines(
        path,
        MAX_SMOKE_RECEIPTS_BYTES,
        MAX_SMOKE_LINE_BYTES,
        MAX_SMOKE_RECEIPT_ROWS,
        false,
        |_, line| {
            rows.push(parse_record(line).map_err(|error| RoutingError::Value(error.to_string()))?);
            Ok(())
        },
    )?;
    Ok(rows)
}

/// Writes a JSON object with sorted keys, refusing to overwrite.
fn create_json(path: &Path, value: &Value) -> std::io::Result<()> {
    let text = serde_json::to_string(value).map_err(std::io::Error::other)?;
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(text.as_bytes())?;
    file.flush()
}

/// Appends one compact JSON record and a newline.
fn append_json_line(path: &Path, value: &Value) -> Result<()> {
    let text = serde_json::to_string(value)?;
    let mut file = OpenOptions::new().append(true).open(path)?;
    file.write_all(text.as_bytes())?;
    file.write_all(b"\n")?;
    file.flush()?;
    Ok(())
}
