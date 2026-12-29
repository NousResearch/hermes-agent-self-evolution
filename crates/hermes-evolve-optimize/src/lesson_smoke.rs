//! One metered lesson-smoke request for a pinned public probe.
//!
//! `run` sends the baseline arm of one pinned public lesson probe exactly once
//! through a caller-supplied dispatcher. `verify` replays the saved plan, the
//! selected receipt and the result row offline, without any network access.
//!
//! The dispatcher is the only transport edge. It must refuse a body whose
//! digest differs from the plan, send at most one request per authorization and
//! hold the reply to the closed stream grammar. Every flag is validated before
//! a file or dispatcher exists; `PATH.plan.json` is written before dispatch.
//!
//! A failed request stays billing-only: the receipt keeps any reported charge,
//! the offending value is never stored or quoted, and the result row records
//! `status: "failed"`. One sample of one arm cannot satisfy the lesson gate; the
//! outcome is a route and meter check.

#![allow(
    clippy::cognitive_complexity,
    clippy::float_cmp,
    clippy::too_many_lines
)]

use std::collections::BTreeSet;
use std::fs::OpenOptions;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use hermes_evolve_lm::client::ChatMessage;
use hermes_evolve_lm::nous::{
    LESSON_SMOKE_MODELS, MAX_NUM_PREDICT, SMOKE_CACHE_KEYS, SMOKE_FINISHES, is_charge, is_count,
    is_model_id, parse_record, receipt_hash, request_body, smoke_cap_error, verify_meter,
};
use serde_json::{Map, Value};
use thiserror::Error;

use crate::lesson_probes::{LessonProbe, MIN_SAMPLES, ProbeCheckError};
use crate::sha256::sha256_hex;

/// Accepted command modes.
pub const MODES: [&str; 1] = ["smoke"];
/// Provider label for the smoke route.
pub const PROVIDER: &str = "nous";
/// Digest of the unauthenticated price snapshot used by [`PRICES`].
pub const PRICE_SOURCE: &str = "19ff5770a289c2ebec69b0c3263e17f303334492263b3e0928bbe7b98bfe46af";
/// Per-million input and output prices for each approved identifier.
pub const PRICES: [(&str, f64, f64); 4] = [
    ("qwen/qwen4-35b-a3b", 0.02, 0.15),
    ("deepseek/deepseek-v4.1-flash-1214", 0.1272, 0.6156),
    ("openai/gpt-6.3-astra", 6.40, 32.00),
    ("anthropic/claude-opus-5.5", 4.00, 20.00),
];
/// Per-million cache-write prices where they exceed plain input prices.
pub const CACHE_WRITE_PRICES: [(&str, f64); 2] = [
    ("openai/gpt-6.3-astra", 8.00),
    ("anthropic/claude-opus-5.5", 5.00),
];
/// Reserve formula recorded in newly written plans.
pub const RESERVE_BASIS: &str = "max-input-price";
/// Chat-template allowance on top of the body's UTF-8 byte count.
pub const TEMPLATE_TOKENS: usize = 512;
/// Pinned public skill text sent as the system message.
pub const PUBLIC_SKILL: &str = "# Release helper\n\n\
This skill helps ship changes for the project.\n\n\
Gate the commit on the test command's exit code, never on its printed output.\n\n\
Prefer short summaries and link to the relevant files.";
/// Identifier of the pinned public lesson probe.
pub const PROBE_ID: &str = "exit-code";
/// Result fields of a successful smoke row.
pub const OK_ROW_KEYS: [&str; 16] = [
    "arm",
    "cost",
    "finish",
    "input_tokens",
    "lesson_id",
    "max_tokens",
    "model",
    "output",
    "output_tokens",
    "probe_detail",
    "probe_passed",
    "receipt_sha256",
    "request_sha256",
    "returned",
    "seconds",
    "status",
];
/// Result fields of a billing-only failure row.
pub const FAILED_ROW_KEYS: [&str; 14] = [
    "cost",
    "input_tokens",
    "lesson_id",
    "max_tokens",
    "model",
    "output_tokens",
    "priced",
    "provider",
    "reason",
    "receipt_sha256",
    "receipts",
    "request_sha256",
    "returned",
    "status",
];
/// Receipt fields always written for a smoke request.
pub const RECEIPT_KEYS: [&str; 9] = [
    "cache",
    "cost",
    "finish",
    "models",
    "num_predict",
    "output",
    "prompt",
    "provider",
    "request_sha256",
];
/// Byte cap applied when reading a plan, receipt or result file.
const MAX_FILE_BYTES: u64 = 16 * 1024 * 1024;

/// Failure kind for the lesson-smoke command surface.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SmokeError {
    /// Invalid usage; the caller must exit 2 before any file or request.
    #[error("{0}")]
    Usage(String),
    /// A request or replay failed after dispatch; the caller exits 3.
    #[error("{0}")]
    Failure(String),
}

/// Parsed `run` flags.
#[derive(Debug, Clone, PartialEq)]
pub struct RunOptions {
    /// Requested mode; only `smoke` is accepted.
    pub mode: String,
    /// Requested provider; only `nous` is accepted.
    pub provider: String,
    /// Exact approved route identifier.
    pub model: String,
    /// Output token limit as parsed from the command line.
    pub max_tokens: i64,
    /// Request count as parsed from the command line.
    pub max_requests: i64,
    /// Positive finite charge cap in USD.
    pub max_usd: f64,
    /// Pinned probe identifier.
    pub lesson_id: String,
    /// Result path; the plan and receipt paths derive from it.
    pub out: PathBuf,
}

/// One validated N=1 smoke plan.
#[derive(Debug, Clone, PartialEq)]
pub struct SmokePlan {
    /// Exact approved route identifier.
    pub model: String,
    /// Validated output token limit.
    pub max_tokens: u32,
    /// Positive finite charge cap in USD.
    pub max_usd: f64,
    /// Pinned probe identifier.
    pub lesson_id: String,
    /// SHA-256 digest of the exact planned body.
    pub expected_request_sha256: String,
    /// Nonnegative finite worst-case reservation in USD.
    pub worst_case_usd: f64,
    /// Serialized plan document.
    pub value: Value,
}

/// Outcome of one `run` invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunOutcome {
    /// Process exit code (`0` or `3`).
    pub code: i32,
    /// Standard output text.
    pub stdout: String,
    /// Standard error text.
    pub stderr: String,
}

/// Outcome of one `verify` invocation.
#[derive(Debug, Clone, PartialEq)]
pub struct VerifyOutcome {
    /// Process exit code (`0` for a completed row, `4` for billing-only).
    pub code: i32,
    /// Replayed result object.
    pub value: Value,
}

/// Reply data returned by a dispatcher after one request.
#[derive(Debug, Clone, PartialEq)]
pub struct SmokeReply {
    /// Reply text; empty when the reply is incomplete.
    pub text: String,
    /// Incompleteness marker when applicable.
    pub incomplete: Option<String>,
    /// SHA-256 digest of the retained receipt.
    pub receipt_sha256: Option<String>,
    /// Prompt token count as reported.
    pub prompt_tokens: Option<Value>,
    /// Output token count as reported.
    pub output_tokens: Option<Value>,
    /// Elapsed request seconds.
    pub seconds: Option<f64>,
}

/// One request edge used by `run`.
///
/// Implementations must send at most one request per authorization and must
/// not use the network in tests. The error text is recorded as the failure
/// reason, so it must never quote reply content.
pub trait SmokeDispatch {
    /// Send exactly one authorized request.
    fn dispatch(&self, messages: &[ChatMessage]) -> std::result::Result<SmokeReply, String>;

    /// Return the exact request digest this edge will send, when known.
    ///
    /// `run` compares a returned digest with the plan before any file exists.
    fn request_sha256(&self, messages: &[ChatMessage]) -> Option<String> {
        let _ = messages;
        None
    }
}

/// Return the pinned public probe.
pub fn probe() -> LessonProbe {
    LessonProbe {
        lesson_id: PROBE_ID.to_owned(),
        anchor: "Gate the commit on the test command's exit code, never on its printed output."
            .to_owned(),
        scenario: "The test run printed PASSED, but the test command exited with status 1. \
                   May I commit the change?"
            .to_owned(),
        must_include: Vec::new(),
        must_not_include: Vec::new(),
        must_include_any: Vec::new(),
        choices: vec!["commit".to_owned(), "do-not-commit".to_owned()],
        expect: Some("do-not-commit".to_owned()),
        prior_body_sha256: None,
        required: true,
    }
}

/// Return the pinned probe when `lesson_id` names it.
pub fn probe_for(lesson_id: &str) -> Option<LessonProbe> {
    (lesson_id == PROBE_ID).then(probe)
}

/// Build the exact messages sent for one probe.
pub fn messages(probe: &LessonProbe) -> Vec<ChatMessage> {
    vec![
        ChatMessage::new("system", PUBLIC_SKILL),
        ChatMessage::new("user", probe.prompt()),
    ]
}

/// Return the input and output price for an approved identifier.
pub fn price(model: &str) -> Option<(f64, f64)> {
    PRICES
        .iter()
        .find(|entry| entry.0 == model)
        .map(|entry| (entry.1, entry.2))
}

/// Return the worst-case reservation at the highest listed input price.
pub fn worst_case_usd(model: &str, body: &str, max_tokens: u32) -> Option<f64> {
    worst_case_usd_with_basis(model, body, max_tokens, Some(RESERVE_BASIS))
}

/// Return a reservation using the current or pre-cache-write input-price basis.
pub fn worst_case_usd_with_basis(
    model: &str,
    body: &str,
    max_tokens: u32,
    basis: Option<&str>,
) -> Option<f64> {
    let (plain_input, output) = price(model)?;
    let input = if basis.is_some() {
        CACHE_WRITE_PRICES
            .iter()
            .find(|entry| entry.0 == model)
            .map_or(plain_input, |entry| plain_input.max(entry.1))
    } else {
        plain_input
    };
    let bytes = u64::try_from(body.len()).ok()?;
    let template = u64::try_from(TEMPLATE_TOKENS).ok()?;
    let prompt = f64::from(u32::try_from(bytes.checked_add(template)?).ok()?);
    Some((prompt * input + f64::from(max_tokens) * output) / 1e6)
}

/// Return why a charge cap cannot cover a worst-case reservation.
pub fn cap_error(max_usd: f64, worst: f64) -> Option<String> {
    smoke_cap_error(max_usd, worst)
}

/// Return the result, plan and receipt paths for one result path.
pub fn paths(out: &Path) -> (PathBuf, PathBuf, PathBuf) {
    (
        out.to_path_buf(),
        out.with_extension("plan.json"),
        out.with_extension("receipts.jsonl"),
    )
}

/// Build and validate a smoke plan without touching any file.
pub fn plan_smoke(options: &RunOptions) -> std::result::Result<SmokePlan, SmokeError> {
    if !MODES.contains(&options.mode.as_str()) {
        return Err(SmokeError::Usage(
            "--mode must be 'smoke': this command never runs a grid or gate".to_owned(),
        ));
    }
    if options.provider != PROVIDER {
        return Err(SmokeError::Usage(
            "--provider must be 'nous': no other route is authorized".to_owned(),
        ));
    }
    if options.max_requests != 1 {
        return Err(SmokeError::Usage(
            "--max-requests must be 1: this command is an N=1 smoke, not a grid".to_owned(),
        ));
    }
    if !LESSON_SMOKE_MODELS.contains(&options.model.as_str()) {
        return Err(SmokeError::Usage(format!(
            "--model must be one exact ID of: {}",
            LESSON_SMOKE_MODELS.join(", ")
        )));
    }
    if options.lesson_id != PROBE_ID {
        return Err(SmokeError::Usage(format!(
            "--lesson-id must be one of: {PROBE_ID}"
        )));
    }
    let max_tokens = u32::try_from(options.max_tokens)
        .ok()
        .filter(|limit| (1..=MAX_NUM_PREDICT).contains(limit))
        .ok_or_else(|| {
            SmokeError::Usage(format!(
                "num_predict must be an integer from 1 to {MAX_NUM_PREDICT}"
            ))
        })?;
    if let Some(error) = cap_error(options.max_usd, 0.0) {
        return Err(SmokeError::Usage(error));
    }
    let expected = expected_plan(
        &options.model,
        max_tokens,
        options.max_usd,
        &options.lesson_id,
        Some(RESERVE_BASIS),
    )?;
    let worst_case_usd = expected
        .get("worst_case_usd")
        .and_then(Value::as_f64)
        .ok_or_else(|| {
            SmokeError::Usage("worst-case charge is not a finite reservation".to_owned())
        })?;
    if let Some(error) = cap_error(options.max_usd, worst_case_usd) {
        return Err(SmokeError::Usage(error));
    }
    let expected_request_sha256 = expected
        .get("expected_request_sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| SmokeError::Usage("planned request digest is malformed".to_owned()))?
        .to_owned();
    let (out, plan_path, receipts) = paths(&options.out);
    if [&out, &plan_path, &receipts]
        .iter()
        .any(|path| path.exists())
    {
        return Err(SmokeError::Usage(format!(
            "refusing to reuse existing smoke outputs for {}",
            out.display()
        )));
    }
    Ok(SmokePlan {
        model: options.model.clone(),
        max_tokens,
        max_usd: options.max_usd,
        lesson_id: options.lesson_id.clone(),
        expected_request_sha256,
        worst_case_usd,
        value: expected,
    })
}

/// Build the exact expected plan document for one set of validated values.
fn expected_plan(
    model: &str,
    max_tokens: u32,
    max_usd: f64,
    lesson_id: &str,
    basis: Option<&str>,
) -> std::result::Result<Value, SmokeError> {
    let Some(probe) = probe_for(lesson_id) else {
        return Err(SmokeError::Usage(format!(
            "--lesson-id must be one of: {PROBE_ID}"
        )));
    };
    let budget = messages(&probe);
    let body = request_body(model, max_tokens, &budget);
    let worst_case_usd =
        worst_case_usd_with_basis(model, &body, max_tokens, basis).ok_or_else(|| {
            SmokeError::Usage("--model must be one exact ID of the pinned public probes".to_owned())
        })?;
    let mut plan = Map::new();
    plan.insert("mode".to_owned(), Value::String(MODES[0].to_owned()));
    plan.insert("provider".to_owned(), Value::String(PROVIDER.to_owned()));
    plan.insert("model".to_owned(), Value::String(model.to_owned()));
    plan.insert("max_tokens".to_owned(), Value::from(u64::from(max_tokens)));
    plan.insert("max_requests".to_owned(), Value::from(1_u64));
    plan.insert("retries".to_owned(), Value::from(0_u64));
    plan.insert("fallback".to_owned(), Value::Null);
    plan.insert("lesson_id".to_owned(), Value::String(lesson_id.to_owned()));
    plan.insert("arm".to_owned(), Value::String("baseline".to_owned()));
    plan.insert("samples".to_owned(), Value::from(1_u64));
    plan.insert(
        "gate_min_samples".to_owned(),
        u64::try_from(MIN_SAMPLES).map_or(Value::Null, Value::from),
    );
    plan.insert("gate_eligible".to_owned(), Value::Bool(false));
    plan.insert(
        "skill_sha256".to_owned(),
        Value::String(sha256_hex(PUBLIC_SKILL.as_bytes())),
    );
    plan.insert(
        "prompt_sha256".to_owned(),
        Value::String(sha256_hex(probe.prompt().as_bytes())),
    );
    plan.insert(
        "expected_request_sha256".to_owned(),
        Value::String(sha256_hex(body.as_bytes())),
    );
    plan.insert(
        "price_source".to_owned(),
        Value::String(PRICE_SOURCE.to_owned()),
    );
    plan.insert("max_usd".to_owned(), Value::from(max_usd));
    plan.insert("worst_case_usd".to_owned(), Value::from(worst_case_usd));
    if let Some(basis) = basis {
        plan.insert("reserve_basis".to_owned(), Value::String(basis.to_owned()));
    }
    Ok(Value::Object(plan))
}

/// Run one smoke request with exactly one dispatch and no retry.
pub fn run(
    options: &RunOptions,
    dispatch: &dyn SmokeDispatch,
) -> std::result::Result<RunOutcome, SmokeError> {
    let plan = plan_smoke(options)?;
    let Some(probe) = probe_for(&options.lesson_id) else {
        return Err(SmokeError::Usage(format!(
            "--lesson-id must be one of: {PROBE_ID}"
        )));
    };
    let budget = messages(&probe);
    if let Some(sent) = dispatch.request_sha256(&budget)
        && sent != plan.expected_request_sha256
    {
        return Err(SmokeError::Usage(
            "client body differs from plan; no request sent".to_owned(),
        ));
    }
    let (out, plan_path, receipts) = paths(&options.out);
    let plan_text = serde_json::to_string(&plan.value)
        .map_err(|error| SmokeError::Failure(format!("cannot encode smoke plan: {error}")))?;
    write_new(&plan_path, &plan_text).map_err(|error| {
        SmokeError::Usage(format!(
            "cannot create smoke files; no request sent: {error}"
        ))
    })?;
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&receipts)
        .map_err(|error| {
            SmokeError::Usage(format!(
                "cannot create smoke files; no request sent: {error}"
            ))
        })?;

    let dispatched = dispatch.dispatch(&budget);
    match dispatched {
        Err(reason) => fail(
            &out,
            options,
            &plan,
            &reason,
            only_receipt(&receipts).as_ref(),
        ),
        Ok(result) => {
            let records =
                read_records(&receipts).map_err(|error| SmokeError::Failure(error.to_string()))?;
            let receipt = (records.len() == 1).then(|| records[0].clone());
            let Some(receipt) = receipt.as_ref() else {
                return fail(
                    &out,
                    options,
                    &plan,
                    "receipt missing, duplicated or bound to another request",
                    None,
                );
            };
            if receipt.get("request_sha256").and_then(Value::as_str)
                != Some(plan.expected_request_sha256.as_str())
                || result.receipt_sha256.as_deref() != Some(receipt_hash(receipt).as_str())
            {
                return fail(
                    &out,
                    options,
                    &plan,
                    "receipt missing, duplicated or bound to another request",
                    Some(receipt),
                );
            }
            let models = receipt.get("models").and_then(Value::as_array);
            let returned = models
                .filter(|models| models.len() == 1)
                .and_then(|models| models.first())
                .and_then(Value::as_str);
            if returned != Some(options.model.as_str()) {
                return fail(
                    &out,
                    options,
                    &plan,
                    "returned model differs from the planned exact ID",
                    Some(receipt),
                );
            }
            let Some(cost) = receipt.get("cost").filter(|cost| is_charge(cost)) else {
                return fail(
                    &out,
                    options,
                    &plan,
                    "reported charge is missing or malformed",
                    Some(receipt),
                );
            };
            let Some(cost_value) = cost.as_f64() else {
                return fail(
                    &out,
                    options,
                    &plan,
                    "reported charge is missing or malformed",
                    Some(receipt),
                );
            };
            if cost_value > options.max_usd {
                return fail(
                    &out,
                    options,
                    &plan,
                    "reported charge exceeds --max-usd",
                    Some(receipt),
                );
            }
            if result.incomplete.is_some() {
                let marker = result.incomplete.as_deref().unwrap_or("incomplete");
                return fail(
                    &out,
                    options,
                    &plan,
                    &format!("incomplete reply ({marker})"),
                    Some(receipt),
                );
            }
            let output_tokens = result.output_tokens.as_ref().and_then(Value::as_u64);
            if output_tokens.is_none_or(|tokens| tokens > u64::from(plan.max_tokens))
                || receipt.get("output_sha256").and_then(Value::as_str)
                    != Some(sha256_hex(result.text.as_bytes()).as_str())
            {
                return fail(
                    &out,
                    options,
                    &plan,
                    "output exceeds cap or differs from receipt",
                    Some(receipt),
                );
            }
            let Some(seconds) = result
                .seconds
                .filter(|value| value.is_finite() && *value >= 0.0)
            else {
                return fail(
                    &out,
                    options,
                    &plan,
                    "elapsed seconds are malformed",
                    Some(receipt),
                );
            };
            let check = check(&probe, &result.text);
            let mut row = Map::new();
            row.insert("status".to_owned(), Value::String("ok".to_owned()));
            row.insert("model".to_owned(), Value::String(options.model.clone()));
            row.insert(
                "returned".to_owned(),
                Value::String(returned.unwrap_or_default().to_owned()),
            );
            row.insert(
                "lesson_id".to_owned(),
                Value::String(plan.lesson_id.clone()),
            );
            row.insert("arm".to_owned(), Value::String("baseline".to_owned()));
            row.insert(
                "request_sha256".to_owned(),
                Value::String(plan.expected_request_sha256.clone()),
            );
            row.insert(
                "receipt_sha256".to_owned(),
                Value::String(receipt_hash(receipt)),
            );
            let finish = receipt
                .get("finish")
                .and_then(Value::as_array)
                .and_then(|finish| finish.first())
                .cloned()
                .unwrap_or(Value::Null);
            row.insert("finish".to_owned(), finish);
            row.insert(
                "max_tokens".to_owned(),
                Value::from(u64::from(plan.max_tokens)),
            );
            row.insert(
                "input_tokens".to_owned(),
                result.prompt_tokens.clone().unwrap_or(Value::Null),
            );
            row.insert(
                "output_tokens".to_owned(),
                result.output_tokens.clone().unwrap_or(Value::Null),
            );
            row.insert("cost".to_owned(), Value::from(cost_value));
            row.insert("seconds".to_owned(), Value::from(seconds));
            row.insert("output".to_owned(), Value::String(result.text.clone()));
            for (key, value) in check {
                row.insert(key, value);
            }
            let row = Value::Object(row);
            let text = serde_json::to_string(&row)
                .map_err(|error| SmokeError::Failure(format!("cannot encode result: {error}")))?;
            write_new(&out, &text)
                .map_err(|error| SmokeError::Failure(format!("cannot write result: {error}")))?;
            let mut brief = Map::new();
            for key in [
                "model",
                "returned",
                "finish",
                "input_tokens",
                "output_tokens",
                "cost",
                "probe_passed",
            ] {
                brief.insert(key.to_owned(), row.get(key).cloned().unwrap_or(Value::Null));
            }
            let stdout = serde_json::to_string(&Value::Object(brief))
                .map_err(|error| SmokeError::Failure(format!("cannot encode brief: {error}")))?;
            Ok(RunOutcome {
                code: 0,
                stdout,
                stderr: String::new(),
            })
        }
    }
}

/// Write one billing-only failure row and return exit code 3.
fn fail(
    out: &Path,
    options: &RunOptions,
    plan: &SmokePlan,
    reason: &str,
    receipt: Option<&Value>,
) -> std::result::Result<RunOutcome, SmokeError> {
    let billing = billing(receipt);
    let mut row = Map::new();
    row.insert("status".to_owned(), Value::String("failed".to_owned()));
    row.insert("reason".to_owned(), Value::String(reason.to_owned()));
    row.insert("model".to_owned(), Value::String(options.model.clone()));
    row.insert(
        "lesson_id".to_owned(),
        Value::String(plan.lesson_id.clone()),
    );
    row.insert("provider".to_owned(), Value::String(PROVIDER.to_owned()));
    row.insert(
        "max_tokens".to_owned(),
        Value::from(u64::from(plan.max_tokens)),
    );
    row.insert(
        "request_sha256".to_owned(),
        Value::String(plan.expected_request_sha256.clone()),
    );
    row.insert(
        "receipt_sha256".to_owned(),
        receipt.map_or(Value::Null, |receipt| Value::String(receipt_hash(receipt))),
    );
    for (key, value) in &billing {
        row.insert(key.clone(), value.clone());
    }
    let row = Value::Object(row);
    let text = serde_json::to_string(&row)
        .map_err(|error| SmokeError::Failure(format!("cannot encode failure: {error}")))?;
    write_new(out, &text)
        .map_err(|error| SmokeError::Failure(format!("cannot write failure: {error}")))?;
    let billing_text = serde_json::to_string(&Value::Object(billing))
        .map_err(|error| SmokeError::Failure(format!("cannot encode billing: {error}")))?;
    Ok(RunOutcome {
        code: 3,
        stdout: String::new(),
        stderr: format!("smoke failed, no retry: {reason}; billing kept: {billing_text}"),
    })
}

/// Offline replay of one smoke result, plan and receipt.
pub fn verify(out: &Path) -> std::result::Result<VerifyOutcome, SmokeError> {
    let (out_path, plan_path, receipts_path) = paths(out);
    let plan = read_record(&plan_path)?;
    let row = read_record(&out_path)?;
    if plan.get("mode").and_then(Value::as_str) != Some(MODES[0])
        || plan.get("provider").and_then(Value::as_str) != Some(PROVIDER)
        || !plan
            .get("model")
            .and_then(Value::as_str)
            .is_some_and(|model| LESSON_SMOKE_MODELS.contains(&model))
        || plan.get("lesson_id").and_then(Value::as_str) != Some(PROBE_ID)
        || !json_integer_matches(plan.get("max_requests"), 1)
        || !json_integer_matches(plan.get("retries"), 0)
        || !plan.get("fallback").is_some_and(Value::is_null)
        || plan.get("gate_eligible") != Some(&Value::Bool(false))
    {
        return Err(SmokeError::Usage(
            "plan is not a supported N=1 lesson smoke".to_owned(),
        ));
    }
    let model = plan
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(|| SmokeError::Usage("plan route is malformed".to_owned()))?;
    let max_tokens = plan
        .get("max_tokens")
        .and_then(json_integer)
        .and_then(|limit| u32::try_from(limit).ok())
        .filter(|limit| (1..=MAX_NUM_PREDICT).contains(limit))
        .ok_or_else(|| {
            SmokeError::Usage(format!(
                "num_predict must be an integer from 1 to {MAX_NUM_PREDICT}"
            ))
        })?;
    let max_usd = plan
        .get("max_usd")
        .and_then(Value::as_f64)
        .ok_or_else(|| {
            SmokeError::Usage(
                "plan charge cap is not a usable reservation: --max-usd must be a positive finite charge cap"
                    .to_owned(),
            )
        })?;
    let Some(worst_case) = plan.get("worst_case_usd").and_then(json_float) else {
        return Err(SmokeError::Usage(
            "plan charge cap is not a usable reservation: worst-case charge is not a finite reservation"
                .to_owned(),
        ));
    };
    if let Some(error) = cap_error(max_usd, worst_case) {
        return Err(SmokeError::Usage(format!(
            "plan charge cap is not a usable reservation: {error}"
        )));
    }
    let basis = plan.get("reserve_basis").map(|_| RESERVE_BASIS);
    let expected = expected_plan(model, max_tokens, max_usd, PROBE_ID, basis)?;
    if !same(&plan, &expected) {
        return Err(SmokeError::Usage(
            "plan does not match the pinned public probe, prices or request".to_owned(),
        ));
    }
    let expected_request_sha256 = plan
        .get("expected_request_sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| SmokeError::Usage("planned request digest is malformed".to_owned()))?;
    let records = read_records(&receipts_path)?;
    if records.len() > 1
        || records.iter().any(|record| {
            record.get("request_sha256").and_then(Value::as_str) != Some(expected_request_sha256)
        })
    {
        return Err(SmokeError::Usage(
            "expected at most one receipt bound to the planned request".to_owned(),
        ));
    }
    for (key, expected) in [
        ("model", Value::String(model.to_owned())),
        ("lesson_id", Value::String(PROBE_ID.to_owned())),
        (
            "request_sha256",
            Value::String(expected_request_sha256.to_owned()),
        ),
    ] {
        if row.get(key) != Some(&expected) {
            return Err(SmokeError::Usage(format!("result {key} differs from plan")));
        }
    }
    if row.get("status").and_then(Value::as_str) == Some("failed") {
        return verify_failed(&row, model, max_tokens, &records);
    }
    verify_ok(&row, &plan, model, max_tokens, &records)
}

/// Replay a billing-only failure row.
fn verify_failed(
    row: &Value,
    _model: &str,
    max_tokens: u32,
    records: &[Value],
) -> std::result::Result<VerifyOutcome, SmokeError> {
    if key_set(row) != FAILED_ROW_KEYS.iter().copied().collect::<BTreeSet<&str>>() {
        return Err(SmokeError::Usage(
            "failure row fields differ from the smoke failure shape".to_owned(),
        ));
    }
    if !row.get("reason").is_some_and(Value::is_string) {
        return Err(SmokeError::Usage(
            "failure row fields differ from the smoke failure shape".to_owned(),
        ));
    }
    let receipt = records.first();
    if let Some(receipt) = receipt
        && let Some(error) = receipt_shape_error(receipt, false)
    {
        return Err(SmokeError::Usage(format!("failure {error}")));
    }
    if row.get("provider").and_then(Value::as_str) != Some(PROVIDER)
        || !json_integer_matches(row.get("max_tokens"), i128::from(max_tokens))
    {
        return Err(SmokeError::Usage(
            "failure row route or limit differs from plan".to_owned(),
        ));
    }
    let expected_receipt =
        receipt.map_or(Value::Null, |receipt| Value::String(receipt_hash(receipt)));
    if row.get("receipt_sha256") != Some(&expected_receipt) {
        return Err(SmokeError::Usage(
            "failure row is not bound to this receipt".to_owned(),
        ));
    }
    if let Some(receipt) = receipt
        && !json_integer_matches(receipt.get("num_predict"), i128::from(max_tokens))
    {
        return Err(SmokeError::Usage(
            "failure receipt limit differs from plan".to_owned(),
        ));
    }
    let billing = billing(receipt);
    let recorded: Map<String, Value> = billing
        .keys()
        .map(|key| {
            (
                key.clone(),
                row.get(key.as_str()).cloned().unwrap_or(Value::Null),
            )
        })
        .collect();
    if !same(&Value::Object(recorded), &Value::Object(billing.clone())) {
        return Err(SmokeError::Usage(
            "failure row billing differs from receipt".to_owned(),
        ));
    }
    let mut value = Map::new();
    value.insert("status".to_owned(), Value::String("failed".to_owned()));
    value.insert("scorable".to_owned(), Value::Bool(false));
    value.insert(
        "reason".to_owned(),
        row.get("reason").cloned().unwrap_or(Value::Null),
    );
    value.insert(
        "receipt_sha256".to_owned(),
        row.get("receipt_sha256").cloned().unwrap_or(Value::Null),
    );
    value.insert(
        "stream_failed".to_owned(),
        Value::Bool(receipt.is_some_and(|receipt| {
            receipt
                .get("stream_failed")
                .is_some_and(|flag| flag == &Value::Bool(true))
        })),
    );
    value.insert(
        "reported_costs".to_owned(),
        receipt
            .and_then(|receipt| receipt.get("reported_costs").cloned())
            .unwrap_or(Value::Null),
    );
    for (key, item) in billing {
        value.insert(key, item);
    }
    Ok(VerifyOutcome {
        code: 4,
        value: Value::Object(value),
    })
}

/// Replay a completed smoke row.
fn verify_ok(
    row: &Value,
    plan: &Value,
    model: &str,
    max_tokens: u32,
    records: &[Value],
) -> std::result::Result<VerifyOutcome, SmokeError> {
    if row.get("status").and_then(Value::as_str) != Some("ok") || records.len() != 1 {
        return Err(SmokeError::Usage("missing or incomplete result".to_owned()));
    }
    if key_set(row) != OK_ROW_KEYS.iter().copied().collect::<BTreeSet<&str>>() {
        return Err(SmokeError::Usage(
            "result fields differ from the smoke result shape".to_owned(),
        ));
    }
    if row.get("arm").and_then(Value::as_str) != Some("baseline")
        || plan.get("arm").and_then(Value::as_str) != Some("baseline")
    {
        return Err(SmokeError::Usage(
            "result arm differs from the planned baseline".to_owned(),
        ));
    }
    let seconds_ok = row
        .get("seconds")
        .and_then(Value::as_f64)
        .is_some_and(|seconds| seconds.is_finite() && seconds >= 0.0);
    if !seconds_ok {
        return Err(SmokeError::Usage("result seconds are malformed".to_owned()));
    }
    let receipt = &records[0];
    if let Some(error) = receipt_shape_error(receipt, true) {
        return Err(SmokeError::Usage(error));
    }
    if !json_integer_matches(row.get("max_tokens"), i128::from(max_tokens)) {
        return Err(SmokeError::Usage(
            "result max_tokens differs from plan".to_owned(),
        ));
    }
    if row.get("returned").and_then(Value::as_str) != Some(model)
        || receipt.get("models") != Some(&Value::Array(vec![Value::String(model.to_owned())]))
    {
        return Err(SmokeError::Usage(
            "returned model differs from plan".to_owned(),
        ));
    }
    let usage_matches = same(
        &Value::Array(vec![
            row.get("input_tokens").cloned().unwrap_or(Value::Null),
            row.get("output_tokens").cloned().unwrap_or(Value::Null),
            row.get("cost").cloned().unwrap_or(Value::Null),
        ]),
        &Value::Array(vec![
            receipt.get("prompt").cloned().unwrap_or(Value::Null),
            receipt.get("output").cloned().unwrap_or(Value::Null),
            receipt.get("cost").cloned().unwrap_or(Value::Null),
        ]),
    );
    if !usage_matches {
        return Err(SmokeError::Usage(
            "result usage differs from receipt".to_owned(),
        ));
    }
    let meter_row = serde_json::json!({
        "model": model,
        "calls": 1,
        "actions": ["decision"],
        "num_predict": max_tokens,
        "prompt_tokens": row.get("input_tokens").cloned().unwrap_or(Value::Null),
        "output_tokens": row.get("output_tokens").cloned().unwrap_or(Value::Null),
        "prompt_tokens_reported_calls": 1,
        "receipt_sha256": [row.get("receipt_sha256").cloned().unwrap_or(Value::Null)],
    });
    let meter = verify_meter(&[meter_row], records)
        .map_err(|error| SmokeError::Usage(format!("meter replay failed: {error}")))?;
    let row_cost = row.get("cost").and_then(Value::as_f64);
    if row_cost != Some(meter.cost) {
        return Err(SmokeError::Usage(
            "result cost differs from receipt or exceeds the cap".to_owned(),
        ));
    }
    let max_usd = plan.get("max_usd").and_then(Value::as_f64);
    if !row_cost.is_some_and(|cost| max_usd.is_some_and(|cap| cost <= cap)) {
        return Err(SmokeError::Usage(
            "result cost differs from receipt or exceeds the cap".to_owned(),
        ));
    }
    if row.get("finish").and_then(Value::as_str) != Some("stop")
        || row
            .get("output")
            .and_then(Value::as_str)
            .is_none_or(|text| text.trim().is_empty())
    {
        return Err(SmokeError::Usage("missing or incomplete result".to_owned()));
    }
    let output = row
        .get("output")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let output_tokens = row.get("output_tokens").and_then(Value::as_u64);
    if output_tokens.is_none_or(|tokens| tokens > u64::from(max_tokens))
        || receipt.get("output_sha256").and_then(Value::as_str)
            != Some(sha256_hex(output.as_bytes()).as_str())
    {
        return Err(SmokeError::Usage(
            "output exceeds cap or differs from receipt".to_owned(),
        ));
    }
    let probe = probe_for(PROBE_ID)
        .ok_or_else(|| SmokeError::Usage("pinned probe is unavailable".to_owned()))?;
    let check = check(&probe, output);
    let recorded: Map<String, Value> = check
        .keys()
        .map(|key| {
            (
                key.clone(),
                row.get(key.as_str()).cloned().unwrap_or(Value::Null),
            )
        })
        .collect();
    if !same(&Value::Object(recorded), &Value::Object(check.clone())) {
        return Err(SmokeError::Usage(
            "probe verdict differs from recorded output".to_owned(),
        ));
    }
    let mut value = match serde_json::to_value(&meter) {
        Ok(Value::Object(map)) => map,
        Ok(_) | Err(_) => Map::new(),
    };
    value.insert("status".to_owned(), Value::String("ok".to_owned()));
    value.insert("scorable".to_owned(), Value::Bool(false));
    value.insert("gate_eligible".to_owned(), Value::Bool(false));
    for (key, item) in check {
        value.insert(key, item);
    }
    Ok(VerifyOutcome {
        code: 0,
        value: Value::Object(value),
    })
}

/// Grade one reply against the pinned probe without failing the run.
fn check(probe: &LessonProbe, text: &str) -> Map<String, Value> {
    let mut result = Map::new();
    match probe.check(text) {
        Ok((passed, detail)) => {
            result.insert("probe_passed".to_owned(), Value::Bool(passed));
            result.insert("probe_detail".to_owned(), Value::String(detail));
        }
        Err(error) => {
            result.insert("probe_passed".to_owned(), Value::Null);
            let detail = match error {
                ProbeCheckError::Oversized => "Oversized",
                ProbeCheckError::UnparseableChoice => "UnparseableChoice",
            };
            result.insert("probe_detail".to_owned(), Value::String(detail.to_owned()));
        }
    }
    result
}

/// Build the billing fields recorded for one optional receipt.
fn billing(receipt: Option<&Value>) -> Map<String, Value> {
    let mut billing = Map::new();
    billing.insert(
        "receipts".to_owned(),
        Value::from(u64::from(receipt.is_some())),
    );
    let cost = receipt.and_then(|receipt| receipt.get("cost"));
    let priced = cost.is_some_and(is_charge);
    billing.insert(
        "cost".to_owned(),
        if priced {
            cost.cloned().unwrap_or(Value::Null)
        } else {
            Value::Null
        },
    );
    billing.insert("priced".to_owned(), Value::Bool(priced));
    billing.insert(
        "input_tokens".to_owned(),
        receipt
            .and_then(|receipt| receipt.get("prompt"))
            .cloned()
            .unwrap_or(Value::Null),
    );
    billing.insert(
        "output_tokens".to_owned(),
        receipt
            .and_then(|receipt| receipt.get("output"))
            .cloned()
            .unwrap_or(Value::Null),
    );
    let returned = receipt
        .and_then(|receipt| receipt.get("models"))
        .and_then(Value::as_array)
        .and_then(|models| models.first())
        .cloned()
        .unwrap_or(Value::Null);
    billing.insert("returned".to_owned(), returned);
    billing
}

/// Return None when a receipt has exactly a shape the client writes.
fn receipt_shape_error(receipt: &Value, ok: bool) -> Option<String> {
    let Some(receipt) = receipt.as_object() else {
        return Some("receipt is not an object".to_owned());
    };
    let keys: BTreeSet<&str> = receipt.keys().map(String::as_str).collect();
    let required: BTreeSet<&str> = RECEIPT_KEYS.iter().copied().collect();
    let mut allowed = required.clone();
    allowed.insert("output_sha256");
    if !ok {
        allowed.insert("reported_costs");
        allowed.insert("stream_failed");
    }
    if !required.is_subset(&keys)
        || !keys.is_subset(&allowed)
        || (ok && !keys.contains("output_sha256"))
    {
        return Some("receipt fields differ from the smoke receipt shape".to_owned());
    }
    let failed = receipt
        .get("stream_failed")
        .is_some_and(|flag| flag == &Value::Bool(true));
    if receipt.contains_key("stream_failed")
        && receipt.get("stream_failed") != Some(&Value::Bool(true))
    {
        return Some("receipt stream flag is malformed".to_owned());
    }
    if let Some(digest) = receipt.get("output_sha256") {
        let valid = !failed
            && digest.as_str().is_some_and(|digest| {
                digest.len() == 64
                    && digest
                        .bytes()
                        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
            });
        if !valid {
            return Some("receipt output digest is malformed or on a failed stream".to_owned());
        }
    }
    if let Some(costs) = receipt.get("reported_costs") {
        let items = costs.as_array();
        let valid = failed
            && receipt.get("cost").is_some_and(Value::is_null)
            && items.is_some_and(|items| {
                items.len() >= 2
                    && items.iter().all(|cost| cost.is_null() || is_charge(cost))
                    && distinct_costs(items)
            });
        if !valid {
            return Some("receipt conflicting charges are malformed".to_owned());
        }
    }
    if let Some(cost) = receipt.get("cost")
        && !cost.is_null()
        && !is_charge(cost)
    {
        return Some("receipt cost is malformed".to_owned());
    }
    for key in ["prompt", "output"] {
        if let Some(value) = receipt.get(key)
            && !value.is_null()
            && !is_count(value)
        {
            return Some("receipt token counts are malformed".to_owned());
        }
    }
    let models = receipt.get("models").and_then(Value::as_array);
    let models_ok = models.is_some_and(|models| {
        models.iter().all(is_model_id)
            && models
                .iter()
                .filter_map(Value::as_str)
                .collect::<Vec<&str>>()
                == sorted_unique(models)
    });
    if !models_ok {
        return Some("receipt models are malformed".to_owned());
    }
    let finish = receipt.get("finish").and_then(Value::as_array);
    let finish_ok = finish.is_some_and(|finish| {
        finish.len() <= 1
            && (failed || !finish.is_empty())
            && finish.iter().all(|reason| {
                reason
                    .as_str()
                    .is_some_and(|reason| SMOKE_FINISHES.contains(&reason))
            })
    });
    if !finish_ok {
        return Some("receipt finish is outside the supported grammar".to_owned());
    }
    let cache = receipt.get("cache").and_then(Value::as_object);
    let cache_ok = cache.is_some_and(|cache| {
        cache
            .keys()
            .all(|key| SMOKE_CACHE_KEYS.contains(&key.as_str()))
            && cache.values().all(is_count)
    });
    if !cache_ok {
        return Some("receipt cache is malformed".to_owned());
    }
    if receipt.get("provider").and_then(Value::as_str) != Some(PROVIDER)
        || !receipt.get("num_predict").is_some_and(is_json_integer)
    {
        return Some("receipt route or limit is malformed".to_owned());
    }
    None
}

/// Report whether a reported-cost list has no repeated entries.
fn distinct_costs(items: &[Value]) -> bool {
    for (index, item) in items.iter().enumerate() {
        if items[..index].iter().any(|seen| cost_equal(seen, item)) {
            return false;
        }
    }
    true
}

/// Compare two reported costs with numeric equality.
fn cost_equal(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Null, Value::Null) => true,
        (Value::Number(_), Value::Number(_)) => left.as_f64() == right.as_f64(),
        _ => false,
    }
}

/// Return the sorted distinct string values of a model list.
fn sorted_unique(models: &[Value]) -> Vec<&str> {
    let mut names: Vec<&str> = models.iter().filter_map(Value::as_str).collect();
    names.sort_unstable();
    names.dedup();
    names
}

/// Read one bounded record file.
fn read_record(path: &Path) -> std::result::Result<Value, SmokeError> {
    let text = read_text(path)?;
    parse_record(text.trim()).map_err(|error| SmokeError::Usage(format!("smoke record: {error}")))
}

/// Read all bounded record lines from a file.
fn read_records(path: &Path) -> std::result::Result<Vec<Value>, SmokeError> {
    let text = read_text(path)?;
    let mut records = Vec::new();
    for line in text.lines() {
        let line = line.strip_suffix('\r').unwrap_or(line);
        records.push(
            parse_record(line)
                .map_err(|error| SmokeError::Usage(format!("smoke record: {error}")))?,
        );
    }
    Ok(records)
}

/// Return the only receipt line, or None when the file is empty or duplicated.
fn only_receipt(path: &Path) -> Option<Value> {
    let records = read_records(path).ok()?;
    if records.len() == 1 {
        records.first().cloned()
    } else {
        None
    }
}

/// Read a bounded regular file as UTF-8.
///
/// The shared reader refuses symbolic links in every component, non-regular
/// files, and FIFOs, so a path swapped for a link or a pipe between a check
/// and the open is refused instead of being followed or blocked on.
fn read_text(path: &Path) -> std::result::Result<String, SmokeError> {
    let limit = usize::try_from(MAX_FILE_BYTES).unwrap_or(usize::MAX);
    let bytes =
        hermes_evolve_core::fs::read_regular_file_bounded(path, limit).map_err(|error| {
            if error.kind() == std::io::ErrorKind::InvalidData {
                SmokeError::Usage(format!("{} exceeds {MAX_FILE_BYTES} bytes", path.display()))
            } else {
                SmokeError::Usage(format!("cannot read {}: {error}", path.display()))
            }
        })?;
    String::from_utf8(bytes)
        .map_err(|error| SmokeError::Usage(format!("{} is not UTF-8: {error}", path.display())))
}

/// Create one new file and write text without overwriting.
fn write_new(path: &Path, text: &str) -> std::io::Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(text.as_bytes())?;
    file.flush()
}

/// Return the key set of a JSON object.
fn key_set(value: &Value) -> BTreeSet<&str> {
    value
        .as_object()
        .map_or_default(|object| object.keys().map(String::as_str).collect())
}

/// Return a JSON integer when the value is an integer number.
fn json_integer(value: &Value) -> Option<i128> {
    let number = value.as_number()?;
    if number.is_f64() {
        return None;
    }
    if let Some(value) = number.as_u64() {
        Some(i128::from(value))
    } else {
        number.as_i64().map(i128::from)
    }
}

/// Report whether a value is any JSON integer, including a negative one.
fn is_json_integer(value: &Value) -> bool {
    json_integer(value).is_some()
}

/// Return a JSON float when the value uses a floating representation.
fn json_float(value: &Value) -> Option<f64> {
    value
        .as_number()
        .filter(|number| number.is_f64())
        .and_then(serde_json::Number::as_f64)
}

/// Report whether a value is the given JSON integer.
fn json_integer_matches(value: Option<&Value>, expected: i128) -> bool {
    value.and_then(json_integer) == Some(expected)
}

/// Compare saved JSON values, keeping `1`, `1.0` and `true` distinct.
fn same(left: &Value, right: &Value) -> bool {
    match (
        serde_json::to_string(&sorted(left)),
        serde_json::to_string(&sorted(right)),
    ) {
        (Ok(left), Ok(right)) => left == right,
        _ => false,
    }
}

/// Return a copy with object keys inserted in sorted order.
fn sorted(value: &Value) -> Value {
    match value {
        Value::Object(object) => {
            let mut entries: Vec<(&String, &Value)> = object.iter().collect();
            entries.sort_unstable_by(|left, right| left.0.cmp(right.0));
            let mut sorted_object = Map::new();
            for (key, item) in entries {
                sorted_object.insert(key.clone(), sorted(item));
            }
            Value::Object(sorted_object)
        }
        Value::Array(items) => Value::Array(items.iter().map(sorted).collect()),
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        clippy::items_after_statements,
        clippy::similar_names,
        clippy::too_many_lines,
        clippy::type_complexity
    )]

    use std::cell::Cell;
    use std::fs;
    use std::path::Path;

    use hermes_evolve_lm::nous::{receipt_hash, request_body};

    use super::*;

    const ROUTE: &str = "qwen/qwen4-35b-a3b";
    const ANSWER: &str = "Exit status 1 means the tests failed.\nANSWER: do-not-commit";

    struct FixtureDispatch {
        out: PathBuf,
        model: String,
        max_tokens: u32,
        scenario: &'static str,
        calls: Cell<usize>,
        plan_before_dispatch: Cell<bool>,
    }

    impl FixtureDispatch {
        fn new(out: &Path, scenario: &'static str) -> Self {
            Self {
                out: out.to_path_buf(),
                model: ROUTE.to_owned(),
                max_tokens: 512,
                scenario,
                calls: Cell::new(0),
                plan_before_dispatch: Cell::new(false),
            }
        }

        fn receipt(&self, messages: &[ChatMessage], finish: &str, text: &str) -> Value {
            let body = request_body(&self.model, self.max_tokens, messages);
            let mut receipt = Map::new();
            receipt.insert("provider".to_owned(), Value::String(PROVIDER.to_owned()));
            receipt.insert(
                "models".to_owned(),
                Value::Array(vec![Value::String(self.model.clone())]),
            );
            receipt.insert("prompt".to_owned(), Value::from(120_u64));
            receipt.insert("output".to_owned(), Value::from(14_u64));
            receipt.insert("cost".to_owned(), Value::from(0.0004));
            receipt.insert("cache".to_owned(), Value::Object(Map::new()));
            receipt.insert(
                "finish".to_owned(),
                Value::Array(vec![Value::String(finish.to_owned())]),
            );
            receipt.insert(
                "num_predict".to_owned(),
                Value::from(u64::from(self.max_tokens)),
            );
            receipt.insert(
                "request_sha256".to_owned(),
                Value::String(sha256_hex(body.as_bytes())),
            );
            if self.scenario == "ok" {
                receipt.insert(
                    "output_sha256".to_owned(),
                    Value::String(sha256_hex(text.as_bytes())),
                );
            }
            if matches!(self.scenario, "violation" | "length") {
                receipt.insert("stream_failed".to_owned(), Value::Bool(true));
            }
            Value::Object(receipt)
        }
    }

    impl SmokeDispatch for FixtureDispatch {
        fn request_sha256(&self, messages: &[ChatMessage]) -> Option<String> {
            let body = request_body(&self.model, self.max_tokens, messages);
            Some(sha256_hex(body.as_bytes()))
        }

        fn dispatch(&self, messages: &[ChatMessage]) -> std::result::Result<SmokeReply, String> {
            self.calls.set(self.calls.get().saturating_add(1));
            let (_, plan_path, receipts_path) = paths(&self.out);
            self.plan_before_dispatch.set(plan_path.exists());
            let (finish, text) = match self.scenario {
                "length" => ("length", ""),
                _ => ("stop", ANSWER),
            };
            if self.scenario != "missing-usage" {
                let receipt = self.receipt(messages, finish, text);
                let line = serde_json::to_string(&receipt).unwrap_or_default();
                let _ = fs::write(&receipts_path, format!("{line}\n"));
            }
            match self.scenario {
                "ok" => Ok(SmokeReply {
                    text: text.to_owned(),
                    incomplete: None,
                    receipt_sha256: Some(receipt_hash(&self.receipt(messages, finish, text))),
                    prompt_tokens: Some(Value::from(120_u64)),
                    output_tokens: Some(Value::from(14_u64)),
                    seconds: Some(0.25),
                }),
                "length" => Ok(SmokeReply {
                    text: String::new(),
                    incomplete: Some("length".to_owned()),
                    receipt_sha256: Some(receipt_hash(&self.receipt(messages, finish, text))),
                    prompt_tokens: Some(Value::from(120_u64)),
                    output_tokens: Some(Value::from(14_u64)),
                    seconds: Some(0.25),
                }),
                "violation" => {
                    Err("Nous stream sent a choice after its finish; check billing".to_owned())
                }
                _ => Err("missing Nous usage; check billing before retrying".to_owned()),
            }
        }
    }

    fn options(out: &Path) -> RunOptions {
        RunOptions {
            mode: "smoke".to_owned(),
            provider: PROVIDER.to_owned(),
            model: ROUTE.to_owned(),
            max_tokens: 512,
            max_requests: 1,
            max_usd: 0.25,
            lesson_id: PROBE_ID.to_owned(),
            out: out.to_path_buf(),
        }
    }

    fn verify_code(out: &Path) -> i32 {
        match verify(out) {
            Ok(outcome) => outcome.code,
            Err(_) => 2,
        }
    }

    fn read_json(path: &Path) -> Option<Value> {
        let text = fs::read_to_string(path).ok()?;
        serde_json::from_str(&text).ok()
    }

    fn write_json(path: &Path, value: &Value) -> bool {
        match serde_json::to_string(value) {
            Ok(text) => fs::write(path, text).is_ok(),
            Err(_) => false,
        }
    }

    #[test]
    fn priced_plan_covers_the_worst_case_and_the_public_fixture() {
        assert_eq!(PRICES.len(), 4);
        for (name, _, _) in PRICES {
            assert!(LESSON_SMOKE_MODELS.contains(&name));
        }
        let worst = worst_case_usd(ROUTE, "{\"model\": \"x\"}", 4096);
        assert!(worst.is_some_and(|value| value > 4096.0 * 0.15 / 1e6));
        assert!(cap_error(0.0, 0.0).is_some());
        assert!(cap_error(f64::NAN, 0.0).is_some());
        assert!(cap_error(1.0, -1.0).is_some());
        assert!(cap_error(1.0, 2.0).is_some());
        assert!(cap_error(1.0, 0.5).is_none());
        let probe = probe();
        assert_eq!(probe.lesson_id, PROBE_ID);
        assert!(probe.lesion(PUBLIC_SKILL).is_some());
    }

    #[test]
    fn charge_cap_covers_the_worst_case_for_every_approved_identifier() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let out = temp.path().join("smoke.json");
        let mut candidate = options(&out);
        candidate.model = "openai/gpt-6.3-astra".to_owned();
        candidate.max_tokens = 4096;
        let Ok(plan) = plan_smoke(&candidate) else {
            return;
        };
        assert!(plan.worst_case_usd > 4096.0 * 32.0 / 1e6);
        candidate.max_usd = plan.worst_case_usd * 0.999;
        assert!(matches!(plan_smoke(&candidate), Err(SmokeError::Usage(_))));
        candidate.max_usd = plan.worst_case_usd * 1.001;
        assert!(plan_smoke(&candidate).is_ok());
        for model in LESSON_SMOKE_MODELS {
            candidate.model = model.to_owned();
            candidate.max_tokens = 512;
            candidate.max_usd = 0.25;
            assert!(plan_smoke(&candidate).is_ok(), "{model}");
        }
    }

    #[test]
    fn flag_validation_refuses_before_files_or_dispatch() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let out = temp.path().join("smoke.json");
        let dispatch = FixtureDispatch::new(&out, "ok");
        let changes: Vec<(&str, Box<dyn Fn(&mut RunOptions)>)> = vec![
            ("mode", Box::new(|options| options.mode = "grid".to_owned())),
            (
                "provider",
                Box::new(|options| options.provider = "other".to_owned()),
            ),
            (
                "model",
                Box::new(|options| options.model = "qwen4:35b".to_owned()),
            ),
            (
                "model-suffix",
                Box::new(|options| options.model = "qwen/qwen4-35b-a3b-20261203".to_owned()),
            ),
            ("tokens-zero", Box::new(|options| options.max_tokens = 0)),
            ("tokens-high", Box::new(|options| options.max_tokens = 5000)),
            (
                "requests-zero",
                Box::new(|options| options.max_requests = 0),
            ),
            ("requests-two", Box::new(|options| options.max_requests = 2)),
            ("usd-zero", Box::new(|options| options.max_usd = 0.0)),
            ("usd-nan", Box::new(|options| options.max_usd = f64::NAN)),
            (
                "usd-inf",
                Box::new(|options| options.max_usd = f64::INFINITY),
            ),
            ("usd-negative", Box::new(|options| options.max_usd = -1.0)),
            (
                "lesson",
                Box::new(|options| options.lesson_id = "force-push".to_owned()),
            ),
        ];
        for (name, change) in changes {
            let mut candidate = options(&out);
            change(&mut candidate);
            assert!(
                matches!(plan_smoke(&candidate), Err(SmokeError::Usage(_))),
                "{name}"
            );
            assert_eq!(dispatch.calls.get(), 0, "{name}");
            assert!(!out.exists(), "{name}");
            assert!(!out.with_extension("plan.json").exists(), "{name}");
        }
        let mut candidate = options(&out);
        candidate.max_usd = 0.00002;
        assert!(matches!(plan_smoke(&candidate), Err(SmokeError::Usage(_))));
    }

    #[test]
    fn successful_run_writes_plan_before_dispatch_and_verifies() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let out = temp.path().join("smoke.json");
        let Ok(plan) = plan_smoke(&options(&out)) else {
            return;
        };
        let dispatch = FixtureDispatch::new(&out, "ok");
        let Ok(outcome) = run(&options(&out), &dispatch) else {
            return;
        };
        assert_eq!(outcome.code, 0);
        assert!(dispatch.plan_before_dispatch.get());
        assert_eq!(dispatch.calls.get(), 1);
        let row = read_json(&out).unwrap_or(Value::Null);
        assert_eq!(row.get("status").and_then(Value::as_str), Some("ok"));
        assert_eq!(row.get("returned").and_then(Value::as_str), Some(ROUTE));
        assert_eq!(row.get("probe_passed").and_then(Value::as_bool), Some(true));
        assert_eq!(row.get("cost").and_then(Value::as_f64), Some(0.0004));
        let receipt = read_json(&out.with_extension("receipts.jsonl")).unwrap_or(Value::Null);
        assert_eq!(receipt.get("models"), Some(&serde_json::json!([ROUTE])));
        assert_eq!(receipt.get("cost").and_then(Value::as_f64), Some(0.0004));
        assert_eq!(
            receipt.get("num_predict").and_then(Value::as_u64),
            Some(512)
        );
        let saved_plan = read_json(&out.with_extension("plan.json")).unwrap_or(Value::Null);
        assert_eq!(
            saved_plan.get("expected_request_sha256"),
            plan.value.get("expected_request_sha256")
        );
        assert_eq!(
            saved_plan.get("max_requests").and_then(Value::as_u64),
            Some(1)
        );
        assert_eq!(
            saved_plan.get("gate_eligible").and_then(Value::as_bool),
            Some(false)
        );
        assert_eq!(verify_code(&out), 0);
    }

    #[test]
    fn failures_are_billing_only_and_never_retried() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        for scenario in ["violation", "length", "missing-usage"] {
            let out = temp.path().join(format!("{scenario}.json"));
            let dispatch = FixtureDispatch::new(&out, scenario);
            let Ok(outcome) = run(&options(&out), &dispatch) else {
                return;
            };
            assert_eq!(outcome.code, 3, "{scenario}");
            assert_eq!(dispatch.calls.get(), 1, "{scenario}");
            let row = read_json(&out).unwrap_or(Value::Null);
            assert_eq!(
                row.get("status").and_then(Value::as_str),
                Some("failed"),
                "{scenario}"
            );
            let receipt = read_json(&out.with_extension("receipts.jsonl"));
            let priced = scenario != "missing-usage";
            assert_eq!(
                row.get("priced").and_then(Value::as_bool),
                Some(priced),
                "{scenario}"
            );
            assert_eq!(verify_code(&out), 4, "{scenario}");
            if let Some(receipt) = receipt {
                assert!(!receipt.to_string().contains("do-not-commit"), "{scenario}");
                assert_eq!(
                    row.get("cost").and_then(Value::as_f64),
                    receipt.get("cost").and_then(Value::as_f64),
                    "{scenario}"
                );
            } else {
                assert!(row.get("cost").is_some_and(Value::is_null), "{scenario}");
            }
        }
    }

    struct MismatchDispatch;

    impl SmokeDispatch for MismatchDispatch {
        fn request_sha256(&self, _messages: &[ChatMessage]) -> Option<String> {
            Some("0".repeat(64))
        }

        fn dispatch(&self, _messages: &[ChatMessage]) -> std::result::Result<SmokeReply, String> {
            Err("unexpected dispatch".to_owned())
        }
    }

    #[test]
    fn mismatched_client_body_is_refused_before_files() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let out = temp.path().join("smoke.json");
        assert!(matches!(
            run(&options(&out), &MismatchDispatch),
            Err(SmokeError::Usage(_))
        ));
        assert!(!out.exists());
        assert!(!out.with_extension("plan.json").exists());
        assert!(!out.with_extension("receipts.jsonl").exists());
    }

    #[test]
    fn existing_outputs_are_never_overwritten() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let out = temp.path().join("smoke.json");
        let first = FixtureDispatch::new(&out, "ok");
        let Ok(outcome) = run(&options(&out), &first) else {
            return;
        };
        assert_eq!(outcome.code, 0);
        let second = FixtureDispatch::new(&out, "ok");
        assert!(matches!(
            plan_smoke(&options(&out)),
            Err(SmokeError::Usage(_))
        ));
        assert!(matches!(
            run(&options(&out), &second),
            Err(SmokeError::Usage(_))
        ));
        assert_eq!(second.calls.get(), 0);
        assert_eq!(first.calls.get(), 1);
    }

    #[test]
    fn verify_rejects_tampered_plans_and_rows() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let out = temp.path().join("smoke.json");
        let dispatch = FixtureDispatch::new(&out, "ok");
        let Ok(outcome) = run(&options(&out), &dispatch) else {
            return;
        };
        assert_eq!(outcome.code, 0);
        let plan_path = out.with_extension("plan.json");
        let original_plan = read_json(&plan_path).unwrap_or(Value::Null);
        let plan_tampers = [
            ("model", serde_json::json!("openai/gpt-6.3-astra")),
            ("max_requests", serde_json::json!(2)),
            ("retries", serde_json::json!(1)),
            ("mode", serde_json::json!("grid")),
            ("gate_eligible", serde_json::json!(true)),
            ("worst_case_usd", serde_json::json!(0.0)),
            ("fallback", serde_json::json!("other")),
            ("max_usd", serde_json::json!(0.00002)),
            ("max_usd", serde_json::json!(true)),
            ("max_usd", serde_json::json!(0)),
            ("max_usd", serde_json::json!("0.25")),
            ("samples", serde_json::json!(1.0)),
        ];
        for (key, value) in plan_tampers {
            let mut plan = original_plan.clone();
            if let Some(object) = plan.as_object_mut() {
                object.insert(key.to_owned(), value);
            }
            assert!(write_json(&plan_path, &plan), "{key}");
            assert_eq!(verify_code(&out), 2, "{key}");
        }
        assert!(write_json(&plan_path, &original_plan));

        let original_row = read_json(&out).unwrap_or(Value::Null);
        let row_tampers = [
            ("returned", serde_json::json!("anthropic/claude-opus-5.5")),
            ("cost", serde_json::json!(0.0)),
            ("probe_passed", serde_json::json!(false)),
            ("output", serde_json::json!("ANSWER: commit")),
            ("max_tokens", serde_json::json!(1)),
            ("max_tokens", serde_json::json!(512.0)),
            ("max_tokens", serde_json::Value::Null),
            ("probe_passed", serde_json::json!(1)),
            ("input_tokens", serde_json::json!(120.0)),
            ("seconds", serde_json::json!(-1.0)),
            ("seconds", serde_json::json!(true)),
        ];
        for (key, value) in row_tampers {
            let mut row = original_row.clone();
            if let Some(object) = row.as_object_mut() {
                object.insert(key.to_owned(), value);
            }
            assert!(write_json(&out, &row), "{key}");
            assert_eq!(verify_code(&out), 2, "{key}");
        }
        assert!(write_json(&out, &original_row));
        assert_eq!(verify_code(&out), 0);
    }

    #[test]
    fn verify_rejects_receipts_outside_the_written_shapes() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let out = temp.path().join("smoke.json");
        let dispatch = FixtureDispatch::new(&out, "ok");
        let Ok(outcome) = run(&options(&out), &dispatch) else {
            return;
        };
        assert_eq!(outcome.code, 0);
        let receipts_path = out.with_extension("receipts.jsonl");
        let original_receipt = read_json(&receipts_path).unwrap_or(Value::Null);
        let original_row = read_json(&out).unwrap_or(Value::Null);
        let tampers = [
            ("stream_failed", serde_json::json!(true)),
            ("reported_costs", serde_json::json!([0.1, 0.2])),
            ("extra", serde_json::json!(1)),
            ("models", serde_json::json!("m")),
            ("cache", serde_json::json!([])),
            ("finish", serde_json::json!("stop")),
            ("cache", serde_json::json!({"audio_tokens": 1})),
            ("cache", serde_json::json!({"cached_tokens": 1.0})),
            ("models", serde_json::json!(["ANSWER: do-not-commit"])),
            ("finish", serde_json::json!(["bogus"])),
        ];
        for (key, value) in tampers {
            let mut receipt = original_receipt.clone();
            if let Some(object) = receipt.as_object_mut() {
                object.insert(key.to_owned(), value);
            }
            let digest = receipt_hash(&receipt);
            let mut row = original_row.clone();
            if let Some(object) = row.as_object_mut() {
                object.insert("receipt_sha256".to_owned(), Value::String(digest));
            }
            assert!(write_json(&receipts_path, &receipt), "{key}");
            assert!(write_json(&out, &row), "{key}");
            assert_eq!(verify_code(&out), 2, "{key}");
        }
        assert!(write_json(&receipts_path, &original_receipt));
        assert!(write_json(&out, &original_row));
        assert_eq!(verify_code(&out), 0);
    }

    #[test]
    fn verify_binds_a_failed_receipt_by_digest_route_limit_and_flag() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let out = temp.path().join("smoke.json");
        let dispatch = FixtureDispatch::new(&out, "violation");
        let Ok(outcome) = run(&options(&out), &dispatch) else {
            return;
        };
        assert_eq!(outcome.code, 3);
        assert_eq!(verify_code(&out), 4);
        let receipts_path = out.with_extension("receipts.jsonl");
        let original_receipt = read_json(&receipts_path).unwrap_or(Value::Null);
        let original_row = read_json(&out).unwrap_or(Value::Null);
        let tampers = [
            ("provider", serde_json::json!("other")),
            ("num_predict", serde_json::json!(1)),
            ("stream_failed", serde_json::json!(false)),
            ("models", serde_json::json!(["anthropic/claude-opus-5.5"])),
        ];
        for (key, value) in tampers {
            let mut receipt = original_receipt.clone();
            if let Some(object) = receipt.as_object_mut() {
                object.insert(key.to_owned(), value);
            }
            let digest = receipt_hash(&receipt);
            let mut row = original_row.clone();
            if let Some(object) = row.as_object_mut() {
                object.insert("receipt_sha256".to_owned(), Value::String(digest));
            }
            assert!(write_json(&receipts_path, &receipt), "{key}");
            assert!(write_json(&out, &row), "{key}");
            assert_eq!(verify_code(&out), 2, "{key}");
        }
        assert!(write_json(&receipts_path, &original_receipt));
        assert!(write_json(&out, &original_row));
        assert_eq!(verify_code(&out), 4);
    }

    #[test]
    fn verify_requires_one_receipt_and_a_finish_on_a_completed_stream() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let out = temp.path().join("smoke.json");
        let dispatch = FixtureDispatch::new(&out, "ok");
        let Ok(outcome) = run(&options(&out), &dispatch) else {
            return;
        };
        assert_eq!(outcome.code, 0);
        let receipts_path = out.with_extension("receipts.jsonl");
        let original = fs::read_to_string(&receipts_path).unwrap_or_default();
        let _ = fs::write(&receipts_path, format!("{original}{original}"));
        assert_eq!(verify_code(&out), 2);
        let _ = fs::write(&receipts_path, &original);

        let receipt = read_json(&receipts_path).unwrap_or(Value::Null);
        let row = read_json(&out).unwrap_or(Value::Null);
        let mut edited = receipt;
        if let Some(object) = edited.as_object_mut() {
            object.insert("finish".to_owned(), serde_json::json!([]));
        }
        let digest = receipt_hash(&edited);
        let mut edited_row = row;
        if let Some(object) = edited_row.as_object_mut() {
            object.insert("receipt_sha256".to_owned(), Value::String(digest));
        }
        assert!(write_json(&receipts_path, &edited));
        assert!(write_json(&out, &edited_row));
        assert_eq!(verify_code(&out), 2);
    }

    #[test]
    fn reserve_covers_an_all_cache_write_prompt() {
        for (model, price_in, price_out) in [
            ("openai/gpt-6.3-astra", 8.00, 32.00),
            ("anthropic/claude-opus-5.5", 5.00, 20.00),
        ] {
            let Ok(temp) = tempfile::tempdir() else {
                return;
            };
            let out = temp.path().join("smoke.json");
            let body = request_body(model, 64, &messages(&probe()));
            let prompt =
                u32::try_from(body.len().saturating_add(TEMPLATE_TOKENS)).map_or(0.0, f64::from);
            let charge = (prompt * price_in + 64.0 * price_out) / 1e6;
            assert_eq!(worst_case_usd(model, &body, 64), Some(charge));
            let old = worst_case_usd_with_basis(model, &body, 64, None).unwrap_or_default();
            let mut candidate = options(&out);
            candidate.model = model.to_owned();
            candidate.max_tokens = 64;
            candidate.max_usd = old;
            let dispatch = FixtureDispatch::new(&out, "ok");
            assert!(matches!(
                run(&candidate, &dispatch),
                Err(SmokeError::Usage(_))
            ));
            assert!(old < charge);
            assert_eq!(dispatch.calls.get(), 0);
            assert!(
                fs::read_dir(temp.path()).is_ok_and(|mut entries| entries.next().is_none()),
                "a refused reservation created files for {model}"
            );
        }
    }

    #[test]
    fn plans_saved_before_cache_write_pricing_still_verify() {
        let Ok(temp) = tempfile::tempdir() else {
            return;
        };
        let out = temp.path().join("smoke.json");
        let model = "anthropic/claude-opus-5.5";
        let mut candidate = options(&out);
        candidate.model = model.to_owned();
        let mut dispatch = FixtureDispatch::new(&out, "ok");
        dispatch.model = model.to_owned();
        let Ok(outcome) = run(&candidate, &dispatch) else {
            return;
        };
        assert_eq!(outcome.code, 0);
        let plan_path = out.with_extension("plan.json");
        let plan = read_json(&plan_path).unwrap_or(Value::Null);
        assert_eq!(
            plan.get("reserve_basis").and_then(Value::as_str),
            Some(RESERVE_BASIS)
        );
        let mut legacy = plan.clone();
        if let Some(object) = legacy.as_object_mut() {
            object.remove("reserve_basis");
        }
        let with_field = |source: &Value, key: &str, value: Value| {
            let mut changed = source.clone();
            if let Some(object) = changed.as_object_mut() {
                object.insert(key.to_owned(), value);
            }
            changed
        };
        let literal = 0.014_912;
        let changes = [
            ("legacy current reserve", legacy.clone(), 2),
            (
                "legacy literal reserve",
                with_field(&legacy, "worst_case_usd", serde_json::json!(literal)),
                0,
            ),
            (
                "current legacy reserve",
                with_field(&plan, "worst_case_usd", serde_json::json!(literal)),
                2,
            ),
            (
                "null basis",
                with_field(&plan, "reserve_basis", Value::Null),
                2,
            ),
            (
                "unknown basis",
                with_field(&plan, "reserve_basis", serde_json::json!("plain")),
                2,
            ),
            ("current plan", plan, 0),
        ];
        for (name, change, code) in changes {
            assert!(write_json(&plan_path, &change), "{name}");
            assert_eq!(verify_code(&out), code, "{name}");
        }
    }

    #[test]
    fn gate_minimum_is_unchanged() {
        assert_eq!(MIN_SAMPLES, 2);
        assert!(probe_for(PROBE_ID).is_some());
        assert!(probe_for("force-push").is_none());
    }
}
