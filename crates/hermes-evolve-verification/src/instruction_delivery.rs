//! Offline, per-decision skill delivery evidence. Never authorizes promotion.

use std::collections::BTreeMap;

use serde_json::{Map, Value, json};

use crate::error::{Result, VerificationError};
use crate::harness::sha256;
use crate::json::is_sha256_str;

/// Fields accepted on one successful handler receipt.
const RECEIPT_FIELDS: [&str; 3] = ["id", "batch", "text"];
/// Fields accepted on one captured tool call.
const CALL_FIELDS: [&str; 4] = ["kind", "id", "tool", "args"];
/// Fields accepted on one captured tool result.
const RESULT_FIELDS: [&str; 3] = ["kind", "id", "text"];
/// Fields accepted on one capture document.
const CAPTURE_FIELDS: [&str; 6] = [
    "case", "model", "provider", "decision", "receipts", "events",
];

/// Build a validation error with the provided reference text.
fn invalid<T>(message: &str) -> Result<T> {
    Err(VerificationError::Value(message.to_owned()))
}

/// Return true when the character is whitespace for the reference `str.strip`.
fn is_whitespace(character: char) -> bool {
    character.is_whitespace() || matches!(character, '\u{001c}'..='\u{001f}')
}

/// Return true when `text` contains any non-whitespace character.
fn has_content(text: &str) -> bool {
    text.chars().any(|character| !is_whitespace(character))
}

/// Validate a nonempty textual label.
fn name(value: &Value) -> Result<String> {
    let Some(text) = value.as_str() else {
        return invalid("expected a nonempty label");
    };
    if !has_content(text) {
        return invalid("expected a nonempty label");
    }
    Ok(text.to_owned())
}

/// Validate an exact nonnegative integer with a minimum.
fn count(value: &Value, minimum: u64) -> Result<u64> {
    let count = value
        .as_u64()
        .ok_or_else(|| VerificationError::Value("invalid token or batch count".to_owned()))?;
    if count < minimum {
        return invalid("invalid token or batch count");
    }
    Ok(count)
}

/// Read the result string from one receipt or result row.
fn row_text(row: &Map<String, Value>) -> Result<&str> {
    match row.get("text") {
        Some(Value::String(text)) => Ok(text),
        _ => invalid("expected result string"),
    }
}

/// Check that a row has exactly the named fields.
fn exact_fields(row: &Map<String, Value>, fields: &[&str]) -> bool {
    row.len() == fields.len() && fields.iter().all(|field| row.contains_key(*field))
}

/// One approved dispatch ledger entry.
struct Call {
    /// Dispatch identifier unique within the episode.
    id: String,
    /// One-based batch in which the result was captured.
    batch: u64,
    /// Expected lowercase SHA-256 of the complete result text.
    sha256: String,
    /// Validated skill arguments.
    args: Map<String, Value>,
    /// Preceding root dispatch for a reference, when present.
    owner: Option<String>,
}

/// Validated dispatch inventory with ledger insertion order preserved.
struct Inventory {
    /// Calls indexed by identifier.
    calls: BTreeMap<String, Call>,
    /// Dispatch identifiers in ledger order.
    order: Vec<String>,
}

/// One indexed observation stream.
type Rows = BTreeMap<String, Vec<(usize, Map<String, Value>)>>;

/// Delivery state for one approved dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// Timely receipt and captured request/result match.
    Available,
    /// No complete event stream was supplied.
    Unknown,
    /// Evidence is missing, duplicated, late, or mismatched.
    NotExact,
}

/// Parse and validate the approved dispatch inventory.
fn inventory(ledger: &Map<String, Value>) -> Result<Inventory> {
    let Some(calls) = ledger.get("calls").and_then(Value::as_array) else {
        return invalid("expected dispatch list");
    };
    let mut inventory = Inventory {
        calls: BTreeMap::new(),
        order: Vec::new(),
    };
    for call_value in calls {
        let Some(call) = call_value.as_object() else {
            return invalid("expected dispatch list");
        };
        let cid =
            name(call.get("id").ok_or_else(|| {
                VerificationError::Value("expected a nonempty label".to_owned())
            })?)?;
        let Some(args) = call.get("args").and_then(Value::as_object) else {
            return invalid("expected string skill arguments");
        };
        let batch = count(
            call.get("batch").ok_or_else(|| {
                VerificationError::Value("invalid token or batch count".to_owned())
            })?,
            1,
        )?;
        let Some(revision) = call.get("sha256").and_then(Value::as_str) else {
            return invalid("duplicate dispatch or invalid revision");
        };
        if inventory.calls.contains_key(&cid) || !is_sha256_str(revision) {
            return invalid("duplicate dispatch or invalid revision");
        }
        let skill_name =
            name(args.get("name").ok_or_else(|| {
                VerificationError::Value("expected a nonempty label".to_owned())
            })?)?;
        if !args.values().all(Value::is_string) {
            return invalid("expected string skill arguments");
        }
        let mut owner = None;
        if let Some(file_path) = args.get("file_path") {
            name(file_path)?;
            let owner_id = name(call.get("owner").ok_or_else(|| {
                VerificationError::Value("wrong reference owner or arguments".to_owned())
            })?)?;
            let Some(owner_call) = inventory.calls.get(&owner_id) else {
                return invalid("wrong reference owner or arguments");
            };
            let same_skill = owner_call.args.len() == 1
                && owner_call.args.get("name").and_then(Value::as_str) == Some(skill_name.as_str());
            if !same_skill || !exact_fields(args, &["name", "file_path"]) {
                return invalid("wrong reference owner or arguments");
            }
            owner = Some(owner_id);
        } else if !exact_fields(args, &["name"]) || call.contains_key("owner") {
            return invalid("invalid root dispatch");
        }
        inventory.order.push(cid.clone());
        inventory.calls.insert(
            cid.clone(),
            Call {
                id: cid,
                batch,
                sha256: revision.to_owned(),
                args: args.clone(),
                owner,
            },
        );
    }
    Ok(inventory)
}

/// Index one observation stream, validating every row including unrelated ones.
fn index(rows: &Value, calls: &Inventory, receipts: bool) -> Result<Option<Rows>> {
    if rows.is_null() {
        return Ok(None);
    }
    let Some(items) = rows.as_array() else {
        return invalid("expected rows or null");
    };
    let mut index: Rows = BTreeMap::new();
    for (position, row_value) in items.iter().enumerate() {
        let Some(row) = row_value.as_object() else {
            return invalid("expected rows or null");
        };
        let cid =
            name(row.get("id").ok_or_else(|| {
                VerificationError::Value("malformed unrelated evidence".to_owned())
            })?)?;
        let fields: &[&str] = if receipts {
            count(
                row.get("batch").ok_or_else(|| {
                    VerificationError::Value("invalid token or batch count".to_owned())
                })?,
                1,
            )?;
            row_text(row)?;
            &RECEIPT_FIELDS
        } else {
            match row.get("kind").and_then(Value::as_str) {
                Some("call") => {
                    name(row.get("tool").ok_or_else(|| {
                        VerificationError::Value("expected a nonempty label".to_owned())
                    })?)?;
                    if !row.get("args").is_some_and(Value::is_object) {
                        return invalid("expected call arguments");
                    }
                    &CALL_FIELDS
                }
                Some("result") => {
                    row_text(row)?;
                    &RESULT_FIELDS
                }
                _ => return invalid("invalid event kind"),
            }
        };
        if !calls.calls.contains_key(&cid) {
            let kind = row.get("kind");
            let duplicate = index.get(&cid).is_some_and(|seen| {
                receipts || seen.iter().any(|(_, other)| other.get("kind") == kind)
            });
            if !exact_fields(row, fields) || duplicate {
                return invalid("malformed unrelated evidence");
            }
        }
        index.entry(cid).or_default().push((position, row.clone()));
    }
    Ok(Some(index))
}

/// Compare one captured request against the approved dispatch.
fn expected_request(request: &Map<String, Value>, call: &Call) -> bool {
    request.len() == 4
        && request.get("id").and_then(Value::as_str) == Some(call.id.as_str())
        && request.get("kind").and_then(Value::as_str) == Some("call")
        && request.get("tool").and_then(Value::as_str) == Some("skill_view")
        && request.get("args").and_then(Value::as_object) == Some(&call.args)
}

/// Grade one dispatch against the supplied observation streams.
fn grade(
    call: &Call,
    receipts: Option<&Rows>,
    events: Option<&Rows>,
    decision: u64,
) -> Result<State> {
    if call.batch >= decision {
        return Ok(State::NotExact);
    }
    if let Some(index) = receipts {
        let rows: &[(usize, Map<String, Value>)] = index.get(&call.id).map_or(&[], Vec::as_slice);
        if rows.len() != 1 {
            return Ok(State::NotExact);
        }
        let Some((_, receipt)) = rows.first() else {
            return Ok(State::NotExact);
        };
        if !exact_fields(receipt, &RECEIPT_FIELDS) {
            return Ok(State::NotExact);
        }
        let batch = count(
            receipt.get("batch").ok_or_else(|| {
                VerificationError::Value("invalid token or batch count".to_owned())
            })?,
            1,
        )?;
        if call.batch > batch || batch >= decision {
            return Ok(State::NotExact);
        }
        if sha256(row_text(receipt)?.as_bytes()) != call.sha256 {
            return Ok(State::NotExact);
        }
    }
    let Some(index) = events else {
        return Ok(State::Unknown);
    };
    let pair: &[(usize, Map<String, Value>)] = index.get(&call.id).map_or(&[], Vec::as_slice);
    if pair.len() != 2 {
        return Ok(State::NotExact);
    }
    let Some((_, request)) = pair.first() else {
        return Ok(State::NotExact);
    };
    let Some((_, result)) = pair.get(1) else {
        return Ok(State::NotExact);
    };
    if !expected_request(request, call)
        || !exact_fields(result, &RESULT_FIELDS)
        || result.get("kind").and_then(Value::as_str) != Some("result")
    {
        return Ok(State::NotExact);
    }
    if sha256(row_text(result)?.as_bytes()) != call.sha256 {
        return Ok(State::NotExact);
    }
    Ok(if receipts.is_none() {
        State::Unknown
    } else {
        State::Available
    })
}

/// Apply owner/reference ordering and propagation to one dispatch state.
fn resolve_owner(
    call: &Call,
    state: State,
    status: &BTreeMap<String, State>,
    calls: &Inventory,
    receipts: Option<&Rows>,
    events: Option<&Rows>,
) -> Result<State> {
    let Some(owner_id) = call.owner.as_deref() else {
        return Ok(state);
    };
    let Some(owner_status) = status.get(owner_id).copied() else {
        return invalid("wrong reference owner or arguments");
    };
    let Some(owner_call) = calls.calls.get(owner_id) else {
        return invalid("wrong reference owner or arguments");
    };
    if owner_status == State::NotExact || owner_call.batch >= call.batch {
        return Ok(State::NotExact);
    }
    if state == State::NotExact {
        return Ok(state);
    }
    if let Some(index) = receipts {
        let owner_rows = index
            .get(owner_id)
            .ok_or_else(|| VerificationError::Value("malformed unrelated evidence".to_owned()))?;
        let owner_receipt = owner_rows
            .first()
            .map(|(_, row)| row)
            .ok_or_else(|| VerificationError::Value("malformed unrelated evidence".to_owned()))?;
        let batch = count(
            owner_receipt.get("batch").ok_or_else(|| {
                VerificationError::Value("invalid token or batch count".to_owned())
            })?,
            1,
        )?;
        if batch >= call.batch {
            return Ok(State::NotExact);
        }
    }
    if let Some(index) = events {
        let owner_pair = index
            .get(owner_id)
            .ok_or_else(|| VerificationError::Value("malformed unrelated evidence".to_owned()))?;
        let child_pair = index
            .get(&call.id)
            .ok_or_else(|| VerificationError::Value("malformed unrelated evidence".to_owned()))?;
        let owner_result = owner_pair
            .get(1)
            .map(|(position, _)| *position)
            .ok_or_else(|| VerificationError::Value("malformed unrelated evidence".to_owned()))?;
        let child_call = child_pair
            .first()
            .map(|(position, _)| *position)
            .ok_or_else(|| VerificationError::Value("malformed unrelated evidence".to_owned()))?;
        if owner_result >= child_call {
            return Ok(State::NotExact);
        }
    }
    if owner_status == State::Unknown {
        return Ok(State::Unknown);
    }
    Ok(state)
}

/// Count rule outcomes over approved alternative dispatch IDs.
fn rule_counts(
    ledger: &Map<String, Value>,
    status: &BTreeMap<String, State>,
) -> Result<(usize, usize, usize, usize)> {
    let Some(rules) = ledger.get("rules").and_then(Value::as_object) else {
        return invalid("missing rule inventory");
    };
    if rules.is_empty() {
        return invalid("missing rule inventory");
    }
    let mut available = 0_usize;
    let mut unknown = 0_usize;
    let mut not_exact = 0_usize;
    for (rule, alternatives_value) in rules {
        if !has_content(rule) {
            return invalid("expected a nonempty label");
        }
        let Some(alternatives) = alternatives_value.as_array() else {
            return invalid("expected approved calls");
        };
        if alternatives.is_empty() {
            return invalid("expected approved calls");
        }
        let mut any_available = false;
        let mut any_unknown = false;
        let mut any_not_exact = false;
        for alternative in alternatives {
            let cid = name(alternative)?;
            let Some(state) = status.get(&cid).copied() else {
                return invalid("expected approved calls");
            };
            match state {
                State::Available => any_available = true,
                State::Unknown => any_unknown = true,
                State::NotExact => any_not_exact = true,
            }
        }
        if any_available {
            available += 1;
        } else if any_unknown {
            unknown += 1;
        } else if any_not_exact {
            not_exact += 1;
        } else {
            return invalid("expected approved calls");
        }
    }
    Ok((rules.len(), available, unknown, not_exact))
}

/// Require a timely approved call for every rule.
///
/// Alternatives in a rule are explicit substitutes; any available alternative
/// qualifies the rule. The result reports rule counts only and never includes
/// payload text or token totals.
///
/// # Errors
///
/// Returns an error when either document does not match the documented schema,
/// when an approved dispatch has malformed or duplicated evidence, or when a
/// reference is not bound to a preceding root dispatch.
pub fn verify(ledger: &Value, capture: &Value) -> Result<Value> {
    let Some(ledger) = ledger.as_object() else {
        return invalid("expected ledger object");
    };
    let Some(capture) = capture.as_object() else {
        return invalid("expected capture object");
    };
    for key in ["case", "model", "provider"] {
        let approved = name(
            ledger
                .get(key)
                .ok_or_else(|| VerificationError::Value("wrong case or route".to_owned()))?,
        )?;
        let observed = name(
            capture
                .get(key)
                .ok_or_else(|| VerificationError::Value("wrong case or route".to_owned()))?,
        )?;
        if approved != observed {
            return invalid("wrong case or route");
        }
    }
    let decision = count(
        ledger
            .get("decision")
            .ok_or_else(|| VerificationError::Value("invalid token or batch count".to_owned()))?,
        1,
    )?;
    let capture_decision = count(
        capture
            .get("decision")
            .ok_or_else(|| VerificationError::Value("invalid token or batch count".to_owned()))?,
        1,
    )?;
    if decision != capture_decision {
        return invalid("wrong decision");
    }
    let calls = inventory(ledger)?;
    if !exact_fields(capture, &CAPTURE_FIELDS) {
        return invalid("invalid capture fields");
    }
    let receipts = index(
        capture
            .get("receipts")
            .ok_or_else(|| VerificationError::Value("invalid capture fields".to_owned()))?,
        &calls,
        true,
    )?;
    let events = index(
        capture
            .get("events")
            .ok_or_else(|| VerificationError::Value("invalid capture fields".to_owned()))?,
        &calls,
        false,
    )?;
    let mut status: BTreeMap<String, State> = BTreeMap::new();
    for cid in &calls.order {
        let Some(call) = calls.calls.get(cid) else {
            return invalid("expected dispatch list");
        };
        let state = grade(call, receipts.as_ref(), events.as_ref(), decision)?;
        let state = resolve_owner(
            call,
            state,
            &status,
            &calls,
            receipts.as_ref(),
            events.as_ref(),
        )?;
        status.insert(cid.clone(), state);
    }
    let (rules, available, unknown, not_exact) = rule_counts(ledger, &status)?;
    let ok = available == rules;
    Ok(json!({
        "decision": if ok { "evidence_only" } else { "hold" },
        "available": available,
        "unknown": unknown,
        "not_exact": not_exact,
    }))
}
