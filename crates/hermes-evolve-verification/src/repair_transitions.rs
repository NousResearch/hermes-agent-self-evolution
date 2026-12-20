//! Content transitions from one trusted host capture stream; no worker calls.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde_json::{Map, Value, json};

use crate::error::{Result, VerificationError};
use crate::json::strict_i64;
use crate::repair_checkpoint::recover;

type LoadedCapture = (Option<String>, Option<BTreeMap<String, String>>);

fn invalid(message: &str) -> VerificationError {
    VerificationError::Value(message.to_owned())
}

fn receipt_state(snapshot: &Path, store: &Path, row: &Map<String, Value>) -> Result<LoadedCapture> {
    let eligible = match row.get("eligible") {
        Some(Value::Bool(flag)) => *flag,
        _ => return Err(invalid("invalid rejection receipt")),
    };
    if eligible {
        let Some(address) = row.get("sha256").and_then(Value::as_str) else {
            return Err(invalid("invalid eligible receipt"));
        };
        let Some(count) = row.get("count").and_then(strict_i64) else {
            return Err(invalid("invalid eligible receipt"));
        };
        if row.contains_key("rejected") {
            return Err(invalid("invalid eligible receipt"));
        }
        let edits = recover(snapshot, store, address)?;
        if edits.is_empty() || i64::try_from(edits.len()).ok() != Some(count) {
            return Err(invalid("checkpoint size mismatch"));
        }
        return Ok((Some(address.to_owned()), Some(edits)));
    }
    if row.contains_key("sha256") {
        return Err(invalid("invalid rejection receipt"));
    }
    let Some(rejected) = row
        .get("rejected")
        .and_then(Value::as_object)
        .filter(|object| !object.is_empty())
    else {
        return Err(invalid("invalid rejection receipt"));
    };
    if rejected.contains_key("unchanged") {
        let Some(count) = row.get("count").and_then(strict_i64) else {
            return Err(invalid("invalid baseline receipt"));
        };
        let unchanged =
            rejected.len() == 1 && rejected.get("unchanged").and_then(strict_i64) == Some(1);
        if count != 0 || !unchanged {
            return Err(invalid("invalid baseline receipt"));
        }
        return Ok((None, Some(BTreeMap::new())));
    }
    Ok((None, None))
}

fn changed_files(previous: &BTreeMap<String, String>, current: &BTreeMap<String, String>) -> usize {
    let keys: BTreeSet<&str> = previous
        .keys()
        .map(String::as_str)
        .chain(current.keys().map(String::as_str))
        .collect();
    keys.iter()
        .filter(|&&key| previous.get(key) != current.get(key))
        .count()
}

/// Compare adjacent captures from a single immutable base and fixed edit scope.
///
/// `new` and `return` refer to observed candidate identities, not fitness. A
/// missing step or rejected workspace prevents comparison across that gap.
/// The report emits step numbers, event names and changed-file counts only;
/// paths, code and digests never leave the host.
#[allow(
    clippy::cognitive_complexity,
    clippy::manual_map,
    clippy::option_if_let_else
)]
pub fn transitions(snapshot: &Path, store: &Path, receipts: &Value) -> Result<Value> {
    let receipt_message = "expected ordered capture receipts";
    let Some(items) = receipts.as_array() else {
        return Err(invalid(receipt_message));
    };
    let mut result = Vec::with_capacity(items.len());
    let mut last: Option<i64> = None;
    let mut previous: Option<BTreeMap<String, String>> = None;
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for row in items {
        let Some(object) = row.as_object() else {
            return Err(invalid(receipt_message));
        };
        let Some(step) = object.get("step").and_then(strict_i64) else {
            return Err(invalid(receipt_message));
        };
        if step < 0 || last.is_some_and(|value| step <= value) {
            return Err(invalid(receipt_message));
        }
        let (address, current) = receipt_state(snapshot, store, object)?;
        let mut changed: Option<usize> = None;
        let event = match &current {
            None => "unobserved",
            Some(current_map) => {
                if last.is_none() {
                    "initial"
                } else if previous.is_none()
                    || last.and_then(|value| value.checked_add(1)) != Some(step)
                {
                    "unknown"
                } else {
                    let Some(previous_map) = &previous else {
                        return Err(invalid(receipt_message));
                    };
                    let count = changed_files(previous_map, current_map);
                    changed = Some(count);
                    if count == 0 {
                        "repeat"
                    } else if current_map.is_empty() {
                        "restore"
                    } else if address.as_ref().is_some_and(|digest| seen.contains(digest)) {
                        "return"
                    } else {
                        "new"
                    }
                }
            }
        };
        if let Some(address) = &address {
            seen.insert(address.clone());
        }
        result.push(json!({
            "step": step,
            "event": event,
            "changed_files": changed.map_or(Value::Null, |count| json!(count)),
        }));
        last = Some(step);
        previous = current;
    }
    if result.is_empty() {
        return Err(invalid("expected at least one capture"));
    }
    Ok(Value::Array(result))
}
