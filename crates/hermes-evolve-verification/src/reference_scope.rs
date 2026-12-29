//! Preflight an edit benchmark against an independently declared write scope.

use std::collections::BTreeSet;

use serde_json::{Map, Number, Value, json};

use crate::error::{Result, VerificationError};
use crate::unicode::is_python_whitespace;

fn value_error(message: &str) -> VerificationError {
    VerificationError::Value(message.to_owned())
}

/// Accept exactly the finite scalar values supported by the snapshot contract.
fn valid_scalar(value: &Value) -> bool {
    match value {
        Value::Null | Value::Bool(_) | Value::String(_) => true,
        Value::Number(number) => number.as_f64().is_some_and(f64::is_finite),
        Value::Array(_) | Value::Object(_) => false,
    }
}

/// Compare JSON numbers by their JSON type as well as their value.
fn same_number(left: &Number, right: &Number) -> bool {
    let left_integer = left.is_i64() || left.is_u64();
    let right_integer = right.is_i64() || right.is_u64();
    left_integer == right_integer && left == right
}

/// Compare values without treating booleans, integers and floats as aliases.
fn different(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Number(left), Value::Number(right)) => !same_number(left, right),
        (Value::Null, Value::Null)
        | (Value::Bool(_), Value::Bool(_))
        | (Value::String(_), Value::String(_)) => left != right,
        _ => true,
    }
}

/// Validate one complete, named, flat snapshot against the first inventory.
fn validate_snapshot<'a>(
    object: &'a Map<String, Value>,
    inventory: &Map<String, Value>,
) -> Result<&'a Map<String, Value>> {
    if object.is_empty()
        || object.len() != inventory.len()
        || !object.keys().all(|key| inventory.contains_key(key))
    {
        return Err(value_error(
            "expected identical nonempty snapshot inventories",
        ));
    }
    if object.iter().any(|(key, value)| {
        key.trim_matches(is_python_whitespace).is_empty() || !valid_scalar(value)
    }) {
        return Err(value_error(
            "expected named fields with finite scalar values",
        ));
    }
    Ok(object)
}

/// Compare three complete flat snapshots without returning their contents.
///
/// A reference changing a protected field holds the whole case for human review,
/// even when a candidate copies that change. Never infer scope from a reference.
/// Supply a nonempty list of distinct editable field names in the inventory.
/// Missing keys are invalid rather than blanks, and numeric types are compared.
///
/// # Errors
///
/// Returns [`VerificationError::Value`] if a snapshot is not a nonempty flat
/// object with the shared inventory, a field name or scalar is invalid, or the
/// editable list is empty, duplicated, or names an unknown field.
pub fn audit(
    before: &Value,
    reference: &Value,
    candidate: &Value,
    editable: &[&str],
) -> Result<Value> {
    let before = before
        .as_object()
        .ok_or_else(|| value_error("expected identical nonempty snapshot inventories"))?;
    let before = validate_snapshot(before, before)?;
    let reference = reference
        .as_object()
        .ok_or_else(|| value_error("expected identical nonempty snapshot inventories"))?;
    let reference = validate_snapshot(reference, before)?;
    let candidate = candidate
        .as_object()
        .ok_or_else(|| value_error("expected identical nonempty snapshot inventories"))?;
    let candidate = validate_snapshot(candidate, before)?;
    let mut seen = BTreeSet::new();
    if editable.is_empty()
        || editable
            .iter()
            .any(|key| !before.contains_key(*key) || !seen.insert(*key))
    {
        return Err(value_error(
            "expected a nonempty list of distinct editable fields in the inventory",
        ));
    }
    let editable: BTreeSet<&str> = editable.iter().copied().collect();
    let protected: BTreeSet<&str> = before
        .keys()
        .map(String::as_str)
        .filter(|key| !editable.contains(key))
        .collect();
    let reference_outside = protected
        .iter()
        .filter(|key| match (before.get(**key), reference.get(**key)) {
            (Some(left), Some(right)) => different(left, right),
            _ => true,
        })
        .count();
    let candidate_outside = protected
        .iter()
        .filter(|key| match (before.get(**key), candidate.get(**key)) {
            (Some(left), Some(right)) => different(left, right),
            _ => true,
        })
        .count();
    let target_mismatches = editable
        .iter()
        .filter(|key| match (reference.get(**key), candidate.get(**key)) {
            (Some(left), Some(right)) => different(left, right),
            _ => true,
        })
        .count();
    let decision = if reference_outside > 0 {
        "hold"
    } else if candidate_outside > 0 || target_mismatches > 0 {
        "different"
    } else {
        "match"
    };
    Ok(json!({
        "decision": decision,
        "reference_outside": reference_outside,
        "candidate_outside": candidate_outside,
        "target_mismatches": target_mismatches,
    }))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::audit;

    #[test]
    fn python_whitespace_only_field_names_are_rejected() -> Result<(), Box<dyn std::error::Error>> {
        let snapshot = json!({"edit": null, "\u{1c}": 1});
        let Err(error) = audit(&snapshot, &snapshot, &snapshot, &["edit"]) else {
            return Err("U+001C is whitespace for Python str.strip()".into());
        };
        assert_eq!(
            error.to_string(),
            "expected named fields with finite scalar values"
        );
        Ok(())
    }
}
