//! Grade a delivered flat JSON record before discarding private output.

use serde_json::Value;

use crate::error::{Result, VerificationError};
use crate::json::parse_unique;

/// Diagnose a short space-delimited answer before dropping private text.
///
/// The expected value must be nonempty tokens separated by single spaces.
/// Only `exact` passes after ignoring outer whitespace. Case and spacing are
/// diagnostic for ASCII labels, and prose is never substring-matched. The
/// verdict carries no model-supplied tokens.
pub fn grade_tokens(output: Option<&str>, expected: &str) -> Result<String> {
    let expected_tokens: Vec<&str> = expected.split_whitespace().collect();
    if expected.is_empty() || expected_tokens.join(" ") != expected {
        return Err(VerificationError::Value(
            "expected nonempty tokens separated by single spaces".to_owned(),
        ));
    }
    let Some(output) = output else {
        return Ok("missing".to_owned());
    };
    let trimmed = output.trim();
    if trimmed.is_empty() {
        return Ok("missing".to_owned());
    }
    if trimmed == expected {
        return Ok("exact".to_owned());
    }
    let tokens: Vec<&str> = output.split_whitespace().collect();
    if tokens.len() != expected_tokens.len() {
        return Ok("wrong_count".to_owned());
    }
    let normalized = tokens.join(" ");
    let ascii_case_only =
        normalized.is_ascii() && expected.is_ascii() && normalized.eq_ignore_ascii_case(expected);
    if normalized == expected || ascii_case_only {
        return Ok("format_only".to_owned());
    }
    Ok("wrong_value".to_owned())
}

/// Grade a flat JSON answer delivery, returning only a verdict label.
///
/// Golden records must be nonempty mappings of strings to strings, integers,
/// booleans, or null. Types are compared before values, and only `exact`
/// passes. A lone Markdown fence is diagnostic (`wrapped_correct` or
/// `wrapped_wrong`) and never earns credit.
pub fn grade_record(output: Option<&str>, expected: &Value) -> Result<String> {
    let Some(gold) = expected.as_object() else {
        return Err(VerificationError::Value(
            "expected a nonempty flat JSON record without floats".to_owned(),
        ));
    };
    if gold.is_empty() || !gold.values().all(is_allowed_gold) {
        return Err(VerificationError::Value(
            "expected a nonempty flat JSON record without floats".to_owned(),
        ));
    }
    let Some(output) = output else {
        return Ok("missing".to_owned());
    };
    let trimmed = output.trim();
    if trimmed.is_empty() {
        return Ok("missing".to_owned());
    }
    let extracted = fence_inner(trimmed);
    let payload = extracted.unwrap_or(output);
    let Ok(record) = parse_unique(payload) else {
        return Ok("invalid".to_owned());
    };
    let Some(record_object) = record.as_object() else {
        return Ok("not_object".to_owned());
    };
    let same_fields =
        record_object.len() == gold.len() && gold.keys().all(|key| record_object.contains_key(key));
    if !same_fields {
        return Ok("wrong_fields".to_owned());
    }
    for (key, gold_value) in gold {
        let Some(actual) = record_object.get(key) else {
            return Ok("wrong_fields".to_owned());
        };
        if !same_type(gold_value, actual) {
            return Ok("wrong_type".to_owned());
        }
    }
    let equal = gold
        .iter()
        .all(|(key, gold_value)| record_object.get(key) == Some(gold_value));
    let verdict = match (extracted.is_some(), equal) {
        (true, true) => "wrapped_correct",
        (true, false) => "wrapped_wrong",
        (false, true) => "exact",
        (false, false) => "wrong_value",
    };
    Ok(verdict.to_owned())
}

fn is_allowed_gold(value: &Value) -> bool {
    match value {
        Value::Null | Value::Bool(_) | Value::String(_) => true,
        Value::Number(number) => number.is_i64() || number.is_u64(),
        Value::Array(_) | Value::Object(_) => false,
    }
}

fn same_type(expected: &Value, actual: &Value) -> bool {
    match expected {
        Value::Null => actual.is_null(),
        Value::Bool(_) => actual.is_boolean(),
        Value::String(_) => actual.is_string(),
        Value::Number(number) if number.is_i64() || number.is_u64() => actual
            .as_number()
            .is_some_and(|other| other.is_i64() || other.is_u64()),
        _ => false,
    }
}

fn fence_inner(trimmed: &str) -> Option<&str> {
    let rest = trimmed.strip_prefix("```")?;
    let rest = match rest.get(..4) {
        Some(prefix) if prefix.eq_ignore_ascii_case("json") => &rest[4..],
        _ => rest,
    };
    let rest = rest.trim_start_matches([' ', '\t']);
    let rest = rest
        .strip_prefix("\r\n")
        .or_else(|| rest.strip_prefix('\n'))?;
    let rest = rest.strip_suffix("```")?;
    rest.strip_suffix('\n')
}
