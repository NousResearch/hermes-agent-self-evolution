//! Independent expectations for the isolated nested dispatcher probe.

use serde_json::{Map, Value};

use crate::error::Result;
use crate::value::{exact_u64, invalid};

/// Expected probe steps: label, status, reuse flag, call count and tool names.
const EXPECTED: [(&str, &str, bool, u64, &[&str]); 6] = [
    ("seed", "success", false, 1, &["read_file"]),
    ("define", "success", true, 0, &[]),
    ("invoke", "success", true, 2, &["read_file", "read_file"]),
    ("shadow", "success", true, 1, &["search_files"]),
    ("late_error", "error", true, 1, &["read_file"]),
    ("reset", "success", false, 0, &[]),
];

/// Validate one probe observation row and report whether it failed.
fn parse_row(row: &Value, expected: &(&str, &str, bool, u64, &[&str])) -> Result<bool> {
    let Some(items) = row.as_array() else {
        return invalid("unexpected probe step");
    };
    if items.len() != 5 || items[0].as_str() != Some(expected.0) {
        return invalid("unexpected probe step");
    }
    let observation = "invalid dispatch observation";
    let Some(state) = items[1].as_str() else {
        return invalid(observation);
    };
    let Some(warm) = items[2].as_bool() else {
        return invalid(observation);
    };
    let count = exact_u64(items.get(3).unwrap_or(&Value::Null), observation)?;
    let Some(Value::Array(tools)) = items.get(4) else {
        return invalid(observation);
    };
    let mut names = Vec::with_capacity(tools.len());
    for tool in tools {
        let Some(name) = tool.as_str() else {
            return invalid(observation);
        };
        if name.is_empty() {
            return invalid(observation);
        }
        names.push(name.to_owned());
    }
    let names_match = names.len() == expected.4.len()
        && names
            .iter()
            .zip(expected.4.iter())
            .all(|(actual, wanted)| actual.as_str() == *wanted);
    Ok(state != expected.1 || warm != expected.2 || count != expected.3 || !names_match)
}

/// Check the complete ordered nested-dispatch probe panel.
pub fn check(panel: &Value) -> Result<Value> {
    let Some(rows) = panel.as_array() else {
        return invalid("expected complete ordered probe");
    };
    if rows.len() != EXPECTED.len() {
        return invalid("expected complete ordered probe");
    }
    let mut failed = Vec::new();
    for (row, expected) in rows.iter().zip(EXPECTED.iter()) {
        if parse_row(row, expected)? {
            failed.push(Value::String(expected.0.to_owned()));
        }
    }
    let mut result = Map::new();
    result.insert(
        "decision".to_owned(),
        Value::String(
            if failed.is_empty() {
                "probe_only"
            } else {
                "hold"
            }
            .to_owned(),
        ),
    );
    result.insert("failed".to_owned(), Value::Array(failed));
    Ok(Value::Object(result))
}
