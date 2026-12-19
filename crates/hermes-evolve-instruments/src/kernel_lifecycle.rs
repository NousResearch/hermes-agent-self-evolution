//! Grade observations from an isolated kernel lifecycle probe.

use serde_json::{Map, Value};

use crate::error::Result;
use crate::value::{invalid, keys_equal};

/// Expected value type for one lifecycle observation.
enum Expected {
    /// Nonnegative integer observation.
    Int(i64),
    /// Exact text observation.
    Text(&'static str),
}

/// Expected lifecycle observation table in reference order.
const EXPECTED: [(&str, Expected); 10] = [
    ("parent_before", Expected::Text("11")),
    ("first_read", Expected::Text("absent")),
    ("rotated", Expected::Text("42")),
    ("sibling_read", Expected::Text("absent")),
    ("child_retry", Expected::Text("41")),
    ("sibling_after", Expected::Text("17")),
    ("parent_after", Expected::Text("11")),
    ("reset", Expected::Text("absent")),
    ("live_children", Expected::Int(0)),
    ("tracked_children", Expected::Int(0)),
];

/// Check the complete ordered lifecycle receipt panel.
pub fn check(panel: &Value) -> Result<Value> {
    let message = "expected complete lifecycle receipt";
    let Some(object) = panel.as_object() else {
        return invalid(message);
    };
    let keys: Vec<&str> = EXPECTED.iter().map(|(key, _)| *key).collect();
    if !keys_equal(object, &keys) {
        return invalid(message);
    }
    let mut failed = Vec::new();
    for (key, expected) in &EXPECTED {
        let value = object.get(*key).unwrap_or(&Value::Null);
        match expected {
            Expected::Text(wanted) => {
                let Some(text) = value.as_str() else {
                    return invalid("invalid kernel observation");
                };
                if text != *wanted {
                    failed.push(Value::String((*key).to_owned()));
                }
            }
            Expected::Int(wanted) => {
                let number = match (value.as_i64(), value.as_u64()) {
                    (Some(signed), _) if signed >= 0 => signed,
                    (_, Some(unsigned)) => {
                        if let Ok(signed) = i64::try_from(unsigned) {
                            signed
                        } else {
                            failed.push(Value::String((*key).to_owned()));
                            continue;
                        }
                    }
                    _ => return invalid("invalid kernel observation"),
                };
                if number != *wanted {
                    failed.push(Value::String((*key).to_owned()));
                }
            }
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
