//! Internal helpers for reference-compatible formatting and JSON values.

use std::fmt::Write as _;

use serde_json::Value;

/// Renders a string the way Python's `repr` formats it.
pub(crate) fn python_repr(value: &str) -> String {
    let quote = if value.contains('\'') && !value.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::new();
    out.push(quote);
    for character in value.chars() {
        match character {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            character if character == quote => {
                out.push('\\');
                out.push(character);
            }
            character if u32::from(character) < 0x20 || character == '\u{7f}' => {
                let _ = write!(out, "\\x{:02x}", u32::from(character));
            }
            character => out.push(character),
        }
    }
    out.push(quote);
    out
}

/// Renders a string slice the way Python's `repr` formats a list.
pub(crate) fn python_list_repr(values: &[String]) -> String {
    let rendered: Vec<String> = values
        .iter()
        .map(|value| python_repr(value.as_str()))
        .collect();
    format!("[{}]", rendered.join(", "))
}

/// Converts a count into a JSON number, falling back to null on overflow.
pub(crate) fn count_value(value: usize) -> Value {
    u64::try_from(value).map_or(Value::Null, Value::from)
}

/// Converts an optional boolean into a JSON value.
pub(crate) fn option_bool_value(value: Option<bool>) -> Value {
    value.map_or(Value::Null, Value::Bool)
}

/// Converts a boolean slice into a JSON array.
pub(crate) fn bool_array(values: &[bool]) -> Value {
    Value::Array(values.iter().map(|value| Value::Bool(*value)).collect())
}
