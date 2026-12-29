//! Python-compatible `json.dumps` rendering for JSON values.
//!
//! Without `serde_json`'s `arbitrary_precision` feature, integers are exact
//! only within `i64::MIN..=u64::MAX`; golden JSONL loaders reject integer
//! literals outside that range and non-finite float overflows before parsing.
//! Scientific notation is normalized to Python's sign and minimum two-digit
//! exponent spelling (`1e-07`, `1e+16`).

use std::fmt::Write as _;

use serde_json::Value;

/// Renders a JSON value like `json.dumps(value, ensure_ascii=..., sort_keys=...)`.
///
/// Uses Python's `", "` and `": "` separators and escapes non-ASCII characters
/// as `\uXXXX` when `ensure_ascii` is set, so dependent crates write
/// byte-identical JSONL documents.
pub fn dumps(value: &Value, ensure_ascii: bool, sort_keys: bool) -> String {
    let mut output = String::new();
    write_value(value, ensure_ascii, sort_keys, &mut output);
    output
}

fn format_number(number: &serde_json::Number) -> String {
    let text = number.to_string();
    if !number.is_f64() {
        return text;
    }
    if let Some((mantissa, exponent)) = text.split_once(['e', 'E']) {
        return format_scientific(mantissa, exponent);
    }
    if text.contains('.') {
        text
    } else {
        format!("{text}.0")
    }
}

fn format_scientific(mantissa: &str, exponent: &str) -> String {
    let (sign, digits) = match exponent.as_bytes().first() {
        Some(&b'-') => ('-', &exponent[1..]),
        Some(&b'+') => ('+', &exponent[1..]),
        _ => ('+', exponent),
    };
    if digits.len() >= 2 {
        format!("{mantissa}e{sign}{digits}")
    } else {
        format!("{mantissa}e{sign}0{digits}")
    }
}

fn write_value(value: &Value, ensure_ascii: bool, sort_keys: bool, output: &mut String) {
    match value {
        Value::Null => output.push_str("null"),
        Value::Bool(true) => output.push_str("true"),
        Value::Bool(false) => output.push_str("false"),
        Value::Number(number) => {
            output.push_str(&format_number(number));
        }
        Value::String(text) => write_string(text, ensure_ascii, output),
        Value::Array(items) => {
            output.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    output.push_str(", ");
                }
                write_value(item, ensure_ascii, sort_keys, output);
            }
            output.push(']');
        }
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            if sort_keys {
                entries.sort_by(|left, right| left.0.cmp(right.0));
            }
            output.push('{');
            for (index, (key, item)) in entries.into_iter().enumerate() {
                if index > 0 {
                    output.push_str(", ");
                }
                write_string(key, ensure_ascii, output);
                output.push_str(": ");
                write_value(item, ensure_ascii, sort_keys, output);
            }
            output.push('}');
        }
    }
}

fn write_string(value: &str, ensure_ascii: bool, output: &mut String) {
    output.push('"');
    for character in value.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\u{0008}' => output.push_str("\\b"),
            '\u{000C}' => output.push_str("\\f"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            c if u32::from(c) < 0x20 => push_escape(u32::from(c), output),
            c if ensure_ascii && !(' '..='~').contains(&c) => {
                let mut units = [0_u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    push_escape(u32::from(*unit), output);
                }
            }
            c => output.push(c),
        }
    }
    output.push('"');
}

fn push_escape(unit: u32, output: &mut String) {
    let _ = write!(output, "\\u{unit:04x}");
}
