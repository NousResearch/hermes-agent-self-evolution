//! Internal JSON formatting matching the reference serializer's text layout.

use std::fmt::Write as _;

use serde_json::Value;

/// Ordered JSON tree used to reproduce the reference output layout.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum PyJson {
    /// JSON null.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON integer.
    Int(i128),
    /// JSON floating-point number.
    Float(f64),
    /// JSON string.
    Str(String),
    /// JSON array.
    Array(Vec<Self>),
    /// JSON object with explicit entry order.
    Object(Vec<(String, Self)>),
}

impl PyJson {
    /// Convert a JSON value into an ordered tree; object entries follow the
    /// source map's iteration order.
    pub(crate) fn from_value(value: &Value) -> Self {
        match value {
            Value::Null => Self::Null,
            Value::Bool(flag) => Self::Bool(*flag),
            Value::Number(number) => {
                if let Some(unsigned) = number.as_u64() {
                    Self::Int(i128::from(unsigned))
                } else if let Some(signed) = number.as_i64() {
                    Self::Int(i128::from(signed))
                } else {
                    Self::Float(number.as_f64().unwrap_or(0.0))
                }
            }
            Value::String(text) => Self::Str(text.clone()),
            Value::Array(items) => Self::Array(items.iter().map(Self::from_value).collect()),
            Value::Object(map) => Self::Object(
                map.iter()
                    .map(|(key, item)| (key.clone(), Self::from_value(item)))
                    .collect(),
            ),
        }
    }

    /// Serialize with the reference default separators and sorted keys.
    pub(crate) fn to_string_sorted(&self) -> String {
        let mut out = String::new();
        self.write_flat(true, &mut out);
        out
    }

    /// Serialize with the reference default separators and preserved order.
    pub(crate) fn to_string_unsorted(&self) -> String {
        let mut out = String::new();
        self.write_flat(false, &mut out);
        out
    }

    /// Serialize with the reference indented layout.
    pub(crate) fn to_string_indented(&self, sort_keys: bool, indent: usize) -> String {
        let mut out = String::new();
        self.write_indented(sort_keys, indent, 0, &mut out);
        out
    }

    /// Write the flat form with default separators.
    fn write_flat(&self, sort_keys: bool, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(true) => out.push_str("true"),
            Self::Bool(false) => out.push_str("false"),
            Self::Int(value) => {
                let _ = write!(out, "{value}");
            }
            Self::Float(value) => out.push_str(&python_float_repr(*value)),
            Self::Str(text) => out.push_str(&python_json_string(text)),
            Self::Array(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    item.write_flat(sort_keys, out);
                }
                out.push(']');
            }
            Self::Object(entries) => {
                out.push('{');
                for (index, (key, value)) in
                    ordered_entries(entries, sort_keys).into_iter().enumerate()
                {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&python_json_string(key));
                    out.push_str(": ");
                    value.write_flat(sort_keys, out);
                }
                out.push('}');
            }
        }
    }

    /// Write the indented form used by document writers.
    fn write_indented(&self, sort_keys: bool, indent: usize, level: usize, out: &mut String) {
        match self {
            Self::Array(items) if !items.is_empty() => {
                out.push_str("[\n");
                let child = " ".repeat(indent.saturating_mul(level + 1));
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push_str(",\n");
                    }
                    out.push_str(&child);
                    item.write_indented(sort_keys, indent, level + 1, out);
                }
                out.push('\n');
                out.push_str(&" ".repeat(indent.saturating_mul(level)));
                out.push(']');
            }
            Self::Object(entries) if !entries.is_empty() => {
                out.push_str("{\n");
                let child = " ".repeat(indent.saturating_mul(level + 1));
                for (index, (key, value)) in
                    ordered_entries(entries, sort_keys).into_iter().enumerate()
                {
                    if index > 0 {
                        out.push_str(",\n");
                    }
                    out.push_str(&child);
                    out.push_str(&python_json_string(key));
                    out.push_str(": ");
                    value.write_indented(sort_keys, indent, level + 1, out);
                }
                out.push('\n');
                out.push_str(&" ".repeat(indent.saturating_mul(level)));
                out.push('}');
            }
            _ => self.write_flat(sort_keys, out),
        }
    }
}

/// Return object entries in sorted or preserved order.
fn ordered_entries(entries: &[(String, PyJson)], sort_keys: bool) -> Vec<&(String, PyJson)> {
    let mut ordered: Vec<&(String, PyJson)> = entries.iter().collect();
    if sort_keys {
        ordered.sort_by_key(|entry| entry.0.clone());
    }
    ordered
}

/// Encode a string as a JSON string literal with ASCII-only escaping.
pub(crate) fn python_json_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            character if u32::from(character) < 0x20 || character == '\u{7f}' => {
                push_unicode_escape(u32::from(character), &mut out);
            }
            character if character.is_ascii() => out.push(character),
            character => {
                let mut units = [0_u16; 2];
                for unit in character.encode_utf16(&mut units) {
                    push_unicode_escape(u32::from(*unit), &mut out);
                }
            }
        }
    }
    out.push('"');
    out
}

/// Append a `\uXXXX` escape.
fn push_unicode_escape(code: u32, out: &mut String) {
    let _ = write!(out, "\\u{code:04x}");
}

/// Shortest round-trip decimal text for a float, matching the reference
/// representation: fixed notation between 1e-4 and 1e16, exponential outside
/// it, at least one fractional digit, and two or more exponent digits.
pub(crate) fn python_float_repr(value: f64) -> String {
    if value.is_nan() {
        return "NaN".to_owned();
    }
    if value.is_infinite() {
        return if value < 0.0 {
            "-Infinity".to_owned()
        } else {
            "Infinity".to_owned()
        };
    }
    if value.to_bits().trailing_zeros() >= 63 {
        return if value.is_sign_negative() {
            "-0.0".to_owned()
        } else {
            "0.0".to_owned()
        };
    }
    let negative = value < 0.0;
    let magnitude = if negative { -value } else { value };
    let scientific = format!("{magnitude:e}");
    let Some((mantissa, exponent_text)) = scientific.split_once('e') else {
        return "0.0".to_owned();
    };
    let Ok(exponent) = exponent_text.parse::<i32>() else {
        return "0.0".to_owned();
    };
    let mut digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    while digits.len() > 1 && digits.ends_with('0') {
        digits.pop();
    }
    let decpt = i64::from(exponent) + 1;
    let body = if decpt <= -4 || decpt > 16 {
        let head = digits.get(..1).unwrap_or("0");
        let tail = digits.get(1..).unwrap_or("");
        let mut text = String::new();
        text.push_str(head);
        if !tail.is_empty() {
            text.push('.');
            text.push_str(tail);
        }
        text.push('e');
        let exp = decpt - 1;
        if exp < 0 {
            text.push('-');
        } else {
            text.push('+');
        }
        let magnitude_exp = exp.unsigned_abs();
        if magnitude_exp < 10 {
            text.push('0');
        }
        text.push_str(&magnitude_exp.to_string());
        text
    } else if decpt <= 0 {
        let zeros = "0".repeat(usize::try_from(decpt.unsigned_abs()).unwrap_or(usize::MAX));
        format!("0.{zeros}{digits}")
    } else {
        let split = usize::try_from(decpt).unwrap_or(usize::MAX);
        if split >= digits.len() {
            let zeros = "0".repeat(split.saturating_sub(digits.len()));
            format!("{digits}{zeros}.0")
        } else {
            let head = digits.get(..split).unwrap_or("");
            let tail = digits.get(split..).unwrap_or("");
            format!("{head}.{tail}")
        }
    };
    if negative { format!("-{body}") } else { body }
}
