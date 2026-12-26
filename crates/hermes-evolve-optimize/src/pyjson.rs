//! Reference-compatible JSON encoding for probe identity digests.
//!
//! Repeat identities hash the exact byte stream the reference `json.dumps`
//! emits: ASCII-only string escaping, default separators (`", "` and `": "`),
//! and object keys sorted at dump time. Only the value grammar the digests
//! need is supported; this is not a general JSON writer.

use std::fmt::Write as _;

/// A JSON value in the tiny grammar used by identity digests.
pub(crate) enum Json<'a> {
    /// `null`.
    Null,
    /// `true` or `false`.
    Bool(bool),
    /// A string with reference escaping.
    Str(&'a str),
    /// An integer.
    Int(i64),
    /// A float using the reference `repr(float)` formatting.
    Float(f64),
    /// An array with default separators.
    List(Vec<Json<'a>>),
    /// An object whose keys are sorted at dump time.
    Object(Vec<(&'a str, Json<'a>)>),
}

impl Json<'_> {
    /// Encode with the reference `json.dumps` defaults.
    pub(crate) fn dumps(&self) -> String {
        let mut out = String::new();
        self.write(&mut out);
        out
    }

    /// Append the encoding of this value to `out`.
    fn write(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(value) => out.push_str(if *value { "true" } else { "false" }),
            Json::Str(value) => out.push_str(&python_json_string(value)),
            Json::Int(value) => {
                let _ = write!(out, "{value}");
            }
            Json::Float(value) => out.push_str(&python_float_repr(*value)),
            Json::List(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    item.write(out);
                }
                out.push(']');
            }
            Json::Object(entries) => {
                let mut sorted: Vec<&(&str, Json)> = entries.iter().collect();
                sorted.sort_by_key(|(key, _)| *key);
                out.push('{');
                for (index, (key, value)) in sorted.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&python_json_string(key));
                    out.push_str(": ");
                    value.write(out);
                }
                out.push('}');
            }
        }
    }
}

/// Encodes a string as a JSON string literal with ASCII-only escaping.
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
