//! Python-compatible JSON writing and string representation helpers.
//!
//! The writers reproduce `json.dumps` with `ensure_ascii=True`, optional compact
//! separators, and the shortest round-trip float representation used by the
//! reference runtime.

use std::fmt::Write as _;

use serde_json::Value;

use crate::error::{InstrumentsError, Result};

/// Ordered JSON tree used to control field emission order explicitly.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum PyJson {
    /// JSON null.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// Exact integer.
    Int(i128),
    /// Finite floating point number.
    Float(f64),
    /// JSON string.
    Str(String),
    /// JSON array.
    Array(Vec<PyJson>),
    /// JSON object with fields in emission order.
    Object(Vec<(String, PyJson)>),
}

impl PyJson {
    /// Convert a parsed JSON value into an ordered tree.
    pub(crate) fn from_value(value: &Value) -> Result<Self> {
        Self::from_value_at(value, 0)
    }

    /// Recursive conversion with a nesting guard.
    fn from_value_at(value: &Value, depth: usize) -> Result<Self> {
        if depth > 256 {
            return Err(InstrumentsError::Value(
                "JSON nesting exceeds the supported depth".to_owned(),
            ));
        }
        match value {
            Value::Null => Ok(Self::Null),
            Value::Bool(flag) => Ok(Self::Bool(*flag)),
            Value::Number(number) => {
                if let Some(signed) = number.as_i64() {
                    return Ok(Self::Int(i128::from(signed)));
                }
                if let Some(unsigned) = number.as_u64() {
                    return Ok(Self::Int(i128::from(unsigned)));
                }
                let Some(float) = number.as_f64() else {
                    return Err(InstrumentsError::Value("invalid JSON number".to_owned()));
                };
                if !float.is_finite() {
                    return non_finite_error();
                }
                Ok(Self::Float(float))
            }
            Value::String(text) => Ok(Self::Str(text.clone())),
            Value::Array(items) => {
                let mut converted = Vec::with_capacity(items.len());
                for item in items {
                    converted.push(Self::from_value_at(item, depth + 1)?);
                }
                Ok(Self::Array(converted))
            }
            Value::Object(map) => {
                let mut converted = Vec::with_capacity(map.len());
                for (key, item) in map {
                    converted.push((key.clone(), Self::from_value_at(item, depth + 1)?));
                }
                Ok(Self::Object(converted))
            }
        }
    }

    /// Render the tree using Python's JSON escaping rules.
    pub(crate) fn dumps(&self, compact: bool) -> Result<String> {
        let mut output = String::new();
        self.write(&mut output, compact, 0)?;
        Ok(output)
    }

    /// Recursive writer with a nesting guard.
    fn write(&self, output: &mut String, compact: bool, depth: usize) -> Result<()> {
        if depth > 256 {
            return Err(InstrumentsError::Value(
                "JSON nesting exceeds the supported depth".to_owned(),
            ));
        }
        match self {
            Self::Null => output.push_str("null"),
            Self::Bool(true) => output.push_str("true"),
            Self::Bool(false) => output.push_str("false"),
            Self::Int(value) => {
                let _ = write!(output, "{value}");
            }
            Self::Float(value) => {
                if !value.is_finite() {
                    return non_finite_error();
                }
                output.push_str(&repr_f64(*value));
            }
            Self::Str(text) => escape_json_string(text, output),
            Self::Array(items) => {
                output.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        output.push(',');
                        if !compact {
                            output.push(' ');
                        }
                    }
                    item.write(output, compact, depth + 1)?;
                }
                output.push(']');
            }
            Self::Object(fields) => {
                output.push('{');
                for (index, (key, value)) in fields.iter().enumerate() {
                    if index > 0 {
                        output.push(',');
                        if !compact {
                            output.push(' ');
                        }
                    }
                    escape_json_string(key, output);
                    output.push(':');
                    if !compact {
                        output.push(' ');
                    }
                    value.write(output, compact, depth + 1)?;
                }
                output.push('}');
            }
        }
        Ok(())
    }
}

/// Serialize a JSON value with Python's default separators and escapes.
pub(crate) fn json_default(value: &Value) -> Result<String> {
    PyJson::from_value(value)?.dumps(false)
}

/// Serialize a JSON value with compact separators and Python escapes.
pub(crate) fn json_compact(value: &Value) -> Result<String> {
    PyJson::from_value(value)?.dumps(true)
}

/// Serialize an explicit ordered tree with Python's default separators.
pub(crate) fn ordered_default(value: &PyJson) -> Result<String> {
    value.dumps(false)
}

/// Build the non-finite number rejection shared by the writers.
fn non_finite_error<T>() -> Result<T> {
    Err(InstrumentsError::Value(
        "Out of range float values are not JSON compliant".to_owned(),
    ))
}

/// Escape one string following Python's `ensure_ascii=True` JSON encoder.
fn escape_json_string(text: &str, output: &mut String) {
    output.push('"');
    for character in text.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\u{0008}' => output.push_str("\\b"),
            '\u{000c}' => output.push_str("\\f"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            character if (character as u32) < 0x20 || (character as u32) >= 0x7f => {
                push_unicode_escape(u32::from(character), output);
            }
            character => output.push(character),
        }
    }
    output.push('"');
}

/// Emit one Unicode escape, using a surrogate pair above the BMP.
fn push_unicode_escape(code: u32, output: &mut String) {
    if code <= 0xffff {
        let _ = write!(output, "\\u{code:04x}");
        return;
    }
    let offset = code - 0x1_0000;
    let high = 0xd800 + (offset >> 10);
    let low = 0xdc00 + (offset & 0x3ff);
    let _ = write!(output, "\\u{high:04x}\\u{low:04x}");
}

/// Shortest round-trip decimal representation with Python's exponent style.
pub(crate) fn repr_f64(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value < 0.0 { "-inf" } else { "inf" }.to_owned();
    }
    if value == 0.0 {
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
        let mut text = String::new();
        text.push_str(digits.get(..1).unwrap_or("0"));
        if digits.len() > 1 {
            text.push('.');
            text.push_str(digits.get(1..).unwrap_or(""));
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
        let _ = write!(text, "{magnitude_exp}");
        text
    } else if decpt <= 0 {
        let zeros = "0".repeat(usize::try_from(decpt.unsigned_abs()).unwrap_or(usize::MAX));
        format!("0.{zeros}{digits}")
    } else {
        let split = usize::try_from(decpt).unwrap_or(usize::MAX);
        if split >= digits.len() {
            let padding = "0".repeat(split - digits.len());
            format!("{digits}{padding}.0")
        } else {
            format!(
                "{}.{}",
                digits.get(..split).unwrap_or(""),
                digits.get(split..).unwrap_or("")
            )
        }
    };
    if negative { format!("-{body}") } else { body }
}

/// Render a string the way Python's `repr` formats literals.
pub(crate) fn python_str_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut output = String::new();
    output.push(quote);
    for character in text.chars() {
        match character {
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            character if character == quote => {
                output.push('\\');
                output.push(character);
            }
            character if u32::from(character) < 0x20 || u32::from(character) == 0x7f => {
                let _ = write!(output, "\\x{:02x}", u32::from(character));
            }
            character if is_printable_char(character) => output.push(character),
            character => {
                let code = u32::from(character);
                if code <= 0xff {
                    let _ = write!(output, "\\x{code:02x}");
                } else if code <= 0xffff {
                    let _ = write!(output, "\\u{code:04x}");
                } else {
                    let _ = write!(output, "\\U{code:08x}");
                }
            }
        }
    }
    output.push(quote);
    output
}

/// Render a string list the way Python's `repr` formats a list of strings.
pub(crate) fn python_list_repr(values: &[String]) -> String {
    let items: Vec<String> = values.iter().map(|value| python_str_repr(value)).collect();
    format!("[{}]", items.join(", "))
}

/// Approximate Python `str.isprintable` for a single character.
pub(crate) fn is_printable_char(character: char) -> bool {
    if character == ' ' {
        return true;
    }
    if character.is_control() || character.is_whitespace() {
        return false;
    }
    let code = u32::from(character);
    !matches!(
        code,
        0x00ad
            | 0x0600..=0x0605
            | 0x061c
            | 0x06dd
            | 0x070f
            | 0x0890..=0x0891
            | 0x08e2
            | 0x180e
            | 0x200b..=0x200f
            | 0x202a..=0x202e
            | 0x2060..=0x206f
            | 0xfeff
            | 0xfff9..=0xfffb
            | 0x110bd
            | 0x110cd
            | 0xe0001
            | 0xe0020..=0xe007f
            | 0xe000..=0xf8ff
            | 0xf0000..=0xffffd
            | 0x0010_0000..=0x0010_fffd
    )
}

/// Split text on Python `str.splitlines` boundaries.
pub(crate) fn split_lines_python(input: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    for (index, character) in input.char_indices() {
        if index < start {
            continue;
        }
        if is_line_break(character) {
            lines.push(input.get(start..index).unwrap_or(""));
            let mut next = index + character.len_utf8();
            if character == '\r' && input.as_bytes().get(next) == Some(&b'\n') {
                next += 1;
            }
            start = next;
        }
    }
    if start < input.len() {
        lines.push(input.get(start..).unwrap_or(""));
    }
    lines
}

/// Line-break characters recognised by Python `str.splitlines`.
fn is_line_break(character: char) -> bool {
    matches!(
        character,
        '\n' | '\r'
            | '\u{000b}'
            | '\u{000c}'
            | '\u{001c}'
            | '\u{001d}'
            | '\u{001e}'
            | '\u{0085}'
            | '\u{2028}'
            | '\u{2029}'
    )
}
