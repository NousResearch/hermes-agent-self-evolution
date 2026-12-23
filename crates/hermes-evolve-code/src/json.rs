//! Canonical JSON encoding matching the reference compact JSON digest rules.
//!
//! Integer-only values reuse the shared canonical encoder; finite floating
//! point numbers use the reference shortest round-trip text. Recursion is
//! bounded by an explicit depth limit.

use std::fmt::Write as _;

use hermes_evolve_core::digest::{canonical_json_value, sha256_hex};
use serde_json::{Map, Value};

use crate::{CodeError, Result};

/// Maximum nesting depth accepted while encoding a value.
const MAX_JSON_DEPTH: usize = 128;

/// Return the lowercase SHA-256 digest of the canonical encoding of `value`.
pub(crate) fn canonical_digest(value: &Value) -> Result<String> {
    let text = canonical_json(value)?;
    Ok(sha256_hex(text.as_bytes()))
}

/// Encode a JSON value with sorted object keys and compact separators.
pub(crate) fn canonical_json(value: &Value) -> Result<String> {
    let mut wrapper = Map::new();
    wrapper.insert("x".to_owned(), value.clone());
    match canonical_json_value(&Value::Object(wrapper)) {
        Ok(text) => match text
            .strip_prefix("{\"x\":")
            .and_then(|rest| rest.strip_suffix('}'))
        {
            Some(encoded) => Ok(encoded.to_owned()),
            None => Err(CodeError::Value(
                "canonical JSON encoding failed".to_owned(),
            )),
        },
        Err(hermes_evolve_core::EvolutionError::Value(message))
            if message == "Only integer JSON numbers supported" =>
        {
            let mut output = String::new();
            write_json(value, 0, &mut output)?;
            Ok(output)
        }
        Err(error) => Err(CodeError::Value(error.to_string())),
    }
}

/// Write a JSON value, including finite floating point numbers.
fn write_json(value: &Value, depth: usize, output: &mut String) -> Result<()> {
    if depth > MAX_JSON_DEPTH {
        return Err(CodeError::Value(
            "Maximum JSON nesting depth exceeded".to_owned(),
        ));
    }
    match value {
        Value::Null => output.push_str("null"),
        Value::Bool(true) => output.push_str("true"),
        Value::Bool(false) => output.push_str("false"),
        Value::Number(number) => write_number(number, output)?,
        Value::String(text) => write_json_string_ascii(text, output),
        Value::Array(items) => write_array(items, depth, output)?,
        Value::Object(map) => write_object(map, depth, output)?,
    }
    Ok(())
}

/// Write a JSON number exactly as the reference encoder would.
fn write_number(number: &serde_json::Number, output: &mut String) -> Result<()> {
    if let Some(unsigned) = number.as_u64() {
        output.push_str(&unsigned.to_string());
        return Ok(());
    }
    if let Some(signed) = number.as_i64() {
        output.push_str(&signed.to_string());
        return Ok(());
    }
    let Some(float) = number.as_f64() else {
        return Err(CodeError::Value(
            "Only integer JSON numbers supported".to_owned(),
        ));
    };
    if !float.is_finite() {
        return Err(CodeError::Value(
            "Out of range float values are not JSON compliant".to_owned(),
        ));
    }
    output.push_str(&python_float_repr(float));
    Ok(())
}

/// Write a JSON array with compact commas.
fn write_array(items: &[Value], depth: usize, output: &mut String) -> Result<()> {
    output.push('[');
    for (index, item) in items.iter().enumerate() {
        if index > 0 {
            output.push(',');
        }
        write_json(item, depth + 1, output)?;
    }
    output.push(']');
    Ok(())
}

/// Write a JSON object with sorted keys and compact separators.
fn write_object(map: &Map<String, Value>, depth: usize, output: &mut String) -> Result<()> {
    let mut entries: Vec<_> = map.iter().collect();
    entries.sort_unstable_by_key(|(key, _)| *key);
    output.push('{');
    for (index, (key, item)) in entries.into_iter().enumerate() {
        if index > 0 {
            output.push(',');
        }
        write_json_string_ascii(key, output);
        output.push(':');
        write_json(item, depth + 1, output)?;
    }
    output.push('}');
    Ok(())
}

/// Append a JSON string literal using ASCII-only escaping.
pub(crate) fn write_json_string_ascii(text: &str, output: &mut String) {
    output.push('"');
    for character in text.chars() {
        let code = u32::from(character);
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\u{08}' => output.push_str("\\b"),
            '\u{0c}' => output.push_str("\\f"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            _ if !(0x20..=0x7e).contains(&code) => {
                if code <= 0xffff {
                    let _ = write!(output, "\\u{code:04x}");
                } else {
                    let astral = code - 0x1_0000;
                    let high = 0xd800 + (astral >> 10);
                    let low = 0xdc00 + (astral & 0x3ff);
                    let _ = write!(output, "\\u{high:04x}\\u{low:04x}");
                }
            }
            _ => output.push(character),
        }
    }
    output.push('"');
}

/// Shortest round-trip decimal text for a float, matching the reference
/// formatting used by the compact JSON encoder.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::unreadable_literal
)]
pub(crate) fn python_float_repr(value: f64) -> String {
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
        if let Some(first) = digits.get(..1) {
            text.push_str(first);
        }
        if let Some(rest) = digits.get(1..)
            && !rest.is_empty()
        {
            text.push('.');
            text.push_str(rest);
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
        format!("0.{}{}", "0".repeat(decpt.unsigned_abs() as usize), digits)
    } else if decpt as usize >= digits.len() {
        format!("{}{}.0", digits, "0".repeat(decpt as usize - digits.len()))
    } else {
        format!(
            "{}.{}",
            &digits[..decpt as usize],
            &digits[decpt as usize..]
        )
    };
    if negative { format!("-{body}") } else { body }
}
