//! Shared formatting, rounding, and exact-mean helpers.

use std::cmp::Ordering;
use std::fmt::Write as _;

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use serde_json::Value;

/// Reports whether a character is whitespace under Python's `str.isspace`.
pub(crate) fn is_py_whitespace(character: char) -> bool {
    character.is_whitespace()
        || matches!(character, '\u{001c}' | '\u{001d}' | '\u{001e}' | '\u{001f}')
}

/// Strips Python whitespace from both ends of a string.
///
/// Python treats `U+001C..=U+001F` as whitespace in addition to the Unicode
/// whitespace recognised by Rust, so `trim_py` covers both sets.
pub(crate) fn trim_py(s: &str) -> &str {
    let is_whitespace =
        |character: char| character.is_whitespace() || matches!(character, '\u{001c}'..='\u{001f}');
    let start = s
        .char_indices()
        .find(|(_, character)| !is_whitespace(*character))
        .map_or(s.len(), |(index, _)| index);
    let mut end = start;
    for (index, character) in s[start..].char_indices() {
        if !is_whitespace(character) {
            end = start + index + character.len_utf8();
        }
    }
    &s[start..end]
}

/// Collapses whitespace runs and trims, matching `" ".join(text.split())`.
pub(crate) fn collapse_ws(text: &str) -> String {
    text.split(is_py_whitespace)
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Renders a string like Python's `repr`.
pub(crate) fn python_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for character in text.chars() {
        match character {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            character if character == quote => {
                out.push('\\');
                out.push(character);
            }
            character if character.is_control() => {
                let code = u32::from(character);
                if code <= 0xff {
                    let _ = write!(out, "\\x{code:02x}");
                } else {
                    let _ = write!(out, "\\u{code:04x}");
                }
            }
            character => out.push(character),
        }
    }
    out.push(quote);
    out
}

/// Renders a JSON value the way Python's `str` renders the decoded value.
pub(crate) fn py_value_str(value: &Value) -> String {
    match value {
        Value::Null => "None".to_owned(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => text.clone(),
        Value::Array(_) | Value::Object(_) => py_value_repr(value),
    }
}

/// Renders a JSON value the way Python's `repr` renders the decoded value.
pub(crate) fn py_value_repr(value: &Value) -> String {
    match value {
        Value::String(text) => python_repr(text),
        Value::Array(items) => {
            let rendered: Vec<String> = items.iter().map(py_value_repr).collect();
            format!("[{}]", rendered.join(", "))
        }
        Value::Object(map) => {
            let rendered: Vec<String> = map
                .iter()
                .map(|(key, item)| format!("{}: {}", python_repr(key), py_value_repr(item)))
                .collect();
            format!("{{{}}}", rendered.join(", "))
        }
        other => py_value_str(other),
    }
}

/// Formats a finite float using Python's shortest `str` conventions.
pub(crate) fn py_float_str(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value.is_sign_negative() {
            "-inf".to_owned()
        } else {
            "inf".to_owned()
        };
    }
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0".to_owned()
        } else {
            "0.0".to_owned()
        };
    }
    let rendered = format!("{value}");
    if rendered.contains('.') || rendered.contains('e') || rendered.contains('E') {
        rendered
    } else {
        format!("{rendered}.0")
    }
}

/// Exact power of ten as an arbitrary-precision integer.
fn power_of_ten(exponent: u32) -> BigInt {
    BigInt::from(10_u32).pow(exponent)
}

/// Rounds a finite float to `precision` decimal places half-to-even,
/// returning the scaled integer result.
fn rounded_scaled(value: f64, precision: usize) -> Option<BigInt> {
    if !value.is_finite() {
        return None;
    }
    let ratio = BigRational::from_float(value)?;
    let exponent = u32::try_from(precision).ok()?;
    let scale = BigRational::from_integer(power_of_ten(exponent));
    let scaled = ratio * scale;
    let numer = scaled.numer();
    let denom = scaled.denom();
    let floor = numer.div_floor(denom);
    let product: BigInt = &floor * denom;
    let remainder: BigInt = numer.clone() - product;
    let twice: BigInt = remainder * BigInt::from(2_u32);
    let rounded = match twice.cmp(denom) {
        Ordering::Greater => floor + BigInt::from(1_u32),
        Ordering::Less => floor,
        Ordering::Equal => {
            if floor.is_even() {
                floor
            } else {
                floor + BigInt::from(1_u32)
            }
        }
    };
    Some(rounded)
}

/// Rounds a float to decimal places with Python's half-to-even behaviour.
pub(crate) fn py_round(value: f64, digits: usize) -> f64 {
    if !value.is_finite() {
        return value;
    }
    let Some(scaled) = rounded_scaled(value, digits) else {
        return value;
    };
    let Ok(exponent) = u32::try_from(digits) else {
        return value;
    };
    let scale = power_of_ten(exponent);
    BigRational::new(scaled, scale).to_f64().unwrap_or(value)
}

/// Formats a float with fixed decimal places and Python's half-to-even rounding.
pub(crate) fn py_format_fixed(value: f64, precision: usize) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value.is_sign_negative() {
            "-inf".to_owned()
        } else {
            "inf".to_owned()
        };
    }
    let Some(scaled) = rounded_scaled(value, precision) else {
        return py_float_str(value);
    };
    let negative = scaled.is_negative() || (scaled.is_zero() && value.is_sign_negative());
    let digits = scaled.abs().to_string();
    let body = if precision == 0 {
        digits
    } else if digits.len() <= precision {
        format!("0.{}{}", "0".repeat(precision - digits.len()), digits)
    } else {
        let split = digits.len() - precision;
        format!("{}.{}", &digits[..split], &digits[split..])
    };
    if negative { format!("-{body}") } else { body }
}

/// Parses a decimal integer the way Python's `int` parses a string.
pub(crate) fn parse_py_int(text: &str) -> Option<i64> {
    let trimmed = trim_py(text);
    let (negative, rest) = if let Some(tail) = trimmed.strip_prefix('-') {
        (true, tail)
    } else if let Some(tail) = trimmed.strip_prefix('+') {
        (false, tail)
    } else {
        (false, trimmed)
    };
    let characters: Vec<char> = rest.chars().collect();
    if characters.is_empty() {
        return None;
    }
    for (index, character) in characters.iter().enumerate() {
        if *character == '_' {
            if index == 0
                || index + 1 == characters.len()
                || characters.get(index.wrapping_sub(1)) == Some(&'_')
            {
                return None;
            }
        } else if !character.is_ascii_digit() {
            return None;
        }
    }
    let digits: String = characters
        .into_iter()
        .filter(|character| *character != '_')
        .collect();
    let magnitude: i64 = digits.parse().ok()?;
    if negative {
        magnitude.checked_neg()
    } else {
        Some(magnitude)
    }
}

/// Parses a float the way Python's `float` parses a string.
pub(crate) fn parse_py_float(text: &str) -> Option<f64> {
    let trimmed = trim_py(text);
    if trimmed.is_empty() {
        return None;
    }
    let characters: Vec<char> = trimmed.chars().collect();
    for (index, character) in characters.iter().enumerate() {
        if *character == '_'
            && (index == 0
                || index + 1 == characters.len()
                || characters.get(index.wrapping_sub(1)) == Some(&'_'))
        {
            return None;
        }
    }
    let cleaned: String = characters
        .into_iter()
        .filter(|character| *character != '_')
        .collect();
    match cleaned.to_ascii_lowercase().as_str() {
        "nan" | "+nan" | "-nan" => Some(f64::NAN),
        "inf" | "+inf" | "infinity" | "+infinity" => Some(f64::INFINITY),
        "-inf" | "-infinity" => Some(f64::NEG_INFINITY),
        _ => cleaned.parse::<f64>().ok(),
    }
}

/// Exact arithmetic mean matching Python's `statistics.mean` for finite floats.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn py_mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    if values.len() == 1 {
        return values[0];
    }
    if values.iter().any(|value| value.is_nan()) {
        return f64::NAN;
    }
    if values.iter().any(|value| value.is_infinite()) {
        let total: f64 = values.iter().copied().sum();
        return total / values.len() as f64;
    }
    let mut total = BigRational::zero();
    for value in values {
        if let Some(ratio) = BigRational::from_float(*value) {
            total += ratio;
        }
    }
    let count = BigRational::from_integer(BigInt::from(values.len()));
    (total / count).to_f64().unwrap_or(0.0)
}
