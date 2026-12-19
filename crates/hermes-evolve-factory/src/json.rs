//! Python-compatible JSON encoding, float formatting, and exact rounding.
//!
//! The canonical digest uses `json.dumps(..., sort_keys=True,
//! allow_nan=False, separators=(',', ':'))` semantics, while reports and
//! dataset files use the default and indented layouts of the reference
//! interpreter. Strings follow `ensure_ascii` exactly for both modes, and
//! numbers keep integers and floats distinct on the wire.

use std::cmp::Ordering;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use serde_json::{Map, Number, Value};

use crate::{FactoryError, Result};

/// A JSON value that preserves Python integer and float distinctions.
#[derive(Clone, Debug, PartialEq)]
pub enum PyJson {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// Arbitrary-precision integer.
    Int(i128),
    /// IEEE-754 double, including non-finite values when allowed.
    Float(f64),
    /// UTF-8 string.
    String(String),
    /// Ordered array.
    Array(Vec<PyJson>),
    /// Ordered object entries.
    Object(Vec<(String, PyJson)>),
}

impl PyJson {
    /// Build an object from borrowed key/value pairs in insertion order.
    pub fn object(entries: Vec<(&str, PyJson)>) -> Self {
        let entries = entries
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect();
        Self::Object(entries)
    }

    /// Convert a `serde_json` value into a Python JSON value.
    pub fn from_value(value: &Value) -> Self {
        match value {
            Value::Null => Self::Null,
            Value::Bool(value) => Self::Bool(*value),
            Value::Number(number) => {
                if let Some(value) = number.as_i64() {
                    Self::Int(i128::from(value))
                } else if let Some(value) = number.as_u64() {
                    Self::Int(i128::from(value))
                } else {
                    Self::Float(number.as_f64().unwrap_or(0.0))
                }
            }
            Value::String(value) => Self::String(value.clone()),
            Value::Array(values) => Self::Array(values.iter().map(Self::from_value).collect()),
            Value::Object(object) => Self::Object(
                object
                    .iter()
                    .map(|(key, value)| (key.clone(), Self::from_value(value)))
                    .collect(),
            ),
        }
    }

    /// Convert into a `serde_json` value when every number fits JSON.
    pub fn to_value(&self) -> Result<Value> {
        match self {
            Self::Null => Ok(Value::Null),
            Self::Bool(value) => Ok(Value::Bool(*value)),
            Self::Int(value) => {
                if let Ok(integer) = i64::try_from(*value) {
                    Ok(Value::Number(Number::from(integer)))
                } else if let Ok(integer) = u64::try_from(*value) {
                    Ok(Value::Number(Number::from(integer)))
                } else {
                    Err(FactoryError::Value(
                        "integer out of JSON number range".to_owned(),
                    ))
                }
            }
            Self::Float(value) => Number::from_f64(*value).map(Value::Number).ok_or_else(|| {
                FactoryError::Value("Out of range float values are not JSON compliant".to_owned())
            }),
            Self::String(value) => Ok(Value::String(value.clone())),
            Self::Array(values) => {
                let mut output = Vec::with_capacity(values.len());
                for value in values {
                    output.push(value.to_value()?);
                }
                Ok(Value::Array(output))
            }
            Self::Object(entries) => {
                let mut output = Map::new();
                for (key, value) in entries {
                    output.insert(key.clone(), value.to_value()?);
                }
                Ok(Value::Object(output))
            }
        }
    }

    /// Look up the first value for `key` in an object.
    pub fn get(&self, key: &str) -> Option<&PyJson> {
        match self {
            Self::Object(entries) => entries
                .iter()
                .find(|(name, _)| name.as_str() == key)
                .map(|(_, value)| value),
            _ => None,
        }
    }
}

/// Formatting options matching the reference `json.dumps` parameters.
#[derive(Clone, Copy, Debug)]
#[allow(clippy::struct_excessive_bools)]
pub struct DumpOptions {
    /// Escape all non-ASCII code points (Python `ensure_ascii`).
    pub ensure_ascii: bool,
    /// Sort object keys by code point (Python `sort_keys`).
    pub sort_keys: bool,
    /// One-space-per-level indentation when present.
    pub indent: Option<usize>,
    /// Compact separators `(',', ':')` when not indented.
    pub compact: bool,
    /// Emit `NaN`/`Infinity` instead of rejecting them.
    pub allow_nan: bool,
}

impl DumpOptions {
    /// Options used by the SHA-256 digest: sorted, compact, ASCII-only.
    pub fn digest() -> Self {
        Self {
            ensure_ascii: true,
            sort_keys: true,
            indent: None,
            compact: true,
            allow_nan: false,
        }
    }

    /// Default single-line `json.dumps` separators.
    pub fn python_default(ensure_ascii: bool) -> Self {
        Self {
            ensure_ascii,
            sort_keys: false,
            indent: None,
            compact: false,
            allow_nan: true,
        }
    }

    /// Indented `json.dumps(..., indent=N)` layout.
    pub fn python_indent(indent: usize, ensure_ascii: bool) -> Self {
        Self {
            ensure_ascii,
            sort_keys: false,
            indent: Some(indent),
            compact: false,
            allow_nan: true,
        }
    }
}

/// Encode a JSON value with Python `json.dumps` layout rules.
pub fn dump_python(value: &PyJson, options: &DumpOptions) -> Result<String> {
    let mut output = String::new();
    write_value(value, options, 0, &mut output)?;
    Ok(output)
}

/// Canonical compact string used by `digest`.
pub fn canonical_string(value: &PyJson) -> Result<String> {
    dump_python(value, &DumpOptions::digest())
}

/// SHA-256 digest of the canonical compact Python JSON encoding.
pub fn digest_pyjson(value: &PyJson) -> Result<String> {
    let raw = canonical_string(value)?;
    Ok(hermes_evolve_core::digest::sha256_str(&raw))
}

/// SHA-256 digest of a `serde_json` value using canonical Python JSON.
pub fn digest_value(value: &Value) -> Result<String> {
    digest_pyjson(&PyJson::from_value(value))
}

/// Compact Python JSON text for a `serde_json` value.
pub fn compact_value(value: &Value) -> Result<String> {
    canonical_string(&PyJson::from_value(value))
}

fn write_value(
    value: &PyJson,
    options: &DumpOptions,
    level: usize,
    output: &mut String,
) -> Result<()> {
    match value {
        PyJson::Null => output.push_str("null"),
        PyJson::Bool(value) => output.push_str(if *value { "true" } else { "false" }),
        PyJson::Int(value) => output.push_str(&value.to_string()),
        PyJson::Float(value) => write_float(*value, options.allow_nan, output)?,
        PyJson::String(value) => write_string(value, options.ensure_ascii, output),
        PyJson::Array(values) => {
            if values.is_empty() {
                output.push_str("[]");
                return Ok(());
            }
            output.push('[');
            for (index, value) in values.iter().enumerate() {
                if index > 0 {
                    output.push(',');
                    if options.indent.is_none() && !options.compact {
                        output.push(' ');
                    }
                }
                if let Some(indent) = options.indent {
                    output.push('\n');
                    push_indent(output, indent, level + 1);
                }
                write_value(value, options, level + 1, output)?;
            }
            if let Some(indent) = options.indent {
                output.push('\n');
                push_indent(output, indent, level);
            }
            output.push(']');
        }
        PyJson::Object(entries) => {
            if entries.is_empty() {
                output.push_str("{}");
                return Ok(());
            }
            let mut ordered: Vec<&(String, PyJson)> = entries.iter().collect();
            if options.sort_keys {
                ordered.sort_by(|left, right| left.0.cmp(&right.0));
            }
            output.push('{');
            for (index, (key, value)) in ordered.into_iter().enumerate() {
                if index > 0 {
                    output.push(',');
                    if options.indent.is_none() && !options.compact {
                        output.push(' ');
                    }
                }
                if let Some(indent) = options.indent {
                    output.push('\n');
                    push_indent(output, indent, level + 1);
                }
                write_string(key, options.ensure_ascii, output);
                output.push(':');
                if options.indent.is_some() || !options.compact {
                    output.push(' ');
                }
                write_value(value, options, level + 1, output)?;
            }
            if let Some(indent) = options.indent {
                output.push('\n');
                push_indent(output, indent, level);
            }
            output.push('}');
        }
    }
    Ok(())
}

fn push_indent(output: &mut String, indent: usize, level: usize) {
    for _ in 0..indent.saturating_mul(level) {
        output.push(' ');
    }
}

fn write_float(value: f64, allow_nan: bool, output: &mut String) -> Result<()> {
    if value.is_nan() {
        if allow_nan {
            output.push_str("NaN");
            return Ok(());
        }
        return Err(FactoryError::Value(
            "Out of range float values are not JSON compliant".to_owned(),
        ));
    }
    if value.is_infinite() {
        if allow_nan {
            output.push_str(if value < 0.0 { "-Infinity" } else { "Infinity" });
            return Ok(());
        }
        return Err(FactoryError::Value(
            "Out of range float values are not JSON compliant".to_owned(),
        ));
    }
    output.push_str(&repr_f64(value));
    Ok(())
}

fn write_string(value: &str, ensure_ascii: bool, output: &mut String) {
    output.push('"');
    for character in value.chars() {
        let scalar = u32::from(character);
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\u{08}' => output.push_str("\\b"),
            '\u{0c}' => output.push_str("\\f"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            character if character < ' ' => push_unicode_escape(scalar, output),
            _character if ensure_ascii && scalar >= 0x7f => {
                if scalar <= 0xffff {
                    push_unicode_escape(scalar, output);
                } else {
                    let offset = scalar - 0x1_0000;
                    let high = 0xd800 + (offset >> 10);
                    let low = 0xdc00 + (offset & 0x3ff);
                    push_unicode_escape(high, output);
                    push_unicode_escape(low, output);
                }
            }
            character => output.push(character),
        }
    }
    output.push('"');
}

fn push_unicode_escape(unit: u32, output: &mut String) {
    use std::fmt::Write as _;

    let _ = write!(output, "\\u{unit:04x}");
}

/// Shortest round-trip decimal formatting matching Python's `repr(float)`.
pub fn repr_f64(value: f64) -> String {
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
        text.push_str(&digits[..1]);
        if digits.len() > 1 {
            text.push('.');
            text.push_str(&digits[1..]);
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
        let zeros = usize::try_from(decpt.unsigned_abs()).unwrap_or(0);
        format!("0.{}{digits}", "0".repeat(zeros))
    } else {
        let decpt = usize::try_from(decpt).unwrap_or(digits.len());
        if decpt >= digits.len() {
            format!("{}{}.0", digits, "0".repeat(decpt - digits.len()))
        } else {
            format!("{}.{}", &digits[..decpt], &digits[decpt..])
        }
    };
    if negative { format!("-{body}") } else { body }
}

/// Python `repr(str)` for error messages.
pub fn repr_str(value: &str) -> String {
    let quote = if value.contains('\'') && !value.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut output = String::new();
    output.push(quote);
    for character in value.chars() {
        match character {
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            '\u{08}' => output.push_str("\\x08"),
            '\u{0c}' => output.push_str("\\x0c"),
            character if character == quote => {
                output.push('\\');
                output.push(character);
            }
            character if u32::from(character) < 0x20 || u32::from(character) == 0x7f => {
                use std::fmt::Write as _;

                let _ = write!(output, "\\x{:02x}", u32::from(character));
            }
            character => output.push(character),
        }
    }
    output.push(quote);
    output
}

/// Render a JSON value the way `str(value)` does for metadata fields.
pub fn python_str_value(value: &Value) -> String {
    match value {
        Value::Null => "None".to_owned(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Number(number) => {
            if let Some(value) = number.as_i64() {
                value.to_string()
            } else if let Some(value) = number.as_u64() {
                value.to_string()
            } else {
                number.as_f64().map_or_else(|| number.to_string(), repr_f64)
            }
        }
        Value::String(value) => value.clone(),
        other => other.to_string(),
    }
}

/// Python truthiness for JSON values.
pub fn truthy_value(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(number) => number.as_f64().is_some_and(|value| value != 0.0),
        Value::String(value) => !value.is_empty(),
        Value::Array(values) => !values.is_empty(),
        Value::Object(object) => !object.is_empty(),
    }
}

fn pow10_bigint(digits: u32) -> BigInt {
    let mut value = BigInt::one();
    for _ in 0..digits {
        value *= BigInt::from(10);
    }
    value
}

/// Round like Python's `round(float, digits)` using ties to even.
pub fn round_f64(value: f64, digits: u32) -> f64 {
    if !value.is_finite() || value == 0.0 {
        return value;
    }
    let Some(ratio) = BigRational::from_float(value) else {
        return value;
    };
    let scale = pow10_bigint(digits);
    let scaled_numer = ratio.numer().clone() * scale.clone();
    let scaled_denom = ratio.denom().clone();
    let negative = scaled_numer.is_negative();
    let abs_num = scaled_numer.abs();
    let quotient = abs_num.clone() / scaled_denom.clone();
    let remainder = abs_num % scaled_denom.clone();
    let twice = remainder * BigInt::from(2);
    let mut rounded = quotient.clone();
    match twice.cmp(&scaled_denom) {
        Ordering::Greater => rounded += BigInt::one(),
        Ordering::Equal => {
            if (quotient % BigInt::from(2)) != BigInt::zero() {
                rounded += BigInt::one();
            }
        }
        Ordering::Less => {}
    }
    if negative {
        rounded = -rounded;
    }
    let result = BigRational::new(rounded, scale).to_f64().unwrap_or(value);
    if result == 0.0 && value.is_sign_negative() {
        -0.0
    } else {
        result
    }
}

/// Python true division for integer numerators and denominators.
pub fn true_divide(numerator: i128, denominator: i128) -> f64 {
    if denominator == 0 {
        return f64::NAN;
    }
    BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
        .to_f64()
        .unwrap_or(0.0)
}

/// Python `statistics.mean` over integer/bool data: integral means stay ints.
pub fn mean_integral(total: i128, count: i128) -> PyJson {
    if count == 0 {
        return PyJson::Int(0);
    }
    if total % count == 0 {
        PyJson::Int(total / count)
    } else {
        PyJson::Float(true_divide(total, count))
    }
}
