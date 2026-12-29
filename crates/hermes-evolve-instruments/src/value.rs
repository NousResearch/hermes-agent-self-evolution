//! Small validated accessors for JSON-shaped instrument inputs.

use serde_json::{Map, Number, Value};

use crate::error::{InstrumentsError, Result};

/// Build a validation error with the provided reference text.
pub(crate) fn invalid<T>(message: &str) -> Result<T> {
    Err(InstrumentsError::Value(message.to_owned()))
}

/// Build an overflow error, failing closed on checked arithmetic.
pub(crate) fn overflow<T>() -> Result<T> {
    Err(InstrumentsError::Value(
        "integer arithmetic exceeds the supported range".to_owned(),
    ))
}

/// Return true when the character is whitespace for Python `str.isspace`.
pub(crate) fn is_py_whitespace(character: char) -> bool {
    character.is_whitespace() || matches!(character, '\u{001c}'..='\u{001f}')
}

/// Return true when `text` contains any non-whitespace character.
pub(crate) fn has_content(text: &str) -> bool {
    text.chars().any(|character| !is_py_whitespace(character))
}

/// Strip Python whitespace from both ends of `text`.
pub(crate) fn trim_py(text: &str) -> &str {
    text.trim_matches(is_py_whitespace)
}

/// Return true when `text` has no leading or trailing Python whitespace.
pub(crate) fn is_clean(text: &str) -> bool {
    trim_py(text) == text
}

/// Parse a JSON object view with the provided error message.
pub(crate) fn as_object<'a>(value: &'a Value, message: &str) -> Result<&'a Map<String, Value>> {
    value
        .as_object()
        .ok_or_else(|| InstrumentsError::Value(message.to_owned()))
}

/// Parse a JSON array view with the provided error message.
pub(crate) fn as_array<'a>(value: &'a Value, message: &str) -> Result<&'a [Value]> {
    value
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| InstrumentsError::Value(message.to_owned()))
}

/// Read a required object field with the provided error message.
pub(crate) fn field<'a>(
    object: &'a Map<String, Value>,
    key: &str,
    message: &str,
) -> Result<&'a Value> {
    object
        .get(key)
        .ok_or_else(|| InstrumentsError::Value(message.to_owned()))
}

/// Convert a JSON value to an exact nonnegative integer, rejecting booleans
/// and fractional numbers.
pub(crate) fn exact_u64(value: &Value, message: &str) -> Result<u64> {
    let Value::Number(number) = value else {
        return invalid(message);
    };
    if let Some(unsigned) = number.as_u64() {
        return Ok(unsigned);
    }
    if let Some(signed) = number.as_i64()
        && signed >= 0
        && let Ok(unsigned) = u64::try_from(signed)
    {
        return Ok(unsigned);
    }
    invalid(message)
}

/// Convert a JSON value to an exact signed integer, rejecting booleans and
/// fractional numbers.
pub(crate) fn exact_i64(value: &Value, message: &str) -> Result<i64> {
    let Value::Number(number) = value else {
        return invalid(message);
    };
    if let Some(signed) = number.as_i64() {
        return Ok(signed);
    }
    if let Some(unsigned) = number.as_u64()
        && let Ok(signed) = i64::try_from(unsigned)
    {
        return Ok(signed);
    }
    invalid(message)
}

/// Validate that a JSON value is a JSON boolean.
pub(crate) fn exact_bool(value: &Value, message: &str) -> Result<bool> {
    value
        .as_bool()
        .ok_or_else(|| InstrumentsError::Value(message.to_owned()))
}

/// Return true when `text` is a lowercase SHA-256 hexadecimal digest.
pub(crate) fn is_digest_str(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Validate a SHA-256 string field with the provided error message.
pub(crate) fn require_digest<'a>(value: &'a Value, message: &str) -> Result<&'a str> {
    let text = value
        .as_str()
        .ok_or_else(|| InstrumentsError::Value(message.to_owned()))?;
    if is_digest_str(text) {
        Ok(text)
    } else {
        invalid(message)
    }
}

/// Check that an object has exactly the named keys as a set.
pub(crate) fn keys_equal(object: &Map<String, Value>, expected: &[&str]) -> bool {
    object.len() == expected.len() && expected.iter().all(|key| object.contains_key(*key))
}

/// Check two objects have the same key set.
pub(crate) fn same_keys(left: &Map<String, Value>, right: &Map<String, Value>) -> bool {
    left.len() == right.len() && left.keys().all(|key| right.contains_key(key))
}

/// Convert an exact integer to a JSON number, failing closed on range overflow.
pub(crate) fn json_int(value: i128) -> Result<Value> {
    if let Ok(signed) = i64::try_from(value) {
        return Ok(Value::Number(Number::from(signed)));
    }
    if let Ok(unsigned) = u64::try_from(value) {
        return Ok(Value::Number(Number::from(unsigned)));
    }
    overflow()
}

/// Convert an unsigned total to a JSON number, failing closed on overflow.
pub(crate) fn json_uint(value: u128) -> Result<Value> {
    u64::try_from(value)
        .map(Number::from)
        .map(Value::Number)
        .map_err(|_| InstrumentsError::Value("value exceeds the supported range".to_owned()))
}

/// Convert a checked `usize` to a JSON number.
pub(crate) fn json_usize(value: usize) -> Result<Value> {
    u64::try_from(value)
        .map(Number::from)
        .map(Value::Number)
        .map_err(|_| InstrumentsError::Value("value exceeds the supported range".to_owned()))
}

/// Add two signed checked totals.
pub(crate) fn checked_add_i128(left: i128, right: i128) -> Result<i128> {
    left.checked_add(right).ok_or_else(|| {
        InstrumentsError::Value("integer arithmetic exceeds the supported range".to_owned())
    })
}

/// Multiply two signed checked totals.
pub(crate) fn checked_mul_i128(left: i128, right: i128) -> Result<i128> {
    left.checked_mul(right).ok_or_else(|| {
        InstrumentsError::Value("integer arithmetic exceeds the supported range".to_owned())
    })
}
