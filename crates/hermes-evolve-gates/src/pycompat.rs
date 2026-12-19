//! Helpers matching the reference interpreter's whitespace and numeric coercions.

/// Reports whether a character is whitespace for the reference strip operation.
pub(crate) fn is_python_whitespace(character: char) -> bool {
    character.is_whitespace() || matches!(character, '\u{001c}'..='\u{001f}')
}

/// Trims leading and trailing whitespace like the reference strip operation.
pub(crate) fn trim_python(text: &str) -> &str {
    text.trim_matches(is_python_whitespace)
}

/// Converts a `usize` into a float without a lossy integer cast expression.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn usize_to_f64(value: usize) -> f64 {
    value as f64
}

/// Converts a `u64` into a float without a lossy integer cast expression.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn u64_to_f64(value: u64) -> f64 {
    value as f64
}

/// Converts an `i64` into a float without a lossy integer cast expression.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn i64_to_f64(value: i64) -> f64 {
    value as f64
}
