//! Deterministic JSON encoding and floating-point text formatting.

use std::fmt::Write as _;
use std::num::FpCategory;

use serde_json::Value;

use crate::error::{ReportError, Result};

/// Maximum nesting depth accepted while encoding a JSON value.
const MAX_JSON_DEPTH: usize = 128;

/// Format a finite float the way the reference runtime's `repr` does.
///
/// Fixed notation is used for decimal exponents from `-4` through `15`, and
/// scientific notation with a signed two-digit exponent outside that range.
pub(crate) fn format_float(value: f64) -> Result<String> {
    if !value.is_finite() {
        return Err(ReportError::Value("non-finite float".to_owned()));
    }
    if matches!(value.classify(), FpCategory::Zero) {
        return Ok(if value.is_sign_negative() {
            "-0.0".to_owned()
        } else {
            "0.0".to_owned()
        });
    }
    let negative = value.is_sign_negative();
    let magnitude = value.abs();
    let scientific = format!("{magnitude:e}");
    let Some((mantissa, exponent_text)) = scientific.split_once('e') else {
        return Err(ReportError::Value("unable to format float".to_owned()));
    };
    let exponent = exponent_text
        .parse::<i32>()
        .map_err(|_| ReportError::Value("unable to format float".to_owned()))?;
    let mut digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    while digits.len() > 1 && digits.ends_with('0') {
        digits.pop();
    }
    if digits.is_empty() {
        return Err(ReportError::Value("unable to format float".to_owned()));
    }
    let decpt = i64::from(exponent)
        .checked_add(1)
        .ok_or_else(|| ReportError::Value("unable to format float".to_owned()))?;
    let body = if decpt <= -4 || decpt > 16 {
        format_scientific(&digits, decpt)?
    } else if decpt <= 0 {
        let zeros = usize::try_from(decpt.unsigned_abs())
            .map_err(|_| ReportError::Value("unable to format float".to_owned()))?;
        let mut text = String::from("0.");
        text.push_str(&"0".repeat(zeros));
        text.push_str(&digits);
        text
    } else {
        format_fixed(&digits, decpt)?
    };
    if negative {
        Ok(format!("-{body}"))
    } else {
        Ok(body)
    }
}

/// Format significant digits in scientific notation for a decimal point.
fn format_scientific(digits: &str, decpt: i64) -> Result<String> {
    let first = digits
        .get(..1)
        .ok_or_else(|| ReportError::Value("unable to format float".to_owned()))?;
    let mut text = String::from(first);
    if let Some(rest) = digits.get(1..)
        && !rest.is_empty()
    {
        text.push('.');
        text.push_str(rest);
    }
    text.push('e');
    let exponent = decpt
        .checked_sub(1)
        .ok_or_else(|| ReportError::Value("unable to format float".to_owned()))?;
    if exponent < 0 {
        text.push('-');
    } else {
        text.push('+');
    }
    let magnitude = exponent.unsigned_abs();
    if magnitude < 10 {
        text.push('0');
    }
    let _ = write!(text, "{magnitude}");
    Ok(text)
}

/// Format significant digits in fixed notation for a positive decimal point.
fn format_fixed(digits: &str, decpt: i64) -> Result<String> {
    let point = usize::try_from(decpt)
        .map_err(|_| ReportError::Value("unable to format float".to_owned()))?;
    if point >= digits.len() {
        let padding = point
            .checked_sub(digits.len())
            .ok_or_else(|| ReportError::Value("unable to format float".to_owned()))?;
        Ok(format!("{digits}{}.0", "0".repeat(padding)))
    } else {
        let (whole, fraction) = digits
            .split_at_checked(point)
            .ok_or_else(|| ReportError::Value("unable to format float".to_owned()))?;
        Ok(format!("{whole}.{fraction}"))
    }
}

/// Encode a JSON string with ASCII-only output and lowercase escapes.
fn write_json_string(input: &str, output: &mut String) {
    output.push('"');
    for character in input.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\u{08}' => output.push_str("\\b"),
            '\u{0c}' => output.push_str("\\f"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            other => {
                let code = u32::from(other);
                if (0x20..0x7f).contains(&code) {
                    output.push(other);
                } else {
                    write_unicode_escape(other, output);
                }
            }
        }
    }
    output.push('"');
}

/// Append one Unicode escape or surrogate pair for a non-ASCII character.
fn write_unicode_escape(character: char, output: &mut String) {
    let code = u32::from(character);
    if code <= 0xffff {
        let _ = write!(output, "\\u{code:04x}");
    } else {
        let mut buffer = [0_u16; 2];
        for unit in character.encode_utf16(&mut buffer) {
            let _ = write!(output, "\\u{:04x}", u32::from(*unit));
        }
    }
}

/// Render a JSON value with two-space indentation, sorted object keys, and a
/// trailing newline.
pub(crate) fn to_pretty_line(value: &Value) -> Result<String> {
    let mut output = String::new();
    write_value(value, 0, &mut output)?;
    output.push('\n');
    Ok(output)
}

/// Render a JSON value with two-space indentation and sorted object keys.
pub(crate) fn to_pretty_string(value: &Value) -> Result<String> {
    let mut output = String::new();
    write_value(value, 0, &mut output)?;
    Ok(output)
}

/// Write one JSON value at the given nesting depth.
fn write_value(value: &Value, depth: usize, output: &mut String) -> Result<()> {
    if depth > MAX_JSON_DEPTH {
        return Err(ReportError::Value("json nesting exceeds limit".to_owned()));
    }
    match value {
        Value::Null => output.push_str("null"),
        Value::Bool(flag) => output.push_str(if *flag { "true" } else { "false" }),
        Value::Number(number) => write_number(number, output)?,
        Value::String(text) => write_json_string(text, output),
        Value::Array(items) => write_array(items, depth, output)?,
        Value::Object(object) => write_object(object, depth, output)?,
    }
    Ok(())
}

/// Write a JSON number, using reference float formatting for decimals.
fn write_number(number: &serde_json::Number, output: &mut String) -> Result<()> {
    if let Some(value) = number.as_i64() {
        let _ = write!(output, "{value}");
        return Ok(());
    }
    if let Some(value) = number.as_u64() {
        let _ = write!(output, "{value}");
        return Ok(());
    }
    if let Some(value) = number.as_f64() {
        output.push_str(&format_float(value)?);
        return Ok(());
    }
    Err(ReportError::Value("unsupported json number".to_owned()))
}

/// Write a JSON array with one element per line.
fn write_array(items: &[Value], depth: usize, output: &mut String) -> Result<()> {
    if items.is_empty() {
        output.push_str("[]");
        return Ok(());
    }
    output.push_str("[\n");
    let child_depth = depth
        .checked_add(1)
        .ok_or_else(|| ReportError::Value("json depth overflow".to_owned()))?;
    for (index, element) in items.iter().enumerate() {
        push_indent(output, child_depth);
        write_value(element, child_depth, output)?;
        if index.checked_add(1).is_some_and(|next| next < items.len()) {
            output.push(',');
        }
        output.push('\n');
    }
    push_indent(output, depth);
    output.push(']');
    Ok(())
}

/// Write a JSON object with sorted keys and one entry per line.
fn write_object(
    object: &serde_json::Map<String, Value>,
    depth: usize,
    output: &mut String,
) -> Result<()> {
    if object.is_empty() {
        output.push_str("{}");
        return Ok(());
    }
    output.push_str("{\n");
    let child_depth = depth
        .checked_add(1)
        .ok_or_else(|| ReportError::Value("json depth overflow".to_owned()))?;
    let mut entries: Vec<(&String, &Value)> = object.iter().collect();
    entries.sort_unstable_by_key(|(key, _)| *key);
    let last_index = entries.len().saturating_sub(1);
    for (index, (key, value)) in entries.into_iter().enumerate() {
        push_indent(output, child_depth);
        write_json_string(key, output);
        output.push_str(": ");
        write_value(value, child_depth, output)?;
        if index < last_index {
            output.push(',');
        }
        output.push('\n');
    }
    push_indent(output, depth);
    output.push('}');
    Ok(())
}

/// Push two spaces for each indentation level.
fn push_indent(output: &mut String, depth: usize) {
    for _ in 0..depth {
        output.push_str("  ");
    }
}
