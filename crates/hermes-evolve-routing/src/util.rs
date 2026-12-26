//! Internal helpers that mirror the reference formatting and numeric rules.

use std::collections::BTreeMap;
use std::fmt;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Take};
use std::path::Path;

use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};

use crate::error::{Result, RoutingError};

/// Splits text on every line boundary that Python's `str.splitlines`
/// recognises, without producing a trailing empty line.
pub(crate) fn split_lines(input: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut skip = 0;
    for (index, character) in input.char_indices() {
        if index >= skip && is_line_break(character) {
            lines.push(&input[start..index]);
            let mut next = index + character.len_utf8();
            if character == '\r' && input[index + 1..].starts_with('\n') {
                next += 1;
                skip = next;
            }
            start = next;
        }
    }
    if start < input.len() {
        lines.push(&input[start..]);
    }
    lines
}

/// Reports whether a character ends a line for `str.splitlines` purposes.
fn is_line_break(character: char) -> bool {
    matches!(
        character,
        '\n' | '\r'
            | '\u{000B}'
            | '\u{000C}'
            | '\u{001C}'
            | '\u{001D}'
            | '\u{001E}'
            | '\u{0085}'
            | '\u{2028}'
            | '\u{2029}'
    )
}

/// Rounds to `places` decimals, half to even, matching Python's `round`.
pub(crate) fn round_places(value: f64, places: usize) -> f64 {
    if !value.is_finite() {
        return value;
    }
    let text = format!("{value:.places$}");
    text.parse().unwrap_or(value)
}

/// Converts a ratio of counts to a float.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn ratio(numerator: usize, denominator: usize) -> f64 {
    numerator as f64 / denominator as f64
}

/// Converts an unsigned count to a float.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn u64_to_f64(value: u64) -> f64 {
    value as f64
}

/// Converts a length or index to a float.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn usize_to_f64(value: usize) -> f64 {
    value as f64
}

/// Renders a string the way Python's `repr` formats ordinary identifiers.
pub(crate) fn python_repr(value: &str) -> String {
    let quote = if value.contains('\'') && !value.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::new();
    out.push(quote);
    for character in value.chars() {
        match character {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            character if character == quote => {
                out.push('\\');
                out.push(character);
            }
            character if u32::from(character) < 0x20 || character == '\u{7f}' => {
                let _ = write!(out, "\\x{:02x}", u32::from(character));
            }
            character => out.push(character),
        }
    }
    out.push(quote);
    out
}

/// Renders a list of strings the way Python's `repr` formats a list.
pub(crate) fn python_list_repr(values: &[String]) -> String {
    let items: Vec<String> = values.iter().map(|value| python_repr(value)).collect();
    format!("[{}]", items.join(", "))
}

/// Renders a map of string lists the way Python's `repr` formats a dict.
pub(crate) fn python_dict_lists_repr(map: &BTreeMap<String, Vec<String>>) -> String {
    let entries: Vec<String> = map
        .iter()
        .map(|(key, values)| {
            let rendered: Vec<String> = values.iter().map(|value| python_repr(value)).collect();
            format!("{}: [{}]", python_repr(key), rendered.join(", "))
        })
        .collect();
    format!("{{{}}}", entries.join(", "))
}

/// Encodes a string as a JSON string literal using Python's escaping rules.
///
/// When `ascii_only` is true, non-ASCII code points are emitted as `\uXXXX`
/// escapes with surrogate pairs for astral characters; otherwise they stay
/// verbatim.
pub(crate) fn json_string(text: &str, ascii_only: bool) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for character in text.chars() {
        let code = u32::from(character);
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ if code < 0x20 => {
                let _ = write!(out, "\\u{code:04x}");
            }
            _ if ascii_only && code > 0x7e => {
                if code <= 0xffff {
                    let _ = write!(out, "\\u{code:04x}");
                } else {
                    let astral = code - 0x10000;
                    let high = 0xd800 + (astral >> 10);
                    let low = 0xdc00 + (astral & 0x3ff);
                    let _ = write!(out, "\\u{high:04x}\\u{low:04x}");
                }
            }
            _ => out.push(character),
        }
    }
    out.push('"');
    out
}

/// Splits a lowercased string into ASCII alphanumeric runs.
pub(crate) fn ascii_words(lower: &str) -> Vec<&str> {
    lower
        .split(|character: char| !(character.is_ascii_lowercase() || character.is_ascii_digit()))
        .filter(|part| !part.is_empty())
        .collect()
}

/// Moves a finite float one representable step toward positive infinity.
#[allow(clippy::float_cmp)]
pub(crate) fn next_toward_positive_infinity(value: f64) -> f64 {
    if value.is_nan() || value == f64::INFINITY {
        return value;
    }
    if value == 0.0 {
        return f64::from_bits(1);
    }
    if value > 0.0 {
        f64::from_bits(value.to_bits() + 1)
    } else {
        f64::from_bits(value.to_bits() - 1)
    }
}

/// Applies Python truthiness to a JSON value.
#[allow(clippy::float_cmp)]
pub(crate) fn python_truthy_json(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|float| float != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// Converts a JSON scalar to the text Python's `str()` would produce.
pub(crate) fn python_str_json(value: &Value) -> String {
    match value {
        Value::Null => "None".to_owned(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Number(number) if number.is_f64() => normalize_float_exponent(&number.to_string()),
        Value::Number(number) => number.to_string(),
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// Normalizes scientific-notation exponent padding for Python text parity.
///
/// A single exponent digit gains an explicit sign and a leading zero, so
/// `1e-7` becomes `1e-07` and `1e7` becomes `1e+07`. Plain decimal text is
/// returned unchanged.
pub(crate) fn normalize_float_exponent(text: &str) -> String {
    let Some((mantissa, exponent)) = text.split_once(['e', 'E']) else {
        return text.to_owned();
    };
    let (sign, digits) = if let Some(rest) = exponent.strip_prefix('-') {
        ("-", rest)
    } else if let Some(rest) = exponent.strip_prefix('+') {
        ("+", rest)
    } else {
        ("+", exponent)
    };
    if digits.len() == 1 && digits.bytes().all(|byte| byte.is_ascii_digit()) {
        format!("{mantissa}e{sign}0{digits}")
    } else {
        text.to_owned()
    }
}

/// Serializes a value and collects its top-level object entries.
pub(crate) fn value_map<T: Serialize>(value: &T) -> BTreeMap<String, Value> {
    match serde_json::to_value(value) {
        Ok(Value::Object(map)) => map.into_iter().collect(),
        _ => BTreeMap::new(),
    }
}

/// Converts a count to a JSON number.
pub(crate) fn count_value(value: usize) -> Value {
    u64::try_from(value).map_or(Value::Null, Value::from)
}

/// Reports whether a byte is an ASCII lowercase letter or digit.
pub(crate) fn is_word_byte(byte: u8) -> bool {
    byte.is_ascii_lowercase() || byte.is_ascii_digit()
}

/// Opens a file and wraps it in a reader capped at `max_file_bytes + 1`.
///
/// The shared no-follow open refuses symlinked paths and non-regular files
/// before any byte is read, and `O_NONBLOCK` on Unix keeps a hostile FIFO from
/// blocking the open, so the byte cap is the only remaining bound to enforce.
fn open_bounded(path: &Path, max_file_bytes: usize) -> Result<BufReader<Take<File>>> {
    let file = hermes_evolve_core::fs::open_regular_readonly_no_follow(path)?;
    let metadata = file.metadata()?;
    let limit = u64::try_from(max_file_bytes).unwrap_or(u64::MAX);
    if metadata.len() > limit {
        return Err(RoutingError::Value(format!(
            "{}: file exceeds {max_file_bytes} bytes",
            path.display()
        )));
    }
    Ok(BufReader::new(file.take(limit.saturating_add(1))))
}

/// Reads a UTF-8 file with a hard byte cap before decoding.
pub(crate) fn read_bounded_text(path: &Path, max_file_bytes: usize) -> Result<String> {
    let mut reader = open_bounded(path, max_file_bytes)?;
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes)?;
    if bytes.len() > max_file_bytes {
        return Err(RoutingError::Value(format!(
            "{}: file exceeds {max_file_bytes} bytes",
            path.display()
        )));
    }
    String::from_utf8(bytes)
        .map_err(|error| RoutingError::Value(format!("{}: invalid UTF-8: {error}", path.display())))
}

/// Removes one line terminator from a line buffer.
fn strip_line_terminator(line: &[u8]) -> &[u8] {
    let mut end = line.len();
    if end > 0 && line[end - 1] == b'\n' {
        end -= 1;
    }
    if end > 0 && line[end - 1] == b'\r' {
        end -= 1;
    }
    &line[..end]
}

/// Streams a UTF-8 file line by line under byte, line, and row caps.
///
/// Every physical line counts toward `max_rows`; blank lines are only passed
/// to `visit` when `skip_blank` is false. The one-based line number is passed
/// with each visited line, and the number of physical lines is returned.
pub(crate) fn read_bounded_lines<F>(
    path: &Path,
    max_file_bytes: usize,
    max_line_bytes: usize,
    max_rows: usize,
    skip_blank: bool,
    mut visit: F,
) -> Result<usize>
where
    F: FnMut(usize, &str) -> Result<()>,
{
    let mut reader = open_bounded(path, max_file_bytes)?;
    let mut line = Vec::new();
    let mut line_number = 0usize;
    let mut rows = 0usize;
    let mut total_bytes = 0usize;
    loop {
        line.clear();
        let mut saw_bytes = false;
        loop {
            let chunk = reader.fill_buf()?;
            if chunk.is_empty() {
                break;
            }
            saw_bytes = true;
            let newline = chunk.iter().position(|&byte| byte == b'\n');
            let take_len = newline.map_or(chunk.len(), |index| index + 1);
            total_bytes = total_bytes.saturating_add(take_len);
            if total_bytes > max_file_bytes {
                return Err(RoutingError::Value(format!(
                    "{}: file exceeds {max_file_bytes} bytes",
                    path.display()
                )));
            }
            if line.len().saturating_add(take_len) > max_line_bytes.saturating_add(2) {
                return Err(RoutingError::Value(format!(
                    "{}:{}: line exceeds {max_line_bytes} bytes",
                    path.display(),
                    line_number + 1
                )));
            }
            line.extend_from_slice(&chunk[..take_len]);
            reader.consume(take_len);
            if newline.is_some() {
                break;
            }
        }
        if !saw_bytes {
            break;
        }
        line_number += 1;
        let content = strip_line_terminator(&line);
        if content.len() > max_line_bytes {
            return Err(RoutingError::Value(format!(
                "{}:{line_number}: line exceeds {max_line_bytes} bytes",
                path.display()
            )));
        }
        let text = std::str::from_utf8(content).map_err(|error| {
            RoutingError::Value(format!(
                "{}:{line_number}: invalid UTF-8: {error}",
                path.display()
            ))
        })?;
        rows = rows.saturating_add(1);
        if rows > max_rows {
            return Err(RoutingError::Value(format!(
                "{}: row count exceeds {max_rows}",
                path.display()
            )));
        }
        if skip_blank && text.trim().is_empty() {
            continue;
        }
        visit(line_number, text)?;
    }
    Ok(rows)
}

/// Parses one JSON value while rejecting duplicate object keys at any depth.
pub(crate) fn parse_unique_json(raw: &str) -> Result<Value> {
    match serde_json::from_str::<UniqueValue>(raw) {
        Ok(UniqueValue(value)) => Ok(value),
        Err(error) => {
            let message = error.to_string();
            if message.starts_with("duplicate JSON key") {
                Err(RoutingError::Value("duplicate JSON key".to_owned()))
            } else {
                Err(RoutingError::Json(error))
            }
        }
    }
}

/// JSON value wrapper whose visitor rejects duplicate object keys.
struct UniqueValue(Value);

impl<'de> Deserialize<'de> for UniqueValue {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(UniqueVisitor)
    }
}

/// Visitor that builds JSON values with unique object keys.
struct UniqueVisitor;

impl<'de> Visitor<'de> for UniqueVisitor {
    type Value = UniqueValue;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON value with unique object keys")
    }

    fn visit_bool<E>(self, value: bool) -> std::result::Result<Self::Value, E> {
        Ok(UniqueValue(Value::Bool(value)))
    }

    fn visit_i64<E>(self, value: i64) -> std::result::Result<Self::Value, E> {
        Ok(UniqueValue(Value::Number(value.into())))
    }

    fn visit_u64<E>(self, value: u64) -> std::result::Result<Self::Value, E> {
        Ok(UniqueValue(Value::Number(value.into())))
    }

    fn visit_f64<E>(self, value: f64) -> std::result::Result<Self::Value, E> {
        Ok(UniqueValue(
            serde_json::Number::from_f64(value).map_or(Value::Null, Value::Number),
        ))
    }

    fn visit_str<E>(self, value: &str) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(UniqueValue(Value::String(value.to_owned())))
    }

    fn visit_string<E>(self, value: String) -> std::result::Result<Self::Value, E> {
        Ok(UniqueValue(Value::String(value)))
    }

    fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
        Ok(UniqueValue(Value::Null))
    }

    fn visit_seq<A>(self, mut sequence: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut values = Vec::new();
        while let Some(UniqueValue(value)) = sequence.next_element::<UniqueValue>()? {
            values.push(value);
        }
        Ok(UniqueValue(Value::Array(values)))
    }

    fn visit_map<A>(self, mut access: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut object = Map::new();
        while let Some(key) = access.next_key::<String>()? {
            if object.contains_key(&key) {
                return Err(de::Error::custom("duplicate JSON key"));
            }
            let UniqueValue(value) = access.next_value::<UniqueValue>()?;
            object.insert(key, value);
        }
        Ok(UniqueValue(Value::Object(object)))
    }
}
