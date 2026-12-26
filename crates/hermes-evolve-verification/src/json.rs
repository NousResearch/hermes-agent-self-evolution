//! Strict JSON parsing and Python-compatible serialization helpers.

use std::fmt::Write as _;

use serde_json::{Map, Number, Value};

use crate::error::{Result, VerificationError};

/// Private marker key under which [`parse_decimal`] keeps an exact decimal lexeme.
///
/// Only the strict parser builds objects with this key, and it refuses the
/// key wherever source text carries it, whichever parser reads the text. A
/// marker therefore cannot be read from a document; [`decimal_lexeme`] honours
/// one only when its entry is exactly what the parser would have stored.
pub(crate) const DECIMAL_MARKER: &str = "__hermes_evolve_decimal__";
/// Maximum nesting depth accepted while parsing and serializing JSON documents.
pub const MAX_JSON_DEPTH: usize = 128;

/// How non-integer JSON numbers are represented in parsed values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NumberMode {
    /// Parse decimal literals as finite floating point numbers.
    Float,
    /// Preserve decimal literals as a private tagged object.
    Decimal,
}

/// Parse strict JSON with duplicate keys and the reserved decimal marker key
/// rejected and finite numbers required.
pub fn parse_unique(raw: &str) -> Result<Value> {
    parse_document(raw, NumberMode::Float)
}

/// Parse strict JSON, preserving non-integer lexemes for exact decimal checks.
///
/// The reserved decimal marker key is rejected like it is in [`parse_unique`].
pub fn parse_decimal(raw: &str) -> Result<Value> {
    parse_document(raw, NumberMode::Decimal)
}

fn parse_document(raw: &str, mode: NumberMode) -> Result<Value> {
    let mut parser = Parser {
        bytes: raw.as_bytes(),
        source: raw,
        pos: 0,
        mode,
    };
    parser.skip_ws();
    let value = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(VerificationError::Parse("trailing JSON content".to_owned()));
    }
    Ok(value)
}

struct Parser<'a> {
    bytes: &'a [u8],
    source: &'a str,
    pos: usize,
    mode: NumberMode,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn error<T>(&self, message: &str) -> Result<T> {
        Err(VerificationError::Parse(format!(
            "invalid JSON at byte {}: {message}",
            self.pos
        )))
    }

    fn expect(&mut self, byte: u8) -> Result<()> {
        if self.peek() == Some(byte) {
            self.pos += 1;
            Ok(())
        } else {
            self.error("unexpected token")
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<Value> {
        if depth > MAX_JSON_DEPTH {
            return self.error("nesting too deep");
        }
        match self.peek() {
            Some(b'{') => self.parse_object(depth),
            Some(b'[') => self.parse_array(depth),
            Some(b'"') => self.parse_string().map(Value::String),
            Some(b't') => self.parse_literal("true", Value::Bool(true)),
            Some(b'f') => self.parse_literal("false", Value::Bool(false)),
            Some(b'n') => self.parse_literal("null", Value::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            _ => self.error("expected a JSON value"),
        }
    }

    fn parse_literal(&mut self, literal: &str, value: Value) -> Result<Value> {
        if self.source[self.pos..].starts_with(literal) {
            self.pos += literal.len();
            Ok(value)
        } else {
            self.error("invalid literal")
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<Value> {
        self.expect(b'{')?;
        self.skip_ws();
        let mut object = Map::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Value::Object(object));
        }
        loop {
            if self.peek() != Some(b'"') {
                return self.error("expected a string key");
            }
            let key = self.parse_string()?;
            // Refused in both modes: a marker found in a value can then only
            // be one this parser built for a number literal.
            if key == DECIMAL_MARKER {
                return Err(VerificationError::Value(
                    "reserved decimal marker key".to_owned(),
                ));
            }
            if object.contains_key(&key) {
                return self.error("duplicate JSON key");
            }
            self.skip_ws();
            self.expect(b':')?;
            self.skip_ws();
            let value = self.parse_value(depth + 1)?;
            object.insert(key, value);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Value::Object(object));
                }
                _ => return self.error("expected ',' or '}'"),
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<Value> {
        self.expect(b'[')?;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Value::Array(items));
        }
        loop {
            let value = self.parse_value(depth + 1)?;
            items.push(value);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Value::Array(items));
                }
                _ => return self.error("expected ',' or ']'"),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String> {
        self.expect(b'"')?;
        let mut output = String::new();
        loop {
            let Some(byte) = self.peek() else {
                return self.error("unterminated string");
            };
            match byte {
                b'"' => {
                    self.pos += 1;
                    return Ok(output);
                }
                b'\\' => {
                    self.pos += 1;
                    self.parse_escape(&mut output)?;
                }
                0x00..=0x1f => return self.error("control character in string"),
                _ => {
                    let Some(character) = self.source[self.pos..].chars().next() else {
                        return self.error("invalid string");
                    };
                    output.push(character);
                    self.pos += character.len_utf8();
                }
            }
        }
    }

    fn parse_escape(&mut self, output: &mut String) -> Result<()> {
        let Some(byte) = self.peek() else {
            return self.error("unterminated escape");
        };
        self.pos += 1;
        match byte {
            b'"' => output.push('"'),
            b'\\' => output.push('\\'),
            b'/' => output.push('/'),
            b'b' => output.push('\u{08}'),
            b'f' => output.push('\u{0c}'),
            b'n' => output.push('\n'),
            b'r' => output.push('\r'),
            b't' => output.push('\t'),
            b'u' => {
                let first = self.parse_hex_quad()?;
                let code = if (0xd800..=0xdbff).contains(&first) {
                    if self.source[self.pos..].starts_with("\\u") {
                        self.pos += 2;
                        let second = self.parse_hex_quad()?;
                        if !(0xdc00..=0xdfff).contains(&second) {
                            return self.error("invalid surrogate pair");
                        }
                        let high = u32::from(first - 0xd800);
                        let low = u32::from(second - 0xdc00);
                        0x1_0000 + (high << 10) + low
                    } else {
                        return self.error("invalid surrogate pair");
                    }
                } else {
                    u32::from(first)
                };
                let Some(character) = char::from_u32(code) else {
                    return self.error("invalid Unicode escape");
                };
                output.push(character);
            }
            _ => return self.error("invalid escape"),
        }
        Ok(())
    }

    fn parse_hex_quad(&mut self) -> Result<u16> {
        if self.pos + 4 > self.bytes.len() {
            return self.error("short Unicode escape");
        }
        let Some(text) = self.source.get(self.pos..self.pos + 4) else {
            return self.error("invalid Unicode escape");
        };
        let Ok(value) = u16::from_str_radix(text, 16) else {
            return self.error("invalid Unicode escape");
        };
        self.pos += 4;
        Ok(value)
    }

    fn parse_number(&mut self) -> Result<Value> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return self.error("invalid number"),
        }
        let mut integer = true;
        if self.peek() == Some(b'.') {
            integer = false;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return self.error("invalid fraction");
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            integer = false;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return self.error("invalid exponent");
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let lexeme = &self.source[start..self.pos];
        if integer {
            if let Ok(value) = lexeme.parse::<i64>() {
                return Ok(Value::Number(Number::from(value)));
            }
            if let Ok(value) = lexeme.parse::<u64>() {
                return Ok(Value::Number(Number::from(value)));
            }
            if self.mode == NumberMode::Decimal {
                return Ok(decimal_marker(lexeme));
            }
            return self.error("integer out of range");
        }
        if self.mode == NumberMode::Decimal {
            return Ok(decimal_marker(lexeme));
        }
        let Ok(float) = lexeme.parse::<f64>() else {
            return self.error("invalid number");
        };
        if !float.is_finite() {
            return self.error("number out of range");
        }
        let Some(number) = Number::from_f64(float) else {
            return self.error("number out of range");
        };
        Ok(Value::Number(number))
    }
}

/// Wrap one number lexeme in the private decimal marker object.
fn decimal_marker(lexeme: &str) -> Value {
    let mut marker = Map::new();
    marker.insert(DECIMAL_MARKER.to_owned(), Value::String(lexeme.to_owned()));
    Value::Object(marker)
}

/// Inspect a decimal-marker object built by [`parse_decimal`], if present.
///
/// A marker is honoured only in the shape the parser stores: a single entry
/// holding one strict JSON number lexeme that is not an integer the parser
/// keeps as a plain number. An object carrying the key in any other shape is
/// not a number.
pub(crate) fn decimal_lexeme(value: &Value) -> Option<&str> {
    let object = value.as_object()?;
    if object.len() != 1 {
        return None;
    }
    let lexeme = object.get(DECIMAL_MARKER).and_then(Value::as_str)?;
    is_preserved_lexeme(lexeme).then_some(lexeme)
}

/// Return whether [`parse_decimal`] stores `lexeme` as a decimal marker.
fn is_preserved_lexeme(lexeme: &str) -> bool {
    if lexeme.parse::<i64>().is_ok() || lexeme.parse::<u64>().is_ok() {
        return false;
    }
    let mut parser = Parser {
        bytes: lexeme.as_bytes(),
        source: lexeme,
        pos: 0,
        mode: NumberMode::Decimal,
    };
    parser.parse_number().is_ok() && parser.pos == lexeme.len()
}

/// Format a finite floating point value like Python's `repr(float)`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn repr_f64(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value < 0.0 {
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
        let _ = write!(text, "{magnitude_exp}");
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

fn push_unicode_escape(unit: u32, output: &mut String) {
    let _ = write!(output, "\\u{unit:04x}");
}

fn write_string(text: &str, output: &mut String, ascii_only: bool) {
    output.push('"');
    for character in text.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\u{08}' => output.push_str("\\b"),
            '\u{0c}' => output.push_str("\\f"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            '\u{00}'..='\u{1f}' | '\u{7f}' => {
                push_unicode_escape(u32::from(character), output);
            }
            character if !ascii_only || character.is_ascii() => output.push(character),
            character => {
                let mut units = [0_u16; 2];
                for unit in character.encode_utf16(&mut units) {
                    push_unicode_escape(u32::from(*unit), output);
                }
            }
        }
    }
    output.push('"');
}

fn write_value(
    value: &Value,
    output: &mut String,
    ascii_only: bool,
    spaced: bool,
    depth: usize,
) -> Result<()> {
    if depth > MAX_JSON_DEPTH {
        return Err(VerificationError::Value(format!(
            "JSON serialization exceeds nesting depth {MAX_JSON_DEPTH}"
        )));
    }
    match value {
        Value::Null => output.push_str("null"),
        Value::Bool(flag) => output.push_str(if *flag { "true" } else { "false" }),
        Value::Number(number) => {
            if let Some(unsigned) = number.as_u64() {
                let _ = write!(output, "{unsigned}");
            } else if let Some(signed) = number.as_i64() {
                let _ = write!(output, "{signed}");
            } else if let Some(float) = number.as_f64() {
                output.push_str(&repr_f64(float));
            } else {
                output.push_str(&number.to_string());
            }
        }
        Value::String(text) => write_string(text, output, ascii_only),
        Value::Array(items) => {
            output.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    output.push(',');
                    if spaced {
                        output.push(' ');
                    }
                }
                write_value(item, output, ascii_only, spaced, depth + 1)?;
            }
            output.push(']');
        }
        Value::Object(object) => {
            let mut entries: Vec<_> = object.iter().collect();
            entries.sort_by_key(|(key, _)| *key);
            output.push('{');
            for (index, (key, item)) in entries.into_iter().enumerate() {
                if index > 0 {
                    output.push(',');
                    if spaced {
                        output.push(' ');
                    }
                }
                write_string(key, output, ascii_only);
                output.push(':');
                if spaced {
                    output.push(' ');
                }
                write_value(item, output, ascii_only, spaced, depth + 1)?;
            }
            output.push('}');
        }
    }
    Ok(())
}

/// Encode a value like `json.dumps(..., sort_keys=True, separators=(",", ":"), ensure_ascii=True)`.
pub fn canonical_string(value: &Value) -> Result<String> {
    let mut output = String::new();
    write_value(value, &mut output, true, false, 0)?;
    Ok(output)
}

/// Encode a value like `json.dumps(...)` with default separators and ASCII escaping.
pub fn dumps_default(value: &Value) -> Result<String> {
    let mut output = String::new();
    write_value(value, &mut output, true, true, 0)?;
    Ok(output)
}

fn push_indent(output: &mut String, depth: usize) {
    for _ in 0..depth {
        output.push_str("  ");
    }
}

fn write_pretty(value: &Value, output: &mut String, depth: usize) -> Result<()> {
    if depth > MAX_JSON_DEPTH {
        return Err(VerificationError::Value(format!(
            "JSON serialization exceeds nesting depth {MAX_JSON_DEPTH}"
        )));
    }
    match value {
        Value::Array(items) if items.is_empty() => output.push_str("[]"),
        Value::Array(items) => {
            output.push_str("[\n");
            for (index, item) in items.iter().enumerate() {
                push_indent(output, depth + 1);
                write_pretty(item, output, depth + 1)?;
                if index + 1 < items.len() {
                    output.push(',');
                }
                output.push('\n');
            }
            push_indent(output, depth);
            output.push(']');
        }
        Value::Object(object) if object.is_empty() => output.push_str("{}"),
        Value::Object(object) => {
            let mut entries: Vec<_> = object.iter().collect();
            entries.sort_by_key(|(key, _)| *key);
            output.push_str("{\n");
            let count = entries.len();
            for (index, (key, item)) in entries.into_iter().enumerate() {
                push_indent(output, depth + 1);
                write_string(key, output, true);
                output.push_str(": ");
                write_pretty(item, output, depth + 1)?;
                if index + 1 < count {
                    output.push(',');
                }
                output.push('\n');
            }
            push_indent(output, depth);
            output.push('}');
        }
        scalar => write_value(scalar, output, true, false, depth)?,
    }
    Ok(())
}

/// Encode a document with two-space indentation, sorted keys, and a trailing newline.
pub fn dumps_pretty(value: &Value) -> Result<String> {
    let mut output = String::new();
    write_pretty(value, &mut output, 0)?;
    output.push('\n');
    Ok(output)
}

/// Return whether a string is a lowercase SHA-256 hex digest.
pub(crate) fn is_sha256_str(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Return whether a JSON value is a lowercase SHA-256 string.
pub fn is_sha256(value: &Value) -> bool {
    value.as_str().is_some_and(is_sha256_str)
}

/// Extract a JSON integer without accepting booleans or floating point values.
pub(crate) fn strict_i64(value: &Value) -> Option<i64> {
    let number = value.as_number()?;
    if number.is_i64() {
        number.as_i64()
    } else if let Some(unsigned) = number.as_u64() {
        i64::try_from(unsigned).ok()
    } else {
        None
    }
}

/// Extract a nonnegative JSON integer without accepting booleans or floats.
pub(crate) fn strict_u64(value: &Value) -> Option<u64> {
    value.as_number().and_then(Number::as_u64)
}

/// Python truthiness for JSON values.
pub(crate) fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|value| value != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(object) => !object.is_empty(),
    }
}

/// Format a fraction like Python's `str(Fraction)`.
pub(crate) fn fraction_string(value: &num_rational::BigRational) -> String {
    use num_traits::One;

    if value.denom().is_one() {
        value.numer().to_string()
    } else {
        format!("{}/{}", value.numer(), value.denom())
    }
}

/// Python-style list repr for string iterables.
pub(crate) fn py_string_list_repr(items: &[String]) -> String {
    let rendered: Vec<String> = items.iter().map(|item| py_string_repr(item)).collect();
    format!("[{}]", rendered.join(", "))
}

/// Python-style single-quoted string repr for diagnostics.
pub(crate) fn py_string_repr(text: &str) -> String {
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
            character => output.push(character),
        }
    }
    output.push(quote);
    output
}
