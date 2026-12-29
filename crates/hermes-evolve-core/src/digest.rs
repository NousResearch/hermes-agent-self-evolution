//! Canonical JSON encoding, SHA-256 digests, and filename slugs.

use std::fmt;

use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::{EvolutionError, Result};

const MAX_JSON_DEPTH: usize = 128;

/// Return the lowercase SHA-256 digest of a byte sequence.
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// Return the lowercase SHA-256 digest of a UTF-8 string.
pub fn sha256_str(s: &str) -> String {
    sha256_hex(s.as_bytes())
}

/// Parse and canonically encode a JSON object with unique keys and integers only.
pub fn canonical_object(raw: &str) -> Result<String> {
    parse_object(raw).map(|(canonical, _)| canonical)
}

/// Canonically encode a JSON object with sorted keys and integer numbers only.
pub fn canonical_json_value(value: &Value) -> Result<String> {
    if !value.is_object() {
        return Err(EvolutionError::Value("Expected a JSON object".to_owned()));
    }
    validate_value(value, 0)?;
    let mut output = String::new();
    write_value(value, &mut output);
    Ok(output)
}

/// Replace disallowed character runs with hyphens, trim surrounding hyphens
/// and dots, and collapse any remaining `..` sequences for path safety.
pub fn slugify(input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    let mut disallowed = false;
    for character in input.chars() {
        if character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | '-') {
            output.push(character);
            disallowed = false;
        } else if !disallowed {
            output.push('-');
            disallowed = true;
        }
    }
    let trimmed = output.trim_matches(|ch| ch == '-' || ch == '.');
    let slug = trimmed.replace("..", "-");
    if slug.is_empty() {
        "skill".to_owned()
    } else {
        slug
    }
}

pub(crate) fn parse_object(raw: &str) -> Result<(String, Value)> {
    let mut deserializer = serde_json::Deserializer::from_str(raw);
    let StrictValue(value) =
        StrictValue::deserialize(&mut deserializer).map_err(|err| strict_json_error(&err))?;
    deserializer.end().map_err(|err| strict_json_error(&err))?;
    let canonical = canonical_json_value(&value)?;
    Ok((canonical, value))
}

fn strict_json_error(error: &serde_json::Error) -> EvolutionError {
    let message = error.to_string();
    for prefix in ["Duplicate JSON key", "Only integer JSON numbers supported"] {
        if message.starts_with(prefix) {
            return EvolutionError::Value(prefix.to_owned());
        }
    }
    EvolutionError::Value(message)
}

fn validate_value(value: &Value, depth: usize) -> Result<()> {
    if depth > MAX_JSON_DEPTH {
        return Err(EvolutionError::Value(
            "Maximum JSON nesting depth exceeded".to_owned(),
        ));
    }
    match value {
        Value::Number(number) if !number.is_i64() && !number.is_u64() => Err(
            EvolutionError::Value("Only integer JSON numbers supported".to_owned()),
        ),
        Value::Array(values) => {
            for value in values {
                validate_value(value, depth + 1)?;
            }
            Ok(())
        }
        Value::Object(object) => {
            for value in object.values() {
                validate_value(value, depth + 1)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn write_value(value: &Value, output: &mut String) {
    match value {
        Value::Null => output.push_str("null"),
        Value::Bool(value) => output.push_str(if *value { "true" } else { "false" }),
        Value::Number(number) => output.push_str(&number.to_string()),
        Value::String(value) => write_string(value, output),
        Value::Array(values) => {
            output.push('[');
            for (index, value) in values.iter().enumerate() {
                if index > 0 {
                    output.push(',');
                }
                write_value(value, output);
            }
            output.push(']');
        }
        Value::Object(object) => write_object(object, output),
    }
}

fn write_object(object: &Map<String, Value>, output: &mut String) {
    let mut entries: Vec<_> = object.iter().collect();
    entries.sort_unstable_by_key(|(left, _)| *left);
    output.push('{');
    for (index, (key, value)) in entries.into_iter().enumerate() {
        if index > 0 {
            output.push(',');
        }
        write_string(key, output);
        output.push(':');
        write_value(value, output);
    }
    output.push('}');
}

fn write_string(value: &str, output: &mut String) {
    output.push('"');
    for character in value.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\u{08}' => output.push_str("\\b"),
            '\u{0c}' => output.push_str("\\f"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            '\u{00}'..='\u{1f}' | '\u{7f}' => push_unicode_escape(u32::from(character), output),
            character if character.is_ascii() => output.push(character),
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

fn push_unicode_escape(unit: u32, output: &mut String) {
    use std::fmt::Write as _;

    let _ = write!(output, "\\u{unit:04x}");
}

struct StrictValue(Value);

impl<'de> Deserialize<'de> for StrictValue {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(StrictVisitor)
    }
}

struct StrictVisitor;

impl<'de> Visitor<'de> for StrictVisitor {
    type Value = StrictValue;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON value containing only integer numbers")
    }

    fn visit_bool<E>(self, value: bool) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(Value::Bool(value)))
    }

    fn visit_i64<E>(self, value: i64) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(Value::Number(value.into())))
    }

    fn visit_u64<E>(self, value: u64) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(Value::Number(value.into())))
    }

    fn visit_f64<E>(self, _value: f64) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        Err(E::custom("Only integer JSON numbers supported"))
    }

    fn visit_str<E>(self, value: &str) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(StrictValue(Value::String(value.to_owned())))
    }

    fn visit_string<E>(self, value: String) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(Value::String(value)))
    }

    fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
        Ok(StrictValue(Value::Null))
    }

    fn visit_seq<A>(self, mut sequence: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut values = Vec::new();
        while let Some(StrictValue(value)) = sequence.next_element::<StrictValue>()? {
            values.push(value);
        }
        Ok(StrictValue(Value::Array(values)))
    }

    fn visit_map<A>(self, mut access: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut object = Map::new();
        while let Some(key) = access.next_key::<String>()? {
            if object.contains_key(&key) {
                return Err(de::Error::custom("Duplicate JSON key"));
            }
            let StrictValue(value) = access.next_value::<StrictValue>()?;
            object.insert(key, value);
        }
        Ok(StrictValue(Value::Object(object)))
    }
}
