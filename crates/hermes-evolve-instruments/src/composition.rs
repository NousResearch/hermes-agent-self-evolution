//! Aggregate one ordered session without exporting tool content.

use std::collections::BTreeMap;
use std::fmt;

use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Number, Value};

use crate::error::{InstrumentsError, Result};
use crate::value::{exact_u64, has_content, invalid, json_int};

/// Strict JSON value whose objects reject duplicate keys at any depth.
struct UniqueValue(Value);

impl<'de> Deserialize<'de> for UniqueValue {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(UniqueVisitor)
    }
}

/// Visitor that builds strict JSON values.
struct UniqueVisitor;

impl<'de> Visitor<'de> for UniqueVisitor {
    type Value = UniqueValue;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON value without duplicate object keys")
    }

    fn visit_bool<E>(self, value: bool) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(UniqueValue(Value::Bool(value)))
    }

    fn visit_i64<E>(self, value: i64) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(UniqueValue(Value::Number(Number::from(value))))
    }

    fn visit_u64<E>(self, value: u64) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(UniqueValue(Value::Number(Number::from(value))))
    }

    fn visit_f64<E>(self, value: f64) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        let number = Number::from_f64(value).ok_or_else(|| E::custom("non-finite JSON number"))?;
        Ok(UniqueValue(Value::Number(number)))
    }

    fn visit_str<E>(self, value: &str) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(UniqueValue(Value::String(value.to_owned())))
    }

    fn visit_string<E>(self, value: String) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(UniqueValue(Value::String(value)))
    }

    fn visit_unit<E>(self) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(UniqueValue(Value::Null))
    }

    fn visit_seq<A>(self, mut sequence: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut items = Vec::new();
        while let Some(UniqueValue(value)) = sequence.next_element::<UniqueValue>()? {
            items.push(value);
        }
        Ok(UniqueValue(Value::Array(items)))
    }

    fn visit_map<A>(self, mut access: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut object = Map::new();
        while let Some(key) = access.next_key::<String>()? {
            if object.contains_key(&key) {
                return Err(de::Error::custom("duplicate key"));
            }
            let UniqueValue(value) = access.next_value::<UniqueValue>()?;
            object.insert(key, value);
        }
        Ok(UniqueValue(Value::Object(object)))
    }
}

/// Parse JSON text while rejecting duplicate object keys.
fn parse_unique(text: &str) -> Result<Value> {
    let mut deserializer = serde_json::Deserializer::from_str(text);
    let UniqueValue(value) = UniqueValue::deserialize(&mut deserializer)
        .map_err(|error| InstrumentsError::Value(error.to_string()))?;
    deserializer
        .end()
        .map_err(|error| InstrumentsError::Value(error.to_string()))?;
    Ok(value)
}

/// Result of validating one tool receipt cell.
fn receipt(row: &Map<String, Value>) -> Option<(u64, String)> {
    match row.get("tool_name") {
        None | Some(Value::Null) => {}
        Some(Value::String(name)) if name == "execute_code" => {}
        Some(_) => return None,
    }
    let Some(Value::String(content)) = row.get("content") else {
        return None;
    };
    let Ok(value) = parse_unique(content) else {
        return None;
    };
    let object = value.as_object()?;
    let status = object.get("status").and_then(Value::as_str)?;
    if !matches!(status, "success" | "error" | "timeout" | "interrupted") {
        return None;
    }
    let count_value = object.get("tool_calls_made")?;
    let Ok(count) = exact_u64(count_value, "invalid count") else {
        return None;
    };
    Some((count, status.to_owned()))
}

/// Return true for JSON values that are truthy in the reference language.
fn is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|v| v != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// Summarize one deduplicated ordered session without exposing tool content.
pub fn summarize(messages: &Value) -> Result<Value> {
    let Some(rows) = messages.as_array() else {
        return invalid("expected message list");
    };
    let mut tool_turns = 0_i128;
    let mut outer_calls = 0_i128;
    let mut code_calls = 0_i128;
    let mut reported_dispatches = 0_i128;
    let mut multi_dispatch_cells = 0_i128;
    let mut non_success_cells = 0_i128;
    let mut non_success_dispatches = 0_i128;
    let mut requests: BTreeMap<String, i128> = BTreeMap::new();
    let mut results: BTreeMap<String, i128> = BTreeMap::new();
    let mut cells: BTreeMap<String, Option<(u64, String)>> = BTreeMap::new();
    for row_value in rows {
        let Some(row) = row_value.as_object() else {
            return invalid("expected message object");
        };
        let Some(role_value) = row.get("role") else {
            return invalid("missing message role");
        };
        let Some(role) = role_value.as_str() else {
            continue;
        };
        if role == "assistant" && row.get("tool_calls").is_some_and(is_truthy) {
            tool_turns += 1;
            let Some(Value::Array(tool_calls)) = row.get("tool_calls") else {
                return invalid("expected tool calls");
            };
            for call_value in tool_calls {
                let Some(call) = call_value.as_object() else {
                    return invalid("expected tool call object");
                };
                outer_calls += 1;
                let key = call
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|text| has_content(text))
                    .map(str::to_owned);
                if let Some(key) = &key {
                    *requests.entry(key.clone()).or_insert(0) += 1;
                }
                let Some(function) = call.get("function").and_then(Value::as_object) else {
                    return invalid("missing tool call function");
                };
                let Some(name_value) = function.get("name") else {
                    return invalid("missing tool call name");
                };
                if name_value.as_str() == Some("execute_code") {
                    code_calls += 1;
                    if let Some(key) = key {
                        cells.insert(key, None);
                    }
                }
            }
        } else if role == "tool" {
            let key = row.get("tool_call_id").and_then(Value::as_str);
            if let Some(key) = key {
                *results.entry(key.to_owned()).or_insert(0) += 1;
                if cells.contains_key(key) {
                    let found = receipt(row);
                    cells.insert(key.to_owned(), found);
                }
            }
        }
    }
    let mut unknown = code_calls;
    for (key, cell) in &cells {
        let request_count = requests.get(key).copied().unwrap_or(0);
        let result_count = results.get(key).copied().unwrap_or(0);
        let Some((count, status)) = cell else {
            continue;
        };
        if request_count != 1 || result_count != 1 {
            continue;
        }
        unknown -= 1;
        let count = i128::from(*count);
        reported_dispatches += count;
        if count > 1 {
            multi_dispatch_cells += 1;
        }
        if status.as_str() != "success" {
            non_success_cells += 1;
            non_success_dispatches += count;
        }
    }
    let mut stats = Map::new();
    for (key, value) in [
        ("tool_turns", tool_turns),
        ("outer_calls", outer_calls),
        ("code_calls", code_calls),
        ("unknown", unknown),
        ("reported_dispatches", reported_dispatches),
        ("multi_dispatch_cells", multi_dispatch_cells),
        ("non_success_cells", non_success_cells),
        ("non_success_dispatches", non_success_dispatches),
    ] {
        stats.insert(key.to_owned(), json_int(value)?);
    }
    Ok(Value::Object(stats))
}
