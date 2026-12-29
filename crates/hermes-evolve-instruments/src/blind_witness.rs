//! Choose two probes for independent review from output equality alone.

use std::collections::BTreeMap;

use serde_json::{Map, Value};

use crate::error::Result;
use crate::value::{as_array, invalid, is_digest_str, json_int};

/// Validate one observation row and return its digest strings.
fn row_digests(row: &Value) -> Result<Vec<String>> {
    let message = "expected input and seven output SHA-256 digests";
    let Some(items) = row.as_array() else {
        return invalid(message);
    };
    if items.len() != 8 {
        return invalid(message);
    }
    let mut digests = Vec::with_capacity(8);
    for item in items {
        let Some(text) = item.as_str() else {
            return invalid(message);
        };
        if !is_digest_str(text) {
            return invalid(message);
        }
        digests.push(text.to_owned());
    }
    Ok(digests)
}

/// Select two probes for independent review from an observation matrix.
pub fn select(rows: &Value) -> Result<Value> {
    let message = "expected a nonempty observation matrix";
    let matrix = as_array(rows, message)?;
    if matrix.is_empty() {
        return invalid(message);
    }
    let mut seen: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut eligible: [Vec<String>; 2] = [Vec::new(), Vec::new()];
    for row in matrix {
        let digests = row_digests(row)?;
        let Some(key) = digests.first().cloned() else {
            continue;
        };
        if let Some(existing) = seen.get(&key) {
            if existing != &digests {
                return invalid("inconsistent observations for repeated input");
            }
            continue;
        }
        seen.insert(key.clone(), digests.clone());
        let base = digests.get(1).map_or("", String::as_str);
        let x = digests.get(2).map_or("", String::as_str);
        let xl = digests.get(3).map_or("", String::as_str);
        let xr = digests.get(4).map_or("", String::as_str);
        let y = digests.get(5).map_or("", String::as_str);
        let yl = digests.get(6).map_or("", String::as_str);
        let yr = digests.get(7).map_or("", String::as_str);
        if x == y {
            continue;
        }
        if xl == x && yl == y && xr == yr && xr == base {
            eligible[0].push(key.clone());
        }
        if xr == x && yr == y && xl == yl && xl == base {
            eligible[1].push(key);
        }
    }
    let selected = if eligible.iter().all(|group| !group.is_empty()) {
        let first = eligible[0].iter().min().cloned();
        let second = eligible[1].iter().min().cloned();
        match (first, second) {
            (Some(left), Some(right)) => Some(vec![left, right]),
            _ => None,
        }
    } else {
        None
    };
    let mut result = Map::new();
    result.insert(
        "decision".to_owned(),
        Value::String(
            if selected.is_some() {
                "review_only"
            } else {
                "hold"
            }
            .to_owned(),
        ),
    );
    result.insert(
        "selected".to_owned(),
        match &selected {
            Some(picked) => Value::Array(picked.iter().cloned().map(Value::String).collect()),
            None => Value::Null,
        },
    );
    result.insert(
        "eligible".to_owned(),
        Value::Array(vec![
            json_int(i128::try_from(eligible[0].len()).unwrap_or(i128::MAX))?,
            json_int(i128::try_from(eligible[1].len()).unwrap_or(i128::MAX))?,
        ]),
    );
    result.insert(
        "distinct".to_owned(),
        json_int(i128::try_from(seen.len()).unwrap_or(i128::MAX))?,
    );
    Ok(Value::Object(result))
}
