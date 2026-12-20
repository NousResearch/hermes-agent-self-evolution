//! Select equal-cost fixture transformations on development faults only.

use std::collections::BTreeSet;

use serde_json::Value;

use crate::error::{Result, VerificationError};
use crate::json::strict_i64;

fn fixture_error() -> VerificationError {
    VerificationError::Value("expected nonempty tuples of event names".to_owned())
}

/// Insert one observed event at every gap, including repeats and both ends.
///
/// Use short, trusted fixture sequences. `limit` bounds distinct new cases,
/// not seed size or CPU time. A partial panel is never returned: if the
/// insertion set exceeds the limit, the call fails.
pub fn insertions(seeds: &[Vec<String>], limit: usize) -> Result<Vec<Vec<String>>> {
    if limit < 1 {
        return Err(VerificationError::Value(
            "expected a positive case limit".to_owned(),
        ));
    }
    if seeds.is_empty() {
        return Err(VerificationError::Value(
            "expected a nonempty list of fixtures".to_owned(),
        ));
    }
    for seed in seeds {
        if seed.is_empty() || seed.iter().any(|event| event.trim().is_empty()) {
            return Err(fixture_error());
        }
    }
    let original: BTreeSet<Vec<String>> = seeds.iter().cloned().collect();
    let events: BTreeSet<String> = original.iter().flatten().cloned().collect();
    let mut panel: BTreeSet<Vec<String>> = BTreeSet::new();
    for seed in &original {
        for event in &events {
            for index in 0..=seed.len() {
                if index > 0 && seed[index - 1] == *event {
                    // The same insertion is generated again after this event.
                    continue;
                }
                let mut case = Vec::with_capacity(seed.len().saturating_add(1));
                case.extend(seed[..index].iter().cloned());
                case.push(event.clone());
                case.extend(seed[index..].iter().cloned());
                if original.contains(&case) {
                    continue;
                }
                panel.insert(case);
                if panel.len() > limit {
                    return Err(VerificationError::Value(
                        "insertion panel exceeds case limit".to_owned(),
                    ));
                }
            }
        }
    }
    Ok(panel.into_iter().collect())
}

/// Validate a JSON fixture list and return the bounded insertion panel.
///
/// This wrapper rejects malformed dynamic input such as non-array fixtures,
/// non-string events and boolean or fractional limits before delegating to
/// [`insertions`].
pub fn insertions_panel(seeds: &Value, limit: &Value) -> Result<Value> {
    let limit = strict_i64(limit)
        .filter(|value| *value >= 1)
        .ok_or_else(|| VerificationError::Value("expected a positive case limit".to_owned()))?;
    let Ok(limit) = usize::try_from(limit) else {
        return Err(VerificationError::Value(
            "case limit exceeds the supported range".to_owned(),
        ));
    };
    let Some(items) = seeds.as_array().filter(|items| !items.is_empty()) else {
        return Err(VerificationError::Value(
            "expected a nonempty list of fixtures".to_owned(),
        ));
    };
    let mut parsed = Vec::with_capacity(items.len());
    for item in items {
        let Some(events) = item.as_array() else {
            return Err(fixture_error());
        };
        let mut seed = Vec::with_capacity(events.len());
        for event in events {
            let Some(name) = event.as_str().filter(|name| !name.trim().is_empty()) else {
                return Err(fixture_error());
            };
            seed.push(name.to_owned());
        }
        if seed.is_empty() {
            return Err(fixture_error());
        }
        parsed.push(seed);
    }
    let panel = insertions(&parsed, limit)?;
    Ok(Value::Array(
        panel
            .into_iter()
            .map(|case| Value::Array(case.into_iter().map(Value::String).collect()))
            .collect(),
    ))
}
