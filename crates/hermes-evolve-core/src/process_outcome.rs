//! Offline process argument diagnostics.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::digest::{canonical_json_value, parse_object};
use crate::{EvolutionError, Result};

const INVALID_FIXTURE: &str =
    "Expected a read-only gold call and visible generated process IDs including its target";

/// Result of comparing an output object with a validated read-only call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcessOutcome {
    /// Whether the complete output object matched literally.
    pub literal: bool,
    /// Whether the supplied identifier resolves uniquely to the target.
    pub resolves_target: bool,
}

/// Compare an output object with a read-only call and visible identifiers.
pub fn assess<I, S>(expected: &Value, output: &str, visible_ids: I) -> Result<ProcessOutcome>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let ids: HashSet<String> = visible_ids
        .into_iter()
        .map(|value| value.as_ref().to_owned())
        .collect();
    let target = expected.get("session_id").and_then(Value::as_str);
    let action = expected.get("action").and_then(Value::as_str);
    let valid_action = matches!(action, Some("poll" | "wait" | "log"));
    let valid_ids = ids.iter().all(|value| is_process_id(value));
    let Some(target) = target else {
        return Err(EvolutionError::Value(INVALID_FIXTURE.to_owned()));
    };
    if !valid_action || !valid_ids || !ids.contains(target) {
        return Err(EvolutionError::Value(INVALID_FIXTURE.to_owned()));
    }
    let miss = ProcessOutcome {
        literal: false,
        resolves_target: false,
    };
    let expected_raw = serde_json::to_string(expected)?;
    let (gold, _) = parse_object(&expected_raw)?;
    let Ok((actual, mut args)) = parse_object(output) else {
        return Ok(miss);
    };
    if actual == gold {
        return Ok(ProcessOutcome {
            literal: true,
            resolves_target: true,
        });
    }

    let Some(value) = args
        .get("session_id")
        .and_then(Value::as_str)
        .map(str::to_owned)
    else {
        return Ok(miss);
    };
    if let Some(object) = args.as_object_mut() {
        object.insert("session_id".to_owned(), Value::String(target.to_owned()));
    }
    if canonical_json_value(&args)? != gold {
        return Ok(miss);
    }

    let trimmed = value.trim();
    let suffix = trimmed.strip_prefix("proc_").unwrap_or(trimmed);
    if suffix.chars().count() < 4 {
        return Ok(miss);
    }
    let prefix = format!("proc_{suffix}");
    let matches: HashSet<&str> = ids
        .iter()
        .map(String::as_str)
        .filter(|candidate| candidate.starts_with(&prefix))
        .collect();
    Ok(ProcessOutcome {
        literal: false,
        resolves_target: matches.len() == 1 && matches.contains(target),
    })
}

fn is_process_id(value: &str) -> bool {
    value.strip_prefix("proc_").is_some_and(|suffix| {
        suffix.len() == 12
            && suffix
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    })
}
