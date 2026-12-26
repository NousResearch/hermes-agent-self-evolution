//! Describe one pair of completed runs without exposing action labels.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use crate::error::{InstrumentsError, Result};
use crate::value::{
    as_object, checked_add_i128, exact_u64, has_content, invalid, json_int, require_digest,
};

/// Request meter names summed across all turns.
pub const METERS: [&str; 5] = ["prompt", "output", "cache_read", "cache_write", "cost_nusd"];

/// Validated per-run turn batches and aggregate meters.
struct RunSummary {
    /// Action multiplicities per turn.
    batches: Vec<BTreeMap<String, i128>>,
    /// Aggregate counters, including `requests` and `calls`.
    totals: BTreeMap<String, i128>,
    /// Externally graded task outcome.
    success: bool,
}

/// Validate and summarize one completed run.
fn summarize_run(run: &Map<String, Value>) -> Result<RunSummary> {
    let turns = run.get("turns").and_then(Value::as_array).ok_or_else(|| {
        crate::error::InstrumentsError::Value("need a completed run and boolean outcome".to_owned())
    })?;
    let success = run.get("success").and_then(Value::as_bool).ok_or_else(|| {
        crate::error::InstrumentsError::Value("need a completed run and boolean outcome".to_owned())
    })?;
    if turns.is_empty() {
        return invalid("need a completed run and boolean outcome");
    }
    let mut totals: BTreeMap<String, i128> = METERS
        .iter()
        .map(|meter| ((*meter).to_owned(), 0_i128))
        .collect();
    let mut batches = Vec::with_capacity(turns.len());
    for (index, turn_value) in turns.iter().enumerate() {
        let turn = as_object(turn_value, "expected action labels")?;
        let actions = turn
            .get("actions")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                crate::error::InstrumentsError::Value("expected action labels".to_owned())
            })?;
        let mut batch: BTreeMap<String, i128> = BTreeMap::new();
        for action in actions {
            let Some(label) = action.as_str() else {
                return invalid("expected action labels");
            };
            if !has_content(label) {
                return invalid("expected action labels");
            }
            let counter = batch.entry(label.to_owned()).or_insert(0);
            *counter = checked_add_i128(*counter, 1)?;
        }
        let is_final = index + 1 == turns.len();
        if actions.is_empty() != is_final {
            return invalid("only the final request must have no actions");
        }
        batches.push(batch);
        let mut prompt = 0_u64;
        for meter in METERS {
            let raw = turn.get(meter).ok_or_else(|| {
                crate::error::InstrumentsError::Value("invalid request meter".to_owned())
            })?;
            let count = exact_u64(raw, "invalid request meter")?;
            let total = totals.entry(meter.to_owned()).or_insert(0);
            *total = checked_add_i128(*total, i128::from(count))?;
            if meter == "prompt" {
                prompt = count;
            }
        }
        let cache_read = exact_u64(
            turn.get("cache_read").unwrap_or(&Value::Null),
            "invalid request meter",
        )?;
        let cache_write = exact_u64(
            turn.get("cache_write").unwrap_or(&Value::Null),
            "invalid request meter",
        )?;
        if prompt == 0 || u128::from(cache_read) + u128::from(cache_write) > u128::from(prompt) {
            return invalid("invalid inclusive prompt count");
        }
    }
    totals.insert(
        "requests".to_owned(),
        i128::try_from(batches.len()).unwrap_or(i128::MAX),
    );
    let mut calls = 0_i128;
    for batch in &batches {
        for count in batch.values() {
            calls = checked_add_i128(calls, *count)?;
        }
    }
    totals.insert("calls".to_owned(), calls);
    Ok(RunSummary {
        batches,
        totals,
        success,
    })
}

/// Aggregate action multiplicities across a slice of turn batches.
fn calls(batches: &[BTreeMap<String, i128>]) -> Result<BTreeMap<String, i128>> {
    let mut total: BTreeMap<String, i128> = BTreeMap::new();
    for batch in batches {
        for (action, count) in batch {
            let slot = total.entry(action.clone()).or_insert(0);
            *slot = checked_add_i128(*slot, *count)?;
        }
    }
    Ok(total)
}

/// Build a JSON object from a signed counter map.
fn counters_to_value(totals: &BTreeMap<String, i128>) -> Result<Value> {
    let mut object = Map::new();
    for (key, value) in totals {
        object.insert(key.clone(), json_int(*value)?);
    }
    Ok(Value::Object(object))
}

/// Compare one completed control run with a completed candidate run.
pub fn compare(control: &Value, candidate: &Value) -> Result<Value> {
    let control_object = as_object(control, "unmatched pair")?;
    let candidate_object = as_object(candidate, "unmatched pair")?;
    for key in ["model", "provider", "initial"] {
        let left = control_object
            .get(key)
            .ok_or_else(|| crate::error::InstrumentsError::Value("unmatched pair".to_owned()))?;
        let right = candidate_object
            .get(key)
            .ok_or_else(|| crate::error::InstrumentsError::Value("unmatched pair".to_owned()))?;
        let Some(text) = left.as_str() else {
            return invalid("unmatched pair");
        };
        if !has_content(text) || left != right {
            return invalid("unmatched pair");
        }
    }
    let initial = control_object.get("initial").unwrap_or(&Value::Null);
    require_digest(initial, "expected initial request SHA-256")?;

    let baseline = summarize_run(control_object)?;
    let variant = summarize_run(candidate_object)?;
    let first = baseline
        .batches
        .iter()
        .zip(&variant.batches)
        .position(|(left, right)| left != right);
    let mut later_matched = 0_i128;
    if let Some(index) = first {
        let missing: BTreeMap<String, i128> = baseline.batches.get(index).map_or_default(|batch| {
            batch
                .iter()
                .filter_map(|(action, count)| {
                    let other = variant
                        .batches
                        .get(index)
                        .and_then(|candidate_batch| candidate_batch.get(action))
                        .copied()
                        .unwrap_or(0);
                    let remainder = count.saturating_sub(other);
                    (remainder > 0).then(|| (action.clone(), remainder))
                })
                .collect()
        });
        let later_batches = variant
            .batches
            .get(index.saturating_add(1)..)
            .unwrap_or(&[]);
        let later_calls = calls(later_batches)?;
        for (action, remainder) in missing {
            let matched = later_calls.get(&action).copied().unwrap_or(0);
            later_matched = checked_add_i128(later_matched, remainder.min(matched))?;
        }
    }
    let left_calls = calls(&baseline.batches)?;
    let right_calls = calls(&variant.batches)?;
    let mut keys: BTreeSet<&String> = left_calls.keys().collect();
    keys.extend(right_calls.keys());
    let mut added = 0_i128;
    let mut omitted = 0_i128;
    for key in keys {
        let left = left_calls.get(key).copied().unwrap_or(0);
        let right = right_calls.get(key).copied().unwrap_or(0);
        if right > left {
            added = checked_add_i128(added, right - left)?;
        } else if left > right {
            omitted = checked_add_i128(omitted, left - right)?;
        }
    }
    let mut delta: BTreeMap<String, i128> = BTreeMap::new();
    for (key, value) in &baseline.totals {
        let other = variant.totals.get(key).copied().unwrap_or(0);
        delta.insert(key.clone(), other - value);
    }
    let cost_delta = delta.get("cost_nusd").copied().unwrap_or(0);
    let hold = !(baseline.success && variant.success) || cost_delta > 0;

    let mut control_out = match counters_to_value(&baseline.totals)? {
        Value::Object(map) => map,
        _ => Map::new(),
    };
    control_out.insert("success".to_owned(), Value::Bool(baseline.success));
    let mut candidate_out = match counters_to_value(&variant.totals)? {
        Value::Object(map) => map,
        _ => Map::new(),
    };
    candidate_out.insert("success".to_owned(), Value::Bool(variant.success));

    let mut result = Map::new();
    result.insert(
        "decision".to_owned(),
        Value::String(if hold { "hold" } else { "diagnostic_only" }.to_owned()),
    );
    result.insert(
        "first_batch".to_owned(),
        match first {
            Some(index) => json_int(i128::try_from(index.saturating_add(1)).unwrap_or(i128::MAX))?,
            None => Value::Null,
        },
    );
    result.insert("later_matched".to_owned(), json_int(later_matched)?);
    result.insert("added".to_owned(), json_int(added)?);
    result.insert("omitted".to_owned(), json_int(omitted)?);
    result.insert("delta".to_owned(), counters_to_value(&delta)?);
    result.insert("control".to_owned(), Value::Object(control_out));
    result.insert("candidate".to_owned(), Value::Object(candidate_out));
    Ok(Value::Object(result))
}

/// Compare control and candidate runs supplied in a JSON panel object.
pub fn compare_panel(panel: &Value) -> Result<Value> {
    let object = as_object(panel, "unmatched pair")?;
    let control = object
        .get("control")
        .ok_or_else(|| InstrumentsError::Value("unmatched pair".to_owned()))?;
    let candidate = object
        .get("candidate")
        .ok_or_else(|| InstrumentsError::Value("unmatched pair".to_owned()))?;
    compare(control, candidate)
}
