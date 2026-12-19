//! Compare test suites on the same frozen source and one-fault variants.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use crate::error::Result;
use crate::evidence::{ProbeId, bound_probes_parts};
use crate::value::{as_object, field, has_content, invalid, is_clean, is_digest_str};

/// Validated probe outcomes for one arm of one source.
type ArmOutcomes = BTreeMap<ProbeId, bool>;

/// Validate both arms of one source row and check cross-arm conflicts.
fn suite_results(
    row_value: &Value,
    states: &mut BTreeSet<String>,
) -> Result<BTreeMap<String, ArmOutcomes>> {
    let row = as_object(row_value, "each source must have a distinct SHA-256")?;
    let state_value = field(row, "state", "each source must have a distinct SHA-256")?;
    let Some(state) = state_value.as_str() else {
        return invalid("each source must have a distinct SHA-256");
    };
    if !is_digest_str(state) || !states.insert(state.to_owned()) {
        return invalid("each source must have a distinct SHA-256");
    }
    let request_value = field(row, "id", "missing request ID")?;
    let Some(request) = request_value.as_str() else {
        return invalid("missing request ID");
    };
    if !has_content(request) {
        return invalid("missing request ID");
    }
    let id_value = Value::String(request.to_owned());
    let state_owned = Value::String(state.to_owned());
    let mut suites: BTreeMap<String, ArmOutcomes> = BTreeMap::new();
    for arm in ["reference", "candidate"] {
        let Some(probes) = row.get(arm) else {
            return invalid("expected probe receipts instead of check labels on every batch");
        };
        let (outcomes, count) = bound_probes_parts(&id_value, &state_owned, Some(probes), false)?;
        if outcomes.is_empty() || outcomes.len() != count {
            return invalid("expected nonempty suites without duplicate probes");
        }
        suites.insert(arm.to_owned(), outcomes);
    }
    let Some(reference) = suites.get("reference") else {
        return invalid("expected nonempty suites without duplicate probes");
    };
    let Some(candidate) = suites.get("candidate") else {
        return invalid("expected nonempty suites without duplicate probes");
    };
    for (key, reference_passed) in reference {
        if let Some(candidate_passed) = candidate.get(key)
            && reference_passed != candidate_passed
        {
            return invalid("conflicting verdicts for the same probe and source");
        }
    }
    Ok(suites)
}

/// Screen two test suites against the same frozen source and fault variants.
pub fn screen(clean: &Value, faults: &Value) -> Result<Value> {
    let Some(fault_map) = faults.as_object() else {
        return invalid("expected at least one fault");
    };
    if fault_map.is_empty() {
        return invalid("expected at least one fault");
    }
    let mut states = BTreeSet::new();
    let baseline = suite_results(clean, &mut states)?;
    let mut detected: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    detected.insert("reference".to_owned(), BTreeSet::new());
    detected.insert("candidate".to_owned(), BTreeSet::new());
    for (name, row) in fault_map {
        if !has_content(name) || !is_clean(name) {
            return invalid("expected a fault identifier");
        }
        let suites = suite_results(row, &mut states)?;
        for arm in ["reference", "candidate"] {
            let Some(outcomes) = suites.get(arm) else {
                return invalid("expected nonempty suites without duplicate probes");
            };
            let Some(baseline_arm) = baseline.get(arm) else {
                return invalid("expected nonempty suites without duplicate probes");
            };
            if outcomes.len() != baseline_arm.len()
                || !outcomes.keys().all(|key| baseline_arm.contains_key(key))
            {
                return invalid("probe inventory changed between clean and fault");
            }
            let detects = baseline_arm
                .iter()
                .any(|(key, passed)| *passed && outcomes.get(key) == Some(&false));
            if detects && let Some(entry) = detected.get_mut(arm) {
                entry.insert(name.clone());
            }
        }
    }
    let reference = detected.get("reference").cloned().unwrap_or_default();
    let candidate = detected.get("candidate").cloned().unwrap_or_default();
    let fault_keys: BTreeSet<String> = fault_map.keys().cloned().collect();
    let clean_passed = baseline
        .values()
        .all(|outcomes| outcomes.values().all(|passed| *passed));
    let retained: Vec<Value> = reference
        .intersection(&candidate)
        .cloned()
        .map(Value::String)
        .collect();
    let lost: Vec<Value> = reference
        .difference(&candidate)
        .cloned()
        .map(Value::String)
        .collect();
    let added: Vec<Value> = candidate
        .difference(&reference)
        .cloned()
        .map(Value::String)
        .collect();
    let blind: Vec<Value> = fault_keys
        .difference(&reference)
        .filter(|key| !candidate.contains(*key))
        .cloned()
        .map(Value::String)
        .collect();
    let hold = !(clean_passed && !reference.is_empty() && candidate == fault_keys);
    let mut result = Map::new();
    result.insert("clean_passed".to_owned(), Value::Bool(clean_passed));
    result.insert("retained".to_owned(), Value::Array(retained));
    result.insert("lost".to_owned(), Value::Array(lost));
    result.insert("added".to_owned(), Value::Array(added));
    result.insert("blind".to_owned(), Value::Array(blind));
    result.insert("hold".to_owned(), Value::Bool(hold));
    Ok(Value::Object(result))
}
