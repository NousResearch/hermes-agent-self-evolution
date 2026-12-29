//! Retrospective only: matching function reach need not imply outcome parity.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use crate::error::Result;
use crate::rational::Ratio;
use crate::value::{as_object, checked_add_i128, exact_u64, invalid, json_int};

/// Validate a list of in-range zero-based case indices.
fn indices(values: &Value, size: usize, distinct: bool) -> Result<Vec<usize>> {
    let message = "expected in-range zero-based indices";
    let Some(items) = values.as_array() else {
        return invalid(message);
    };
    let mut parsed = Vec::with_capacity(items.len());
    for item in items {
        let index = exact_u64(item, message)?;
        let index = usize::try_from(index)
            .map_err(|_| crate::error::InstrumentsError::Value(message.to_owned()))?;
        if index >= size {
            return invalid(message);
        }
        parsed.push(index);
    }
    if distinct {
        let unique: BTreeSet<usize> = parsed.iter().copied().collect();
        if unique.len() != parsed.len() {
            return invalid("duplicate case index");
        }
    }
    Ok(parsed)
}

/// Audit trace reach and observed failure recall without assigning parity.
pub fn audit(profiles: &Value, events: &Value, failed: &Value, selected: &Value) -> Result<Value> {
    let Some(profile_items) = profiles.as_array() else {
        return invalid("expected trace profiles");
    };
    if profile_items.is_empty() {
        return invalid("expected trace profiles");
    }
    let mut signatures: BTreeSet<BTreeSet<String>> = BTreeSet::new();
    let mut profile_sets: Vec<BTreeSet<String>> = Vec::with_capacity(profile_items.len());
    for profile_value in profile_items {
        let Some(targets) = profile_value.as_array() else {
            return invalid("expected nonempty lists of target identifiers");
        };
        if targets.is_empty() {
            return invalid("expected nonempty lists of target identifiers");
        }
        let mut signature = BTreeSet::new();
        for target in targets {
            let Some(text) = target.as_str() else {
                return invalid("expected nonempty lists of target identifiers");
            };
            if !crate::value::has_content(text) {
                return invalid("expected nonempty lists of target identifiers");
            }
            signature.insert(text.to_owned());
        }
        if signature.len() != targets.len() || !signatures.insert(signature.clone()) {
            return invalid("duplicate target or equivalent profile");
        }
        profile_sets.push(signature);
    }
    let event_indices = indices(events, profile_items.len(), false)?;
    let failed_indices = indices(failed, event_indices.len(), true)?;
    let selected_indices = indices(selected, event_indices.len(), true)?;
    let used_profiles: BTreeSet<usize> = event_indices.iter().copied().collect();
    if selected_indices.is_empty() || used_profiles.len() != profile_items.len() {
        return invalid("need selected cases and no unused profiles");
    }
    let mut totals: BTreeMap<usize, i128> = BTreeMap::new();
    for index in &event_indices {
        *totals.entry(*index).or_insert(0) += 1;
    }
    let mut losses: BTreeMap<usize, i128> = BTreeMap::new();
    for index in &failed_indices {
        if let Some(event) = event_indices.get(*index) {
            *losses.entry(*event).or_insert(0) += 1;
        }
    }
    let mut chosen: BTreeSet<usize> = BTreeSet::new();
    for index in &selected_indices {
        if let Some(event) = event_indices.get(*index) {
            chosen.insert(*event);
        }
    }
    let mut covered: BTreeSet<String> = BTreeSet::new();
    for index in &chosen {
        if let Some(profile) = profile_sets.get(*index) {
            covered.extend(profile.iter().cloned());
        }
    }
    let full = signatures
        .iter()
        .all(|signature| signature.is_subset(&covered));
    let failed_set: BTreeSet<usize> = failed_indices.iter().copied().collect();
    let selected_set: BTreeSet<usize> = selected_indices.iter().copied().collect();
    let missed = failed_set.difference(&selected_set).count();
    let mut floor = 0_i128;
    let mut miss = Ratio::from_int(1);
    for (profile_index, count) in &totals {
        let losses_for_profile = losses.get(profile_index).copied().unwrap_or(0);
        let passing = count.saturating_sub(losses_for_profile);
        floor = checked_add_i128(floor, passing.min(losses_for_profile))?;
        miss = miss.mul(Ratio::new(passing, *count)?)?;
    }
    let hold = !full || missed > 0 || floor > 0;
    let (numerator, denominator) = miss.parts();
    let mut result = Map::new();
    result.insert(
        "decision".to_owned(),
        Value::String(if hold { "hold" } else { "screen_only" }.to_owned()),
    );
    result.insert("full_union".to_owned(), Value::Bool(full));
    result.insert(
        "missing_profiles".to_owned(),
        json_int(
            i128::try_from(profile_items.len().saturating_sub(chosen.len())).unwrap_or(i128::MAX),
        )?,
    );
    result.insert(
        "missed_failures".to_owned(),
        json_int(i128::try_from(missed).unwrap_or(i128::MAX))?,
    );
    result.insert("profile_error_floor".to_owned(), json_int(floor)?);
    result.insert(
        "random_miss".to_owned(),
        if failed_indices.is_empty() {
            Value::Null
        } else {
            Value::Array(vec![json_int(numerator)?, json_int(denominator)?])
        },
    );
    Ok(Value::Object(result))
}

/// Audit a panel object using the reference keyword names.
pub fn audit_panel(panel: &Value) -> Result<Value> {
    let object = as_object(panel, "expected panel object")?;
    let missing = "missing panel field";
    let profiles = object
        .get("profiles")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    let events = object
        .get("events")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    let failed = object
        .get("failed")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    let selected = object
        .get("selected")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    audit(profiles, events, failed, selected)
}
