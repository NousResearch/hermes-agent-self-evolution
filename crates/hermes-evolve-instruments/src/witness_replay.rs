//! Audit a frozen regression corpus against its origins and disjoint challenges.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use crate::error::Result;
use crate::evidence::{ProbeId, bound_probes_row};
use crate::value::{as_array, as_object, field, has_content, invalid, is_digest_str, json_int};

/// Validated outcome map for one source state.
type OutcomeMap = BTreeMap<ProbeId, bool>;

/// Validate one partition of probe batches keyed by state digest.
fn index(rows: &Value) -> Result<BTreeMap<String, OutcomeMap>> {
    let message = "expected nonempty probe batches";
    let list = as_array(rows, message)?;
    if list.is_empty() {
        return invalid(message);
    }
    let mut by_state: BTreeMap<String, OutcomeMap> = BTreeMap::new();
    for row_value in list {
        let row = as_object(
            row_value,
            "expected distinct source hashes within a partition",
        )?;
        let state_value = field(
            row,
            "state",
            "expected distinct source hashes within a partition",
        )?;
        let Some(state) = state_value.as_str() else {
            return invalid("expected distinct source hashes within a partition");
        };
        if !is_digest_str(state) || by_state.contains_key(state) {
            return invalid("expected distinct source hashes within a partition");
        }
        let request = field(row, "id", "expected a request identifier")?;
        let Some(request) = request.as_str() else {
            return invalid("expected a request identifier");
        };
        if !has_content(request) {
            return invalid("expected a request identifier");
        }
        let (outcomes, count) = bound_probes_row(row)?;
        if outcomes.is_empty() || outcomes.len() != count {
            return invalid("missing or duplicate probe");
        }
        by_state.insert(state.to_owned(), outcomes);
    }
    Ok(by_state)
}

/// Return the `(state, id)` pairs from one partition of probe batches.
fn request_pairs(rows: &Value) -> BTreeSet<(String, String)> {
    let mut pairs = BTreeSet::new();
    let Some(list) = rows.as_array() else {
        return pairs;
    };
    for row in list {
        let Some(object) = row.as_object() else {
            continue;
        };
        let state = object.get("state").and_then(Value::as_str);
        let id = object.get("id").and_then(Value::as_str);
        if let (Some(state), Some(id)) = (state, id) {
            pairs.insert((state.to_owned(), id.to_owned()));
        }
    }
    pairs
}

/// Check that all rows in one partition carry exactly the witness probe IDs.
fn check_partition(
    partition: &BTreeMap<String, OutcomeMap>,
    witnesses: &BTreeSet<ProbeId>,
) -> Result<()> {
    for outcomes in partition.values() {
        if outcomes.len() != witnesses.len() || !outcomes.keys().all(|key| witnesses.contains(key))
        {
            return invalid("replay requires the exact union of failing probes");
        }
    }
    Ok(())
}

/// Audit a frozen regression corpus against origins, replay and challenges.
pub fn screen(clean: &Value, origins: &Value, replay: &Value, challenges: &Value) -> Result<Value> {
    let clean_rows = Value::Array(vec![clean.clone()]);
    let baseline = index(&clean_rows)?;
    let discovered = index(origins)?;
    let reruns = index(replay)?;
    let unseen = index(challenges)?;
    if discovered.keys().collect::<Vec<_>>() != reruns.keys().collect::<Vec<_>>() {
        return invalid("replay must cover exactly the discovery states");
    }
    let baseline_keys: BTreeSet<&String> = baseline.keys().collect();
    let discovered_keys: BTreeSet<&String> = discovered.keys().collect();
    let unseen_keys: BTreeSet<&String> = unseen.keys().collect();
    let overlap = baseline_keys
        .iter()
        .any(|key| discovered_keys.contains(key))
        || unseen_keys
            .iter()
            .any(|key| baseline_keys.contains(key) || discovered_keys.contains(key));
    if overlap {
        return invalid("clean, discovery and challenge sources must be disjoint");
    }
    let discovery_ids = request_pairs(origins);
    let replay_ids = request_pairs(replay);
    if discovery_ids.intersection(&replay_ids).next().is_some() {
        return invalid("replay needs a fresh request for each origin");
    }

    let mut witnesses: BTreeSet<ProbeId> = BTreeSet::new();
    let mut unreproduced: Vec<String> = Vec::new();
    for (state, outcomes) in &discovered {
        let failures: BTreeSet<ProbeId> = outcomes
            .iter()
            .filter(|(_, passed)| !**passed)
            .map(|(key, _)| key.clone())
            .collect();
        if failures.is_empty() {
            return invalid("each origin needs a failing witness");
        }
        witnesses.extend(failures);
        let Some(replay_outcomes) = reruns.get(state) else {
            return invalid("replay must cover exactly the discovery states");
        };
        let mismatch = outcomes.iter().any(|(key, passed)| {
            replay_outcomes
                .get(key)
                .is_some_and(|replayed| replayed != passed)
        });
        if mismatch {
            unreproduced.push(state.clone());
        }
    }
    check_partition(&baseline, &witnesses)?;
    check_partition(&reruns, &witnesses)?;
    check_partition(&unseen, &witnesses)?;

    let clean_state = clean.get("state").and_then(Value::as_str).unwrap_or("");
    let clean_passed = baseline
        .get(clean_state)
        .is_some_and(|outcomes| outcomes.values().all(|passed| *passed));
    let missed: Vec<Value> = unseen
        .iter()
        .filter(|(_, outcomes)| outcomes.values().all(|passed| *passed))
        .map(|(state, _)| Value::String(state.clone()))
        .collect();
    unreproduced.sort();
    let hold = !clean_passed || !unreproduced.is_empty() || !missed.is_empty();
    let mut result = Map::new();
    result.insert(
        "witnesses".to_owned(),
        json_int(i128::try_from(witnesses.len()).unwrap_or(i128::MAX))?,
    );
    result.insert("clean_passed".to_owned(), Value::Bool(clean_passed));
    result.insert(
        "unreproduced".to_owned(),
        Value::Array(unreproduced.into_iter().map(Value::String).collect()),
    );
    result.insert("missed".to_owned(), Value::Array(missed));
    result.insert("hold".to_owned(), Value::Bool(hold));
    Ok(Value::Object(result))
}

/// Audit a panel object using the reference keyword names.
pub fn screen_panel(panel: &Value) -> Result<Value> {
    let Some(object) = panel.as_object() else {
        return invalid("expected panel object");
    };
    let missing = "missing panel field";
    let clean = object
        .get("clean")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    let origins = object
        .get("origins")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    let replay = object
        .get("replay")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    let challenges = object
        .get("challenges")
        .ok_or_else(|| crate::error::InstrumentsError::Value(missing.to_owned()))?;
    screen(clean, origins, replay, challenges)
}
