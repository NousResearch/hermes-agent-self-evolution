//! Account for forked rollouts without counting the shared inference twice.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use crate::action_divergence::{self, METERS};
use crate::error::{InstrumentsError, Result};
use crate::value::{
    as_array, as_object, checked_add_i128, exact_i64, exact_u64, field, has_content, invalid,
    json_int, keys_equal, require_digest,
};

/// Build a JSON object from a signed counter map.
fn counters_to_value(totals: &BTreeMap<String, i128>) -> Result<Value> {
    let mut object = Map::new();
    for (key, value) in totals {
        object.insert(key.clone(), json_int(*value)?);
    }
    Ok(Value::Object(object))
}

/// Validate and index receipts by distinct nonempty identifier.
fn index_receipts(receipts: &Value) -> Result<BTreeMap<String, Value>> {
    let message = "expected distinct receipt ids";
    let Some(rows) = receipts.as_array() else {
        return Ok(BTreeMap::new());
    };
    let mut index = BTreeMap::new();
    for row in rows {
        let object = as_object(row, message)?;
        let Some(id) = object.get("id").and_then(Value::as_str) else {
            return invalid(message);
        };
        if !has_content(id) || index.contains_key(id) {
            return invalid(message);
        }
        let wire = object
            .get("wire")
            .ok_or_else(|| InstrumentsError::Value("invalid wire digest".to_owned()))?;
        require_digest(wire, "invalid wire digest")?;
        index.insert(id.to_owned(), row.clone());
    }
    Ok(index)
}

/// Sum unique receipt meters across every standalone receipt.
fn unique_totals(receipts: &Value, receipt_count: usize) -> Result<BTreeMap<String, i128>> {
    let mut unique: BTreeMap<String, i128> = METERS
        .iter()
        .map(|meter| ((*meter).to_owned(), 0_i128))
        .collect();
    if let Some(rows) = receipts.as_array() {
        for row in rows {
            let object = as_object(row, "expected distinct receipt ids")?;
            for meter in METERS {
                let raw = field(object, meter, "invalid request meter")?;
                let count = exact_u64(raw, "invalid request meter")?;
                let slot = unique.entry(meter.to_owned()).or_insert(0);
                *slot = checked_add_i128(*slot, i128::from(count))?;
            }
        }
    }
    unique.insert(
        "requests".to_owned(),
        i128::try_from(receipt_count).unwrap_or(i128::MAX),
    );
    Ok(unique)
}

/// Return the ordered receipt IDs from an arm object.
fn arm_ids(arm: &Value) -> Result<&[Value]> {
    let message = "expected shared action and separate continuation";
    let Some(object) = arm.as_object() else {
        return invalid(message);
    };
    let Some(ids) = object.get("ids").and_then(Value::as_array) else {
        return invalid(message);
    };
    if ids.len() < 2 {
        return invalid(message);
    }
    Ok(ids.as_slice())
}

/// Build a run object for one arm and claim its receipt IDs.
fn build_run(
    arm: &Value,
    side: &str,
    shared_first: Option<&Value>,
    index: &BTreeMap<String, Value>,
    used: &mut BTreeSet<String>,
) -> Result<Value> {
    let ids = arm_ids(arm)?;
    if side == "candidate"
        && let Some(first) = shared_first
        && ids.first() != Some(first)
    {
        return invalid("first receipt must be shared");
    }
    for (position, id_value) in ids.iter().enumerate() {
        if side == "candidate" && position == 0 {
            continue;
        }
        let Some(key) = id_value.as_str() else {
            return invalid("unknown or reused receipt");
        };
        if !index.contains_key(key) || !used.insert(key.to_owned()) {
            return invalid("unknown or reused receipt");
        }
    }
    let mut turns = Vec::with_capacity(ids.len());
    for id_value in ids {
        let Some(key) = id_value.as_str() else {
            return invalid("unknown or reused receipt");
        };
        let Some(receipt) = index.get(key) else {
            return invalid("unknown or reused receipt");
        };
        turns.push(receipt.clone());
    }
    let Some(first_turn) = turns.first().and_then(Value::as_object) else {
        return invalid("route changed during continuation");
    };
    let Some(model) = first_turn.get("model").cloned() else {
        return invalid("route changed during continuation");
    };
    let Some(provider) = first_turn.get("provider").cloned() else {
        return invalid("route changed during continuation");
    };
    for turn in &turns {
        let Some(object) = turn.as_object() else {
            return invalid("route changed during continuation");
        };
        if object.get("model") != Some(&model) || object.get("provider") != Some(&provider) {
            return invalid("route changed during continuation");
        }
    }
    let arm_object = arm.as_object().ok_or_else(|| {
        InstrumentsError::Value("expected shared action and separate continuation".to_owned())
    })?;
    let mut run = Map::new();
    run.insert("model".to_owned(), model);
    run.insert("provider".to_owned(), provider);
    run.insert(
        "initial".to_owned(),
        first_turn.get("wire").cloned().unwrap_or(Value::Null),
    );
    run.insert("turns".to_owned(), Value::Array(turns));
    run.insert(
        "success".to_owned(),
        arm_object.get("success").cloned().unwrap_or(Value::Null),
    );
    Ok(Value::Object(run))
}

/// Compare the two arms of one paired receipt group.
fn compare_pair(
    pair: &Value,
    index: &BTreeMap<String, Value>,
    used: &mut BTreeSet<String>,
) -> Result<Value> {
    let pair_object = as_object(pair, "expected exactly two arms")?;
    if !keys_equal(pair_object, &["control", "candidate"]) {
        return invalid("expected exactly two arms");
    }
    let control_arm = field(pair_object, "control", "expected exactly two arms")?;
    let candidate_arm = field(pair_object, "candidate", "expected exactly two arms")?;
    let control_ids = arm_ids(control_arm)?;
    let shared_first = control_ids.first();
    let control_run = build_run(control_arm, "control", shared_first, index, used)?;
    let candidate_run = build_run(candidate_arm, "candidate", shared_first, index, used)?;
    action_divergence::compare(&control_run, &candidate_run)
}

/// Add one comparison result into both running arm totals.
fn accumulate_arm_totals(
    result: &Value,
    control: &mut BTreeMap<String, i128>,
    candidate: &mut BTreeMap<String, i128>,
) -> Result<()> {
    for (side, totals) in [("control", control), ("candidate", candidate)] {
        let side_object = result
            .get(side)
            .and_then(Value::as_object)
            .ok_or_else(|| InstrumentsError::Value("missing arm totals".to_owned()))?;
        for key in METERS.iter().copied().chain(std::iter::once("requests")) {
            let value = side_object
                .get(key)
                .ok_or_else(|| InstrumentsError::Value("missing arm totals".to_owned()))?;
            let amount = exact_i64(value, "invalid arm total")?;
            let slot = totals.entry(key.to_owned()).or_insert(0);
            *slot = checked_add_i128(*slot, i128::from(amount))?;
        }
    }
    Ok(())
}

/// Reconcile shared first requests with standalone arm totals.
pub fn reconcile(receipts: &Value, pairs: &Value) -> Result<Value> {
    let message = "expected receipt list and nonempty pairs";
    let pair_list = as_array(pairs, message)?;
    let receipt_list = as_array(receipts, message)?;
    if pair_list.is_empty() {
        return invalid(message);
    }
    let index = index_receipts(receipts)?;
    if index.len() != receipt_list.len() {
        return invalid("expected distinct receipt ids");
    }
    let unique = unique_totals(receipts, receipt_list.len())?;

    let mut used: BTreeSet<String> = BTreeSet::new();
    let mut held_pairs = 0_u64;
    let mut control_totals: BTreeMap<String, i128> = METERS
        .iter()
        .map(|meter| ((*meter).to_owned(), 0_i128))
        .chain(std::iter::once(("requests".to_owned(), 0_i128)))
        .collect();
    let mut candidate_totals = control_totals.clone();
    for pair in pair_list {
        let result = compare_pair(pair, &index, &mut used)?;
        if result.get("decision").and_then(Value::as_str) == Some("hold") {
            held_pairs = held_pairs.checked_add(1).ok_or_else(|| {
                InstrumentsError::Value("integer arithmetic exceeds the supported range".to_owned())
            })?;
        }
        accumulate_arm_totals(&result, &mut control_totals, &mut candidate_totals)?;
    }
    if used.len() != index.len() {
        return invalid("unattached receipt");
    }
    let mut output = Map::new();
    output.insert(
        "decision".to_owned(),
        Value::String(
            if held_pairs > 0 {
                "hold"
            } else {
                "diagnostic_only"
            }
            .to_owned(),
        ),
    );
    output.insert(
        "pairs".to_owned(),
        json_int(i128::try_from(pair_list.len()).unwrap_or(i128::MAX))?,
    );
    output.insert("held_pairs".to_owned(), json_int(i128::from(held_pairs))?);
    output.insert("unique".to_owned(), counters_to_value(&unique)?);
    output.insert("control".to_owned(), counters_to_value(&control_totals)?);
    output.insert(
        "candidate".to_owned(),
        counters_to_value(&candidate_totals)?,
    );
    Ok(Value::Object(output))
}

/// Reconcile receipts and pairs supplied in a JSON panel object.
pub fn reconcile_panel(panel: &Value) -> Result<Value> {
    let object = as_object(panel, "expected receipt list and nonempty pairs")?;
    let message = "expected receipt list and nonempty pairs";
    let receipts = object
        .get("receipts")
        .ok_or_else(|| InstrumentsError::Value(message.to_owned()))?;
    let pairs = object
        .get("pairs")
        .ok_or_else(|| InstrumentsError::Value(message.to_owned()))?;
    reconcile(receipts, pairs)
}
