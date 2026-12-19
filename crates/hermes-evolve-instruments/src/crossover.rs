//! Conservative follow-up screen for one task in two reversed-order pairs.

use std::cmp::Ordering;
use std::collections::BTreeSet;

use serde_json::{Map, Number, Value};

use crate::error::{InstrumentsError, Result};
use crate::rational::Ratio;
use crate::value::{as_object, exact_bool, has_content, invalid, json_int};

/// Return a receipt cost as an exact rational number.
fn receipt_cost(row: &Value) -> Result<Ratio> {
    let object = row.as_object().ok_or_else(|| {
        InstrumentsError::Value("each attempt needs an ID and at least one receipt".to_owned())
    })?;
    let number = object
        .get("cost")
        .and_then(Value::as_number)
        .ok_or_else(|| InstrumentsError::Value("invalid reported cost".to_owned()))?;
    Ratio::from_json_number(number)
}

/// Sum all receipt costs in one run.
fn run_cost(run: &Map<String, Value>) -> Result<Ratio> {
    let receipts = run
        .get("receipts")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            InstrumentsError::Value("each attempt needs an ID and at least one receipt".to_owned())
        })?;
    let mut total = Ratio::zero();
    for row in receipts {
        total = total.add(receipt_cost(row)?)?;
    }
    Ok(total)
}

/// Summarize the two arms of one counterbalanced screen.
fn summarize_arm(model: &str, runs: &[&Map<String, Value>], arm: &str) -> Result<Value> {
    let mut attempts = Map::new();
    let mut verified = Vec::new();
    for run in runs {
        if run.get("arm").and_then(Value::as_str) != Some(arm) {
            continue;
        }
        let id = run.get("id").and_then(Value::as_str).ok_or_else(|| {
            InstrumentsError::Value(
                "expected four identified, graded runs with receipts".to_owned(),
            )
        })?;
        attempts.insert(
            id.to_owned(),
            run.get("receipts").cloned().unwrap_or(Value::Null),
        );
        if run.get("verified").and_then(Value::as_bool) == Some(true) {
            verified.push(id.to_owned());
        }
    }
    let summary =
        hermes_evolve_stats::economics::summarize(model, &Value::Object(attempts), &verified)?;
    serde_json::to_value(summary).map_err(|error| InstrumentsError::Value(error.to_string()))
}

/// Screen four chronological runs in ABBA or BAAB order against a threshold.
pub fn screen(model: &str, runs: &Value, minimum: &Value) -> Result<Value> {
    let minimum_message = "minimum must be a fraction in [0, 1]";
    let Value::Number(minimum_number) = minimum else {
        return invalid(minimum_message);
    };
    let Some(minimum_float) = minimum_number.as_f64() else {
        return invalid(minimum_message);
    };
    if !minimum_float.is_finite() || !(0.0..=1.0).contains(&minimum_float) {
        return invalid(minimum_message);
    }
    let minimum_ratio = Ratio::from_json_number(minimum_number)?;

    let run_message = "expected four identified, graded runs with receipts";
    let Some(run_items) = runs.as_array() else {
        return invalid(run_message);
    };
    if run_items.len() != 4 {
        return invalid(run_message);
    }
    let mut parsed_runs = Vec::with_capacity(4);
    for run_value in run_items {
        let Some(run) = run_value.as_object() else {
            return invalid(run_message);
        };
        let id = run.get("id").and_then(Value::as_str);
        let Some(id) = id else {
            return invalid(run_message);
        };
        if !has_content(id) || !run.contains_key("receipts") {
            return invalid(run_message);
        }
        let verified = run.get("verified");
        if exact_bool(verified.unwrap_or(&Value::Null), run_message).is_err() {
            return invalid(run_message);
        }
        parsed_runs.push(run);
    }
    let order: Vec<Option<&str>> = parsed_runs
        .iter()
        .map(|run| run.get("arm").and_then(Value::as_str))
        .collect();
    let valid_order = order == vec![Some("A"), Some("B"), Some("B"), Some("A")]
        || order == vec![Some("B"), Some("A"), Some("A"), Some("B")];
    let ids: BTreeSet<Option<&str>> = parsed_runs
        .iter()
        .map(|run| run.get("id").and_then(Value::as_str))
        .collect();
    if !valid_order || ids.len() != 4 {
        return invalid("expected distinct runs in ABBA or BAAB order");
    }

    let arm_a = summarize_arm(model, &parsed_runs, "A")?;
    let arm_b = summarize_arm(model, &parsed_runs, "B")?;
    let mut arms = Map::new();
    arms.insert("A".to_owned(), arm_a);
    arms.insert("B".to_owned(), arm_b);
    let mut result = Map::new();
    result.insert("arms".to_owned(), Value::Object(arms));
    result.insert("relative_saving".to_owned(), Value::Null);
    result.insert("paired_wins".to_owned(), Value::Null);
    result.insert("position_wins".to_owned(), Value::Null);
    result.insert("advance".to_owned(), Value::Bool(false));
    let all_verified = parsed_runs
        .iter()
        .all(|run| run.get("verified").and_then(Value::as_bool) == Some(true));
    if !all_verified {
        return Ok(Value::Object(result));
    }

    let mut costs = Vec::with_capacity(4);
    for run in &parsed_runs {
        costs.push(run_cost(run)?);
    }
    if order.first() == Some(&Some("B")) {
        costs = vec![costs[2], costs[3], costs[0], costs[1]];
    }
    let (a1, b2, b1, a2) = (
        costs.first().copied().unwrap_or_else(Ratio::zero),
        costs.get(1).copied().unwrap_or_else(Ratio::zero),
        costs.get(2).copied().unwrap_or_else(Ratio::zero),
        costs.get(3).copied().unwrap_or_else(Ratio::zero),
    );
    let total_a = a1.add(a2)?;
    if total_a.is_zero() {
        return Ok(Value::Object(result));
    }
    let paired_wins = i128::from(b2.compare(a1)? == Ordering::Less)
        + i128::from(b1.compare(a2)? == Ordering::Less);
    let position_wins = i128::from(b1.compare(a1)? == Ordering::Less)
        + i128::from(b2.compare(a2)? == Ordering::Less);
    let total_b = b1.add(b2)?;
    let ratio = total_b.div(total_a)?;
    let saving = Ratio::from_int(1).sub(ratio)?;
    let relative_saving = saving.to_f64()?;
    let saving_number = Number::from_f64(relative_saving)
        .ok_or_else(|| InstrumentsError::Value("invalid decimal result".to_owned()))?;
    let advance =
        paired_wins == 2 && position_wins == 2 && saving.compare(minimum_ratio)? != Ordering::Less;
    result.insert("relative_saving".to_owned(), Value::Number(saving_number));
    result.insert("paired_wins".to_owned(), json_int(paired_wins)?);
    result.insert("position_wins".to_owned(), json_int(position_wins)?);
    result.insert("advance".to_owned(), Value::Bool(advance));
    Ok(Value::Object(result))
}

/// Screen a panel object with the reference keyword names.
pub fn screen_panel(panel: &Value) -> Result<Value> {
    let object = as_object(panel, "expected panel object")?;
    let missing = "missing panel field";
    let model = object
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(|| InstrumentsError::Value(missing.to_owned()))?;
    let runs = object
        .get("runs")
        .ok_or_else(|| InstrumentsError::Value(missing.to_owned()))?;
    let minimum = object
        .get("minimum")
        .ok_or_else(|| InstrumentsError::Value(missing.to_owned()))?;
    screen(model, runs, minimum)
}
